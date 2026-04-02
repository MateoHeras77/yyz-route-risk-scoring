"""Scoring models — weighted composite risk and XGBoost surrogate for SHAP."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score
from xgboost import XGBRegressor
import shap

from src.utils import DEFAULT_WEIGHTS, minmax_scale


# ---------------------------------------------------------------------------
# 1. Weighted composite score
# ---------------------------------------------------------------------------

def compute_composite_score(
    feature_matrix: pd.DataFrame,
    weights: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Compute a weighted composite risk score (0-100) per route."""
    w = weights or DEFAULT_WEIGHTS
    assert abs(sum(w.values()) - 1.0) < 1e-6, "Weights must sum to 1.0"

    df = feature_matrix.copy()
    df["composite_risk"] = sum(
        w[dim] * df[dim] for dim in w
    )
    # Scale to 0-100 for interpretability
    df["composite_risk_100"] = (minmax_scale(df["composite_risk"]) * 100).round(1)
    df["risk_rank"] = df["composite_risk_100"].rank(ascending=False, method="min").astype(int)
    df["risk_tier"] = pd.cut(
        df["composite_risk_100"],
        bins=[0, 25, 50, 75, 100],
        labels=["Low", "Moderate", "High", "Critical"],
        include_lowest=True,
    )
    return df.sort_values("risk_rank")


# ---------------------------------------------------------------------------
# 2. Sensitivity analysis
# ---------------------------------------------------------------------------

def sensitivity_analysis(
    feature_matrix: pd.DataFrame,
    steps: int = 11,
) -> pd.DataFrame:
    """Vary each dimension weight while distributing remaining weight equally
    among the other two dimensions. Returns a long-form DataFrame."""
    dims = list(DEFAULT_WEIGHTS.keys())
    records: list[dict] = []
    for focus_dim in dims:
        other_dims = [d for d in dims if d != focus_dim]
        for w in np.linspace(0, 1, steps):
            remaining = (1 - w) / 2
            weights = {focus_dim: w}
            for od in other_dims:
                weights[od] = remaining
            scored = compute_composite_score(feature_matrix, weights)
            for _, row in scored.iterrows():
                records.append({
                    "focus_dim": focus_dim,
                    "focus_weight": round(w, 2),
                    "route_id": row["route_id"],
                    "composite_risk_100": row["composite_risk_100"],
                    "risk_rank": row["risk_rank"],
                })
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# 3. Multi-dimension flag
# ---------------------------------------------------------------------------

def flag_multi_dimension_risk(
    scored: pd.DataFrame,
    threshold: float = 0.65,
) -> pd.DataFrame:
    """Flag routes that exceed *threshold* on 2+ risk dimensions."""
    dims = list(DEFAULT_WEIGHTS.keys())
    df = scored.copy()
    df["dims_above_threshold"] = (df[dims] > threshold).sum(axis=1)
    df["multi_risk_flag"] = df["dims_above_threshold"] >= 2
    return df


# ---------------------------------------------------------------------------
# 4. XGBoost surrogate + SHAP
# ---------------------------------------------------------------------------

FEATURE_COLS = [
    "distance_nm", "weather_exposure", "terrain_complexity", "traffic_density",
    "incident_count", "weighted_severity", "mean_severity", "serious_critical_pct",
    "avg_delay_min", "delay_std_min", "cancellation_rate_pct",
    "diversion_rate_per1k", "on_time_pct", "total_flights_3y",
]


def train_surrogate(
    scored: pd.DataFrame,
    target: str = "composite_risk_100",
) -> dict[str, Any]:
    """Train an XGBoost regressor on the composite risk score and return
    the model, SHAP values, and cross-val metrics."""
    df = scored.dropna(subset=FEATURE_COLS + [target]).copy()
    X = df[FEATURE_COLS]
    y = df[target]

    model = XGBRegressor(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.1,
        random_state=42,
        verbosity=0,
    )
    cv_scores = cross_val_score(model, X, y, cv=5, scoring="r2")
    model.fit(X, y)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X)

    return {
        "model": model,
        "X": X,
        "y": y,
        "cv_r2_mean": float(np.mean(cv_scores)),
        "cv_r2_std": float(np.std(cv_scores)),
        "shap_values": shap_values,
        "explainer": explainer,
        "route_ids": df["route_id"].tolist(),
    }
