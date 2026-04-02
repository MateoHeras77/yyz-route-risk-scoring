"""End-to-end pipeline — generate data, engineer features, score routes."""

from __future__ import annotations

import sys

import pandas as pd

from src.etl import generate_all_data
from src.features import build_feature_matrix
from src.models import (
    compute_composite_score,
    flag_multi_dimension_risk,
    sensitivity_analysis,
    train_surrogate,
)
from src.utils import DATA_DIR, DEFAULT_WEIGHTS, SEED


def run_pipeline(
    seed: int = SEED,
    weights: dict[str, float] | None = None,
    save: bool = True,
) -> dict[str, pd.DataFrame | dict]:
    """Execute the full pipeline and return all artefacts."""
    # 1. Generate / load data
    datasets = generate_all_data(seed=seed, save=save)

    # 2. Feature engineering
    fm = build_feature_matrix(
        datasets["route_characteristics"],
        datasets["safety_incidents"],
        datasets["operational_metrics"],
    )

    # 3. Composite scoring
    scored = compute_composite_score(fm, weights or DEFAULT_WEIGHTS)

    # 4. Multi-dimension flags
    scored = flag_multi_dimension_risk(scored)

    # 5. Sensitivity analysis
    sens = sensitivity_analysis(fm)

    # 6. Surrogate model + SHAP
    surrogate = train_surrogate(scored)

    # Persist scored output
    if save:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        scored.to_csv(DATA_DIR / "scored_routes.csv", index=False)
        sens.to_csv(DATA_DIR / "sensitivity_analysis.csv", index=False)

    return {
        "datasets": datasets,
        "feature_matrix": fm,
        "scored": scored,
        "sensitivity": sens,
        "surrogate": surrogate,
    }


def main() -> None:
    """CLI entry point."""
    print("Running Route Risk Scoring pipeline ...")
    results = run_pipeline()
    scored = results["scored"]
    print(f"\nScored {len(scored)} routes. Top-10 riskiest:")
    print(scored[["route_id", "composite_risk_100", "risk_tier", "risk_rank"]].head(10).to_string(index=False))
    surr = results["surrogate"]
    print(f"\nSurrogate model CV R²: {surr['cv_r2_mean']:.3f} ± {surr['cv_r2_std']:.3f}")
    print("\nOutputs saved to data/")


if __name__ == "__main__":
    main()
