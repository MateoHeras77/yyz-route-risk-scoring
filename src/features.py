"""Feature engineering — build normalised risk dimension scores per route."""

from __future__ import annotations

import pandas as pd
import numpy as np

from src.utils import minmax_scale


# ---------------------------------------------------------------------------
# Safety dimension
# ---------------------------------------------------------------------------

def build_safety_features(incidents: pd.DataFrame) -> pd.DataFrame:
    """Aggregate incident-level data into per-route safety features."""
    if incidents.empty:
        return pd.DataFrame(columns=["route_id", "incident_count", "weighted_severity",
                                      "serious_critical_pct", "safety_score"])

    agg = incidents.groupby("route_id").agg(
        incident_count=("severity_score", "size"),
        weighted_severity=("severity_score", "sum"),
        mean_severity=("severity_score", "mean"),
        max_severity=("severity_score", "max"),
    ).reset_index()

    # Proportion of serious/critical incidents
    sc = incidents[incidents["severity"].isin(["Serious", "Critical"])]
    sc_counts = sc.groupby("route_id").size().rename("serious_critical_count")
    agg = agg.merge(sc_counts, on="route_id", how="left")
    agg["serious_critical_count"] = agg["serious_critical_count"].fillna(0).astype(int)
    agg["serious_critical_pct"] = (agg["serious_critical_count"] / agg["incident_count"] * 100).round(2)

    # Composite safety score (0-1, higher = riskier)
    agg["safety_score"] = (
        0.40 * minmax_scale(agg["weighted_severity"])
        + 0.30 * minmax_scale(agg["incident_count"])
        + 0.20 * minmax_scale(agg["mean_severity"])
        + 0.10 * minmax_scale(agg["serious_critical_pct"])
    ).round(4)

    return agg


# ---------------------------------------------------------------------------
# Operational dimension
# ---------------------------------------------------------------------------

def build_operational_features(ops: pd.DataFrame) -> pd.DataFrame:
    """Derive a normalised operational risk score per route."""
    df = ops.copy()

    # Invert OTP so higher = riskier
    df["otp_risk"] = 100 - df["on_time_pct"]

    df["operational_score"] = (
        0.30 * minmax_scale(df["avg_delay_min"])
        + 0.20 * minmax_scale(df["delay_std_min"])
        + 0.20 * minmax_scale(df["cancellation_rate_pct"])
        + 0.15 * minmax_scale(df["diversion_rate_per1k"])
        + 0.15 * minmax_scale(df["otp_risk"])
    ).round(4)

    return df


# ---------------------------------------------------------------------------
# Route characteristics dimension
# ---------------------------------------------------------------------------

def build_route_char_features(chars: pd.DataFrame) -> pd.DataFrame:
    """Derive a normalised route-characteristic risk score."""
    df = chars.copy()

    df["route_char_score"] = (
        0.30 * minmax_scale(df["distance_nm"])
        + 0.35 * minmax_scale(df["weather_exposure"])
        + 0.25 * minmax_scale(df["terrain_complexity"])
        + 0.10 * minmax_scale(df["traffic_density"])
    ).round(4)

    return df


# ---------------------------------------------------------------------------
# Full feature matrix
# ---------------------------------------------------------------------------

def build_feature_matrix(
    route_chars: pd.DataFrame,
    incidents: pd.DataFrame,
    ops: pd.DataFrame,
) -> pd.DataFrame:
    """Merge all three dimensions into a single route-level feature matrix."""
    safety = build_safety_features(incidents)
    operational = build_operational_features(ops)
    chars = build_route_char_features(route_chars)

    # Start from chars (has all routes)
    fm = chars.merge(
        safety[["route_id", "incident_count", "weighted_severity",
                "mean_severity", "serious_critical_pct", "safety_score"]],
        on="route_id", how="left",
    ).merge(
        operational[["route_id", "avg_delay_min", "delay_std_min",
                     "cancellation_rate_pct", "diversion_rate_per1k",
                     "on_time_pct", "total_flights_3y", "operational_score"]],
        on="route_id", how="left",
    )

    # Fill routes with zero incidents
    fm["safety_score"] = fm["safety_score"].fillna(0)
    fm["incident_count"] = fm["incident_count"].fillna(0).astype(int)
    fm["weighted_severity"] = fm["weighted_severity"].fillna(0)

    return fm
