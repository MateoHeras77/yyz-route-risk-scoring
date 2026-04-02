"""ETL — synthetic data generation and loading for route risk scoring.

Generates three datasets:
1. Safety incidents (per-event records)
2. Operational metrics (per-route aggregates)
3. Route characteristics (static attributes)
"""

from __future__ import annotations

import pandas as pd
import numpy as np

from src.utils import ROUTES, DATA_DIR, SEED, set_seed


# ---------------------------------------------------------------------------
# 1. Route characteristics
# ---------------------------------------------------------------------------

def generate_route_characteristics(rng: np.random.Generator | None = None) -> pd.DataFrame:
    """Create a DataFrame of static route attributes."""
    rng = rng or set_seed()
    rows = []
    for r in ROUTES:
        dist = r["distance_nm"]
        # Weather exposure index (0-10): longer + tropical/North Atlantic = higher
        base_wx = np.clip(dist / 1000, 0, 6)
        if r["region"] in ("Caribbean/LatAm", "Asia"):
            base_wx += rng.uniform(1.5, 3.0)
        elif r["region"] in ("Europe",):
            base_wx += rng.uniform(0.5, 2.0)
        weather_exposure = round(np.clip(base_wx + rng.normal(0, 0.5), 0, 10), 2)

        # Terrain complexity (0-10): mountainous approaches score higher
        terrain = round(np.clip(rng.uniform(1, 4) + (dist / 3000) + rng.normal(0, 0.8), 0, 10), 2)
        if r["destination"] in ("BOG", "LIM", "DEN", "ADD", "DEL", "ZRH"):
            terrain = round(np.clip(terrain + rng.uniform(2, 4), 0, 10), 2)

        # Traffic density (flights/day)
        if r["region"] in ("Domestic/CA", "Domestic/US"):
            traffic = int(rng.integers(4, 18))
        elif r["region"] == "Europe":
            traffic = int(rng.integers(2, 8))
        else:
            traffic = int(rng.integers(1, 5))

        rows.append({
            "route_id": r["route_id"],
            "origin": r["origin"],
            "destination": r["destination"],
            "distance_nm": dist,
            "region": r["region"],
            "dest_lat": r["lat"],
            "dest_lon": r["lon"],
            "weather_exposure": weather_exposure,
            "terrain_complexity": terrain,
            "traffic_density": traffic,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 2. Safety incidents (event-level)
# ---------------------------------------------------------------------------

INCIDENT_TYPES = [
    "Bird Strike", "Turbulence Injury", "Go-Around", "TCAS RA",
    "Runway Incursion", "Engine Indication", "Hydraulic Fault",
    "Cabin Depressurization", "Lightning Strike", "Windshear Alert",
]

SEVERITY_LEVELS = {
    "Minor": 1,
    "Moderate": 3,
    "Serious": 7,
    "Critical": 10,
}


def generate_safety_incidents(
    route_chars: pd.DataFrame,
    n_years: int = 3,
    rng: np.random.Generator | None = None,
) -> pd.DataFrame:
    """Generate synthetic safety incident records over *n_years*."""
    rng = rng or set_seed()
    records: list[dict] = []
    severities = list(SEVERITY_LEVELS.keys())
    sev_probs = [0.50, 0.30, 0.15, 0.05]

    for _, row in route_chars.iterrows():
        # Expected incidents/year scales with traffic and weather
        lam = 0.8 + row["traffic_density"] * 0.35 + row["weather_exposure"] * 0.20
        n_incidents = int(rng.poisson(lam * n_years))
        for _ in range(n_incidents):
            sev = rng.choice(severities, p=sev_probs)
            records.append({
                "route_id": row["route_id"],
                "date": pd.Timestamp("2023-01-01") + pd.Timedelta(days=int(rng.integers(0, 365 * n_years))),
                "incident_type": rng.choice(INCIDENT_TYPES),
                "severity": sev,
                "severity_score": SEVERITY_LEVELS[sev],
            })
    df = pd.DataFrame(records)
    if len(df):
        df = df.sort_values("date").reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# 3. Operational metrics (per-route)
# ---------------------------------------------------------------------------

def generate_operational_metrics(
    route_chars: pd.DataFrame,
    rng: np.random.Generator | None = None,
) -> pd.DataFrame:
    """Generate per-route operational performance metrics."""
    rng = rng or set_seed()
    rows = []
    for _, row in route_chars.iterrows():
        dist = row["distance_nm"]
        wx = row["weather_exposure"]

        # Average delay (minutes) — longer routes and worse weather = more delay
        avg_delay = round(np.clip(
            10 + dist / 500 + wx * 2.5 + rng.normal(0, 5), 0, 90
        ), 1)

        # Delay variance
        delay_std = round(np.clip(avg_delay * rng.uniform(0.3, 0.8), 1, 50), 1)

        # Cancellation rate (%)
        cancel_rate = round(np.clip(
            1.0 + wx * 0.4 + rng.normal(0, 0.8), 0.1, 12
        ), 2)

        # Diversion rate (per 1000 flights)
        diversion_rate = round(np.clip(
            2 + wx * 0.6 + row["terrain_complexity"] * 0.3 + rng.normal(0, 1), 0.1, 20
        ), 2)

        # On-time performance (%)
        otp = round(np.clip(92 - avg_delay * 0.5 - cancel_rate + rng.normal(0, 2), 40, 99), 1)

        rows.append({
            "route_id": row["route_id"],
            "avg_delay_min": avg_delay,
            "delay_std_min": delay_std,
            "cancellation_rate_pct": cancel_rate,
            "diversion_rate_per1k": diversion_rate,
            "on_time_pct": otp,
            "total_flights_3y": int(row["traffic_density"] * 365 * 3),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def generate_all_data(seed: int = SEED, save: bool = True) -> dict[str, pd.DataFrame]:
    """Generate all synthetic datasets. Optionally persist to data/."""
    rng = set_seed(seed)
    route_chars = generate_route_characteristics(rng)
    incidents = generate_safety_incidents(route_chars, n_years=3, rng=rng)
    ops = generate_operational_metrics(route_chars, rng=rng)

    datasets = {
        "route_characteristics": route_chars,
        "safety_incidents": incidents,
        "operational_metrics": ops,
    }

    if save:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        for name, df in datasets.items():
            df.to_csv(DATA_DIR / f"{name}.csv", index=False)

    return datasets
