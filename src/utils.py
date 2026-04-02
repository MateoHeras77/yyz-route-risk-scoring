"""Shared constants, helpers, and configuration for the route-risk-scoring project."""

from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

# ---------------------------------------------------------------------------
# Route universe — 40 representative YYZ routes
# ---------------------------------------------------------------------------
ROUTES: list[dict] = [
    {"route_id": "YYZ-LHR", "origin": "YYZ", "destination": "LHR", "distance_nm": 3010, "region": "Europe", "lat": 51.47, "lon": -0.46},
    {"route_id": "YYZ-CDG", "origin": "YYZ", "destination": "CDG", "distance_nm": 3150, "region": "Europe", "lat": 49.01, "lon": 2.55},
    {"route_id": "YYZ-FRA", "origin": "YYZ", "destination": "FRA", "distance_nm": 3360, "region": "Europe", "lat": 50.03, "lon": 8.57},
    {"route_id": "YYZ-AMS", "origin": "YYZ", "destination": "AMS", "distance_nm": 3150, "region": "Europe", "lat": 52.31, "lon": 4.76},
    {"route_id": "YYZ-ZRH", "origin": "YYZ", "destination": "ZRH", "distance_nm": 3430, "region": "Europe", "lat": 47.46, "lon": 8.55},
    {"route_id": "YYZ-IST", "origin": "YYZ", "destination": "IST", "distance_nm": 4430, "region": "Europe", "lat": 41.26, "lon": 28.74},
    {"route_id": "YYZ-DXB", "origin": "YYZ", "destination": "DXB", "distance_nm": 5930, "region": "Middle East", "lat": 25.25, "lon": 55.36},
    {"route_id": "YYZ-DOH", "origin": "YYZ", "destination": "DOH", "distance_nm": 5830, "region": "Middle East", "lat": 25.26, "lon": 51.57},
    {"route_id": "YYZ-NRT", "origin": "YYZ", "destination": "NRT", "distance_nm": 5480, "region": "Asia", "lat": 35.76, "lon": 140.39},
    {"route_id": "YYZ-HKG", "origin": "YYZ", "destination": "HKG", "distance_nm": 6550, "region": "Asia", "lat": 22.31, "lon": 113.91},
    {"route_id": "YYZ-ICN", "origin": "YYZ", "destination": "ICN", "distance_nm": 5600, "region": "Asia", "lat": 37.46, "lon": 126.44},
    {"route_id": "YYZ-DEL", "origin": "YYZ", "destination": "DEL", "distance_nm": 6350, "region": "Asia", "lat": 28.56, "lon": 77.10},
    {"route_id": "YYZ-SIN", "origin": "YYZ", "destination": "SIN", "distance_nm": 7870, "region": "Asia", "lat": 1.36, "lon": 103.99},
    {"route_id": "YYZ-LAX", "origin": "YYZ", "destination": "LAX", "distance_nm": 1900, "region": "Domestic/US", "lat": 33.94, "lon": -118.41},
    {"route_id": "YYZ-SFO", "origin": "YYZ", "destination": "SFO", "distance_nm": 2000, "region": "Domestic/US", "lat": 37.62, "lon": -122.38},
    {"route_id": "YYZ-JFK", "origin": "YYZ", "destination": "JFK", "distance_nm": 340, "region": "Domestic/US", "lat": 40.64, "lon": -73.78},
    {"route_id": "YYZ-ORD", "origin": "YYZ", "destination": "ORD", "distance_nm": 375, "region": "Domestic/US", "lat": 41.97, "lon": -87.91},
    {"route_id": "YYZ-MIA", "origin": "YYZ", "destination": "MIA", "distance_nm": 1060, "region": "Domestic/US", "lat": 25.80, "lon": -80.29},
    {"route_id": "YYZ-DFW", "origin": "YYZ", "destination": "DFW", "distance_nm": 1150, "region": "Domestic/US", "lat": 32.90, "lon": -97.04},
    {"route_id": "YYZ-DEN", "origin": "YYZ", "destination": "DEN", "distance_nm": 1360, "region": "Domestic/US", "lat": 39.86, "lon": -104.67},
    {"route_id": "YYZ-SEA", "origin": "YYZ", "destination": "SEA", "distance_nm": 1940, "region": "Domestic/US", "lat": 47.45, "lon": -122.31},
    {"route_id": "YYZ-ATL", "origin": "YYZ", "destination": "ATL", "distance_nm": 650, "region": "Domestic/US", "lat": 33.64, "lon": -84.43},
    {"route_id": "YYZ-YVR", "origin": "YYZ", "destination": "YVR", "distance_nm": 1860, "region": "Domestic/CA", "lat": 49.19, "lon": -123.18},
    {"route_id": "YYZ-YUL", "origin": "YYZ", "destination": "YUL", "distance_nm": 265, "region": "Domestic/CA", "lat": 45.47, "lon": -73.74},
    {"route_id": "YYZ-YYC", "origin": "YYZ", "destination": "YYC", "distance_nm": 1490, "region": "Domestic/CA", "lat": 51.13, "lon": -114.01},
    {"route_id": "YYZ-YEG", "origin": "YYZ", "destination": "YEG", "distance_nm": 1530, "region": "Domestic/CA", "lat": 53.31, "lon": -113.58},
    {"route_id": "YYZ-YOW", "origin": "YYZ", "destination": "YOW", "distance_nm": 195, "region": "Domestic/CA", "lat": 45.32, "lon": -75.67},
    {"route_id": "YYZ-YHZ", "origin": "YYZ", "destination": "YHZ", "distance_nm": 630, "region": "Domestic/CA", "lat": 44.88, "lon": -63.51},
    {"route_id": "YYZ-CUN", "origin": "YYZ", "destination": "CUN", "distance_nm": 1530, "region": "Caribbean/LatAm", "lat": 21.04, "lon": -86.87},
    {"route_id": "YYZ-MBJ", "origin": "YYZ", "destination": "MBJ", "distance_nm": 1450, "region": "Caribbean/LatAm", "lat": 18.50, "lon": -77.91},
    {"route_id": "YYZ-PUJ", "origin": "YYZ", "destination": "PUJ", "distance_nm": 1600, "region": "Caribbean/LatAm", "lat": 18.57, "lon": -68.36},
    {"route_id": "YYZ-PTY", "origin": "YYZ", "destination": "PTY", "distance_nm": 2300, "region": "Caribbean/LatAm", "lat": 9.07, "lon": -79.38},
    {"route_id": "YYZ-GRU", "origin": "YYZ", "destination": "GRU", "distance_nm": 4180, "region": "Caribbean/LatAm", "lat": -23.43, "lon": -46.47},
    {"route_id": "YYZ-BOG", "origin": "YYZ", "destination": "BOG", "distance_nm": 2440, "region": "Caribbean/LatAm", "lat": 4.70, "lon": -74.15},
    {"route_id": "YYZ-LIM", "origin": "YYZ", "destination": "LIM", "distance_nm": 3320, "region": "Caribbean/LatAm", "lat": -12.02, "lon": -77.11},
    {"route_id": "YYZ-EZE", "origin": "YYZ", "destination": "EZE", "distance_nm": 4740, "region": "Caribbean/LatAm", "lat": -34.82, "lon": -58.54},
    {"route_id": "YYZ-SYD", "origin": "YYZ", "destination": "SYD", "distance_nm": 8230, "region": "Oceania", "lat": -33.95, "lon": 151.18},
    {"route_id": "YYZ-ADD", "origin": "YYZ", "destination": "ADD", "distance_nm": 5750, "region": "Africa", "lat": 8.98, "lon": 38.80},
    {"route_id": "YYZ-CMN", "origin": "YYZ", "destination": "CMN", "distance_nm": 3190, "region": "Africa", "lat": 33.37, "lon": -7.59},
    {"route_id": "YYZ-CPT", "origin": "YYZ", "destination": "CPT", "distance_nm": 7100, "region": "Africa", "lat": -33.96, "lon": 18.60},
]

# YYZ coordinates
YYZ_LAT, YYZ_LON = 43.68, -79.63

SEED = 42

# ---------------------------------------------------------------------------
# Risk dimension weights (default)
# ---------------------------------------------------------------------------
DEFAULT_WEIGHTS: dict[str, float] = {
    "safety_score": 0.40,
    "operational_score": 0.35,
    "route_char_score": 0.25,
}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def minmax_scale(series: pd.Series) -> pd.Series:
    """Scale a series to [0, 1] via min-max normalization."""
    mn, mx = series.min(), series.max()
    if mx == mn:
        return pd.Series(0.5, index=series.index)
    return (series - mn) / (mx - mn)


def set_seed(seed: int = SEED) -> np.random.Generator:
    """Return a seeded numpy random generator."""
    return np.random.default_rng(seed)
