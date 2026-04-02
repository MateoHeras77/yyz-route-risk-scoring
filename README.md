# Route Risk Scoring (Safety + Operational)

A composite risk scoring framework for **Toronto Pearson (YYZ)** airline routes that combines safety incident data, operational delay metrics, and route characteristics into a single, transparent risk index.

## Objective

Provide a unified, multi-factor risk view that helps safety and planning teams:

- Prioritize safety attention and operational improvements by route.
- Understand how different risk dimensions (safety, operations, route characteristics) contribute to overall risk.
- Identify routes that score high on **multiple** risk dimensions for priority review.

## Project Structure

```
route-risk-scoring/
├── data/                  # Generated synthetic datasets and scored outputs
├── notebooks/             # Jupyter notebooks — EDA, analysis, executive storytelling
│   ├── 01_eda.ipynb
│   ├── 02_risk_scoring.ipynb
│   └── 03_executive_summary.ipynb
├── src/                   # Python source modules
│   ├── __init__.py
│   ├── utils.py           # Constants, route universe, helpers
│   ├── etl.py             # Synthetic data generation
│   ├── features.py        # Feature engineering & normalisation
│   ├── models.py          # Composite scoring, sensitivity, XGBoost/SHAP
│   └── pipeline.py        # End-to-end orchestrator
├── idea.md                # Original project brief
├── pyproject.toml         # Project metadata & dependencies
└── README.md
```

## Data

All data is **synthetically generated** — no real operational or safety data is used.

| Dataset | Granularity | Key Fields |
|---|---|---|
| Route Characteristics | Per route (40 YYZ routes) | Distance, weather exposure, terrain complexity, traffic density |
| Safety Incidents | Per event (~300-500 records over 3 years) | Incident type, severity, date, route |
| Operational Metrics | Per route | Avg delay, cancellation rate, diversion rate, OTP |

## Methodology

1. **Synthetic data generation** — Realistic distributions informed by route distance, region, and traffic.
2. **Normalisation** — Each risk dimension is normalised to [0, 1] via weighted sub-indicators.
3. **Composite scoring** — Configurable weighted sum (default: Safety 40%, Operations 35%, Route Characteristics 25%) scaled to 0-100.
4. **Sensitivity analysis** — Systematic weight variation to assess ranking stability.
5. **XGBoost surrogate + SHAP** — A gradient-boosted model trained on the composite score to provide feature-level explanations.
6. **Multi-dimension flagging** — Routes exceeding the 65th percentile on 2+ dimensions are flagged for priority attention.

## Quick Start

```bash
# Install dependencies
uv sync

# Run the full pipeline (generates data, scores routes, trains surrogate)
uv run python -m src.pipeline

# Launch Jupyter notebooks
uv run jupyter notebook notebooks/
```

## Key Outputs

- **`data/scored_routes.csv`** — Full route-level risk scores, ranks, and tiers.
- **`data/sensitivity_analysis.csv`** — Rank sensitivity to weight changes.
- **Notebooks** — Interactive EDA, risk maps, SHAP explanations, and executive-ready visualisations.

## Requirements

- Python >= 3.11
- [uv](https://docs.astral.sh/uv/) for environment management

## License

Internal / educational use only. All data is synthetic.
