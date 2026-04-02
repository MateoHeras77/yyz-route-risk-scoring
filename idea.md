# Route Risk Scoring (Safety + Operational)

## Overview

Develop a composite risk score for YYZ routes by combining safety incident data, operational delay metrics, and route characteristics (distance, terrain, weather exposure). The score provides a unified view of route risk for planning and safety teams.

## Objective

Create a transparent, multi-factor risk scoring framework that helps prioritize safety attention and operational improvements by route.

## Data

All data is **simulated**:

- **Safety incidents**: Synthetic occurrence records with severity levels, incident types, and route associations following realistic frequency distributions.
- **Operational metrics**: Generated delay statistics, cancellation rates, and diversion frequencies per route.
- **Route characteristics**: Simulated distance, typical weather exposure, terrain complexity, and traffic density.

## Approach

1. Generate synthetic datasets for safety incidents, operational metrics, and route characteristics.
2. Normalize each risk dimension to a common scale.
3. Develop a weighted composite scoring model with configurable weights.
4. Apply sensitivity analysis to understand how weight choices affect rankings.
5. Visualize route risk on maps and ranked charts.
6. Identify routes that score high on multiple risk dimensions for priority attention.

## Impact

Provides a holistic risk view combining safety and operations, supporting risk-based resource allocation and route-level safety oversight.
