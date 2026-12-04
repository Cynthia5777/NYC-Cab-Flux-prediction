# Small, readable examples

- `raw_green_sample.csv`: 1,000 real raw records illustrating hourly aggregation, not a training sample.
- `hourly_yellow_zone161.csv`: a short raw hourly panel excerpt.
- `features_yellow_zone161.csv`: January 8–10, 2023 feature rows for zone 161 from the canonical nyc_flux adapter; lag counts are already log1p.
- `predictions_yellow_2024-01-15_08.csv`: all 263 zones at one held-out hour, from the unified final models.

These examples explain the calculations. Full training and evaluation use the complete eligible hourly panels, not these excerpts.
