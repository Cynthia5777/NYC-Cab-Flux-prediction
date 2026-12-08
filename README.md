# NYC Cab Flux Prediction

IEOR 4525 project: forecast next-hour pickups (`log1p`) for each of the 263 NYC taxi zones,
then (optionally) use the forecasts to reposition vehicles with a linear program.

* `scripts/` – data download and preparation (see `data/README.md`)
* `data/processed/` – hourly zone panels for yellow, green, FHV and high-volume FHV (Uber/Lyft) trips,
  2023–2024, plus weather, holiday calendar, zone metadata and zone adjacency

## Modelling code (`nyc_flux/`)

* `nyc_flux/features.py` – `build_features(service)` builds the zone × hour feature table
  (target `y = log1p(next-hour pickups)`, calendar, lags 1/2/3/24/168 h, rolling means (3 h, 24 h),
  trend `trend_3_24`, anomaly `anom_3h` (last 3 h vs. the same 3 h over the previous 4 weeks), 8-week same-hour mean,
  neighbouring-zone demand, weather, recent drop-offs, congestion, cross-service demand).
  The default feature set (`feature_columns()`) uses the service's own data only; the cross-service group
  (`x_*`) and special events are optional groups for the with/without experiments.
  Feature groups are listed in `FEATURE_GROUPS`; known recording gaps in `DATA_GAPS` (targets excluded,
  features filled with the same hour one week earlier, flagged by `imputed`); DST spring-forward hours handled like gaps,
  fall-back hours halved, both excluded as targets.
* `nyc_flux/calendar_events.py` – hand-curated NYC calendar for 2023–2024:
  holidays (`holiday_federal`, `holiday_partial_closure`, `holiday_eve_period`;
  group `holidays`, in the main model) and special events (`event_un_general_assembly`,
  `event_gridlock_alert_day`, `event_large_public`; group `special_events`, only for the with/without experiment).
* `nyc_flux/cv.py` – expanding-window folds from the brief (train Jan–Jun → validate Jul, …,
  Jan–Oct → Nov 2023; final test 2024; no purge gap, one-step-ahead target), `evaluate(model, df, cols)` with
  RMSE / MAE / MASE on three zone scopes (all 263 zones; without the six empty zones `EMPTY_ZONES`, the main score; busy zones), timing and memory, and `breakdown()` by borough, hour, demand level and busy periods.
* `nyc_flux/baselines.py` – historical mean, seasonal naive and last-value forecasters.
* `nyc_flux/linear.py` – Ridge and Lasso solved through the centred Gram matrix (one pass over the data per fold,
  then Cholesky / eigendecomposition for Ridge and warm-started coordinate descent for Lasso; whole alpha paths in
  milliseconds to seconds), the linear design matrix (exactly redundant encodings removed), VIF diagnostics.
* `nyc_flux/trees.py` – random forest and XGBoost estimators (`RFFlux`, `XGBFlux`; absolute target by default,
  `residual=True` for the documented target comparison), stratified tuning subsample, grouped permutation importance.
* `scripts/run_linear_models.py` – baselines, Ridge and Lasso on the 2023 CV folds for yellow and FHVHV:
  alpha paths, collinearity diagnostics, Lasso selection stability, solver benchmark against scikit-learn.
  Results in `results/linear/` (see its README).
* `scripts/interpretable_linear.py` – 10-feature linear model ("normal level + deviations") with clustered
  standard errors; results in `results/linear/interpretable_*`.
* `scripts/run_tree_models.py` – random forest and XGBoost: tuning, full 2023 CV, target choice, importance,
  feature-group ablation, and the one-time 2023 -> 2024 test of every model (writes the 2024 predictions).
  `scripts/check_abs_tuning.py` / `check_abs_tuning_full.py` re-check the tuned settings with the absolute
  target; `scripts/analyze_tree_errors.py` writes the 2024 error slices vs Ridge.
  Results in `results/trees/` (see its README and `TARGET_DECISION.md`); parameter write-up in
  `reports/model_parameters.md`.
* `scripts/run_learning_curves.py` – training size vs accuracy, fit time and memory (CV fold 5).
  Results in `results/learning/`.
* `scripts/evaluate_models.py` – unified evaluation of all models (no re-training): CV and 2024 tables,
  2024 error breakdowns, Diebold-Mariano tests, figures. Results in `results/evaluation/` (see its README).
* `notebooks/01_features_cv_baseline.ipynb` – walkthrough for yellow and FHVHV (features, folds, baselines).
* `scripts/eda/`, `reports/feature_engineering/` – exploratory analysis and the feature-engineering report.

Feature tables are cached in `data/features/` (git-ignored); delete it or pass `refresh=True` to rebuild.
