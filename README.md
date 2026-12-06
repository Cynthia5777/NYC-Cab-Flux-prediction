# NYC Cab Flux Prediction

IEOR 4525 project: forecast next-hour pickups (`log1p`) for each of the 263 NYC taxi zones,
then (optionally) use the forecasts to reposition vehicles with a linear program.

**Five-person deliverables:** [executed notebook](nyc_taxi_project/NYC_Taxi_Project.ipynb),
[PDF report](nyc_taxi_project/NYC_Taxi_Report.pdf),
[editable report](nyc_taxi_project/NYC_Taxi_Report.docx),
and [Chinese reading/reproduction guide](nyc_taxi_project/README_中文.md).
The teammate's data/feature report is in [reports/feature_engineering](reports/feature_engineering/).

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
* `scripts/run_linear_models.py` – baselines, Ridge and Lasso on the 2023 CV folds for yellow and FHVHV:
  alpha paths, collinearity diagnostics, Lasso selection stability, solver benchmark against scikit-learn.
  Results in `results/linear/` (see its README).
* `notebooks/01_features_cv_baseline.ipynb` – earlier development walkthrough for yellow and FHVHV; its saved outputs predate PR 10. Use the executed five-part notebook above for this revision's results.

Feature tables are cached in `data/features/` (git-ignored); delete it or pass `refresh=True` to rebuild.


## Unified five-part experiment and report

Start with the [executed explanatory notebook](nyc_taxi_project/NYC_Taxi_Project.ipynb), then the matching [PDF report](nyc_taxi_project/NYC_Taxi_Report.pdf) or [editable Word report](nyc_taxi_project/NYC_Taxi_Report.docx). The [Chinese team guide](nyc_taxi_project/README_中文.md) explains each person's section and reproduction commands.

The final study **uses the root `nyc_flux` preprocessing**, root hourly panels, six-point Open-Meteo weather, and 263 zones including EWR. It supersedes the former separate 262-zone implementation. Clone the whole repository: the deliverables folder is no longer standalone.

The five sections cover data, features, seven-model chronological CV, final evaluation, and the optional transportation LP. Yellow and HVFHV are the core fleets; Green is supplementary. Green records are retained, audited by `trip_type`, and scored separately by a conservative eligibility map. Its dispatch experiment applies the same conservative destination restriction to both plans and realized service. See the [checklist-to-output map](nyc_taxi_project/CHECKLIST.md).

The unified congestion feature uses last-hour completed-trip speed relative to a past six-week seasonal baseline. Own-only ablations use only their own service’s speed, where available. The yellow September gap is treated as suspected missing recording, not an officially verified outage. DST and archived-weather limitations are documented in the report.

All 72 Yellow/Green/HVFHV monthly files were downloaded and recorded in the [manifest](nyc_taxi_project/data/download_manifest.json). Raw trips (about 13 GB), feature matrices, per-row predictions and fitted model caches stay out of Git. Formal CV and final fits use every eligible training row. Tuning and explanatory ablations use the same deterministic 120,000-row stratified sample within each fold; learning curves explicitly vary sample size. All eligible validation/test rows are scored. See [results](nyc_taxi_project/results/) for actual experiment tables and [the weather input](data/processed/weather_hourly_borough.csv) for the data used before weather-feature construction.

This revision pins the team's inputs to `ac4ad98`, uses the team’s existing neighbor graph plus nbr_anom_3h, and selects parameters on July–November 2023 CV. The main score excludes the team's six low-activity zones; all-zone and busy-zone scores remain visible. The six-zone list and earlier project iterations have already used 2024 information, so this is a revised retrospective test, not a previously untouched external validation.
