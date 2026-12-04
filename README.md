# NYC Cab Flux Prediction

IEOR 4525 project: forecast next-hour pickups (`log1p`) for each of the 263 NYC taxi zones,
then (optionally) use the forecasts to reposition vehicles with a linear program.

* `scripts/` – data download and preparation (see `data/README.md`)
* `data/processed/` – hourly zone panels for yellow, green, FHV and high-volume FHV (Uber/Lyft) trips,
  2023–2024, plus weather, holiday calendar, zone metadata and zone adjacency

## Modelling code (`nyc_flux/`)

* `nyc_flux/features.py` – `build_features(service)` builds the zone × hour feature table
  (target `y = log1p(next-hour pickups)`, calendar, lags 1/2/3/24/168 h, rolling means and trend,
  neighbouring-zone demand, weather, recent drop-offs, congestion, cross-service demand).
  Feature groups are listed in `FEATURE_GROUPS`; known recording gaps in `DATA_GAPS` (targets excluded,
  features filled with the same hour one week earlier, flagged by `imputed`); DST spring-forward hours handled like gaps,
  fall-back hours halved, both excluded as targets.
* `nyc_flux/calendar_events.py` – hand-curated NYC calendar for 2023–2024:
  holidays (`holiday_federal`, `holiday_partial_closure`, `holiday_eve_period`;
  group `holidays`, in the main model) and special events (`event_un_general_assembly`,
  `event_gridlock_alert_day`, `event_large_public`; group `special_events`, only for the with/without experiment).
* `nyc_flux/cv.py` – expanding-window folds from the brief (train Jan–Jun → validate Jul, …,
  Jan–Oct → Nov 2023; final test 2024), 168 h purge gap, `evaluate(model, df, cols)` with
  RMSE / MAE / MASE on three zone scopes (all 263 zones; without the six empty zones `EMPTY_ZONES`, the main score; busy zones), timing and memory, and `breakdown()` by borough, hour, demand level and busy periods.
* `nyc_flux/baselines.py` – historical mean, seasonal naive and last-value forecasters.
* `notebooks/01_features_cv_baseline.ipynb` – walkthrough for yellow and FHVHV.

Feature tables are cached in `data/features/` (git-ignored); delete it or pass `refresh=True` to rebuild.


## Completed five-part experiment and report

The self-contained [`nyc_taxi_project/`](nyc_taxi_project/) directory contains an executed notebook, an English report with the same five team sections, reproducible source code, and recorded experiment results. It includes the optional vehicle-repositioning optimization.

- [Executed Jupyter notebook](nyc_taxi_project/NYC_Taxi_Project.ipynb)
- [PDF report](nyc_taxi_project/NYC_Taxi_Report.pdf) and [editable Word report](nyc_taxi_project/NYC_Taxi_Report.docx)
- [Setup, data, and team instructions (Chinese)](nyc_taxi_project/README_中文.md)
- [Verified monthly download manifest](nyc_taxi_project/data/download_manifest.json)

The completed experiment uses all 72 monthly Yellow, Green, and HVFHV files for 2023–2024. Raw trips (12.96 GB), feature matrices, per-row predictions, and fitted model caches are excluded from Git; the download and computation code is included. Regressors use at most 250,000 training zone-hours per fit, while validation and test sets are fully evaluated. Repositioning results use simulated supply and cost assumptions documented in the report.

This is a separate implementation from `nyc_flux/` and the existing baseline notebook. It retains 262 NYC zones after excluding Newark/unknown locations, and its DST, weather, and validation handling are specified in its report. Run its notebook from `nyc_taxi_project/` so that relative paths resolve correctly.
