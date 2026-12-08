# Absolute-target tuning check

The XGBoost sweeps / random search and the RF tuning ran with the residual target
(`y - same_hour_8wk_mean`); the final models use the absolute target with those settings.
This check asks whether the settings are still good for the absolute target.

Rule fixed before running: change a setting only if an alternative beats the current one by
more than **0.001** mean CV RMSE (log1p, excluding the six empty zones, 5 folds Jul-Nov 2023).
2024 data are never loaded.

## Step 1: 20% tuning subsample (`scripts/check_abs_tuning.py`)

* XGBoost: current settings, the best residual-search configurations and 25 new random draws
  (`{service}_xgb.csv`; FHVHV stopped after 23 of 30 configurations, the current settings
  were best among them).
* RF: current settings and one-factor variations of `max_features`, `min_samples_leaf`,
  `max_samples` (`{service}_rf.csv`, run on Cynthia's Mac). On the subsample the FHVHV RF uses
  the tuned `min_samples_leaf` 3 (no memory cap needed); step 2 uses 8, as the final model.

| service | model | current | best alternative | gain | folds |
|---|---|---|---|---|---|
| yellow | XGBoost | 0.3120 | 0.3108 (`residual_top2`) | 0.0012 | 5/5 |
| FHVHV | XGBoost | 0.2335 | current is best | 0 | - |
| yellow | RF | 0.3158 | 0.3151 (`max_features` 0.33) | 0.0007 | 5/5 |
| FHVHV | RF | 0.2429 | 0.2384 (`max_features` 0.33) | 0.0045 | 5/5 |

## Step 2: full training data (`scripts/check_abs_tuning_full.py`, `full_cv/`)

Every alternative above the tolerance, plus yellow RF, refitted on the full training data of
the same 5 folds and compared fold by fold with the final models' CV
(`../{service}_{xgb,rf}_abs_cv_folds.csv`). Same settings as the final models apart from the
changed parameter (XGBoost cap 6000 with early stopping; FHVHV RF `min_samples_leaf` 8).

| service | model | current | alternative | gain | folds | decision |
|---|---|---|---|---|---|---|
| yellow | XGBoost | 0.3068 | 0.3061 | 0.0007 | 5/5 | keep |
| yellow | RF | 0.3130 | 0.3123 | 0.0007 | 5/5 | keep |
| FHVHV | RF | 0.2387 | 0.2353 | 0.0035 | 5/5 | **change `max_features` 1.0 -> 0.33** |

The subsample gains shrink on full data (yellow XGBoost 0.0012 -> 0.0007).
The FHVHV RF gain holds. After the change, the FHVHV RF CV,
2024 test, monthly bias, error slices and fold-5 importance were rerun (2026-12-08);
`../fhvhv_rf_abs_cv_folds.csv` now holds the `max_features` 0.33 run.
