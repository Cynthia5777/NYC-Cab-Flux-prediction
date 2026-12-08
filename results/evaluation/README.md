# Evaluation of the brief's models (feature set v1, models frozen)

Produced by `scripts/evaluate_models.py`. Nothing is re-trained: the script compiles
the 2023 CV fold results already written by the model scripts and scores the saved
2024 test predictions (`results/trees/predictions/*_test2024.parquet`, one run, all
seven models). Evaluation only describes and compares; no model or feature is
changed because of a 2024 result.

Conventions: errors on the log1p scale; main scope = all zones except the six empty
zones; `mase` = MAE / in-sample MAE of the seasonal-naive forecast (lag 168) on the
training window (Hyndman & Koehler); `rel_mae_seasonal` = MAE / seasonal-naive MAE on
the same rows; `bias` = mean(prediction - actual), < 0 = under-prediction.

| File | Content |
|---|---|
| `summary.csv` | model x service x split (CV mean, CV sd over folds, 2024 test); RMSE, MAE, MAE in trips, MASE, relative MAE, bias; scopes all / excl_empty / busy |
| `cv_folds.csv` | the per-fold rows behind the CV columns |
| `test2024_breakdown.csv` | 2024 errors of every model by borough, hour, demand level, city-wide busy hour, zone surge, day type, rain in the previous hour, month (main scope) |
| `test2024_dm.csv` | Diebold-Mariano tests, XGBoost vs every other model on 2024 |
| `test2024_mase_scale.csv` | the 2023 in-sample seasonal-naive MAE used as the 2024 MASE denominator |
| `figures/` | model ladder, RMSE by hour, by demand level, by day type, by busy period |

## Headline table (main scope: excluding the six empty zones)

| model | yellow CV RMSE (sd) | yellow 2024 RMSE | yellow 2024 MAE | yellow 2024 rel. MAE | FHVHV CV RMSE (sd) | FHVHV 2024 RMSE | FHVHV 2024 MAE | FHVHV 2024 rel. MAE |
|---|---|---|---|---|---|---|---|---|
| seasonal naive (lag 168) | 0.4402 (0.021) | 0.5097 | 0.3011 | 1.000 | 0.3565 (0.036) | 0.3531 | 0.2326 | 1.000 |
| same-hour 8-week mean | 0.3508 (0.015) | 0.4075 | 0.2732 | 0.907 | 0.2920 (0.022) | 0.2885 | 0.1894 | 0.814 |
| historical mean | 0.3303 (0.010) | 0.4279 | 0.2732 | 0.907 | 0.2823 (0.022) | 0.2847 | 0.1942 | 0.835 |
| Ridge | 0.3253 (0.009) | 0.3718 | 0.2572 | 0.854 | 0.2475 (0.008) | 0.2437 | 0.1640 | 0.705 |
| Lasso (1-SE) | 0.3292 (0.010) | 0.3766 | 0.2596 | 0.862 | 0.2503 (0.008) | 0.2460 | 0.1653 | 0.711 |
| random forest | 0.3130 (0.008) | 0.3603 | 0.2483 | 0.825 | 0.2353 (0.007) | 0.2291 | 0.1548 | 0.666 |
| **XGBoost** | **0.3068 (0.007)** | **0.3566** | **0.2388** | **0.793** | **0.2275 (0.006)** | **0.2217** | **0.1500** | **0.645** |

FHVHV random forest uses `max_features` 0.33 (changed from 1.0 after the absolute-target tuning check;
requires the updated `results/trees/fhvhv_rf_abs_cv_folds.csv` and 2024 predictions).

MAE in trips per zone-hour, 2024: yellow XGBoost 2.76 vs Ridge 3.12 vs historical mean 4.18;
FHVHV 10.69 vs 12.05 vs 15.81.

## Findings

1. **The ranking is stable, with one exception.** XGBoost < RF < Ridge < Lasso (1-SE) < baselines
   in RMSE on CV and on 2024 for both services; XGBoost beats RF on every CV fold. The
   exception is yellow Ridge vs the historical mean in 2023 CV: close in RMSE (0.325 vs
   0.330; the historical mean wins fold 4) and the historical mean has the *lower* CV MAE
   (0.209 vs 0.212, better on 3/5 folds). Yellow is 61% zeros. On 2024 Ridge wins clearly (0.372 vs 0.428);
   the historical mean under-predicts 2024 by 0.106 (finding 4). The
   2024 gaps are not day-to-day noise: Diebold-Mariano on daily mean squared error
   (Newey-West, 7 lags) rejects equal accuracy for XGBoost against every model (|DM| >= 5.9,
   p < 1e-8); XGBoost beats RF on 79% of 2024 days (yellow) and 99% (FHVHV), Ridge on 96% / 99.7%.
2. **CV predicted 2024 well for FHVHV, not for yellow.** FHVHV 2024 errors are slightly
   *below* CV for every model. Yellow errors rise by about 0.05 for every model, including
   the seasonal naive (0.440 -> 0.510), which has no fitted parameters. In 2024 yellow
   demand grew: mean log1p pickups per zone-hour +0.107 (all hours with an observed target,
   six empty zones excluded; a difference of mean logs, not a percentage), largest in Brooklyn
   (+0.21; Queens +0.10, Bronx +0.09, Manhattan +0.07); annual total pickups +7.7% (feature-
   engineering report). The share of
   zone-hours with 0 trips fell (61% -> 54%) while 1-4 trips rose (19% -> 24%). The model
   ranking and the relative gains are unchanged.
3. **MASE vs relative MAE.** Yellow 2024 MASE is > 1 for every model (XGBoost 1.05) because
   its denominator is the 2023 in-sample naive error (0.228), while 2024 is harder for
   every forecaster. On the same 2024 rows XGBoost's MAE is 21% below the seasonal naive
   (`rel_mae_seasonal` 0.79; FHVHV 0.64). Both are reported.
4. **Level shift shows up as bias.** Historical mean under-predicts yellow 2024 by 0.106
   log points (yellow mean log1p level: +0.107, finding 2). XGBoost -0.030, RF -0.004, Ridge
   +0.007. FHVHV biases are all within +-0.005 for the learned models.
5. **By hour.** All models are worst in the morning ramp for yellow (06-09) and at night
   for FHVHV (01-04, low counts); the gain of the learned models over the historical mean
   is largest at those hours. Among hours of the day, XGBoost's gain over Ridge is largest at
   night (yellow 01:00-02:00: 0.04, e.g. 02:00 0.301 vs 0.341).
6. **By borough.** Among yellow boroughs, XGBoost's gain over Ridge is largest in Manhattan
   (0.324 vs 0.352). FHVHV
   at EWR (almost no pickups) is the one slice where Ridge is clearly worst (0.147 vs
   0.03).
7. **By demand level** (slices on the *actual* value, so low bins favour under- and high
   bins over-prediction by construction). Trees win on 0-trip and 20+ trip hours; for
   yellow 1-19 trips Ridge is best (0.50 vs XGBoost 0.53), the trees have the larger
   negative bias there (-0.34 vs -0.26).
8. **Unusually busy periods.** City-wide busy hours (top 5% of 2024 hours by total
   pickups) are *not* harder than other hours (yellow XGBoost 0.357 vs 0.357; FHVHV 0.207
   vs 0.222). Zone surges
   (zone-hours above the zone's own 95th percentile) are hard for every model and all
   under-predict them (yellow RMSE 0.75-0.79, bias about -0.65; FHVHV 0.26-0.31). For
   yellow surges Ridge is best, for FHVHV surges XGBoost. Holidays: federal holidays are the
   hardest day type (yellow XGBoost 0.400 vs 0.351 on weekdays) and, among day types, the one
   where XGBoost's gain over Ridge is largest (yellow 0.400 vs 0.452; FHVHV 0.266 vs 0.354).
9. **Rain.** Errors rise only slightly with rain in the previous hour (FHVHV XGBoost 0.221
   dry vs 0.241 heavy rain).
