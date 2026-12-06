# Baselines and linear models (feature set v1, 2023 CV)

Produced by `python scripts/run_linear_models.py` (about 45 minutes on 4 cores, most of it the
scikit-learn Lasso benchmark and the near-OLS Lasso fits). Only the 2023 folds are used (no purge gap, folds exactly as in the brief); the 2024 test year is never loaded.

* **Feature set v1** = `feature_columns()` on `main` after PR 10: 39 columns, own-service only, no special events, no
  cross-service. The same set is used by every model (baselines, linear, random forest, XGBoost).
  Linear models use the same information with exactly redundant encodings removed (`linear_design()`:
  no hour/dow sin-cos, `is_weekend`, `borough`, `trend_3_24`, `month`), numerics median-imputed and standardised,
  `zone_id`, `hour`, `dow`, `weather_type` one-hot; everything fit on each training fold only.
* Alpha is chosen by the mean validation RMSE excluding the six empty zones over the 5 folds. For Lasso we also report
  the **1-SE alpha**: the largest alpha whose mean score is within one standard error (across folds) of the best.
* All scores are on the log1p scale unless the column says "trips". Mean over the 5 folds.

## Yellow

| model | RMSE excl. empty | MAE excl. empty | MAE trips excl. empty | RMSE all 263 | RMSE busy | MASE | MAE / seasonal | train RMSE | fit s (5 folds) |
|---|---|---|---|---|---|---|---|---|---|
| Seasonal naive (lag_168) | 0.4402 | 0.2390 | 3.84 | 0.4352 | 0.5353 | 1.063 | 1.000 | 0.4160 | 0.0 |
| Same-hour 8-week mean | 0.3508 | 0.2215 | 3.34 | 0.3468 | 0.4306 | 0.986 | 0.928 | 0.3334 | 0.0 |
| Last value (lag_1) | 0.4647 | 0.2569 | 4.15 | 0.4594 | 0.6017 | 1.143 | 1.077 | 0.4527 | 0.0 |
| Historical mean (zone x dow x hour) | 0.3303 | 0.2094 | 3.51 | 0.3265 | 0.4125 | 0.932 | 0.878 | 0.2977 | 0.4 |
| Ridge (CV-best alpha) | 0.3253 | 0.2124 | 2.77 | 0.3218 | 0.3885 | 0.950 | 0.895 | 0.3130 | 36.0 |
| Lasso (CV-best alpha) | 0.3253 | 0.2125 | 2.77 | 0.3218 | 0.3886 | 0.950 | 0.895 | 0.3130 | 136.5 |
| Lasso (1-SE alpha) | 0.3292 | 0.2136 | 2.95 | 0.3255 | 0.3979 | 0.953 | 0.897 | 0.3164 | 36.7 |
| Ridge, one-hot zone/time/weather only | 0.5751 | 0.4188 | 9.36 | 0.5697 | 0.8886 | 1.884 | 1.776 | 0.5636 | 12.6 |

## FHVHV

| model | RMSE excl. empty | MAE excl. empty | MAE trips excl. empty | RMSE all 263 | RMSE busy | MASE | MAE / seasonal | train RMSE | fit s (5 folds) |
|---|---|---|---|---|---|---|---|---|---|
| Seasonal naive (lag_168) | 0.3565 | 0.2361 | 18.47 | 0.3530 | 0.3525 | 1.048 | 1.000 | 0.3371 | 0.0 |
| Same-hour 8-week mean | 0.2920 | 0.1914 | 14.86 | 0.2891 | 0.2887 | 0.850 | 0.813 | 0.2743 | 0.0 |
| Last value (lag_1) | 0.3906 | 0.2756 | 20.05 | 0.3866 | 0.3877 | 1.222 | 1.177 | 0.3894 | 0.0 |
| Historical mean (zone x dow x hour) | 0.2823 | 0.1900 | 15.06 | 0.2795 | 0.2797 | 0.844 | 0.808 | 0.2514 | 0.3 |
| Ridge (CV-best alpha) | 0.2475 | 0.1668 | 11.86 | 0.2456 | 0.2437 | 0.748 | 0.719 | 0.2412 | 37.9 |
| Lasso (CV-best alpha) | 0.2475 | 0.1668 | 11.86 | 0.2456 | 0.2437 | 0.748 | 0.719 | 0.2412 | 139.6 |
| Lasso (1-SE alpha) | 0.2503 | 0.1681 | 11.86 | 0.2482 | 0.2466 | 0.752 | 0.722 | 0.2430 | 38.5 |
| Ridge, one-hot zone/time/weather only | 0.4478 | 0.3250 | 29.59 | 0.4491 | 0.4455 | 1.483 | 1.425 | 0.4459 | 13.2 |

## Effect of the regularisation parameter

Mean validation RMSE (excl. empty) of Ridge for alpha = 0.001: 0.3253 / 1000: 0.3255 / 10000: 0.3274 / 100000: 0.3396 / 1e+06: 0.4023 (yellow) and 0.001: 0.2475 / 1000: 0.2476 / 10000: 0.2491 / 100000: 0.2617 / 1e+06: 0.3453 (FHVHV).
With ~1.1-1.9 million training rows and 326 columns (n >> p), shrinkage buys no accuracy: the curve is flat
up to alpha ~ 1e3 and only rises when the penalty starts to fight the data. Regularisation matters here for the
**coefficients**, not the forecasts (see `figures/*_coef_paths.png`): at small alpha, collinear features get offsetting
coefficients (yellow: `roll_mean_3` -0.24 against `lag_1..3` +0.29/+0.14/+0.06; `nbr_roll_mean_3` -0.22 against `nbr_wlag_1` +0.27);
by alpha ~ 1e4 Ridge has removed the sign flips at +0.6% RMSE (yellow).

Lasso behaves the same: CV picks the smallest alpha (essentially OLS). The 1-SE alpha
(yellow 0.0056, FHVHV 0.001) keeps
the stable core (`same_hour_8wk_mean`, `lag_1`, `lag_24`, `lag_168`, `roll_mean_24`, `nbr_anom_3h`, `zone_rel_speed`, ...; see
`*_lasso_selection.csv`, "selected in k of 5 folds") and drops the redundant ones (yellow: `roll_mean_3`, `lag_3`, `nbr_lag_1`, `nbr_roll_mean_3`, `anom_3h`,
`drop_sum_3`, all holidays and weather except `temp_c` in 2 folds; FHVHV drops far fewer: `roll_mean_3`, `lag_2`,
`drop_sum_3`, `precip_3h_mm`, two holiday flags). The new `nbr_anom_3h` is kept in 5/5 folds for both services. Caveat: it also sets almost all one-hot coefficients to zero
(yellow 299/299,
FHVHV 288/299): a 0/1 dummy of one zone
has a tiny variance, so on the standardised scale it needs a large coefficient and pays a large L1 price. Zone and time
effects are then carried by `same_hour_8wk_mean`, which already encodes each zone's weekly profile.

The brief's minimal design (one-hot zone, hour, day, holidays and weather, no lags) reaches only
0.575 (yellow) / 0.448 (FHVHV): almost all of the linear model's skill comes from the lag / rolling features.

## Collinearity

`*_vif.csv`: VIF of the numeric features on fold-5 training rows. With all v1 columns, `trend_3_24`, `roll_mean_3` and
`roll_mean_24` have infinite VIF (exact identity); after dedup the largest are `roll_mean_3` (619 yellow / 829 FHVHV),
`nbr_lag_1` / `nbr_wlag_1` (~400 yellow), `lag_1..3` (75-125), `same_hour_8wk_mean` (~65); weather, holidays and
`zone_rel_speed` are ~1-3. Gram matrix (200k-row sample): v1 with every encoding has
19 zero eigenvalues out of 348,
the linear design 6 of 326
(the remaining ones: each one-hot block sums to the intercept, plus `is_snow` / `weather_type`=snow, and
`holiday_eve_period`, which is always 0 in Jan-Oct training data). Ridge with any alpha > 0 is well defined
regardless; dedup and no-dedup Ridge give the same CV RMSE (0.3253 vs 0.3254, yellow), confirming that collinearity
hurts interpretation, not prediction.

## Solver benchmark (yellow, fold 5: 1.85 M training rows, 326 columns)

| model | solver | fit time (s) | training objective | val. RMSE excl. empty | note |
|---|---|---|---|---|---|
| ridge | gram + cholesky (ours) | 1.1 | 184009 | 0.3308 | Gram 1.1s + solve 1.4ms; 31-alpha path 92.1ms after Gram |
| ridge | sklearn Ridge solver=auto | 5.3 | 184067 | 0.3310 |  |
| ridge | sklearn Ridge solver=lsqr | 7.3 | 184034 | 0.3308 |  |
| ridge | sklearn Ridge solver=sparse_cg | 5.6 | 184067 | 0.3310 |  |
| ridge | sklearn Ridge solver=sag | 5.7 | 184067 | 0.3310 |  |
| lasso | gram + coordinate descent (ours) | 4.4 | 0.0496545 | 0.3308 | Gram 1.1s + CD 3.34s (5000 sweeps) |
| lasso | sklearn Lasso (default cd, max_iter=1000) | 329.9 | 0.049662 | 0.3308 | n_iter=1000; Objective did not converge. You might want to increase the number of iteratio |

* Our Ridge: one pass to build the Gram matrix (~1 s: BLAS on the dense numeric block, sparse products on the one-hot
  block), then 1-2 ms per alpha; a 31-alpha path costs ~0.1 s after the Gram. It reaches the lowest objective.
* scikit-learn's Ridge solvers (`auto`, `lsqr`, `sparse_cg`, `sag`) all reach the optimum (objective within 0.05%)
  in 5.5-7.5 s per alpha. **Precision matters:** an earlier version of `make_preprocessor` produced float32 one-hot
  columns; scikit-learn then solved in float32 and `auto` / `sparse_cg` / `sag` stopped far from the optimum without any
  warning (objective x2.5, validation RMSE 0.53 instead of 0.33; a tighter `tol` made it worse, since float32 cannot reach it).
  The preprocessor now outputs float64. Our Gram solvers always accumulate in float64.
  `saga`, `cholesky` and `svd` do not support an intercept with sparse input.
* Our Lasso: coordinate descent on the 326 x 326 Gram matrix (cost per sweep independent of n), warm-started along the path.
  scikit-learn's `Lasso` runs coordinate descent over the 1.8 M rows and hits its 1000-iteration cap without converging
  after 3-5 minutes for a single alpha.
* Correctness check: on a one-month sample our Ridge matches `Ridge(solver="lsqr", tol=1e-10)` and our Lasso satisfies the
  KKT conditions to 1e-7 (alpha = 1e-3) and matches scikit-learn's coefficients where scikit-learn converges.

## Error breakdown

`*_<model>_breakdown_{borough,hour,demand_level,busy,fold}.csv` for the best linear model (excl. empty zones), and the
seasonal-naive breakdowns for comparison. Yellow: the linear model beats last week by 21-30% in MAE on zone-hours with
1+ trips, but is worse on zero-trip hours (MAE x1.17) and in Staten Island, because it predicts small positive values
where last week was exactly 0. Zone-specific surges (`zone_busy`: above the zone's own 95th percentile) remain hard
(RMSE 0.72 yellow).

## Figures

* `figures/<service>_alpha_paths.png`: validation RMSE vs alpha (mean +- sd over folds) for Ridge (with/without dedup) and
  Lasso, with the number of non-zero Lasso coefficients.
* `figures/<service>_coef_paths.png`: coefficient paths of the main numeric features (fold 5).
* `figures/<service>_feature_correlation.png`: correlation matrix of the numeric features.

## Interpretable linear regression ("normal level + deviations")

`python scripts/interpretable_linear.py`. The full Ridge is the most accurate, but its lag / rolling / neighbour
features are collinear (VIF up to ~800), so single coefficients can't be read. The same information re-expressed
relative to the zone's normal level `L = same_hour_8wk_mean` gives a 10-feature model with VIF <= 1.4 (yellow) / 1.6
(FHVHV), every coefficient significant at 5% with zone-clustered standard errors, and signs stable in all 5 folds:

| | yellow | FHVHV |
|---|---|---|
| CV RMSE excl. empty (full Ridge) | 0.3278 (0.3253, +0.8%) | 0.2531 (0.2475, +2.3%) |

Features: `level_8wk` = L; `dev_lag1/24/168` = lag - L; `nbr_anom_3h`; `nbr_trend` = `nbr_wlag_1 - nbr_roll_mean_3`;
`zone_rel_speed`; `precip_mm`; `temp_c`; plus `holiday_federal` (yellow) or `anom_3h` (FHVHV). The candidate not
significant for a service was dropped (yellow `anom_3h`, p = 0.77; FHVHV `holiday_federal`, p = 0.19).
`interpretable_<service>_ols.csv` holds OLS coefficients (per sd and raw), clustered SE, t, p and VIF (fit on fold-5
training rows, Jan-Oct 2023); `interpretable_<service>_coef_folds.csv` the coefficient in each fold;
`interpretable_<service>_cv.csv` the fold scores; `interpretable_<service>_fit.csv` the R^2.

| R^2 | yellow | FHVHV |
|---|---|---|
| OLS, training (fold-5 rows, all zones) | 0.959 | 0.972 |
| within-zone, training | 0.732 | 0.862 |
| CV validation, excl. empty zones (5-fold mean) | 0.957 | 0.965 |
| within-zone, CV validation | 0.720 | 0.853 |

Ordinary R^2 is dominated by differences between zones (a busy zone vs. an empty one), so it is close to 1 for
every model and hardly separates them (seasonal naive 0.92, historical mean 0.956, full Ridge 0.957 for yellow).
The within-zone R^2 (sum of squares around each zone's own mean in the denominator) measures how much of each zone's
variation over time is explained. The raw coefficient of `level_8wk` is 1.00 for both services:
a change in the normal level passes one-for-one into the forecast.
