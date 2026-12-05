# Baselines and linear models (feature set v1, 2023 CV)

Produced by `python scripts/run_linear_models.py` (about 45 minutes on 4 cores, most of it the
scikit-learn Lasso benchmark and the near-OLS Lasso fits). Only the 2023 folds are used; the 2024 test year is never loaded.

* **Feature set v1** = `feature_columns()` on `main` after PR 8 (own-service only, no special events, no cross-service).
  Linear models use the same information with exactly redundant encodings removed (`linear_design()`:
  no hour/dow sin-cos, `is_weekend`, `borough`, `trend_3_24`, `month`), numerics median-imputed and standardised,
  `zone_id`, `hour`, `dow`, `weather_type` one-hot; everything fit on each training fold only.
* Alpha is chosen by the mean validation RMSE excluding the six empty zones over the 5 folds. For Lasso we also report
  the **1-SE alpha**: the largest alpha whose mean score is within one standard error (across folds) of the best.
* All scores are on the log1p scale unless the column says "trips". Mean over the 5 folds.

## Yellow

| model | RMSE excl. empty | MAE excl. empty | MAE trips excl. empty | RMSE all 263 | RMSE busy | MASE | MAE / seasonal | train RMSE | fit s (5 folds) |
|---|---|---|---|---|---|---|---|---|---|
| Seasonal naive (lag_168) | 0.4402 | 0.2390 | 3.84 | 0.4352 | 0.5353 | 1.064 | 1.000 | 0.4158 | 0.0 |
| Same-hour 8-week mean | 0.3508 | 0.2215 | 3.34 | 0.3468 | 0.4306 | 0.986 | 0.928 | 0.3332 | 0.0 |
| Last value (lag_1) | 0.4647 | 0.2569 | 4.15 | 0.4594 | 0.6017 | 1.144 | 1.077 | 0.4525 | 0.0 |
| Historical mean (zone x dow x hour) | 0.3309 | 0.2097 | 3.53 | 0.3271 | 0.4135 | 0.934 | 0.879 | 0.2971 | 0.4 |
| Ridge (CV-best alpha) | 0.3273 | 0.2138 | 2.88 | 0.3238 | 0.3938 | 0.957 | 0.900 | 0.3137 | 37.4 |
| Lasso (CV-best alpha) | 0.3273 | 0.2138 | 2.88 | 0.3238 | 0.3938 | 0.957 | 0.900 | 0.3137 | 136.2 |
| Lasso (1-SE alpha) | 0.3314 | 0.2146 | 3.03 | 0.3277 | 0.4037 | 0.957 | 0.901 | 0.3171 | 37.6 |
| Ridge, one-hot zone/time/weather only | 0.5753 | 0.4191 | 9.36 | 0.5699 | 0.8887 | 1.887 | 1.778 | 0.5637 | 13.7 |

## FHVHV

| model | RMSE excl. empty | MAE excl. empty | MAE trips excl. empty | RMSE all 263 | RMSE busy | MASE | MAE / seasonal | train RMSE | fit s (5 folds) |
|---|---|---|---|---|---|---|---|---|---|
| Seasonal naive (lag_168) | 0.3565 | 0.2361 | 18.47 | 0.3530 | 0.3525 | 1.047 | 1.000 | 0.3373 | 0.0 |
| Same-hour 8-week mean | 0.2920 | 0.1914 | 14.86 | 0.2891 | 0.2887 | 0.850 | 0.813 | 0.2742 | 0.0 |
| Last value (lag_1) | 0.3906 | 0.2756 | 20.05 | 0.3866 | 0.3877 | 1.221 | 1.177 | 0.3896 | 0.0 |
| Historical mean (zone x dow x hour) | 0.2837 | 0.1909 | 15.14 | 0.2808 | 0.2811 | 0.847 | 0.812 | 0.2508 | 0.4 |
| Ridge (CV-best alpha) | 0.2493 | 0.1685 | 12.06 | 0.2474 | 0.2455 | 0.755 | 0.725 | 0.2424 | 36.0 |
| Lasso (CV-best alpha) | 0.2493 | 0.1685 | 12.06 | 0.2474 | 0.2455 | 0.755 | 0.725 | 0.2424 | 135.5 |
| Lasso (1-SE alpha) | 0.2525 | 0.1701 | 12.08 | 0.2503 | 0.2488 | 0.760 | 0.730 | 0.2443 | 39.2 |
| Ridge, one-hot zone/time/weather only | 0.4481 | 0.3252 | 29.60 | 0.4494 | 0.4458 | 1.483 | 1.426 | 0.4460 | 12.8 |

## Effect of the regularisation parameter

Mean validation RMSE (excl. empty) of Ridge for alpha = 0.001: 0.3273 / 1000: 0.3276 / 10000: 0.3296 / 100000: 0.3416 / 1e+06: 0.4043 (yellow) and 0.001: 0.2493 / 1000: 0.2496 / 10000: 0.2512 / 100000: 0.2638 / 1e+06: 0.3478 (FHVHV).
With ~1.2-1.8 million training rows and 325 columns (n >> p), shrinkage buys no accuracy: the curve is flat
up to alpha ~ 1e3 and only rises when the penalty starts to fight the data. Regularisation matters here for the
**coefficients**, not the forecasts (see `figures/*_coef_paths.png`): at small alpha, collinear features get offsetting
coefficients (yellow: `roll_mean_3` -0.29 against `lag_1..3` +0.29/+0.15/+0.06; `nbr_lag_1` -0.06 against `nbr_wlag_1` +0.30);
by alpha ~ 1e4 Ridge has removed the sign flips at +0.7% RMSE (yellow).

Lasso behaves the same: CV picks the smallest alpha (essentially OLS). The 1-SE alpha
(yellow 0.0032, FHVHV 0.001) keeps
the stable core (`same_hour_8wk_mean`, `lag_1`, `lag_24`, `lag_168`, `roll_mean_24`, `zone_rel_speed`, ...; see
`*_lasso_selection.csv`, "selected in k of 5 folds") and drops the redundant ones (`roll_mean_3`, `lag_3`, `nbr_roll_mean_3`,
`drop_sum_3` and most weather for yellow). Caveat: it also sets almost all one-hot coefficients to zero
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
19 zero eigenvalues out of 347,
the linear design 6 of 325
(the remaining ones: each one-hot block sums to the intercept, plus `is_snow` / `weather_type`=snow, and
`holiday_eve_period`, which is always 0 in Jan-Oct training data). Ridge with any alpha > 0 is well defined
regardless; dedup and no-dedup Ridge give the same CV RMSE (0.3273 vs 0.3274 yellow), confirming that collinearity
hurts interpretation, not prediction.

## Solver benchmark (yellow, fold 5: 1.81 M training rows, 325 columns)

| model | solver | fit time (s) | training objective | val. RMSE excl. empty | note |
|---|---|---|---|---|---|
| ridge | gram + cholesky (ours) | 1.1 | 180063 | 0.3341 | Gram 1.1s + solve 1.6ms; 31-alpha path 13.5ms after Gram |
| ridge | sklearn Ridge solver=auto | 18.0 | 794649 | 0.6989 |  |
| ridge | sklearn Ridge solver=lsqr | 9.1 | 180159 | 0.3341 |  |
| ridge | sklearn Ridge solver=sparse_cg | 18.1 | 794649 | 0.6989 |  |
| ridge | sklearn Ridge solver=sag | 18.2 | 794649 | 0.6989 |  |
| lasso | gram + coordinate descent (ours) | 4.3 | 0.0497865 | 0.3341 | Gram 1.1s + CD 3.21s (5000 sweeps) |
| lasso | sklearn Lasso (default cd, max_iter=1000) | 190.1 | 0.0498205 | 0.3341 | n_iter=1000; Objective did not converge. You might want to increase the number of iteratio |

* Our Ridge: one pass to build the Gram matrix (~1 s: BLAS on the dense numeric block, sparse products on the one-hot
  block), then 1-2 ms per alpha; a 31-alpha path costs ~14 ms after the Gram. It reaches the lowest objective.
* scikit-learn's default `solver="auto"` (and `sparse_cg`, `sag`) stops at a far worse solution on this sparse,
  rank-deficient design (objective x4.4, validation RMSE 0.70) without any warning. `lsqr` matches our solution
  but needs ~9 s per alpha. `saga`, `cholesky` and `svd` do not support an intercept with sparse input.
* Our Lasso: coordinate descent on the 325 x 325 Gram matrix (cost per sweep independent of n), warm-started along the path.
  scikit-learn's `Lasso` runs coordinate descent over the 1.8 M rows and hits its 1000-iteration cap without converging
  after ~3 minutes for a single alpha.
* Correctness check: on a one-month sample our Ridge matches `Ridge(solver="lsqr", tol=1e-10)` and our Lasso satisfies the
  KKT conditions to 1e-7 (alpha = 1e-3) and matches scikit-learn's coefficients where scikit-learn converges.

## Error breakdown

`*_<model>_breakdown_{borough,hour,demand_level,busy,fold}.csv` for the best linear model (excl. empty zones), and the
seasonal-naive breakdowns for comparison. Yellow: the linear model beats last week by 20-28% in MAE on zone-hours with
1+ trips, but is worse on zero-trip hours (MAE x1.17) and in Staten Island, because it predicts small positive values
where last week was exactly 0. Zone-specific surges (`zone_busy`: above the zone's own 95th percentile) remain hard
(RMSE 0.73 yellow).

## Figures

* `figures/<service>_alpha_paths.png`: validation RMSE vs alpha (mean +- sd over folds) for Ridge (with/without dedup) and
  Lasso, with the number of non-zero Lasso coefficients.
* `figures/<service>_coef_paths.png`: coefficient paths of the main numeric features (fold 5).
* `figures/<service>_feature_correlation.png`: correlation matrix of the numeric features.
