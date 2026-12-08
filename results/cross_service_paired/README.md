# Own-service (39 features) vs cross-service (42 features)

Scripts: `scripts/cross_service_paired/`. Main's files are untouched; everything here is new. `scripts/cross_service_paired/run_all.sh` reruns the whole pipeline.
Separate from the `pr4/cross-service` branch (`results/cross_service/`): that experiment uses Ridge, fixes the cross XGBoost
test rounds to the own-service counts and scores 2024 against the team's supplied own predictions; here every own/cross pair
(OLS, Lasso 1-SE, XGBoost, CV and test) is rerun on one machine, with test rounds from each feature set's own 5-fold CV.
Cross-service features: `x_lag_1`, `x_lag_24`, `x_roll_mean_3` (other service's log1p pickups; yellow <- FHVHV, FHVHV <- yellow).
Same feature table, rows, folds (5 expanding folds Jul-Nov 2023 + train 2023 / test 2024) and settings as Main.
Main score scope: excluding the six empty zones. Run on 2 CPU cores / 7 GB.

## Status

| part | status |
|---|---|
| correlations (2023, 8,675 eligible hours, 257 zones) | complete |
| OLS (alpha = 0, min-norm pseudo-inverse on the shared Gram matrix), 5-fold CV + 2024 test | complete |
| Lasso, Main's 1-SE alpha (yellow 0.00562, FHVHV 0.001), 5-fold CV + 2024 test | complete |
| XGBoost (Main's tuned params, absolute target, early stopping cap 6000), 5-fold CV + 2024 test | complete |
| Ridge / RF cross-service | not run (by plan) |

## Figures

Made by `scripts/cross_service_paired/plot_figures.py` from the CSVs in this folder.

![Lagged correlation](figures/fig1_lagged_correlation.png)

Deseasonalized yellow vs FHVHV correlation by lag: strong city-wide (0.70 at a one-hour lag), close to zero within zones (median 0.05).

![Fold differences](figures/fig2_fold_differences.png)

Cross minus own log RMSE per CV fold and on the 2024 test (below 0 = cross-service features help).

![Relative improvement](figures/fig3_relative_improvement.png)

Relative improvement of all five metrics, five-fold CV mean and 2024 test.

![Cross coefficients](figures/fig4_cross_coefficients.png)

OLS and Lasso (1-SE) coefficients of the three cross-service features on standardized inputs, one dot per CV fold.

## Files

* `correlations_summary.csv`, `correlations_lagged_deseasonalized.csv` (k > 0: FHVHV leads yellow), `correlations_per_zone_*.csv`
* `<service>_linear_folds.csv`, `<service>_xgb_folds.csv`: one row per (model, features, fold); log MAE / RMSE / MASE and raw (trips) MAE / RMSE, scopes `excl_empty` and `all`
* `<service>_lasso_cross_coefs.csv`, `summary_cross_coefficients.csv`: coefficients of the three x_* features (standardised and per log1p unit), non-zero frequency
* `summary_own_vs_cross_{excl_empty,all}.csv`: means, relative improvement `(own - cross) / own`, folds where cross is better
* `xgb_importance.csv`: XGBoost total-gain shares per (service, features, fold)
* `figures/`: the four figures above
* `run_log.txt`: per-run log lines (warnings removed)
* per-run predictions (`xgb_pred_*.npy`) are written locally and git-ignored

## Notes

* Two MASE columns. `mase_excl_empty` = excl-empty MAE / in-sample seasonal-naive MAE on the excl-empty training rows.
  `mase_main_excl_empty` = excl-empty MAE / all-zone in-sample naive MAE: the convention of `results/evaluation/` on main
  (about 2% higher, because the six empty zones have zero naive error). Own-vs-cross relative improvements are identical under both.
* Raw scale = expm1 of the log1p forecast, no bias correction (as in Main).
* Reproduction: own-service OLS / Lasso match Main to 5 decimals. XGBoost own-service differs from Main by up to ~0.0005 per fold
  (same XGBoost 3.4.1, but x86_64 with 2 threads here vs Apple M3 Pro arm64 with 11 threads for main;
  different float summation order -> different trees and early-stopping rounds); test 2024: yellow 0.3566 = Main, FHVHV 0.2215 vs 0.2217. All own/cross XGBoost
  comparisons are paired runs on this machine.
* Final XGBoost rounds = mean early-stopping round of the 5 CV folds of the same feature set:
  yellow own 1790 / cross 1872, FHVHV own 2523 / cross 2497.
* Lasso zeros verified with the KKT condition (`kkt_check.py`, fold 5).
* Data-source caveat: `zone_rel_speed` (in both feature sets) pools yellow + FHVHV trips, and `imputed` flags rows reading the other
  service's recording gaps, so the "own-service" model already carries a little cross-service information.
