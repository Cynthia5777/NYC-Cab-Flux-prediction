# Random forest and XGBoost (feature set v1, 39 columns)

Code: `nyc_flux/trees.py` (estimators), `scripts/run_tree_models.py` (stages),
`scripts/analyze_tree_errors.py` (error slices). Same folds as every other model:
5 expanding monthly folds (validate Jul-Nov 2023), no purge gap; final model
trained once on all of 2023 and scored once on 2024. Main score: RMSE of
log1p(pickups) excluding the six empty zones; all-263-zone and busy-zone scores
are in the CSVs.

## Protocol

1. **Tuning on a fixed 20% subsample** (stratified by zone x month, seed 0;
   validation months always scored in full).
   * XGBoost (`tree_method="hist"`, native categorical zone/borough/weather type,
     early stopping on the last two weeks of each training window):
     one-factor sweeps for 8 hyperparameters, extended past edge optima
     (`figures/xgb_sweeps.png`), then a random search re-centred on the sweep
     results (`*_xgb_search.csv`). Shallow, strongly regularised trees win.
   * RF: sweeps of `max_features`, `min_samples_leaf`, `max_samples`, then the
     `n_estimators` plateau (`figures/rf_tuning.png`). For each parameter the
     cheapest value within 0.0005 RMSE of the best is used.
2. **Full-data 5-fold CV** of the tuned models, residual target
   (`y - same_hour_8wk_mean`) and absolute target. XGBoost cap 6000 rounds, every
   fold converged (`cap2000/` keeps the first run, which hit a 2000 cap).
   FHVHV RF is memory-capped at `min_samples_leaf=8` in CV and test alike.
3. **Target chosen on 2023 CV only** (`TARGET_DECISION.md`): absolute target,
   better in 20/20 model x service x fold comparisons.
4. **Feature-group ablation** (XGBoost, full data, learning rate 0.1 for speed;
   relative changes only): `*_ablation.csv`, `figures/*_ablation.png`.
5. **2024 test**, once: `*_test2024.csv`, monthly bias
   `*_test2024_monthly.csv` / `figures/test2024_monthly_bias.png`, error slices
   vs Ridge `*_error_slices_test2024.csv` / `figures/*_error_slices_test2024.png`.

Tuned settings: `*_xgb_params.json`, `*_rf_params.json`.

| | yellow | FHVHV |
|---|---|---|
| XGBoost | lr 0.047, depth 5, mcw 7.9, subsample 0.58, colsample 0.68, lambda 0.21, alpha 4.3, gamma 0.15; 2,023 rounds (abs) | lr 0.035, depth 7, mcw 48, subsample 0.83, colsample 0.50, lambda 25, alpha 3.3, gamma 0.14; 2,505 rounds (abs) |
| RF | 150 trees, max_features 0.5, min_samples_leaf 10, max_samples 0.5 | 150 trees, max_features 1.0, min_samples_leaf 8 (memory cap; tuned 3), max_samples 0.8 |

## Which files come from which target

The final models use the **absolute** target (`TARGET_DECISION.md`). Several outputs
were written earlier by the **residual**-target runs (`y - same_hour_8wk_mean`), which
are not part of the results:

* Removed: the 2023 CV error breakdowns (`*_{xgb,rf}_breakdown_{borough,hour,demand_level,busy,fold}.csv`).
  They were computed from the residual-target out-of-fold predictions; the absolute-target
  CV runs saved only fold-level scores (`*_abs_cv_folds.csv`). Error breakdowns of the
  final models are reported on the 2024 test in `results/evaluation/test2024_breakdown.csv`.
* Kept as the documented target comparison: `*_{xgb,rf}_cv_folds.csv` and the `xgb` / `rf`
  rows of `*_cv_summary.csv` (residual target) next to the `*_abs` files and rows.
* Residual target, to be read with that caveat: `*_importance.csv` / `figures/*_importance.png`
  (fold 5), `*_ablation.csv` / `figures/*_ablation.png`, `*_xgb_fold5_holdout_curve.csv`.
  In particular the permutation importance of `same_hour_8wk_mean` is inflated, because the
  residual model adds it back as the base of every prediction.

## Results (RMSE log1p, excluding empty zones; CV = mean of 5 folds; baselines and linear CV from results/linear)

| model | yellow CV 2023 | yellow test 2024 | FHVHV CV 2023 | FHVHV test 2024 |
|---|---|---|---|---|
| seasonal naive (lag 168) | 0.4402 | 0.5097 | 0.3565 | 0.3531 |
| same-hour 8-week mean | 0.3508 | 0.4075 | 0.2920 | 0.2885 |
| historical mean | 0.3303 | 0.4279 | 0.2823 | 0.2847 |
| Ridge | 0.3253 | 0.3718 | 0.2475 | 0.2437 |
| Lasso (1-SE) | 0.3292 | 0.3766 | 0.2503 | 0.2460 |
| RF | 0.3130 | 0.3603 | 0.2387 | 0.2332 |
| **XGBoost** | **0.3068** | **0.3566** | **0.2275** | **0.2217** |

MAE in trips per zone-hour on 2024: yellow XGBoost 2.76 vs Ridge 3.12; FHVHV
10.69 vs 12.05.

## Findings

* XGBoost is best on both services in CV and on 2024; RF is second.
* The `rolling` group (same-hour mean, rolling means, `anom_3h`) dominates the
  ablation (+0.023 RMSE when dropped); `lags` add little *unique* information
  because rolling means carry most of it. Dropping `weather` improves CV by
  ~0.001 in 5/5 folds on both services (weather at t-1 is already reflected in
  the lags); main results keep v1 unchanged, as this was seen after the fact.
* Trees gain most over Ridge on holidays (federal holiday early morning:
  -0.12 RMSE yellow), zero-demand hours and the busiest zones; they lose on
  zone-level surges (yellow) and on 1-19 trip hours.
* Yellow 2024 demand is ~11% higher (log level +0.107) than 2023. XGBoost
  under-predicts yellow by about 0.03-0.05 log points in most months (Ridge and
  RF stay near 0): trees fitted on absolute levels, with zone splits encoding
  2023 levels, do not pass the level shift through fully. FHVHV (+0.043) shows
  no such bias. A residual or level-normalised target would address this but
  was not chosen (2023 CV favoured the absolute target); report as a limitation.
