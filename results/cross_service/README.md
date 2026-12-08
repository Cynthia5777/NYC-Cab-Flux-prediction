# Cross-service demand: frozen feature set v1

Adding the other service's lagged demand gives small improvements, rather than a large change in forecast quality. Both Ridge models improve in all five 2023 folds. Yellow XGBoost also improves in five folds and FHVHV XGBoost in four. In 2024, all four models improve slightly, and every day-bootstrap interval excludes zero. For Yellow XGBoost, this holds only once own and cross are trained on the same machine (see [Reproduction](#reproduction-and-the-yellow-xgboost-refit)).

## Controlled comparison

The branch is based on main `27327ad`, and `nyc_flux/` is unchanged. The 40 CV fits and the four cross final fits ran on `790b4f4`. Between the two commits, main changed `nyc_flux/trees.py` only to make `residual=False` the default, and this script already passes `residual=False` explicitly, so those fits stand. `own` uses the default 39-column feature set. `cross` adds `x_lag_1`, `x_lag_24`, and `x_roll_mean_3`. Models use the same frozen parameters, seed 0, folds and preprocessing. XGBoost predicts absolute log1p demand, with a 6,000-round cap, an internal last-two-week holdout and refitting on the complete training window. The two variants can select different stopping counts under that identical rule.

**This measures the incremental value of cross-service demand conditional on v1.** The default `zone_rel_speed` already pools Yellow and FHVHV trips. Therefore `own` is not a strict own-data-only experiment, and this comparison does not isolate the total benefit of all external-service information.

The 2024 own predictions are the team's supplied files, except Yellow XGBoost, whose own model is refitted on this machine (below). Cross models train on all eligible 2023 data. Their final XGBoost counts are fixed to the same absolute-model CV means used by main: 2,023 Yellow and 2,505 FHVHV. Neither hyperparameters nor stopping counts are selected using 2024 outcomes. Input row sets, actual outcomes and all published point metrics were checked before fitting; see [input audit](input_prediction_audit.csv) and [source/input hashes](provenance.json).

## Results

The primary scope excludes zones 2, 103, 104, 105, 110 and 199. `all` includes 263 zones; `busy` uses main's fixed pre-July-2023 definition. All three scopes are in the CSVs. CV means below average the five monthly scores, not pooled prediction rows. Negative differences favor cross.

| Service / model | CV own log RMSE | CV cross log RMSE | Improved folds |
|---|---:|---:|---:|
| Yellow / Ridge | 0.325330 | 0.324969 | 5/5 |
| Yellow / XGBoost | 0.307008 | 0.305960 | 5/5 |
| FHVHV / Ridge | 0.247517 | 0.247286 | 5/5 |
| FHVHV / XGBoost | 0.227516 | 0.227197 | 4/5 |

![Fold differences](figures/cv_cross_difference.png)

| Service / model | 2024 own → cross log RMSE | Difference [95% interval] | Count MAE difference [95% interval] |
|---|---|---|---|
| Yellow / Ridge | 0.371826 → 0.371273 | −0.000553 [−0.000647, −0.000471] | −0.009338 [−0.010991, −0.007633] |
| Yellow / XGBoost (own refitted here) | 0.356997 → 0.356572 | −0.000425 [−0.000673, −0.000236] | −0.004902 [−0.008192, −0.001871] |
| FHVHV / Ridge | 0.243651 → 0.243356 | −0.000295 [−0.000360, −0.000237] | −0.024737 [−0.033776, −0.015867] |
| FHVHV / XGBoost | 0.221686 → 0.221512 | −0.000173 [−0.000238, −0.000116] | −0.027145 [−0.035523, −0.019482] |

Count MAE is trips per zone-hour. Each test comparison matches 2,309,666 zone-hours before scope filtering. We resample the 366 calendar days with replacement 1,000 times, keeping the same sampled days for both models. RMSE is recomputed from summed squared errors and row counts in each resample; count MAE uses summed absolute count errors. This retains within-day spatial/hourly dependence, but does not account for dependence across days, model-training uncertainty or multiple-comparison correction. Intervals are conditional on these fitted predictions.

![Test intervals](figures/test_cross_intervals.png)

In busy zones, Yellow XGBoost improves log RMSE by 0.001067 (95% interval −0.001423 to −0.000768) and count MAE by 0.015 trips (−0.026 to −0.005). All gains are small: at most 0.15% of log RMSE in the primary scope.

### Reproduction and the Yellow XGBoost refit

Ridge own-CV scores reproduce main to numerical precision, and so do FHVHV XGBoost own-CV scores. Yellow XGBoost own-CV scores differ by up to 0.000455 in individual folds (mean +0.000173). The team's Yellow tree models were trained on Linux x86, and FHVHV on a Mac, so the platform is the likely cause. See [per-fold audit](own_cv_reproduction.csv).

The supplied Yellow XGBoost 2024 predictions come from that Linux model. Comparing them with a cross model trained on this Mac would mix the effect of the features with the effect of the platform. So `fit --service yellow` also refits the own Yellow XGBoost 2024 model here, under the same rule as cross: all 2023 data and a fixed 2,023 rounds. The refit scores 0.356997 against 0.356603 for the supplied model (scope excluding the six zones). Its predictions differ by at most 0.54 log. Both numbers are in [own_refit_check.csv](own_refit_check.csv). With the supplied predictions, the difference was −0.000031 and its interval [−0.000247, +0.000153] included zero. With same-machine predictions, it is −0.000425, and the interval excludes zero. The 2023 CV comparison already used paired reruns on one machine. The other three 2024 comparisons use the supplied own files. Those reproduce on this machine, so they were not refitted.

The machine is an Apple M3 Pro running macOS 14.3, with Python 3.12.16, XGBoost 3.4.1 and scikit-learn 1.9.1 ([provenance.json](provenance.json)).

## Same-zone residual correlation

For each own model, using the team's supplied 2024 predictions, join the two services on zone and hour, then correlate their 2024 log residuals, `y - yhat`, separately within each zone. Constant residual series have undefined correlation and are recorded as such, rather than assigned zero. Each zone has 8,782 matched eligible hours. The distribution and borough summaries exclude the six fixed zones; the zone CSV retains their flags for audit.

![Residual correlations](figures/own_residual_correlations.png)

Residual correlation is strongest in Manhattan: the median is 0.325 for Ridge and 0.205 for XGBoost. Other borough medians are smaller; Staten Island is near zero. This is consistent with unmodeled common shocks or shared model errors, but contemporaneous residual correlation alone does not establish that a *lagged* cross-service feature can forecast those shocks. It does not prove causality.

For the separate, already-completed deseasonalized **demand** correlation, cite [PR 10's Figure 09](../../reports/feature_engineering/figs/fig09_yellow_vs_fhvhv.png). That figure and the new residual analysis answer different questions.

## Reproduce and inspect

Place the two supplied files in `results/trees/predictions/{yellow,fhvhv}_test2024.parquet`, install the repository requirements, and run from the repository root:

```bash
python scripts/run_cross_service.py prepare
python scripts/run_cross_service.py fit --service yellow --threads 3
python scripts/run_cross_service.py fit --service fhvhv --threads 3
python scripts/run_cross_service.py summarize
```

Forty CV fits, four final cross fits and one own refit (Yellow XGBoost) completed. `yellow_final_own_refit.csv` records the refit. `*_cv.csv` records stopping counts, time and all scopes; `cv_paired.csv` provides each fold's difference; `cv_summary.csv` counts improved folds. `test2024_paired_bootstrap.csv` contains the full intervals. Local predictions/checkpoints remain ignored under `private/`; no large prediction files or model objects are committed. Fresh-input hashes are checked before resuming fits. Archive prior outputs before changing inputs or model settings.

Verification included exact prediction-key matching, agreement with the team's published 2024 metrics, the per-fold reproduction audit, a synthetic unequal-day-size check for pooled bootstrap RMSE, and an identical-prediction check yielding exactly zero differences and intervals.
