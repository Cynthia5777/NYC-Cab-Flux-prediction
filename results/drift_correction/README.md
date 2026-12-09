# Correcting the 2023 -> 2024 drift (yellow and FHVHV)

**This is an extension. The main results remain the models trained once on 2023;
nothing here changes them.** Monthly retraining trains on 2024 data, which is a
different protocol from the main 2024 test.

Code: `scripts/drift_correction.py` (predictions, corrections, metrics, figures),
`scripts/drift_dispatch.py` (dispatch LP; needs `scripts/run_dispatch.py` from PR 17).
Drift diagnosis (PSI, borough drift, baseline bias): `scripts/eda/dq_drift.py`,
statistics `reports/feature_engineering/dq_drift_stats.json`, figures
`reports/feature_engineering/figs/fig15_drift_borough.png` to `fig18_drift_psi.png`,
report `reports/feature_engineering/feature_engineering_report.pdf`.

## Problem

The final models are trained once on 2023 and scored on all of 2024. Yellow total
pickups grew 7.7% from 2023 to 2024 (37.6M -> 40.5M); the mean log1p pickups per
zone-hour rose by +0.107 (a difference of mean logs, not a percentage;
`results/trees/README.md`). The absolute-target XGBoost (`xgb_abs`) has a mean bias
of -0.030 on yellow 2024, -0.006 to -0.048 by month; Ridge (+0.007) and RF (-0.004)
stay near zero. FHVHV (mean log level +0.043, total +3.0%) has no such bias.

## Three ways to handle drift, compared head to head

| | what changes | when it is decided | cost |
|---|---|---|---|
| **Residual target** (tested during model selection, not used in the final models; `XGBFlux(residual=True)`) | the *model*: trees learn `y - same_hour_8wk_mean` instead of `y`, so the level is carried by a moving baseline | once, at training (2023) | one fit |
| **Online bias correction** (new) | nothing in the model; a correction layer adds the trailing mean of *realized* errors to each forecast | every hour, from errors already observed | negligible (< 1 s/year) |
| **Monthly rolling retraining** (new) | the training data: refit every month on all data up to the previous month | monthly | 11 extra full fits |

The residual target changes the model in advance, so that a moving baseline
carries level shifts. Bias correction leaves the model unchanged and subtracts the
error it has recently made; rolling retraining lets the trees see 2024 data. The
residual-target row on 2024 is an after-the-fact comparison.

## Method

**Online bias correction.** Residual `e = y - yhat` (log1p). The forecast for hour
`ts` is issued at `ts`; the outcomes of target hours up to `ts - 1h` are known
then, so the correction uses residuals of hours `ts - W .. ts - 1h` only (never the
hour itself). Three levels: global, borough, zone. The zone-level correction is
shrunk toward the borough mean:
`c_zone = (sum of zone residuals in window + k * c_borough) / (n_zone + k)`,
where `k` is a number of pseudo-hours. Empty zones are neither used nor corrected.
Grid: windows 24 h - 8 weeks, `k` in {24, 168, 672, 2688}.

**Chosen on 2023 only.** Two 2023 analogues of the two 2024 deployments:
* static model + correction: the fold-1 model (trained Jan-Jun 2023) predicts
  Jul-Nov 2023 without retraining (`cvstatic`);
* rolling model + correction: the 5 CV folds, i.e. each month of Jul-Nov 2023
  predicted by a model trained up to the end of the previous month (`cv`).
The method with the lowest RMSE (excl. empty zones) on that stream is applied
unchanged to 2024.

**Monthly rolling retraining.** For each month m of Feb-Dec 2024: train on all
rows from the 2023 warm-up week to the end of month m-1, predict month m.
January is the static model (trained on all of 2023). Same tuned parameters
(`results/trees/{service}_xgb_params.json`), absolute target, and the same fixed
number of rounds as `stage_final` (yellow 2,023, FHVHV 2,505). Ridge: same alpha
from `results/linear/meta.json`.

**Evaluation on 2024.** RMSE of log1p (excl. empty zones = main; all; busy),
MAE (log and trips per zone-hour), mean bias, bias by month and borough. 95%
intervals for differences by resampling the 366 days of 2024 with replacement
(1,000 draws; keeps within-day dependence).

## Results on 2024 (RMSE of log1p excluding the six empty zones unless noted)

XGBoost (`xgb_abs`, the final model; log MAE = MAE of log1p):

| | yellow RMSE | yellow log MAE | yellow mean bias | yellow MAE (trips) | FHVHV RMSE | FHVHV log MAE | FHVHV mean bias | FHVHV MAE (trips) | extra compute |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| trained once on 2023 (main result) | 0.3566 | 0.2388 | -0.030 | 2.762 | 0.2217 | 0.1500 | +0.002 | 10.69 | - |
| residual target, trained once | 0.3571 | 0.2388 | -0.030 | 2.782 | 0.2226 | 0.1506 | +0.004 | 10.77 | - |
| + online bias correction | 0.3535 | 0.2476 | +0.001 | 2.768 | 0.2214 | 0.1497 | -0.000 | 10.67 | < 0.2 s |
| monthly retraining | 0.3525 | 0.2386 | -0.015 | 2.743 | 0.2209 | 0.1495 | +0.001 | 10.64 | 1.9 h / 2.8 h |
| monthly retraining + bias correction | **0.3514** | 0.2439 | +0.001 | 2.746 | **0.2207** | **0.1492** | +0.000 | **10.60** | same |

Bias correction lowers RMSE but raises yellow log MAE (0.2388 -> 0.2476).

Differences vs "trained once", 95% daily-bootstrap intervals (`bootstrap_2024.csv`):

| | yellow ΔRMSE | yellow ΔMAE (trips) | FHVHV ΔRMSE | FHVHV ΔMAE (trips) |
|---|---|---|---|---|
| residual target | +0.0005 [+0.0004, +0.0007] | +0.020 [+0.007, +0.034] | +0.0009 [+0.0006, +0.0012] | +0.079 [+0.048, +0.114] |
| bias correction | -0.0031 [-0.0035, -0.0026] | +0.006 [-0.001, +0.013] | -0.0003 [-0.0005, +0.0001] | -0.027 [-0.051, -0.004] |
| monthly retraining | -0.0041 [-0.0045, -0.0036] | -0.019 [-0.023, -0.015] | -0.0008 [-0.0009, -0.0007] | -0.049 [-0.060, -0.039] |
| retraining + correction | -0.0052 [-0.0057, -0.0045] | -0.017 [-0.025, -0.009] | -0.0010 [-0.0013, -0.0006] | -0.090 [-0.113, -0.068] |

Ridge (comparison, `summary_2024.csv`): bias correction lowers RMSE by 0.0011
(yellow, CI [-0.0014, -0.0008]) and 0.0003 (FHVHV, CI includes 0); monthly
retraining changes almost nothing (Ridge was already unbiased: +0.007 / +0.005).

Chosen corrections (`chosen_methods.csv`, full grid in `method_grid_cv2023.csv`,
`figures/cv2023_window_choice.png`): zone level, shrunk toward the borough, in
every case; window one week (FHVHV static: two weeks), `k` = 168 pseudo-hours
(Ridge FHVHV: 24). With `k = 168` and a one-week window, a zone's own mean and its
borough's mean get equal weight. (Note: a check made after seeing 2024, and not
used for any choice, found the same method also best on 2024 among the grid.)

![monthly bias](figures/monthly_bias_2024.png)
![borough bias](figures/borough_bias_2024.png)

## Findings

1. **Where the yellow under-prediction is.** Trained once on 2023, XGBoost
   under-predicts yellow in Brooklyn (-0.054), the Bronx (-0.040), Queens (-0.039)
   and EWR (-0.026), but not in Manhattan (-0.001). Measured as mean log1p pickups
   per zone-hour, these outer boroughs had the largest 2023 -> 2024 increases:
   Brooklyn +0.21, Queens +0.10, Bronx +0.09, Manhattan +0.07
   (`results/evaluation/README.md`). In total pickups the picture differs for
   Queens: Brooklyn +114% and the Bronx +92% (from a small base), but Queens only
   +2.1%, below Manhattan (+7.3%) (`reports/feature_engineering/dq_drift_stats.json`),
   because its total is dominated by the two airports. The link between growth and
   bias is an observed co-occurrence; we did not test it as a cause. By zone volume (quintiles of 2024 mean pickups, `bias_by_zone_volume_2024.csv`),
   the bias sits in the middle three quintiles (-0.035 to -0.057); the busiest
   and the quietest zones are nearly unbiased. Ridge has no such
   bias in any quintile.
2. **The residual target does not fix it.** The residual-target XGBoost has the
   same monthly and borough bias as the absolute one (yellow -0.030 vs -0.030;
   the two lines in the monthly figure almost coincide) and a slightly worse RMSE
   on both services. Its baseline `same_hour_8wk_mean` is on average *above* the
   outcome in 2024 (mean bias +0.047 yellow), so a lagging baseline is not what
   leaves the forecasts too low. Why the bias survives the change of target was
   not tested.
3. **Online bias correction removes the mean bias at almost no cost, but does not
   improve log MAE or dispatch regret.**
   Yellow mean bias -0.030 -> +0.001, every month within ±0.012 and every
   borough within ±0.001; RMSE -0.0031 with a tight interval. It costs nothing
   (a running sum). It helps FHVHV only marginally, because FHVHV had no bias to
   remove. Caveat: it targets the *mean* error, which is what RMSE measures; the
   log MAE of yellow XGBoost gets worse (0.239 -> 0.248). Zone-hours with zero
   pickups (about 54% of yellow 2024 rows) were already over-predicted on average
   (+0.14) before the correction, which raises them further. MAE in trips is
   unchanged within noise.
4. **Monthly retraining gives the largest single gain, but halves the bias
   rather than removing it.** Yellow RMSE -0.0041, bias -0.030 -> -0.015, and it
   also improves MAE on both services (the only method that does). Each month's
   training set is still mostly 2023 data. Cost: 11 extra full fits, 1.9 h (yellow) and
   2.8 h (FHVHV) on a 4-vCPU cloud machine, growing each month as the training
   window expands.
5. **The two combine.** Retraining + correction is best on both services
   (yellow 0.3566 -> 0.3514; FHVHV 0.2217 -> 0.2207). The correction removes what
   retraining leaves.
6. **Size of the effect.** The gains are small next to the model gaps
   (XGBoost vs Ridge ≈ 0.015-0.022), but they are well outside the bootstrap noise
   (the intervals exclude 0).

## Dispatch (LP of PR 17, same 208 hours, scenarios and supply rule)

Mean regret per hour, base scenario ($, `dispatch_regret.csv`):

| policy | yellow | FHVHV |
|---|---:|---:|
| NoReposition | 3,477 | 9,117 |
| XGB trained once | 1,749 | 3,879 |
| XGB + bias correction | 1,775 | 3,928 |
| XGB monthly retraining | 1,750 | 3,847 |
| XGB retraining + correction | 1,780 | 3,898 |
| Ridge trained once | 1,783 | 4,527 |

(The "trained once" rows reproduce PR 17: 1,748 / 3,879 and Ridge 1,782.)

* Monthly retraining lowers FHVHV XGBoost regret by $31/h (CI [-66, +5]) in the
  base scenario and by $29/h on average over the 8 scenarios (significantly in
  high_supply and low_move_cost); it leaves yellow unchanged.
* **Bias correction does not lower regret; it raises it slightly** (+$26/h yellow,
  CI [-6, +62]; +$50/h FHVHV, CI [+0.3, +115]). Of the 32 scenario × service ×
  model cells, bias correction alone is significantly different from "trained
  once" in 3, all with higher regret (`dispatch_regret_bootstrap.csv`).
* This is the "lower error is not a better decision" point of the course, from
  the other side: removing the yellow bias improves RMSE but not dispatch. Supply
  is fixed at 80% of recent demand, so the plan depends on the *relative* demand
  across zones, not on its level; a correction that lifts the outer boroughs
  moves vehicles there that the hour's actual demand often does not need. (This
  explanation is a hypothesis; we did not test it separately.)

## Caveats

* Hyperparameters were tuned with the residual target; the absolute-target tuning
  check (`results/trees/abs_tuning_check/`) kept the XGBoost parameters unchanged
  (only the FHVHV random forest changed, #22, which this study does not use).
* CV folds for the window choice use the fixed number of rounds of `stage_final`
  instead of per-fold early stopping (fold scores within 0.0006 of main's CV, mostly slightly better).
* The rolling retraining uses the same fixed number of rounds every month; with
  more data the optimal number would grow slightly.
* The static 2024 predictions are the main final-model files (`results/trees/predictions/`,
  checked against `results/trees/{service}_test2024.csv`). The residual-target
  2024 predictions are refitted here with `stage_final`'s rule (yellow 2,178,
  FHVHV 3,104 rounds) because the main file does not include them.

## Files

| file | contents |
|---|---|
| `summary_2024.csv` | 2024 scores per service × model × variant, with extra compute |
| `bootstrap_2024.csv` | daily-bootstrap CIs of ΔRMSE and ΔMAE (trips) |
| `bias_by_month_2024.csv`, `bias_by_borough_2024.csv`, `bias_by_zone_volume_2024.csv` | mean bias and RMSE by month / borough / zone-volume quintile |
| `method_grid_cv2023.csv`, `chosen_methods.csv` | every correction method on the 2023 streams; the chosen one |
| `dispatch_regret.csv`, `dispatch_regret_bootstrap.csv` | LP regret per policy and scenario; CIs vs trained once |
| `figures/` | monthly bias, borough bias, 2023 window choice |
| `predictions/` (git-ignored) | per-fold predictions, 2024 variants, hourly dispatch rows |

## Reproduce

Needs `results/trees/predictions/{yellow,fhvhv}_test2024.parquet` (team file) and,
for the dispatch, `scripts/run_dispatch.py` from PR 17.

```bash
python scripts/drift_correction.py --stage predict --models ridge xgb_abs --streams cv cvstatic rolling
python scripts/drift_correction.py --stage predict --models xgb_res --streams test
python scripts/drift_correction.py --stage evaluate
python scripts/drift_dispatch.py
```

The predict stage is resumable (one parquet per fold). XGBoost fits: 5 CV + 1
static-CV + 1 residual + 11 rolling per service.
