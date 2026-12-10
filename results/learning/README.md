# Learning curves: training size vs accuracy, time and memory

**Short answer:** The linear models stop improving after about 2% of the training data. The tree models keep improving all the way to 100%, but each step gains less, and they become far more expensive. Going from 2% to 100% of the data:
- XGBoost: log RMSE drops by 0.011 (Yellow) and 0.019 (FHVHV); fit time rises from a few seconds to about 10 minutes.
- RF: log RMSE drops by 0.010 (Yellow) and 0.017 (FHVHV); fit time rises to about 6 minutes for both services.

## Setup

All runs use feature set v1 (39 columns) and the final hyperparameters on main `27327ad`. No model is re-tuned. The original runs started from `790b4f4`. After the FHVHV RF setting changed (main #22), only the six FHVHV RF fits were rerun; the other 54 fits are unchanged.

- **Fold:** CV fold 5. Training covers January–October 2023 and validation is November 2023 (189,097 zone-hours, all of them scored).
- **Training samples:** `stratified_subsample(frac, seed=0, keys=("zone_id", "month"))` draws 2%, 5%, 10%, 25%, 50% and 100% of the eligible training rows. The full set is 1,852,572 rows for Yellow and 1,874,401 for FHVHV. At each fraction, all models train on the same rows; the sample hash is checked.
- **Models:**
  - HistoricalMean, Ridge and Lasso (1-SE) use the alphas from `results/linear/meta.json`.
  - RF is fixed at 150 trees, with FHVHV `min_samples_leaf=8` as in main.
  - FHVHV RF uses the final `max_features=0.33` (absolute-target tuning check, main #22). The earlier curve with `max_features=1.0` was 0.002–0.005 worse at every size and 3–4 times slower to fit.
  - XGBoost uses the absolute target with `n_estimators=6000` and **early-stops again at every sample size**, on the last two weeks of its training window. It never reached the 6,000 cap.
- **Measurement:** Each fit runs in a fresh process with 3 threads. Peak memory is the process's total resident memory (RSS), sampled every 20 ms. It includes the loaded feature table, not only the model.
- **Machine:** Apple M3 Pro (Mac15,6), 11 cores, 18 GB RAM, Python 3.12, scikit-learn 1.9.1, XGBoost 3.4.1. In the original runs, up to two fits shared the machine at the same time; the FHVHV RF rerun ran alone. So times are indicative rather than exact benchmarks.

## Results

Validation log RMSE, excluding the six empty zones (`rmse_excl_empty`):

| Service / model | 2% | 5% | 10% | 25% | 50% | 100% |
|---|---:|---:|---:|---:|---:|---:|
| Yellow / HistoricalMean | 0.541 | 0.443 | 0.383 | 0.351 | 0.344 | 0.340 |
| Yellow / Ridge | 0.332 | 0.332 | 0.331 | 0.331 | 0.331 | 0.331 |
| Yellow / Lasso | 0.335 | 0.336 | 0.336 | 0.336 | 0.336 | 0.336 |
| Yellow / RF | 0.328 | 0.325 | 0.323 | 0.320 | 0.318 | 0.318 |
| Yellow / XGBoost | **0.322** | **0.319** | **0.317** | **0.314** | **0.313** | **0.311** |
| FHVHV / HistoricalMean | 0.530 | 0.406 | 0.334 | 0.309 | 0.303 | 0.300 |
| FHVHV / Ridge | 0.254 | 0.253 | 0.252 | 0.252 | 0.252 | 0.252 |
| FHVHV / Lasso | 0.256 | 0.255 | 0.255 | 0.255 | 0.255 | 0.255 |
| FHVHV / RF | 0.255 | 0.249 | 0.246 | 0.242 | 0.240 | 0.238 |
| FHVHV / XGBoost | **0.250** | **0.243** | **0.239** | **0.235** | **0.232** | **0.231** |

![Accuracy vs training size](figures/accuracy_vs_training_size.png)

Fit time in seconds:

| Service / model | 2% | 10% | 25% | 100% |
|---|---:|---:|---:|---:|
| Yellow / Ridge | 0.5 | 0.7 | 1.6 | 8 |
| Yellow / RF | 3 | 24 | 76 | 344 |
| Yellow / XGBoost | 2 | 15 | 70 | 628 |
| FHVHV / Ridge | 0.2 | 0.7 | 2.1 | 9 |
| FHVHV / RF | 4 | 26 | 75 | 368 |
| FHVHV / XGBoost | 3 | 18 | 88 | 586 |

XGBoost's early-stopped tree count grows with the data. For Yellow it goes 289 → 686 → 1,241 → 2,846 at 2%, 10%, 25% and 100%. For FHVHV it goes 447 → 760 → 1,856 → 3,101. So the time cost comes from more trees as well as more rows. Prediction time also rises: from 1–2 to 12–19 seconds per million rows for XGBoost, and stays under 1 second for the linear models.

![Time vs training size](figures/time_vs_training_size.png)

Peak memory ranges from 1 to 5 GB. It mostly reflects the loaded feature table. It also varies between runs by several hundred MB, because the baseline memory differs from run to run. The full-data fits peak at 2.2–3.8 GB, except FHVHV Lasso, which reaches 5.0 GB. Treat the memory figure as a rough budget, not a precise ranking.

![Memory vs training size](figures/memory_vs_training_size.png)

## What the results show

1. **Linear models stop improving early.** Ridge and Lasso with 39 features change by less than 0.003 between 2% (about 35,000 rows) and 100%.
2. **Trees still benefit from more data, with diminishing returns.** Each doubling of the data improves XGBoost by about 0.002–0.006 log RMSE.
3. **XGBoost beats RF at every size**, by 0.005–0.008 log RMSE for both services. At full size, RF is not slower than XGBoost: 6 minutes against 10 for both Yellow and FHVHV.
4. **HistoricalMean needs the most data.** It is the worst model at 2% and improves the most from 2% to 100% (Yellow 0.541 → 0.340, FHVHV 0.530 → 0.300).
5. **The accuracy-cost trade-off is steep.** XGBoost trained on 10% of the data already beats Ridge trained on all of it, and costs about 15–18 seconds to fit. Going from 10% to 100% gains another 0.006–0.009 log RMSE for 30–40 times the fit time.

These numbers come from a single validation month (November 2023) and a single seed. Very small differences, below about 0.002, should not be over-interpreted.

## Files

| File | Contents |
|---|---|
| `summary.csv` | All 60 fits: every scope (`excl_empty`, `all`, `busy`), fit/predict time, memory, XGBoost tree count, sample hash |
| `{service}_learning.csv` | The same rows, per service |
| `{service}_provenance.json` | Machine, package versions, thread count, input SHA-256 hashes |
| `private/` | One JSON checkpoint per fit (git-ignored) |

## Reproduce

Run from the repository root:

```bash
python scripts/run_learning_curves.py run --service yellow --threads 3
python scripts/run_learning_curves.py run --service fhvhv --threads 3
python scripts/run_learning_curves.py summarize
```

`run` launches each of the 30 fits per service in its own process and skips fits that already have a checkpoint. It refuses to continue if inputs, parameters or the machine record differ from `{service}_provenance.json`. In that case, archive the old outputs first.
