# Dispatch simulation: does better forecasting lower repositioning cost?

**Short answer:** Yes, but the gains are modest. Repositioning vehicles using any forecast recovers about half of the cost that could be saved compared with not moving them at all. For FHVHV, the most accurate model (XGBoost) has the lowest cost in every scenario, but RF is within 2% and the day-level bootstrap cannot separate them. For Yellow, RF, XGBoost and Lasso finish within 4% of each other, and the winner changes between scenarios.

## Setup

All runs start from main `27327ad` and use the team's frozen 2024 test predictions from `results/trees/predictions/`. No model is refitted. FHVHV RF uses the predictions with `max_features=0.33` (main #22); before the simulation, the script checks every model's full-2024 RMSE against `results/trees/{service}_test2024.csv` on main.

- **Hours:** 208 fixed hours in 2024. Each week contributes 02:00, 08:00, 14:00 and 20:00 on one day, and that day rotates through the week ([selected_hours.csv](selected_hours.csv)). The hours were chosen by calendar only, without looking at demand.
- **Zones:** 257 zones. The six low-activity zones (2, 103, 104, 105, 110, 199) receive no supply and no demand.
- **Supply:** The number of vehicles equals `ratio` × the citywide average of hourly pickups over the previous 24 hours. Vehicles are placed 70% according to last hour's drop-offs and 30% according to recent demand. Supply uses only past observations, so every policy starts each hour with exactly the same fleet.
- **Network:** Vehicles can move to any of a zone's 12 nearest zones by centroid distance (links work in both directions), up to 30 km away. Moves cost `$/km` × distance. Any move into or out of EWR costs an extra $10.
- **Plan:** A linear program moves vehicles to cover forecast demand. Each forecast trip left unserved costs `penalty`. Forecasts below `threshold` count as zero.
- **Score:** After the moves, the plan is scored against the demand that actually happened. Cost = move cost + `penalty` × actual unserved trips. **Regret** = that cost minus the cost of the Oracle, which plans with actual demand. Lower is better.

| Scenario | Supply ratio | Penalty ($/trip) | Move cost ($/km) | Threshold |
|---|---:|---:|---:|---:|
| base | 0.8 | 20 | 2 | 0.5 |
| low_supply / high_supply | 0.6 / 1.0 | 20 | 2 | 0.5 |
| low_penalty | 0.8 | 5 | 2 | 0.5 |
| low_move_cost / high_move_cost | 0.8 | 20 | 1 / 4 | 0.5 |
| threshold_0 / threshold_1 | 0.8 | 20 | 2 | 0 / 1 |

These dollar values are modeling assumptions, not real operating costs, so the results do not estimate real-world savings.

## Results (base scenario)

The table shows mean regret per hour ($) and the share of NoReposition's regret that each model removes. The last column is each model's full-2024 log RMSE, excluding the six zones.

| Model | Yellow regret | Gap closed | FHVHV regret | Gap closed | Yellow / FHVHV log RMSE |
|---|---:|---:|---:|---:|---|
| NoReposition | 3,477 | 0% | 9,117 | 0% | — |
| SeasonalNaive (lag 168 h) | 2,593 | 25% | 6,638 | 27% | 0.510 / 0.353 |
| HistoricalMean | 2,026 | 42% | 5,588 | 39% | 0.428 / 0.285 |
| Ridge | 1,782 | 49% | 4,527 | 50% | 0.372 / 0.244 |
| Lasso (1-SE) | 1,721 | 51% | 4,475 | 51% | 0.377 / 0.246 |
| XGBoost | 1,748 | 50% | **3,879** | **57%** | **0.357 / 0.222** |
| RF | **1,715** | **51%** | 3,942 | 57% | 0.360 / 0.229 |

![Accuracy vs regret, Yellow](figures/yellow_accuracy_vs_regret.png)
![Accuracy vs regret, FHVHV](figures/fhvhv_accuracy_vs_regret.png)

What the results show:

1. **Any forecast beats none.** In every scenario, each model's regret is below NoReposition's.
2. **Accuracy and regret mostly agree, but not exactly.** Model order by RMSE largely matches model order by regret. One exception: on Yellow, Lasso has worse RMSE than Ridge but lower regret, and it roughly ties with the tree models.
3. **FHVHV: XGBoost and RF are effectively tied.** XGBoost has the lowest regret and RF the second lowest in all 8 scenarios, but the gap is only 1–2%. In every scenario the 95% interval for XGBoost minus RF includes zero; in base it is −$197 to +$54 per hour ([regret_bootstrap.csv](regret_bootstrap.csv)).
4. **Yellow ranking is not stable.** The lowest-regret model is RF in 3 scenarios, XGBoost in 2 and Lasso in 3. The gaps between the three are 1–4%. The XGBoost-minus-RF interval includes zero in 7 of 8 scenarios. The exception is high_move_cost, where XGBoost costs $38 per hour more (95% interval +$1 to +$79). These three models should be treated as tied.
5. **08:00 is the most expensive hour** for every forecast model, and 14:00 is the cheapest ([by_hour_type.csv](by_hour_type.csv)).
6. **The low_penalty scenario shrinks all regrets** to under $1,100 for FHVHV and under $500 for Yellow. At $5 per unserved trip, moving vehicles is seldom worth its cost.
7. **The threshold barely matters.** Changing it from 0.5 to 0 or 1 moves regret by at most 5%.

![Regret by hour](figures/base_regret_by_hour_type.png)

## Does Yellow XGBoost's under-forecast hurt dispatch?

In 2024, Yellow XGBoost under-forecasts demand by about 0.03 log on average: the mean log bias is −0.030 over the full year and −0.033 on the 208 selected hours. Ridge (+0.001) and RF (−0.006) are almost unbiased. Under-forecasting should leave more demand unserved. In the base scenario, however, the effect is small:

| Yellow model | Log RMSE | Mean log bias | Unserved trips / hour | Move cost / hour | Regret / hour |
|---|---:|---:|---:|---:|---:|
| XGBoost | **0.357** | −0.033 | 1,887.3 | 1,052 | 1,748 |
| RF | 0.360 | −0.006 | 1,885.9 | 1,048 | **1,715** |
| Ridge | 0.372 | +0.001 | 1,887.8 | 1,076 | 1,782 |

XGBoost has the lowest error but not the lowest regret. Compared with RF, it leaves about 1.5 more trips unserved per hour, which costs about $30 at $20 per trip. That accounts for nearly all of the $33 gap. Even so, the gap is only 2% of regret. The day-level paired bootstrap in `run_dispatch.py summarize` gives a 95% interval of −$5 to +$72 per hour for XGBoost minus RF. This interval includes zero, and XGBoost has the higher regret in only 44% of the hours. So this example shows that the lowest error does not guarantee the best decision, but it does not show that the bias causes large losses. One reason the effect is small: supply is fixed at 80% of recent demand, so unserved demand comes mostly from the fleet being too small rather than from where vehicles are placed.

## Files

| File | Contents |
|---|---|
| `summary.csv` | Mean regret, realized cost, service rate, unserved trips, move cost and matched MAE/log bias per service × scenario × policy |
| `by_hour_type.csv` | Same, split by hour of day |
| `accuracy_vs_regret.csv` | `summary.csv` joined with each model's full-2024 errors (`*_yearly_error.csv`, scope `excl_empty`) |
| `regret_bootstrap.csv` | XGBoost minus RF mean hourly regret per service × scenario, with a 95% interval. The interval comes from a paired bootstrap: the 52 sampled days are resampled 1,000 times (seed 0), keeping each day's four hours together. Also gives the share of hours in which XGBoost has the higher regret |
| `{service}_provenance.json` | Hours, scenarios, supply/network rules and input SHA-256 hashes |
| `private/{service}_hourly.csv` | All 208 × 8 × 8 hourly rows (git-ignored) |

## Reproduce

Run from the repository root. You need `results/trees/predictions/{yellow,fhvhv}_test2024.parquet`.

```bash
python scripts/run_dispatch.py run --service yellow
python scripts/run_dispatch.py run --service fhvhv
python scripts/run_dispatch.py summarize
```

The `run` stage resumes from `private/`. It refuses to continue if the inputs or configuration differ from `{service}_provenance.json`. In that case, archive the old outputs first. Before simulating, the script checks that each model's full-2024 RMSE matches `results/trees/{service}_test2024.csv`, that every model has the same actual demand, and that each LP solution is integral and feasible.
