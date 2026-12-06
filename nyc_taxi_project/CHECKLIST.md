# Teammate checklist: implementation and evidence

The five notebook/report sections use the team's `nyc_flux` pipeline and input
commit `ac4ad98`. Yellow and HVFHV are primary; Green remains supplementary.
The tables below identify the reproducible output for each requested check.

| Part | Requested work | Implementation and result |
|---|---|---|
| 1 Data | Audit all 72 monthly files | `scripts/audit_trip_quality.py`; `results/raw_quality_monthly.csv` and `raw_quality_summary.csv` give mutually exclusive deletion stages and retained counts |
| 1 Data | Missingness, gaps, DST, zero cells | `src/part1_data.py`, root `nyc_flux/features.py`; `results/september_gap_audit.csv`, `panel_zero_audit.csv`; target masks remain distinct from past-only feature repair |
| 1 Data | Green street hail versus dispatch | `results/green_trip_type_audit.csv`, `green_trip_type_summary.csv`; no blanket removal of restricted-zone observations |
| 2 Features | Weather category, temperature and precipitation | Root six-point weather CSV, separate features, previous-hour availability; provenance in `data/external/` |
| 2 Features | Holiday definitions | Root `calendar_events.py`; 18 federal, 16 partial closure, 18 eve-period days across two years; special events optional |
| 2 Features | Congestion and boundary | Last completed-hour service-specific speed relative to six prior weekly values; prediction uses the team's 50-foot-tolerance contact graph plus five-nearest-neighbor supplementation. Pure polygon contact is a separate EDA comparison |
| 2 Features | Long seasonal history and anomaly | `same_hour_8wk_mean` plus `anom_3h` and default `nbr_anom_3h` from the root feature groups; default own-service inputs |
| 2 Features | EDA | Nine `figures/eda_*.png`: distributions, temporal patterns, maps/concentration, ACF, holidays, weather/congestion, neighbors, low demand, cross-service correlation |
| 3 Models | Common chronological framework | Root `make_folds`, `evaluate`, and metric implementations; five July–November 2023 folds and no purge gap |
| 3 Models | Formal fits use full data | `results/cross_validation.csv` (105 rows), `test_metrics.csv` (30 rows), with actual `train_rows`; no external training-row cap |
| 3 Models | Regularization and solvers | Ridge/Lasso alpha paths and diagnostic hour-of-week variants (not adopted); `solver_yellow.csv`, `solver_fhvhv.csv`, `lasso_path_*.csv`, `figures/regularization_*.png` |
| 3 Models | Tree sensitivity and convergence | 510 rows across `tuning_*.csv`; RF tree/depth/leaf/feature variants; XGBoost tree/rate/depth/child/subsampling/L1/L2 variants; GBT and XGBoost chronological inner early stopping |
| 4 Evaluation | Main, all, busy-zone scores | Log-scale RMSE/MAE/MASE by scope plus raw-count RMSE/MAE in the final metrics table |
| 4 Evaluation | Group and busy-period errors | `group_errors.csv`, `busy_periods.csv`; borough, hour, demand bands, separate city-wide and zone-specific busy periods |
| 4 Evaluation | Cross-service and event comparisons | Main own-service XGBoost versus XGBoostCross and XGBoostEvents; `cross_fleet_bootstrap.csv`, `cross_fleet_residual_correlation.csv`, `special_event_ablation.csv` |
| 4 Evaluation | Group ablations | 110 rows across `ablation_yellow.csv` and `ablation_fhvhv.csv`; remove each feature family, add cross/events and remove neighbor anomaly on common 120,000-row samples |
| 4 Evaluation | Accuracy and resource scaling | `learning_curves.csv` (63 fits), sample sizes 25k/75k/250k, fit/prediction time and process RSS; `figures/learning_resources.png` |
| 5 Optimization | Forecast threshold and transport cost | Eight supply/penalty/move-cost/threshold scenarios, 48 fixed hours, 11 policies, 12,672 rows in `dispatch_detail.csv` |
| 5 Optimization | EWR and Green constraints | 30-km symmetric nearest-zone network, explicit $10 interzone EWR cost assumption, conservative Green destination and realized-service mask |
| 5 Optimization | Accuracy versus operations | `dispatch_summary.csv`, forecast errors and realized simulated costs, no-move and oracle references; no claim of real-world savings |

## Interpretation and limitations

Tuning and explanatory ablations share deterministic month × borough × hour
samples within each fold. Formal CV and final model fits use all eligible rows.
CV is reported after choosing parameters on the same five validation months;
it is not an unbiased estimate of the whole selection procedure. The choices
are recorded before this revision's final fits in `results/frozen_plan.json`.

The team's six low-activity zones define the requested main score. That list
used 2023–2024 information, and earlier project versions examined 2024 results.
All-zone results and this limitation remain visible; the revised 2024 test is
not described as an untouched external holdout. Busy-period strata are
retrospective evaluation labels, never prediction inputs.

The September yellow gap is suspected missing recording, not a confirmed TLC
outage. Ambiguous fall DST trip timestamps cannot be individually recovered;
the team clock-hour approximation is documented. Green's conservative subset
does not purport to resolve all Manhattan boundaries or dispatch permissions.
Weather is archived reanalysis, not a historical real-time forecast archive.

See `README_中文.md` for reproduction commands. `verify_project.py --completed`
checks result coverage, full training row counts, causal feature examples,
independent solver equivalence, LP constraints, and the executed five-part files.
