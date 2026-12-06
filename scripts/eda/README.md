# EDA, feature checks and the feature-engineering report

Scripts behind `reports/feature_engineering/` (LaTeX source, compiled PDF, figures, CV result CSVs).
None of them reads the 2024 test year for any modelling decision; `dq_drift.py` compares 2023 and 2024
distributions only.

| Script | Output |
|---|---|
| `eda_en.py <repo> <feat dir> <out> <taxi_zones.shp>` | Figures 1-14 (+5b), `eda_stats.json`, `feature_correlations.csv`. Set `NO_FIG_NUMBERS=1` to drop the "Fig. N" prefix from titles (the LaTeX report numbers figures itself). |
| `dq_drift.py <repo> <feat dir> <out>` | Data-quality counts from the processed panels and the 2023 -> 2024 drift figures 15-18, `dq_drift_stats.json` |
| `feat_exp.py <lm checkout> <out> <service> ridge\|hgb` | CV of `+hour_of_week` and `+nbr_anom_3h` against the 38-column set |
| `nbr_exp.py <lm checkout> <out> <service>` | CV of neighbour definitions (shared border only, radius 2/3/5 km) |
| `ablation.py <lm checkout> <out> <service> ridge\|hgb` | Feature-group ablation (preliminary; rerun with the final tuned models) |
| `make_tables.py <cv dir> <report dir>` | `tab_*.tex` for the report from the CSVs |

`<feat dir>` holds `feat_yellow.parquet` / `feat_fhvhv.parquet`, written by `nyc_flux.features.build_features`.
The CV scripts use `nyc_flux/linear.py` (Gram-matrix Ridge), which lives on the `linear-models` branch: pass a
checkout of that branch as `<lm checkout>`.

Build the PDF: `cd reports/feature_engineering && pdflatex main.tex && pdflatex main.tex`.
