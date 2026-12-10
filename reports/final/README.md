# Final report

LaTeX source of the final report (`main.tex`, one file per section in `sections/`).

* `tables/*.tex` and `figs/*.png` are generated from the committed results by
  `python reports/final/build_assets.py` (run from the repository root). Do not edit them
  by hand; rerun the script after any result changes.
* Figures are numbered by their position in the report (`figNN_*.png`); the source of each
  is listed in `FIGURES` in `build_assets.py`.
* Model names used throughout: Seasonal naive (lag 168), Same-hour 8-week mean,
  Historical mean, Ridge, Lasso (1-SE), Random forest, XGBoost. Services: Yellow, FHVHV.
* Main scope: RMSE / MAE of log(1 + pickups), six empty zones excluded; 4 decimals.
* `\tbw{...}` marks text still to be written; remove all of them before submission.

Build: `latexmk -pdf main.tex` (or upload the folder to Overleaf).
