# Archive (not part of the final results)

Kept for transparency; the final models and their numbers are in the parent folder.

* `residual_target/`: 2023 CV fold scores (`*_{xgb,rf}_cv_folds.csv`) and the fold-5
  early-stopping holdout curve (`*_xgb_fold5_holdout_curve.csv`, `xgb_holdout_curve.png`)
  of the residual-target models (`y - same_hour_8wk_mean`). The absolute target was chosen
  on 2023 CV (`../TARGET_DECISION.md`); these files document that comparison.
* `cap2000/`: fold scores of the first full-data CV run of XGBoost (both targets), which hit
  the 2000-round cap. Superseded by the run with cap 6000.
