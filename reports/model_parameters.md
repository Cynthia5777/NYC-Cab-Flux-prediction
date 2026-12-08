# Interpreting the final Random Forest and XGBoost settings

This section describes the frozen feature-set-v1 experiments on main at
`790b4f4`. It does not introduce a new parameter search. Both final tree
models predict **absolute log1p pickup demand** (`residual=False`), following
the target comparison on 2023 cross-validation. The settings below come from
the committed parameter JSONs and the final-training implementation, rather
than from the older PR 4 experiments.

## XGBoost: small sequential corrections with controlled complexity

Boosting adds a learned tree correction at each iteration. For squared-error
regression, the correction is directed by the current prediction errors;
`learning_rate` scales the contribution of each new tree, not the input data
or the response. Thus a smaller rate makes each update more conservative and
usually requires more trees. XGBoost also penalizes tree complexity and leaf
scores, so fitting another tree is a trade-off between reducing training loss
and increasing model complexity. These are distinct controls: shrinking an
update is not the same operation as shrinking the fitted leaf score through
a penalty. [XGBoost's boosted-tree tutorial](https://xgboost.readthedocs.io/en/stable/tutorials/model.html)
describes this additive, regularized objective.

`max_depth` caps the depth of an individual tree. `min_child_weight` requires
enough summed Hessian in each child; with this project's unweighted squared
loss, each selected training observation contributes a unit Hessian, so it
acts as a minimum child sample-mass condition. `subsample` selects rows for
each boosting round, while `colsample_bytree` selects candidate features per
tree. `reg_alpha` and `reg_lambda` penalize absolute and squared leaf scores,
respectively; L1 can set a score to zero, while L2 shrinks it continuously.
`gamma` requires sufficient objective improvement before a split is accepted.
These definitions follow the [official XGBoost parameter reference](https://xgboost.readthedocs.io/en/stable/parameter.html).

| Frozen XGBoost setting | Yellow | FHVHV |
|---|---:|---:|
| Learning rate | 0.047151 | 0.034679 |
| Maximum depth | 5 | 7 |
| Minimum child weight | 7.872545 | 47.683618 |
| Row fraction per round | 0.578849 | 0.828042 |
| Feature fraction per tree | 0.676883 | 0.500314 |
| L2 leaf penalty | 0.212451 | 25.404525 |
| L1 leaf penalty | 4.325322 | 3.277019 |
| Split penalty, gamma | 0.154888 | 0.136263 |
| Final absolute-target rounds | 2,023 | 2,505 |

**Target used in tuning.** The one-factor sweeps, the random search and the RF tuning in
`scripts/run_tree_models.py` were all run with the **residual** target
(`y - same_hour_8wk_mean`, the `XGBFlux`/`RFFlux` default at the time). The target was compared
afterwards on full-data 2023 CV, and the final absolute-target models reuse the tuned settings;
only the number of boosting rounds was re-chosen by early stopping on the absolute target. The
sweep and search figures discussed below therefore describe residual-target fits. A separate
absolute-target check of these settings is in `results/trees/abs_tuning_check/`.

The team's [one-factor sweep figure](../results/trees/figures/xgb_sweeps.png)
shows that larger learning rates and depths 10–12 deteriorated relative to
the reference configuration. Stronger child-size and leaf penalties often
helped, especially for FHVHV. This supports controlling complexity, but does
not establish a universally optimal shallow tree: the one-factor depth sweep
favored approximately 3–4, whereas the subsequent joint search selected
depths 5 and 7 with different regularization and sampling settings. A
one-factor optimum cannot be substituted into the final joint configuration
without another controlled comparison.

FHVHV's child-weight threshold is about six times Yellow's, and its L2
coefficient is much larger. A plausible interpretation is that its selected
depth-7 configuration benefits from restricting smaller child regions and
shrinking leaf adjustments more strongly. This is an interpretation of the
joint tuning outcome, not proof that FHVHV demand is intrinsically noisier.
The row/feature fractions, depth and penalties interact. In particular, the
FHVHV setting uses more rows but fewer features per tree. The larger L1
coefficient actually belongs to Yellow, so it would be inaccurate to call
every FHVHV penalty stronger. The [parameter files and experiment notes](../results/trees/README.md)
are the evidence for these service-specific settings.

For each CV fit, `XGBFlux(n_estimators=6000)` holds out the last two weeks
inside the training window and stops after 50 rounds without improvement.
It then refits on the entire training window using the selected number of
rounds. The scored validation month does not determine early stopping. For
the 2024 test, [stage_final](../scripts/run_tree_models.py) uses the rounded
mean stopping count from the five **absolute-target** full-data CV fits:
2,023 for Yellow and 2,505 for FHVHV. These small learning rates and many
updates are consistent with incremental fitting; the counts are not a
mechanical reciprocal of the rates. The residual-target counts stored under
`xgb_cv` in the parameter JSONs must not be substituted for the absolute
counts in the CV summary. Learning-curve fits instead repeat the internal
early-stopping procedure at each sample size.

## Random Forest: diversity, leaf size and computational cost

A random forest averages bootstrap trees. `max_features` limits the features
considered at a split, introducing diversity between trees; `min_samples_leaf`
sets a lower bound on leaf size, smoothing predictions; and `max_samples`
sets the size of each bootstrap draw. A fraction of 0.5 means drawing half
the training-row count **with replacement**, not using half that many
distinct observations. Increasing the number of trees stabilizes the
ensemble at additional training and prediction cost.
[Scikit-learn's RandomForestRegressor documentation](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html)
defines these controls.

| Frozen Random Forest setting | Yellow | FHVHV |
|---|---:|---:|
| Trees | 150 | 150 |
| max_features | 0.5 | 0.33 (was 1.0) |
| min_samples_leaf in formal CV/test | 10 | 8 |
| max_samples | 0.5 | 0.8 |

The team's [RF tuning figure](../results/trees/figures/rf_tuning.png) shows
that, with the residual target, FHVHV favoured a larger candidate-feature set and bootstrap
draw than Yellow. The absolute-target check
([results/trees/abs_tuning_check](../results/trees/abs_tuning_check/README.md)) reversed the
`max_features` choice for FHVHV: 0.33 beats 1.0 by 0.0035 CV RMSE on full data (5/5 folds),
so the final FHVHV RF uses 0.33. A likely reason is that with every feature available at every
split, the trees all split on the same strong level features and stay highly correlated, so
averaging them removes less variance. Its originally selected leaf size was 3, but the formal
CV/test implementation used 8 to satisfy the memory budget. The learning
curve keeps 8 at every sample fraction, so changing data volume does not
silently change model regularization. Yellow retains leaf size 10. The
plateau comparison selected 150 trees as a cheaper setting within 0.0005
log RMSE of the 500-tree reference. Therefore 150 is a cost–accuracy choice,
not evidence that larger forests necessarily overfit. The native categorical
XGBoost treatment and RF's integer-coded categories also remain as implemented
in main; these supplementary experiments do not change their encodings.
