# Target choice for the tree models (decided on 2023 CV only)

Recorded 2026-12-06, **before** any model was scored on 2024.

Rule agreed in advance: the main tree models learn the residual
`y - same_hour_8wk_mean`; switch to the absolute target `y = log1p(pickups)`
only if it is clearly better, i.e. better in 5/5 CV folds.

Full-data 5-fold CV (Jul-Nov 2023), RMSE on log1p, excluding the six empty zones.
XGBoost with a 6000-round cap (every fold converged); RF with the tuned settings.

| service | model | residual | absolute | abs - res | folds where absolute wins | busy-zone RMSE res / abs |
|---|---|---|---|---|---|---|
| yellow | XGBoost | 0.3078 | 0.3068 | -0.0009 | 5/5 | 0.3654 / 0.3629 |
| yellow | RF | 0.3158 | 0.3130 | -0.0028 | 5/5 | 0.3799 / 0.3732 |
| FHVHV | XGBoost | 0.2292 | 0.2275 | -0.0016 | 5/5 | 0.2257 / 0.2240 |
| FHVHV | RF | 0.2442 | 0.2387 | -0.0054 | 5/5 | 0.2409 / 0.2354 |

The absolute target wins in all 20 model x service x fold comparisons and on
busy zones. With the 2000-round cap it also won in every fold, so the result is
not an artefact of under-fitted boosting.

**Decision: the main RF and XGBoost models use the absolute target.** The
residual-target models are kept only as this 2023 CV comparison; they are not
scored on 2024 (the 2024 test holds the final absolute-target models and the
baselines / linear models).

A likely reason: the residual depends on differences such as `lag_1 - L`
(L = same-hour mean), which axis-aligned tree splits can only approximate with
many steps, while the absolute target can be split on `lag_1` directly. A
post-hoc check with deviation features (`lag_1 - L`, ...) would belong in an
appendix, not in the main results.

Note (2026-12-08): the FHVHV RF row above used `max_features` 1.0. An absolute-target tuning
check afterwards changed it to 0.33 (`abs_tuning_check/README.md`), giving CV 0.2353. The
target decision is unaffected.
