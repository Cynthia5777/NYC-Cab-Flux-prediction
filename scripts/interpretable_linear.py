"""A small, interpretable linear regression: "normal level + deviations".

The full Ridge (results/linear) is the most accurate linear model, but its lag,
rolling and neighbour features are highly collinear (VIF up to ~800), so single
coefficients can't be read on their own. Here the same information is
re-expressed relative to the zone's normal level ``same_hour_8wk_mean`` (L):

    level_8wk   = L                                  (the normal level)
    dev_lag1    = lag_1   - L                        (last hour vs normal)
    dev_lag24   = lag_24  - L                        (same hour yesterday vs normal)
    dev_lag168  = lag_168 - L                        (same hour last week vs normal)
    anom_3h     = last 3 h vs the same 3 h over the past 4 weeks (already a deviation)
    nbr_trend   = nbr_wlag_1 - nbr_roll_mean_3       (neighbours: last hour vs last 3 h)
    nbr_anom_3h, zone_rel_speed, precip_mm, temp_c, holiday_federal

All counts are on the log1p scale, so a deviation is roughly a relative
difference. The design has VIF below 1.6; significance uses zone-clustered
standard errors.

Outputs (results/linear/): interpretable_<service>_cv.csv (5-fold RMSE),
interpretable_<service>_coef_folds.csv (coefficient per CV fold),
interpretable_<service>_fit.csv (ordinary and within-zone R^2, training and CV validation),
interpretable_<service>_ols.csv (coefficients, clustered SE, VIF) for an OLS fit
on fold-5 training rows (Jan-Oct 2023). 2024 is not used.

    python scripts/interpretable_linear.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nyc_flux import cv  # noqa: E402
from nyc_flux.features import build_features  # noqa: E402
from nyc_flux.linear import GramRidge, vif  # noqa: E402

OUT = ROOT / "results" / "linear"
CANDIDATES = ["level_8wk", "dev_lag1", "dev_lag24", "dev_lag168", "anom_3h", "nbr_anom_3h", "nbr_trend",
              "zone_rel_speed", "precip_mm", "temp_c", "holiday_federal"]
# Final sets: candidates minus the one that is not significant at 5% (clustered SE) for that service:
# yellow anom_3h (p = 0.77, its signal is already in dev_lag1), FHVHV holiday_federal (p = 0.19).
FEATURES = {"yellow": [c for c in CANDIDATES if c != "anom_3h"],
            "fhvhv": [c for c in CANDIDATES if c != "holiday_federal"]}
KEEP = ["ts", "zone_id", "borough", "pickups", "y", "lag_168", "is_dst_anomaly"]


def design(service: str) -> pd.DataFrame:
    df = build_features(service)
    df = df[df["ts"] < pd.Timestamp("2024-01-01")].reset_index(drop=True)
    level = df["same_hour_8wk_mean"]
    d = df[KEEP].copy()
    d["level_8wk"] = level
    d["dev_lag1"] = df["lag_1"] - level
    d["dev_lag24"] = df["lag_24"] - level
    d["dev_lag168"] = df["lag_168"] - level
    d["nbr_trend"] = df["nbr_wlag_1"] - df["nbr_roll_mean_3"]
    for c in ["anom_3h", "nbr_anom_3h", "zone_rel_speed", "precip_mm", "temp_c", "holiday_federal"]:
        d[c] = df[c]
    return d


def run(service: str, feats: list[str] | None = None) -> None:
    import statsmodels.api as sm

    d = design(service)
    FEATURES = feats or globals()["FEATURES"][service]
    res = cv.evaluate(GramRidge(FEATURES, [], alpha=1.0), d, FEATURES, name="interpretable", verbose=False,
                      keep_models=True)
    # Coefficient per fold (per sd of the feature): are signs stable as the training window grows?
    pd.DataFrame({f.name: m.coef_ for f, m in zip(cv.make_folds(), res.fitted)}, index=FEATURES).to_csv(
        OUT / f"interpretable_{service}_coef_folds.csv")
    res.folds[["fold", "val_month", "rmse_excl_empty", "mae_excl_empty", "rmse", "rmse_busy"]].to_csv(
        OUT / f"interpretable_{service}_cv.csv", index=False)

    fold = cv.make_folds()[-1]
    tr, _ = cv.split_masks(d, fold)
    ok = tr & (d["lag_168"].notna() & d["y"].notna() & ~d["is_dst_anomaly"]).to_numpy()
    t = d.loc[ok, FEATURES + ["y", "zone_id"]].dropna()
    sd = t[FEATURES].std()
    Xs = (t[FEATURES] - t[FEATURES].mean()) / sd
    # Errors are correlated within a zone over time: cluster the standard errors by zone.
    m = sm.OLS(t["y"].to_numpy(), sm.add_constant(Xs.to_numpy())).fit(
        cov_type="cluster", cov_kwds={"groups": t["zone_id"].to_numpy()})
    out = pd.DataFrame({
        "coef_per_sd": m.params[1:], "se_cluster": m.bse[1:], "t": m.tvalues[1:], "p": m.pvalues[1:],
        "coef_raw": m.params[1:] / sd.to_numpy(), "feature_sd": sd.to_numpy(),
        "vif": vif(t, FEATURES).reindex(FEATURES).to_numpy(),
    }, index=FEATURES)
    out.to_csv(OUT / f"interpretable_{service}_ols.csv")

    # Goodness of fit. Ordinary R^2 is dominated by differences between zones (busy vs. empty),
    # so the within-zone R^2 is reported too: 1 - SSE / sum of squares around each zone's own mean.
    resid = t["y"].to_numpy() - m.fittedvalues
    y = t["y"]
    fit = {"n_train": len(t), "r2_ols_train": m.rsquared,
           "r2_within_zone_train": 1 - np.sum(resid ** 2) / np.sum((y - y.groupby(t["zone_id"]).transform("mean")) ** 2)}
    p = res.predictions[~res.predictions["zone_id"].isin(cv.EMPTY_ZONES)]
    r2, r2w = [], []
    for _, g in p.groupby("fold"):
        sse = np.sum((g["y"] - g["yhat"]) ** 2)
        r2.append(1 - sse / np.sum((g["y"] - g["y"].mean()) ** 2))
        r2w.append(1 - sse / np.sum((g["y"] - g.groupby("zone_id")["y"].transform("mean")) ** 2))
    fit["r2_cv_val_excl_empty"] = float(np.mean(r2))
    fit["r2_within_zone_cv_val_excl_empty"] = float(np.mean(r2w))
    pd.Series(fit).to_csv(OUT / f"interpretable_{service}_fit.csv", header=["value"])
    print(f"[{service}] CV RMSE excl. empty {res.summary()['rmse_excl_empty']:.4f}; OLS on {len(t):,} rows")
    print({k: round(v, 4) for k, v in fit.items()})
    print(out.round(4).to_string())


if __name__ == "__main__":
    for s in sys.argv[1:] or ["yellow", "fhvhv"]:
        run(s)
