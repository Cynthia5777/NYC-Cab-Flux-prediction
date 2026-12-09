"""Robustness of the own-vs-cross result to the shared congestion feature.

`zone_rel_speed` (feature set v1) is computed from the trips of BOTH services ending in the zone in the
last hour (nyc_flux.features.CONGESTION_SERVICES). It is treated as a road-environment variable shared by
own and cross models. This script checks what changes if it is instead computed from the predicted
service's own trips only (same function, same shrinkage and baseline, CONGESTION_SERVICES = (service,)).

Four designs, OLS (alpha = 0, min-norm) and Lasso (main's 1-SE alpha), five 2023 CV folds + 2024 test:
  own_strict    v1 without x_* features, congestion from own-service trips only
  own_v1        v1 (pooled congestion)                         = the own model of the main experiment
  cross_strict  own_strict + x_lag_1, x_lag_24, x_roll_mean_3
  cross_v1      v1 + x_*                                       = the cross model of the main experiment
Decomposition of the other service's data (log RMSE, positive = improvement):
  via congestion = own_strict - own_v1,  via demand = own_v1 - cross_v1,
  demand gain under strict congestion = own_strict - cross_strict.

Output: results/cross_service_paired/congestion_robustness_folds.csv,
        results/cross_service_paired/congestion_robustness_summary.csv
usage: python scripts/cross_service_paired/congestion_robustness.py [yellow fhvhv]
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from common import CROSS, OUT, ROOT, X_COLS, append_row, cv, done, eligible, folds_all, load
import nyc_flux.features as F
from nyc_flux.features import make_preprocessor
from nyc_flux.linear import gram_stats, lasso_cd, linear_design
from run_linear import ols_pinv, sub

FOLDS_CSV = OUT / "congestion_robustness_folds.csv"
SETS = ("own_strict", "own_v1", "cross_strict", "cross_v1")


def own_only_speed(df: pd.DataFrame, service: str) -> np.ndarray:
    """zone_rel_speed rebuilt from `service` trips only, aligned to the rows of `df`.

    The pooled version is rebuilt by the same call first and must equal the cached column."""
    data_dir = ROOT / "data" / "processed"
    zones = pd.read_csv(data_dir / "zones.csv").set_index("zone_id")
    zone_ids = np.sort(df["zone_id"].unique())
    hours = pd.date_range(df["ts"].min(), df["ts"].max(), freq="h")
    key = pd.MultiIndex.from_frame(df[["ts", "zone_id"]])
    grid = pd.MultiIndex.from_product([hours, zone_ids], names=["ts", "zone_id"])
    saved = F.CONGESTION_SERVICES
    try:
        out = {}
        for tag, svcs in (("pooled", saved), ("own", (service,))):
            F.CONGESTION_SERVICES = svcs
            v = F._zone_rel_speed(data_dir, hours, zone_ids, zones.loc[zone_ids, "borough"])
            out[tag] = pd.Series(v, index=grid).reindex(key).to_numpy()
    finally:
        F.CONGESTION_SERVICES = saved
    ref = df["zone_rel_speed"].to_numpy()
    np.testing.assert_allclose(out["pooled"], ref, atol=1e-6, equal_nan=True)
    print(f"[{service}] corr(pooled, own-only congestion) = "
          f"{pd.Series(out['pooled']).corr(pd.Series(out['own'])):.3f}; "
          f"missing {np.isnan(out['own']).mean():.2%} vs {np.isnan(ref).mean():.2%}", flush=True)
    return out["own"].astype("float32")


def run(service: str) -> None:
    alpha = json.loads((ROOT / "results/linear/meta.json").read_text())[service]["best_alpha"]["lasso_1se"]
    seen = done(FOLDS_CSV, ("service", "set", "model", "fold"))
    df = load(service)
    df["zone_rel_speed_own"] = own_only_speed(df, service)
    ok = eligible(df)
    num, cat = linear_design(CROSS)
    num = num + ["zone_rel_speed_own"]
    for fold in folds_all():
        if all((service, k, m, fold.name) in seen for k in SETS for m in ("ols", "lasso_1se")):
            continue
        tr, va = cv.split_masks(df, fold)
        tr, va = tr & ok, va & ok
        prep = make_preprocessor(num, cat).fit(df.loc[tr, num + cat])
        st = gram_stats(prep.transform(df.loc[tr, num + cat]), df.loc[tr, "y"].to_numpy())
        names = np.array([n.replace("num__", "") for n in prep.get_feature_names_out()])
        Zv = prep.transform(df.loc[va, num + cat]).tocsr()
        y = df.loc[va, "y"].to_numpy()
        m = ~np.isin(df.loc[va, "zone_id"].to_numpy(), cv.EMPTY_ZONES)
        is_x, pooled, own = np.isin(names, X_COLS), names == "zone_rel_speed", names == "zone_rel_speed_own"
        keep = {"own_strict": ~is_x & ~pooled, "own_v1": ~is_x & ~own,
                "cross_strict": ~pooled, "cross_v1": ~own}
        for k in SETS:
            idx = np.flatnonzero(keep[k])
            s = sub(st, idx)
            for model in ("ols", "lasso_1se"):
                w = ols_pinv(s)[0] if model == "ols" else lasso_cd(s, alpha)[0]
                yhat = np.asarray(Zv[:, idx] @ w).ravel() + s["y_mean"] - s["x_mean"] @ w
                e = y[m] - yhat[m]
                append_row(FOLDS_CSV, {"service": service, "set": k, "model": model, "fold": fold.name,
                                       "log_rmse_excl_empty": float(np.sqrt(np.mean(e ** 2))),
                                       "log_mae_excl_empty": float(np.mean(np.abs(e))), "n": int(m.sum())})
        print(f"[{service}] {fold.name} done", flush=True)


def summarize() -> pd.DataFrame:
    d = pd.read_csv(FOLDS_CSV)
    d["period"] = np.where(d["fold"] == "test", "test2024", "cv2023_mean")
    rows = []
    for (s, mdl, per), g in d.groupby(["service", "model", "period"], sort=False):
        p = g.pivot(index="fold", columns="set", values="log_rmse_excl_empty")
        r = {"service": s, "model": mdl, "period": per, **{f"rmse_{k}": p[k].mean() for k in SETS}}
        steps = {"via_congestion": ("own_strict", "own_v1"), "via_demand": ("own_v1", "cross_v1"),
                 "total": ("own_strict", "cross_v1"), "demand_under_strict": ("own_strict", "cross_strict")}
        for name, (a, b) in steps.items():
            diff = p[a] - p[b]
            r[f"{name}_x1e3"] = 1e3 * diff.mean()
            if per == "cv2023_mean":
                tie = np.isclose(p[a], p[b], rtol=1e-9, atol=1e-12)
                r[f"{name}_folds_better"] = f"{int(((diff > 0) & ~tie).sum())}/{len(diff)}" + (
                    f" ({int(tie.sum())} tie)" if tie.any() else "")
        rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "congestion_robustness_summary.csv", index=False)
    return out


if __name__ == "__main__":
    for svc in sys.argv[1:] or ["yellow", "fhvhv"]:
        run(svc)
    pd.set_option("display.width", 250)
    print(summarize().round(5).to_string(index=False))
