"""Summary tables: own vs cross for OLS, Lasso (1-SE) and XGBoost.

Relative improvement = (own - cross) / own, positive = cross-service features help.
CV mean is reported only where all 5 folds exist for BOTH feature sets; otherwise the status column says
which folds are available and no 5-fold mean is printed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import OUT

METRICS = ["log_mae", "log_rmse", "mase", "mase_main", "raw_mae", "raw_rmse"]


def load_all():
    parts = []
    for s in ("yellow", "fhvhv"):
        for kind in ("linear", "xgb"):
            p = OUT / f"{s}_{kind}_folds.csv"
            if p.exists():
                d = pd.read_csv(p)
                d["service"] = s
                # Main/repo MASE convention for the main scope: excl-empty MAE / all-zone naive scale
                d["mase_main_excl_empty"] = d["log_mae_excl_empty"] / (d["log_mae_all"] / d["mase_all"])
                parts.append(d)
    return pd.concat(parts, ignore_index=True)


def table(d, scope="excl_empty"):
    rows = []
    for (s, m), g in d.groupby(["service", "model"], sort=False):
        for period in ("cv", "fold5", "test"):
            if period == "cv":
                sub = g[g.fold.str.startswith("fold")]
            else:
                sub = g[g.fold == period]
            folds = {f: sorted(sub[sub.features == f].fold) for f in ("own", "cross")}
            common = sorted(set(folds["own"]) & set(folds["cross"]))
            if not common:
                continue
            if period == "cv" and len(common) < 5:
                status = f"partial: folds {','.join(common)}"
                continue_mean = False
            else:
                status = "complete" if period != "cv" else "complete (5 folds)"
                continue_mean = True
            if not continue_mean:
                rows.append({"service": s, "model": m, "period": "cv_mean", "status": status})
                continue
            sub = sub[sub.fold.isin(common)]
            r = {"service": s, "model": m, "period": "cv_mean" if period == "cv" else period, "status": status}
            for k in METRICS:
                col = f"{k}_{scope}"
                if col not in sub:
                    continue
                o = sub[sub.features == "own"].set_index("fold")[col]
                c = sub[sub.features == "cross"].set_index("fold")[col].reindex(o.index)
                r[f"{k}_own"], r[f"{k}_cross"] = o.mean(), c.mean()
                r[f"{k}_rel_impr_%"] = 100 * (o.mean() - c.mean()) / o.mean()
                if period == "cv":
                    tie = np.isclose(c, o, rtol=1e-7, atol=1e-9)
                    r[f"{k}_folds_cross_better"] = f"{int(((c < o) & ~tie).sum())}/{len(o)}" + (f" ({int(tie.sum())} tie)" if tie.any() else "")
            rows.append(r)
    return pd.DataFrame(rows)


def lasso_coefs():
    parts = [pd.read_csv(p) for p in sorted(OUT.glob("*_lasso_cross_coefs.csv"))]
    d = pd.concat(parts)
    cvd = d[d.fold.str.startswith("fold")]
    out = []
    for (s, m, f), g in cvd.groupby(["service", "model", "feature"], sort=False):
        t = d[(d.service == s) & (d.model == m) & (d.feature == f) & (d.fold == "test")]
        out.append({"service": s, "model": m, "feature": f,
                    "nonzero_folds": f"{int(g.nonzero.sum())}/{len(g)}",
                    "coef_std_mean_cv": g.coef_std.mean(), "coef_std_min_cv": g.coef_std.min(),
                    "coef_std_max_cv": g.coef_std.max(),
                    "coef_per_log1p_unit_mean_cv": g.coef_per_log1p_unit.mean(),
                    "coef_std_test": float(t.coef_std.iloc[0]) if len(t) else np.nan})
    return pd.DataFrame(out)


if __name__ == "__main__":
    d = load_all()
    for scope in ("excl_empty", "all"):
        t = table(d, scope)
        t.to_csv(OUT / f"summary_own_vs_cross_{scope}.csv", index=False)
    lc = lasso_coefs()
    lc.to_csv(OUT / "summary_cross_coefficients.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 50)
    t = pd.read_csv(OUT / "summary_own_vs_cross_excl_empty.csv")
    print(t.round(5).to_string(index=False))
    print(lc.round(5).to_string(index=False))
