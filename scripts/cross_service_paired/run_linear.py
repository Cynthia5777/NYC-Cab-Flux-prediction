"""OLS (alpha = 0) and Lasso (Main's 1-SE alpha): own-service (39) vs cross-service (42) features.

One shared framework per fold (5 CV folds + final 2023 -> 2024 test):
  1. fit Main's preprocessor (median impute + standardise numerics, one-hot zone/hour/dow/weather_type)
     on the 42-column linear design, training rows only;
  2. one pass over the data -> centred Gram matrix G, c (nyc_flux.linear.gram_stats);
  3. the own-service problem is the sub-block of G / c without the three x_* columns (preprocessing is
     column-wise, so this is exactly the Gram matrix the 39-column design would give);
  4. OLS: minimum-norm least squares via the eigendecomposition of G (pseudo-inverse; the design has
     exact one-hot collinearities, so plain normal equations are singular);
     Lasso: Main's coordinate descent on G with alpha = meta.json lasso_1se.
Rows, folds and scopes are those of nyc_flux.cv.evaluate. One CSV row per (model, features, fold),
appended as soon as it is computed, so the script resumes where it stopped.

usage: python scripts/cross_service_paired/run_linear.py yellow|fhvhv
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd
from scipy import linalg

from common import CROSS, OUT, OWN, ROOT, X_COLS, append_row, cv, done, eligible, folds_all, load, metrics
from nyc_flux.features import make_preprocessor
from nyc_flux.linear import gram_stats, lasso_cd, linear_design

PINV_RTOL = 1e-9


def ols_pinv(st):
    lam, V = linalg.eigh(st["G"], check_finite=False)
    keep = lam > PINV_RTOL * lam.max()
    w = V[:, keep] @ ((V[:, keep].T @ st["c"]) / lam[keep])
    return w, int((~keep).sum())


def sub(st, idx):
    return {"G": st["G"][np.ix_(idx, idx)], "c": st["c"][idx], "x_mean": st["x_mean"][idx],
            "y_mean": st["y_mean"], "yy": st["yy"], "n": st["n"]}


def main(service: str):
    alpha = json.loads((ROOT / "results/linear/meta.json").read_text())[service]["best_alpha"]["lasso_1se"]
    path = OUT / f"{service}_linear_folds.csv"
    cpath = OUT / f"{service}_lasso_cross_coefs.csv"
    seen = done(path)
    df = load(service)
    ok = eligible(df)
    num, cat = linear_design(CROSS)
    num_own, cat_own = linear_design(OWN)
    assert cat == cat_own and [c for c in num if c not in X_COLS] == num_own
    for fold in folds_all():
        todo = [(m, f) for m in ("ols", "lasso_1se") for f in ("own", "cross")
                if (m, f, fold.name) not in seen]
        if not todo:
            continue
        tr, va = cv.split_masks(df, fold)
        tr, va = tr & ok, va & ok
        t0 = time.perf_counter()
        prep = make_preprocessor(num, cat).fit(df.loc[tr, num + cat])
        Z = prep.transform(df.loc[tr, num + cat])
        st = gram_stats(Z, df.loc[tr, "y"].to_numpy())
        del Z
        t_gram = time.perf_counter() - t0
        names = prep.get_feature_names_out()
        is_x = np.array([n.replace("num__", "") in X_COLS for n in names])
        idx = {"cross": np.arange(len(names)), "own": np.flatnonzero(~is_x)}
        scale = prep.named_transformers_["num"].named_steps["scale"].scale_
        Zv = prep.transform(df.loc[va, num + cat]).tocsr()
        y_va = df.loc[va, "y"].to_numpy()
        z_va = df.loc[va, "zone_id"].to_numpy()
        y_tr = df.loc[tr, "y"].to_numpy()
        nv_tr = df.loc[tr, cv.SEASONAL_COL].to_numpy()
        z_tr = df.loc[tr, "zone_id"].to_numpy()
        for model, feats in todo:
            s = sub(st, idx[feats])
            t1 = time.perf_counter()
            if model == "ols":
                w, n_null = ols_pinv(s)
                extra = {"n_null_dirs": n_null}
            else:
                w, sweeps = lasso_cd(s, alpha)
                extra = {"alpha": alpha, "sweeps": sweeps}
            t_solve = time.perf_counter() - t1
            b = s["y_mean"] - s["x_mean"] @ w
            yhat = np.asarray(Zv[:, idx[feats]] @ w).ravel() + b
            rec = {"service": service, "model": model, "features": feats, "fold": fold.name,
                   "val_month": f"{fold.val_start:%Y-%m}" if fold.name != "test" else "2024",
                   "n_features": len(OWN) if feats == "own" else len(CROSS), "n_design_cols": len(idx[feats]),
                   "n_train": int(tr.sum()), "n_nonzero": int(np.sum(w != 0)),
                   **metrics(y_va, yhat, z_va, y_tr, nv_tr, z_tr),
                   "gram_s_shared": t_gram, "solve_s": t_solve, **extra}
            append_row(path, rec)
            print(f"[{service}] {fold.name:5s} {model:9s} {feats:5s} log RMSE excl empty "
                  f"{rec['log_rmse_excl_empty']:.5f}  MAE {rec['log_mae_excl_empty']:.5f}  "
                  f"raw RMSE {rec['raw_rmse_excl_empty']:.3f}  ({t_solve:.2f}s)", flush=True)
            if feats == "cross":   # coefficients of the three cross-service features
                for j in np.flatnonzero(is_x):
                    nm = names[j].replace("num__", "")
                    k = num.index(nm)
                    append_row(cpath, {"service": service, "model": model, "fold": fold.name, "feature": nm,
                                       "coef_std": w[j], "coef_per_log1p_unit": w[j] / scale[k],
                                       "nonzero": int(w[j] != 0)})
        del Zv


if __name__ == "__main__":
    main(sys.argv[1])
