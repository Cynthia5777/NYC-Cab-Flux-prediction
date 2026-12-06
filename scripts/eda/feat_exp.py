"""5-fold CV checks for two candidate features: hour_of_week (linear models) and nbr_anom_3h.

Usage: python feat_exp.py <linear-models worktree> <out dir> <service> [ridge|hgb|all]
Never loads 2024.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT, OUT, SERVICE = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
WHAT = sys.argv[4] if len(sys.argv) > 4 else "all"
sys.path.insert(0, str(ROOT))
OUT.mkdir(parents=True, exist_ok=True)

from sklearn.base import BaseEstimator, RegressorMixin  # noqa: E402
from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: E402

from nyc_flux import cv, features as F, linear as L  # noqa: E402

df = F.build_features(SERVICE)
df = df[df.ts < pd.Timestamp("2024-01-01")].reset_index(drop=True)
df["hour_of_week"] = (df["dow"].astype(int) * 24 + df["hour"].astype(int)).astype("int16")

# neighbour average of anom_3h (same plain-mean adjacency as nbr_lag_1)
zone_ids = np.sort(df.zone_id.unique())
n_z = len(zone_ids)
assert (df.zone_id.to_numpy()[:n_z] == zone_ids).all()
nbrs = pd.read_csv(ROOT / "data/processed/zone_neighbors.csv")
a_mean, _ = F._neighbor_matrices(zone_ids, nbrs)
A = df["anom_3h"].to_numpy("float64").reshape(-1, n_z)
nb = np.nan_to_num(A) @ a_mean.T
w = (~np.isnan(A)).astype(float) @ a_mean.T          # renormalise over neighbours with a value
with np.errstate(invalid="ignore", divide="ignore"):
    nb = np.where(w > 0, nb / w, np.nan)
df["nbr_anom_3h"] = nb.reshape(-1).astype("float32")  # identical to the column build_features now makes

# "base" = the feature set before nbr_anom_3h was adopted (38 columns), as in the report
base = [c for c in F.feature_columns() if c != "nbr_anom_3h"]
L.CATEGORICAL.append("hour_of_week")  # shared list: linear_design treats it as one-hot
folds = cv.make_folds()
rows = []


def log(msg):
    print(msg, flush=True)


if WHAT in ("ridge", "all"):
    alphas = np.logspace(-3, 5, 17)
    variants = {
        "base": base,
        "+hour_of_week": base + ["hour_of_week"],
        "hour_of_week instead of hour,dow": [c for c in base if c not in ("hour", "dow")] + ["hour_of_week"],
        "+nbr_anom_3h": base + ["nbr_anom_3h"],
    }
    for name, cols in variants.items():
        t0 = time.time()
        path, _ = L.cv_alpha_path("ridge", df, cols, alphas, folds, verbose=False)
        path.to_csv(OUT / f"ridge_path_{SERVICE}_{name.replace(' ', '_').replace(',', '')}.csv", index=False)
        mean = path.groupby("alpha")[["rmse_excl_empty", "rmse", "rmse_busy"]].mean()
        a = mean.rmse_excl_empty.idxmin()
        per_fold = path[path.alpha == a].set_index("fold").rmse_excl_empty
        rows.append({"service": SERVICE, "model": "Ridge", "variant": name, "alpha": a,
                     **mean.loc[a].to_dict(), **{f"{k}": v for k, v in per_fold.items()},
                     "seconds": time.time() - t0})
        log(f"[ridge {SERVICE}] {name}: alpha={a:g} rmse_excl_empty={mean.loc[a].rmse_excl_empty:.5f} "
            f"({time.time() - t0:.0f}s)")
        pd.DataFrame(rows).to_csv(OUT / f"feature_cv_{SERVICE}_ridge.csv", index=False)


class TimeES(BaseEstimator, RegressorMixin):
    """HistGradientBoosting with early stopping on the last 14 days of the training rows
    (rows are ordered by time), then refit-free: keeps the early-stopped model."""

    def __init__(self, max_iter=3000, learning_rate=0.1, val_hours=336):
        self.max_iter, self.learning_rate, self.val_hours = max_iter, learning_rate, val_hours

    def fit(self, X, y):
        n_val = min(self.val_hours * n_z, len(X) // 10)
        self.m_ = HistGradientBoostingRegressor(max_iter=self.max_iter, learning_rate=self.learning_rate,
                                                early_stopping=True, n_iter_no_change=50, random_state=0)
        self.m_.fit(X.iloc[:-n_val], y[:-n_val], X_val=X.iloc[-n_val:], y_val=y[-n_val:])
        self.n_iter_ = self.m_.n_iter_
        return self

    def predict(self, X):
        return self.m_.predict(X)


if WHAT in ("hgb", "all", "hgbnew"):
    hvars = {"base": base, "+nbr_anom_3h": base + ["nbr_anom_3h"]}
    hrows = []
    if WHAT == "hgbnew":  # base already scored: keep its row, run only the new variant
        hrows = pd.read_csv(OUT / f"feature_cv_{SERVICE}_hgb.csv").query("variant == 'base'").to_dict("records")
        hvars.pop("base")
    for name, cols in hvars.items():
        t0 = time.time()
        res = cv.evaluate(TimeES(), df, cols, folds, name=name, keep_models=True, verbose=True)
        s = res.summary()
        pf = res.folds.set_index("fold").rmse_excl_empty
        hrows.append({"service": SERVICE, "model": "HGB (early-stopped)", "variant": name,
                      "rmse_excl_empty": s["rmse_excl_empty"], "rmse": s["rmse"], "rmse_busy": s["rmse_busy"],
                      **pf.to_dict(), "n_iter": [m.n_iter_ for m in res.fitted], "seconds": time.time() - t0})
        log(f"[hgb {SERVICE}] {name}: rmse_excl_empty={s['rmse_excl_empty']:.5f} iters={hrows[-1]['n_iter']} "
            f"({time.time() - t0:.0f}s)")
        pd.DataFrame(hrows).to_csv(OUT / f"feature_cv_{SERVICE}_hgb.csv", index=False)
