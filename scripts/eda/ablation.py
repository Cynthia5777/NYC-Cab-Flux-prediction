"""Feature-group ablation on the 2023 5-fold CV (never loads 2024).

Usage: python ablation.py <linear-models worktree> <out dir> <service> <ridge|hgb>
Each run drops one default feature group and re-scores. HGB uses learning_rate 0.2 with
time-based early stopping (last 14 training days) to keep the 11 x 5 fits affordable;
every variant uses the same settings, so differences are comparable.
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT, OUT, SERVICE, KIND = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4]
sys.path.insert(0, str(ROOT))
OUT.mkdir(parents=True, exist_ok=True)

from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: E402
from sklearn.base import BaseEstimator, RegressorMixin  # noqa: E402

from nyc_flux import cv, features as F, linear as L  # noqa: E402

df = F.build_features(SERVICE)
df = df[df.ts < pd.Timestamp("2024-01-01")].reset_index(drop=True)
n_z = df.zone_id.nunique()
folds = cv.make_folds()
groups = [g for g in F.DEFAULT_GROUPS if g != "data_quality"]
# The report's preliminary ablation ran on the 38-column set (before nbr_anom_3h was adopted); drop it to reproduce.
V38 = [c for c in F.feature_columns() if c != "nbr_anom_3h"]
variants = {"all default features": V38}
for g in groups:
    variants[f"without {g}"] = [c for c in F.feature_columns(exclude=(g,)) if c != "nbr_anom_3h"]


class TimeES(BaseEstimator, RegressorMixin):
    def __init__(self, learning_rate=0.2, val_hours=336):
        self.learning_rate, self.val_hours = learning_rate, val_hours

    def fit(self, X, y):
        n_val = min(self.val_hours * n_z, len(X) // 10)
        self.m_ = HistGradientBoostingRegressor(max_iter=3000, learning_rate=self.learning_rate,
                                                early_stopping=True, n_iter_no_change=30, random_state=0)
        self.m_.fit(X.iloc[:-n_val], y[:-n_val], X_val=X.iloc[-n_val:], y_val=y[-n_val:])
        self.n_iter_ = self.m_.n_iter_
        return self

    def predict(self, X):
        return self.m_.predict(X)


# Optional: ABLATION_ONLY="all default features|without rolling" runs only the listed variants.
_only = os.environ.get("ABLATION_ONLY")
if _only:
    variants = {k: v for k, v in variants.items() if k in _only.split("|")}

rows = []
out_csv = OUT / f"ablation_{SERVICE}_{KIND}.csv"
for name, cols in variants.items():
    t0 = time.time()
    if KIND == "ridge":
        path, _ = L.cv_alpha_path("ridge", df, cols, np.logspace(-3, 5, 9), folds, verbose=False)
        mean = path.groupby("alpha")[["rmse_excl_empty", "rmse", "rmse_busy"]].mean()
        a = mean.rmse_excl_empty.idxmin()
        pf = path[path.alpha == a].set_index("fold").rmse_excl_empty
        row = {"alpha": a, **mean.loc[a].to_dict(), **pf.to_dict()}
    else:
        res = cv.evaluate(TimeES(), df, cols, folds, name=name, keep_models=True, verbose=False)
        s = res.summary()
        pf = res.folds.set_index("fold").rmse_excl_empty
        row = {"rmse_excl_empty": s["rmse_excl_empty"], "rmse": s["rmse"], "rmse_busy": s["rmse_busy"],
               **pf.to_dict(), "n_iter": [m.n_iter_ for m in res.fitted]}
    rows.append({"service": SERVICE, "model": KIND, "variant": name, "n_features": len(cols), **row,
                 "seconds": time.time() - t0})
    print(f"[{KIND} {SERVICE}] {name}: {row['rmse_excl_empty']:.5f} ({time.time() - t0:.0f}s)", flush=True)
    pd.DataFrame(rows).to_csv(out_csv, index=False)
