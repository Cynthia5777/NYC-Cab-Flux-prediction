"""XGBoost own-service (39) vs cross-service (42), Main's tuned hyperparameters, absolute target.

One (service, features, fold) per call, so every run is checkpointed in its own CSV row:
* CV fold (fold1..fold5): Main's protocol for the full-data CV: early stopping on the last two weeks of the
  training window (cap 6000 rounds, patience 50), then refit on the full window with the best round count.
* test: train on all of 2023 with a fixed round count = mean best round over the 5 CV folds of the same
  feature set (Main's rule); refuses to run unless all 5 folds of that feature set are done.

usage: python scripts/cross_service_paired/run_xgb.py yellow|fhvhv own|cross fold5|...|test [n_jobs]
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd

from common import CROSS, OUT, OWN, ROOT, append_row, cv, done, eligible, load, metrics
from nyc_flux.trees import XGBFlux

CAP = 6000


def main(service, feats, fold_name, n_jobs=2):
    path = OUT / f"{service}_xgb_folds.csv"
    if ("xgb_abs", feats, fold_name) in done(path):
        print("already done"); return
    params = json.loads((ROOT / f"results/trees/{service}_xgb_params.json").read_text())["xgb"]
    cols = (OWN if feats == "own" else CROSS) + ["ts"]
    if fold_name == "test":
        d = pd.read_csv(path)
        d = d[(d.features == feats) & d.fold.str.startswith("fold")]
        if len(d) < 5:
            raise SystemExit(f"need 5 CV folds for {feats}, have {len(d)}")
        n_rounds = int(round(d["best_n"].mean()))
        fold = cv.final_test_fold()
        model = XGBFlux(**params, residual=False, n_rounds=n_rounds, n_jobs=n_jobs)
    else:
        fold = {f.name: f for f in cv.make_folds()}[fold_name]
        model = XGBFlux(**params, residual=False, n_estimators=CAP, n_jobs=n_jobs)
    df = load(service)
    ok = eligible(df)
    tr, va = cv.split_masks(df, fold)
    tr, va = tr & ok, va & ok
    Xtr, ytr = df.loc[tr, cols], df.loc[tr, "y"].to_numpy()
    y_tr, nv_tr, z_tr = ytr, df.loc[tr, cv.SEASONAL_COL].to_numpy(), df.loc[tr, "zone_id"].to_numpy()
    Xva, y_va, z_va = df.loc[va, cols], df.loc[va, "y"].to_numpy(), df.loc[va, "zone_id"].to_numpy()
    del df
    t0 = time.perf_counter()
    model.fit(Xtr, ytr)
    fit_s = time.perf_counter() - t0
    yhat = model.predict(Xva)
    rec = {"service": service, "model": "xgb_abs", "features": feats, "fold": fold_name,
           "val_month": f"{fold.val_start:%Y-%m}" if fold_name != "test" else "2024",
           "n_features": len(cols) - 1, "n_train": int(tr.sum()), **metrics(y_va, yhat, z_va, y_tr, nv_tr, z_tr),
           "best_n": model.best_n_, "hit_cap": bool(model.hit_cap_),
           "holdout_rmse": getattr(model, "holdout_rmse_", np.nan), "fit_s": fit_s, "n_jobs": n_jobs}
    append_row(path, rec)
    imp = model.importance("total_gain")
    for feat, g in (imp / imp.sum()).items():
        append_row(OUT / "xgb_importance.csv", {"service": service, "features": feats, "fold": fold_name,
                                                 "feature": feat, "gain_share": g})
    np.save(OUT / f"xgb_pred_{service}_{feats}_{fold_name}.npy", yhat.astype("float32"))
    print(f"[{service}] {feats} {fold_name}: log RMSE excl empty {rec['log_rmse_excl_empty']:.5f} "
          f"best_n {rec['best_n']} fit {fit_s:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 2)
