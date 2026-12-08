"""Full-data confirmation of the absolute-target tuning check (scripts/check_abs_tuning.py).

On the 20% tuning subsample, one yellow XGBoost configuration ("residual_top2") beat the current
settings by 0.0012 mean CV RMSE, just above the 0.001 decision tolerance. This script refits that
configuration on the FULL training data of the same 5 CV folds, with the same protocol as the final
model's CV (absolute target, cap 6000 rounds, time-ordered early-stopping holdout), and compares it
fold by fold with the current settings' full-data CV (results/trees/{service}_xgb_abs_cv_folds.csv).

One fold per call, so each call stays short and the run is resumable; finished folds are skipped.
Results go to results/trees/abs_tuning_check/full_cv/. Final models, 2024 predictions and anything
downstream are not touched; 2024 data are never loaded.

Usage (repository root):
    python scripts/check_abs_tuning_full.py --service yellow --label residual_top2 --fold 1
    python scripts/check_abs_tuning_full.py --service yellow --label residual_top2 --summary
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from nyc_flux import cv  # noqa: E402
from nyc_flux.trees import XGBFlux  # noqa: E402
from run_tree_models import OUT, XGB_BASE, load, model_cols  # noqa: E402

CHECK = OUT / "abs_tuning_check"
FULL = CHECK / "full_cv"
XGB_CAP = 6000
DECISION_TOL = 1e-3


def log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def config(service: str, label: str) -> dict:
    d = pd.read_csv(CHECK / f"{service}_xgb.csv")
    row = d.loc[d["label"] == label].iloc[0]
    return {k: (int(row[k]) if k == "max_depth" else float(row[k])) for k in XGB_BASE}


def run_fold(service: str, label: str, k: int, n_jobs: int) -> None:
    path = FULL / f"{service}_xgb_{label}_folds.csv"
    if path.exists() and f"fold{k}" in set(pd.read_csv(path)["fold"]):
        log(f"fold{k} already done")
        return
    cfg = config(service, label)
    df = load(service)
    model = XGBFlux(**cfg, residual=False, n_estimators=XGB_CAP, n_jobs=n_jobs)
    res = cv.evaluate(model, df, model_cols(), [cv.make_folds()[k - 1]], name=label, verbose=False,
                      keep_models=True, score_train=False)
    f = res.folds.assign(model=label, best_n=res.fitted[0].best_n_, hit_cap=int(res.fitted[0].hit_cap_),
                         params=json.dumps(cfg, sort_keys=True))
    FULL.mkdir(parents=True, exist_ok=True)
    f.to_csv(path, mode="a", header=not path.exists(), index=False)
    log(f"[{service}] {label} fold{k}: rmse_excl_empty={f['rmse_excl_empty'].iloc[0]:.4f} "
        f"n={f['best_n'].iloc[0]} ({f['fit_s'].iloc[0]:.0f}s)")


def summary(service: str, label: str) -> None:
    new = pd.read_csv(FULL / f"{service}_xgb_{label}_folds.csv").sort_values("fold")
    base = pd.read_csv(OUT / f"{service}_xgb_abs_cv_folds.csv").sort_values("fold")
    m = base[["fold", "rmse_excl_empty", "fit_s"]].merge(
        new[["fold", "rmse_excl_empty", "fit_s", "best_n"]], on="fold", suffixes=("_current", f"_{label}"))
    m["diff"] = m[f"rmse_excl_empty_{label}"] - m["rmse_excl_empty_current"]
    m.to_csv(FULL / f"{service}_xgb_comparison.csv", index=False)
    print(m.to_string(index=False))
    if len(m) == 5:
        gain = -m["diff"].mean()
        print(f"mean gain {gain:.5f}, better in {(m['diff'] < 0).sum()}/5 folds; "
              f"{'SWITCH' if gain > DECISION_TOL else 'KEEP current settings'} (tolerance {DECISION_TOL})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--service", default="yellow")
    ap.add_argument("--label", default="residual_top2")
    ap.add_argument("--fold", type=int, nargs="*", default=[])
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--n-jobs", type=int, default=-1)
    args = ap.parse_args()
    for k in args.fold:
        run_fold(args.service, args.label, k, args.n_jobs)
    if args.summary:
        summary(args.service, args.label)


if __name__ == "__main__":
    main()
