"""Robustness check: were the tree hyperparameters, tuned with the residual target, also good for the
absolute target used by the final models?

The XGBoost sweeps / random search and the RF sweep in run_tree_models.py were run with the residual
target (y - same_hour_8wk_mean). The final models use the absolute target with those settings
(only the number of boosting rounds was re-chosen by early stopping). This script re-runs a small
search with the ABSOLUTE target on the same 20% tuning subsample and the same 5 CV folds:

* XGBoost: the current tuned settings (baseline), the 5 best configurations of the residual search,
  and 25 new random draws from the same search space (new seed).
* RF: the current tuned settings (baseline) and one-factor variations of max_features,
  min_samples_leaf and max_samples around them.

Decision rule, fixed before running: keep the current settings unless some configuration beats the
baseline by more than DECISION_TOL in mean CV RMSE (log1p, excluding empty zones) on this subsample.
2024 data are never loaded.

Usage (repository root):
    python scripts/check_abs_tuning.py --stage xgb rf --services yellow fhvhv
    python scripts/check_abs_tuning.py --stage summary
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from nyc_flux.trees import RFFlux, XGBFlux  # noqa: E402
from run_tree_models import (METRIC, OUT, XGB_BASE, append_csv, best_params, cfg_key,  # noqa: E402
                             cv_record, done_keys, load, model_cols, run_cv, sample_xgb,
                             subsample_mask)

CHECK = OUT / "abs_tuning_check"
DECISION_TOL = 1e-3
N_RANDOM = 25
TOP_RESIDUAL = 5
XGB_CAP = 6000
RF_VARIATIONS = {
    "max_features": [0.33, 0.5, 0.7, 1.0],
    "min_samples_leaf": [3, 8, 10, 30],
    "max_samples": [0.25, 0.5, 0.8],
}


def log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def xgb_configs(service: str) -> list[tuple[str, dict]]:
    """Baseline first, then the best residual-search configurations, then new random draws."""
    configs = [("baseline", dict(best_params(service)["xgb"]))]
    search = pd.read_csv(OUT / f"{service}_xgb_search.csv").sort_values(METRIC)
    for rank, (_, row) in enumerate(search.head(TOP_RESIDUAL).iterrows(), 1):
        cfg = {k: (int(row[k]) if k == "max_depth" else float(row[k])) for k in XGB_BASE}
        if all(np.isclose(cfg[k], configs[0][1][k]) for k in XGB_BASE):
            continue  # the baseline itself (yellow: the residual search winner)
        configs.append((f"residual_top{rank}", cfg))
    rng = np.random.default_rng(4525)  # new seed: not the draws of the residual search
    for i in range(N_RANDOM):
        configs.append((f"random{i + 1}", sample_xgb(rng)))
    return configs


def stage_xgb(service: str, args) -> None:
    df = load(service)
    sub = subsample_mask(df, args.frac)
    cols = model_cols()
    path = CHECK / f"{service}_xgb.csv"
    seen = done_keys(path)
    for label, cfg in xgb_configs(service):
        key = cfg_key(cfg)
        if key in seen:
            continue
        model = XGBFlux(**cfg, residual=False, n_estimators=XGB_CAP, refit=False, n_jobs=args.n_jobs)
        res = run_cv(model, df, cols, train_rows=sub, keep=True)
        rec = cv_record(res, key=key, label=label, **cfg)
        append_csv(path, rec)
        seen.add(key)
        log(f"[{service}] xgb {label}: {METRIC}={rec[METRIC]:.4f} n={rec['best_n_mean']:.0f} "
            f"cap={rec['hit_cap']} ({rec['fit_s']:.0f}s)")


def rf_configs(service: str) -> list[tuple[str, dict]]:
    base = {k: v for k, v in best_params(service)["rf"].items()
            if k in ("n_estimators", "max_features", "min_samples_leaf", "max_samples")}
    configs = [("baseline", dict(base))]
    for param, values in RF_VARIATIONS.items():
        for v in values:
            cfg = {**base, param: v}
            if cfg != base:
                configs.append((f"{param}={v}", cfg))
    return configs


def stage_rf(service: str, args) -> None:
    df = load(service)
    sub = subsample_mask(df, args.frac)
    cols = model_cols()
    path = CHECK / f"{service}_rf.csv"
    seen = done_keys(path)
    for label, cfg in rf_configs(service):
        key = cfg_key(cfg)
        if key in seen:
            continue
        res = run_cv(RFFlux(**cfg, residual=False, n_jobs=args.n_jobs), df, cols, train_rows=sub)
        rec = cv_record(res, key=key, label=label, **cfg)
        append_csv(path, rec)
        seen.add(key)
        log(f"[{service}] rf {label}: {METRIC}={rec[METRIC]:.4f} ({rec['fit_s']:.0f}s)")


def summary(services) -> None:
    lines = ["# Absolute-target tuning check", "",
             f"Mean 5-fold CV {METRIC} on the 20% tuning subsample, absolute target. "
             f"Decision rule (fixed in advance): change the settings only if a configuration beats "
             f"the baseline by more than {DECISION_TOL}.", "",
             "| service | model | configs | baseline | best | best label | baseline - best | folds best < baseline | verdict |",
             "|---|---|---|---|---|---|---|---|---|"]
    for service in services:
        for fam in ("xgb", "rf"):
            path = CHECK / f"{service}_{fam}.csv"
            if not path.exists():
                continue
            d = pd.read_csv(path)
            base = d[d.label == "baseline"].iloc[0]
            best = d.loc[d[METRIC].idxmin()]
            gap = base[METRIC] - best[METRIC]
            folds = sum(best[f"f{i}"] < base[f"f{i}"] for i in range(1, 6))
            verdict = "keep current settings" if gap <= DECISION_TOL else "flag: better settings exist"
            lines.append(f"| {service} | {fam} | {len(d)} | {base[METRIC]:.4f} | {best[METRIC]:.4f} | "
                         f"{best.label} | {gap:.4f} | {folds}/5 | {verdict} |")
    (CHECK / "README.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", nargs="+", choices=["xgb", "rf", "summary"], required=True)
    ap.add_argument("--services", nargs="+", default=["yellow", "fhvhv"])
    ap.add_argument("--frac", type=float, default=0.2)
    ap.add_argument("--n-jobs", type=int, default=-1)
    args = ap.parse_args()
    CHECK.mkdir(parents=True, exist_ok=True)
    for stage in args.stage:
        if stage == "summary":
            continue
        for service in args.services:
            t0 = time.time()
            log(f"=== {stage} / {service} ===")
            {"xgb": stage_xgb, "rf": stage_rf}[stage](service, args)
            log(f"=== {stage} / {service} done in {(time.time() - t0) / 60:.1f} min ===")
    if "summary" in args.stage:
        summary(args.services)


if __name__ == "__main__":
    main()
