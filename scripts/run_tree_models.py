"""Random forest and XGBoost on the 2023 CV folds (feature set v1 = the 39-column default after PR 10), yellow and FHVHV.

Stages (run in this order; each one is resumable: finished configurations are
read back from its CSV and skipped):

    sweep     XGBoost one-factor sweeps around a base configuration, on the
              stratified 20% subsample (training rows only; validation months
              are always scored in full). One CV-error-vs-value plot per
              hyperparameter.
    search    XGBoost random search (default 40 configurations) on the same
              subsample; seeded with the combination of the sweep optima.
    rf        Random forest one-factor sweeps (max_features, min_samples_leaf,
              max_samples) on the subsample, then the n_estimators plateau curve.
    cv        Full-data 5-fold CV of the tuned models, absolute target (final
              models) and residual target (documented comparison); error
              breakdowns; feature importance (gain / impurity and grouped
              permutation) on fold 5, absolute target.
    ablation  Drop one feature group at a time, full-data 5-fold CV (XGBoost;
              add RF with --ablation-models xgb rf). --ablation-lr 0.1 runs it
              with a larger learning rate (relative deltas only, ~4x faster).
    final     Train on all of 2023, score 2024 once: baselines, Ridge, Lasso,
              RF, XGBoost; monthly mean-bias plot.

Usage (the defaults are the settings behind results/trees/: --xgb-cap 6000,
--rf-mem-gb 6, which raises the FHVHV RF min_samples_leaf from the tuned 3 to 8):

    python scripts/run_tree_models.py --stage sweep search rf [--services yellow fhvhv]
    python scripts/run_tree_models.py --stage cv
    python scripts/run_tree_models.py --stage ablation --ablation-lr 0.1
    python scripts/run_tree_models.py --stage final
    python scripts/run_tree_models.py --stage figures

The sweep / search / rf stages tune with the residual target (as they were run);
cv fits both targets; importance, ablation and final use the absolute target.

XGBoost and RF can run on different machines, e.g. ``--stage sweep search cv
ablation --models xgb`` on one and ``--stage rf cv --models rf`` on the other:
tuned parameters, CV summaries and importance are written to one file per
model family.

Only the ``final`` stage loads 2024.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nyc_flux import cv  # noqa: E402
from nyc_flux.features import (DEFAULT_GROUPS, FEATURE_GROUPS, build_features,  # noqa: E402
                               feature_columns)
from nyc_flux.trees import (BASE_COL, RFFlux, XGBFlux, permutation_importance,  # noqa: E402
                            stratified_subsample)

OUT = ROOT / "results" / "trees"
FIG = OUT / "figures"
PRED = OUT / "predictions"   # large parquet files, git-ignored
METRIC = "rmse_excl_empty"   # main selection metric
SERVICE_COLORS = {"yellow": "#f47230", "fhvhv": "#257de0"}
MODEL_COLORS = {"seasonal_naive_lag168": "#9aa0a6", "same_hour_8wk_mean": "#5f6368",
                "historical_mean": "#00b894", "ridge": "#6a4ce2", "lasso_1se": "#c76bd6",
                "rf": "#2e9e44", "rf_abs": "#c2185b", "xgb": "#257de0", "xgb_abs": "#f47230"}

XGB_BASE = dict(learning_rate=0.1, max_depth=8, min_child_weight=1.0, subsample=0.8,
                colsample_bytree=0.8, reg_lambda=1.0, reg_alpha=0.0, gamma=0.0)
XGB_SWEEP = {
    "learning_rate": [0.02, 0.05, 0.1, 0.2, 0.3],
    "max_depth": [2, 3, 4, 6, 8, 10, 12],
    "min_child_weight": [1, 5, 20, 50, 200, 1000, 5000],
    "subsample": [0.5, 0.7, 0.8, 1.0],
    "colsample_bytree": [0.4, 0.6, 0.8, 1.0],
    "reg_lambda": [0, 1, 5, 20, 100, 500, 2000],
    "reg_alpha": [0, 0.1, 1, 5, 20, 100],
    "gamma": [0, 0.1, 1, 5],
}
RF_BASE = dict(n_estimators=100, max_features=0.33, min_samples_leaf=10, max_samples=0.5)
RF_SWEEP = {
    "max_features": [0.2, 0.33, 0.5, 0.7, 1.0],
    "min_samples_leaf": [1, 3, 10, 30, 100],
    "max_samples": [0.1, 0.25, 0.5, 0.8, 1.0],
}
RF_TOL = 5e-4  # RMSE tolerance for preferring a cheaper forest setting
RF_PLATEAU_KS = [10, 25, 50, 100, 150, 200, 300, 400, 500]


def log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

_CACHE: dict = {}


def load(service: str, with_test: bool = False) -> pd.DataFrame:
    key = (service, with_test)
    if key not in _CACHE:
        df = build_features(service)
        if not with_test:
            df = df[df["ts"] < pd.Timestamp("2024-01-01")].reset_index(drop=True)  # never load 2024
        _CACHE.clear()
        _CACHE[key] = df
    return _CACHE[key]


def model_cols(cols=None) -> list[str]:
    cols = list(cols or feature_columns())
    if BASE_COL not in cols:
        cols.append(BASE_COL)       # needed as the residual baseline even if not a feature
    return cols + ["ts"]


def subsample_mask(df: pd.DataFrame, frac: float) -> np.ndarray:
    return stratified_subsample(df, frac=frac, seed=0, keys=("zone_id", "month"))


def run_cv(model, df, cols, train_rows=None, keep=False, score_train=False, name=None):
    return cv.evaluate(model, df, cols, cv.make_folds(), name=name, verbose=False,
                       train_rows=train_rows, keep_models=keep, score_train=score_train)


def cv_record(res: cv.CVResult, **extra) -> dict:
    f = res.folds
    rec = {**extra, "rmse_excl_empty": f["rmse_excl_empty"].mean(), "rmse_all": f["rmse"].mean(),
           "rmse_busy": f["rmse_busy"].mean(), "mae_excl_empty": f["mae_excl_empty"].mean(),
           "fit_s": f["fit_s"].sum()}
    for i, v in enumerate(f["rmse_excl_empty"], 1):
        rec[f"f{i}"] = v
    if res.fitted and hasattr(res.fitted[0], "best_n_"):
        rec["best_n_mean"] = float(np.mean([m.best_n_ for m in res.fitted]))
        rec["hit_cap"] = int(sum(m.hit_cap_ for m in res.fitted))
    return rec


def append_csv(path: Path, rec: dict) -> None:
    row = pd.DataFrame([rec])
    if path.exists():   # keep the existing column order (rows copied from the CSV may be reordered)
        header = pd.read_csv(path, nrows=0).columns
        row = row.reindex(columns=header)
    row.to_csv(path, mode="a", header=not path.exists(), index=False)


def done_keys(path: Path, key: str = "key") -> set:
    return set(pd.read_csv(path)[key]) if path.exists() else set()


def sweep_done(path: Path) -> tuple[set, dict]:
    """(param, value) pairs already in a sweep CSV, and one stored row per config key
    (the base configuration appears in every sweep but is fitted only once)."""
    if not path.exists():
        return set(), {}
    d = pd.read_csv(path)
    first = d.groupby("key", as_index=False).first()
    return set(zip(d["param"], d["value"].astype(float))), {r["key"]: r for _, r in first.iterrows()}


def cfg_key(d: dict) -> str:
    return json.dumps({k: (float(v) if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool)
                           else v) for k, v in sorted(d.items())}, sort_keys=True)


# ---------------------------------------------------------------------------
# XGBoost: one-factor sweeps and random search (subsample)
# ---------------------------------------------------------------------------

def stage_sweep(service: str, args) -> None:
    df = load(service)
    sub = subsample_mask(df, args.frac)
    cols = model_cols()
    path = OUT / f"{service}_xgb_sweep.csv"
    pairs, by_key = sweep_done(path)
    for param, values in XGB_SWEEP.items():
        for v in values:
            cfg = {**XGB_BASE, param: v}
            key = cfg_key(cfg)
            if (param, float(v)) in pairs:
                continue
            if key in by_key:   # same configuration already fitted under another parameter
                append_csv(path, {**by_key[key].to_dict(), "key": key, "param": param, "value": v})
                pairs.add((param, float(v)))
                continue
            m = XGBFlux(**cfg, residual=True, refit=False, n_jobs=args.n_jobs)  # tuning ran on the residual target
            res = run_cv(m, df, cols, train_rows=sub, keep=True)
            rec = cv_record(res, key=key, param=param, value=v)
            append_csv(path, rec)
            pairs.add((param, float(v)))
            by_key[key] = pd.Series(rec)
            log(f"[{service}] sweep {param}={v}: {METRIC}={rec[METRIC]:.4f} "
                f"n={rec['best_n_mean']:.0f} cap={rec['hit_cap']} ({rec['fit_s']:.0f}s)")


def sweep_optimum(service: str) -> dict:
    s = pd.read_csv(OUT / f"{service}_xgb_sweep.csv")
    best = dict(XGB_BASE)
    for param in XGB_SWEEP:
        d = s[s["param"] == param]
        if len(d):
            best[param] = d.loc[d[METRIC].idxmin(), "value"]
    best["max_depth"] = int(best["max_depth"])
    return best


def sample_xgb(rng) -> dict:
    """Random-search space, centred on the one-factor sweep results (shallow,
    strongly regularised trees won for both services; see the sweep figure)."""
    def logu(lo, hi):
        return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
    return {
        "learning_rate": logu(0.02, 0.1),
        "max_depth": int(rng.integers(2, 8)),
        "min_child_weight": logu(10, 5000),
        "subsample": float(rng.uniform(0.6, 1.0)),
        "colsample_bytree": float(rng.uniform(0.3, 0.9)),
        "reg_lambda": logu(1, 2000),
        "reg_alpha": float(0 if rng.random() < 0.2 else logu(0.1, 100)),
        "gamma": float(0 if rng.random() < 0.4 else logu(0.01, 5)),
    }


def stage_search(service: str, args) -> None:
    df = load(service)
    sub = subsample_mask(df, args.frac)
    cols = model_cols()
    path = OUT / f"{service}_xgb_search.csv"
    rng = np.random.default_rng(2024)  # (2023 = first, too wide space; those rows stay in the CSV)
    configs = [sweep_optimum(service)] + [sample_xgb(rng) for _ in range(args.n_search)]
    seen = done_keys(path)
    for i, cfg in enumerate(configs):
        key = cfg_key(cfg)
        if key in seen:
            continue
        m = XGBFlux(**cfg, residual=True, refit=False, n_jobs=args.n_jobs)  # tuning ran on the residual target
        res = run_cv(m, df, cols, train_rows=sub, keep=True)
        rec = cv_record(res, key=key, config=i, **cfg)
        append_csv(path, rec)
        seen.add(key)
        log(f"[{service}] search {i}/{len(configs) - 1}: {METRIC}={rec[METRIC]:.4f} "
            f"n={rec['best_n_mean']:.0f} cap={rec['hit_cap']} ({rec['fit_s']:.0f}s)")
    s = pd.read_csv(path)
    best = s.loc[s[METRIC].idxmin()]
    params = {k: (int(best[k]) if k == "max_depth" else float(best[k])) for k in XGB_BASE}
    _update_params(service, "xgb", params, {"subsample_cv_rmse_excl_empty": float(best[METRIC])})
    log(f"[{service}] best XGBoost config: {params}  ({METRIC}={best[METRIC]:.4f})")


# ---------------------------------------------------------------------------
# Random forest (subsample)
# ---------------------------------------------------------------------------

def stage_rf(service: str, args) -> None:
    df = load(service)
    sub = subsample_mask(df, args.frac)
    cols = model_cols()
    path = OUT / f"{service}_rf_sweep.csv"
    pairs, by_key = sweep_done(path)
    for param, values in RF_SWEEP.items():
        for v in values:
            cfg = {**RF_BASE, param: v}
            key = cfg_key(cfg)
            if (param, float(v)) in pairs:
                continue
            if key in by_key:
                append_csv(path, {**by_key[key].to_dict(), "key": key, "param": param, "value": v})
                pairs.add((param, float(v)))
                continue
            res = run_cv(RFFlux(**cfg, residual=True, n_jobs=args.n_jobs), df, cols, train_rows=sub)  # as tuned
            rec = cv_record(res, key=key, param=param, value=v)
            append_csv(path, rec)
            pairs.add((param, float(v)))
            by_key[key] = pd.Series(rec)
            log(f"[{service}] rf {param}={v}: {METRIC}={rec[METRIC]:.4f} ({rec['fit_s']:.0f}s)")

    s = pd.read_csv(path)
    best = dict(RF_BASE)
    for param in RF_SWEEP:
        d = s[s["param"] == param]
        # Cheapest value within RF_TOL of the best one (the forest's cost grows with
        # max_features and max_samples and falls with min_samples_leaf); the
        # differences inside the tolerance are far below the fold-to-fold noise.
        ok = d[d[METRIC] <= d[METRIC].min() + RF_TOL]
        best[param] = float(ok["value"].max() if param == "min_samples_leaf" else ok["value"].min())
    best["min_samples_leaf"] = int(best["min_samples_leaf"])

    # n_estimators plateau: one 500-tree forest per fold, scored with the first k trees.
    ppath = OUT / f"{service}_rf_plateau.csv"
    if not ppath.exists():
        ok = (df[cv.SEASONAL_COL].notna() & df[cv.TARGET].notna()).to_numpy() & \
             ~df["is_dst_anomaly"].to_numpy(dtype=bool)
        rows = []
        for fold in cv.make_folds():
            tr, va = cv.split_masks(df, fold)
            tr, va = tr & ok & sub, va & ok
            m = RFFlux(**{**best, "n_estimators": max(RF_PLATEAU_KS)}, residual=True, n_jobs=args.n_jobs)
            m.fit(df.loc[tr, cols], df.loc[tr, cv.TARGET])
            keep = ~np.isin(df.loc[va, "zone_id"], cv.EMPTY_ZONES)
            yv = df.loc[va, cv.TARGET].to_numpy()
            for k, p in m.predict_staged(df.loc[va, cols], RF_PLATEAU_KS).items():
                rows.append({"fold": fold.name, "n_estimators": k,
                             METRIC: float(np.sqrt(np.mean((p[keep] - yv[keep]) ** 2)))})
            log(f"[{service}] rf plateau {fold.name} done")
            del m
        pd.DataFrame(rows).to_csv(ppath, index=False)
    p = pd.read_csv(ppath).groupby("n_estimators")[METRIC].mean()
    # smallest forest within 0.0005 RMSE of the largest one
    n_est = int(p.index[p <= p.iloc[-1] + 5e-4].min())
    best["n_estimators"] = max(n_est, 100)
    _update_params(service, "rf", best, {"plateau_rmse_excl_empty": p.to_dict()})
    log(f"[{service}] best RF config: {best}")


# ---------------------------------------------------------------------------
# Params file
# ---------------------------------------------------------------------------

def _params_path(service, model):
    # one file per model family, so XGBoost and RF can be tuned on different machines
    return OUT / f"{service}_{model.split('_')[0]}_params.json"


def _update_params(service, model, params, info=None):
    path = _params_path(service, model)
    d = json.loads(path.read_text()) if path.exists() else {}
    d[model] = params
    if info:
        d[model + "_info"] = info
    path.write_text(json.dumps(d, indent=2))


def best_params(service) -> dict:
    d = {}
    for path in [OUT / f"{service}_best_params.json"] + sorted(OUT.glob(f"{service}_*_params.json")):
        if path.exists():           # (first file: combined format of the first runs)
            d.update(json.loads(path.read_text()))
    return d


def rf_memory_safe(params: dict, n_rows: int, budget_gb: float) -> dict:
    """Raise min_samples_leaf if the forest would not fit in memory.

    A fully grown tree has about 2 * n_samples / min_samples_leaf nodes, and
    scikit-learn stores roughly 80 bytes per node.
    """
    p = dict(params)
    ms = p.get("max_samples") or 1.0
    while True:
        nodes = 2 * n_rows * ms / p["min_samples_leaf"]
        gb = p["n_estimators"] * nodes * 80 / 1e9
        if gb <= budget_gb:
            return p
        p["min_samples_leaf"] = int(np.ceil(p["min_samples_leaf"] * 1.5))
        log(f"  RF memory estimate {gb:.1f} GB > {budget_gb} GB: min_samples_leaf -> {p['min_samples_leaf']}")


# ---------------------------------------------------------------------------
# Full-data CV, breakdowns, importance
# ---------------------------------------------------------------------------

def _models(service, args, df=None, residual=False, drop=(), n_rows=None):
    """Tuned XGBoost and RF (None for a family that has not been tuned yet).

    Absolute target by default, as in the final models (results/trees/TARGET_DECISION.md);
    importance and ablation use this default.
    """
    bp = best_params(service)
    xgb = XGBFlux(**bp["xgb"], residual=residual, drop_features=drop, n_estimators=args.xgb_cap,
                  n_jobs=args.n_jobs) if "xgb" in bp else None
    rf = None
    if "rf" in bp:
        rfp = rf_memory_safe(bp["rf"], n_rows or 2_000_000, args.rf_mem_gb)
        rf = RFFlux(**rfp, residual=residual, drop_features=drop, n_jobs=args.n_jobs)
    return xgb, rf


def stage_cv(service: str, args) -> None:
    df = load(service)
    cols = model_cols()
    n5 = int(cv.split_masks(df, cv.make_folds()[-1])[0].sum())
    PRED.mkdir(parents=True, exist_ok=True)
    for name, residual, kind in [("xgb", True, "xgb"), ("rf", True, "rf"),
                                 ("xgb_abs", False, "xgb"), ("rf_abs", False, "rf")]:
        if kind not in args.models:
            continue
        summ_path = OUT / f"{service}_{kind}_cv_summary.csv"
        if name in done_keys(summ_path, "model"):
            continue
        if kind == "rf" and not residual and "rf_abs" in args.skip:
            continue
        xgb, rf = _models(service, args, residual=residual, n_rows=n5)
        model = xgb if kind == "xgb" else rf
        log(f"[{service}] full CV {name} ...")
        res = run_cv(model, df, cols, keep=(kind == "xgb"), score_train=(kind == "xgb"), name=name)
        # Residual-target runs are kept only as the target comparison (archive/residual_target/).
        fold_dir = OUT / "archive" / "residual_target" if residual else OUT
        fold_dir.mkdir(parents=True, exist_ok=True)
        res.folds.assign(model=name).to_csv(fold_dir / f"{service}_{name}_cv_folds.csv", index=False)
        rec = cv_record(res, model=name, train_rmse=res.folds["train_rmse"].mean())
        append_csv(summ_path, rec)
        log(f"[{service}] {name}: {METRIC}={rec[METRIC]:.4f} all={rec['rmse_all']:.4f} "
            f"busy={rec['rmse_busy']:.4f}  folds={[round(rec[f'f{i}'], 4) for i in range(1, 6)]}")
        res.predictions.to_parquet(PRED / f"{service}_{name}_cv.parquet", index=False)
        if not residual:     # breakdowns only for the final (absolute-target) models
            for k, t in cv.breakdown(res).items():
                t.to_csv(OUT / f"{service}_{name}_breakdown_{k}.csv")
        # Convergence record of the absolute-target model. Note: the committed
        # *_xgb_params.json "xgb_cv" entry and archive/residual_target/*_xgb_fold5_holdout_curve.csv
        # were written by an earlier version of this stage from the residual-target run
        # (results/trees/README.md).
        if kind == "xgb" and not residual:
            meta = {"best_n": [m.best_n_ for m in res.fitted], "hit_cap": [bool(m.hit_cap_) for m in res.fitted],
                    "holdout_rmse": [m.holdout_rmse_ for m in res.fitted]}
            _update_params(service, "xgb_cv", meta)
            curve = res.fitted[-1].holdout_curve_
            pd.DataFrame({"round": np.arange(1, len(curve) + 1), "holdout_rmse": curve}).to_csv(
                OUT / f"{service}_xgb_fold5_holdout_curve.csv", index=False)
        del res
    importance(service, args, df, cols)


def importance(service, args, df, cols) -> None:
    fold = cv.make_folds()[-1]
    ok = (df[cv.SEASONAL_COL].notna() & df[cv.TARGET].notna()).to_numpy() & \
         ~df["is_dst_anomaly"].to_numpy(dtype=bool)
    tr, va = cv.split_masks(df, fold)
    tr, va = tr & ok, va & ok
    xgb, rf = _models(service, args, n_rows=int(tr.sum()))
    Xv, yv = df.loc[va, cols], df.loc[va, cv.TARGET].to_numpy()
    keep = ~np.isin(df.loc[va, "zone_id"], cv.EMPTY_ZONES)
    feats = {c: [c] for c in feature_columns()}
    groups = {g: FEATURE_GROUPS[g] for g in DEFAULT_GROUPS}
    for name, m in [("xgb", xgb), ("rf", rf)]:
        path = OUT / f"{service}_{name}_importance.csv"
        if name not in args.models or path.exists():
            continue
        frames = []
        log(f"[{service}] importance: fitting {name} on fold 5")
        m.fit(df.loc[tr, cols], df.loc[tr, cv.TARGET])
        imp = m.importance() if name == "rf" else m.importance("total_gain")
        imp = imp / imp.sum()
        perm_f = permutation_importance(m, Xv, yv, feats, mask=keep)
        perm_g = permutation_importance(m, Xv, yv, groups, mask=keep)
        frames.append(pd.DataFrame({"model": name, "level": "feature", "name": imp.index,
                                    "split_importance": imp.values,
                                    "perm_delta_rmse": perm_f.reindex(imp.index).values}))
        frames.append(pd.DataFrame({"model": name, "level": "group", "name": perm_g.index,
                                    "split_importance": [imp.reindex(FEATURE_GROUPS[g]).sum() for g in perm_g.index],
                                    "perm_delta_rmse": perm_g.values}))
        pd.concat(frames).to_csv(path, index=False)
        del m


# ---------------------------------------------------------------------------
# Ablation
# ---------------------------------------------------------------------------

def stage_ablation(service: str, args) -> None:
    df = load(service)
    path = OUT / f"{service}_ablation.csv"
    seen = done_keys(path)
    n5 = int(cv.split_masks(df, cv.make_folds()[-1])[0].sum())
    for kind in args.ablation_models:
        for g in ["(none)"] + DEFAULT_GROUPS:
            key = f"{kind}|{g}"
            if key in seen:
                continue
            drop = () if g == "(none)" else tuple(FEATURE_GROUPS[g])
            xgb, rf = _models(service, args, drop=drop, n_rows=n5)
            m = xgb if kind == "xgb" else rf
            if kind == "xgb" and args.ablation_lr:
                # Ablation compares relative CV changes, which are insensitive to the
                # learning rate; a larger rate (with early stopping) is ~4x faster.
                m.set_params(learning_rate=args.ablation_lr)
            res = run_cv(m, df, model_cols(), keep=False)
            rec = cv_record(res, key=key, model=kind, dropped_group=g,
                            learning_rate=m.get_params().get("learning_rate", np.nan))
            append_csv(path, rec)
            seen.add(key)
            log(f"[{service}] ablation {kind} -{g}: {METRIC}={rec[METRIC]:.4f} ({rec['fit_s']:.0f}s)")


# ---------------------------------------------------------------------------
# Final 2023 -> 2024 test
# ---------------------------------------------------------------------------

def stage_final(service: str, args) -> None:
    from nyc_flux.baselines import HistoricalMean, SeasonalNaive
    from nyc_flux.linear import GramLasso, GramRidge, linear_design

    df = load(service, with_test=True)
    fold = cv.final_test_fold()
    cols = feature_columns()
    bp = best_params(service)
    # Final XGBoost: fixed number of rounds from the full-data CV (the last two
    # weeks of 2023 are holiday-heavy and would be a biased early-stopping holdout).
    # Rounds per target = mean early-stopping round over the 5 full-data CV folds.
    summ = pd.read_csv(OUT / f"{service}_xgb_cv_summary.csv").set_index("model")
    n_res, n_abs = (int(round(summ.loc[m, "best_n_mean"])) for m in ("xgb", "xgb_abs"))
    lin = json.loads((ROOT / "results" / "linear" / "meta.json").read_text())[service]["best_alpha"]
    num, cat = linear_design(cols)
    n_tr = int(cv.split_masks(df, fold)[0].sum())
    rfp = rf_memory_safe(bp["rf"], n_tr, args.rf_mem_gb)
    models = [
        ("seasonal_naive_lag168", SeasonalNaive("lag_168"), ["lag_168"]),
        ("same_hour_8wk_mean", SeasonalNaive("same_hour_8wk_mean"), ["same_hour_8wk_mean"]),
        ("historical_mean", HistoricalMean(), ["zone_id", "dow", "hour"]),
        ("ridge", GramRidge(num, cat, alpha=lin["ridge"]), num + cat),
        ("lasso_1se", GramLasso(num, cat, alpha=lin["lasso_1se"]), num + cat),
        ("rf", RFFlux(**rfp, residual=True, n_jobs=args.n_jobs), model_cols()),
        ("rf_abs", RFFlux(**rfp, residual=False, n_jobs=args.n_jobs), model_cols()),
        ("xgb", XGBFlux(**bp["xgb"], residual=True, n_rounds=n_res, n_jobs=args.n_jobs), model_cols()),
        ("xgb_abs", XGBFlux(**bp["xgb"], residual=False, n_rounds=n_abs, n_jobs=args.n_jobs), model_cols()),
    ]
    if args.final_models:
        models = [t for t in models if t[0] in args.final_models]
    else:
        # The residual-target trees were a CV comparison only and are not scored on 2024;
        # pass them via --final-models explicitly to run them anyway.
        models = [t for t in models if t[0] not in ("rf", "xgb")]
    rows, preds = [], []
    for name, m, c in models:
        log(f"[{service}] final: {name}")
        res = cv.evaluate(m, df, c, [fold], name=name, verbose=False, score_train=False)
        rows.append({"model": name, **res.folds.iloc[0].drop(["fold", "val_month"]).to_dict()})
        p = res.predictions[["ts", "zone_id", "pickups", "y", "yhat"]].copy()
        p["model"] = name
        preds.append(p)
    tag = "" if not args.final_models else "_" + "_".join(args.final_models)
    pd.DataFrame(rows).to_csv(OUT / f"{service}_test2024{tag}.csv", index=False)
    P = pd.concat(preds, ignore_index=True)
    PRED.mkdir(parents=True, exist_ok=True)
    P.to_parquet(PRED / f"{service}_test2024{tag}.parquet", index=False)
    if tag:     # partial run: the monthly table is built once all parts are merged
        return
    monthly_table(service, P)


def monthly_table(service: str, P: pd.DataFrame) -> None:
    P = P[~P["zone_id"].isin(cv.EMPTY_ZONES)].copy()
    P["month"] = P["ts"].dt.month
    P["err"] = P["yhat"] - P["y"]
    mb = P.groupby(["model", "month"])["err"].agg(mean_bias="mean", rmse=lambda e: np.sqrt(np.mean(e ** 2)))
    mb.reset_index().to_csv(OUT / f"{service}_test2024_monthly.csv", index=False)


def stage_merge_final(service: str, args) -> None:
    """Merge partial final-stage outputs (run with --final-models on several machines)."""
    parts = sorted(OUT.glob(f"{service}_test2024_*.csv"))
    parts = [p for p in parts if not p.name.endswith("_monthly.csv")]
    tab = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True).drop_duplicates("model", keep="last")
    tab.to_csv(OUT / f"{service}_test2024.csv", index=False)
    P = pd.concat([pd.read_parquet(PRED / (p.stem + ".parquet")) for p in parts], ignore_index=True)
    P = P.drop_duplicates(["model", "ts", "zone_id"], keep="last")
    P.to_parquet(PRED / f"{service}_test2024.parquet", index=False)
    monthly_table(service, P)
    log(f"[{service}] merged {len(parts)} final-stage parts: {sorted(tab['model'])}")


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def _fmt(v) -> str:
    """Compact tick label for a hyperparameter value (5000.0 -> 5000, 0.33 -> 0.33)."""
    v = float(v)
    return str(int(v)) if v.is_integer() else f"{v:g}"


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)


def figures(services) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.mkdir(parents=True, exist_ok=True)

    # XGBoost sweeps: change in CV RMSE vs the base configuration, both services on one axis.
    sweeps = {s: pd.read_csv(OUT / f"{s}_xgb_sweep.csv") for s in services
              if (OUT / f"{s}_xgb_sweep.csv").exists()}
    if sweeps:
        params = list(XGB_SWEEP)
        fig, axes = plt.subplots(2, 4, figsize=(15, 6.5))
        for ax, param in zip(axes.ravel(), params):
            for s, d in sweeps.items():
                base = d[d["key"] == cfg_key(XGB_BASE)][METRIC]
                if not len(base):
                    continue
                dd = d[d["param"] == param].sort_values("value")
                fcols = [f"f{i}" for i in range(1, 6)]
                b_f = d[d["key"] == cfg_key(XGB_BASE)][fcols].to_numpy()[0]
                delta = dd[fcols].to_numpy() - b_f
                ax.errorbar([_fmt(v) for v in dd["value"]], delta.mean(1) * 1000, yerr=delta.std(1) * 1000,
                            color=SERVICE_COLORS[s], marker="o", ms=5, lw=2, capsize=3, label=s)
            ax.axhline(0, color="#9aa0a6", lw=1)
            ax.set_title(param, fontsize=11)
            _style(ax)
        axes[0, 0].set_ylabel("Δ CV RMSE vs base (×10⁻³)")
        axes[1, 0].set_ylabel("Δ CV RMSE vs base (×10⁻³)")
        axes[0, 0].legend(frameon=False)
        fig.suptitle("XGBoost one-factor sweeps (20% subsample, 5 folds, excl. empty zones; bars = fold s.d.)")
        fig.tight_layout()
        fig.savefig(FIG / "xgb_sweeps.png", dpi=150)
        plt.close(fig)

    # RF sweeps + plateau
    rfs = {s: pd.read_csv(OUT / f"{s}_rf_sweep.csv") for s in services if (OUT / f"{s}_rf_sweep.csv").exists()}
    if rfs:
        fig, axes = plt.subplots(1, 4, figsize=(16, 3.8))
        for ax, param in zip(axes, RF_SWEEP):
            for s, d in rfs.items():
                b = d[d["key"] == cfg_key(RF_BASE)][METRIC]
                dd = d[d["param"] == param].sort_values("value")
                if len(b):
                    ax.plot([_fmt(v) for v in dd["value"]], (dd[METRIC] - b.iloc[0]) * 1000, marker="o",
                            color=SERVICE_COLORS[s], lw=2, label=s)
            ax.axhline(0, color="#9aa0a6", lw=1)
            ax.set_title(param, fontsize=11)
            _style(ax)
        axes[0].set_ylabel("Δ CV RMSE vs base (×10⁻³)")
        axes[0].legend(frameon=False)
        ax = axes[3]
        for s in services:
            pp = OUT / f"{s}_rf_plateau.csv"
            if pp.exists():
                p = pd.read_csv(pp).groupby("n_estimators")[METRIC].mean()
                ax.plot(p.index, (p - p.iloc[-1]) * 1000, marker="o", color=SERVICE_COLORS[s], lw=2, label=s)
        ax.set_title("n_estimators (vs 500 trees)", fontsize=11)
        ax.set_xscale("log")
        _style(ax)
        fig.suptitle("Random forest tuning (20% subsample, 5 folds, excl. empty zones)")
        fig.tight_layout()
        fig.savefig(FIG / "rf_tuning.png", dpi=150)
        plt.close(fig)

    # XGBoost holdout learning curve (fold 5, full data)
    curves = {s: pd.read_csv(OUT / f"{s}_xgb_fold5_holdout_curve.csv") for s in services
              if (OUT / f"{s}_xgb_fold5_holdout_curve.csv").exists()}
    if curves:
        fig, ax = plt.subplots(figsize=(6.5, 4))
        for s, c in curves.items():
            ax.plot(c["round"], c["holdout_rmse"] / c["holdout_rmse"].min(), color=SERVICE_COLORS[s], lw=2, label=s)
        ax.set_ylim(0.99, 1.15)
        ax.set_xlabel("boosting round")
        ax.set_ylabel("holdout RMSE / best")
        ax.set_title("XGBoost early stopping, fold 5 (holdout = last 2 weeks of training)")
        ax.legend(frameon=False)
        _style(ax)
        fig.tight_layout()
        fig.savefig(FIG / "xgb_holdout_curve.png", dpi=150)
        plt.close(fig)

    # Ablation
    for s in services:
        path = OUT / f"{s}_ablation.csv"
        if not path.exists():
            continue
        a = pd.read_csv(path)
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        kinds = list(a["model"].unique())
        h = 0.6 / len(kinds)
        order = None
        fcols = [f"f{i}" for i in range(1, 6)]
        for k, kind in enumerate(kinds):
            d = a[a["model"] == kind]
            full = d[d["dropped_group"] == "(none)"]
            if not len(full):
                continue
            d = d[d["dropped_group"] != "(none)"].copy()
            per_fold = (d[fcols].to_numpy() - full[fcols].to_numpy()) * 1000
            d["delta"] = (d[METRIC] - full[METRIC].iloc[0]) * 1000
            d["lo"], d["hi"] = per_fold.min(1), per_fold.max(1)
            if order is None:
                order = d.sort_values("delta", ascending=False)["dropped_group"].tolist()
            d = d.set_index("dropped_group").loc[order]
            y = np.arange(len(d)) + (k - (len(kinds) - 1) / 2) * h
            ax.barh(y, d["delta"], height=h * 0.9, color=MODEL_COLORS.get(kind, "#257de0"), label=kind)
            ax.errorbar(d["delta"], y, xerr=[d["delta"] - d["lo"], d["hi"] - d["delta"]], fmt="none",
                        ecolor="#5f6368", lw=1, capsize=2)
        ax.set_yticks(np.arange(len(order)))
        ax.set_yticklabels(order)
        ax.invert_yaxis()
        ax.axvline(0, color="#9aa0a6", lw=1)
        ax.set_xlabel("Δ CV RMSE when the group is dropped (×10⁻³, excl. empty zones; bars = fold range)")
        lr = a["learning_rate"].dropna().unique() if "learning_rate" in a else []
        lr_txt = f", learning rate {lr[0]:g}" if len(lr) == 1 else ""
        ax.set_title(f"{s}: feature-group ablation (XGBoost, full data, 5 folds{lr_txt})")
        ax.legend(frameon=False)
        _style(ax)
        fig.tight_layout()
        fig.savefig(FIG / f"{s}_ablation.png", dpi=150)
        plt.close(fig)

    # Importance (grouped permutation)
    for s in services:
        paths = [p for p in (OUT / f"{s}_xgb_importance.csv", OUT / f"{s}_rf_importance.csv") if p.exists()]
        if not paths:
            continue
        imp = pd.concat([pd.read_csv(p) for p in paths])
        g = imp[imp["level"] == "group"]
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), squeeze=False)
        for ax, (kind, d) in zip(axes[0], g.groupby("model")):
            d = d.sort_values("perm_delta_rmse")
            ax.barh(d["name"], d["perm_delta_rmse"], color=MODEL_COLORS.get(kind), height=0.6)
            ax.set_title(f"{s} {kind}: grouped permutation importance (fold 5)")
            ax.set_xlabel("Δ RMSE when the group is shuffled")
            ax.set_xscale("symlog", linthresh=1e-3)
            _style(ax)
        fig.tight_layout()
        fig.savefig(FIG / f"{s}_importance.png", dpi=150)
        plt.close(fig)

    # Monthly mean bias on 2024
    tests = {s: pd.read_csv(OUT / f"{s}_test2024_monthly.csv") for s in services
             if (OUT / f"{s}_test2024_monthly.csv").exists()}
    if tests:
        fig, axes = plt.subplots(1, len(tests), figsize=(7 * len(tests), 4.5), sharey=True)
        axes = np.atleast_1d(axes)
        for ax, (s, t) in zip(axes, tests.items()):
            for model, d in t.groupby("model"):
                ax.plot(d["month"], d["mean_bias"], marker="o", ms=4, lw=2,
                        color=MODEL_COLORS.get(model, "#333333"), label=model)
            ax.axhline(0, color="#9aa0a6", lw=1)
            ax.set_xticks(range(1, 13))
            ax.set_xlabel("month of 2024")
            ax.set_title(f"{s}: mean bias (prediction − actual, log1p), excl. empty zones")
            _style(ax)
        axes[0].set_ylabel("mean bias")
        axes[-1].legend(frameon=False, fontsize=8, loc="best")
        fig.tight_layout()
        fig.savefig(FIG / "test2024_monthly_bias.png", dpi=150)
        plt.close(fig)


# ---------------------------------------------------------------------------

STAGES = {"sweep": stage_sweep, "search": stage_search, "rf": stage_rf, "cv": stage_cv,
          "ablation": stage_ablation, "final": stage_final,
          "merge_final": stage_merge_final}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", nargs="+", choices=list(STAGES) + ["figures"], required=True)
    ap.add_argument("--services", nargs="+", default=["yellow", "fhvhv"])
    ap.add_argument("--frac", type=float, default=0.2, help="subsample fraction for tuning")
    ap.add_argument("--n-search", type=int, default=40)
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--rf-mem-gb", type=float, default=6.0,
                    help="memory budget for one forest (6 GB: FHVHV min_samples_leaf 3 -> 8, as in the results)")
    ap.add_argument("--ablation-models", nargs="+", default=["xgb"], choices=["xgb", "rf"])
    ap.add_argument("--xgb-cap", type=int, default=6000,
                    help="maximum boosting rounds for full-data XGBoost (early stopping picks the number)")
    ap.add_argument("--ablation-lr", type=float, default=None,
                    help="XGBoost learning rate used in the ablation only (default: the tuned one)")
    ap.add_argument("--final-models", nargs="*", default=None,
                    help="final stage: only these models (outputs get a suffix; merge with --stage merge_final)")
    ap.add_argument("--skip", nargs="*", default=[], help="e.g. rf_abs to skip the absolute-target forest")
    ap.add_argument("--models", nargs="+", default=["xgb", "rf"], choices=["xgb", "rf"],
                    help="model families for the cv stage (lets XGBoost and RF run on different machines)")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for stage in args.stage:
        if stage == "figures":
            continue
        for s in args.services:
            t0 = time.time()
            log(f"=== {stage} / {s} ===")
            STAGES[stage](s, args)
            log(f"=== {stage} / {s} done in {(time.time() - t0) / 60:.1f} min ===")
    if "figures" in args.stage:
        figures(args.services)


if __name__ == "__main__":
    main()
