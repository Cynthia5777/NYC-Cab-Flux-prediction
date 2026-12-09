"""Correcting the 2024 under-prediction seen after the 2023 -> 2024 drift (yellow and FHVHV).

The final models are trained once on 2023 and scored on all of 2024. Yellow
pickups are 7.7% higher in 2024 (mean log1p per zone-hour +0.107), and the
absolute-target XGBoost under-predicts yellow by 0.030 log points on average
(results/trees/README.md). Two
deployment-style corrections are compared, for XGBoost (xgb_abs) and Ridge:

1. Online bias correction: subtract from each forecast the trailing mean of
   *past* residuals (only hours whose outcome is known at forecast time), at
   global, borough or zone level, with shrinkage of the zone / borough mean
   toward the coarser level. The window and level are chosen on the 2023 CV
   stream (Jul-Nov 2023, each month predicted by the fold model trained up to
   the end of the previous month), never on 2024.
2. Monthly rolling retraining: for every month of 2024, refit on all data up
   to the end of the previous month (same tuned parameters, same fixed number
   of rounds as stage_final), then predict that month.

Stages:

    predict    fit and store predictions (resumable, one parquet per fold):
               cv stream (2023 folds) and the 2024 rolling stream, per model.
    evaluate   corrections, metrics, daily-bootstrap CIs, figures, README tables.

Usage:

    python scripts/drift_correction.py --stage predict --services yellow fhvhv --models ridge xgb_abs
    python scripts/drift_correction.py --stage evaluate

The static 2024 predictions (model trained once on 2023) are read from
results/trees/predictions/{service}_test2024.parquet (written by
run_tree_models.py --stage final).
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
from nyc_flux.features import build_features, feature_columns  # noqa: E402
from nyc_flux.trees import BASE_COL, XGBFlux  # noqa: E402

OUT = ROOT / "results" / "drift_correction"
PRED = OUT / "predictions"            # git-ignored
FIG = OUT / "figures"
TREES = ROOT / "results" / "trees"
STATIC = TREES / "predictions"        # static 2024 predictions from run_tree_models.py
METRIC = "rmse_excl_empty"


def log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


# ---------------------------------------------------------------------------
# Models (finalized settings from main, never re-tuned)
# ---------------------------------------------------------------------------

def tree_cols() -> list[str]:
    cols = list(feature_columns())
    if BASE_COL not in cols:
        cols.append(BASE_COL)
    return cols + ["ts"]


def xgb_rounds(service: str, model: str = "xgb_abs") -> int:
    # Same rule as run_tree_models.stage_final: mean early-stopping round of the
    # full-data 5-fold CV of the absolute-target model.
    summ = pd.read_csv(TREES / f"{service}_xgb_cv_summary.csv").set_index("model")
    return int(round(summ.loc[model, "best_n_mean"]))


def make_model(service: str, name: str, n_jobs: int):
    params = json.loads((TREES / f"{service}_xgb_params.json").read_text())["xgb"]
    if name == "xgb_abs":
        model = XGBFlux(**params, residual=False, n_rounds=xgb_rounds(service, "xgb_abs"), n_jobs=n_jobs)
        return model, tree_cols()
    if name == "xgb_res":
        # Residual-target version (y - same_hour_8wk_mean), as in stage_final's "xgb";
        # only used as a comparison row for the 2024 bias.
        model = XGBFlux(**params, residual=True, n_rounds=xgb_rounds(service, "xgb"), n_jobs=n_jobs)
        return model, tree_cols()
    if name == "ridge":
        from nyc_flux.linear import GramRidge, linear_design
        meta = json.loads((ROOT / "results" / "linear" / "meta.json").read_text())
        alpha = meta[service]["best_alpha"]["ridge"]
        num, cat = linear_design(feature_columns())
        return GramRidge(num, cat, alpha=alpha), num + cat
    raise ValueError(name)


# ---------------------------------------------------------------------------
# Folds
# ---------------------------------------------------------------------------

def rolling_folds(year: int = 2024, warmup_hours: int = 168) -> list[cv.Fold]:
    """Monthly expanding-window refits through ``year``: month m is predicted by
    a model trained on everything from the 2023 warm-up up to the end of m-1.
    January is the static final model (trained on all of 2023), so it is not
    refitted here."""
    start = pd.Timestamp("2023-01-01") + pd.Timedelta(hours=warmup_hours)
    folds = []
    for m in range(2, 13):
        vs = pd.Timestamp(year=year, month=m, day=1)
        ve = vs + pd.offsets.MonthBegin(1)
        folds.append(cv.Fold(f"roll{m:02d}", start, vs, vs, ve))
    return folds


def static_cv_fold(warmup_hours: int = 168) -> list[cv.Fold]:
    """2023 analogue of the static deployment: the fold-1 model (trained Jan-Jun)
    predicts Jul-Nov without retraining. Used to choose the bias correction for
    the static 2024 model."""
    start = pd.Timestamp("2023-01-01") + pd.Timedelta(hours=warmup_hours)
    vs = pd.Timestamp("2023-07-01")
    return [cv.Fold("static", start, vs, vs, pd.Timestamp("2023-12-01"))]


# cv: the 5 CV folds = monthly retraining over Jul-Nov 2023 (choice for the rolling stream)
# cvstatic: one model, Jul-Nov 2023 (choice for the static stream)
# rolling: monthly retraining over Feb-Dec 2024
# test: the static final model (2023 -> 2024), only needed if the main file is missing
STREAMS = {"cv": cv.make_folds, "cvstatic": static_cv_fold, "rolling": rolling_folds,
           "test": lambda: [cv.final_test_fold()]}


# ---------------------------------------------------------------------------
# Stage: predict
# ---------------------------------------------------------------------------

def stage_predict(service: str, models: list[str], streams: list[str], n_jobs: int) -> None:
    PRED.mkdir(parents=True, exist_ok=True)
    df = None
    for name in models:
        for stream in streams:
            folds = STREAMS[stream]()
            for fold in folds:
                path = PRED / f"{service}_{name}_{stream}_{fold.name}.parquet"
                if path.exists():
                    continue
                if df is None:
                    df = build_features(service)
                model, cols = make_model(service, name, n_jobs)
                log(f"[{service}] {name} {stream} {fold.describe()}")
                res = cv.evaluate(model, df, cols, [fold], name=name, verbose=False, score_train=False)
                p = res.predictions[["ts", "zone_id", "pickups", "y", "yhat"]].copy()
                p["fit_s"] = float(res.folds["fit_s"].iloc[0])
                p["n_train"] = int(res.folds["n_train"].iloc[0])
                p.to_parquet(path, index=False)
                log(f"[{service}] {name} {fold.name}: {METRIC}={res.folds[METRIC].iloc[0]:.4f} "
                    f"fit={res.folds['fit_s'].iloc[0]:.0f}s n_train={res.folds['n_train'].iloc[0]:,}")


# ---------------------------------------------------------------------------
# Streams of predictions
# ---------------------------------------------------------------------------

VARIANTS = ["static", "static_bc", "rolling", "rolling_bc"]
VARIANT_LABELS = {"static": "trained once on 2023", "static_bc": "+ bias correction",
                  "rolling": "monthly retraining", "rolling_bc": "monthly retraining + bias correction"}
VARIANT_COLORS = {"static": "#257de0", "static_bc": "#f47230", "rolling": "#00b894", "rolling_bc": "#f2a600"}
PRED_COLS = ["ts", "zone_id", "pickups", "y", "yhat"]


def load_static(service: str, model: str) -> pd.DataFrame:
    team = STATIC / f"{service}_test2024.parquet"
    if team.exists():
        p = pd.read_parquet(team, filters=[("model", "=", model)])
    else:
        p = pd.read_parquet(PRED / f"{service}_{model}_test_test.parquet")
    p = p[PRED_COLS].copy()
    p["fold"] = "static"
    return p.sort_values(["ts", "zone_id"]).reset_index(drop=True)


def load_stream(service: str, model: str, stream: str) -> pd.DataFrame:
    if stream == "static":
        return load_static(service, model)
    parts = []
    if stream == "rolling":
        jan = load_static(service, model)
        jan = jan[jan["ts"] < pd.Timestamp("2024-02-01")].copy()
        jan["fold"] = "roll01"
        parts.append(jan)
    for fold in STREAMS[stream]():
        p = pd.read_parquet(PRED / f"{service}_{model}_{stream}_{fold.name}.parquet")
        p["fold"] = fold.name
        parts.append(p)
    p = pd.concat(parts, ignore_index=True)
    return p.sort_values(["ts", "zone_id"]).reset_index(drop=True)


def fit_seconds(service: str, model: str, stream: str) -> float:
    total = 0.0
    for fold in STREAMS[stream]():
        p = pd.read_parquet(PRED / f"{service}_{model}_{stream}_{fold.name}.parquet", columns=["fit_s"])
        total += float(p["fit_s"].iloc[0])
    return total


# ---------------------------------------------------------------------------
# Online bias correction (past residuals only)
# ---------------------------------------------------------------------------

LEVELS = ["global", "borough", "zone"]
WINDOWS = [24, 72, 168, 336, 672, 1344]      # hours: 1 day .. 8 weeks
SHRINK = [24, 168, 672, 2688]                # pseudo-hours pulling a zone toward its borough


class PastResiduals:
    """Trailing sums of residuals e = y - yhat on an (hour x zone) grid.

    The forecast for hour ts is issued at ts, when the outcomes of all target
    hours up to ts - 1h are known (a target hour [t, t+1h) is complete at t+1h).
    The window for hour index i is therefore rows i-W .. i-1: the current hour
    is never used. Empty zones never contribute and are never corrected.
    """

    def __init__(self, p: pd.DataFrame, zones: pd.DataFrame):
        self.hours = pd.date_range(p["ts"].min(), p["ts"].max(), freq="h")
        self.zone_ids = zones["zone_id"].to_numpy()
        h = self.hours.get_indexer(p["ts"])
        z = np.searchsorted(self.zone_ids, p["zone_id"].to_numpy())
        self.row_h = h
        self.row_z = z
        E = np.full((len(self.hours), len(self.zone_ids)), np.nan)
        E[h, z] = (p["y"] - p["yhat"]).to_numpy()
        E[:, np.isin(self.zone_ids, cv.EMPTY_ZONES)] = np.nan
        obs = ~np.isnan(E)
        self.cum_s = np.vstack([np.zeros((1, E.shape[1])), np.cumsum(np.where(obs, E, 0.0), axis=0)])
        self.cum_n = np.vstack([np.zeros((1, E.shape[1])), np.cumsum(obs, axis=0)])
        boroughs = zones["borough"].to_numpy()
        self.borough_names = np.unique(boroughs)
        self.zone_b = np.searchsorted(self.borough_names, boroughs)
        self.B = np.zeros((len(self.zone_ids), len(self.borough_names)))
        self.B[np.arange(len(self.zone_ids)), self.zone_b] = 1.0
        self.empty = np.isin(self.zone_ids, cv.EMPTY_ZONES)

    def window(self, w: int) -> tuple[np.ndarray, np.ndarray]:
        i = np.arange(len(self.hours))
        lo = np.maximum(i - w, 0)
        S = self.cum_s[i] - self.cum_s[lo]
        N = self.cum_n[i] - self.cum_n[lo]
        return S, N

    def correction(self, level: str, w: int, k: float = 0.0) -> np.ndarray:
        """Correction for every row of the stream (added to yhat)."""
        S, N = self.window(w)
        g = S.sum(1) / np.maximum(N.sum(1), 1)
        C = np.repeat(g[:, None], len(self.zone_ids), axis=1)
        if level in ("borough", "zone"):
            Sb = S @ self.B
            Nb = N @ self.B
            b = Sb / np.maximum(Nb, 1)
            b = np.where(Nb > 0, b, g[:, None])
            C = b[:, self.zone_b]
        if level == "zone":
            C = (S + k * C) / (N + k) if k > 0 else np.where(N > 0, S / np.maximum(N, 1), C)
        C[:, self.empty] = 0.0
        return C[self.row_h, self.row_z]


def method_key(level: str, w: int, k: float) -> str:
    return f"{level}_w{w}" + (f"_k{int(k)}" if level == "zone" else "")


def method_grid():
    for level in LEVELS:
        for w in WINDOWS:
            for k in (SHRINK if level == "zone" else [0]):
                yield level, w, k


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def scores(p: pd.DataFrame, yhat: np.ndarray, busy: np.ndarray) -> dict:
    y = p["y"].to_numpy()
    e = yhat - y
    keep = ~np.isin(p["zone_id"].to_numpy(), cv.EMPTY_ZONES)
    bz = np.isin(p["zone_id"].to_numpy(), busy)
    trips = np.abs(np.expm1(yhat) - p["pickups"].to_numpy())
    return {"rmse_excl_empty": float(np.sqrt(np.mean(e[keep] ** 2))),
            "rmse_all": float(np.sqrt(np.mean(e ** 2))),
            "rmse_busy": float(np.sqrt(np.mean(e[bz] ** 2))),
            "mae_excl_empty": float(np.mean(np.abs(e[keep]))),
            "mae_trips_excl_empty": float(np.mean(trips[keep])),
            "bias_excl_empty": float(np.mean(e[keep]))}


def daily_bootstrap(p: pd.DataFrame, yhat_a: np.ndarray, yhat_b: np.ndarray,
                    n_boot: int = 1000, seed: int = 0) -> dict:
    """CI of (b - a) for RMSE (log, excl. empty) and MAE (trips per zone-hour),
    resampling whole days with replacement (keeps within-day dependence)."""
    keep = ~np.isin(p["zone_id"].to_numpy(), cv.EMPTY_ZONES)
    d = p.loc[keep, ["ts"]].copy()
    y = p["y"].to_numpy()[keep]
    obs = p["pickups"].to_numpy()[keep]
    d["day"] = d["ts"].dt.normalize()
    d["se_a"] = (yhat_a[keep] - y) ** 2
    d["se_b"] = (yhat_b[keep] - y) ** 2
    d["ae_a"] = np.abs(np.expm1(yhat_a[keep]) - obs)
    d["ae_b"] = np.abs(np.expm1(yhat_b[keep]) - obs)
    d["n"] = 1.0
    g = d.groupby("day")[["se_a", "se_b", "ae_a", "ae_b", "n"]].sum().to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), size=(n_boot, len(g)))
    tot = g[idx].sum(axis=1)
    d_rmse = np.sqrt(tot[:, 1] / tot[:, 4]) - np.sqrt(tot[:, 0] / tot[:, 4])
    d_mae = (tot[:, 3] - tot[:, 2]) / tot[:, 4]
    full = g.sum(axis=0)
    return {"d_rmse": float(np.sqrt(full[1] / full[4]) - np.sqrt(full[0] / full[4])),
            "d_rmse_lo": float(np.percentile(d_rmse, 2.5)), "d_rmse_hi": float(np.percentile(d_rmse, 97.5)),
            "d_mae_trips": float((full[3] - full[2]) / full[4]),
            "d_mae_trips_lo": float(np.percentile(d_mae, 2.5)), "d_mae_trips_hi": float(np.percentile(d_mae, 97.5))}


def bias_table(p: pd.DataFrame, yhat: np.ndarray, zones: pd.DataFrame, key: str) -> pd.DataFrame:
    keep = ~np.isin(p["zone_id"].to_numpy(), cv.EMPTY_ZONES)
    d = p.loc[keep, ["ts", "zone_id", "y"]].copy()
    d["err"] = yhat[keep] - d["y"].to_numpy()
    if key == "month":
        d["month"] = d["ts"].dt.month
    elif key == "zone_volume_quintile":
        # quintile of the zone's 2024 mean pickups (0 = quietest)
        level = p.loc[keep].groupby("zone_id")["pickups"].mean()
        q = pd.qcut(level, 5, labels=False)
        d[key] = d["zone_id"].map(q).to_numpy()
    else:
        d = d.merge(zones[["zone_id", "borough"]], on="zone_id", how="left")
    return d.groupby(key)["err"].agg(bias="mean", rmse=lambda e: float(np.sqrt(np.mean(e ** 2)))).reset_index()


def residual_target_row(service, zones, busy, summary, boots, monthly, borough, volume) -> None:
    """Comparison row: the residual-target XGBoost (y - same_hour_8wk_mean), trained
    once on 2023 (tested during model selection, not used in the final models). Also the
    same_hour_8wk_mean baseline on its own, which the residual model moves with."""
    path = PRED / f"{service}_xgb_res_test_test.parquet"
    if not path.exists():
        return
    static = load_static(service, "xgb_abs")
    res = pd.read_parquet(path).sort_values(["ts", "zone_id"]).reset_index(drop=True)
    assert static[["ts", "zone_id"]].equals(res[["ts", "zone_id"]])
    base = load_static(service, "same_hour_8wk_mean")
    assert static[["ts", "zone_id"]].equals(base[["ts", "zone_id"]])
    for model, variant, yhat in (("xgb_res", "residual_target", res["yhat"].to_numpy()),
                                 ("same_hour_8wk_mean", "static", base["yhat"].to_numpy())):
        summary.append({"service": service, "model": model, "variant": variant,
                        **scores(static, yhat, busy), "extra_compute_s": 0.0})
        for key, store in (("month", monthly), ("borough", borough), ("zone_volume_quintile", volume)):
            tab = bias_table(static, yhat, zones, key)
            tab.insert(0, "variant", variant)
            tab.insert(0, "model", model)
            tab.insert(0, "service", service)
            store.append(tab)
    boots.append({"service": service, "model": "xgb_res", "variant": "residual_target", "vs": "xgb_abs static",
                  **daily_bootstrap(static, static["yhat"].to_numpy(), res["yhat"].to_numpy())})


# ---------------------------------------------------------------------------
# Stage: evaluate
# ---------------------------------------------------------------------------

def choose_method(service: str, model: str, stream: str, zones, busy) -> tuple[pd.DataFrame, tuple]:
    """Score every correction method on a 2023 stream; return the grid and the best method."""
    p = load_stream(service, model, stream)
    pr = PastResiduals(p, zones)
    yhat = p["yhat"].to_numpy()
    rows = [{"method": "none", "level": "none", "window_h": 0, "shrink_k": 0, **scores(p, yhat, busy)}]
    for level, w, k in method_grid():
        c = pr.correction(level, w, k)
        rows.append({"method": method_key(level, w, k), "level": level, "window_h": w, "shrink_k": k,
                     **scores(p, yhat + c, busy)})
    grid = pd.DataFrame(rows)
    grid.insert(0, "stream", stream)
    grid.insert(0, "model", model)
    grid.insert(0, "service", service)
    best = grid.loc[grid[METRIC].idxmin()]
    return grid, (best["level"], int(best["window_h"]), float(best["shrink_k"]))


def stage_evaluate(services: list[str], models: list[str]) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    zones = pd.read_csv(ROOT / "data" / "processed" / "zones.csv").sort_values("zone_id").reset_index(drop=True)
    grids, summary, boots, monthly, borough, chosen, volume = [], [], [], [], [], [], []
    for service in services:
        busy = cv.busy_zones(build_features(service))
        for model in models:
            # 1. choose the correction on 2023 only
            methods = {}
            for variant, stream in (("static_bc", "cvstatic"), ("rolling_bc", "cv")):
                grid, best = choose_method(service, model, stream, zones, busy)
                grids.append(grid)
                methods[variant] = best
                none = grid.loc[grid["method"] == "none", METRIC].iloc[0]
                best_rmse = grid[METRIC].min()
                chosen.append({"service": service, "model": model, "variant": variant, "chosen_on": stream,
                               "level": best[0], "window_h": best[1], "shrink_k": best[2],
                               "cv_rmse_none": none, "cv_rmse_corrected": best_rmse})
                log(f"[{service}] {model} {variant}: chose {method_key(*best)} on {stream} "
                    f"({none:.4f} -> {best_rmse:.4f})")
            # 2. apply to 2024
            preds = {}
            static = load_stream(service, model, "static")
            rolling = load_stream(service, model, "rolling")
            assert static[["ts", "zone_id"]].equals(rolling[["ts", "zone_id"]])
            preds["static"] = static["yhat"].to_numpy()
            preds["rolling"] = rolling["yhat"].to_numpy()
            cost = {"static": 0.0, "rolling": fit_seconds(service, model, "rolling")}
            for variant, base in (("static_bc", static), ("rolling_bc", rolling)):
                t0 = time.perf_counter()
                c = PastResiduals(base, zones).correction(*methods[variant])
                cost[variant] = cost[variant.replace("_bc", "")] + time.perf_counter() - t0
                preds[variant] = base["yhat"].to_numpy() + c
            for v in VARIANTS:
                summary.append({"service": service, "model": model, "variant": v,
                                **scores(static, preds[v], busy), "extra_compute_s": cost[v]})
                for t in (("month", monthly), ("borough", borough), ("zone_volume_quintile", volume)):
                    tab = bias_table(static, preds[v], zones, t[0])
                    tab.insert(0, "variant", v)
                    tab.insert(0, "model", model)
                    tab.insert(0, "service", service)
                    t[1].append(tab)
                if v != "static":
                    boots.append({"service": service, "model": model, "variant": v, "vs": "static",
                                  **daily_bootstrap(static, preds["static"], preds[v])})
            boots.append({"service": service, "model": model, "variant": "rolling_bc", "vs": "rolling",
                          **daily_bootstrap(static, preds["rolling"], preds["rolling_bc"])})
            out = static[["ts", "zone_id", "pickups", "y"]].copy()
            for v in VARIANTS:
                out[v] = preds[v]
            out.to_parquet(PRED / f"{service}_{model}_2024_variants.parquet", index=False)
            log(f"[{service}] {model} 2024 done")
        residual_target_row(service, zones, busy, summary, boots, monthly, borough, volume)
    pd.concat(grids).to_csv(OUT / "method_grid_cv2023.csv", index=False)
    pd.DataFrame(chosen).to_csv(OUT / "chosen_methods.csv", index=False)
    pd.DataFrame(summary).to_csv(OUT / "summary_2024.csv", index=False)
    pd.DataFrame(boots).to_csv(OUT / "bootstrap_2024.csv", index=False)
    pd.concat(monthly).to_csv(OUT / "bias_by_month_2024.csv", index=False)
    pd.concat(borough).to_csv(OUT / "bias_by_borough_2024.csv", index=False)
    pd.concat(volume).to_csv(OUT / "bias_by_zone_volume_2024.csv", index=False)
    figures(services, models)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def _style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)


def figures(services: list[str], models: list[str]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    mb = pd.read_csv(OUT / "bias_by_month_2024.csv")
    bb = pd.read_csv(OUT / "bias_by_borough_2024.csv")
    grid = pd.read_csv(OUT / "method_grid_cv2023.csv")
    focus = "xgb_abs" if "xgb_abs" in models else models[0]

    # Monthly mean bias, one panel per service x model
    fig, axes = plt.subplots(len(models), len(services), figsize=(6 * len(services), 3.6 * len(models)),
                             sharey=True, squeeze=False)
    for i, model in enumerate(models):
        for j, service in enumerate(services):
            ax = axes[i, j]
            for v in VARIANTS:
                d = mb[(mb["service"] == service) & (mb["model"] == model) & (mb["variant"] == v)]
                ax.plot(d["month"], d["bias"], marker="o", ms=5, lw=2, color=VARIANT_COLORS[v],
                        label=VARIANT_LABELS[v])
            if model == "xgb_abs":
                d = mb[(mb["service"] == service) & (mb["model"] == "xgb_res")]
                if len(d):
                    ax.plot(d["month"], d["bias"], marker="s", ms=5, lw=2, ls="--", color="#6a4ce2",
                            label="residual target (trained once)")
            ax.axhline(0, color="#666666", lw=1)
            ax.set_title(f"{service} - {model}", fontsize=11)
            ax.set_xticks(range(1, 13))
            ax.set_xlabel("month of 2024")
            _style(ax)
        axes[i, 0].set_ylabel("mean bias (yhat - y, log1p)")
    axes[-1, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("2024 monthly mean bias (excl. empty zones; < 0 = under-prediction)")
    fig.tight_layout()
    fig.savefig(FIG / "monthly_bias_2024.png", dpi=150)
    plt.close(fig)

    # Borough bias, XGBoost
    fig, axes = plt.subplots(1, len(services), figsize=(6 * len(services), 3.8), sharey=True, squeeze=False)
    for j, service in enumerate(services):
        ax = axes[0, j]
        d = bb[(bb["service"] == service) & (bb["model"] == focus)]
        names = sorted(d["borough"].unique())
        x = np.arange(len(names))
        wbar = 0.2
        for i, v in enumerate(VARIANTS):
            dv = d[d["variant"] == v].set_index("borough").reindex(names)
            ax.bar(x + (i - 1.5) * wbar, dv["bias"], width=wbar * 0.9, color=VARIANT_COLORS[v],
                   label=VARIANT_LABELS[v])
        ax.axhline(0, color="#666666", lw=1)
        ax.set_xticks(x)
        ax.set_xticklabels(names, fontsize=8)
        ax.set_title(f"{service} - {focus}", fontsize=11)
        _style(ax)
    axes[0, 0].set_ylabel("mean bias (log1p)")
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("2024 mean bias by borough")
    fig.tight_layout()
    fig.savefig(FIG / "borough_bias_2024.png", dpi=150)
    plt.close(fig)

    # 2023 choice of the window: best RMSE per level vs window, XGBoost
    fig, axes = plt.subplots(2, len(services), figsize=(6 * len(services), 7), squeeze=False)
    level_colors = {"global": "#257de0", "borough": "#f47230", "zone": "#00b894"}
    for i, stream in enumerate(["cvstatic", "cv"]):
        for j, service in enumerate(services):
            ax = axes[i, j]
            d = grid[(grid["service"] == service) & (grid["model"] == focus) & (grid["stream"] == stream)]
            none = d.loc[d["method"] == "none", METRIC].iloc[0]
            for level in LEVELS:
                dl = d[d["level"] == level].groupby("window_h")[METRIC].min()
                ax.plot([str(w) for w in dl.index], (dl - none) * 1000, marker="o", lw=2,
                        color=level_colors[level], label=level)
            ax.axhline(0, color="#666666", lw=1)
            title = "one model Jul-Nov 2023" if stream == "cvstatic" else "monthly folds Jul-Nov 2023"
            ax.set_title(f"{service} - {title}", fontsize=11)
            ax.set_xlabel("window (hours of past residuals)")
            _style(ax)
        axes[i, 0].set_ylabel("Δ RMSE vs no correction (×10⁻³)")
    axes[0, -1].legend(frameon=False, title="level\n(zone: best shrinkage)", loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.suptitle(f"Choosing the bias correction on 2023 ({focus}, excl. empty zones)")
    fig.tight_layout()
    fig.savefig(FIG / "cv2023_window_choice.png", dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", nargs="+", default=["predict", "evaluate"])
    ap.add_argument("--services", nargs="+", default=["yellow", "fhvhv"])
    ap.add_argument("--models", nargs="+", default=["ridge", "xgb_abs"])
    ap.add_argument("--streams", nargs="+", default=["cv", "rolling"])
    ap.add_argument("--n-jobs", type=int, default=-1)
    args = ap.parse_args()
    for stage in args.stage:
        if stage == "predict":
            for s in args.services:
                stage_predict(s, args.models, args.streams, args.n_jobs)
        elif stage == "evaluate":
            stage_evaluate(args.services, args.models)


if __name__ == "__main__":
    main()
