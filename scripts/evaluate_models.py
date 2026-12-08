"""Unified evaluation of the five brief models (plus baselines) on feature set v1.

Nothing is re-trained here. The script only reads results that the model
scripts already wrote:

* 2023 CV, one row per fold and model: ``results/linear/{service}_cv_folds.csv``
  (baselines, Ridge, Lasso) and ``results/trees/{service}_{rf,xgb}_abs_cv_folds.csv``
  (the final, absolute-target tree models).
* 2024 test, one row per zone-hour and model:
  ``results/trees/predictions/{service}_test2024.parquet`` (git-ignored; written
  by ``scripts/run_tree_models.py --stage final``). Pass ``--pred-dir`` if it lives
  elsewhere.

Outputs (``results/evaluation/``):

* ``summary.csv`` - every model x service x split (CV mean, CV sd over folds,
  2024 test), RMSE / MAE / MAE in trips / MASE / relative MAE vs seasonal naive /
  bias, on the three zone scopes.
* ``cv_folds.csv`` - the per-fold rows the CV columns are built from.
* ``test2024_breakdown.csv`` - 2024 errors of every model by borough, hour of
  day, demand level, busy period, day type, rain and month (main scope:
  without the six empty zones).
* ``test2024_dm.csv`` - Diebold-Mariano tests of XGBoost against every other
  model on 2024 (daily mean squared error, Newey-West variance).
* ``figures/`` - model ladder, error by hour, by demand level, by busy period.

Metric conventions follow ``nyc_flux.cv``: errors on the log1p scale;
``mase`` = MAE / in-sample MAE of the seasonal-naive forecast (lag 168) on the
training window, all zones (Hyndman & Koehler); ``rel_mae_seasonal`` = MAE /
seasonal-naive MAE on the same evaluation rows; ``bias`` = mean(yhat - y)
(< 0: under-prediction).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nyc_flux import cv  # noqa: E402
from nyc_flux.features import build_features  # noqa: E402

OUT = ROOT / "results" / "evaluation"
FIG = OUT / "figures"
SERVICES = ("yellow", "fhvhv")

# Model order = the brief's ladder of increasing complexity (baselines first).
MODELS = {
    "seasonal_naive_lag168": "Seasonal naive (lag 168)",
    "same_hour_8wk_mean": "Same-hour 8-week mean",
    "historical_mean": "Historical mean",
    "ridge": "Ridge",
    "lasso_1se": "Lasso (1-SE)",
    "rf_abs": "Random forest",
    "xgb_abs": "XGBoost",
}
# Fold-level CSVs name the final tree models "xgb_abs" / "rf_abs" as well.
NAIVE = "seasonal_naive_lag168"
BEST = "xgb_abs"


# ---------------------------------------------------------------------------
# 2023 CV: compile the fold-level results
# ---------------------------------------------------------------------------

def cv_folds(service: str) -> pd.DataFrame:
    lin = pd.read_csv(ROOT / "results" / "linear" / f"{service}_cv_folds.csv")
    trees = [pd.read_csv(ROOT / "results" / "trees" / f"{service}_{m}_abs_cv_folds.csv") for m in ("rf", "xgb")]
    df = pd.concat([lin, *trees], ignore_index=True)
    df = df[df["model"].isin(MODELS)].copy()
    df["service"] = service
    # MASE scale (in-sample seasonal-naive MAE on the training window, all zones)
    # is the same for every model of a fold; recover it and apply it to every scope.
    df["mase_scale"] = df["mae"] / df["mase"]
    for scope in ("all", "excl_empty", "busy"):
        df[f"mase_{scope}"] = df[f"mae_{scope}"] / df["mase_scale"]
    return df


# ---------------------------------------------------------------------------
# 2024 test: row-level predictions
# ---------------------------------------------------------------------------

def load_test(service: str, pred_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Wide 2024 table (one row per zone-hour, one column per model) + context."""
    p = pd.read_parquet(pred_dir / f"{service}_test2024.parquet")
    wide = p.pivot_table(index=["ts", "zone_id"], columns="model", values="yhat", observed=True)
    obs = p[p["model"] == NAIVE].set_index(["ts", "zone_id"])[["pickups", "y"]]
    wide = obs.join(wide[list(MODELS)]).reset_index()

    f = build_features(service)
    ctx_cols = ["ts", "zone_id", "borough", "hour", "dow", "is_weekend", "holiday_federal",
                "holiday_partial_closure", "holiday_eve_period", "precip_mm", "lag_168"]
    wide = wide.merge(f[ctx_cols], on=["ts", "zone_id"], how="left", validate="one_to_one")
    assert np.allclose(wide["lag_168"], wide[NAIVE]), "seasonal naive must equal lag_168"
    busy = cv.busy_zones(f)        # >= 1 pickup/h in Jan-Jun 2023, fixed before any validation month
    # MASE scale for the final model: seasonal-naive in-sample MAE over the 2023 training rows.
    fold = cv.final_test_fold()
    tr, _ = cv.split_masks(f, fold)
    ok = tr & f["lag_168"].notna().to_numpy() & f["y"].notna().to_numpy() & ~f["is_dst_anomaly"].to_numpy(bool)
    scale = float(np.mean(np.abs(f.loc[ok, "y"] - f.loc[ok, "lag_168"])))
    meta = pd.DataFrame({"busy_zone": busy})
    meta.attrs["mase_scale"] = scale
    return wide, meta


def _metrics(y, yhat, naive, pickups) -> dict:
    e = yhat - y
    mae = float(np.mean(np.abs(e)))
    return {"n": int(len(y)), "rmse": float(np.sqrt(np.mean(e ** 2))), "mae": mae,
            "mae_trips": float(np.mean(np.abs(pickups - np.expm1(yhat)))),
            "rel_mae_seasonal": mae / float(np.mean(np.abs(naive - y))),
            "bias": float(np.mean(e))}


def test_summary(service: str, w: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    scale = meta.attrs["mase_scale"]
    scopes = cv.scope_masks(w["zone_id"], meta["busy_zone"].to_numpy())
    rows = []
    for m in MODELS:
        row = {"service": service, "model": m, "split": "test2024"}
        for scope, mask in scopes.items():
            g = w[mask]
            met = _metrics(g["y"].to_numpy(), g[m].to_numpy(), g[NAIVE].to_numpy(), g["pickups"].to_numpy())
            for k, v in met.items():
                row[f"{k}_{scope}"] = v
            row[f"mase_{scope}"] = met["mae"] / scale
        rows.append(row)
    return pd.DataFrame(rows)


def cv_summary(folds: pd.DataFrame) -> pd.DataFrame:
    keys = [f"{k}_{s}" for s in ("all", "excl_empty", "busy")
            for k in ("rmse", "mae", "mae_trips", "mase")] + ["rel_mae_seasonal", "fit_s", "predict_s"]
    g = folds.groupby(["service", "model"], sort=False)[keys]
    mean = g.mean().reset_index().assign(split="cv2023_mean")
    sd = g.std().reset_index().assign(split="cv2023_sd")
    return pd.concat([mean, sd], ignore_index=True)


# ---------------------------------------------------------------------------
# 2024 breakdowns
# ---------------------------------------------------------------------------

DAY_TYPES = ["weekday", "weekend", "federal holiday", "partial closure", "holiday-eve period"]


def slices(w: pd.DataFrame) -> dict[str, pd.Series]:
    """Categorical slice labels per row (main scope rows only)."""
    day = np.where(w["holiday_federal"] == 1, "federal holiday",
          np.where(w["holiday_eve_period"] == 1, "holiday-eve period",
          np.where(w["holiday_partial_closure"] == 1, "partial closure",
          np.where(w["is_weekend"] == 1, "weekend", "weekday"))))
    busy = cv.busy_masks(w)
    period = np.where(busy["city_busy"], "city-wide busy hour (top 5%)", "other hour")
    zone_peak = np.where(busy["zone_busy"], "zone surge (> own 95th pct)", "no surge")
    rain = pd.cut(w["precip_mm"], [-np.inf, 0.0, 1.0, 4.0, np.inf],
                  labels=["dry", "light rain (<=1 mm)", "rain (1-4 mm)", "heavy rain (>4 mm)"])
    return {
        "borough": w["borough"],
        "hour": w["ts"].dt.hour,
        "demand_level": pd.cut(w["pickups"], cv.DEMAND_BINS, labels=cv.DEMAND_LABELS),
        "busy_period": pd.Series(period, index=w.index),
        "zone_surge": pd.Series(zone_peak, index=w.index),
        "day_type": pd.Series(day, index=w.index),
        "rain_prev_hour": rain,
        "month": w["ts"].dt.month,
    }


def test_breakdown(service: str, w: pd.DataFrame) -> pd.DataFrame:
    w = w[~w["zone_id"].isin(cv.EMPTY_ZONES)].reset_index(drop=True)
    out = []
    for name, lab in slices(w).items():
        for key, idx in w.groupby(lab, observed=True).groups.items():
            g = w.loc[idx]
            for m in MODELS:
                out.append({"service": service, "slice_type": name, "slice": key, "model": m,
                            **_metrics(g["y"].to_numpy(), g[m].to_numpy(), g[NAIVE].to_numpy(),
                                       g["pickups"].to_numpy())})
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------
# Diebold-Mariano: is XGBoost's 2024 advantage larger than day-to-day noise?
# ---------------------------------------------------------------------------

def _nw_var(d: np.ndarray, lags: int) -> float:
    d = d - d.mean()
    n = len(d)
    v = d @ d / n
    for k in range(1, lags + 1):
        v += 2 * (1 - k / (lags + 1)) * (d[k:] @ d[:-k]) / n
    return v / n


def dm_tests(service: str, w: pd.DataFrame, lags: int = 7) -> pd.DataFrame:
    """Loss = squared log error averaged per day (zones are strongly cross-correlated
    within a day, so the day is the independent-ish unit); HAC variance with a
    one-week Bartlett window for the remaining serial correlation."""
    from math import erf, sqrt
    w = w[~w["zone_id"].isin(cv.EMPTY_ZONES)]
    day = w["ts"].dt.floor("D")
    se = {m: ((w[m] - w["y"]) ** 2).groupby(day).mean().to_numpy() for m in MODELS}
    rows = []
    for m in MODELS:
        if m == BEST:
            continue
        d = se[m] - se[BEST]                       # > 0: XGBoost better
        stat = d.mean() / np.sqrt(_nw_var(d, lags))
        p = 2 * (1 - 0.5 * (1 + erf(abs(stat) / sqrt(2))))
        rows.append({"service": service, "model": m, "vs": BEST, "n_days": len(d),
                     "mean_mse_diff": d.mean(), "share_days_xgb_better": float(np.mean(d > 0)),
                     "dm_stat": stat, "p_value": p})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

# Categorical slots of the reference palette, fixed order (never cycled).
SLOT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def plot_ladder(summary: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=False)
    for ax, s in zip(axes, SERVICES):
        d = summary[summary["service"] == s].set_index(["split", "model"])["rmse_excl_empty"]
        x = np.arange(len(MODELS))
        for j, (split, lab) in enumerate([("cv2023_mean", "2023 CV (mean of 5 folds)"), ("test2024", "2024 test")]):
            vals = [d[(split, m)] for m in MODELS]
            bars = ax.bar(x + (j - 0.5) * 0.38, vals, 0.36, color=SLOT[j], label=lab,
                          edgecolor="white", linewidth=1)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.004, f"{v:.3f}", ha="center",
                        va="bottom", fontsize=6.5, color=INK2, rotation=90)
        ax.set_xticks(x, [MODELS[m] for m in MODELS], rotation=30, ha="right", fontsize=8, color=INK)
        ax.set_title(f"{s.upper() if s == 'fhvhv' else s.capitalize()}: RMSE of log1p(pickups), excl. empty zones",
                     fontsize=9, color=INK, loc="left")
        ax.set_ylim(0, max(d.max() * 1.18, 0.1))
        _style(ax)
    axes[0].legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG / "model_ladder_rmse.png", dpi=200)
    plt.close(fig)


SHOW = ["historical_mean", "ridge", "rf_abs", "xgb_abs"]   # four series keeps lines readable


def plot_hour(bd: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, s in zip(axes, SERVICES):
        d = bd[(bd["service"] == s) & (bd["slice_type"] == "hour")]
        for k, m in enumerate(SHOW):
            g = d[d["model"] == m].sort_values("slice")
            ax.plot(g["slice"], g["rmse"], color=SLOT[k], lw=2, label=MODELS[m])
        ax.set_xlim(0, 23)
        ax.set_xticks(range(0, 24, 3))
        ax.set_xlabel("hour of day (target hour)", fontsize=8, color=INK2)
        ax.set_title(f"{s.upper() if s == 'fhvhv' else s.capitalize()}: 2024 RMSE by hour", fontsize=9,
                     color=INK, loc="left")
        _style(ax)
    axes[0].legend(frameon=False, fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "test2024_rmse_by_hour.png", dpi=200)
    plt.close(fig)


def plot_groups(bd: pd.DataFrame, slice_type: str, order: list, fname: str, title: str) -> None:
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, s in zip(axes, SERVICES):
        d = bd[(bd["service"] == s) & (bd["slice_type"] == slice_type)]
        keys = [k for k in order if k in set(d["slice"])]
        x = np.arange(len(keys))
        wbar = 0.8 / len(SHOW)
        for k, m in enumerate(SHOW):
            g = d[d["model"] == m].set_index("slice").reindex(keys)
            ax.bar(x + (k - (len(SHOW) - 1) / 2) * wbar, g["rmse"], wbar * 0.92, color=SLOT[k],
                   label=MODELS[m], edgecolor="white", linewidth=0.8)
        ax.set_xticks(x, keys, fontsize=7.5, color=INK, rotation=15, ha="right")
        ax.set_title(f"{s.upper() if s == 'fhvhv' else s.capitalize()}: 2024 RMSE by {title}", fontsize=9,
                     color=INK, loc="left")
        _style(ax)
    axes[0].legend(frameon=False, fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / fname, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pred-dir", type=Path, default=ROOT / "results" / "trees" / "predictions")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)

    folds = pd.concat([cv_folds(s) for s in SERVICES], ignore_index=True)
    folds.to_csv(OUT / "cv_folds.csv", index=False)
    summ, bds, dms, scales = [cv_summary(folds)], [], [], {}
    for s in SERVICES:
        print(f"[{s}] loading 2024 predictions")
        w, meta = load_test(s, args.pred_dir)
        scales[s] = meta.attrs["mase_scale"]
        summ.append(test_summary(s, w, meta))
        bds.append(test_breakdown(s, w))
        dms.append(dm_tests(s, w))
    summary = pd.concat(summ, ignore_index=True)
    order = {m: i for i, m in enumerate(MODELS)}
    summary = summary.sort_values(["service", "split", "model"], key=lambda c: c.map(order) if c.name == "model" else c)
    summary.to_csv(OUT / "summary.csv", index=False)
    bd = pd.concat(bds, ignore_index=True)
    bd.to_csv(OUT / "test2024_breakdown.csv", index=False)
    pd.concat(dms, ignore_index=True).to_csv(OUT / "test2024_dm.csv", index=False)
    pd.Series(scales, name="mase_scale_2023").to_csv(OUT / "test2024_mase_scale.csv")

    plot_ladder(summary)
    plot_hour(bd)
    plot_groups(bd, "demand_level", cv.DEMAND_LABELS, "test2024_rmse_by_demand.png", "actual demand (trips)")
    plot_groups(bd, "day_type", DAY_TYPES, "test2024_rmse_by_daytype.png", "day type")
    plot_groups(bd, "busy_period", ["other hour", "city-wide busy hour (top 5%)"],
                "test2024_rmse_by_busy.png", "busy period")
    print("done:", OUT)


if __name__ == "__main__":
    main()
