"""Time-ordered cross-validation and evaluation for next-hour demand models.

Folds follow the project brief (expanding window over 2023):

    fold 1: train Jan-Jun  -> validate Jul
    fold 2: train Jan-Jul  -> validate Aug
    ...
    fold 5: train Jan-Oct  -> validate Nov

and the final test trains on all of 2023 (no purge gap) and scores 2024.

Buffers:

* ``warmup_hours`` (default 168): the first week of 2023 is dropped from
  training because ``lag_168`` (and the same-hour means) do not exist yet.
* ``gap_hours`` (default 0): optional purge of the last hours before each
  validation month from the *training* set. Not needed here: the target is the
  next hour only, so training targets never overlap validation targets, and
  the last training targets reappearing as lags of the first validation rows is
  information genuinely available at forecast time. With no gap the folds match
  the brief's table exactly and the final model (trained on all of 2023) is set
  up the same way. Purging one week changed the 5-fold mean RMSE by < 0.001.

Scores are reported on three zone scopes: all 263 zones (``rmse``, ``mae``),
without the six empty zones :data:`EMPTY_ZONES` (``*_excl_empty``, the main
score) and busy zones only (``*_busy``: mean >= 1 pickup/hour in Jan-Jun 2023).

Any model with ``fit(X, y)`` / ``predict(X)`` works. Data-dependent preprocessing
must live inside the model (e.g. an sklearn Pipeline) so that it is re-fit on
every training fold.
"""

from __future__ import annotations

import copy
import time
import tracemalloc
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

TARGET = "y"
SEASONAL_COL = "lag_168"  # seasonal-naive forecast: same hour last week

# Zones with (almost) no demand for any service: < 0.1 pickups/hour for both
# yellow and FHVHV over 2023-24, and physically unreachable or closed to pickups
# (Jamaica Bay, Governor's/Ellis/Liberty Island x3, Great Kills Park, Rikers).
# Kept for training and in the "all" score; excluded from the main score and
# from the repositioning problem (d_z = s_i = 0 there).
EMPTY_ZONES = (2, 103, 104, 105, 110, 199)
BUSY_MIN_PICKUPS = 1.0  # "busy" zones: mean >= 1 pickup/hour ...
BUSY_REF_END = "2023-07-01"  # ... measured before the first validation month


def busy_zones(df: pd.DataFrame, min_pickups: float = BUSY_MIN_PICKUPS,
               ref_end: str = BUSY_REF_END) -> np.ndarray:
    """Zones whose mean hourly pickups before ``ref_end`` is >= ``min_pickups``.

    Measured on Jan-Jun 2023 only (the first training window) so that the zone
    set is fixed in advance and never uses validation or test months.
    """
    ref = df.loc[df["ts"] < pd.Timestamp(ref_end)]
    m = ref.groupby("zone_id", observed=True)["pickups"].mean()
    return m.index[m >= min_pickups].to_numpy()


def scope_masks(zone_id, busy: np.ndarray) -> dict[str, np.ndarray]:
    """Row masks for the three reporting scopes: all 263 zones, without the
    empty zones (main score), and busy zones only."""
    z = np.asarray(zone_id)
    return {"all": np.ones(len(z), dtype=bool),
            "excl_empty": ~np.isin(z, EMPTY_ZONES),
            "busy": np.isin(z, busy)}


@dataclass(frozen=True)
class Fold:
    name: str
    train_start: pd.Timestamp   # inclusive
    train_end: pd.Timestamp     # exclusive (already includes the gap)
    val_start: pd.Timestamp     # inclusive
    val_end: pd.Timestamp       # exclusive

    def describe(self) -> str:
        last = self.train_end - pd.Timedelta(hours=1)
        return (f"{self.name}: train {self.train_start:%Y-%m-%d %H:%M} .. {last:%Y-%m-%d %H:%M} | "
                f"validate {self.val_start:%Y-%m-%d} .. {self.val_end - pd.Timedelta(hours=1):%Y-%m-%d}")


def make_folds(year: int = 2023, first_val_month: int = 7, last_val_month: int = 11,
               gap_hours: int = 0, warmup_hours: int = 168) -> list[Fold]:
    """Expanding-window monthly folds (defaults reproduce the brief's 5 folds)."""
    start = pd.Timestamp(year=year, month=1, day=1) + pd.Timedelta(hours=warmup_hours)
    folds = []
    for i, m in enumerate(range(first_val_month, last_val_month + 1), 1):
        vs = pd.Timestamp(year=year, month=m, day=1)
        ve = vs + pd.offsets.MonthBegin(1)
        folds.append(Fold(f"fold{i}", start, vs - pd.Timedelta(hours=gap_hours), vs, ve))
    return folds


def final_test_fold(train_year: int = 2023, test_year: int = 2024,
                    gap_hours: int = 0, warmup_hours: int = 168) -> Fold:
    """Train on the whole of ``train_year`` and test on the whole of ``test_year``.

    No purge gap by default: every hour of ``train_year`` is genuinely known
    before ``test_year`` starts, and late December holds most of the holiday
    days of the year (e.g. ``holiday_eve_period``: Dec 24, 26-31), which the
    CV training windows never contain.
    """
    start = pd.Timestamp(year=train_year, month=1, day=1) + pd.Timedelta(hours=warmup_hours)
    ts = pd.Timestamp(year=test_year, month=1, day=1)
    return Fold("test", start, ts - pd.Timedelta(hours=gap_hours), ts,
                pd.Timestamp(year=test_year + 1, month=1, day=1))


def split_masks(df: pd.DataFrame, fold: Fold) -> tuple[np.ndarray, np.ndarray]:
    ts = df["ts"]
    tr = ((ts >= fold.train_start) & (ts < fold.train_end)).to_numpy()
    va = ((ts >= fold.val_start) & (ts < fold.val_end)).to_numpy()
    return tr, va


def eligible_mask(df: pd.DataFrame) -> np.ndarray:
    """Return the rows accepted by the existing CV evaluation protocol."""
    if SEASONAL_COL not in df:
        raise KeyError(f"{SEASONAL_COL} is required for the seasonal baseline / MASE")
    ok = (df[SEASONAL_COL].notna() & df[TARGET].notna()).to_numpy()
    if "is_dst_anomaly" in df:
        ok = ok & ~df["is_dst_anomaly"].to_numpy(dtype=bool)

    return ok


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def _mae(a, b) -> float:
    return float(np.mean(np.abs(np.asarray(a) - np.asarray(b))))


def _rmse(a, b) -> float:
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def point_metrics(y, yhat, y_naive=None, mase_scale: float | None = None) -> dict:
    """Errors on the log1p scale (the modelling target) plus MAE in trips.

    * ``mase``: MAE divided by the in-sample MAE of the seasonal-naive forecast
      on the training data (Hyndman & Koehler's definition). < 1 means the model
      beats "same hour last week" by more than that rule does in-sample.
    * ``rel_mae_seasonal``: MAE divided by the seasonal-naive MAE on the *same*
      evaluation rows; the most direct "how much better than last week" ratio.
    """
    y = np.asarray(y, dtype="float64")
    yhat = np.asarray(yhat, dtype="float64")
    out = {
        "n": int(len(y)),
        "rmse": _rmse(y, yhat),
        "mae": _mae(y, yhat),
        "mae_trips": _mae(np.expm1(y), np.expm1(yhat)),
    }
    if mase_scale is not None:
        out["mase"] = out["mae"] / mase_scale
    if y_naive is not None:
        out["rel_mae_seasonal"] = out["mae"] / _mae(y, y_naive)
    return out


# ---------------------------------------------------------------------------
# Cross-validation driver
# ---------------------------------------------------------------------------

@dataclass
class CVResult:
    model_name: str
    folds: pd.DataFrame                      # one row per fold
    predictions: pd.DataFrame                # ts, zone_id, borough, pickups, y, yhat, y_naive, fold
    fitted: list = field(default_factory=list, repr=False)

    def summary(self) -> pd.Series:
        """Mean over folds of every metric (and total timings)."""
        num = self.folds.select_dtypes("number")
        s = num.mean()
        for c in ("fit_s", "predict_s"):
            if c in num:
                s[c + "_total"] = num[c].sum()
        s.name = self.model_name
        return s


def _clone(model):
    try:
        from sklearn.base import clone
        return clone(model)
    except Exception:  # not an sklearn estimator
        return copy.deepcopy(model)


def evaluate(model, df: pd.DataFrame, feature_cols: list[str], folds: list[Fold] | None = None,
             name: str | None = None, track_memory: bool = False, keep_models: bool = False,
             verbose: bool = True, train_rows: np.ndarray | None = None,
             score_train: bool = True) -> CVResult:
    """Fit ``model`` on each fold's training rows and score the validation month.

    ``train_rows`` (optional boolean mask over ``df``) restricts the rows a
    model may be *trained* on, e.g. a fixed stratified subsample used only for
    hyperparameter search; validation months are always scored in full.
    ``score_train=False`` skips the (slow for large ensembles) in-sample score.

    Rows are used (for training and scoring) only if the target and
    ``lag_168`` are both observed and the hour is not a DST artefact. This drops
    the first week (no history yet), known recording gaps (target NaN) and the
    four DST hours, so every model is scored on exactly the same rows and MASE
    is always defined.
    """
    folds = folds if folds is not None else make_folds()
    name = name or type(model).__name__
    ok = eligible_mask(df)

    busy = busy_zones(df)
    rows, preds, fitted = [], [], []
    for fold in folds:
        tr, va = split_masks(df, fold)
        tr, va = tr & ok, va & ok
        if train_rows is not None:
            tr = tr & np.asarray(train_rows, dtype=bool)
        X_tr, y_tr = df.loc[tr, feature_cols], df.loc[tr, TARGET].to_numpy()
        X_va, y_va = df.loc[va, feature_cols], df.loc[va, TARGET].to_numpy()
        naive_tr = df.loc[tr, SEASONAL_COL].to_numpy()
        naive_va = df.loc[va, SEASONAL_COL].to_numpy()

        m = _clone(model)
        if track_memory:
            tracemalloc.start()
        t0 = time.perf_counter()
        m.fit(X_tr, y_tr)
        fit_s = time.perf_counter() - t0
        peak_mb = None
        if track_memory:
            peak_mb = tracemalloc.get_traced_memory()[1] / 2**20
            tracemalloc.stop()
        t0 = time.perf_counter()
        yhat = np.asarray(m.predict(X_va), dtype="float64")
        pred_s = time.perf_counter() - t0
        yhat_tr = np.asarray(m.predict(X_tr), dtype="float64") if score_train else np.full(len(y_tr), np.nan)

        mase_scale = _mae(y_tr, naive_tr)
        met = point_metrics(y_va, yhat, naive_va, mase_scale)
        met_tr = point_metrics(y_tr, yhat_tr) if score_train else {"rmse": np.nan, "mae": np.nan}
        row = {"fold": fold.name, "val_month": f"{fold.val_start:%Y-%m}", "n_train": int(tr.sum()),
               **met, "train_rmse": met_tr["rmse"], "train_mae": met_tr["mae"],
               "fit_s": fit_s, "predict_s": pred_s}
        # Same metrics on the other reporting scopes (suffix _all = all 263 zones).
        for scope, m_ in scope_masks(df.loc[va, "zone_id"], busy).items():
            for k in ("rmse", "mae", "mae_trips"):
                yy, hh = y_va[m_], yhat[m_]
                row[f"{k}_{scope}"] = (_mae(np.expm1(yy), np.expm1(hh)) if k == "mae_trips"
                                       else _rmse(yy, hh) if k == "rmse" else _mae(yy, hh))
        if track_memory:
            row["fit_peak_mb"] = peak_mb
        rows.append(row)
        if verbose:
            print(f"[{name}] {fold.name} val {fold.val_start:%Y-%m}  n_train={tr.sum():>9,}  "
                  f"RMSE={met['rmse']:.4f} (excl. empty {row['rmse_excl_empty']:.4f}, busy {row['rmse_busy']:.4f})  "
                  f"MAE={met['mae']:.4f}  MASE={met['mase']:.3f}  "
                  f"fit={fit_s:.1f}s")

        p = df.loc[va, ["ts", "zone_id", "borough", "pickups", TARGET]].copy()
        p["yhat"] = yhat
        p["y_naive"] = naive_va
        p["fold"] = fold.name
        preds.append(p)
        if keep_models:
            fitted.append(m)

    return CVResult(name, pd.DataFrame(rows), pd.concat(preds, ignore_index=True), fitted)


# ---------------------------------------------------------------------------
# Error breakdowns (borough, hour, demand level, busy periods)
# ---------------------------------------------------------------------------

DEMAND_BINS = [-np.inf, 0, 4, 19, 99, np.inf]
DEMAND_LABELS = ["0", "1-4", "5-19", "20-99", "100+"]


def _group_errors(p: pd.DataFrame, key) -> pd.DataFrame:
    def agg(g):
        return pd.Series({
            "n": len(g),
            "rmse": _rmse(g["y"], g["yhat"]),
            "mae": _mae(g["y"], g["yhat"]),
            "mae_trips": _mae(g["pickups"], np.expm1(g["yhat"])),
            "rel_mae_seasonal": _mae(g["y"], g["yhat"]) / max(_mae(g["y"], g["y_naive"]), 1e-12),
        })
    return p.groupby(key, observed=True)[["y", "yhat", "y_naive", "pickups"]].apply(agg)


def busy_masks(p: pd.DataFrame, q: float = 0.95) -> dict[str, np.ndarray]:
    """Two notions of "unusually busy".

    * ``city_busy``: hours whose city-wide total pickups are in the top (1-q)
      of the evaluated period (rush hours, events, bad weather...).
    * ``zone_busy``: zone-hours above that zone's own q-quantile in the
      evaluated period (local surges, e.g. a concert at one venue).
    """
    city = p.groupby("ts")["pickups"].transform("sum")
    zone_q = p.groupby("zone_id")["pickups"].transform(lambda s: s.quantile(q))
    return {
        "all": np.ones(len(p), dtype=bool),
        "city_busy": (city >= city.quantile(q)).to_numpy(),
        "zone_busy": ((p["pickups"] > zone_q) & (p["pickups"] > 0)).to_numpy(),
    }


def breakdown(result_or_preds) -> dict[str, pd.DataFrame]:
    """Error tables by borough, hour of day, demand level and busy periods."""
    p = result_or_preds.predictions if isinstance(result_or_preds, CVResult) else result_or_preds
    p = p.copy()
    p["hour"] = p["ts"].dt.hour
    p["demand_level"] = pd.cut(p["pickups"], DEMAND_BINS, labels=DEMAND_LABELS)
    busy = {k: _group_errors(p[m].assign(_k=k), "_k").iloc[0] for k, m in busy_masks(p).items()}
    return {
        "borough": _group_errors(p, "borough"),
        "hour": _group_errors(p, "hour"),
        "demand_level": _group_errors(p, "demand_level"),
        "busy": pd.DataFrame(busy).T,
        "fold": _group_errors(p, "fold"),
    }


def compare(results: list[CVResult]) -> pd.DataFrame:
    """Side-by-side mean-over-folds summary of several CV results."""
    cols = ["rmse", "mae", "mae_trips", "rmse_excl_empty", "mae_excl_empty", "rmse_busy", "mae_busy",
            "mase", "rel_mae_seasonal", "train_rmse",
            "fit_s_total", "predict_s_total"]
    tab = pd.DataFrame([r.summary() for r in results])
    return tab[[c for c in cols if c in tab]]
