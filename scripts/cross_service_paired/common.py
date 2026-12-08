"""Shared helpers for the own-service vs cross-service experiments (results/cross_service_paired/)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from nyc_flux import cv  # noqa: E402
from nyc_flux.features import DEFAULT_GROUPS, build_features, feature_columns  # noqa: E402

OUT = ROOT / "results" / "cross_service_paired"
OUT.mkdir(parents=True, exist_ok=True)
OWN = feature_columns()                                   # 39 columns (feature set v1)
CROSS = feature_columns(DEFAULT_GROUPS + ["cross"])       # 42 = v1 + x_lag_1, x_lag_24, x_roll_mean_3
X_COLS = [c for c in CROSS if c not in OWN]
assert len(OWN) == 39 and len(CROSS) == 42 and len(X_COLS) == 3


def load(service: str) -> pd.DataFrame:
    """Main's cached feature table (2023-2024). The same table feeds own and cross models."""
    return build_features(service)


def eligible(df: pd.DataFrame) -> np.ndarray:
    """Rows used for training and scoring, exactly as nyc_flux.cv.evaluate."""
    ok = (df[cv.SEASONAL_COL].notna() & df[cv.TARGET].notna()).to_numpy()
    return ok & ~df["is_dst_anomaly"].to_numpy(dtype=bool)


def folds_all():
    return cv.make_folds() + [cv.final_test_fold()]


def metrics(y, yhat, zone, y_tr, naive_tr, zone_tr) -> dict:
    """Log-scale MAE/RMSE/MASE and raw-scale (trips) MAE/RMSE on two scopes.

    Main score = excl_empty (six empty zones removed). MASE = MAE / in-sample MAE of the
    seasonal-naive forecast (lag_168) on the training rows of the same scope (Hyndman-Koehler).
    Raw scale: expm1 of the log1p forecast (a median-type forecast; no bias correction), as in Main.
    """
    out = {}
    for scope in ("excl_empty", "all"):
        m = ~np.isin(zone, cv.EMPTY_ZONES) if scope == "excl_empty" else np.ones(len(y), bool)
        mt = ~np.isin(zone_tr, cv.EMPTY_ZONES) if scope == "excl_empty" else np.ones(len(y_tr), bool)
        e = y[m] - yhat[m]
        er = np.expm1(y[m]) - np.expm1(yhat[m])
        scale = float(np.mean(np.abs(y_tr[mt] - naive_tr[mt])))
        out.update({f"log_mae_{scope}": float(np.mean(np.abs(e))),
                    f"log_rmse_{scope}": float(np.sqrt(np.mean(e ** 2))),
                    f"mase_{scope}": float(np.mean(np.abs(e))) / scale,
                    f"raw_mae_{scope}": float(np.mean(np.abs(er))),
                    f"raw_rmse_{scope}": float(np.sqrt(np.mean(er ** 2))),
                    f"n_{scope}": int(m.sum())})
    return out


def append_row(path: Path, rec: dict) -> None:
    row = pd.DataFrame([rec])
    if path.exists():
        row = row.reindex(columns=pd.read_csv(path, nrows=0).columns)
    row.to_csv(path, mode="a", header=not path.exists(), index=False)


def done(path: Path, keys=("model", "features", "fold")) -> set:
    if not path.exists():
        return set()
    d = pd.read_csv(path)
    return set(map(tuple, d[list(keys)].astype(str).to_numpy()))
