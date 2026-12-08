"""Benchmark frozen absolute-target models on the November 2023 validation fold."""
from __future__ import annotations

import argparse
import fcntl
import gc
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

from run_learning_curves import ROOT, SERVICES, MemoryMonitor, frozen_model, cv
from nyc_flux.features import CACHE_DIR, DEFAULT_CROSS, build_features, feature_columns
from nyc_flux.trees import stratified_subsample

import numpy as np
import pandas as pd

FRACTIONS = (.10, .20, .50, 1.)
PRIMARY = ("lasso_1se", "xgb_abs")
MODELS = (*PRIMARY, "ols", "rf_abs")
OUT = ROOT / "results/evaluation/training_size"
FOLD = cv.make_folds()[-1]


def atomic_json(path, record):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def feature_path(service):
    path = CACHE_DIR / f"{service}__x_{DEFAULT_CROSS[service]}__v7.parquet"
    if not path.exists():
        build_features(service)
    return path


def prepare(service, out):
    path = out / "cache" / f"{service}.parquet"
    if path.exists():
        return
    columns = list(dict.fromkeys(feature_columns() + [
        "ts", "zone_id", "month", cv.TARGET, cv.SEASONAL_COL, "is_dst_anomaly",
    ]))
    frame = pd.read_parquet(feature_path(service), columns=columns,
                            filters=[("ts", ">=", FOLD.train_start), ("ts", "<", FOLD.val_end)])
    train, val = cv.split_masks(frame, FOLD)
    eligible = (frame[cv.TARGET].notna() & frame[cv.SEASONAL_COL].notna() & ~frame.is_dst_anomaly)
    frame = frame.loc[eligible & (train | val)].reset_index(drop=True)
    assert not frame.duplicated(["ts", "zone_id"]).any()
    train, val = cv.split_masks(frame, FOLD)
    archive = pd.read_csv(ROOT / f"results/trees/{service}_xgb_abs_cv_folds.csv")
    reference = archive.loc[archive.fold.eq(FOLD.name)].iloc[0]
    assert train.sum() == reference.n_train and val.sum() == reference.n
    frame["fraction_min"] = np.zeros(len(frame), dtype="float64")
    pool = frame.loc[train, ["zone_id", "month"]].reset_index(drop=True)
    previous = np.zeros(len(pool), dtype=bool)
    rank = np.ones(len(pool), dtype="float64")
    for fraction in FRACTIONS:
        mask = stratified_subsample(pool, frac=fraction, seed=0)
        assert np.all(mask[previous])
        rank[mask & ~previous] = fraction
        previous = mask
    assert previous.all()
    frame.loc[train, "fraction_min"] = rank
    frame = frame.sort_values("fraction_min", kind="stable")
    temp = path.with_suffix(".tmp")
    frame.to_parquet(temp, index=False, row_group_size=65536)
    temp.replace(path)


def model_for(service, name, threads):
    if name == "ols":
        from scipy.linalg import lstsq
        from nyc_flux.linear import _GramLinear, linear_design

        class GramOLS(_GramLinear):
            def _solve(self, statistics):
                return lstsq(statistics["G"], statistics["c"], cond=1e-10)[0]

        numeric, categorical = linear_design(feature_columns())
        return GramOLS(numeric, categorical, alpha=0.0), numeric + categorical
    return frozen_model(service, name, threads)


def sample_hash(frame):
    keys = pd.util.hash_pandas_object(frame[["ts", "zone_id"]], index=False)
    return hashlib.sha256(keys.to_numpy().tobytes()).hexdigest()


def worker(out, service, name, fraction, threads, path):
    model, cols = model_for(service, name, threads)
    needed = list(dict.fromkeys(cols + ["zone_id", "ts", cv.TARGET]))
    cache = out / "cache" / f"{service}.parquet"
    ref = pd.read_parquet(cache, columns=["zone_id", cv.TARGET, cv.SEASONAL_COL],
                          filters=[("fraction_min", ">", 0.)])
    full_n = len(ref)
    eligible = ~ref.zone_id.isin(cv.EMPTY_ZONES)
    scale = cv._mae(ref[cv.TARGET], ref[cv.SEASONAL_COL])
    scale_excl = cv._mae(ref.loc[eligible, cv.TARGET], ref.loc[eligible, cv.SEASONAL_COL])
    del ref, eligible
    train = pd.read_parquet(cache, columns=needed,
                            filters=[("fraction_min", ">", 0.), ("fraction_min", "<=", fraction)])
    val = pd.read_parquet(cache, columns=needed, filters=[("fraction_min", "==", 0.)])
    assert train.ts.max().month == 10 and train.ts.max() < val.ts.min()
    train = train.sort_values(["ts", "zone_id"], kind="stable")
    n_train = len(train)
    train_hash, val_hash = sample_hash(train), sample_hash(val)
    x_train, x_val = train[cols], val[cols]
    y_train, y_val = train[cv.TARGET].to_numpy(), val[cv.TARGET].to_numpy()
    excl = ~val.zone_id.isin(cv.EMPTY_ZONES).to_numpy()
    del train, val
    gc.collect()

    with MemoryMonitor() as fit_memory:
        start = time.perf_counter()
        model.fit(x_train, y_train)
        training_s = time.perf_counter() - start
    del x_train, y_train
    gc.collect()

    with MemoryMonitor() as predict_memory:
        start = time.perf_counter()
        prediction = model.predict(x_val)
        prediction_s = time.perf_counter() - start

    mae = cv._mae(y_val, prediction)
    mae_excl = cv._mae(y_val[excl], prediction[excl])
    curve = getattr(model, "holdout_curve_", None)
    mib = 2**20
    row = dict(
        service=service, model=name, fold=FOLD.name, fraction=fraction,
        n_train=n_train, n_full_training=full_n, actual_fraction=n_train/full_n,
        n_validation=len(y_val), n_validation_excl_empty=int(excl.sum()),
        training_seconds=training_s, prediction_seconds=prediction_s,
        fit_baseline_rss_mib=fit_memory.baseline/mib, fit_peak_rss_mib=fit_memory.peak/mib,
        predict_baseline_rss_mib=predict_memory.baseline/mib,
        predict_peak_rss_mib=predict_memory.peak/mib,
        peak_rss_mib=max(fit_memory.peak, predict_memory.peak)/mib,
        mae=mae, rmse=cv._rmse(y_val, prediction), mase=mae/scale if scale else None,
        mase_scale=scale, mae_excl_empty=mae_excl,
        rmse_excl_empty=cv._rmse(y_val[excl], prediction[excl]),
        mase_excl_empty=mae_excl/scale_excl if scale_excl else None,
        mase_scale_excl_empty=scale_excl, train_hash=train_hash, validation_hash=val_hash,
        best_boosting_rounds=getattr(model, "best_n_", None),
        early_stop_rounds_run=None if curve is None else len(curve),
        hit_round_cap=None if curve is None else len(curve) == model.n_estimators,
    )
    atomic_json(path, row)
    print(f"{service} {name} {fraction:.0%}: n={n_train:,}, RMSE={row['rmse']:.6f}, fit={training_s:.2f}s",
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=PRIMARY)
    parser.add_argument("--fractions", nargs="+", type=float, choices=FRACTIONS, default=FRACTIONS)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--worker", nargs=4, metavar=("SERVICE", "MODEL", "FRACTION", "PATH"))
    args = parser.parse_args()
    out = args.out.resolve()
    if args.worker:
        service, model, fraction, path = args.worker
        worker(out, service, model, float(fraction), args.threads, Path(path))
        return
    for directory in ("cache", "checkpoints", "figures"):
        (out / directory).mkdir(parents=True, exist_ok=True)
    env = os.environ | {key: str(args.threads) for key in (
        "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "ARROW_NUM_THREADS"
    )}
    with (out / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        settings = {
            "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "machine": platform.node(), "platform": platform.platform(), "python": platform.python_version(),
            "threads": args.threads, "fold": FOLD.describe(), "seed": 0,
            "script": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "packages": {p: importlib.metadata.version(p) for p in
                         ("numpy", "pandas", "psutil", "scikit-learn", "pyarrow")},
            "feature_files": {s: feature_path(s).stat().st_size for s in SERVICES},
        }
        provenance = out / "provenance.json"
        if provenance.exists() and json.loads(provenance.read_text()) != settings:
            parser.error("Existing checkpoints use a different benchmark configuration")
        atomic_json(provenance, settings)
        for name in args.models:
            for service in SERVICES:
                prepare(service, out)
                for fraction in args.fractions:
                    path = out / "checkpoints" / f"{service}_{name}_{fraction:.2f}.json"
                    if not path.exists():
                        print(f"Starting {service} {name} {fraction:.0%}", flush=True)
                        subprocess.run([sys.executable, __file__, "--out", str(out), "--threads",
                                        str(args.threads), "--worker", service, name, str(fraction),
                                        str(path)], env=env, check=True)
                    summarize(out)


def summarize(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    table = pd.DataFrame([json.loads(p.read_text()) for p in sorted((out / "checkpoints").glob("*.json"))])
    assert table.groupby(["service", "fraction"]).train_hash.nunique().eq(1).all()
    for column in ("validation_hash", "mase_scale", "n_validation", "mase_scale_excl_empty"):
        assert table.groupby("service")[column].nunique().eq(1).all()
    table = table.sort_values(["service", "model", "fraction"])
    table.to_csv(out / "metrics.csv", index=False)
    for key, title, unit in [
        ("training_seconds", "Training Time", "Seconds"),
        ("prediction_seconds", "Prediction Time", "Seconds"),
        ("peak_rss_mib", "Peak Memory Usage", "MiB"),
        ("rmse", "Validation RMSE", "log1p(pickups)"),
    ]:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
        for service, ax in zip(SERVICES, axes):
            for name, group in table[table.service.eq(service)].groupby("model"):
                ax.plot(group.n_train, group[key], "o-", label=name)
            ax.set(title=service.upper(), xlabel="Training rows", ylabel=unit)
            if ax.lines:
                ax.legend()
        fig.suptitle(f"{title} vs Training Data Size · November 2023 Fold 5")
        fig.savefig(out / "figures" / f"{key}_vs_training_size.png", dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    main()
