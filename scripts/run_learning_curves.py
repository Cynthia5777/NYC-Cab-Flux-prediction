"""Frozen-v1 learning curves, with a fresh process for each measured fit."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import pandas as pd
import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nyc_flux import cv
from nyc_flux.baselines import HistoricalMean
from nyc_flux.features import build_features, feature_columns
from nyc_flux.linear import GramLasso, GramRidge, linear_design
from nyc_flux.trees import RFFlux, XGBFlux, stratified_subsample
from run_tree_models import model_cols

OUT = ROOT / "results/learning"
FRACTIONS = (.02, .05, .10, .25, .50, 1.0)
MODELS = ("historical_mean", "ridge", "lasso_1se", "rf_abs", "xgb_abs")
SERVICES = ("yellow", "fhvhv")


class MemoryMonitor:
    """Sample total process RSS, including native model allocations, every 20 ms."""

    def __enter__(self):
        self.process = psutil.Process()
        self.baseline = self.process.memory_info().rss
        self.peak = self.baseline
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.watch, daemon=True)
        self.thread.start()
        return self

    def watch(self):
        while not self.stop.wait(.02):
            self.peak = max(self.peak, self.process.memory_info().rss)

    def __exit__(self, *args):
        self.peak = max(self.peak, self.process.memory_info().rss)
        self.stop.set()
        self.thread.join()


def frozen_model(service, name, threads):
    cols = feature_columns()
    assert len(cols) == 39
    if name == "historical_mean":
        return HistoricalMean(), ["zone_id", "dow", "hour"]
    if name in ("ridge", "lasso_1se"):
        params = json.loads((ROOT / "results/linear/meta.json").read_text())[service]["best_alpha"]
        num, cat = linear_design(cols)
        constructor = GramRidge if name == "ridge" else GramLasso
        return constructor(num, cat, alpha=params[name]), num + cat
    family = "xgb" if name == "xgb_abs" else "rf"
    params = json.loads((ROOT / f"results/trees/{service}_{family}_params.json").read_text())[family]
    if family == "xgb":
        return XGBFlux(**params, residual=False, n_estimators=6000, n_rounds=None,
                       random_state=0, n_jobs=threads), model_cols(cols)
    # Main's final RF uses the same fixed memory-safe leaf size at every sample size.
    if service == "fhvhv":
        params["min_samples_leaf"] = 8
    return RFFlux(**params, residual=False, random_state=0, n_jobs=threads), model_cols(cols)


def provenance(threads):
    paths = list((ROOT / "nyc_flux").glob("*.py"))
    paths += list((ROOT / "data/processed").iterdir())
    paths += [ROOT / "results/linear/meta.json", Path(__file__)]
    paths += list((ROOT / "results/trees").glob("*_params.json"))
    hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in paths if p.is_file()}
    cpu = platform.processor()
    machine = platform.machine()
    if sys.platform == "darwin":
        cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        machine = subprocess.check_output(["sysctl", "-n", "hw.model"], text=True).strip()
    return dict(base_commit="790b4f4", source_input_sha256=hashes, python=sys.version,
                machine_model=machine, cpu=cpu, logical_cpus=psutil.cpu_count(),
                physical_cpus=psutil.cpu_count(logical=False), ram_gib=psutil.virtual_memory().total/2**30,
                threads=threads, seed=0, fractions=list(FRACTIONS),
                packages={n: importlib.metadata.version(n) for n in ("numpy", "pandas", "scikit-learn", "xgboost")},
                measurement="Fresh process per fit; RSS during cv.evaluate includes loaded data and native memory. Up to two model processes may share the machine.")


def fit_one(service, name, frac, threads):
    path = OUT / "private" / f"{service}_{name}_{frac:.2f}.json"
    if path.exists():
        return
    frame = build_features(service)
    frame = frame[frame.ts < "2024-01-01"].reset_index(drop=True)
    fold = cv.make_folds()[-1]
    tr, _ = cv.split_masks(frame, fold)
    ok = frame.y.notna() & frame.lag_168.notna() & ~frame.is_dst_anomaly
    positions = np.flatnonzero(tr & ok)
    subset = stratified_subsample(frame.iloc[positions].reset_index(drop=True), frac=frac,
                                  seed=0, keys=("zone_id", "month"))
    selected = positions[subset]
    train_mask = np.zeros(len(frame), dtype=bool)
    train_mask[selected] = True
    sample_hash = hashlib.sha256(selected.astype("int64").tobytes()).hexdigest()
    model, cols = frozen_model(service, name, threads)
    with MemoryMonitor() as monitor:
        result = cv.evaluate(model, frame, cols, [fold], name=name, train_rows=train_mask,
                             score_train=False, keep_models=True)
    fitted = result.fitted[0]
    rec = dict(service=service, model=name, fraction=frac, sample_sha256=sample_hash,
               eligible_full_training_rows=len(positions),
               peak_rss_mb=monitor.peak/2**20, baseline_rss_mb=monitor.baseline/2**20,
               rss_increase_mb=(monitor.peak-monitor.baseline)/2**20,
               best_n=getattr(fitted, "best_n_", None),
               hit_cap=getattr(fitted, "hit_cap_", False), **result.folds.iloc[0].to_dict())
    rec["predict_s_per_million"] = rec["predict_s"] * 1e6 / rec["n"]
    path.write_text(json.dumps(rec, indent=2))
    print("Completed", service, name, frac, "trees", rec["best_n"], flush=True)


def run_service(service, threads):
    (OUT / "private").mkdir(parents=True, exist_ok=True)
    path = OUT / f"{service}_provenance.json"
    record = provenance(threads)
    if path.exists():
        assert json.loads(path.read_text()) == record, "Configuration changed; archive checkpoints first"
    else:
        path.write_text(json.dumps(record, indent=2))
    for frac in FRACTIONS:
        for name in MODELS:
            env = os.environ.copy()
            env["OMP_NUM_THREADS"] = str(threads)
            env["OPENBLAS_NUM_THREADS"] = str(threads)
            command = [sys.executable, "-u", __file__, "worker", "--service", service,
                       "--model", name, "--fraction", str(frac), "--threads", str(threads)]
            subprocess.run(command, cwd=ROOT, env=env, check=True)
    records = [json.loads(p.read_text()) for p in sorted((OUT / "private").glob(f"{service}_*.json"))]
    assert len(records) == 30
    pd.DataFrame(records).to_csv(OUT / f"{service}_learning.csv", index=False)
    print("LEARNING COMPLETE", service, flush=True)


def summarize():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    table = pd.concat([pd.read_csv(OUT / f"{s}_learning.csv") for s in SERVICES])
    assert len(table) == 60
    assert table.groupby(["service", "fraction"]).sample_sha256.nunique().eq(1).all()
    assert table.groupby("service").n.nunique().eq(1).all()
    table.to_csv(OUT / "summary.csv", index=False)
    (OUT / "figures").mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    for topic, metrics in (("accuracy", ["rmse_excl_empty"]),
                           ("time", ["fit_s", "predict_s_per_million"]),
                           ("memory", ["peak_rss_mb"])):
        fig, axes = plt.subplots(len(metrics), 2, figsize=(11, 4*len(metrics)), squeeze=False)
        for j, service in enumerate(SERVICES):
            for i, metric in enumerate(metrics):
                for name in MODELS:
                    g = table[(table.service == service) & (table.model == name)].sort_values("fraction")
                    axes[i, j].plot(100*g.fraction, g[metric], "o-", label=name)
                axes[i, j].set(title=service.upper(), xlabel="Eligible training sample (%)", ylabel=metric,
                               xscale="log")
                axes[i, j].set_xticks([2, 5, 10, 25, 50, 100], ["2", "5", "10", "25", "50", "100"])
                if topic == "time":
                    axes[i, j].set_yscale("log")
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=5)
        fig.tight_layout(rect=[0, 0, 1, .9 if len(metrics) == 1 else .95])
        fig.savefig(OUT / f"figures/{topic}_vs_training_size.png", dpi=180)
        plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("run", "worker", "summarize"))
    p.add_argument("--service", choices=SERVICES)
    p.add_argument("--model", choices=MODELS)
    p.add_argument("--fraction", type=float, choices=FRACTIONS)
    p.add_argument("--threads", type=int, default=3)
    args = p.parse_args()
    if args.stage == "summarize":
        summarize()
    elif args.stage == "run":
        if args.service is None:
            p.error("run requires --service")
        run_service(args.service, args.threads)
    else:
        if args.service is None or args.model is None or args.fraction is None:
            p.error("worker requires service, model and fraction")
        fit_one(args.service, args.model, args.fraction, args.threads)
