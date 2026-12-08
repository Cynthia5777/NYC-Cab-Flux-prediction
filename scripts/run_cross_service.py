"""Matched own/cross experiments on the team's frozen feature-set-v1 models.

Run prepare once, run fit for each service, then summarize. Private predictions
are deliberately excluded from Git. No nyc_flux implementation is modified.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nyc_flux import cv
from nyc_flux.features import DEFAULT_GROUPS, build_features, feature_columns
from nyc_flux.linear import GramRidge, linear_design
from nyc_flux.trees import XGBFlux
from run_tree_models import model_cols

OUT = ROOT / "results/cross_service"
PRIVATE = OUT / "private"
INPUT = ROOT / "results/trees/predictions"
SERVICES = ("yellow", "fhvhv")
MODELS = ("ridge", "xgb_abs")
# Own 2024 models refitted here instead of using the supplied predictions. Yellow XGBoost
# was originally trained on Linux x86 and does not reproduce bit-for-bit on this Mac, so
# own and cross are both fitted on the same machine before they are compared.
OWN_REFIT = (("yellow", "xgb_abs"),)


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def input_hashes():
    paths = list((ROOT / "nyc_flux").glob("*.py"))
    paths += list((ROOT / "data/processed").iterdir())
    paths += [ROOT / "results/linear/meta.json"]
    for service in SERVICES:
        paths += [ROOT / f"results/trees/{service}_xgb_params.json",
                  ROOT / f"results/trees/{service}_xgb_cv_summary.csv",
                  INPUT / f"{service}_test2024.parquet"]
    return {str(p.relative_to(ROOT)): sha(p) for p in paths if p.is_file()}


def load_predictions(service, model):
    return pd.read_parquet(INPUT / f"{service}_test2024.parquet",
                           filters=[("model", "=", model)])


def prepare():
    PRIVATE.mkdir(parents=True, exist_ok=True)
    audit = []
    for service in SERVICES:
        print("Refreshing canonical default features:", service, flush=True)
        frame = build_features(service, refresh=True)
        assert len(feature_columns()) == 39
        _, va = cv.split_masks(frame, cv.final_test_fold())
        ok = frame.y.notna() & frame.lag_168.notna() & ~frame.is_dst_anomaly
        expected = frame.loc[va & ok, ["ts", "zone_id", "pickups", "y"]]
        expected = expected.set_index(["ts", "zone_id"]).sort_index()
        busy = cv.busy_zones(frame)
        reference = pd.read_csv(ROOT / f"results/trees/{service}_test2024.csv").set_index("model")
        for model in reference.index:
            p = load_predictions(service, model)
            assert not p.duplicated(["ts", "zone_id"]).any()
            p = p.set_index(["ts", "zone_id"]).sort_index()
            assert p.index.equals(expected.index)
            assert np.allclose(p.pickups, expected.pickups)
            assert np.allclose(p.y, expected.y)
            assert np.isfinite(p.yhat).all()
            for scope, mask in cv.scope_masks(p.index.get_level_values("zone_id"), busy).items():
                met = cv.point_metrics(p.y[mask], p.yhat[mask])
                for key in ("rmse", "mae", "mae_trips"):
                    assert np.isclose(met[key], reference.loc[model, f"{key}_{scope}"], rtol=1e-6)
                audit.append(dict(service=service, model=model, scope=scope, **met))
        del frame, p, expected
        gc.collect()
    pd.DataFrame(audit).to_csv(OUT / "input_prediction_audit.csv", index=False)
    record = {"base_commit": "27327ad", "inputs_sha256": input_hashes(),
              "feature_columns": feature_columns(), "cross_columns": feature_columns(DEFAULT_GROUPS + ["cross"]),
              "python": sys.version, "platform": platform.platform(),
              "packages": {n: importlib.metadata.version(n) for n in ("numpy", "pandas", "scikit-learn", "xgboost")},
              "seed": 0, "cv_tree_cap": 6000,
              "final_rounds_rule": "Use the main absolute-model CV mean for both own and cross; no retuning.",
              "interpretation": "Cross-demand increment conditional on shared yellow+FHVHV congestion; own is not strictly own-data-only."}
    (OUT / "provenance.json").write_text(json.dumps(record, indent=2))
    print("Both prediction files match canonical rows and published scores.", flush=True)


def model_spec(service, name, variant, threads, final=False):
    cols = feature_columns(DEFAULT_GROUPS + ["cross"]) if variant == "cross" else feature_columns()
    if name == "ridge":
        alpha = json.loads((ROOT / "results/linear/meta.json").read_text())[service]["best_alpha"]["ridge"]
        num, cat = linear_design(cols)
        return GramRidge(num, cat, alpha=alpha), num + cat
    params = json.loads((ROOT / f"results/trees/{service}_xgb_params.json").read_text())["xgb"]
    rounds = None
    if final:
        table = pd.read_csv(ROOT / f"results/trees/{service}_xgb_cv_summary.csv").set_index("model")
        rounds = int(round(table.loc["xgb_abs", "best_n_mean"]))
    return XGBFlux(**params, residual=False, n_estimators=6000, n_rounds=rounds,
                   random_state=0, n_jobs=threads), model_cols(cols)


def fit_final(service, name, variant, threads, frame):
    """Fit one 2024 model with the stage_final round rule; cache predictions and metrics."""
    path = PRIVATE / f"{service}_{name}_{variant}_2024.parquet"
    metric_path = PRIVATE / f"{service}_{name}_{variant}_final.json" if variant == "own" else PRIVATE / f"{service}_{name}_final.json"
    if path.exists() and metric_path.exists():
        return json.loads(metric_path.read_text())
    print("Start", service, "2024", variant, name, flush=True)
    model, cols = model_spec(service, name, variant, threads, final=True)
    result = cv.evaluate(model, frame, cols, [cv.final_test_fold()], name=name,
                         keep_models=True, score_train=False)
    result.predictions[["ts", "zone_id", "pickups", "y", "yhat"]].to_parquet(path, index=False)
    rec = dict(service=service, model=name, variant=variant,
               best_n=int(result.fitted[0].best_n_) if name == "xgb_abs" else None,
               platform=platform.platform(), **result.folds.iloc[0].to_dict())
    metric_path.write_text(json.dumps(rec, indent=2))
    del result, model
    gc.collect()
    return rec


def own_predictions(service, model):
    """Own 2024 predictions: refitted on this machine for OWN_REFIT, otherwise the supplied file."""
    if (service, model) in OWN_REFIT:
        return pd.read_parquet(PRIVATE / f"{service}_{model}_own_2024.parquet")
    return load_predictions(service, model).drop(columns="model")


def fit(service, threads):
    provenance = json.loads((OUT / "provenance.json").read_text())
    assert provenance["inputs_sha256"] == input_hashes(), "Inputs changed after preparation"
    frame = build_features(service)
    path = OUT / f"{service}_cv.csv"
    records = pd.read_csv(path).to_dict("records") if path.exists() else []
    done = {(r["model"], r["variant"], r["fold"]) for r in records}
    train_frame = frame[frame.ts < "2024-01-01"].reset_index(drop=True)
    for fold in cv.make_folds():
        for name in MODELS:
            for variant in ("own", "cross"):
                if (name, variant, fold.name) in done:
                    continue
                print("Start", service, fold.name, name, variant, flush=True)
                model, cols = model_spec(service, name, variant, threads)
                result = cv.evaluate(model, train_frame, cols, [fold], name=name,
                                     keep_models=True, score_train=False)
                fitted = result.fitted[0]
                record = dict(service=service, model=name, variant=variant,
                              best_n=getattr(fitted, "best_n_", np.nan),
                              hit_cap=getattr(fitted, "hit_cap_", False), **result.folds.iloc[0].to_dict())
                records.append(record)
                pd.DataFrame(records).to_csv(path, index=False)
                del result, model, fitted
                gc.collect()
    del train_frame
    final_records = []
    for name in MODELS:
        final_records.append(fit_final(service, name, "cross", threads, frame))
    pd.DataFrame(final_records).to_csv(OUT / f"{service}_final_cross.csv", index=False)
    own_records = []
    for name in MODELS:
        if (service, name) in OWN_REFIT:
            own_records.append(fit_final(service, name, "own", threads, frame))
    if own_records:
        pd.DataFrame(own_records).to_csv(OUT / f"{service}_final_own_refit.csv", index=False)
    print("FIT COMPLETE", service, flush=True)


def paired_bootstrap(frame, mask, seed=0, repeats=1000):
    d = frame.loc[mask].copy()
    for variant in ("own", "cross"):
        error = d[f"yhat_{variant}"] - d.y
        d[f"sse_{variant}"] = error ** 2
        d[f"sae_{variant}"] = np.abs(np.expm1(d[f"yhat_{variant}"]) - d.pickups)
    d["n"] = 1
    daily = d.groupby(d.ts.dt.normalize())[["n", "sse_own", "sse_cross", "sae_own", "sae_cross"]].sum()
    a = daily.to_numpy()
    rng = np.random.default_rng(seed)
    boot = a[rng.integers(0, len(a), size=(repeats, len(a)))].sum(axis=1)
    total = a.sum(axis=0)
    rows = []
    for metric, indices in (("log_rmse", (1, 2)), ("mae_trips", (3, 4))):
        left, right = indices
        transform = np.sqrt if metric == "log_rmse" else lambda x: x
        own = transform(total[left] / total[0])
        cross = transform(total[right] / total[0])
        difference = transform(boot[:, right] / boot[:, 0]) - transform(boot[:, left] / boot[:, 0])
        rows.append(dict(metric=metric, own=own, cross=cross, delta=cross-own,
                         ci_low=np.quantile(difference, .025), ci_high=np.quantile(difference, .975),
                         days=len(a), n_rows=int(total[0]), bootstrap_replicates=repeats))
    return rows


def summarize():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figdir = OUT / "figures"
    figdir.mkdir(exist_ok=True)
    full = pd.concat([pd.read_csv(OUT / f"{s}_cv.csv") for s in SERVICES], ignore_index=True)
    assert len(full) == 40
    reproduction = []
    for service in SERVICES:
        for model in MODELS:
            if model == "xgb_abs":
                prior = pd.read_csv(ROOT / f"results/trees/{service}_xgb_abs_cv_folds.csv")
            else:
                prior = pd.read_csv(ROOT / f"results/linear/{service}_cv_folds.csv")
                prior = prior[prior.model == model]
            rerun = full[(full.service == service) & (full.model == model) & (full.variant == "own")]
            audit = prior.merge(rerun, on="fold", suffixes=("_main", "_rerun"), validate="one_to_one")
            assert len(audit) == 5
            for row in audit.itertuples():
                reproduction.append(dict(service=service, model=model, fold=row.fold,
                    main_rmse=row.rmse_excl_empty_main, rerun_rmse=row.rmse_excl_empty_rerun,
                    delta=row.rmse_excl_empty_rerun-row.rmse_excl_empty_main))
    pd.DataFrame(reproduction).to_csv(OUT / "own_cv_reproduction.csv", index=False)
    paired = []
    bootstrap = []
    refit_checks = []
    for (service, model, fold), g in full.groupby(["service", "model", "fold"]):
        g = g.set_index("variant")
        for scope in ("excl_empty", "all", "busy"):
            for metric in ("rmse", "mae_trips"):
                key = f"{metric}_{scope}"
                paired.append(dict(service=service, model=model, fold=fold, scope=scope, metric=metric,
                                   own=g.loc["own", key], cross=g.loc["cross", key],
                                   delta=g.loc["cross", key]-g.loc["own", key]))
    pairs = pd.DataFrame(paired)
    pairs.to_csv(OUT / "cv_paired.csv", index=False)
    summary = pairs.groupby(["service", "model", "scope", "metric"]).agg(
        own=("own", "mean"), cross=("cross", "mean"), delta=("delta", "mean"),
        improved_folds=("delta", lambda x: int((x < 0).sum())), folds=("fold", "size")).reset_index()
    summary.to_csv(OUT / "cv_summary.csv", index=False)
    for service in SERVICES:
        feature_frame = build_features(service)
        busy = cv.busy_zones(feature_frame)
        del feature_frame
        for model in MODELS:
            own = own_predictions(service, model)
            if (service, model) in OWN_REFIT:
                supplied = load_predictions(service, model).drop(columns="model")
                check = supplied.merge(own, on=["ts", "zone_id"], suffixes=("_supplied", "_refit"), validate="one_to_one")
                assert len(check) == len(own) == len(supplied)
                for scope, mask in cv.scope_masks(check.zone_id, busy).items():
                    a = cv.point_metrics(check.y_supplied[mask], check.yhat_supplied[mask])
                    b = cv.point_metrics(check.y_refit[mask], check.yhat_refit[mask])
                    refit_checks.append(dict(service=service, model=model, scope=scope,
                                             supplied_rmse=a["rmse"], refit_rmse=b["rmse"],
                                             max_abs_yhat_diff=float(np.abs(check.yhat_supplied - check.yhat_refit).max())))
                del supplied, check
            cross = pd.read_parquet(PRIVATE / f"{service}_{model}_cross_2024.parquet")
            merged = own.merge(cross, on=["ts", "zone_id"],
                               suffixes=("_own", "_cross"), validate="one_to_one")
            assert len(merged) == len(own) == len(cross)
            assert np.allclose(merged.y_own, merged.y_cross)
            assert np.array_equal(merged.pickups_own, merged.pickups_cross)
            merged["y"] = merged.y_own
            merged["pickups"] = merged.pickups_own
            for scope, mask in cv.scope_masks(merged.zone_id, busy).items():
                for row in paired_bootstrap(merged, mask):
                    bootstrap.append(dict(service=service, model=model, scope=scope, **row))
            del own, cross, merged
            gc.collect()
    intervals = pd.DataFrame(bootstrap)
    intervals.to_csv(OUT / "test2024_paired_bootstrap.csv", index=False)
    pd.DataFrame(refit_checks).to_csv(OUT / "own_refit_check.csv", index=False)
    residuals = []
    zones = pd.read_csv(ROOT / "data/processed/zones.csv").set_index("zone_id")
    for model in MODELS:
        a = load_predictions("yellow", model)
        b = load_predictions("fhvhv", model)
        a["residual_yellow"] = a.y - a.yhat
        b["residual_fhvhv"] = b.y - b.yhat
        joint = a[["ts", "zone_id", "residual_yellow"]].merge(
            b[["ts", "zone_id", "residual_fhvhv"]], on=["ts", "zone_id"], validate="one_to_one")
        assert len(joint) == len(a) == len(b)
        for zone, g in joint.groupby("zone_id"):
            x = g.residual_yellow.to_numpy()
            y = g.residual_fhvhv.to_numpy()
            constant = np.std(x) < 1e-12 or np.std(y) < 1e-12
            corr = np.nan if constant else np.corrcoef(x, y)[0, 1]
            residuals.append(dict(model=model, zone_id=int(zone), borough=zones.loc[zone, "borough"],
                                  n_hours=len(g), correlation=corr, undefined_constant=constant,
                                  excluded_main=int(zone) in cv.EMPTY_ZONES))
        del a, b, joint
        gc.collect()
    residuals = pd.DataFrame(residuals)
    residuals.to_csv(OUT / "own_residual_correlations_by_zone.csv", index=False)
    boroughs = residuals[~residuals.excluded_main].groupby(["model", "borough"]).agg(
        zones=("zone_id", "size"), defined=("correlation", "count"), mean=("correlation", "mean"),
        median=("correlation", "median"), q25=("correlation", lambda s: s.quantile(.25)),
        q75=("correlation", lambda s: s.quantile(.75))).reset_index()
    boroughs.to_csv(OUT / "own_residual_correlations_by_borough.csv", index=False)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, service in zip(axes, SERVICES):
        d = pairs[(pairs.service == service) & (pairs.scope == "excl_empty") & (pairs.metric == "rmse")]
        for model, g in d.groupby("model"):
            ax.plot(g.fold, g.delta, "o-", label=model)
        ax.axhline(0, color="black", lw=.7)
        ax.set(title=service.upper(), ylabel="Cross minus own log RMSE")
        ax.legend()
    fig.tight_layout()
    fig.savefig(figdir / "cv_cross_difference.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, metric in zip(axes, ("log_rmse", "mae_trips")):
        d = intervals[(intervals.scope == "excl_empty") & (intervals.metric == metric)].reset_index(drop=True)
        for i, row in d.iterrows():
            ax.plot([row.ci_low, row.ci_high], [i, i], color="steelblue")
            ax.scatter(row.delta, i, color="firebrick")
        ax.set_yticks(range(len(d)), d.service + " / " + d.model)
        ax.axvline(0, color="black", lw=.7)
        ax.set(title=metric, xlabel="Cross minus own; 95% day-block interval")
    fig.tight_layout()
    fig.savefig(figdir / "test_cross_intervals.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for model, g in residuals[~residuals.excluded_main].groupby("model"):
        axes[0].hist(g.correlation.dropna(), bins=np.linspace(-1, 1, 31), alpha=.5, label=model)
    axes[0].set(xlabel="Same-zone own residual correlation", ylabel="Zones")
    axes[0].legend()
    boroughs.pivot(index="borough", columns="model", values="median").plot.bar(ax=axes[1])
    axes[1].set(ylabel="Median within-zone residual correlation", xlabel="Borough")
    axes[1].tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(figdir / "own_residual_correlations.png", dpi=180)
    plt.close(fig)
    print("Cross-service summaries complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "fit", "summarize"))
    parser.add_argument("--service", choices=SERVICES)
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare()
    elif args.stage == "fit":
        if args.service is None:
            parser.error("fit requires --service")
        fit(args.service, args.threads)
    else:
        summarize()
