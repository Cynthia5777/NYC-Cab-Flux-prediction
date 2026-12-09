"""Reproduce the repository evaluation and aggregate errors by target hour and calendar."""
from __future__ import annotations

import argparse
import fcntl
import json
from importlib.metadata import PackageNotFoundError, version
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nyc_flux import cv
from nyc_flux.baselines import HistoricalMean, SeasonalNaive
from nyc_flux.features import CACHE_DIR, DEFAULT_CROSS, build_features, feature_columns
from nyc_flux.linear import GramLasso, GramRidge, linear_design
from nyc_flux.trees import RFFlux, XGBFlux
from scripts.run_tree_models import best_params

OUT = ROOT / "results/evaluation/hourly"
TREES = ROOT / "results/trees"
HISTORICAL_REF = ROOT / "results/evaluation/historical_references"
LINEAR = ROOT / "results/linear"
SERVICES = ("yellow", "fhvhv")
MODELS = ("seasonal_naive_lag168", "same_hour_8wk_mean", "historical_mean", "ridge",
          "interpretable", "lasso_1se", "xgb_abs", "rf_abs")
SCOPES = ("excl_empty", "all")
GROUPS = ("all", "zero", "nonzero")
FOLDS = {f.name: f for f in [*cv.make_folds(), cv.final_test_fold()]}
PANEL_COLUMNS = ["ts", "zone_id", "borough", "pickups", "y", "lag_168", "is_dst_anomaly", "hour"]


def save_csv(table, path):
    table = table.copy()
    for col in ("n", "train_n", "n_zero", "direct_n", "n_train_all", "nonzero_n",
                "folds_completed", "hour", "best_boosting_rounds"):
        if col in table:
            table[col] = table[col].astype("Int64")
    tmp = path.with_suffix(".tmp")
    table.to_csv(tmp, index=False)
    tmp.replace(path)


def read_panel(service, columns, filters=None):
    cache = CACHE_DIR / f"{service}__x_{DEFAULT_CROSS[service]}__v7.parquet"
    if not cache.is_file():
        build_features(service)
    return pd.read_parquet(cache, columns=list(dict.fromkeys(columns)), filters=filters)


def validate_mapping(frame):
    boroughs = pd.read_csv(ROOT / "data/processed/zones.csv").set_index("zone_id")["borough"]
    mapped = frame.zone_id.map(boroughs)
    assert frame.zone_id.nunique() == 263 and mapped.notna().all()
    assert np.array_equal(mapped.astype(str), frame.borough.astype(str))
    assert not frame.duplicated(["ts", "zone_id"]).any()


def model_for(service, name, fold, jobs):
    if name == "ols":
        from evaluate_training_size import model_for as benchmark_model

        return benchmark_model(service, name, jobs)
    if name in ("seasonal_naive_lag168", "same_hour_8wk_mean"):
        col = cv.SEASONAL_COL if name == "seasonal_naive_lag168" else name
        return SeasonalNaive(col), [col]
    if name == "historical_mean":
        return HistoricalMean(), ["zone_id", "dow", "hour"]
    cols = feature_columns()
    if name in ("ridge", "lasso_1se"):
        alpha = json.loads((LINEAR / "meta.json").read_text())[service]["best_alpha"][name]
        num, cat = linear_design(cols)
        return (GramRidge if name == "ridge" else GramLasso)(num, cat, alpha=alpha), num + cat
    params = best_params(service)
    if name == "rf_abs":
        # The published FHVHV run used 8 in both CV and test after its memory cap.
        rf = dict(params["rf"])
        if service == "fhvhv":
            rf.update(min_samples_leaf=8, max_features=1.0)
        return RFFlux(**rf, residual=False, n_jobs=jobs), cols + ["ts"]
    rounds = None
    if fold.name == "test":
        tab = pd.read_csv(TREES / f"{service}_xgb_cv_summary.csv").set_index("model")
        rounds = int(round(tab.loc["xgb_abs", "best_n_mean"]))
    return XGBFlux(**params["xgb"], residual=False, n_jobs=jobs, n_estimators=6000,
                   n_rounds=rounds), cols + ["ts"]


def cached_prediction(service, model, fold, valid):
    base = TREES / "predictions"
    if fold.name == "test":
        candidates = [base / f"{service}_test2024.parquet",
                      *sorted(base.glob(f"{service}_test2024_*.parquet"))]
        filters = [("model", "==", model)]
    else:
        candidates = [base / f"{service}_{model}_cv.parquet"]
        filters = [("fold", "==", fold.name)]
    keys = ["ts", "zone_id"]
    for path in candidates:
        if not path.is_file():
            continue
        rows = pd.read_parquet(path, columns=[*keys, "y", "yhat"], filters=filters)
        if rows.empty:
            continue
        joined = valid[keys + ["y"]].merge(rows, on=keys, validate="one_to_one", how="left",
                                         indicator=True)
        if not (len(rows) == len(valid) and joined._merge.eq("both").all()
                and np.allclose(joined.y_x, joined.y_y)):
            raise ValueError(f"Prediction coverage or target mismatch in {path}")
        return joined.yhat.to_numpy(), str(path.relative_to(ROOT))
    return None, None


from scripts.analyze_tree_errors import day_type, hour_block
from scripts.interpretable_linear import FEATURES as INTERPRETABLE_FEATURES

FLAGS = ["holiday_federal", "holiday_partial_closure", "holiday_eve_period"]
COUNTS = ["n", "pickups_sum", "pickups_sq", "n_zero", "ae", "se", "bias_sum",
          "raw_ae", "naive_ae", "train_n", "train_naive_ae"]
KEY = ["service", "period", "scope", "model"]
DIMS = {"hour": ["hour"], "block": ["block"], "weekpart": ["weekpart", "hour"],
        "day_type": ["day_type", "hour"]}


def labels(panel):
    # Use the feature panel's original NYC target-hour column.
    ts = panel.ts
    panel["block"] = hour_block(panel.hour)
    panel["weekpart"] = np.where(ts.dt.dayofweek < 5, "Weekday", "Weekend")
    panel["day_type"] = day_type(panel)
    normal = panel.day_type.eq("normal day")
    panel.loc[normal, "day_type"] = panel.loc[normal, "weekpart"].map(
        {"Weekday": "Normal weekday", "Weekend": "Weekend"}
    )
    for name in ("block", "weekpart", "day_type"):
        panel[name] = panel[name].astype("category")


def make_prediction(service, model, fold, panel, tr, va, jobs, rounds_path):
    pred, source = cached_prediction(service, model, fold, panel.loc[va])
    if pred is not None:
        return pred, source, None
    if model == "interpretable":
        pre = ["same_hour_8wk_mean", "lag_1", "lag_24", "lag_168", "nbr_wlag_1",
               "nbr_roll_mean_3", "anom_3h", "nbr_anom_3h", "zone_rel_speed",
               "precip_mm", "temp_c", "holiday_federal"]
        data = read_panel(service, pre, [("ts", "<", fold.val_end)])
        data["level_8wk"] = data.same_hour_8wk_mean
        for k in (1, 24, 168):
            data[f"dev_lag{k}"] = data[f"lag_{k}"] - data.level_8wk
        data["nbr_trend"] = data.nbr_wlag_1 - data.nbr_roll_mean_3
        cols = INTERPRETABLE_FEATURES[service]
        estimator = GramRidge(cols, [], alpha=1.0)
    else:
        estimator, cols = model_for(service, model, fold, jobs)
        data = read_panel(service, cols, [("ts", "<", fold.val_end)])
    assert len(data) == len(panel)
    source = "refit_ols_feature_v1" if model == "ols" else "refit_main_protocol"
    if model in ("seasonal_naive_lag168", "same_hour_8wk_mean", "historical_mean"):
        source = "recomputed_baseline"
    if model == "xgb_abs" and fold.name != "test" and rounds_path:
        runs = pd.read_csv(rounds_path)
        matched = runs[(runs.service == service) & (runs.model == model) & (runs.fold == fold.name)]
        if len(matched) == 1 and pd.notna(matched.iloc[0].best_boosting_rounds):
            estimator.n_rounds = int(matched.iloc[0].best_boosting_rounds)
            source = "refit_reusing_borough_cv_selected_rounds"
    train, valid = data.loc[tr, cols], data.loc[va, cols]
    del data
    estimator.fit(train, panel.loc[tr, "y"].to_numpy())
    del train
    return estimator.predict(valid), source, getattr(estimator, "best_n_", None)


def sufficient(frame, dims):
    cols = ["pickups_sum", "pickups_sq", "n_zero", "ae", "se", "bias_sum", "raw_ae", "naive_ae"]
    grouped = frame.groupby(dims, observed=True, sort=True, dropna=False)
    return grouped[cols].sum().assign(n=grouped.size()).reset_index()


def score(service, model, fold_name, out, jobs, rounds):
    fold = FOLDS[fold_name]
    panel = read_panel(service, PANEL_COLUMNS + FLAGS, [("ts", "<", fold.val_end)])
    validate_mapping(panel)
    labels(panel)
    tr, va = cv.split_masks(panel, fold)
    eligible = cv.eligible_mask(panel)
    tr = tr & eligible
    va = va & eligible
    pred, source, best = make_prediction(service, model, fold, panel, tr, va, jobs, rounds)
    assert len(pred) == va.sum() and np.isfinite(pred).all()
    val = panel.loc[va, ["zone_id", "pickups", "hour", "block", "weekpart", "day_type"]].copy()
    truth = panel.loc[va, "y"].to_numpy(dtype=float)
    error = np.asarray(pred, dtype=float) - truth
    val["pickups_sum"] = val.pickups.astype(float)
    val["pickups_sq"] = val.pickups_sum ** 2
    val["n_zero"] = val.pickups.eq(0).astype("int8")
    val["ae"], val["se"], val["bias_sum"] = abs(error), error ** 2, error
    val["raw_ae"] = abs(np.expm1(pred.astype(float)) - np.expm1(truth))
    val["naive_ae"] = abs(panel.loc[va, "lag_168"].to_numpy(dtype=float) - truth)
    train = panel.loc[tr, ["zone_id", "hour", "block", "weekpart", "day_type"]].copy()
    train["train_naive_ae"] = abs(panel.loc[tr, "lag_168"].to_numpy(dtype=float)
                                  - panel.loc[tr, "y"].to_numpy(dtype=float))
    del panel
    rows = []
    for scope in SCOPES:
        v = val if scope == "all" else val.loc[~val.zone_id.isin(cv.EMPTY_ZONES)]
        t = train if scope == "all" else train.loc[~train.zone_id.isin(cv.EMPTY_ZONES)]
        for view, dims in DIMS.items():
            g = t.groupby(dims, observed=True).train_naive_ae
            scale = g.sum().to_frame().assign(train_n=g.size()).reset_index()
            groups = [("all", v)]
            if view == "hour":
                groups += [("zero", v[v.pickups.eq(0)]), ("nonzero", v[v.pickups.gt(0)])]
            for demand, df in groups:
                stats = sufficient(df, dims)
                if view == "hour":
                    stats = pd.DataFrame({"hour": range(24)}).merge(stats, on="hour", how="left")
                    stats = stats.fillna(0)
                if view == "hour" and demand == "all":
                    assert stats.n.sum() == len(v) and np.isclose(stats.ae.sum(), v.ae.sum())
                    assert np.isclose(stats.se.sum(), v.se.sum())
                rows.append(stats.merge(scale, on=dims, how="left").assign(
                    service=service, period="test2024" if fold_name == "test" else "cv2023",
                    scope=scope, model=model, view=view, demand=demand, fold=fold_name,
                    source=source, best_boosting_rounds=best, n_train_all=int(tr.sum()),
                    direct_n=len(v), direct_ae=v.ae.sum(), direct_se=v.se.sum()))
    save_csv(pd.concat(rows, ignore_index=True), out / "checkpoints" / f"{service}_{model}_{fold_name}.csv")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--rounds-from", type=Path)
    ap.add_argument("--worker", nargs=3, help=argparse.SUPPRESS)
    ap.add_argument("--report-only", action="store_true")
    subset = ap.add_mutually_exclusive_group()
    subset.add_argument("--focus-only", action="store_true",
                        help="Run only Interpretable Linear and XGBoost")
    subset.add_argument("--ols-only", action="store_true",
                        help="Run only the unpenalized Feature Set v1 OLS baseline")
    args = ap.parse_args()
    out = args.out.resolve()
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    if args.worker:
        score(*args.worker, out, args.jobs, args.rounds_from)
        return
    if args.report_only:
        with (out / ".report.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            report(out)
        return
    env = dict(os.environ, OPENBLAS_NUM_THREADS=str(args.jobs), OMP_NUM_THREADS=str(args.jobs),
               MKL_NUM_THREADS=str(args.jobs))
    opts = ["--rounds-from", str(args.rounds_from.resolve())] if args.rounds_from else []
    models = ("ols",) if args.ols_only else FOCUS_MODELS if args.focus_only else MODELS
    with (out / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for window in ("test", *(f for f in FOLDS if f != "test")):
            for model in models:
                updated = False
                for service in SERVICES:
                    args_job = [service, model, window]
                    path = out / "checkpoints" / ("_".join(args_job) + ".csv")
                    if not path.exists():
                        print("Starting", *args_job, flush=True)
                        subprocess.run([sys.executable, __file__, "--out", str(out), "--jobs", str(args.jobs),
                                        *opts, "--worker", *args_job], env=env, check=True)
                        print("Finished", *args_job, flush=True)
                        updated = True
                if updated:
                    subprocess.run([sys.executable, __file__, "--out", str(out), "--report-only"],
                                   env=env, check=True)


def ratio(a, b):
    return a / b.where(b.ne(0))


METRICS = ["mae", "rmse", "mase", "bias", "relative_mae_seasonal", "raw_mae",
           "mean_pickups", "std_pickups", "zero_ratio"]
DISPLAY = dict(zip(MODELS, ["Seasonal naive", "8-week mean", "Historical mean", "Ridge",
                           "Interpretable linear", "Lasso", "XGBoost", "Random forest"]))
DISPLAY["ols"] = "OLS"


def measure(d):
    d = d.copy()
    d["mae"] = ratio(d.ae, d.n)
    d["rmse"] = np.sqrt(ratio(d.se, d.n))
    d["mase_scale"] = ratio(d.train_naive_ae, d.train_n)
    d["mase"] = ratio(d.mae, d.mase_scale)
    d["bias"] = ratio(d.bias_sum, d.n)
    d["relative_mae_seasonal"] = ratio(d.ae, d.naive_ae)
    d["raw_mae"] = ratio(d.raw_ae, d.n)
    d["mean_pickups"] = ratio(d.pickups_sum, d.n)
    d["std_pickups"] = np.sqrt(((d.pickups_sq - d.pickups_sum * d.mean_pickups)
                                / (d.n - 1).where(d.n > 1)).clip(lower=0))
    d["zero_ratio"] = ratio(d.n_zero, d.n)
    return d


def original_totals(service, model, fold, scope):
    if model == "ols":
        return {}
    if model == "interpretable":
        if fold == "test":
            return {}
        row = pd.read_csv(LINEAR / f"interpretable_{service}_cv.csv").set_index("fold").loc[fold]
        return {"main_rmse": row["rmse" if scope == "all" else "rmse_excl_empty"],
                "main_mae": row.get("mae_" + scope, np.nan)}
    reference_dir = HISTORICAL_REF if (service, model) == ("fhvhv", "rf_abs") else TREES
    if fold == "test":
        row = pd.read_csv(reference_dir / f"{service}_test2024.csv").set_index("model").loc[model]
    elif model in ("rf_abs", "xgb_abs"):
        row = pd.read_csv(reference_dir / f"{service}_{model}_cv_folds.csv").set_index("fold").loc[fold]
    else:
        row = pd.read_csv(LINEAR / f"{service}_cv_folds.csv").set_index(["model", "fold"]).loc[(model, fold)]
    return {"main_n_all": row.n, "main_train_n_all": row.n_train,
            "main_mae": row["mae_" + scope], "main_rmse": row["rmse_" + scope]}


def audit_hours(hour):
    rows = []
    for k, g in hour.groupby(KEY + ["fold"], observed=True):
        s, _, scope, m, f = k
        assert len(g) == 24 and g.hour.nunique() == 24
        n, ae, se = g.n.sum(), g.ae.sum(), g.se.sum()
        assert n == g.direct_n.iloc[0]
        assert np.isclose(ae, g.direct_ae.iloc[0], rtol=1e-12)
        assert np.isclose(se, g.direct_se.iloc[0], rtol=1e-12)
        ref = original_totals(s, m, f, scope)
        train_n = int(g.n_train_all.iloc[0])
        assert scope != "all" or n == ref.get("main_n_all", n)
        assert train_n == ref.get("main_train_n_all", train_n)
        rec = dict(zip(KEY + ["fold"], k), n=n, ae=ae, se=se, mae=ae / n,
                   rmse=np.sqrt(se / n), direct_n=g.direct_n.iloc[0],
                   direct_ae=g.direct_ae.iloc[0], direct_se=g.direct_se.iloc[0],
                   source=g.source.iloc[0], n_train_all=train_n,
                   best_boosting_rounds=g.best_boosting_rounds.iloc[0], **ref)
        for metric in ("mae", "rmse"):
            rec[f"{metric}_delta"] = rec[metric] - ref.get(f"main_{metric}", np.nan)
            rec[f"main_{metric}_as_sum"] = n * (ref.get(f"main_{metric}", np.nan) **
                                                (2 if metric == "rmse" else 1))
        rows.append(rec)
    return pd.DataFrame(rows)


def aggregate(data, view):
    keys = KEY + ["demand", *DIMS[view]]
    groups = data.groupby(keys, observed=True, dropna=False)
    totals = groups[COUNTS].sum()
    # Demand summaries use pooled observations. Across CV folds, loss metrics
    # are means of the available fold scores, including separately scaled MASE.
    out = measure(totals)
    losses = [m for m in METRICS if m not in ("mean_pickups", "std_pickups", "zero_ratio")]
    out[losses] = groups[losses].mean()
    out["folds_completed"] = groups.fold.nunique()
    return out.reset_index()


def comparisons(hours, blocks):
    rows = []
    for view, data in [("hour", hours), ("block", blocks)]:
        keys = ["service", "period", "scope", *DIMS[view]]
        tab = data[data.demand.eq("all") & ((data.period != "cv2023") | data.folds_completed.eq(5))]
        for baseline in ("seasonal_naive_lag168", "ridge", "interpretable", "ols"):
            b = tab.loc[tab.model.eq(baseline), keys + ["rmse"]].rename(columns={"rmse": "baseline_rmse"})
            candidates = ["lasso_1se", "rf_abs", "xgb_abs"]
            if baseline == "seasonal_naive_lag168":
                candidates.append("interpretable")
            model = tab[tab.model.isin(candidates)]
            paired = model[keys + ["model", "rmse"]].merge(b, on=keys, validate="many_to_one")
            paired["rmse_improvement_pct"] = 100 * ratio(paired.baseline_rmse - paired.rmse,
                                                         paired.baseline_rmse)
            rows.append(paired.assign(baseline=baseline, view=view))
    return pd.concat(rows, ignore_index=True)


def report(out):
    paths = sorted((out / "checkpoints").glob("*.csv"))
    if not paths:
        return
    data = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    parts = {v: measure(data[data.view.eq(v)].copy()) for v in DIMS}
    h = parts["hour"]
    overall = h[h.demand.eq("all")].copy()
    partitions = h.pivot(index=KEY + ["fold", "hour"], columns="demand", values=COUNTS[:9])
    for key in COUNTS[:9]:
        assert np.allclose(partitions[key, "all"], partitions[key, "zero"] + partitions[key, "nonzero"])
    for view, part in parts.items():
        sums = part[part.demand.eq("all")].groupby(KEY + ["fold"])[["n", "ae", "se"]].sum()
        real = overall.groupby(KEY + ["fold"])[["n", "ae", "se"]].sum()
        assert sums.index.equals(real.index) and np.allclose(sums, real, rtol=1e-12)
    audit = audit_hours(overall)
    save_csv(audit, out / "hourly_reproduction_audit.csv")
    now = {v: aggregate(p, v) for v, p in parts.items()}
    hours = now["hour"]
    total = hours[hours.demand.eq("all")].copy()
    positive = hours.loc[hours.demand.eq("nonzero"), KEY + ["hour", "n", "mae", "rmse"]]
    positive = positive.rename(columns={k: "nonzero_" + k for k in ("n", "mae", "rmse")})
    total = total.merge(positive, on=KEY + ["hour"], validate="one_to_one")
    total["error_share"] = ratio(total.se, total.groupby(KEY).se.transform("sum"))
    assert np.allclose(total.groupby(KEY).error_share.sum(), 1)
    save_csv(total[total.period.eq("test2024")], out / "hourly_test2024_metrics.csv")
    save_csv(total[total.period.eq("cv2023")], out / "hourly_cv_summary.csv")
    save_csv(overall[overall.period.eq("cv2023")], out / "hourly_cv_fold_metrics.csv")
    save_csv(hours, out / "hourly_zero_nonzero_metrics.csv")
    demand_cols = ["service", "period", "scope", "hour", "n", "mean_pickups", "std_pickups", "zero_ratio",
                   "n_zero", "pickups_sum", "folds_completed"]
    save_csv(total[total.model.eq("seasonal_naive_lag168")][demand_cols],
             out / "hourly_demand_statistics.csv")
    save_csv(total[KEY + ["hour", "n", "rmse", "se", "error_share", "folds_completed"]],
             out / "hourly_error_contribution.csv")
    now["block"]["hour_block_name"] = now["block"].block.map(dict(zip(BLOCKS, BLOCK_NAMES)))
    save_csv(now["block"], out / "peak_offpeak_metrics.csv")
    calendars = pd.concat([now["weekpart"].assign(calendar="weekpart"),
                           now["day_type"].assign(calendar="day_type")], ignore_index=True)
    save_csv(calendars, out / "weekday_weekend_metrics.csv")
    imp = comparisons(hours, now["block"])
    imp["hour_block_name"] = imp.block.map(dict(zip(BLOCKS, BLOCK_NAMES)))
    save_csv(imp, out / "hourly_model_improvement.csv")
    draw_figures(out, total, hours, now["weekpart"], imp)
    write_report(out, total, hours, now["block"], calendars, imp, audit, len(paths))



BLOCKS = ("00-05 night", "06-09 am peak", "10-15 midday", "16-19 pm peak", "20-23 evening")
BLOCK_NAMES = ("Overnight", "Morning Peak", "Midday", "Evening Peak", "Night")
FOCUS_MODELS = ("interpretable", "xgb_abs")


def draw_figures(out, total, demand, weekpart, imp):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder = out / "figures"
    folder.mkdir(exist_ok=True)

    def plot(ax, df, values, grouping, ylabel):
        if df.empty:
            ax.text(.5, .5, "Results pending", ha="center", transform=ax.transAxes)
        else:
            wide = df.pivot(index="hour", columns=grouping, values=values).reindex(range(24))
            wide.rename(columns=DISPLAY).plot(ax=ax, marker=".", linewidth=1.35)
            ax.legend(fontsize=8, ncol=2, frameon=False)
        ax.set(xlabel="Local target hour (America/New_York)", ylabel=ylabel, xticks=[*range(0, 24, 2), 23])
        ax.grid(alpha=.18)

    specs = [
        ("rmse_by_model", "Hourly RMSE by model", "rmse", "model", "RMSE · log1p pickups", "all"),
        ("mae_by_model", "Hourly MAE by model", "mae", "model", "MAE · log1p pickups", "all"),
        ("mean_pickups", "Average hourly pickups", "mean_pickups", "model", "Pickups per zone", "actual"),
        ("zero_ratio", "Zero-demand ratio", "zero_ratio_pct", "model", "Zero-demand observations (%)", "actual"),
        ("overall_vs_nonzero", "Overall vs non-zero demand RMSE", "rmse", "demand", "RMSE · log1p pickups", "split"),
        ("bias", "Hourly prediction bias", "bias", "model", "Prediction − actual · log1p pickups", "all"),
        ("weekday_vs_weekend", "Weekday vs weekend RMSE", "rmse", "weekpart", "RMSE · log1p pickups", "week"),
        ("improvement_seasonal", "RMSE improvement over Seasonal Naive", "rmse_improvement_pct",
         "model", "RMSE improvement (%) · log1p pickups", "improve"),
        ("error_contribution", "Squared error contribution by hour", "error_share_pct", "model",
         "Share of log1p squared error (%)", "all"),
    ]
    for service in SERVICES:
        for name, title, metric, group, unit, view in specs:
            fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), layout="constrained")
            for ax, (period, heading) in zip(axes, [("cv2023", "2023 five-fold CV"), ("test2024", "2024 test")]):
                def select(frame):
                    p = frame[frame.service.eq(service) & frame.scope.eq("excl_empty") & frame.period.eq(period)]
                    if "folds_completed" in p and period == "cv2023":
                        p = p[p.folds_completed.eq(5)]
                    return p
                t = select(total)
                series = group
                if view == "actual":
                    t = t[t.model.eq("seasonal_naive_lag168")].assign(model="Observed pickups")
                elif view in ("split", "week"):
                    t = select(demand if view == "split" else weekpart)
                    t = t[t.model.isin(FOCUS_MODELS) & t.demand.ne("zero")].copy()
                    label = t[group].map({"all": "All", "nonzero": "Non-zero"}) if view == "split" else t[group]
                    t["series"] = t.model.map(DISPLAY) + " · " + label
                    series = "series"
                elif view == "improve":
                    t = select(imp)
                    t = t[t.view.eq("hour") & t.baseline.eq("seasonal_naive_lag168")
                          & t.model.isin(FOCUS_MODELS)]
                else:
                    t = t[t.model.isin(FOCUS_MODELS)]
                if metric == "error_share_pct":
                    t = t.assign(error_share_pct=t.error_share * 100)
                if metric == "zero_ratio_pct":
                    t = t.assign(zero_ratio_pct=t.zero_ratio * 100)
                plot(ax, t, metric, series, unit)
                ax.set_title(heading)
            fig.suptitle(f"{service.upper()} · {title}\nPrimary scope · excludes six empty zones")
            tmp = folder / f"{service}_{name}.tmp.png"
            fig.savefig(tmp, dpi=145)
            tmp.replace(folder / f"{service}_{name}.png")
            plt.close(fig)


def write_report(out, total, demand, blocks, calendars, imp, audit, count):
    delta = audit[["mae_delta", "rmse_delta"]].abs().max()
    lines = [
        "# Section 4 · Error by Hour", "",
        f"**已完成 {count} 项**。按车型、模型及验证窗口记录。", "",
        "基于 main 提交 `790b4f4a711adbf0fd9b8498da4bf11fa20ae7e3`。使用 v1 特征、原划分、"
        "既定清洗和超参数，预测目标为 log1p(pickups)。主范围排除六个 EMPTY_ZONES，"
        "补充范围涵盖全部 263 区。2024 年七个模型直接复用用户提供的 Google Drive 逐样本 Parquet。可解释线性模型和 2023 CV 缺少预测文件，"
        "复用聚合特征缓存与 borough 实验同配置 XGBoost CV 选定的轮数（若提供），依原协议生成缺失预测。"
        "每项预测来源和轮数见审计 CSV。没有下载原始记录或重新调参。", "",
        "Linear Regression 使用 main 已有的 interpretable 线性预测设定（GramRidge，alpha=1），"
        "和独立的全特征 Ridge 都纳入比较。该线性设定此前只报告 2023 CV，"
        "此处在 2023 全量训练窗口拟合后首次产生本分析的 2024 测试指标。"
        "8-week mean 作为主分支已有基线一并报告。", "",
        "## 指标与核对", "",
        "- 使用原特征表中 America/New_York 的目标小时 hour。样本由 cv.py 的原有资格规则选出，小时分析无需额外处理 DST。"
        "正常日按目标日期分工作日、周末；Federal holiday、Partial closure 与 Holiday eve 沿用项目原有优先级。"
        "Weekday/Weekend 表同时提供按周历划分的总体比较。", "",
        "- MAE、RMSE、Bias（预测减实际）在 log1p 尺度。Raw MAE 使用 expm1 还原，沿用原项目不裁剪的做法。"
        "MASE 以对应训练期、同范围、同小时或分组的 168 小时 Seasonal Naive MAE 为分母。"
        "非零样本用实际 pickups > 0 定义，MASE 的训练分母与同组全样本相同。分母为零或空组时留空。"
        "时段误差由其全部逐样本误差计算。CV 先逐折计算误差再等权平均，SSE 贡献跨折加总。"
        "需求统计以合格评估样本为基准，需求标准差使用样本标准差。", "",
        f"- 已完成的 {len(audit)} 个范围 × 任务都通过了 24 小时行数、绝对误差和平方误差核对。"
        f"相对于 main 可用的历史整体指标，最大绝对差为 MAE {delta.mae_delta:.6g}、RMSE {delta.rmse_delta:.6g}。"
        "逐项重构、历史总体及差值见 hourly_reproduction_audit.csv。", "",
        "## 完成情况", "",
        "| 模型 | Yellow 2024 | Yellow CV | FHVHV 2024 | FHVHV CV |",
        "|---|---:|---:|---:|---:|",
    ]
    done = audit[audit.scope.eq("all")].groupby(["service", "model", "period"]).size()
    for model in (*MODELS, "ols"):
        status = [f"{done.get((service, model, period), 0)}/{expected}" for service in SERVICES
                  for period, expected in (("test2024", 1), ("cv2023", 5))]
        lines.append("| " + " | ".join([DISPLAY[model], *status]) + " |")
    lines.extend(["", "## 正文对照 · Interpretable Linear 与 XGBoost", "",
                  "两车种主图均采用这两个模型。Interpretable Linear 使用 OLS 显著性分析对应的特征，"
                  "预测使用项目已有的轻度正则化版本。各模型完整数据保留在 CSV。", "",
                  "| 车种 | 期间 | 线性 MAE | XGBoost MAE | 线性 RMSE | XGBoost RMSE | XGBoost 胜出小时 |",
                  "|---|---|---:|---:|---:|---:|---:|"])
    for service in SERVICES:
        for period, caption in (("test2024", "2024 测试"), ("cv2023", "2023 五折 CV")):
            pair = total[total.service.eq(service) & total.scope.eq("excl_empty")
                         & total.period.eq(period) & total.model.isin(FOCUS_MODELS)]
            if period == "cv2023":
                pair = pair[pair.folds_completed.eq(5)]
            if set(pair.model) != set(FOCUS_MODELS):
                lines.append(f"| {service.upper()} | {caption} | 待齐 | 待齐 | 待齐 | 待齐 | 待齐 |")
                continue
            fold_order = audit[audit.service.eq(service) & audit.scope.eq("excl_empty")
                               & audit.period.eq(period) & audit.model.isin(FOCUS_MODELS)]
            sums = fold_order.groupby("model")[["mae", "rmse"]].mean().loc[list(FOCUS_MODELS)]
            hourly = pair.pivot(index="hour", columns="model", values="rmse")
            wins = int(hourly.xgb_abs.lt(hourly.interpretable).sum())
            lm, xm = sums.mae
            lr, xr = sums.rmse
            lines.append(f"| {service.upper()} | {caption} | {lm:.4f} | {xm:.4f} | {lr:.4f} | {xr:.4f} | {wins}/24 |")
    lines.extend(["", "## 2024 实测结果 · XGBoost 分解", ""])
    patterns = {}
    for service in SERVICES:
        sel = (total.service == service) & total.period.eq("test2024") & total.scope.eq("excl_empty")
        t = total[sel]
        if t.empty:
            continue
        model = next(m for m in ("xgb_abs", "rf_abs", "ridge", "seasonal_naive_lag168", "ols") if m in t.model.values)
        t = t.loc[t.model.eq(model)].sort_values("hour").set_index("hour")
        patterns[service] = (model, t.rmse.idxmax(), t.rmse.idxmin())
        flt = dict(service=service, period="test2024", scope="excl_empty", model=model)
        def subset(frame):
            return frame[np.logical_and.reduce([frame[k].eq(v) for k, v in flt.items()])]
        b = subset(blocks).set_index("block").reindex(BLOCKS)
        nz = subset(demand).loc[lambda x: x.demand.eq("nonzero")].set_index("hour")
        c = t[["rmse", "mean_pickups", "std_pickups", "zero_ratio"]].rank().corr().rmse
        shares = t.error_share.nlargest(3)
        under = t.loc[t.bias.lt(0), "bias_sum"]
        neg_hours = t.bias.nsmallest(3)
        lines.extend([f"### {service.upper()} · {DISPLAY[model]}", "",
                      f"RMSE 最高为 {t.rmse.idxmax():02.0f}:00（{t.rmse.max():.4f}），"
                      f"最低为 {t.rmse.idxmin():02.0f}:00（{t.rmse.min():.4f}）。"
                      f"MAE 最高为 {t.mae.idxmax():02.0f}:00（{t.mae.max():.4f}），"
                      f"最低为 {t.mae.idxmin():02.0f}:00（{t.mae.min():.4f}）。", "",
                      "| 时段 | MAE | RMSE | MASE | 平均偏差 | 平均单量/区 | 零需求 |",
                      "|---|---:|---:|---:|---:|---:|---:|"])
        for label, row in zip(BLOCK_NAMES, b.itertuples()):
            lines.append(f"| {label} | {row.mae:.4f} | {row.rmse:.4f} | {row.mase:.4f} | {row.bias:+.4f} | "
                         f"{row.mean_pickups:.2f} | {row.zero_ratio:.1%} |")
        worst = BLOCK_NAMES[BLOCKS.index(b.rmse.idxmax())]
        morning, evening = b.rmse.iloc[[1, 3]]
        peak = b.iloc[[1, 3]]
        other = b.iloc[[0, 2, 4]]
        peak_rmse, other_rmse = [np.sqrt(g.se.sum() / g.n.sum()) for g in (peak, other)]
        lines.extend(["", f"RMSE 最高的时段为 {worst}。早高峰为 {morning:.4f}，晚高峰为 {evening:.4f}。"
                      f"合并逐样本误差后，高峰 RMSE 为 {peak_rmse:.4f}，其余时段为 {other_rmse:.4f}。", "",
                      f"RMSE 与平均需求量、需求标准差、零需求占比的 24 小时 Spearman 相关分别为 "
                      f"{c.mean_pickups:+.2f}、{c.std_pickups:+.2f}、{c.zero_ratio:+.2f}，仅描述聚合关联。", "",
                      f"排除零需求后，{int(nz.rmse.gt(t.rmse).sum())}/24 个小时 RMSE 上升，"
                      f"最高小时为 {nz.rmse.idxmax():02.0f}:00（{nz.rmse.max():.4f}），"
                      f"最低小时为 {nz.rmse.idxmin():02.0f}:00（{nz.rmse.min():.4f}）。", ""])
        w = subset(calendars)
        wd = w[w.calendar.eq("weekpart")].pivot(index="hour", columns="weekpart", values="rmse")
        gap = wd.Weekend - wd.Weekday
        hmax = gap.abs().idxmax()
        lines.extend([f"周末在 {int(gap.gt(0).sum())}/24 个同小时比较中 RMSE 较高。"
                      f"差异最大在 {hmax:02.0f}:00，周末减工作日为 {gap.loc[hmax]:+.4f}。", ""])
        day_groups = w[(w.calendar == "day_type") & w.hour.eq(t.rmse.idxmax())]
        day_summary = "、".join(f"{r.day_type} {r.rmse:.4f}（{r.n:.0f} 行）" for r in day_groups.itertuples())
        lines.extend([f"整体误差最高小时的日类型分解为 {day_summary}。"
                      "完整逐小时分组及样本数见 weekday_weekend_metrics.csv。", ""])
        if service == "yellow":
            hours_text = "、".join(f"{h:02.0f}:00（{b:+.4f}）" for h, b in neg_hours.items())
            negative_hours = neg_hours[neg_hours.lt(0)].index
            concentration = t.loc[negative_hours, "bias_sum"].sum() / under.sum() if len(under) else np.nan
            lines.extend([f"Yellow 整体平均偏差为 {t.bias_sum.sum()/t.n.sum():+.4f}，"
                          f"{len(under)}/24 小时平均低估。平均偏差最低的三个小时为 {hours_text}。"
                          f"其中负偏差小时贡献了所有负偏差小时累计低估的 {concentration:.1%}。", ""])
        top = "、".join(f"{h:02.0f}:00（{v:.1%}）" for h, v in shares.items())
        lines.extend([f"整体平方误差份额最大的三个小时为 {top}。", ""])
        selected = imp[(imp.service == service) & imp.period.eq("test2024") & imp.scope.eq("excl_empty")
                       & imp.baseline.eq("ridge") & imp.view.eq("hour") & imp.model.isin(("xgb_abs", "rf_abs"))]
        for m, p in selected.groupby("model"):
            best = p.loc[p.rmse_improvement_pct.idxmax()]
            hours_won = int(p.rmse_improvement_pct.gt(0).sum())
            block_rows = imp[(imp.service == service) & imp.period.eq("test2024")
                             & imp.scope.eq("excl_empty") & imp.baseline.eq("ridge")
                             & imp.view.eq("block") & imp.model.eq(m)]
            won = block_rows.loc[block_rows.rmse_improvement_pct.gt(0), "hour_block_name"]
            labels = "、".join(won) if len(won) else "无"
            lines.extend([f"{DISPLAY[m]} 相对 Ridge 在 {hours_won}/24 小时降低 RMSE，最大改善为 "
                          f"{best.hour:02.0f}:00 的 {best.rmse_improvement_pct:+.2f}%。"
                          f"取得改善的时段为 {labels}。", ""])
    if len(patterns) == 2 and patterns["yellow"][0] == patterns["fhvhv"][0]:
        model, yhi, ylo = patterns["yellow"]
        _, fhi, flo = patterns["fhvhv"]
        lines.extend(["## 两车种对比", "",
                      f"{DISPLAY[model]} 的最高和最低误差小时在 Yellow 为 {yhi:02.0f}:00 和 {ylo:02.0f}:00，"
                      f"FHVHV 为 {fhi:02.0f}:00 和 {flo:02.0f}:00。上文分别给出了高峰与其余时段的误差，"
                      "以及仅保留非零需求后的变化。", ""])
    lines.extend(["## 局限", "",
                  "各小时、星期类型和节假日的需求构成不同。零需求分层比较有需求时的误差，"
                  "需求规模、波动、日期类型与误差的关联不用于推断因果。"
                  "节假日样本量较小，逐小时结论结合对应样本数解读。", "",
                  "## 断点续跑", "",
                  "`python scripts/evaluate_hourly_errors.py --jobs 2` 跳过已完成检查点。"
                  "本次 Cloud 使用 `PYTHONPATH=/workspace/deps`。"
                  "可用 `--rounds-from` 提供相同设置的既有 CV 轮数表，`--report-only` 刷新汇总。"])
    path = out / "README.md"
    tmp = path.with_suffix(".tmp")
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(path)


if __name__ == "__main__":
    main()
