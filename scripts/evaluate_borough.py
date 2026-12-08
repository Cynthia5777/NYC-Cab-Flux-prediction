"""Reproduce the repository evaluation and aggregate errors by borough and demand."""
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
from scripts.interpretable_linear import FEATURES as INTERPRETABLE_FEATURES

OUT = ROOT / "results/evaluation/borough"
TREES = ROOT / "results/trees"
HISTORICAL_REF = ROOT / "results/evaluation/historical_references"
LINEAR = ROOT / "results/linear"
SERVICES = ("yellow", "fhvhv")
MODELS = ("seasonal_naive_lag168", "same_hour_8wk_mean", "historical_mean", "ridge",
          "lasso_1se", "rf_abs", "xgb_abs", "interpretable")
SCOPES = ("excl_empty", "all")
GROUPS = ("all", "zero", "nonzero")
FOLDS = {f.name: f for f in [*cv.make_folds(), cv.final_test_fold()]}
PANEL_COLUMNS = ["ts", "zone_id", "borough", "pickups", "y", "lag_168", "is_dst_anomaly"]


def save_csv(table, path):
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


def taxonomy(frame, scope):
    return frame if scope == "all" else frame.loc[~frame.zone_id.isin(cv.EMPTY_ZONES)]


def demand_statistics(service, path):
    frame = read_panel(service, PANEL_COLUMNS)
    validate_mapping(frame)
    frame["year"] = frame.ts.dt.year
    assert np.allclose(frame.loc[frame.y.notna(), "y"],
                       np.log1p(frame.loc[frame.y.notna(), "pickups"].astype(float)), rtol=1e-6)
    results = []
    for scope in SCOPES:
        for (year, borough), panel in taxonomy(frame, scope).groupby(
            ["year", "borough"], observed=True
        ):
            valid = panel.y.notna() & ~panel.is_dst_anomaly
            actual = panel.loc[valid, "pickups"].astype("float64")
            nonzero = actual[actual > 0]
            results.append(dict(
                service=service, scope=scope, year=year, borough=borough,
                n_zones=panel.zone_id.nunique(), eligible_observations=len(actual),
                model_eligible_observations=int((valid & panel.lag_168.notna()).sum()),
                excluded_observations=int((~valid).sum()),
                n_eligible_hours=panel.loc[valid, "ts"].nunique(), total_pickups=int(actual.sum()),
                avg_hourly_pickups_per_zone=actual.mean(),
                avg_hourly_pickups_per_borough=actual.sum() / panel.loc[valid, "ts"].nunique(),
                median_hourly_pickups_per_zone=actual.median(), std_hourly_pickups=actual.std(ddof=1),
                zero_demand_ratio=(actual == 0).mean(), nonzero_demand_ratio=len(nonzero) / len(actual),
                avg_pickups_given_nonzero=nonzero.mean(),
            ))
    table = pd.DataFrame(results)
    old = table[table.year == 2023].set_index(["scope", "borough"]).total_pickups
    table["yoy_demand_growth_pct"] = [
        100 * (r.total_pickups / old.loc[r.scope, r.borough] - 1)
        if r.year == 2024 and old.loc[r.scope, r.borough] else np.nan
        for r in table.itertuples()
    ]
    save_csv(table, path)


def model_for(service, name, fold, jobs):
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


def score_job(service, model, fold_name, out, jobs):
    fold = FOLDS[fold_name]
    base_columns = {"seasonal_naive_lag168": ["lag_168"],
                    "same_hour_8wk_mean": ["same_hour_8wk_mean"],
                    "historical_mean": ["dow", "hour"]}
    if model == "interpretable":
        cols = ["same_hour_8wk_mean", "lag_1", "lag_24", "lag_168", "nbr_wlag_1",
                "nbr_roll_mean_3", "anom_3h", "nbr_anom_3h", "zone_rel_speed",
                "precip_mm", "temp_c", "holiday_federal"]
    else:
        cols = base_columns.get(model, feature_columns())
    # Load only evaluation fields first. A prediction cache avoids reading the feature matrix.
    panel = read_panel(service, PANEL_COLUMNS, [("ts", "<", fold.val_end)])
    validate_mapping(panel)
    train, val = cv.split_masks(panel, fold)
    eligible = (panel.y.notna() & panel.lag_168.notna() & ~panel.is_dst_anomaly).to_numpy()
    train_valid, val_valid = train & eligible, val & eligible
    valid = panel.loc[val_valid].copy()
    prediction, source = cached_prediction(service, model, fold, valid)
    best_rounds = None
    min_samples_leaf = None
    if prediction is None:
        data = read_panel(service, cols, [("ts", "<", fold.val_end)])
        assert len(data) == len(panel)
        if model == "interpretable":
            data["level_8wk"] = data["same_hour_8wk_mean"]
            for lag in (1, 24, 168):
                data[f"dev_lag{lag}"] = data[f"lag_{lag}"] - data["level_8wk"]
            data["nbr_trend"] = data["nbr_wlag_1"] - data["nbr_roll_mean_3"]
            columns = INTERPRETABLE_FEATURES[service]
            estimator = GramRidge(columns, [], alpha=1)
        else:
            estimator, columns = model_for(service, model, fold, jobs)
        for col in ("ts", "zone_id"):
            if col in data:
                assert np.array_equal(data[col].to_numpy(), panel[col].to_numpy())
        for col in set(columns) - set(data):
            data[col] = panel[col]
        x_train, x_val = data.loc[train_valid, columns], data.loc[val_valid, columns]
        del data
        estimator.fit(x_train, panel.loc[train_valid, "y"].to_numpy())
        del x_train
        prediction = estimator.predict(x_val)
        best_rounds = getattr(estimator, "best_n_", None)
        min_samples_leaf = getattr(estimator, "min_samples_leaf", None)
        source = "recomputed_baseline" if model in base_columns else "refit_main_protocol"
        del x_val, estimator
    prediction = np.asarray(prediction, dtype=float)
    assert np.isfinite(prediction).all() and len(prediction) == len(valid)
    valid["error"] = prediction - valid.y
    valid["count_error"] = np.expm1(prediction) - np.expm1(valid.y)
    valid["naive_abs"] = (valid.lag_168 - valid.y).abs()
    train_panel = panel.loc[train_valid, ["zone_id", "borough", "y", "lag_168"]].copy()
    train_panel["naive_abs"] = (train_panel.lag_168 - train_panel.y).abs()
    rows = []
    for scope in SCOPES:
        scoped = taxonomy(valid, scope)
        scaled = taxonomy(train_panel, scope).groupby("borough", observed=True).naive_abs.mean()
        for borough, part in scoped.groupby("borough", observed=True):
            for demand, group in zip(GROUPS, (part, part[part.pickups == 0], part[part.pickups > 0])):
                err, count = group.error.to_numpy(), group.count_error.to_numpy()
                rows.append(dict(service=service, model=model, fold=fold_name,
                                 period="test2024" if fold_name == "test" else "cv2023",
                                 val_month="2024" if fold_name == "test" else str(fold.val_start.date())[:7],
                                 scope=scope, borough=borough, demand=demand, n=len(group),
                                 ae=np.abs(err).sum(), se=np.square(err).sum(), bias_sum=err.sum(),
                                 ae_counts=np.abs(count).sum(), se_counts=np.square(count).sum(),
                                 naive_ae=group.naive_abs.sum(), mase_scale=scaled.loc[borough],
                                 n_train_total=int(train_valid.sum()), source=source,
                                 best_boosting_rounds=best_rounds, min_samples_leaf=min_samples_leaf))
    save_csv(pd.DataFrame(rows), out / "checkpoints" / f"{service}_{model}_{fold_name}.csv")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--worker", nargs=3, metavar=("SERVICE", "MODEL", "FOLD"))
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()
    out = args.out.resolve()
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    if args.worker:
        score_job(*args.worker, out, args.jobs)
        return
    if args.report_only:
        with (out / ".report.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            report(out)
        return
    env = dict(os.environ, OPENBLAS_NUM_THREADS=str(args.jobs), OMP_NUM_THREADS=str(args.jobs),
               MKL_NUM_THREADS=str(args.jobs))
    with (out / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for service in SERVICES:
            demand_file = out / f"demand_{service}.csv"
            if not demand_file.is_file():
                demand_statistics(service, demand_file)
        # Evaluate the full test before the slower tree CV, so each report has
        # the complete seven-model test comparison as early as possible.
        fold_names = [fold for fold in FOLDS if fold != "test"]
        schedule = [(model, "test") for model in MODELS]
        schedule += [(model, fold) for model in MODELS for fold in fold_names]
        for model, fold in schedule:
            updated = False
            for service in SERVICES:
                path = out / "checkpoints" / f"{service}_{model}_{fold}.csv"
                if not path.is_file():
                    print(f"Starting {service} {model} {fold}", flush=True)
                    subprocess.run([sys.executable, __file__, "--out", str(out), "--jobs",
                                    str(args.jobs), "--worker", service, model, fold],
                                   env=env, check=True)
                    print(f"Finished {service} {model} {fold}", flush=True)
                    updated = True
            if updated and (fold in ("test", fold_names[-1]) or model in ("rf_abs", "xgb_abs")):
                subprocess.run([sys.executable, __file__, "--out", str(out), "--report-only"],
                               env=env, check=True)


def ratio(numerator, denominator):
    return numerator / denominator.where(denominator != 0)


def metrics(raw):
    df = raw.copy()
    df["mae"] = ratio(df.ae, df.n)
    df["rmse"] = np.sqrt(ratio(df.se, df.n))
    df["bias"] = ratio(df.bias_sum, df.n)
    df["mae_counts"] = ratio(df.ae_counts, df.n)
    df["rmse_counts"] = np.sqrt(ratio(df.se_counts, df.n))
    df["mase"] = ratio(df.mae, df.mase_scale)
    df["relative_mae_seasonal"] = ratio(df.ae, df.naive_ae)
    return df


METRICS = ["mae", "rmse", "bias", "mae_counts", "rmse_counts", "mase", "relative_mae_seasonal"]
TOTALS = ["n", "ae", "se", "bias_sum", "ae_counts", "se_counts", "naive_ae"]
EVAL_KEY = ["service", "period", "model", "scope"]
BOROUGH_KEY = EVAL_KEY + ["borough"]
FOLD_KEY = EVAL_KEY + ["fold"]


def references():
    refs = {}
    for service in SERVICES:
        reference_dir = HISTORICAL_REF if service == "fhvhv" else TREES
        for period, path in [("test2024", reference_dir / f"{service}_test2024.csv"),
                             ("cv2023", LINEAR / f"{service}_cv_folds.csv"),
                             *[("cv2023", (reference_dir if m == "rf_abs" else TREES) / f"{service}_{m}_cv_folds.csv")
                               for m in ("rf_abs", "xgb_abs")]]:
            for row in pd.read_csv(path).itertuples():
                fold = "test" if period == "test2024" else row.fold
                refs[service, period, row.model, fold] = row
    return refs


def reproduce(fold_all):
    refs = references()
    audit = []
    for key, group in fold_all.groupby(FOLD_KEY, sort=False):
        s, p, m, scope, fold = key
        ref = refs.get((s, p, m, fold))
        sample_ref = ref or refs[s, p, "ridge", fold]
        n = int(group.n.sum())
        mae, rmse = group.ae.sum() / n, np.sqrt(group.se.sum() / n)
        original_mae = getattr(ref, "mae_" + scope, np.nan)
        original_rmse = getattr(ref, "rmse_" + scope, np.nan)
        if m == "interpretable" and p == "cv2023":
            archived = pd.read_csv(LINEAR / f"interpretable_{s}_cv.csv").set_index("fold").loc[fold]
            original_mae = archived.get("mae_" + scope, np.nan)
            original_rmse = archived["rmse" if scope == "all" else "rmse_excl_empty"]
        audit.append(dict(zip(FOLD_KEY, key), n=n, main_n_all=sample_ref.n,
                          n_train=int(group.n_train_total.iloc[0]), main_n_train=sample_ref.n_train,
                          row_count_match=(scope != "all" or n == sample_ref.n)
                          and group.n_train_total.eq(sample_ref.n_train).all(),
                          reconstructed_mae=mae, main_mae=original_mae, mae_delta=mae-original_mae,
                          reconstructed_rmse=rmse, main_rmse=original_rmse, rmse_delta=rmse-original_rmse,
                          source=group.source.iloc[0], best_boosting_rounds=group.best_boosting_rounds.iloc[0],
                          min_samples_leaf=group.min_samples_leaf.iloc[0]))
    return pd.DataFrame(audit)


def comparisons(overall):
    overall = overall[(overall.period != "cv2023") | (overall.folds_completed == 5)]
    outputs = []
    for model in ("rf_abs", "xgb_abs"):
        left = overall.loc[overall.model == model].copy()
        for baseline in ("ridge", "seasonal_naive_lag168", "interpretable"):
            keys = ["service", "period", "scope", "borough"]
            right = overall.loc[overall.model == baseline, keys + ["mae", "rmse"]]
            joined = left[keys + ["model", "mae", "rmse"]].merge(right, on=keys, suffixes=("", "_baseline"))
            joined["baseline"] = baseline
            for value in ("mae", "rmse"):
                joined[f"{value}_improvement_pct"] = 100 * (
                    1 - ratio(joined[value], joined[value + "_baseline"])
                )
            outputs.append(joined)
    return pd.concat(outputs, ignore_index=True)


def report(out):
    paths = list((out / "checkpoints").glob("*.csv"))
    demand_files = [out / f"demand_{service}.csv" for service in SERVICES]
    if not all(p.is_file() for p in demand_files):
        return
    demand = pd.concat([pd.read_csv(path) for path in demand_files], ignore_index=True)
    save_csv(demand, out / "borough_demand_statistics.csv")
    if not paths:
        return
    raw = pd.concat([pd.read_csv(path) for path in sorted(paths)], ignore_index=True)
    assert not raw.duplicated(BOROUGH_KEY + ["fold", "demand"]).any()
    assert (raw.groupby(BOROUGH_KEY + ["fold"], observed=True).size() == 3).all()
    assert (raw.groupby(FOLD_KEY, observed=True).size() == 18).all()
    partition = raw.pivot(index=BOROUGH_KEY + ["fold"], columns="demand", values=TOTALS)
    assert all(np.allclose(partition[m, "all"], partition[m, "zero"] + partition[m, "nonzero"])
               for m in TOTALS)
    per_fold = metrics(raw)
    fold_all = per_fold[per_fold.demand == "all"].copy()
    fold_all["squared_error_share"] = ratio(fold_all.se, fold_all.groupby(FOLD_KEY).se.transform("sum"))
    audit = reproduce(fold_all)
    different = (audit.mae_delta.abs() > 5e-7) | (audit.rmse_delta.abs() > 5e-7)
    comparable = audit.main_mae.notna() | audit.main_rmse.notna()
    audit["matches_main_within_5e_7"] = (~different).astype("boolean").where(comparable)
    save_csv(audit, out / "borough_reproduction_audit.csv")
    save_csv(fold_all[fold_all.period == "cv2023"], out / "borough_cv_fold_metrics.csv")
    # Fold MAEs, RMSEs and MASEs are equally weighted, following the published CV convention.
    keys = BOROUGH_KEY + ["demand"]
    grouped = per_fold.groupby(keys, sort=False, dropna=False)
    reduced = grouped[METRICS].mean().join(grouped[TOTALS].sum())
    reduced["folds_completed"] = grouped.fold.nunique()
    reduced["folds_with_observations"] = grouped.n.aggregate(lambda x: int((x > 0).sum()))
    pooled = reduced.reset_index()
    overall = pooled[pooled.demand == "all"].copy()
    overall["squared_error_share"] = ratio(overall.se, overall.groupby(EVAL_KEY).se.transform("sum"))
    overall["absolute_error_share"] = ratio(overall.ae, overall.groupby(EVAL_KEY).ae.transform("sum"))
    overall["observation_share"] = ratio(overall.n, overall.groupby(EVAL_KEY).n.transform("sum"))
    share_cols = BOROUGH_KEY + ["n", "ae", "se", "bias_sum", "observation_share",
                              "absolute_error_share", "squared_error_share", "folds_completed"]
    save_csv(overall[share_cols], out / "borough_error_contribution.csv")
    for period, file in [("cv2023", "borough_cv_metrics.csv"), ("test2024", "borough_test2024_metrics.csv")]:
        save_csv(overall[overall.period == period], out / file)
    splits = pooled.pivot(index=BOROUGH_KEY, columns="demand", values=["mae", "rmse", "ae", "se", "n"])
    ratios = pd.DataFrame(index=splits.index)
    for name in ("mae", "rmse"):
        ratios[f"nonzero_{name}_over_overall"] = ratio(splits[name, "nonzero"], splits[name, "all"])
        for demand_group in ("all", "nonzero"):
            # EWR remains in the metrics, outside the NYC borough rankings.
            city = splits[name, demand_group].where(splits.index.get_level_values("borough") != "EWR")
            ratios[f"{name}_rank_{demand_group}"] = city.groupby(level=EVAL_KEY).rank(method="min")
        ratios[f"{name}_rank_change"] = ratios[f"{name}_rank_nonzero"] - ratios[f"{name}_rank_all"]
    for err, label in [("ae", "absolute"), ("se", "squared")]:
        ratios[f"zero_{label}_error_share"] = ratio(
            splits[err, "zero"], splits[err, "all"]
        ).where(splits["n", "zero"] > 0)
    ratios["zero_observation_share"] = ratio(splits["n", "zero"], splits["n", "all"])
    pooled = pooled.merge(ratios.reset_index(), on=BOROUGH_KEY, validate="many_to_one")
    save_csv(pooled, out / "borough_zero_nonzero_metrics.csv")
    save_csv(per_fold, out / "borough_zero_nonzero_fold_metrics.csv")
    improvement = comparisons(overall)
    save_csv(improvement, out / "borough_model_improvement.csv")
    checks = audit[audit.scope == "all"].copy()
    save_csv(checks[FOLD_KEY + ["source", "best_boosting_rounds", "min_samples_leaf"]],
             out / "prediction_provenance.csv")
    assert audit.row_count_match.all()
    assert np.allclose(overall.groupby(EVAL_KEY).squared_error_share.sum(), 1)
    figures(out, demand, overall, pooled, improvement)
    write_readme(out, demand, overall, pooled, improvement, audit, len(paths))


BOROUGHS = ("Bronx", "Brooklyn", "Manhattan", "Queens", "Staten Island", "EWR")
DISPLAY = dict(zip(MODELS, ["Seasonal naive", "8-week mean", "Historical mean", "Ridge",
                           "Lasso", "Random forest", "XGBoost", "Interpretable Linear"]))
PERIODS = {"cv2023": "2023 CV", "test2024": "2024 test"}


def figures(out, demand, overall, groups, improvement):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder = out / "figures"
    folder.mkdir(exist_ok=True)

    def save(fig, name, heading, subtitle):
        fig.suptitle(f"{service.upper()} · {heading}\n{subtitle}", fontsize=13)
        path = folder / f"{service}_{name}.png"
        tmp = path.with_suffix(".tmp.png")
        fig.savefig(tmp, dpi=145)
        tmp.replace(path)
        plt.close(fig)

    def bars(ax, table, column, keys, names=None):
        if table.empty:
            ax.text(.5, .5, "Pending prediction results", ha="center", transform=ax.transAxes)
            ax.set_axis_off()
            return
        plot = table.pivot(index="borough", columns=keys, values=column).reindex(BOROUGHS)
        if names:
            plot = plot.rename(columns=names)
        plot.plot.bar(ax=ax, rot=27, width=.81, colormap="tab10")
        ax.set_xlabel("")
        ax.grid(axis="y", alpha=.18)
        ax.legend(fontsize=7, ncol=2, frameon=False)

    for service in SERVICES:
        d = demand[demand.service.eq(service) & demand.scope.eq("excl_empty")]
        o = overall[overall.service.eq(service) & overall.scope.eq("excl_empty")]
        o = o[(o.period != "cv2023") | (o.folds_completed == 5)]
        g = groups[groups.service.eq(service) & groups.scope.eq("excl_empty")]
        g = g[(g.period != "cv2023") | (g.folds_completed == 5)]
        for name, label, field, factor, years in [
            ("average_hourly_pickups", "Mean hourly pickups per zone", "avg_hourly_pickups_per_zone", 1, [2023, 2024]),
            ("zero_demand_ratio", "Zero-demand zone-hours (%)", "zero_demand_ratio", 100, [2023, 2024]),
            ("demand_growth", "Total pickups growth (%)", "yoy_demand_growth_pct", 1, [2024]),
        ]:
            headings = [(field, label)]
            if name == "average_hourly_pickups":
                headings.append(("avg_hourly_pickups_per_borough", "Mean hourly pickups per borough"))
            fig, axes = plt.subplots(1, len(headings), figsize=(8 * len(headings), 4.4),
                                     layout="constrained")
            tab = d[d.year.isin(years)].copy()
            tab[field] *= factor
            for ax, (column, ylabel) in zip(np.atleast_1d(axes), headings):
                bars(ax, tab, column, "year", {2024: "2024 vs 2023"} if name == "demand_growth" else None)
                ax.set_ylabel(ylabel)
            save(fig, name, "Average hourly pickups" if len(headings) > 1 else label,
                 "Observed demand · 2023–2024 · Excludes six empty zones")
        fig, axes = plt.subplots(2, 3, figsize=(18, 8), layout="constrained")
        for i, (period, caption) in enumerate(PERIODS.items()):
            for j, name in enumerate(("mae", "rmse", "mase")):
                ax = axes[i, j]
                bars(ax, o[o.period.eq(period)], name, "model", DISPLAY)
                ax.set_title(f"{caption} · {name.upper()}")
        save(fig, "metrics_by_model", "MAE, RMSE and MASE by model",
             "log1p demand · Excludes six empty zones")

        chosen = next((m for m in ("xgb_abs", "rf_abs", "ridge") if m in o.model.values), "ridge")
        for name in ("mae", "rmse"):
            fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), layout="constrained")
            for ax, (period, caption) in zip(axes, PERIODS.items()):
                tab = g[g.period.eq(period) & g.model.eq(chosen) & g.demand.ne("zero")]
                bars(ax, tab, name, "demand", {"all": "Overall", "nonzero": "Non-zero"})
                ax.set_title(caption)
            save(fig, f"overall_nonzero_{name}", f"Overall vs non-zero {name.upper()} · {DISPLAY[chosen]}",
                 "log1p demand · Excludes six empty zones")
        for file, label, col, factor in [
            ("mean_bias", "Mean prediction bias", "bias", 1),
            ("squared_error_contribution", "Share of squared prediction error (%)", "squared_error_share", 100),
            ("rmse_improvement_ridge", "RMSE improvement over Ridge (%)", "rmse_improvement_pct", 1),
        ]:
            fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), layout="constrained")
            for ax, (period, caption) in zip(axes, PERIODS.items()):
                tab = o[o.period.eq(period)].copy()
                if file == "rmse_improvement_ridge":
                    imp = improvement[improvement.baseline.eq("ridge")]
                    tab = imp.merge(tab[BOROUGH_KEY], on=BOROUGH_KEY, validate="one_to_one")
                tab[col] *= factor
                bars(ax, tab, col, "model", DISPLAY)
                ax.set_title(caption)
            save(fig, file, label, "log1p demand · Excludes six empty zones")
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), layout="constrained")
        for ax, (period, caption) in zip(axes, PERIODS.items()):
            year = 2023 if period == "cv2023" else 2024
            view = o[o.period.eq(period) & o.model.eq(chosen)].merge(
                d[d.year.eq(year)][["borough", "zero_demand_ratio"]], on="borough", validate="one_to_one"
            )
            for row in view.itertuples():
                ax.scatter(100 * row.zero_demand_ratio, row.rmse,
                           marker="D" if row.borough == "EWR" else "o")
                ax.annotate(row.borough, (100 * row.zero_demand_ratio, row.rmse),
                            xytext=(3, 3), textcoords="offset points", fontsize=8)
            ax.margins(.22)
            ax.set(title=caption, xlabel="Annual zero-demand zone-hours (%)", ylabel="Validation RMSE")
        save(fig, "sparsity_vs_error", f"Demand sparsity vs prediction error · {DISPLAY[chosen]}",
             "log1p demand · Excludes six empty zones")


def installed_xgboost():
    try:
        return version("xgboost-cpu")
    except PackageNotFoundError:
        return version("xgboost")


def write_readme(out, demand, overall, groups, improvement, audit, completed):
    audit_max = audit[["mae_delta", "rmse_delta"]].abs().max()
    main = overall[(overall.scope == "excl_empty") & (overall.period == "test2024")]
    main_groups = groups[(groups.scope == "excl_empty") & (groups.period == "test2024")]
    reproduced = audit.matches_main_within_5e_7
    mismatch = audit.loc[reproduced.eq(False)].groupby("model").size().to_dict()
    lines = [
        "# Part 4 · Borough-level error and demand sparsity", "",
        f"已完成 **{completed}/{len(SERVICES) * len(MODELS) * len(FOLDS)}** 个车种 × 模型 × 评估窗口。"
        "2023 CV 采用 7–11 月的五折扩展窗口，2024 使用完整测试集。", "",
        "基准提交为 `790b4f4a711adbf0fd9b8498da4bf11fa20ae7e3`。"
        "使用主分支 feature set v1 和 Absolute Target。训练保留全部原协议合格样本，"
        "无 purge gap，2024 数据仅用于评价。Lasso 为正式测试使用的 1-SE 版本。"
        "FHVHV 随机森林使用正式评估的叶节点最小样本数 8。"
        "XGBoost 的 2023 CV 逐折 early stopping，2024 重训固定使用主分支的五折平均选定轮数"
        "（Yellow 2023 轮，FHVHV 2505 轮）。", "",
        "主范围 excl_empty 排除既定六区，补充范围 all 保留 263 区。EWR 单列且不参与 NYC 五区排名，"
        "它仍计入上述范围的整体分母，以保持与原模型结果相同。", "",
        "## 数据与指标", "",
        "- 年度需求包含各年所有实际可观测的 zone-hour，排除已识别的缺报及 DST 异常。真实零值保留。"
        "训练/验证的额外 168 小时滞后可用性要求单独记录为 model_eligible_observations。"
        "各 Borough 小时均值为合计 pickups 除以有效小时数。每区小时均值、中位数、样本标准差均基于"
        "该 Borough 的有效 zone-hour。同比为年度有效 pickups 总量变化，受闰年和缺报小时差影响。", "",
        "- MAE、RMSE、偏差和误差贡献以 log1p 为尺度。偏差为预测减实际。"
        "计数误差将预测与实际分别通过 expm1 转回 trips，沿用原评估的非裁剪做法。"
        "MASE 用同折、同范围、同 Borough 训练样本上的 168 小时 Seasonal Naive MAE 作分母。"
        "相对 MAE 使用同一批验证或测试样本上的 Seasonal Naive MAE。分母为零或空组时指标为空。", "",
        "- CV 的各类误差指标先逐折计算，再等权平均。同一 Borough 的总误差贡献和零需求误差贡献"
        "基于五折加总的绝对误差或平方误差。零需求按实际 pickups 等于 0 定义。"
        "RMSE 和 MAE 改善百分比均以比较基准为分母，正值表示误差降低。", "",
        "## 复现与来源", "",
        "复用了与主分支版本一致的聚合数据特征缓存、现有参数和原始汇总 CSV。"
        "工作区启动时没有预测 Parquet 或序列化模型。"
        "逐折重算三个基线并重新拟合监督模型，逐任务来源见 prediction_provenance.csv。"
        "没有下载原始 TLC trips。", "",
        f"已完成项目的评价与训练行数核对全部通过。区级加权重构和主分支结果的最大绝对差为"
        f" MAE {audit_max.mae_delta:.6g}、RMSE {audit_max.rmse_delta:.6g}。"
        f"在绝对差阈值 5e-7 内复现 {int(reproduced.sum())}/{int(reproduced.notna().sum())} 个具备历史指标的窗口与范围组合。"
        f"超出阈值的分组计数为 `{mismatch}`。"
        "borough_reproduction_audit.csv 逐折记录原值、重算值和差值。"
        "区级平方误差份额之和已核对为 100%。树模型重训可因运行库数值行为与逐折 early stopping 的轮次变化"
        "产生差异。审计记录差值，无法仅凭现有文件确定其来源。", "",
        f"执行环境版本为 pandas {pd.__version__}、NumPy {np.__version__}、"
        f"scikit-learn {version('scikit-learn')}、PyArrow {version('pyarrow')}、"
        f"XGBoost CPU {installed_xgboost()}。", "",
        "## 完成情况", "",
        "| 模型 | Yellow CV | Yellow 2024 | FHVHV CV | FHVHV 2024 |",
        "|---|---:|---:|---:|---:|",
    ]
    counts = audit[audit.scope.eq("all")].groupby(["service", "period", "model"]).size()
    for model in MODELS:
        status = [f"{counts.get((service, period, model), 0)}/{total}"
                  for service in SERVICES for period, total in [("cv2023", 5), ("test2024", 1)]]
        lines.append("| " + " | ".join([DISPLAY[model], *status]) + " |")
    lines.extend(["", "## 正文对照 · Interpretable Linear 与 XGBoost", "",
                  "可解释线性模型沿用主分支显著性分析后的特征配置，以 GramRidge(alpha=1) 预测。"
                  "OLS 系数显著性与预测准确度分别报告。2024 年沿用全量 2023 训练窗口。"
                  "XGBoost 等原有结果保留。", "",
                  "| 车种 | 期间 | 样本 | Borough | 线性 RMSE | XGBoost RMSE | 相对改善 |",
                  "|---|---|---|---|---:|---:|---:|"])
    focus = groups[groups.scope.eq("excl_empty") & groups.model.isin(("interpretable", "xgb_abs"))
                   & groups.demand.isin(("all", "nonzero"))]
    focus = focus[(focus.period != "cv2023") | focus.folds_completed.eq(5)]
    table = focus.pivot(index=["service", "period", "demand", "borough"], columns="model", values="rmse")
    if {"interpretable", "xgb_abs"}.issubset(table.columns):
        for key, r in table.dropna(subset=["interpretable", "xgb_abs"]).iterrows():
            service, period, subset, borough = key
            improvement_pct = 100 * (1 - r.xgb_abs / r.interpretable) if r.interpretable else np.nan
            lines.append(f"| {service.upper()} | {period} | {subset} | {borough} | "
                         f"{r.interpretable:.4f} | {r.xgb_abs:.4f} | {improvement_pct:+.2f}% |")
    if {"interpretable", "xgb_abs"}.issubset(table.columns):
        city = table.reset_index().query("period == 'test2024' and borough != 'EWR'").dropna()
        lines.append("")
        for service in SERVICES:
            outcomes = []
            for demand_group, label in (("all", "整体"), ("nonzero", "非零需求")):
                matched = city[city.service.eq(service) & city.demand.eq(demand_group)]
                wins = int(matched.xgb_abs.lt(matched.interpretable).sum())
                if len(matched) == 5:
                    outcomes.append(f"{label} {wins}/5")
            if outcomes:
                lines.append(f"- {service.upper()} 的 2024 测试中，XGBoost 相对可解释线性模型的 NYC 五区 RMSE 胜出数为"
                             f"{'、'.join(outcomes)}。")
    lines.extend(["", "## 2024 年需求与误差", ""])
    for service in SERVICES:
        dataset = main[main.service.eq(service)]
        available = dataset.model.unique()
        chosen = next((m for m in ("xgb_abs", "rf_abs", "ridge") if m in available), None)
        if chosen is None:
            continue
        lines.extend([f"### {service.upper()} · {DISPLAY[chosen]}", "",
                      "| Borough | 每区每小时 pickups | 需求标准差 | 零值占比 | 同比 | 整体 MAE | 非零 MAE | 整体 RMSE | 非零 RMSE | 平均偏差 | 平方误差份额 |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
        demand24 = demand[demand.year.eq(2024) & demand.scope.eq("excl_empty") & demand.service.eq(service)]
        area = dataset[dataset.model.eq(chosen)].merge(demand24, on=["service", "scope", "borough"])
        nonzero = main_groups[main_groups.model.eq(chosen) & main_groups.service.eq(service)
                              & main_groups.demand.eq("nonzero")].set_index("borough")
        area = area.set_index("borough").reindex(BOROUGHS)
        for b, row in area.iterrows():
            non = nonzero.loc[b]
            lines.append(f"| {b} | {row.avg_hourly_pickups_per_zone:.3f} | {row.std_hourly_pickups:.3f} | "
                         f"{row.zero_demand_ratio:.1%} | {row.yoy_demand_growth_pct:+.2f}% | "
                         f"{row.mae:.4f} | {non.mae:.4f} | {row.rmse:.4f} | {non.rmse:.4f} | "
                         f"{row.bias:+.4f} | {row.squared_error_share:.1%} |")
        city = area.drop(index="EWR")
        si = nonzero.loc["Staten Island"]
        ranks = (si.mae_rank_all, si.mae_rank_nonzero, si.rmse_rank_all, si.rmse_rank_nonzero)
        lines.extend(["", f"Staten Island 在 NYC 五区的 MAE 排名为 {ranks[0]:.0f} → {ranks[1]:.0f}，"
                      f"RMSE 排名为 {ranks[2]:.0f} → {ranks[3]:.0f}（整体 → 非零，1 为最低）。"
                      f"零需求占该区 {si.zero_observation_share:.1%} 的评价行，贡献该区 "
                      f"{si.zero_absolute_error_share:.1%} 的绝对误差和 {si.zero_squared_error_share:.1%} 的平方误差。", ""])
        si_all = city.loc["Staten Island"]
        if service == "yellow":
            lines.extend([f"Yellow Staten Island 每区每小时平均 {si_all.avg_hourly_pickups_per_zone:.3f} 单。"
                          f"去掉零需求后，MAE 和 RMSE 分别变为整体的 {si.nonzero_mae_over_overall:.2f} 倍和 "
                          f"{si.nonzero_rmse_over_overall:.2f} 倍。"
                          "这种变化表明稀疏样本构成对整体误差很重要。", ""])
        else:
            lines.extend([f"FHVHV Staten Island 每区每小时平均 {si_all.avg_hourly_pickups_per_zone:.2f} 单。"
                          f"非零需求 RMSE 为 {si.rmse:.4f}，整体 RMSE 为 {si_all.rmse:.4f}。"
                          "可用非零样本的排名核对高误差是否延续到有需求的时段。", ""])
        leaders = city.squared_error_share.nlargest(3)
        leaders_text = "、".join(f"{name} {value:.1%}" for name, value in leaders.items())
        best = leaders.index[0]
        lines.extend([f"平方误差份额前三为 {leaders_text}。"
                      f"{best} 的样本份额为 {city.loc[best, 'observation_share']:.1%}。", ""])
        lines.extend(["| 模型 | Staten Island MAE 排名 | Staten Island RMSE 排名 |",
                      "|---|---:|---:|"])
        si_models = main_groups[main_groups.service.eq(service) & main_groups.demand.eq("all")
                                & main_groups.borough.eq("Staten Island")].set_index("model")
        for model in MODELS:
            if model in si_models.index:
                r = si_models.loc[model]
                lines.append(f"| {DISPLAY[model]} | {r.mae_rank_all:.0f} → {r.mae_rank_nonzero:.0f} | "
                             f"{r.rmse_rank_all:.0f} → {r.rmse_rank_nonzero:.0f} |")
        lines.append("")
        corr = city[["avg_hourly_pickups_per_zone", "std_hourly_pickups", "zero_demand_ratio", "rmse"]]
        corr = corr.rank().corr()["rmse"]
        lines.extend([f"在五个 NYC Borough 中，RMSE 与平均需求、需求标准差、零值占比的 Spearman 相关"
                      f"分别为 {corr.iloc[0]:+.2f}、{corr.iloc[1]:+.2f}、{corr.iloc[2]:+.2f}。"
                      "这些系数是五区的描述性结果。", ""])
        if service == "yellow":
            area_names = ["Brooklyn", "Bronx", "Queens"]
            selected = city.loc[area_names]
            overall_bias = area.bias_sum.sum() / area.n.sum()
            negative = selected[(selected.bias < 0) & (selected.yoy_demand_growth_pct > 0)]
            evidence = "、".join(negative.index) if len(negative) else "无"
            lines.extend([f"Yellow 主范围整体平均偏差为 {overall_bias:+.4f}。Brooklyn、Bronx、Queens 的同比和偏差见上表。"
                          f"三区对整体偏差的合计加权贡献为 {selected.bias_sum.sum()/area.n.sum():+.4f}。"
                          f"三区中同时出现需求增长和负偏差的 Borough 为 {evidence}。"
                          "年度总量、区域组成、季节变化和模型特征都可能关联偏差。", "",
                          "| Yellow 模型 | NYC 五区 + EWR | Brooklyn | Bronx | Queens |",
                          "|---|---:|---:|---:|---:|"])
            for model, values in dataset.groupby("model"):
                biases = values.set_index("borough").bias
                lines.append(f"| {DISPLAY[model]} | {values.bias_sum.sum()/values.n.sum():+.4f} | "
                             f"{biases.Brooklyn:+.4f} | {biases.Bronx:+.4f} | {biases.Queens:+.4f} |")
            lines.append("")
        subset = improvement[improvement.service.eq(service) & improvement.period.eq("test2024")
                             & improvement.scope.eq("excl_empty") & improvement.baseline.eq("ridge")
                             & improvement.borough.ne("EWR")]
        for model, values in subset.groupby("model"):
            best_zone = values.loc[values.rmse_improvement_pct.idxmax()]
            lines.extend([f"{DISPLAY[model]} 相对 Ridge 的最大 RMSE 改善出现在 {best_zone.borough}"
                          f"（{best_zone.rmse_improvement_pct:+.2f}%）。", ""])
    lines.extend(["## 解读范围", "",
                  "需求和误差比较基于实现中的区域及时间分布。零需求分层是条件评价，"
                  "跨 Borough 的误差排序同时受需求量、分布、模型和尺度影响。"
                  "对较低的整体误差，应同时考察非零误差、稀疏比例和零样本误差贡献。"
                  "Borough 汇总及增长与偏差的同向变化只提供解释线索。", "",
                  "图表展示主范围。两个 Overall vs Non-zero 图与稀疏性散点图使用 XGBoost，"
                  "部分运行期间会以已完成的 Random Forest 或 Ridge 代替，其余模型完整结果见 CSV。", "",
                  "## 断点续跑", "",
                  "安装仓库依赖后，从仓库根目录运行 `python scripts/evaluate_borough.py --jobs 2`。"
                  "在本次 Cloud 工作区中，运行时额外使用 `PYTHONPATH=/workspace/deps`。"
                  "脚本跳过已有的原子写入检查点。使用 `--report-only` 从检查点刷新汇总。", ""])
    path = out / "README.md"
    temp = path.with_suffix(".tmp")
    temp.write_text("\n".join(lines).rstrip() + "\n")
    temp.replace(path)


if __name__ == "__main__":
    main()
