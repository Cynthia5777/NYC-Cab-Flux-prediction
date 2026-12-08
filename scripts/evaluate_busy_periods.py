"""Analyze busy periods using the saved absolute-target XGBoost predictions."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nyc_flux import cv
from nyc_flux.features import CACHE_DIR, DEFAULT_CROSS, build_features
from scripts.analyze_tree_errors import day_type

SERVICES = {"yellow": "Yellow Taxi", "fhvhv": "FHVHV"}
TREE_RESULTS = ROOT / "results/trees"
MODEL = "xgb_abs"
KEY = ["ts", "zone_id"]
NORM = "Normal"
CITY = "City-wide Busy"
ZONE = "Zone-level Surge"
CITY_ONLY = "City-wide Busy excluding Surge"
OTHER = "Other Hours"
SEASONAL = "Seasonal-adjusted Surge"
Q = 0.95
FLAGS = ["holiday_federal", "holiday_partial_closure", "holiday_eve_period"]
COLS = KEY + ["pickups", "y", "lag_168", "is_dst_anomaly", "same_hour_8wk_mean",
              "borough", "hour", "precip_mm", "is_snow", "wind_kmh", *FLAGS]
ARCHIVED_GROUPS = {ZONE: "zone surge (>q95 of zone)", CITY_ONLY: "city top-5% hour", OTHER: "other hours"}


def require_panel(service):
    path = CACHE_DIR / f"{service}__x_{DEFAULT_CROSS[service]}__v7.parquet"
    data = pd.read_parquet(path, columns=COLS) if path.is_file() else build_features(service)[COLS]
    # Same eligibility as cv.evaluate, with no DST or missing-value transformations.
    ok = data.y.notna() & data.lag_168.notna() & ~data.is_dst_anomaly
    return data.loc[ok, [c for c in COLS if c != "is_dst_anomaly"]]


def prepared_predictions(path, panel, period):
    test = period == "test2024"
    folds = [cv.final_test_fold()] if test else cv.make_folds()
    columns = KEY + ["pickups", "y", "yhat"]
    if test:
        prediction = pd.read_parquet(path, columns=columns, filters=[("model", "==", MODEL)])
        prediction["fold"] = folds[0].name
    else:
        prediction = pd.read_parquet(path, columns=columns + ["fold"])
    expected = pd.concat([panel.loc[cv.split_masks(panel, fold)[1]].assign(fold=fold.name)
                          for fold in folds], ignore_index=True)
    data = prediction.merge(expected, on=KEY + ["fold"], how="outer", indicator=True,
                            validate="one_to_one", suffixes=("", "_ref"))
    if not data._merge.eq("both").all():
        raise ValueError(f"Prediction coverage differs from the original evaluation: {path}")
    for name in ("y", "pickups"):
        np.testing.assert_array_equal(data[name], data[f"{name}_ref"])
    if not np.isfinite(data[["pickups", "y", "yhat", "lag_168"]].to_numpy()).all():
        raise ValueError(f"Missing values in eligible prediction rows: {path}")
    return data.drop(columns=["_merge", "y_ref", "pickups_ref"])


def base_thresholds(data):
    city = data.groupby("ts", observed=True).pickups.sum()
    return float(city.quantile(Q)), data.groupby("zone_id", observed=True).pickups.quantile(Q)


def fixed_flags(data, city_q, zone_q):
    city_actual = data.groupby("ts", observed=True).pickups.transform("sum")
    zone_limit = data.zone_id.map(zone_q)
    assert zone_limit.notna().all()
    return city_actual.ge(city_q), data.pickups.gt(zone_limit) & data.pickups.gt(0)


def safe_div(a, b):
    return a / b if b else np.nan


def stats(group, denom_n, denom_sse):
    n = len(group)
    ae = group.ae.sum()
    sse = group.se.sum()
    raw_pred = group.predicted_pickups.sum()
    actual = group.pickups.sum()
    naive = group.naive_ae.sum()
    reference = np.expm1(group.same_hour_8wk_mean.astype(float))
    return {
        "n": n, "observation_pct": 100 * safe_div(n, denom_n),
        "actual_mean_pickups": group.pickups.mean(), "predicted_mean_pickups": group.predicted_pickups.mean(),
        "mae": safe_div(ae, n), "rmse": np.sqrt(safe_div(sse, n)), "mean_bias": group.error.mean(),
        "seasonal_naive_mae": safe_div(naive, n), "relative_mae": safe_div(ae, naive),
        "raw_mae": group.raw_ae.mean(), "underprediction_ratio": group.under.mean(),
        "overprediction_ratio": group.over.mean(), "error_share_pct": 100 * safe_div(sse, denom_sse),
        "absolute_error_sum": ae, "sse": sse,
        "actual_pickups_sum": actual, "predicted_pickups_sum": raw_pred,
        "aggregate_demand_bias_pct": 100 * safe_div(raw_pred - actual, actual) if n else np.nan,
        "predicted_positive_anomaly_ratio": group.predicted_positive_anomaly.mean(),
        "predicted_surpassed_anomaly_threshold_ratio": group.predicted_surpassed_threshold.mean(),
        "fraction_of_above_baseline_pickups_captured": safe_div(
            (group.predicted_pickups - reference).sum(), (group.pickups - reference).sum()
        ) if n and group.anomaly.gt(0).all() else np.nan,
    }


def summarize_groups(groups, base, keys):
    n, sse = len(base), base.se.sum()
    baseline = groups.get(NORM, groups.get(OTHER))
    normal = stats(baseline, n, sse) if baseline is not None else None
    rows = []
    for label, group in groups.items():
        row = dict(keys, busy_period=label, **stats(group, n, sse))
        if normal is not None:
            for measure in ("mae", "rmse"):
                row[f"{measure}_increase_vs_normal_pct"] = 100 * (
                    safe_div(row[measure], normal[measure]) - 1
                )
        rows.append(row)
    return rows


def audit_partitions(data, exclusive, service, period, path):
    ref_path = TREE_RESULTS / (f"{service}_test2024.csv" if period == "test2024"
                               else f"{service}_xgb_abs_cv_folds.csv")
    archived = pd.read_csv(ref_path).query("model == @MODEL")
    rows = []
    for fold, subset in data.groupby("fold", observed=True):
        parts = subset.groupby("exclusive", observed=True)[["ae", "se"]].sum()
        counts = subset.exclusive.value_counts()
        n = len(subset)
        sums = parts.sum()
        assert counts.sum() == n
        np.testing.assert_allclose(sums[["ae", "se"]], subset[["ae", "se"]].sum(), rtol=1e-12)
        ref = archived.iloc[0] if period == "test2024" else archived.set_index("fold").loc[fold]
        mae, rmse = sums.ae / n, np.sqrt(sums.se / n)
        np.testing.assert_allclose([mae, rmse], [ref.mae_excl_empty, ref.rmse_excl_empty], atol=1e-10, rtol=0)
        rows.append(dict(service=service, period=period, fold=fold, n=n, absolute_error_sum=sums.ae,
                         sse=sums.se, mae=mae, rmse=rmse, archived_mae=ref.mae_excl_empty,
                         archived_rmse=ref.rmse_excl_empty, prediction_file=str(path)))
    if period == "test2024":
        p = TREE_RESULTS / f"{service}_error_slices_test2024.csv"
        original = pd.read_csv(p).query("model == 'xgb' and slice_type == 'busy'").set_index("slice")
        for row in exclusive:
            published = original.loc[ARCHIVED_GROUPS[row["busy_period"]]]
            assert row["n"] == published.n
            np.testing.assert_allclose([row["rmse"], row["mean_bias"]], [published.rmse, published.bias],
                                       atol=1e-10, rtol=0)
            row.update(archived_n=int(published.n), archived_rmse=published.rmse, archived_bias=published.bias)
    return rows


def episodes(frame, service):
    chosen = frame.loc[frame.seasonal, ["ts", "zone_id", "anomaly", "anomaly_threshold"]].sort_values(
        ["anomaly", "ts", "zone_id"], kind="stable"
    )
    rows = []
    for q in (.25, .50, .75):
        if chosen.empty:
            break
        center = chosen.iloc[round(q * (len(chosen) - 1))]
        hours = (frame.ts - center.ts).dt.total_seconds() / 3600
        p = frame.loc[frame.zone_id.eq(center.zone_id) & hours.between(-6, 6),
                      ["ts", "zone_id", "borough", "pickups", "predicted_pickups", "same_hour_8wk_mean"]].copy()
        p["seasonal_baseline_pickups"] = np.expm1(p.pop("same_hour_8wk_mean"))
        p["relative_hour"] = hours.loc[p.index]
        p = p.sort_values("ts")
        p["service"], p["selected_quantile"] = service, q
        p["surge_center"], p["center_anomaly"] = center.ts, center.anomaly
        rows.append(p)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def analyze(service, panel, history, path, period):
    data = prepared_predictions(path, panel, period)
    data = data.loc[~data.zone_id.isin(cv.EMPTY_ZONES)].reset_index(drop=True)
    data["error"] = data.yhat - data.y
    data["ae"], data["se"] = data.error.abs(), data.error ** 2
    data["naive_ae"] = (data.lag_168 - data.y).abs()
    data["predicted_pickups"] = np.expm1(data.yhat)
    data["raw_ae"] = (data.predicted_pickups - data.pickups).abs()
    data["under"], data["over"] = data.error.lt(0), data.error.gt(0)
    data["level"] = pd.cut(data.pickups, cv.DEMAND_BINS, labels=cv.DEMAND_LABELS)
    data["anomaly"] = data.y - data.same_hour_8wk_mean
    hist_anomaly = history.assign(anomaly=history.y - history.same_hour_8wk_mean)
    history_anomaly_q = hist_anomaly.groupby("zone_id", observed=True).anomaly.quantile(Q)
    data["anomaly_threshold"] = data.zone_id.map(history_anomaly_q)
    coverage = data.anomaly.notna() & data.anomaly_threshold.notna()
    data["seasonal"] = coverage & data.anomaly.gt(0) & data.anomaly.ge(data.anomaly_threshold)
    predicted_anomaly = data.yhat - data.same_hour_8wk_mean
    data["predicted_positive_anomaly"] = predicted_anomaly.gt(0).where(coverage)
    data["predicted_surpassed_threshold"] = (
        predicted_anomaly.gt(0) & predicted_anomaly.ge(data.anomaly_threshold)).where(coverage)
    result = {}
    labels = dict(service=service, model=MODEL, period=period, scope="excl_empty")
    eval_city_q, eval_zone_q = base_thresholds(data)
    fixed_city_q, fixed_zone_q = base_thresholds(history)
    by_definition = []
    for definition, city_q, zone_q in (("evaluation_period", eval_city_q, eval_zone_q),
                                        ("fixed_2023", fixed_city_q, fixed_zone_q)):
        if definition == "fixed_2023" and period != "test2024":
            continue
        if definition == "evaluation_period":
            official = cv.busy_masks(data)
            city, zone = fixed_flags(data, city_q, zone_q)
            # The source helper weights hours by eligible rows. Verify it
            # produces exactly the same flags as the unique-hour CDF here.
            np.testing.assert_array_equal(city, official["city_busy"])
            np.testing.assert_array_equal(zone, official["zone_busy"])
            city, zone = official["city_busy"], official["zone_busy"]
        else:
            city, zone = fixed_flags(data, city_q, zone_q)
        keys = dict(labels, definition=definition, city_p95_pickups=city_q)
        members = {"All": data, NORM: data[~city & ~zone], CITY: data[city], ZONE: data[zone],
                   "Both city and zone": data[city & zone], "Either city or zone": data[city | zone]}
        by_definition.extend(summarize_groups(members, data, keys))
        if definition == "evaluation_period":
            data["exclusive"] = np.select([zone, city], [ZONE, CITY_ONLY], default=OTHER)
            data["city"], data["zone"] = city, zone
            exclusive = summarize_groups(
                {name: data[data.exclusive.eq(name)] for name in (ZONE, CITY_ONLY, OTHER)}, data, keys
            )
            result["exclusive"] = exclusive
            result["audit"] = audit_partitions(data, exclusive, service, period, path)
    result["metrics"] = by_definition
    result["thresholds"] = [
        dict(labels, zone_id=int(z), evaluation_city_p95=eval_city_q, fixed_2023_city_p95=fixed_city_q,
             evaluation_zone_p95=eval_zone_q[z], fixed_2023_zone_p95=fixed_zone_q.get(z, np.nan),
             fixed_2023_anomaly_p95=history_anomaly_q.get(z, np.nan)) for z in eval_zone_q.index
    ]
    if period == "test2024":
        comparable = data[coverage]
        result["seasonal"] = summarize_groups({
            "All baseline-eligible": comparable,
            NORM: comparable[~comparable.seasonal],
            SEASONAL: comparable[comparable.seasonal],
            "Seasonal surge and zone surge": comparable[comparable.seasonal & comparable.zone],
            "Seasonal surge outside zone surge": comparable[comparable.seasonal & ~comparable.zone],
            "Zone surge without seasonal surge": comparable[comparable.zone & ~comparable.seasonal],
            "City-wide busy without seasonal surge": comparable[comparable.city & ~comparable.seasonal],
        }, comparable, dict(labels, definition="fixed_2023_anomaly",
                            anomaly_baseline_eligible_n=len(comparable), excluded_without_baseline=int((~coverage).sum())))
        result["episodes"] = episodes(data, service)
    for axis in ("borough", "hour", "level"):
        groups = []
        for value, part in data.groupby(axis, observed=True, sort=True):
            selected = {NORM: part[~part.city & ~part.zone], CITY: part[part.city], ZONE: part[part.zone]}
            groups.extend(summarize_groups(selected, part, dict(labels, **{axis: value})))
        result[axis] = groups
    # Existing calendar labels and preceding-hour weather features; explicit
    # descriptive cuts that are independent of the forecast error.
    data["calendar"] = day_type(data)
    wet = data.precip_mm.ge(2.5) | data.is_snow.gt(0) | data.wind_kmh.ge(50)
    known = data[["precip_mm", "is_snow", "wind_kmh"]].notna().all(axis=1)
    data["weather"] = np.select([wet, known], ["Adverse preceding hour", "Other known weather"],
                                default="Unavailable")
    result["context"] = []
    for axis in ("calendar", "weather"):
        for value, part in data.groupby(axis, observed=True, sort=True):
            result["context"].extend(summarize_groups(
                {"All": part, ZONE: part[part.zone]}, part,
                dict(labels, context=axis, context_value=value)
            ))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions-dir", type=Path, default=TREE_RESULTS / "predictions")
    parser.add_argument("--out", type=Path, default=ROOT / "results/evaluation/busy_periods")
    args = parser.parse_args()
    paths = {s: args.predictions_dir / f"{s}_test2024.parquet" for s in SERVICES}
    for path in paths.values():
        if not path.is_file():
            parser.error(f"Missing saved test predictions: {path}")
    args.out.mkdir(parents=True, exist_ok=True)
    records, examples, missing = {}, [], []
    for service in SERVICES:
        panel = require_panel(service)
        history = panel.loc[panel.ts.dt.year.eq(2023) & ~panel.zone_id.isin(cv.EMPTY_ZONES)].copy()
        for period, path in (("test2024", paths[service]),
                             ("cv2023", args.predictions_dir / f"{service}_xgb_abs_cv.parquet")):
            if not path.is_file():
                missing.append(service)
                continue
            print(f"Evaluating {service} {period}", flush=True)
            result = analyze(service, panel, history, path, period)
            if "episodes" in result:
                examples.append(result.pop("episodes"))
            for key, rows in result.items():
                records.setdefault(key, []).extend(rows)
        del panel, history
    tables = {key: pd.DataFrame(rows) for key, rows in records.items()}
    test = tables["metrics"].query("period == 'test2024'").copy()
    cv_metrics = tables["metrics"].query("period == 'cv2023'")
    episode_data = pd.concat(examples, ignore_index=True)
    cols = ["service", "model", "period", "scope", "definition", "busy_period", "n", "observation_pct",
            "actual_mean_pickups", "predicted_mean_pickups", "actual_pickups_sum", "predicted_pickups_sum",
            "aggregate_demand_bias_pct", "city_p95_pickups"]
    contribution = ["service", "model", "period", "scope", "definition", "busy_period", "n", "sse", "error_share_pct"]
    files = {
        "busy_period_statistics": tables["metrics"][cols],
        "busy_period_test2024_metrics": test,
        "busy_period_exclusive_metrics": tables["exclusive"],
        "busy_period_borough_metrics": tables["borough"],
        "busy_period_hourly_metrics": tables["hour"],
        "busy_period_demand_level_metrics": tables["level"],
        "seasonal_adjusted_surge_metrics": tables["seasonal"],
        "busy_period_error_contribution": pd.concat([
            tables["metrics"][contribution].assign(grouping="overlapping"),
            tables["exclusive"][contribution].assign(grouping="exclusive"),
            tables["seasonal"][contribution].assign(grouping="seasonal_adjusted"),
        ], ignore_index=True),
        "busy_period_reproduction_audit": tables["audit"],
        "busy_period_thresholds": tables["thresholds"],
        "busy_period_calendar_weather_metrics": tables["context"],
        "representative_surge_episodes": episode_data,
    }
    if not cv_metrics.empty:
        files["busy_period_cv_metrics"] = cv_metrics
    for name, table in files.items():
        table.to_csv(args.out / f"{name}.csv", index=False)
    figures(args.out, test, tables["exclusive"], tables["borough"], episode_data)
    report(args.out, test, tables, missing)


def figures(out, metrics, exclusive, borough, examples):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder = out / "figures"
    folder.mkdir(exist_ok=True)

    def save(fig, name, title):
        fig.suptitle(f"{service_name} · XGBoost Absolute · 2024 test\n{title} · excludes six EMPTY_ZONES")
        fig.savefig(folder / f"{service}_{name}.png", dpi=150)
        plt.close(fig)

    specs = [
        ("mae_rmse", ["mae", "rmse"], "MAE and RMSE", "Error · log1p pickups"),
        ("mean_bias", ["mean_bias"], "Mean prediction bias", "Prediction − actual · log1p pickups"),
        ("actual_vs_predicted", ["actual_mean_pickups", "predicted_mean_pickups"],
         "Average actual and predicted demand", "Pickups per zone-hour"),
        ("error_contribution", ["error_share_pct"], "Mutually exclusive squared error contribution", "Share of log1p SSE (%)"),
        ("seasonal_naive_comparison", ["mae", "seasonal_naive_mae"], "XGBoost and Seasonal Naive", "MAE · log1p pickups"),
    ]
    display = {"mae": "XGBoost MAE", "rmse": "XGBoost RMSE", "seasonal_naive_mae": "Seasonal Naive MAE",
               "actual_mean_pickups": "Actual", "predicted_mean_pickups": "Predicted"}
    for service, service_name in SERVICES.items():
        m = metrics.query("service == @service and definition == 'evaluation_period'").set_index("busy_period")
        for name, cols, title, unit in specs:
            fig, ax = plt.subplots(figsize=(8, 4.8), layout="constrained")
            if name == "error_contribution":
                frame = exclusive.query("service == @service and period == 'test2024'").set_index("busy_period")
                frame = frame.loc[[OTHER, CITY_ONLY, ZONE]].rename(index={CITY_ONLY: "City-wide only"})
            else:
                frame = m.loc[[NORM, CITY, ZONE]]
            frame[cols].rename(columns=display).plot.bar(
                ax=ax, rot=0, color=["#23678b", "#bf6332"][:len(cols)], legend=len(cols) > 1
            )
            if name == "mean_bias":
                ax.axhline(0, color="#475569", lw=1)
            ax.set(xlabel="Busy period", ylabel=unit)
            ax.grid(axis="y", alpha=.2)
            save(fig, name, title + (" · groups may overlap" if name != "error_contribution" else ""))
        fig, ax = plt.subplots(figsize=(9, 4.8), layout="constrained")
        b = borough.query("service == @service and period == 'test2024' and busy_period == @ZONE")
        b.set_index("borough").rmse.plot.bar(ax=ax, color="#23678b", rot=24)
        ax.set(xlabel="", ylabel="RMSE · log1p pickups")
        save(fig, "surge_borough", "Zone surge RMSE by borough")
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), layout="constrained")
        for ax, q in zip(axes, (.25, .50, .75)):
            case = examples[examples.service.eq(service) & examples.selected_quantile.eq(q)]
            if case.empty:
                ax.text(.5, .5, "No eligible episode", transform=ax.transAxes, ha="center")
                continue
            p = case.set_index("relative_hour").reindex(range(-6, 7))
            for field, label in (("pickups", "Actual"), ("predicted_pickups", "XGBoost"),
                                 ("seasonal_baseline_pickups", "8-week baseline")):
                ax.plot(p.index, p[field], marker=".", label=label)
            r = case.iloc[0]
            ax.axvline(0, color="#475569", ls="--", lw=1)
            ax.set(title=f"Q{q:.0%} anomaly · zone {r.zone_id}\n{r.surge_center:%Y-%m-%d %H:%M}",
                   xlabel="Hours from surge", ylabel="Pickups")
            ax.legend(fontsize=7)
        save(fig, "representative_episodes", "Seasonal-adjusted surge episodes · NYC local time")


def report(out, metrics, tables, missing):
    commit = subprocess.check_output(["git", "merge-base", "HEAD", "origin/main"], cwd=ROOT, text=True).strip()
    lines = [
        "# Section 4 · Performance during Unusually Busy Periods", "",
        f"基于 GitHub main 提交 `{commit}`。仅使用最终 XGBoost Absolute（`xgb_abs`），"
        "直接复用用户提供的 2024 完整逐样本测试预测和原聚合特征缓存。"
        "按时间、区域和实际值逐行核验，沿用原 CV 资格规则，排除六个 EMPTY_ZONES。"
        "不存在针对本分析的重训、调参或评价子采样。", "",
        "## 定义与指标", "",
        "- **评价期阈值**复用 cv.busy_masks()。全市繁忙是小时总需求达到评价期第 95 百分位；"
        "局部激增是区小时单量严格超过该区第 95 百分位且为正。"
        "数据核验确认仓库实现与按唯一小时求阈值产生相同标记。Normal 同时排除这两类。"
        "独立比较允许重叠；互斥比较先判局部激增，再判全市繁忙，其余为 Other Hours。"
        "两者都使用已实现的实际需求，是事后诊断。", "",
        "- **固定阈值**用 2023 全年合格数据确定全市和各区的第 95 百分位，应用于 2024。"
        "季节性调整先用实际 log1p 单量减去同小时八周均值，再用 2023 年各区完整异常分布求第 95 百分位。"
        "2024 年异常严格为正且达到阈值的样本属于季节性激增。没有可用季节基准或阈值的行排除在这项分析之外。"
        "报告同时给出超过同一阈值的预测占比，以及预测的超基准单量占实际超基准单量之比。"
        "这些指标描述已发生激增样本上的表现。", "",
        "- MAE、RMSE 和平均偏差为 log1p 尺度。原始单量对每行预测应用 expm1，沿用仓库未裁剪的规则。"
        "总需求偏差为预测单量总和减实际总和，再除以实际总和。"
        "相对 MAE 的分母是同一批样本上 lag_168 的 MAE。"
        "误差增幅相对于同一口径的 Normal。空组和零分母返回 NA。"
        "高估和低估比率按严格大于或小于实际值计算，相等预测不进入两类分子。", "",
        "- Borough、纽约当地目标小时和实际需求等级按评价期阈值细分，各细分的误差份额以该细分全部样本为分母。"
        "节假日沿用项目分类。恶劣天气为上一小时降水至少 2.5 mm、有雪或风速至少 50 km/h，"
        "其他类别为观测齐全且未触发这些标记的样本，缺测单列。天气与节假日表只用于描述。", "",
        "- **代表案例规则**先按实际正向季节异常排序，同值按时间、区域排序，"
        "取第 25、50、75 百分位对应区小时，画出同一区前后 6 小时的真实单量、预测单量和八周基准。"
        "选择过程仅使用实际异常，缺失或不合格小时保留图中空白。", "",
        "互斥组已核对样本数、绝对误差和平方误差的加总。六个归档忙碌切片的 n、RMSE 和偏差"
        "以及两车种主口径的整体 MAE、RMSE 均复现。重叠组保留各自份额，组合份额使用并集重新计算。", "",
    ]
    if missing:
        names = "、".join(SERVICES[s] for s in missing)
        lines.extend([f"未找到 {names} 的 2023 年 CV 逐样本预测，未生成这些车种的 CV 误差。"
                      "2023 原聚合需求和特征已用于固定阈值。", ""])
    for service, name in SERVICES.items():
        m = metrics.query("service == @service and definition == 'evaluation_period'").set_index("busy_period")
        f = metrics.query("service == @service and definition == 'fixed_2023'").set_index("busy_period")
        s = tables["seasonal"].query("service == @service").set_index("busy_period")
        event = s.loc[SEASONAL]
        lines.extend([f"## {name} · 2024 实测结果", "",
                      "| 组别 | n | 样本占比 | MAE | RMSE | 平均偏差 | 总单量偏差 | 相对 MAE | SSE 份额 |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for group in (NORM, CITY, ZONE, "Both city and zone", "Either city or zone"):
            r = m.loc[group]
            lines.append(f"| {group} | {r.n:,.0f} | {r.observation_pct:.2f}% | {r.mae:.4f} | {r.rmse:.4f} | "
                         f"{r.mean_bias:+.4f} | {r.aggregate_demand_bias_pct:+.2f}% | {r.relative_mae:.3f} | "
                         f"{r.error_share_pct:.2f}% |")
        city, zone = m.loc[CITY], m.loc[ZONE]
        normal = s.loc[NORM]
        lines.extend(["", f"- 全市繁忙相对普通时段的 MAE、RMSE 分别变化 "
                      f"{city.mae_increase_vs_normal_pct:+.2f}%、{city.rmse_increase_vs_normal_pct:+.2f}%。"
                      f"局部激增分别变化 {zone.mae_increase_vs_normal_pct:+.2f}%、{zone.rmse_increase_vs_normal_pct:+.2f}%。"
                      f"局部激增中 {zone.underprediction_ratio:.2%} 的样本低估。", "",
                      f"- 相比 Seasonal Naive，全市繁忙和局部激增上的 MAE 分别改善 "
                      f"{100 * (1-city.relative_mae):+.2f}%、{100 * (1-zone.relative_mae):+.2f}%。", "",
                      f"- 固定 2023 年阈值后，全市繁忙与局部激增的 RMSE 分别为 "
                      f"{f.loc[CITY, 'rmse']:.4f}、{f.loc[ZONE, 'rmse']:.4f}，"
                      f"对比该规则下普通时段的 {f.loc[NORM, 'rmse']:.4f}。", "",
                      f"- 季节性激增共有 {event.n:,.0f} 行（{event.observation_pct:.2f}%）。"
                      f"MAE 为 {event.mae:.4f}，RMSE 为 {event.rmse:.4f}（其余季节基准合格样本 {normal.rmse:.4f}），"
                      f"偏差 {event.mean_bias:+.4f}，低估比例 {event.underprediction_ratio:.2%}。"
                      f"实际激增时，{event.predicted_positive_anomaly_ratio:.2%} 的预测在八周基准之上，"
                      f"{event.predicted_surpassed_anomaly_threshold_ratio:.2%} 同时达到规定激增阈值，"
                      f"预测超基准单量占实际超基准单量的 {event.fraction_of_above_baseline_pickups_captured:.2%}。", ""])
        b = tables["borough"].query("service == @service and period == 'test2024' and busy_period == @ZONE "
                                     "and borough != 'EWR' and n > 0")
        h = tables["hour"].query("service == @service and period == 'test2024' and busy_period == @ZONE and n > 0")
        d = tables["level"].query("service == @service and period == 'test2024' and busy_period == @ZONE and n > 0")
        bmax, hmax, dmax = [t.loc[t.rmse.idxmax()] for t in (b, h, d)]
        lines.extend([f"- 局部激增 RMSE 最高的 NYC Borough 为 {bmax.borough}（{bmax.rmse:.4f}，"
                      f"n={bmax.n:,.0f}），最高小时为 {hmax.hour:02.0f}:00（{hmax.rmse:.4f}，n={hmax.n:,.0f}），"
                      f"最高实际需求等级为 {dmax.level}（{dmax.rmse:.4f}，n={dmax.n:,.0f}）。", ""])
    lines.extend(["## 局限与复现", "",
                  "全市繁忙和局部激增的样本构成不同，误差差异不证明模型结构导致该结果。"
                  "按已实现的高需求分组会影响观察到的偏差分布。季节性调整后的样本能帮助排查超常需求，"
                  "这些结果不衡量模型提前识别全部未来激增的能力。", "",
                  "运行 `python scripts/evaluate_busy_periods.py`。可用 `--predictions-dir` 指定同一协议的预测目录，"
                  "当前 Cloud 依赖通过 `PYTHONPATH=/workspace/deps` 使用。"
                  "[2024 逐样本预测来源](https://drive.google.com/drive/folders/1zVqyMejQ0q4rFo59-JbtH_akb4j49NuC)"])
    (out / "README.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
