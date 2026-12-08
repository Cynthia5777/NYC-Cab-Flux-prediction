"""Evaluate saved XGBoost absolute-target forecasts by actual demand level."""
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

SERVICES = {"yellow": "Yellow Taxi", "fhvhv": "FHVHV"}
SCOPES = {"excl_empty": "Excludes six EMPTY_ZONES", "all": "All 263 zones"}
MODEL = "xgb_abs"
TREE_RESULTS = ROOT / "results/trees"
LABELS = cv.DEMAND_LABELS
KEYS = ["ts", "zone_id"]


def eligible_panel(service, folds):
    cache = CACHE_DIR / f"{service}__x_{DEFAULT_CROSS[service]}__v7.parquet"
    columns = KEYS + ["pickups", cv.TARGET, cv.SEASONAL_COL, "is_dst_anomaly"]
    if cache.is_file():
        panel = pd.read_parquet(cache, columns=columns, filters=[
            ("ts", ">=", folds[0].val_start), ("ts", "<", folds[-1].val_end)
        ])
    else:
        panel = build_features(service)[columns]
    # Match cv.evaluate eligibility exactly. No additional DST processing.
    valid = panel[cv.TARGET].notna() & panel[cv.SEASONAL_COL].notna() & ~panel.is_dst_anomaly
    return pd.concat([panel.loc[valid & cv.split_masks(panel, f)[1]].assign(fold=f.name)
                      for f in folds], ignore_index=True)


def prediction_errors(service, path, period):
    is_test = period == "test2024"
    folds = [cv.final_test_fold()] if is_test else cv.make_folds()
    columns = KEYS + ["pickups", "y", "yhat"]
    if is_test:
        pred = pd.read_parquet(path, columns=columns, filters=[("model", "==", MODEL)])
        pred["fold"] = folds[0].name
    else:
        pred = pd.read_parquet(path, columns=columns + ["fold"])
    expected = eligible_panel(service, folds)
    pred = pred.merge(expected, on=KEYS + ["fold"], how="outer", validate="one_to_one",
                      suffixes=("", "_panel"), indicator=True)
    if not pred._merge.eq("both").all():
        raise ValueError(f"Incomplete or unexpected prediction keys in {path}")
    for col in ("y", "pickups"):
        np.testing.assert_array_equal(pred[col], pred[f"{col}_panel"])
    actual = pred.pickups.to_numpy(dtype=float)
    assert np.isfinite(pred[["y", "yhat", cv.SEASONAL_COL]]).to_numpy().all()
    assert ((actual >= 0) & (actual == np.floor(actual))).all()
    np.testing.assert_allclose(pred.y, np.log1p(actual), rtol=1e-12, atol=1e-12)
    error = pred.yhat.to_numpy(dtype=float) - pred.y.to_numpy(dtype=float)
    return pd.DataFrame({
        "zone_id": pred.zone_id, "fold": pred.fold, "pickups": actual,
        "level": pd.cut(actual, cv.DEMAND_BINS, labels=LABELS),
        "error": error, "ae": abs(error), "se": error ** 2,
        "raw_ae": abs(np.expm1(pred.yhat.to_numpy(dtype=float)) - actual),
        "seasonal_ae": abs(pred[cv.SEASONAL_COL].to_numpy(dtype=float) - pred.y),
        "under": error < 0, "over": error > 0,
    })


def divide(numerator, denominator):
    return numerator / denominator if denominator else np.nan


def metrics(group, total_n, total_sse):
    n = len(group)
    ae, sse, naive = (float(group[c].sum()) for c in ("ae", "se", "seasonal_ae"))
    return dict(
        n=n, observation_pct=100 * divide(n, total_n), average_pickups=group.pickups.mean(),
        mae=divide(ae, n), rmse=np.sqrt(divide(sse, n)), mean_bias=group.error.mean(),
        raw_mae=group.raw_ae.mean(), seasonal_naive_mae=divide(naive, n),
        relative_mae=divide(ae, naive), underpredicted_pct=100 * group.under.mean(),
        overpredicted_pct=100 * group.over.mean(),
        exact_pct=100 * (1 - group.under.mean() - group.over.mean()),
        absolute_error_sum=ae, sse=sse, error_share_pct=100 * divide(sse, total_sse),
    )


def check_main(service, period, scope, errors, reference):
    ref_path = TREE_RESULTS / (f"{service}_test2024.csv" if period == "test2024"
                               else f"{service}_xgb_abs_cv_folds.csv")
    archived = pd.read_csv(ref_path)
    archived = archived[archived.model.eq(MODEL)]
    rows = []
    for fold, group in errors.groupby("fold", sort=True):
        ref = archived.iloc[0] if period == "test2024" else archived.set_index("fold").loc[fold]
        n = len(group)
        actual = metrics(group, n, group.se.sum())
        if scope == "all":
            assert n == ref.n
        for metric in ("mae", "rmse"):
            expected = ref[f"{metric}_{scope}"]
            np.testing.assert_allclose(actual[metric], expected, rtol=0, atol=1e-10)
        rows.append(dict(service=service, period=period, scope=scope, fold=fold,
                         reference=str(ref_path.relative_to(ROOT)), prediction_file=str(reference),
                         n=n, archived_n_all=ref.n, mae=actual["mae"], rmse=actual["rmse"],
                         archived_mae=ref[f"mae_{scope}"], archived_rmse=ref[f"rmse_{scope}"],
                         absolute_error_sum=actual["absolute_error_sum"], sse=actual["sse"]))
    return rows


def analyze(service, path, period):
    errors = prediction_errors(service, path, period)
    levels, zeros, audit = [], [], []
    for scope in SCOPES:
        eligible = errors if scope == "all" else errors.loc[~errors.zone_id.isin(cv.EMPTY_ZONES)]
        audit.extend(check_main(service, period, scope, eligible, path))
        n, sse = len(eligible), eligible.se.sum()
        keys = dict(service=service, model=MODEL, period=period, scope=scope)
        cuts = [dict(keys, demand_level=level, **metrics(eligible[eligible.level.eq(level)], n, sse))
                for level in LABELS]
        assert sum(r["n"] for r in cuts) == n
        np.testing.assert_allclose([sum(r[c] for r in cuts) for c in ("absolute_error_sum", "sse")],
                                   [eligible.ae.sum(), sse], rtol=1e-12)
        levels.extend(cuts)
        for label, group in (("all", eligible), ("zero", eligible[eligible.pickups.eq(0)]),
                             ("nonzero", eligible[eligible.pickups.gt(0)])):
            zeros.append(dict(keys, demand_group=label, **metrics(group, n, sse)))
    return levels, zeros, audit


def check_slices(levels):
    rows = []
    for service in SERVICES:
        data = levels.query("period == 'test2024' and scope == 'excl_empty' and service == @service")
        path = TREE_RESULTS / f"{service}_error_slices_test2024.csv"
        ref = pd.read_csv(path).query("slice_type == 'demand_level' and model == 'xgb'")
        joined = data.merge(ref, left_on="demand_level", right_on="slice", suffixes=("", "_main"),
                            validate="one_to_one")
        assert len(joined) == len(LABELS)
        np.testing.assert_array_equal(joined.n, joined.n_main)
        np.testing.assert_allclose(joined.rmse, joined.rmse_main, atol=1e-10, rtol=0)
        np.testing.assert_allclose(joined.mean_bias, joined.bias, atol=1e-10, rtol=0)
        rows.append(joined[["service", "demand_level", "n", "n_main", "rmse", "rmse_main",
                            "mean_bias", "bias"]].rename(columns={"bias": "bias_main"}))
    return pd.concat(rows, ignore_index=True)


def figures(out, levels, zeros):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder = out / "figures"
    folder.mkdir(exist_ok=True)
    specs = [
        ("observation_distribution", "Observation distribution", ["observation_pct"], "Observations (%)"),
        ("log_errors", "MAE and RMSE", ["mae", "rmse"], "Error · log1p pickups"),
        ("mean_bias", "Mean prediction bias", ["mean_bias"], "Prediction − actual · log1p pickups"),
        ("raw_mae", "Raw-scale MAE", ["raw_mae"], "MAE · pickups"),
        ("overall_nonzero_rmse", "Overall vs non-zero demand", ["rmse"], "RMSE · log1p pickups"),
        ("relative_mae", "MAE relative to Seasonal Naive", ["relative_mae"], "MAE / Seasonal Naive MAE"),
        ("squared_error_share", "Squared error contribution", ["error_share_pct"], "Share of log1p SSE (%)"),
    ]
    primary = levels.query("period == 'test2024' and scope == 'excl_empty'")
    primary_zero = zeros.query("period == 'test2024' and scope == 'excl_empty'")
    for service, name in SERVICES.items():
        data = primary[primary.service.eq(service)].set_index("demand_level").reindex(LABELS)
        for file, title, cols, unit in specs:
            fig, ax = plt.subplots(figsize=(7.2, 4.25), layout="constrained")
            plot = data[cols]
            if file == "overall_nonzero_rmse":
                plot = (primary_zero[primary_zero.service.eq(service)].set_index("demand_group")
                        .loc[["all", "nonzero"], cols].rename(index={"all": "All", "nonzero": "Non-zero"}))
            plot.rename(columns={c: c.upper().replace("_", " ") for c in cols}).plot.bar(
                ax=ax, rot=0, color=["#23678b", "#bf6332"][:len(cols)], legend=len(cols) > 1
            )
            if file in ("relative_mae", "mean_bias"):
                ax.axhline(1 if file == "relative_mae" else 0, color="#475569", lw=1, ls="--")
            ax.set(title=f"{name} · XGBoost Absolute · 2024 test\n{title} · excludes six EMPTY_ZONES",
                   xlabel="Actual hourly pickups per zone" if file != "overall_nonzero_rmse" else "Evaluation sample",
                   ylabel=unit)
            ax.grid(axis="y", alpha=.2)
            fig.savefig(folder / f"{service}_{file}.png", dpi=150)
            plt.close(fig)


def report(out, levels, zero, slice_check, audit, missing_cv):
    commit = subprocess.check_output(["git", "merge-base", "HEAD", "origin/main"], cwd=ROOT, text=True).strip()
    lines = ["# Section 4 · Error by Demand Level", "",
             f"实验基于 GitHub main 提交 `{commit}`，只分析最终 XGBoost Absolute（`xgb_abs`）。"
             "2024 完整测试直接复用用户提供的 Drive 逐样本预测，按原特征缓存的时间、区域及实际值逐行核验。"
             "预测及训练参数保持原样，没有重训、调参或下载原始 TLC 记录。", "",
             "主口径排除六个 EMPTY_ZONES，CSV 另给出全部 263 区。沿用 cv.py 已有的样本资格规则和"
             "需求分箱，以实际单量划分 0、1–4、5–19、20–99、100+。缺失值和 DST 异常已按原协议排除。"
             "误差和偏差均在 log1p 尺度，Raw MAE 使用 expm1 转回单量。偏差为预测减实际，"
             "预测完全相等的样本单列，未归入高估或低估。", "",
             "Seasonal Naive 取特征表中的 lag_168，并在同一批样本上计算。"
             "相对 MAE 等于模型 MAE 除以 Seasonal Naive MAE，分母为零时留空。"
             "SSE 份额以同一车种、评价期间及区域范围的总平方误差为分母。"
             "如有 CV 文件，需求级指标汇总五折的实际行，历史整体指标仍逐折核查。", "",
             f"已核对 {len(slice_check)} 组归档 demand-level 的 n、RMSE 和 Bias，以及"
             f" {len(audit)} 个范围 × 评估窗口的主分支整体 MAE 和 RMSE。"
             "各分组样本数、绝对误差和平方误差加总均与直接聚合一致。"
             "MAE、Raw MAE、相对 MAE、高估比例、低估比例和 SSE 份额从逐样本预测新算。", ""]
    if missing_cv:
        labels = "、".join(SERVICES[s] for s in missing_cv)
        lines.extend([f"未找到 {labels} 的 2023 CV 逐样本 Parquet，故这些车种的 CV 切片未生成。"
                      "已有 CV 聚合指标、轮数和其他分析的检查点无法恢复所需逐样本误差。", ""])
    for service, name in SERVICES.items():
        d = levels.query("service == @service and period == 'test2024' and scope == 'excl_empty'").set_index("demand_level")
        z = zero.query("service == @service and period == 'test2024' and scope == 'excl_empty'").set_index("demand_group")
        total, nz = z.loc["all"], z.loc["nonzero"]
        worst = d.rmse.idxmax()
        dominant = d.error_share_pct.idxmax()
        relative = d.relative_mae.idxmin()
        lines.extend([f"## {name} · 2024 完整测试", "",
                      "| 实际单量 | 样本数 | 样本份额 | MAE | RMSE | 偏差 | Raw MAE | 相对 MAE | SSE 份额 |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for label, r in d.iterrows():
            lines.append(f"| {label} | {r.n:,.0f} | {r.observation_pct:.2f}% | {r.mae:.4f} | {r.rmse:.4f} | "
                         f"{r.mean_bias:+.4f} | {r.raw_mae:.3f} | {r.relative_mae:.3f} | {r.error_share_pct:.2f}% |")
        lines.extend(["", f"- log1p RMSE 最大的是 **{worst}**（{d.loc[worst, 'rmse']:.4f}），"
                      f"100+ 组为 {d.loc['100+', 'rmse']:.4f}。Raw MAE 最大的是 **{d.raw_mae.idxmax()}**。", "",
                      f"- 零需求占 {d.loc['0', 'observation_pct']:.2f}%，零需求偏差 {z.loc['zero', 'mean_bias']:+.4f}，"
                      f"非零需求偏差 {nz.mean_bias:+.4f}。零需求高估比例为 {z.loc['zero', 'overpredicted_pct']:.2f}%，"
                      f"非零需求低估比例为 {nz.underpredicted_pct:.2f}%。", "",
                      f"- 排除零需求后，MAE {total.mae:.4f} → {nz.mae:.4f}，"
                      f"RMSE {total.rmse:.4f} → {nz.rmse:.4f}（{100 * (nz.rmse / total.rmse - 1):+.2f}%），"
                      f"Raw MAE {total.raw_mae:.3f} → {nz.raw_mae:.3f}。", "",
                      f"- **{dominant}** 组的 SSE 份额最大（{d.loc[dominant, 'error_share_pct']:.2f}%）。"
                      f"相对 Seasonal Naive 改善最大的是 **{relative}** 组，"
                      f"MAE 下降 {100 * (1 - d.loc[relative, 'relative_mae']):.2f}%。", ""])
    lines.extend(["## 解读与复现", "",
                  "Yellow 的零需求比重大，这组误差低于有单样本，因此整体 log1p RMSE 较低。FHVHV 的零需求较少，组内误差却较高，排除后整体 log1p RMSE 下降。整体误差受各需求组的占比和组内误差共同影响。"
                  "在低单量样本上，同样的单量偏差在 log1p 尺度上可能更大，高单量样本则可能有更大的原始单量误差。"
                  "按实际值分组也会影响观察到的偏差方向，不能用这些条件偏差独立确认因果或识别模型机制。", "",
                  "运行 `python scripts/evaluate_demand_level.py`。若预测存放在其他目录，传入 `--predictions-dir`。"
                  "审计表保留原结果引用和重构值。[逐样本预测来源](https://drive.google.com/drive/folders/1zVqyMejQ0q4rFo59-JbtH_akb4j49NuC)"])
    (out / "README.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions-dir", type=Path, default=TREE_RESULTS / "predictions")
    parser.add_argument("--out", type=Path, default=ROOT / "results/evaluation/demand_level")
    args = parser.parse_args()
    all_levels, all_zeros, all_audit, missing_cv = [], [], [], []
    for service in SERVICES:
        for period, filename in [("test2024", f"{service}_test2024.parquet"),
                                 ("cv2023", f"{service}_xgb_abs_cv.parquet")]:
            path = args.predictions_dir / filename
            if not path.is_file() and period == "cv2023":
                missing_cv.append(service)
                continue
            if not path.is_file():
                parser.error(f"Missing 2024 XGBoost predictions: {path}")
            print(f"Evaluating {service} {period}", flush=True)
            levels, zeros, audit = analyze(service, path, period)
            all_levels.extend(levels)
            all_zeros.extend(zeros)
            all_audit.extend(audit)
    levels, zeros, audit = (pd.DataFrame(records) for records in (all_levels, all_zeros, all_audit))
    slices = check_slices(levels)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    levels[["service", "period", "scope", "demand_level", "n", "observation_pct", "average_pickups"]].to_csv(
        out / "demand_level_statistics.csv", index=False)
    for period, filename in [("test2024", "demand_level_test2024_metrics.csv"),
                             ("cv2023", "demand_level_cv_metrics.csv")]:
        values = levels[levels.period.eq(period)]
        if not values.empty:
            values.to_csv(out / filename, index=False)
    zeros.to_csv(out / "zero_nonzero_metrics.csv", index=False)
    levels[["service", "period", "scope", "demand_level", "n", "sse", "error_share_pct"]].to_csv(
        out / "demand_level_error_contribution.csv", index=False)
    slices.to_csv(out / "demand_level_slice_audit.csv", index=False)
    audit.to_csv(out / "demand_level_reproduction_audit.csv", index=False)
    figures(out, levels, zeros)
    report(out, levels, zeros, slices, audit, missing_cv)


if __name__ == "__main__":
    main()
