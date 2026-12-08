"""Run the full-data 2023 absolute-target XGBoost sensitivity grid."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nyc_flux import cv
from nyc_flux.features import CACHE_DIR, DEFAULT_CROSS, build_features, feature_columns
from nyc_flux.trees import XGBFlux

SERVICES = ("yellow", "fhvhv")
BASELINE = {"yellow": "A", "fhvhv": "D"}
GRID = {
    "A": (7.872545, 0.212451),
    "B": (47.683618, 0.212451),
    "C": (7.872545, 25.404525),
    "D": (47.683618, 25.404525),
}
CAP = 6000


def parameters(service, experiment):
    path = ROOT / "results" / "trees" / f"{service}_xgb_params.json"
    params = json.loads(path.read_text())["xgb"]
    if experiment != BASELINE[service]:
        params["min_child_weight"], params["reg_lambda"] = GRID[experiment]
    return params


def atomic_text(path, contents):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(contents)
    temporary.replace(path)


def run_fold(out, service, experiment, number, jobs):
    fold = cv.make_folds(gap_hours=0)[number - 1]
    key = f"{service}_{experiment}_{fold.name}"
    print(f"Starting {key}", flush=True)
    cols = feature_columns()
    assert len(cols) == 39
    cache = CACHE_DIR / f"{service}__x_{DEFAULT_CROSS[service]}__v7.parquet"
    if not cache.exists():
        build_features(service)
    needed = list(dict.fromkeys([*cols, "ts", cv.TARGET, cv.SEASONAL_COL, "is_dst_anomaly"]))
    df = pd.read_parquet(cache, columns=needed, filters=[
        ("ts", ">=", fold.train_start), ("ts", "<", fold.val_end),
    ])
    tr, va = cv.split_masks(df, fold)
    eligible = (df[cv.TARGET].notna() & df[cv.SEASONAL_COL].notna()
                & ~df["is_dst_anomaly"]).to_numpy()
    tr &= eligible
    va &= eligible
    x_train = df.loc[tr, cols + ["ts"]]
    x_val = df.loc[va, cols + ["ts"]]
    y_train = df.loc[tr, cv.TARGET].to_numpy()
    y_val = df.loc[va, cv.TARGET].to_numpy()
    del df
    params = parameters(service, experiment)
    model = XGBFlux(**params, residual=False, n_estimators=CAP, n_jobs=jobs)
    start = time.perf_counter()
    model.fit(x_train, y_train)
    fit_s = time.perf_counter() - start
    # ru_maxrss counts native XGBoost allocations and is scoped to this worker.
    peak_fit_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    tr_scope = ~np.isin(x_train["zone_id"], cv.EMPTY_ZONES)
    va_scope = ~np.isin(x_val["zone_id"], cv.EMPTY_ZONES)
    pred_val = model.predict(x_val)
    pred_train = model.predict(x_train)
    train_rmse = cv._rmse(y_train[tr_scope], pred_train[tr_scope])
    val_rmse = cv._rmse(y_val[va_scope], pred_val[va_scope])
    row = {
        "service": service, "experiment": experiment, "fold": fold.name,
        "val_month": f"{fold.val_start:%Y-%m}", "baseline": experiment == BASELINE[service],
        "min_child_weight": params["min_child_weight"], "reg_lambda": params["reg_lambda"],
        "n_train": len(y_train), "n_validation": len(y_val),
        "n_train_scored": int(tr_scope.sum()), "n_validation_scored": int(va_scope.sum()),
        "val_rmse": val_rmse, "val_mae": cv._mae(y_val[va_scope], pred_val[va_scope]),
        "train_rmse": train_rmse, "generalization_gap": val_rmse - train_rmse,
        "val_rmse_all": cv._rmse(y_val, pred_val), "val_mae_all": cv._mae(y_val, pred_val),
        "train_rmse_all": cv._rmse(y_train, pred_train),
        "best_boosting_rounds": model.best_n_, "holdout_rounds_run": len(model.holdout_curve_),
        "hit_cap": len(model.holdout_curve_) == CAP, "repo_hit_cap": bool(model.hit_cap_),
        "holdout_rmse": model.holdout_rmse_, "fit_seconds": fit_s,
        "peak_rss_through_fit_mib": peak_fit_mib,
        "peak_worker_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    }
    atomic_text(out / "checkpoints" / f"{key}.json", json.dumps(row, indent=2) + "\n")
    print(f"Finished {key} RMSE={val_rmse:.6f} rounds={model.best_n_} fit={fit_s:.1f}s", flush=True)


def resource_limits():
    limits = {"affinity_cpu_count": len(os.sched_getaffinity(0))}
    for name in ("memory.max", "memory.current", "cpu.max"):
        path = Path("/sys/fs/cgroup") / name
        if path.is_file():
            limits[name] = path.read_text().strip()
    meminfo = Path("/proc/meminfo").read_text().splitlines()
    limits["host_mem_available_kib"] = int(next(
        line.split()[1] for line in meminfo if line.startswith("MemAvailable:")
    ))
    return limits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "absolute_regularization")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--worker", nargs=3, metavar=("SERVICE", "EXPERIMENT", "FOLD"),
                        help=argparse.SUPPRESS)
    args = parser.parse_args()
    out = args.out.resolve()
    if args.worker:
        service, experiment, number = args.worker
        run_fold(out, service, experiment, int(number), args.jobs)
        return

    import xgboost

    out.mkdir(parents=True, exist_ok=True)
    (out / "checkpoints").mkdir(exist_ok=True)
    with (out / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        metadata = {
            "base_commit": subprocess.check_output(
                ["git", "merge-base", "HEAD", "origin/main"], cwd=ROOT, text=True
            ).strip(),
            "xgboost": xgboost.__version__, "pandas": pd.__version__, "numpy": np.__version__,
            "jobs": args.jobs, "feature_columns": feature_columns(), "cap": CAP,
            "target": "log1p(pickups)", "residual": False, "gap_hours": 0,
            "train_fraction": 1.0, "reporting_scope": "excl_empty",
            "parameters": {s: {e: parameters(s, e) for e in GRID} for s in SERVICES},
        }
        manifest = out / "manifest.json"
        if manifest.exists() and json.loads(manifest.read_text()) != metadata:
            raise SystemExit("Existing run metadata differs. Use a new --out directory.")
        if not manifest.exists():
            atomic_text(manifest, json.dumps(metadata, indent=2) + "\n")
        resources = out / "resources.json"
        if not resources.exists() and not args.report_only:
            atomic_text(resources, json.dumps(resource_limits(), indent=2) + "\n")
        report(out)
        if args.report_only:
            return
        env = dict(os.environ, OPENBLAS_NUM_THREADS=str(args.jobs),
                   OMP_NUM_THREADS=str(args.jobs), MKL_NUM_THREADS=str(args.jobs))
        for service in SERVICES:
            for experiment in (BASELINE[service], *(e for e in GRID if e != BASELINE[service])):
                for number in range(1, 6):
                    checkpoint = out / "checkpoints" / f"{service}_{experiment}_fold{number}.json"
                    if checkpoint.exists():
                        continue
                    subprocess.run(
                        [sys.executable, __file__, "--out", str(out), "--jobs", str(args.jobs),
                         "--worker", service, experiment, str(number)],
                        env=env, check=True,
                    )
                    report(out)


def report(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [json.loads(path.read_text()) for path in sorted((out / "checkpoints").glob("*.json"))]
    records = {(r["service"], r["experiment"], r["fold"]): r for r in rows}
    folds = [fold.name for fold in cv.make_folds()]
    for row in rows:
        base = records.get((row["service"], BASELINE[row["service"]], row["fold"]))
        row["rmse_improvement_vs_baseline"] = base["val_rmse"] - row["val_rmse"] if base else None
        row["rmse_improvement_vs_baseline_all"] = (
            base["val_rmse_all"] - row["val_rmse_all"] if base else None
        )
        row["generalization_gap_all"] = row["val_rmse_all"] - row["train_rmse_all"]
    if rows:
        atomic_text(out / "fold_metrics.csv", pd.DataFrame(rows).to_csv(index=False))

    summary = []
    for service in SERVICES:
        for experiment in GRID:
            params = parameters(service, experiment)
            group = [records[(service, experiment, f)] for f in folds if (service, experiment, f) in records]
            matched = [r for r in group if r["rmse_improvement_vs_baseline"] is not None]
            rec = {
                "service": service, "experiment": experiment,
                "min_child_weight": params["min_child_weight"], "reg_lambda": params["reg_lambda"],
                "baseline": experiment == BASELINE[service], "folds_completed": len(group),
                "missing_folds": " ".join(f for f in folds if (service, experiment, f) not in records),
                "folds_paired_to_baseline": len(matched),
                "folds_beating_baseline": sum(r["rmse_improvement_vs_baseline"] > 0 for r in matched)
                if matched else None,
            }
            if group:
                table = pd.DataFrame(group)
                rec.update(
                    mean_val_rmse=table.val_rmse.mean(),
                    mean_val_rmse_all=table.val_rmse_all.mean(),
                    sd_val_rmse_all=table.val_rmse_all.std(ddof=1),
                    mean_val_mae_all=table.val_mae_all.mean(),
                    mean_train_rmse_all=table.train_rmse_all.mean(),
                    mean_generalization_gap_all=table.generalization_gap_all.mean(),
                    sd_val_rmse=table.val_rmse.std(ddof=1),
                    mean_val_mae=table.val_mae.mean(),
                    mean_train_rmse=table.train_rmse.mean(),
                    mean_generalization_gap=table.generalization_gap.mean(),
                    mean_best_boosting_rounds=table.best_boosting_rounds.mean(),
                    folds_hit_cap=int(table.hit_cap.sum()),
                    total_fit_seconds=table.fit_seconds.sum(),
                    peak_worker_rss_mib=table.peak_worker_rss_mib.max(),
                )
            if matched:
                improvement = np.mean([r["rmse_improvement_vs_baseline"] for r in matched])
                reference = np.mean([records[(service, BASELINE[service], r["fold"])]["val_rmse"]
                                     for r in matched])
                improvements_all = [r["rmse_improvement_vs_baseline_all"] for r in matched]
                reference_all = np.mean([records[(service, BASELINE[service], r["fold"])]["val_rmse_all"]
                                         for r in matched])
                rec.update(paired_rmse_improvement=improvement,
                           paired_rmse_improvement_all=np.mean(improvements_all),
                           paired_rmse_improvement_pct_all=100 * np.mean(improvements_all) / reference_all,
                           folds_beating_baseline_all=sum(d > 0 for d in improvements_all),
                           paired_rmse_improvement_pct=100 * improvement / reference)
            summary.append(rec)

    summary_table = pd.DataFrame(summary)
    for name in ("folds_beating_baseline", "folds_beating_baseline_all", "folds_hit_cap"):
        if name in summary_table:
            summary_table[name] = summary_table[name].astype("Int64")
    atomic_text(out / "summary.csv", summary_table.to_csv(index=False))
    metadata = json.loads((out / "manifest.json").read_text())
    lines = [
        "# Absolute Target 正则化敏感性实验", "",
        f"主分支基准提交 `{metadata['base_commit']}`。已完成 **{len(rows)}/40** 折。", "",
        "使用仓库聚合数据和 feature set v1 的 39 个特征。仅使用 2023 年数据训练和选择模型。"
        "7–11 月逐月验证，expanding window，zero purge gap。过滤缺失目标、缺失季节性滞后和 DST 异常，"
        "每折重训使用 100% 合格训练行。使用 `log1p(pickups)` 和 `residual=False`。", "",
        "Yellow 的原组合是 A，FHVHV 的原组合是 D。两者均直接使用各自参数 JSON 的完整精度。"
        "其余组合采用指定网格值，各车种配置中只有 min_child_weight 和 reg_lambda 随组合变化。"
        "每个车种和组合的完整模型参数均记录在 manifest.json 中。", "",
        "每折训练窗末尾 336 小时用于 RMSE early stopping，patience 为 50 轮，最多 6000 轮，"
        "再按最佳轮数用完整训练窗重训。CSV 同时记录实际用尽 6000 轮和仓库原有的近上限标志。", "",
        "全部指标在 log1p 尺度计算。参数适用性和跨车种比较使用全部 263 区的分数。"
        "表格和热图沿用仓库排除六个近空需求区的展示口径，CSV 同时提供两种口径。"
        "仓库记录显示该六区清单曾参考 2023–24 年需求，因此全区比较用于避免依赖这份清单。"
        "五折标准差采用样本标准差。RMSE 改善等于配对折的原组合 RMSE"
        " 减去新组合 RMSE，正值代表改善。训练时间包含 early stopping 和完整重训。"
        "峰值内存为单折进程 RSS，计入原生 XGBoost 分配以及该进程内的准备工作。", "",
        f"运行使用 XGBoost {metadata['xgboost']}，每个模型 {metadata['jobs']} 线程，"
        "单折单进程串行训练并复用 Parquet 特征缓存。", "",
        "| 车种 | 组合 | 已完成折 | 平均验证 RMSE | 标准差 | 配对 RMSE 改善 | 优于原组合的折 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]

    def display(value):
        return "—" if value is None or not np.isfinite(value) else f"{value:.6f}"

    for r in summary:
        name = r["experiment"] + ("（原组合）" if r["baseline"] else "")
        pair_count = r["folds_paired_to_baseline"]
        wins = f"{r['folds_beating_baseline']}/{pair_count}" if pair_count else "—"
        lines.append(f"| {r['service']} | {name} | {r['folds_completed']}/5 | "
                     f"{display(r.get('mean_val_rmse'))} | {display(r.get('sd_val_rmse'))} | "
                     f"{display(r.get('paired_rmse_improvement'))} | {wins} |")
    lines.extend(["", "表中未满五折的均值只涵盖已完成折。热图只为完整五折的格子着色。", ""])
    contrasts = {}
    resources_path = out / "resources.json"
    if resources_path.exists():
        limits = json.loads(resources_path.read_text())
        lines.extend([f"运行前资源检查记录在 [resources.json](resources.json)。"
                      f"容器内存上限为 {limits.get('memory.max', '未知')} 字节，"
                      f"CPU 配额为 `{limits.get('cpu.max', '未知')}`。", ""])

    for service in SERVICES:
        subset = {r["experiment"]: r for r in summary if r["service"] == service}
        values = {e: r["mean_val_rmse"] for e, r in subset.items() if r["folds_completed"] == 5}
        fig, ax = plt.subplots(figsize=(6.4, 4), layout="constrained")
        mat = np.array([[values.get("A", np.nan), values.get("C", np.nan)],
                        [values.get("B", np.nan), values.get("D", np.nan)]])
        cmap = plt.colormaps["viridis_r"].copy()
        cmap.set_bad("#e5e7eb")
        finite = mat[np.isfinite(mat)]
        # Use the same visual span around the observed value when there is one cell only.
        low, high = (finite.min(), finite.max()) if len(finite) else (0, 1)
        if low == high:
            low, high = low - .001, high + .001
        im = ax.imshow(mat, cmap=cmap, vmin=low, vmax=high)
        ax.set_xticks([0, 1], ["0.212451", "25.404525"])
        ax.set_yticks([0, 1], ["7.872545", "47.683618"])
        ax.set(xlabel="reg_lambda", ylabel="min_child_weight",
               title=f"{service.upper()} · Absolute target")
        ax.axhline(0.5, color="white", linewidth=1)
        ax.axvline(0.5, color="white", linewidth=1)
        for i, j, e in [(0, 0, "A"), (1, 0, "B"), (0, 1, "C"), (1, 1, "D")]:
            r = subset[e]
            label = f"{e}{' (baseline)' if r['baseline'] else ''}"
            value = values.get(e)
            if value is None:
                content = f"{label}\n{r['folds_completed']}/5 folds"
                color = "#111827"
            else:
                content = f"{label}\n{value:.6f}"
                color = "white" if np.mean(cmap(im.norm(value))[:3]) < .55 else "black"
            ax.text(j, i, content, ha="center", va="center", color=color)
        if len(finite):
            fig.colorbar(im, ax=ax, label="5-fold mean validation RMSE (257 zones)")
        tmp = out / f"{service}_heatmap.tmp.png"
        fig.savefig(tmp, dpi=160)
        tmp.replace(out / f"{service}_heatmap.png")
        plt.close(fig)
        values = {e: r["mean_val_rmse_all"] for e, r in subset.items() if r["folds_completed"] == 5}
        if len(values) == len(GRID):
            original = BASELINE[service]
            best = min(values, key=values.get)
            reduction = values[original] - values[best]
            lines.append(f"- {service} 全区最低五折平均 RMSE 为 {best}（{values[best]:.6f}），"
                         f"原组合 {original} 为 {values[original]:.6f}，差值 {reduction:.6f}。")
            if best == original:
                lines.append(f"- {service} 的原组合在本次网格中仍可保留。")
            else:
                lines.append(f"- {service} 的原组合在本次网格中平均 RMSE 高于 {best}，"
                             f"{best} 在 {subset[best]['folds_beating_baseline_all']}/5 折优于原组合。")
        else:
            lines.append(f"- {service} 的五折网格尚未完成，原组合是否仍适用待验证。")
        if {"A", "D"} <= values.keys():
            delta = values["A"] - values["D"]
            contrasts[service] = (delta, 100 * delta / values["A"])
            per_fold = [records[(service, "A", f)]["val_rmse_all"] -
                        records[(service, "D", f)]["val_rmse_all"] for f in folds]
            lines.append(f"- {service} 的强正则化 D 相对弱正则化 A，全区平均 RMSE 改善 "
                         f"{delta:+.6f}（{contrasts[service][1]:+.3f}%），"
                         f"D 在 {sum(d > 0 for d in per_fold)}/5 折胜出。")
        if len(values) == len(GRID):
            lines.append(f"- {service} 提高 min_child_weight 的 RMSE 改善分别为 "
                         f"{values['A'] - values['B']:+.6f}（低 lambda）和 "
                         f"{values['C'] - values['D']:+.6f}（高 lambda）。"
                         f"提高 lambda 的改善分别为 {values['A'] - values['C']:+.6f}（低 child weight）"
                         f"和 {values['B'] - values['D']:+.6f}（高 child weight）。")
    if len(contrasts) == len(SERVICES):
        yellow, fhvhv = (contrasts[s] for s in SERVICES)
        relative = "更大" if fhvhv[1] > yellow[1] else "相同" if fhvhv[1] == yellow[1] else "更小"
        absolute = "更大" if fhvhv[0] > yellow[0] else "相同" if fhvhv[0] == yellow[0] else "更小"
        fhvhv_result = "降低了" if fhvhv[0] > 0 else "提高了" if fhvhv[0] < 0 else "没有改变"
        lines.append(f"- 在 A→D 比较中，强正则化{fhvhv_result} FHVHV 的平均 RMSE。"
                     f"相对于 Yellow，FHVHV 的相对改善{relative}，绝对改善{absolute}。"
                     "该比较以各车种原有的模型配置和 2023 年验证窗口为条件。"
                     "五个训练窗相互重叠。车种、需求分布和固定超参数的差异无法从这个设计中拆分。")
    else:
        lines.append("- 两个车种的 A→D 五折配对比较尚未齐备，FHVHV 是否从强正则化中获益更多待验证。")
    lines.extend([
        "", "## 复现与续跑", "",
        "在仓库根目录安装 requirements.txt 对应依赖及 matplotlib，"
        "使用 manifest.json 记录的 Python 包版本和线程数。以下命令会跳过已有的单折检查点。"
        "新的独立运行可使用 `--out` 指定新目录。", "",
        "```bash",
        f"python scripts/validate_absolute_regularization.py --jobs {metadata['jobs']}",
        "```",
    ])
    atomic_text(out / "README.md", "\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
