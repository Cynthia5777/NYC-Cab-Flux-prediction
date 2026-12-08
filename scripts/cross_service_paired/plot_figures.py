"""Main figures for results/cross_service_paired/ (reads only the CSVs in that folder).

fig1_lagged_correlation.png    deseasonalized lagged cross-correlation, city total and per-zone median
fig2_fold_differences.png      cross - own log RMSE per fold (5-fold 2023 CV) and 2024 test, by model
fig3_relative_improvement.png  relative improvement (own - cross) / own of five metrics, CV mean and 2024 test
fig4_cross_coefficients.png    OLS and Lasso (1-SE) coefficients of the three cross-service features per fold

usage: python scripts/cross_service_paired/plot_figures.py
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import OUT

FIG = OUT / "figures"
FIG.mkdir(exist_ok=True)

# reference categorical palette (slots 1-3), validated on white; marker shapes carry identity too
C = {"ols": "#257de0", "lasso_1se": "#f47230", "xgb_abs": "#00b894"}
MK = {"ols": "o", "lasso_1se": "s", "xgb_abs": "D"}
LABEL = {"ols": "OLS", "lasso_1se": "Lasso (1-SE)", "xgb_abs": "XGBoost"}
SVC = {"yellow": "Yellow", "fhvhv": "FHVHV"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.titlecolor": TEXT, "legend.frameon": False, "figure.dpi": 150,
})


def folds():
    parts = []
    for s in SVC:
        for k in ("linear", "xgb"):
            d = pd.read_csv(OUT / f"{s}_{k}_folds.csv")
            d["service"] = s
            parts.append(d)
    return pd.concat(parts, ignore_index=True)


def fig1():
    d = pd.read_csv(OUT / "correlations_lagged_deseasonalized.csv")
    fig, ax = plt.subplots(figsize=(8, 4.2))
    k = d["lag_k_fhvhv_leads"]
    ax.plot(k, d["city_total"], color=C["ols"], lw=2, marker="o", ms=4, label="City-wide hourly total")
    ax.plot(k, d["per_zone_median"], color=C["lasso_1se"], lw=2, marker="s", ms=4, label="Median over 257 zones")
    ax.axhline(0, color=TEXT2, lw=0.8)
    ax.axvline(0, color=GRID, lw=1)
    for col, dy in (("city_total", 0.06), ("per_zone_median", 0.06)):
        for kk in (-1, 1):
            v = float(d.loc[k == kk, col].iloc[0])
            ax.annotate(f"{v:.3f}", (kk, v), xytext=(kk * 14, 10), textcoords="offset points",
                        ha="center", fontsize=8, color=TEXT)
    ax.set_xticks(range(-24, 25, 6))
    ax.set_xlabel("Lag k (hours); k > 0: FHVHV leads yellow, k < 0: yellow leads FHVHV")
    ax.set_ylabel("Correlation (deseasonalized log1p pickups)")
    ax.set_title("Yellow vs FHVHV: lagged cross-correlation, 2023", loc="left")
    ax.legend(loc="upper right")
    ax.text(0, -0.2, "Series minus its 2023 zone x hour-of-week mean; 8,675 eligible hours. "
            "Labels: k = -1 and k = +1 (the one-hour lag used by x_lag_1).",
            transform=ax.transAxes, fontsize=8, color=TEXT2)
    fig.tight_layout()
    fig.savefig(FIG / "fig1_lagged_correlation.png", bbox_inches="tight")
    plt.close(fig)


def fig2(d):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    order = ["fold1", "fold2", "fold3", "fold4", "fold5", "test"]
    xt = ["Jul", "Aug", "Sep", "Oct", "Nov", "2024\ntest"]
    for ax, s in zip(axes, SVC):
        for j, m in enumerate(C):
            g = d[(d.service == s) & (d.model == m)]
            o = g[g.features == "own"].set_index("fold")["log_rmse_excl_empty"]
            c = g[g.features == "cross"].set_index("fold")["log_rmse_excl_empty"]
            diff = (c - o).reindex(order) * 1000
            x = np.arange(len(order)) + (j - 1) * 0.22
            ax.scatter(x, diff, s=46, marker=MK[m], color=C[m], edgecolor="white", linewidth=1.5,
                       label=LABEL[m], zorder=3)
        ax.axhline(0, color=TEXT2, lw=0.9)
        ax.axvline(4.5, color=GRID, lw=1.2, ls="--")
        ax.set_xticks(range(len(order)), xt)
        ax.set_title(f"{SVC[s]}", loc="left")
        ax.set_xlabel("2023 CV validation month | 2024 test")
    axes[0].set_ylabel("Cross - own log RMSE (x 10^-3)\nbelow 0 = cross-service features help")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Change in log RMSE from adding the three cross-service features (excl. empty zones)",
                 x=0.01, ha="left", fontweight="bold", color=TEXT)
    fig.tight_layout()
    fig.savefig(FIG / "fig2_fold_differences.png", bbox_inches="tight")
    plt.close(fig)


def fig3():
    t = pd.read_csv(OUT / "summary_own_vs_cross_excl_empty.csv")
    metrics = [("log_mae", "log MAE"), ("log_rmse", "log RMSE"), ("mase", "MASE"),
               ("raw_mae", "raw MAE (trips)"), ("raw_rmse", "raw RMSE (trips)")]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.4), sharex=True, sharey=True)
    for r, s in enumerate(SVC):
        for ci, (per, ptitle) in enumerate((("cv_mean", "5-fold 2023 CV mean"), ("test", "2024 test"))):
            ax = axes[r, ci]
            g = t[(t.service == s) & (t.period == per)].set_index("model")
            y = np.arange(len(metrics))
            for j, m in enumerate(C):
                vals = [g.loc[m, f"{k}_rel_impr_%"] for k, _ in metrics]
                ax.barh(y + (j - 1) * 0.26, vals, height=0.22, color=C[m], label=LABEL[m],
                        edgecolor="white", linewidth=1)
            ax.axvline(0, color=TEXT2, lw=0.9)
            ax.set_yticks(y, [lbl for _, lbl in metrics])
            ax.invert_yaxis()
            ax.grid(axis="y", visible=False)
            ax.set_title(f"{SVC[s]} - {ptitle}", loc="left")
    for ax in axes[0]:
        ax.text(0.98, 0.03, "Lasso: identical (all cross coefficients 0)", transform=ax.transAxes,
                ha="right", fontsize=8, color=TEXT2)
    fig.supxlabel("Relative improvement (own - cross) / own, %   (> 0 = cross-service features better)",
                  fontsize=10, color=TEXT)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper right", ncol=3, bbox_to_anchor=(0.99, 0.99), fontsize=9)
    fig.suptitle("Own-service (39) vs cross-service (42) features: relative improvement by metric",
                 x=0.01, ha="left", fontweight="bold", color=TEXT)
    fig.tight_layout()
    fig.savefig(FIG / "fig3_relative_improvement.png", bbox_inches="tight")
    plt.close(fig)


def fig4():
    parts = [pd.read_csv(p) for p in sorted(OUT.glob("*_lasso_cross_coefs.csv"))]
    d = pd.concat(parts)
    d = d[d.fold.str.startswith("fold")]
    feats = ["x_lag_1", "x_lag_24", "x_roll_mean_3"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    rng = np.random.default_rng(0)
    for ax, s in zip(axes, SVC):
        for j, m in enumerate(["ols", "lasso_1se"]):
            for i, f in enumerate(feats):
                g = d[(d.service == s) & (d.model == m) & (d.feature == f)]
                x = i + (j - 0.5) * 0.3 + rng.uniform(-0.04, 0.04, len(g))
                ax.scatter(x, g.coef_std, s=40, marker=MK[m], color=C[m], edgecolor="white",
                           linewidth=1.5, zorder=3, label=LABEL[m] if i == 0 else None)
                nz = int(g.nonzero.sum())
                if m == "lasso_1se":
                    ax.annotate(f"non-zero\n{nz}/5", (i + 0.15, 0), xytext=(0, -30), textcoords="offset points",
                                ha="center", fontsize=8, color=TEXT2)
        ax.axhline(0, color=TEXT2, lw=0.9)
        ax.set_xticks(range(3), feats)
        ax.set_title(SVC[s], loc="left")
    axes[0].set_ylabel("Coefficient, standardized feature\n(change in log1p demand per SD)")
    axes[0].legend(loc="upper right")
    fig.suptitle("Coefficients of the cross-service features, five 2023 CV folds (one dot per fold)",
                 x=0.01, ha="left", fontweight="bold", color=TEXT)
    fig.tight_layout()
    fig.savefig(FIG / "fig4_cross_coefficients.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig1()
    fig2(folds())
    fig3()
    fig4()
    print("written:", sorted(p.name for p in FIG.glob("*.png")))
