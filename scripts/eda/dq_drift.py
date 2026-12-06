"""Data-quality counts from the processed panels + descriptive 2023->2024 drift.
Usage: python dq_drift.py <repo> <feat dir> <out dir>
Nothing here is fit or tuned on 2024: it compares distributions only."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO, FEAT, OUT = map(Path, sys.argv[1:4]); OUT.mkdir(parents=True, exist_ok=True)
P = REPO / "data/processed"
C = dict(blue="#257de0", orange="#f47230", aqua="#00b894", yellow="#f2a600", violet="#6a4ce2",
         red="#ec4647", grey="#9c9c9c", ink="#191919")
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#bbbbbb", "axes.grid": True, "grid.color": "#eeeeee",
                     "axes.titleweight": "bold", "axes.titlesize": 11, "text.color": C["ink"]})
stats = {}
zones = pd.read_csv(P / "zones.csv")

# ---------- data quality: panel ----------
dq = {}
for svc in ["yellow", "green", "fhvhv"]:
    h = pd.read_parquet(P / f"hourly_{svc}.parquet")
    n = len(h); zero = int((h.pickups == 0).sum())
    zero_both = int(((h.pickups == 0) & (h.dropoffs == 0)).sum())
    per_year = h.groupby(h.pickup_hour.dt.year).pickups.sum().astype(int).to_dict()
    hourly_tot = h.groupby("pickup_hour").pickups.sum()
    dq[svc] = dict(rows=n, zones=int(h.zone_id.nunique()), hours=int(h.pickup_hour.nunique()),
                   pickups_total=int(h.pickups.sum()), pickups_by_year={str(k): v for k, v in per_year.items()},
                   zero_cells=zero, zero_share=zero / n, zero_cells_no_dropoffs=zero_both,
                   all_zero_hours=int((hourly_tot == 0).sum()),
                   always_empty_zones_2023=sorted(h[h.pickup_hour.dt.year == 2023].groupby("zone_id").pickups.sum()
                                                  .loc[lambda s: s == 0].index.tolist()))
stats["panel"] = dq
for svc in ["yellow", "fhvhv"]:
    f = pd.read_parquet(FEAT / f"feat_{svc}.parquet", columns=["ts", "zone_id", "is_data_gap", "is_dst_anomaly", "imputed"])
    g = f[f.is_data_gap == 1]
    stats["panel"][svc].update(gap_cells=int(len(g)), gap_hours=int(g.ts.nunique()),
                               gap_first=str(g.ts.min()), gap_last=str(g.ts.max()),
                               dst_cells=int((f.is_dst_anomaly == 1).sum()), dst_hours=sorted(map(str, f[f.is_dst_anomaly == 1].ts.unique())),
                               imputed_cells=int((f.imputed == 1).sum()))
print(json.dumps(stats["panel"], indent=1, default=str))

# ---------- drift ----------
drift = {}
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
for ax, svc, col in zip(axes, ["yellow", "fhvhv"], [C["yellow"], C["blue"]]):
    h = pd.read_parquet(P / f"hourly_{svc}.parquet").merge(zones[["zone_id", "borough"]], on="zone_id")
    h["year"] = h.pickup_hour.dt.year
    b = h.groupby(["borough", "year"]).pickups.sum().unstack()
    b = b[b[2023] > 0]; yoy = (b[2024] / b[2023] - 1).drop(["Unknown", "EWR"], errors="ignore").sort_values()
    drift[f"{svc}_borough_yoy"] = yoy.round(4).to_dict()
    share = (b[2023] / b[2023].sum()).reindex(yoy.index)
    drift[f"{svc}_borough_share2023"] = share.round(4).to_dict()
    ax.barh(yoy.index, yoy.values * 100, color=col, height=0.6, zorder=3); ax.grid(axis="y", visible=False)
    pad = np.abs(yoy.values).max() * 100 * 0.02
    for i, (v, sh) in enumerate(zip(yoy.values * 100, share.values)):
        ax.text(v + (pad if v >= 0 else -pad), i, (f"{v:+.1f}%  ({sh:.1%} of 2023)").replace("(0.0%", "(<0.1%") if v >= 0 else f"({sh:.1%} of 2023)  {v:+.1f}%".replace("(0.0%", "(<0.1%"),
                va="center", ha="left" if v >= 0 else "right", fontsize=8)
    ax.axvline(0, color=C["ink"], lw=0.8); ax.set_xlabel("2024 vs 2023 pickups (%)")
    ax.set_title({"yellow": "Yellow", "fhvhv": "FHVHV"}[svc] + ": year-over-year change by borough")
    lim = np.abs(yoy.values * 100).max() * 1.9; ax.set_xlim(-lim * (0.95 if yoy.min() < 0 else 0.1), lim)
fig.tight_layout(); fig.savefig(OUT / "fig15_drift_borough.png", dpi=200, bbox_inches="tight"); plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
for ax, svc, col in zip(axes, ["yellow", "fhvhv"], [C["yellow"], C["blue"]]):
    h = pd.read_parquet(P / f"hourly_{svc}.parquet")
    m = h.groupby([h.zone_id, h.pickup_hour.dt.year]).pickups.mean().unstack()
    m = m[(m[2023] > 0) | (m[2024] > 0)]
    x, y = np.log1p(m[2023]), np.log1p(m[2024])
    r = (m[2024] + 0.5) / (m[2023] + 0.5)
    big = m[(m[2023] >= 1) & ((r > 1.5) | (r < 1 / 1.5))]
    drift[f"{svc}_zone_yoy"] = dict(n_zones=int(len(m)), corr_log=float(np.corrcoef(x, y)[0, 1]),
                                    median_ratio=float(r[m[2023] >= 1].median()),
                                    movers_over_50pct=int(len(big)),
                                    top_movers={zones.set_index("zone_id").zone.get(z, z): round(float(r[z]), 2)
                                                for z in r[m[2023] >= 1].sort_values().index[[0, 1, 2, -3, -2, -1]]})
    ax.scatter(x, y, s=10, color=col, alpha=0.7, edgecolor="none")
    ax.scatter(np.log1p(big[2023]), np.log1p(big[2024]), s=26, facecolor="none", edgecolor=C["red"], lw=1,
               label="changed by more than 50% (zones with at least 1 pickup/h)")
    lo, hi = 0, max(x.max(), y.max()) * 1.03
    ax.plot([lo, hi], [lo, hi], color=C["grey"], lw=1, ls="--")
    ax.set_xlabel("log(1 + mean hourly pickups), 2023"); ax.set_ylabel("2024")
    ax.set_title({"yellow": "Yellow", "fhvhv": "FHVHV"}[svc] + f": zone means, r = {drift[f'{svc}_zone_yoy']['corr_log']:.3f}")
    ax.legend(loc="upper left", fontsize=8, frameon=False)
fig.tight_layout(); fig.savefig(OUT / "fig16_drift_zones.png", dpi=200, bbox_inches="tight"); plt.close(fig)

# static 2023 profile vs adaptive 8-week mean: monthly mean error in log space (naive baselines, no fitting)
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=False)
for ax, svc in zip(axes, ["yellow", "fhvhv"]):
    f = pd.read_parquet(FEAT / f"feat_{svc}.parquet", columns=["ts", "zone_id", "y", "hour", "dow", "same_hour_8wk_mean",
                                                                "is_data_gap", "is_dst_anomaly"])
    f = f[(f.is_data_gap == 0) & (f.is_dst_anomaly == 0) & ~f.zone_id.isin([2, 103, 104, 105, 110, 199])]
    prof = f[f.ts.dt.year == 2023].groupby(["zone_id", "dow", "hour"]).y.mean().rename("static")
    f = f.join(prof, on=["zone_id", "dow", "hour"])
    f["mon"] = f.ts.dt.to_period("M").dt.to_timestamp()
    e = f.assign(e_static=f.y - f.static, e_roll=f.y - f.same_hour_8wk_mean).groupby("mon")[["e_static", "e_roll"]].mean()
    drift[f"{svc}_bias"] = {"static_2024_mean": float(e.loc["2024", "e_static"].mean()),
                            "roll_2024_mean": float(e.loc["2024", "e_roll"].mean()),
                            "static_2024_max_abs": float(e.loc["2024", "e_static"].abs().max()),
                            "roll_2024_max_abs": float(e.loc["2024", "e_roll"].abs().max())}
    ax.plot(e.index, e.e_static, color=C["orange"], lw=2, marker="o", ms=4, label="fixed 2023 hour-of-week profile")
    ax.plot(e.index, e.e_roll, color=C["blue"], lw=2, marker="o", ms=4, label="trailing 8-week same-hour mean")
    ax.axhline(0, color=C["ink"], lw=0.8); ax.axvspan(pd.Timestamp("2024-01-01"), e.index.max() + pd.Timedelta(days=20),
                                                       color="#f3f3f3", zorder=0, lw=0)
    ax.text(pd.Timestamp("2024-01-10"), ax.get_ylim()[1] * 0.92 if ax.get_ylim()[1] > 0 else 0, "2024 (test year)", fontsize=8, color="#666")
    ax.set_ylabel("mean(y - baseline), log units"); ax.set_title({"yellow": "Yellow", "fhvhv": "FHVHV"}[svc] + ": bias of two seasonal baselines")
    ax.tick_params(axis="x", labelrotation=30)
h_, l_ = axes[0].get_legend_handles_labels()
fig.legend(h_, l_, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.06))
fig.tight_layout(); fig.savefig(OUT / "fig17_drift_baseline_bias.png", dpi=200, bbox_inches="tight"); plt.close(fig)

# feature distribution shift: PSI on 2023 deciles
skip = {"ts", "zone_id", "borough", "pickups", "y", "is_data_gap", "is_dst_anomaly", "imputed", "weather_type", "month"}
fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
for ax, svc, col in zip(axes, ["yellow", "fhvhv"], [C["yellow"], C["blue"]]):
    f = pd.read_parquet(FEAT / f"feat_{svc}.parquet")
    f = f[(f.is_data_gap == 0) & (f.is_dst_anomaly == 0)]
    a, b = f[f.ts.dt.year == 2023], f[f.ts.dt.year == 2024]
    psi = {}
    for c in f.columns:
        if c in skip or not np.issubdtype(f[c].dtype, np.number) or f[c].nunique() < 3:
            continue
        qa = np.unique(np.nanquantile(a[c], np.linspace(0, 1, 11)))
        if len(qa) < 3: continue
        edges = np.r_[-np.inf, qa[1:-1], np.inf]
        pa = np.histogram(a[c].dropna(), edges)[0] / a[c].notna().sum()
        pb = np.histogram(b[c].dropna(), edges)[0] / b[c].notna().sum()
        pa, pb = np.clip(pa, 1e-4, None), np.clip(pb, 1e-4, None)
        psi[c] = float(np.sum((pb - pa) * np.log(pb / pa)))
    s = pd.Series(psi).sort_values(ascending=False)
    drift[f"{svc}_psi"] = s.round(4).to_dict()
    top = s.head(12)[::-1]
    ax.barh(top.index, top.values, color=col, height=0.6, zorder=3); ax.grid(axis="y", visible=False)
    ax.axvline(0.1, color=C["grey"], ls="--", lw=1); ax.axvline(0.25, color=C["red"], ls="--", lw=1)
    ax.text(0.1, -0.9, " 0.1 moderate", fontsize=8, color="#666"); ax.text(0.25, -0.9, " 0.25 large", fontsize=8, color=C["red"])
    ax.set_xlabel("population stability index, 2024 vs 2023 deciles")
    ax.set_title({"yellow": "Yellow", "fhvhv": "FHVHV"}[svc] + ": most-shifted features")
    ax.set_xlim(0, max(0.3, top.max() * 1.15))
fig.tight_layout(); fig.savefig(OUT / "fig18_drift_psi.png", dpi=200, bbox_inches="tight"); plt.close(fig)

stats["drift"] = drift
json.dump(stats, open(OUT / "dq_drift_stats.json", "w"), indent=1, default=str)
print(json.dumps(drift, indent=1, default=str)[:6000])
