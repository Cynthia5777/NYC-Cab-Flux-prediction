"""EDA figures for the feature-engineering section (English).

Usage: python eda_en.py <repo root> <dir with feat_yellow.parquet / feat_fhvhv.parquet> <out dir>

All analyses use the training window 2023-01-08 .. 2023-11-30 only, except Fig. 3,
which compares aggregate 2023 and 2024 levels to flag drift risk for the 2024 test.
The six empty zones, the yellow September recording gap and DST hours are excluded.
"""
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import Patch

REPO, FEAT, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#999999", "axes.labelcolor": "#191919", "xtick.color": "#666666",
    "ytick.color": "#666666", "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8,
    "axes.axisbelow": True, "font.size": 10.5, "axes.titlesize": 11.5, "axes.titleweight": "bold",
    "lines.linewidth": 2, "legend.frameon": False,
})
BLUE, ORANGE, AQUA, YEL, MAG, GREEN, VIOLET, RED = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
GRAY, INK = "#9c9c9c", "#191919"
SVC = {"yellow": ("Yellow taxi", BLUE), "fhvhv": ("FHVHV (Uber/Lyft)", ORANGE)}
EMPTY = {2, 103, 104, 105, 110, 199}
T0, T1 = pd.Timestamp("2023-01-08"), pd.Timestamp("2023-12-01")
BOR = ["Manhattan", "Brooklyn", "Queens", "Bronx", "Staten Island", "EWR"]

zones = pd.read_csv(REPO / "data/processed/zones.csv").set_index("zone_id")
nbrs = pd.read_csv(REPO / "data/processed/zone_neighbors.csv")
stats = {}


def title(fig, text):
    if os.environ.get("NO_FIG_NUMBERS"):  # the LaTeX report numbers figures itself
        text = re.sub(r"^Fig\. \w+\s+", "", text)
        text = re.sub(r"\s*\(part \d+\)", "", text)
        text = text[0].upper() + text[1:]
    fig.suptitle(text, x=0.01, y=1.04, ha="left", fontsize=13, fontweight="bold")


def save(fig, name):
    fig.savefig(OUT / name)
    plt.close(fig)


def load(s):
    d = pd.read_parquet(FEAT / f"feat_{s}.parquet")
    d = d[(d.ts >= T0) & (d.ts < T1) & ~d.zone_id.isin(EMPTY) & d.y.notna() & ~d.is_dst_anomaly]
    # seasonal residual: demand vs its usual level for this zone & hour of week (log scale ~ % deviation).
    # log1p(mean) > mean(log1p) (Jensen), so centre per zone.
    d["res"] = d.y - d.same_hour_8wk_mean
    d["res"] = d.res - d.groupby("zone_id").res.transform("mean")
    return d.reset_index(drop=True)


D = {s: load(s) for s in SVC}
busy = {s: D[s][D[s].ts < "2023-07-01"].groupby("zone_id").pickups.mean().pipe(lambda m: m[m >= 1].index)
        for s in SVC}
city = {s: D[s].groupby("ts").agg(p=("pickups", "sum"), hour=("hour", "first"), dow=("dow", "first"),
                                  fed=("holiday_federal", "max"), part=("holiday_partial_closure", "max"),
                                  eve=("holiday_eve_period", "max"), n=("zone_id", "size"))
        for s in SVC}
for s in SVC:
    city[s] = city[s][city[s].n == city[s].n.max()]       # complete hours only

# ---------------------------------------------------------------------------------------------
# Fig 1  target distribution
# ---------------------------------------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
for s, (lab, c) in SVC.items():
    p = D[s].pickups
    stats[f"zero_share_{s}"] = float((p == 0).mean())
    stats[f"skew_raw_{s}"] = float(p.skew()); stats[f"skew_log_{s}"] = float(np.log1p(p).skew())
    ax[0].hist(p.clip(upper=300), bins=np.arange(0, 302, 4), color=c, alpha=.55,
               label=f"{lab} ({(p == 0).mean():.0%} zeros)")
    ax[1].hist(np.log1p(p), bins=np.linspace(0, 7, 57), color=c, alpha=.55, label=lab)
ax[0].set_yscale("log"); ax[0].set_title("Raw pickups per zone-hour (capped at 300)")
ax[0].set_xlabel("pickups"); ax[0].set_ylabel("zone-hours (log scale)"); ax[0].legend()
ax[1].set_title("After log(1 + pickups)"); ax[1].set_xlabel("log(1 + pickups)"); ax[1].set_ylabel("zone-hours")
ax[1].legend()
title(fig, "Fig. 1  Target: raw counts are extremely right-skewed; log1p puts busy and quiet zones on one scale")
save(fig, "fig01_target_distribution.png")

# ---------------------------------------------------------------------------------------------
# Fig 2  intraday profiles by day type (+ hour-of-week heatmap)
# ---------------------------------------------------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(15, 3.9), gridspec_kw={"width_ratios": [1, 1, 1.15]})
for a, (s, (lab, c)) in zip(ax[:2], SVC.items()):
    cs = city[s][(city[s].fed + city[s].part + city[s].eve) == 0]
    for name, m, col in [("Mon-Fri", cs.dow < 5, BLUE), ("Saturday", cs.dow == 5, AQUA), ("Sunday", cs.dow == 6, VIOLET)]:
        prof = cs[m].groupby("hour").p.mean() / 1000
        a.plot(prof.index, prof.values, color=col, label=name)
    a.set_title(lab); a.set_xlabel("hour of day"); a.set_ylabel("city-wide pickups per hour (k)")
    a.set_xticks(range(0, 24, 3)); a.legend()
# heatmap: FHVHV share of each hour-of-week relative to that hour's weekly mean
cs = city["yellow"][(city["yellow"].fed + city["yellow"].part + city["yellow"].eve) == 0]
H = cs.groupby(["dow", "hour"]).p.mean().unstack()
H = H / H.mean(axis=0)            # ratio to the same hour averaged over the week
im = ax[2].imshow(H.values * 100, aspect="auto", cmap="RdBu_r", vmin=40, vmax=160)
ax[2].set_yticks(range(7), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]); ax[2].set_xticks(range(0, 24, 3))
ax[2].set_xlabel("hour of day"); ax[2].grid(False)
ax[2].set_title("Yellow: hour-of-week level, % of that hour's weekly mean")
fig.colorbar(im, ax=ax[2], shrink=.85, label="%")
title(fig, "Fig. 2  Daily shape depends on the day of week (weekday commute peaks vs weekend nights) "
           "-> hour x day interaction")
save(fig, "fig02_hour_dow.png")
stats["hour_dow_ratio_range_yellow"] = [float(H.min().min()), float(H.max().max())]

# ---------------------------------------------------------------------------------------------
# Fig 3  weekly / monthly variation and 2023 vs 2024 level  (aggregate only)
# ---------------------------------------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(13, 3.9), gridspec_kw={"width_ratios": [1.7, 1]})
yoy = {}
for s, (lab, c) in SVC.items():
    p = pd.read_parquet(REPO / f"data/processed/hourly_{s}.parquet", columns=["pickup_hour", "zone_id", "pickups"])
    p = p[~p.zone_id.isin(EMPTY)]
    daily = p.groupby(p.pickup_hour.dt.floor("D")).pickups.sum()
    if s == "yellow":   # drop the September 2023 recording gap days
        daily = daily.drop(pd.date_range("2023-09-21", "2023-09-24"), errors="ignore")
    wk = daily.resample("W-SUN").mean()
    wk = wk.iloc[1:-1]
    ax[0].plot(wk.index, wk / wk[wk.index < "2024-01-01"].mean() * 100, color=c, lw=1.6, label=lab)
    m = daily.groupby([daily.index.year, daily.index.month]).mean().unstack(0)
    yoy[s] = (m[2024] / m[2023] - 1) * 100
    stats[f"yoy_annual_{s}"] = float((daily[daily.index.year == 2024].mean() / daily[daily.index.year == 2023].mean() - 1) * 100)
ax[0].axvline(pd.Timestamp("2024-01-01"), color=GRAY, ls="--", lw=1)
ax[0].text(pd.Timestamp("2024-01-08"), 134, "2024 = test year ->", color="#666666", fontsize=9)
ax[0].xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
ax[0].xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
ax[0].set_ylabel("avg daily pickups by week (2023 mean = 100)"); ax[0].set_title("Weekly level, 2023-2024"); ax[0].legend()
x = np.arange(1, 13)
for i, (s, (lab, c)) in enumerate(SVC.items()):
    ax[1].bar(x + (i - .5) * .38, yoy[s].values, .34, color=c, label=f"{lab} (year {stats[f'yoy_annual_{s}']:+.1f}%)")
ax[1].axhline(0, color="#666666", lw=.8)
ax[1].set_xticks(x, ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"])
ax[1].set_ylabel("2024 vs 2023, % change"); ax[1].set_title("Year-over-year change by month"); ax[1].legend(fontsize=9)
title(fig, "Fig. 3  Seasonality is mild, but 2024 runs above 2023 -> expanding-window training, drift risk in the 2024 test")
save(fig, "fig03_weekly_monthly_yoy.png")
stats["yoy_month_yellow"] = yoy["yellow"].round(1).tolist(); stats["yoy_month_fhvhv"] = yoy["fhvhv"].round(1).tolist()

# ---------------------------------------------------------------------------------------------
# Fig 4  autocorrelation
# ---------------------------------------------------------------------------------------------
def acf_panel(s, max_lag=200):
    d = D[s][D[s].zone_id.isin(busy[s])]
    w = d.pivot(index="ts", columns="zone_id", values="y").asfreq("h")
    how = w.index.dayofweek * 24 + w.index.hour
    anom = w - w.groupby(how).transform("mean")
    out = {}
    for name, x in [("raw", w), ("anom", anom)]:
        x = (x - x.mean()) / x.std()
        out[name] = np.array([(x * x.shift(k)).mean().mean() for k in range(1, max_lag + 1)])
    return out


fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
lags = np.arange(1, 201)
for s, (lab, c) in SVC.items():
    a = acf_panel(s)
    stats[f"acf_raw_{s}"] = {k: round(float(a["raw"][k - 1]), 2) for k in (1, 2, 3, 6, 24, 168)}
    stats[f"acf_anom_{s}"] = {k: round(float(a["anom"][k - 1]), 2) for k in (1, 2, 3, 6, 12, 24)}
    ax[0].plot(lags, a["raw"], color=c, label=lab)
    ax[1].plot(lags[:48], a["anom"][:48], color=c, label=lab, marker="o", ms=3)
for k in (24, 168):
    ax[0].axvline(k, color=GRAY, lw=1, ls="--"); ax[0].text(k + 2, 0.95, f"{k} h", color="#666666", fontsize=9)
ax[0].set_title("ACF of log(1 + pickups)"); ax[0].set_xlabel("lag (hours)"); ax[0].set_ylabel("autocorrelation")
ax[0].set_ylim(-0.65, 1.05); ax[0].legend(loc="lower left", ncol=2)
ax[1].axvspan(0.5, 3.5, color=BLUE, alpha=.08); ax[1].text(1, 0.03, "3-hour window", color=BLUE, fontsize=9)
ax[1].set_title("ACF after removing each zone's hour-of-week mean"); ax[1].set_xlabel("lag (hours)")
ax[1].set_ylabel("autocorrelation"); ax[1].legend()
title(fig, "Fig. 4  Short memory (1-3 h) plus daily and weekly cycles -> lags 1/2/3/24/168 and a 3-hour window "
           "(busy zones)")
save(fig, "fig04_acf.png")

# ---------------------------------------------------------------------------------------------
# Fig 5  holidays
# ---------------------------------------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
for a, (s, (lab, c)) in zip(ax, SVC.items()):
    wd = city[s][city[s].dow < 5]
    normal = wd[(wd.fed == 0) & (wd.part == 0) & (wd.eve == 0)]
    base = normal.groupby(["dow", "hour"]).p.mean()
    wd = wd.assign(ratio=wd.p.values / base.reindex(pd.MultiIndex.from_arrays([wd.dow, wd.hour])).values)
    for name, m, col in [("Normal weekday", (wd.fed == 0) & (wd.part == 0) & (wd.eve == 0), GRAY),
                         ("Partial closure", wd.part == 1, AQUA), ("Federal holiday", wd.fed == 1, RED),
                         ("Holiday-eve period", wd.eve == 1, YEL)]:
        r = wd[m].groupby("hour").ratio.mean() * 100
        a.plot(r.index, r.values, color=col, label=f"{name} ({m.sum() // 24} days)",
               ls="--" if name == "Normal weekday" else "-")
        stats[f"hol_{s}_{name}_7to9"] = float(wd[m & wd.hour.between(7, 9)].ratio.mean())
    a.set_title(lab); a.set_xlabel("hour of day"); a.set_xticks(range(0, 24, 3))
    a.set_ylabel("% of a normal weekday, same hour"); a.legend(fontsize=9)
title(fig, "Fig. 5  Holiday types hit the morning peak very differently -> three holiday flags (weekdays only)")
save(fig, "fig05_holidays.png")

# Fig 5b  special events (optional feature group)
EV = ["event_un_general_assembly", "event_gridlock_alert_day", "event_large_public"]
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
for a, (s, (lab, c)) in zip(ax, SVC.items()):
    e = D[s].groupby("ts")[EV].max()
    cs = city[s].join(e)
    base_m = (cs.fed + cs.part + cs.eve + cs[EV].sum(axis=1)) == 0
    base = cs[base_m].groupby(["dow", "hour"]).p.mean()
    cs = cs.assign(ratio=cs.p.values / base.reindex(pd.MultiIndex.from_arrays([cs.dow, cs.hour])).values)
    for col_name, name, col in [("event_un_general_assembly", "UN General Assembly week", VIOLET),
                                ("event_gridlock_alert_day", "Gridlock alert days", RED),
                                ("event_large_public", "Large public events", AQUA)]:
        m = (cs[col_name] == 1) & (cs.fed + cs.part + cs.eve == 0)
        r = cs[m].groupby("hour").ratio.mean() * 100
        a.plot(r.index, r.values, color=col, label=f"{name} ({m.sum() // 24} days)")
        stats[f"event_{s}_{col_name}"] = float(cs[m].ratio.mean())
    a.axhline(100, color=GRAY, ls="--", lw=1)
    a.set_title(lab); a.set_xlabel("hour of day"); a.set_xticks(range(0, 24, 3))
    a.set_ylabel("% of a normal day, same weekday and hour"); a.legend(fontsize=9)
title(fig, "Fig. 5b  Special events move city-wide demand by only a few % -> kept as an optional group, "
           "not in the default features")
save(fig, "fig05b_special_events.png")

# ---------------------------------------------------------------------------------------------
# Fig 6  spatial map (zone centroids; polygon file not available offline)
# ---------------------------------------------------------------------------------------------
import geopandas as gpd
shp = gpd.read_file(sys.argv[4]).dissolve(by="LocationID", as_index=False)
shp = shp[shp.borough != "EWR"]
fig, ax = plt.subplots(1, 2, figsize=(12, 5.4))
fig.subplots_adjust(top=0.97, wspace=0.02)
for a, (s, (lab, c)) in zip(ax, SVC.items()):
    mz = D[s].groupby("zone_id").pickups.mean()
    g = shp.assign(m=shp.LocationID.map(mz))
    g["mc"] = g.m.clip(lower=0.01)
    g[g.m.isna()].plot(ax=a, color="#e6e6e6", edgecolor="#ffffff", linewidth=.3)
    g[g.m.notna()].plot(ax=a, column="mc", cmap="Blues", norm=LogNorm(0.01, 1000),
                        edgecolor="#ffffff", linewidth=.3)
    a.set_title(lab); a.set_axis_off()
sm = plt.cm.ScalarMappable(cmap="Blues", norm=LogNorm(0.01, 1000))
fig.colorbar(sm, ax=ax, shrink=.7, label="mean pickups per hour, Jan-Nov 2023 (log scale)")
title(fig, "Fig. 6  Where demand is: yellow is a Manhattan + airports service, FHVHV covers the whole city "
           "(grey = excluded empty zones; EWR not shown)")
save(fig, "fig06_map.png")

# ---------------------------------------------------------------------------------------------
# Fig 7  concentration: Lorenz curve, Gini, borough shares
# ---------------------------------------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(11, 4.1))
for s, (lab, c) in SVC.items():
    z = D[s].groupby("zone_id").pickups.sum().sort_values()
    lx = np.r_[0, np.arange(1, len(z) + 1) / len(z)] * 100
    ly = np.r_[0, z.cumsum() / z.sum()] * 100
    gini = 1 - 2 * np.trapezoid(ly / 100, lx / 100)
    top20 = z.iloc[-20:].sum() / z.sum()
    stats[f"gini_{s}"] = float(gini); stats[f"top20_share_{s}"] = float(top20); stats[f"busy_zones_{s}"] = len(busy[s])
    ax[0].plot(lx, ly, color=c, label=f"{lab}: Gini {gini:.2f}, top-20 zones {top20:.0%}")
ax[0].plot([0, 100], [0, 100], color=GRAY, ls="--", lw=1, label="perfect equality")
ax[0].set_xlabel("% of zones (least to most busy)"); ax[0].set_ylabel("% of pickups")
ax[0].set_title("Lorenz curve over 257 zones"); ax[0].legend(loc="upper left", fontsize=9)
x = np.arange(len(BOR)); w = .38
for i, (s, (lab, c)) in enumerate(SVC.items()):
    b = D[s].groupby(D[s].zone_id.map(zones.borough)).pickups.sum()
    b = (b / b.sum() * 100).reindex(BOR).fillna(0)
    ax[1].bar(x + (i - .5) * w, b.values, w - .04, color=c, label=lab)
    for xi, v in zip(x, b.values):
        ax[1].text(xi + (i - .5) * w, v + 1, f"{v:.0f}", ha="center", fontsize=8.5, color="#666666")
ax[1].set_xticks(x, ["Manh.", "Brooklyn", "Queens", "Bronx", "Staten Is.", "EWR"])
ax[1].set_ylabel("% of the service's pickups"); ax[1].set_title("Share by borough"); ax[1].legend()
title(fig, f"Fig. 7  Yellow demand is concentrated in few zones ({len(busy['yellow'])} 'busy' zones vs "
           f"{len(busy['fhvhv'])} for FHVHV) -> zone + borough features, three evaluation scopes")
save(fig, "fig07_concentration.png")

# ---------------------------------------------------------------------------------------------
# Fig 8  neighbours
# ---------------------------------------------------------------------------------------------
s = "fhvhv"
d = D[s][D[s].zone_id.isin(busy[s])]
w = d.pivot(index="ts", columns="zone_id", values="res").asfreq("h")
w = w - w.rolling(24, min_periods=1, center=True).mean()
C = w.corr().to_numpy()
zid = w.columns.to_numpy()
xy = zones.loc[zid, ["lon", "lat"]].to_numpy()
dist = np.hypot((xy[:, None, 0] - xy[None, :, 0]) * 84.3, (xy[:, None, 1] - xy[None, :, 1]) * 111.0)
iu = np.triu_indices(len(zid), 1)
pairs = pd.DataFrame({"a": zid[iu[0]], "b": zid[iu[1]], "dist": dist[iu], "r": C[iu]})
nb = set(map(tuple, nbrs[["zone_id", "neighbor_id"]].to_numpy()))
pairs["nb"] = [((a, b) in nb) or ((b, a) in nb) for a, b in zip(pairs.a, pairs.b)]
fig, ax = plt.subplots(figsize=(8.5, 4.2))
far = pairs[~pairs.nb].sample(min(15000, (~pairs.nb).sum()), random_state=0)
ax.scatter(far.dist, far.r, s=4, color=GRAY, alpha=.25, lw=0, label="non-neighbour pairs (sample)")
ax.scatter(pairs[pairs.nb].dist, pairs[pairs.nb].r, s=9, color=VIOLET, alpha=.6, lw=0,
           label="neighbour pairs (touching or 5 nearest)")
bins = np.arange(0, 41, 2)
m = pairs.groupby(pd.cut(pairs.dist, bins), observed=False).r.mean()
ax.plot(bins[:-1] + 1, m.values, color=INK, lw=2, label="mean by 2-km distance bin")
stats["nbr_r_mean"] = float(pairs[pairs.nb].r.mean()); stats["far_r_mean"] = float(pairs[~pairs.nb].r.mean())
ax.set_xlim(0, 40); ax.set_xlabel("distance between zone centroids (km)")
ax.set_ylabel("correlation of hourly demand shocks"); ax.legend(loc="upper right", fontsize=9)
ax.set_title(f"neighbour pairs: mean r = {stats['nbr_r_mean']:.2f}; other pairs: {stats['far_r_mean']:.2f}",
             fontsize=10.5, fontweight="normal")
title(fig, "Fig. 8  Nearby zones share demand shocks, decaying with distance -> neighbour features "
           "(FHVHV busy zones, de-seasonalised)")
save(fig, "fig08_neighbors.png")

# ---------------------------------------------------------------------------------------------
# Fig 9  yellow vs FHVHV
# ---------------------------------------------------------------------------------------------
y_, f_ = D["yellow"], D["fhvhv"]
cy = city["yellow"].p.groupby(city["yellow"].index.date).agg(["sum", "count"]); cy = cy[cy["count"] == 24]["sum"]
cf = city["fhvhv"].p.groupby(city["fhvhv"].index.date).agg(["sum", "count"]); cf = cf[cf["count"] == 24]["sum"]
cy, cf = cy.align(cf, join="inner")
both = [z for z in busy["yellow"] if z in set(busy["fhvhv"])]
ry = y_[y_.zone_id.isin(both)].pivot(index="ts", columns="zone_id", values="res")
rf = f_[f_.zone_id.isin(both)].pivot(index="ts", columns="zone_id", values="res")
ry, rf = ry.align(rf, join="inner")
zr = ry.corrwith(rf)
stats["cross_zone_r_median"] = float(zr.median()); stats["cross_daily_r"] = float(np.corrcoef(cy, cf)[0, 1])
stats["scale_ratio"] = float(cf.mean() / cy.mean())
stats["mean_daily_yellow"] = float(cy.mean()); stats["mean_daily_fhvhv"] = float(cf.mean())
fig, ax = plt.subplots(2, 2, figsize=(12, 7.6))
a = ax[0, 0]
a.plot(pd.to_datetime(cy.index), cy / 1000, color=BLUE, lw=1.3, label="Yellow taxi")
a.plot(pd.to_datetime(cf.index), cf / 1000, color=ORANGE, lw=1.3, label="FHVHV")
a.set_yscale("log"); a.set_ylabel("pickups per day (k, log scale)")
a.set_title(f"Scale: FHVHV is {stats['scale_ratio']:.1f}x yellow; daily r = {stats['cross_daily_r']:.2f}")
a.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 3, 5, 7, 9, 11])); a.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
a.legend()
a = ax[0, 1]
for s, (lab, c) in SVC.items():
    cs = city[s][(city[s].dow < 5) & ((city[s].fed + city[s].part + city[s].eve) == 0)]
    prof = cs.groupby("hour").p.mean(); a.plot(prof.index, prof / prof.mean() * 100, color=c, label=f"{lab}, Mon-Fri")
    cs = city[s][city[s].dow >= 5]
    prof = cs.groupby("hour").p.mean(); a.plot(prof.index, prof / prof.mean() * 100, color=c, ls=":", label=f"{lab}, Sat-Sun")
a.set_xticks(range(0, 24, 3)); a.set_xlabel("hour of day"); a.set_ylabel("% of the day's mean hour")
a.set_title("Intraday shape (each normalised to 100)"); a.legend(fontsize=8.5)
a = ax[1, 0]
sy = y_.groupby("zone_id").pickups.sum(); sf = f_.groupby("zone_id").pickups.sum()
sy, sf = (sy / sy.sum() * 100), (sf / sf.sum() * 100)
bcol = {"Manhattan": BLUE, "Brooklyn": AQUA, "Queens": ORANGE, "Bronx": VIOLET, "Staten Island": YEL, "EWR": GRAY}
for b in BOR:
    zz = [z for z in sy.index if zones.loc[z, "borough"] == b]
    a.scatter(sf[zz], sy[zz].clip(lower=1e-4), s=14, color=bcol[b], alpha=.8, lw=0, label=b)
a.plot([1e-4, 10], [1e-4, 10], color=GRAY, ls="--", lw=1)
a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(1e-3, 10); a.set_ylim(1e-4, 10)
a.set_xlabel("zone's share of FHVHV pickups (%)"); a.set_ylabel("zone's share of yellow pickups (%)")
a.set_title("Spatial distribution, one dot per zone"); a.legend(fontsize=8, ncol=2)
a = ax[1, 1]
a.hist(zr, bins=20, color=AQUA)
a.axvline(zr.median(), color=INK, lw=1.2, ls="--")
a.set_title(f"Correlation of de-seasonalised demand, {len(both)} zones busy in both")
a.set_xlabel(f"per-zone r (median {zr.median():.2f})"); a.set_ylabel("zones")
fig.tight_layout()
title(fig, "Fig. 9  Yellow vs FHVHV: different scale, geography and weekly rhythm, but shocks co-move "
           "-> motivates the cross-service question (part 4)")
save(fig, "fig09_yellow_vs_fhvhv.png")

# ---------------------------------------------------------------------------------------------
# Fig 10  weather: type, rain vs dry by hour, temperature
# ---------------------------------------------------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(16, 4))
x = np.arange(5)
for i, (s, (lab, c)) in enumerate(SVC.items()):
    d = D[s][D[s].borough == "Manhattan"] if s == "yellow" else D[s]
    lab2 = lab + " (Manhattan)" if s == "yellow" else lab
    g = d.groupby("weather_type").res.mean().reindex(range(5)) * 100
    ax[0].bar(x + (i - .5) * .38, g.values, .34, color=c, label=lab2)
    stats[f"weather_res_{s}"] = g.round(1).tolist()
    rain = d.precip_mm >= 0.5
    dry = d.precip_mm == 0
    hr = (d[rain].groupby("hour").res.mean() - d[dry].groupby("hour").res.mean()) * 100
    ax[1].plot(hr.index, hr.values, color=c, marker="o", ms=3, label=lab2)
    stats[f"rain_minus_dry_{s}"] = float((d[rain].res.mean() - d[dry].res.mean()) * 100)
    t = d.groupby(pd.cut(d.temp_c, np.arange(-12, 38, 4)), observed=False).res.mean() * 100
    ax[2].plot(np.arange(-10, 36, 4), t.values, color=c, marker="o", ms=4, label=lab2)
for a in ax:
    a.axhline(0, color="#666666", lw=.8)
ax[0].set_xticks(x, ["clear", "cloudy", "drizzle", "rain", "snow"])
ax[0].set_ylabel("demand vs usual (~ %)"); ax[0].set_title("By weather type (previous hour)"); ax[0].legend(fontsize=9)
ax[1].set_xticks(range(0, 24, 3)); ax[1].set_xlabel("hour of day")
ax[1].set_ylabel("rainy minus dry hours (~ % points)"); ax[1].set_title("Rain (>= 0.5 mm) vs dry, by hour")
ax[1].legend(fontsize=9)
ax[2].set_xlabel("temperature (deg C, previous hour)"); ax[2].set_ylabel("demand vs usual (~ %)")
ax[2].set_title("By temperature"); ax[2].legend(fontsize=9)
title(fig, "Fig. 10  Weather: FHVHV demand rises in rain and snow; yellow pickups barely move "
           "-> weather features matter most for FHVHV")
save(fig, "fig10_weather.png")

# ---------------------------------------------------------------------------------------------
# Fig 11  congestion
# ---------------------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8.5, 4))
for s, (lab, c) in SVC.items():
    d = D[s][D[s].zone_id.isin(busy[s])].dropna(subset=["zone_rel_speed"])
    q = pd.qcut(d.zone_rel_speed, 20, duplicates="drop")
    g = d.groupby(q, observed=True).agg(x=("zone_rel_speed", "median"), r=("res", "mean"))
    ax.plot(g.x, g.r * 100, color=c, marker="o", ms=4, label=lab)
    stats[f"cong_top5_{s}"] = float(g.r.iloc[-1] * 100); stats[f"cong_bottom5_{s}"] = float(g.r.iloc[0] * 100)
ax.axhline(0, color="#666666", lw=.8); ax.axvline(0, color="#666666", lw=.8)
ax.set_xlabel("zone_rel_speed (> 0 = slower than usual; median of each 5% bin)")
ax.set_ylabel("demand vs usual (~ %)"); ax.legend()
title(fig, "Fig. 11  Congestion: zone-hours slower than usual are followed by higher-than-usual demand (busy zones)")
save(fig, "fig11_congestion.png")

# ---------------------------------------------------------------------------------------------
# Fig 12  drop-offs conditional on lag_1
# ---------------------------------------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
for a, (s, (lab, c)) in zip(ax, SVC.items()):
    d = D[s][D[s].zone_id.isin(busy[s])].dropna(subset=["lag_1", "drop_lag_1"])
    d = d.assign(lb=pd.cut(d.lag_1, np.arange(0, 7.01, .5)), gap=d.drop_lag_1 - d.lag_1)
    d["q"] = d.groupby("lb", observed=True).gap.transform(lambda v: pd.qcut(v.rank(method="first"), 3, labels=False))
    for q, name, col in [(0, "fewer drop-offs than pickups", GRAY), (1, "middle", YEL), (2, "more drop-offs than pickups", ORANGE)]:
        m = d[d.q == q].groupby("lb", observed=True).y.mean()
        a.plot([iv.mid for iv in m.index], m.values, color=col, marker="o", ms=3, label=name)
    a.set_title(lab); a.set_xlabel("previous hour: log(1 + pickups)"); a.set_ylabel("mean y this hour")
    a.legend(title="within each lag_1 bin, split by last hour's drop-offs", fontsize=8.5, title_fontsize=8.5)
title(fig, "Fig. 12  Recent drop-offs: at equal past pickups, more drop-offs -> slightly more pickups, "
           "mainly in quiet zones; small extra signal")
save(fig, "fig12_dropoffs.png")

# ---------------------------------------------------------------------------------------------
# Fig 13  low-demand distribution (for the optimisation threshold d_z < 0.5 -> 0)
# ---------------------------------------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
for s, (lab, c) in SVC.items():
    full = pd.read_parquet(FEAT / f"feat_{s}.parquet", columns=["ts", "zone_id", "pickups", "same_hour_8wk_mean", "y"])
    full = full[(full.ts >= T0) & (full.ts < T1) & full.y.notna()]
    zm = full.groupby("zone_id").pickups.mean()
    ax[0].hist(np.log10(zm.clip(lower=1e-3)), bins=np.linspace(-3, 3, 37), color=c, alpha=.55,
               label=f"{lab}: {(zm < 0.5).sum()} of 263 zones below 0.5")
    stats[f"zones_below_0.5_{s}"] = int((zm < 0.5).sum())
    d_hat = np.expm1(full.same_hour_8wk_mean)          # simple forecast proxy for d_z
    th = np.array([0.1, 0.25, 0.5, 0.75, 1, 1.5, 2])
    share_rows = [(d_hat < t).mean() * 100 for t in th]
    share_lost = [full.pickups[d_hat < t].sum() / full.pickups.sum() * 100 for t in th]
    ax[1].plot(th, share_rows, color=c, marker="o", ms=4, label=f"{lab}: % of zone-hours set to 0")
    ax[1].plot(th, share_lost, color=c, marker="s", ms=4, ls="--", label=f"{lab}: % of real pickups in them")
    stats[f"thr0.5_rows_{s}"] = float(share_rows[2]); stats[f"thr0.5_lost_{s}"] = float(share_lost[2])
ax[0].axvline(np.log10(0.5), color=INK, ls="--", lw=1); ax[0].text(np.log10(0.5) + .05, 1, "0.5 per hour", fontsize=9)
ax[0].set_xticks([-3, -2, -1, 0, 1, 2, 3], ["0.001", "0.01", "0.1", "1", "10", "100", "1000"])
ax[0].set_xlabel("zone's mean pickups per hour (log scale)"); ax[0].set_ylabel("zones")
ax[0].set_title("Distribution of zone demand levels"); ax[0].legend(fontsize=8.5, loc="upper left", bbox_to_anchor=(0, 1.0))
ax[1].axvline(0.5, color=INK, ls="--", lw=1)
ax[1].set_xlabel("threshold t: forecast d_z < t is set to 0"); ax[1].set_ylabel("%")
ax[1].set_title("Threshold sensitivity (d_z proxy = 8-week same-hour mean)"); ax[1].legend(fontsize=8)
title(fig, "Fig. 13  Low demand: many yellow zone-hours are near zero; a 0.5 cut-off removes many cells "
           "but little real demand")
save(fig, "fig13_low_demand.png")

# ---------------------------------------------------------------------------------------------
# Fig 14  feature-target correlation overview
# ---------------------------------------------------------------------------------------------
GROUPS = {
    "lags": (["lag_1", "lag_2", "lag_3", "lag_24", "lag_168"], BLUE),
    "rolling": (["roll_mean_3", "roll_mean_24", "trend_3_24", "anom_3h", "same_hour_8wk_mean"], AQUA),
    "neighbours": (["nbr_lag_1", "nbr_wlag_1", "nbr_roll_mean_3"], VIOLET),
    "drop-offs": (["drop_lag_1", "drop_sum_3"], ORANGE),
    "congestion": (["zone_rel_speed"], RED),
    "weather": (["temp_c", "precip_mm", "precip_3h_mm", "wind_kmh", "humidity"], YEL),
}
rows = []
for s in SVC:
    d = D[s].sample(1_500_000, random_state=0)
    for g, (cols, col) in GROUPS.items():
        for f in cols:
            rows.append((s, g, f, col, d[f].corr(d.y), d[f].corr(d.res)))
cor = pd.DataFrame(rows, columns=["service", "group", "feature", "color", "r_with_y", "r_with_seasonal_residual"])
cor.drop(columns="color").to_csv(OUT / "feature_correlations.csv", index=False)
feats = [f for g in GROUPS for f in GROUPS[g][0]][::-1]
yy = np.arange(len(feats))
fig, ax = plt.subplots(1, 2, figsize=(11, 6.2), sharey=True)
for a, col_name, t in [(ax[0], "r_with_y", "Correlation with the target y"),
                       (ax[1], "r_with_seasonal_residual", "Correlation with y minus its usual level")]:
    for i, s in enumerate(SVC):
        v = cor[cor.service == s].set_index("feature").reindex(feats)
        a.barh(yy + (i - .5) * .38, v[col_name], .34, color=v.color, alpha=1 if s == "yellow" else .45)
    a.axvline(0, color="#666666", lw=.8); a.set_title(t); a.set_xlabel("Pearson r")
ax[0].set_yticks(yy, feats)
ax[0].legend(handles=[Patch(color="#555555", label="Yellow (lower bar, solid)"),
                      Patch(color="#555555", alpha=.45, label="FHVHV (upper bar, light)")], loc="lower right", fontsize=9)
title(fig, "Fig. 14  Levels are highly redundant (r > 0.9); after removing the usual level, "
           "anom_3h and zone_rel_speed carry the most new information")
save(fig, "fig14_feature_correlations.png")

json.dump(stats, open(OUT / "eda_stats.json", "w"), indent=1, default=float)
print(json.dumps(stats, indent=1, default=float))
