"""Yellow vs FHVHV demand correlation on the full eligible 2023 data.

Eligible hours: 2023, not a yellow recording gap, not a DST artefact hour.
Zones: 263 minus the six empty zones (EMPTY_ZONES).
Series: log1p(pickups) per zone-hour (fall-back hours would be halved, but they are excluded anyway).

* Raw: Pearson correlation of the series as observed.
* Deseasonalized: subtract the 2023 zone x hour-of-week mean of log1p(pickups) from each service.
* Lagged cross-correlation on the deseasonalized series:
  r(k) = corr(yellow_dev[t], fhvhv_dev[t - k]); k > 0 means FHVHV leads yellow by k hours.

Reported at three levels: city (hourly totals, log), zone-level pooled (all zone-hours), and
per-zone (median / IQR / pickup-weighted mean of the 257 per-zone correlations).
Output: results/cross_service_paired/correlations_*.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from nyc_flux.cv import EMPTY_ZONES  # noqa: E402
from nyc_flux.features import DST_HOURS, gap_mask, load_panel  # noqa: E402

OUT = ROOT / "results" / "cross_service_paired"
OUT.mkdir(parents=True, exist_ok=True)
LAGS = range(-24, 25)


def wide(service):
    p = load_panel(service)
    w = p.pivot(index="pickup_hour", columns="zone_id", values="pickups").astype("float64")
    return w.loc["2023-01-01":"2023-12-31 23:00"]


def corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    a, b = a[m], b[m]
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / np.sqrt((a @ a) * (b @ b)))


def main():
    yw, fw = wide("yellow"), wide("fhvhv")
    hours = yw.index
    assert (fw.index == hours).all()
    zones = [z for z in yw.columns if z not in EMPTY_ZONES]
    yw, fw = yw[zones], fw[zones]
    bad = gap_mask("yellow", hours) | gap_mask("fhvhv", hours) | hours.isin(pd.to_datetime(DST_HOURS))
    ok = ~bad
    print(f"hours 2023: {len(hours)}, eligible {ok.sum()}, zones {len(zones)}")

    ly, lf = np.log1p(yw), np.log1p(fw)
    how = hours.dayofweek * 24 + hours.hour

    def deseason(L):
        Lm = L.where(np.broadcast_to(ok[:, None], L.shape))
        return L - Lm.groupby(how).transform("mean")

    dy, df_ = deseason(ly), deseason(lf)
    # city level: log of hourly totals
    cy, cf = np.log(yw.sum(axis=1)), np.log(fw.sum(axis=1))
    my = cy[ok].groupby(how[ok]).mean(); mf = cf[ok].groupby(how[ok]).mean()
    cy_d = cy - my.reindex(how).to_numpy(); cf_d = cf - mf.reindex(how).to_numpy()

    Y, F, DY, DF = (x.to_numpy(copy=True) for x in (ly, lf, dy, df_))
    Y[~ok], F[~ok], DY[~ok], DF[~ok] = np.nan, np.nan, np.nan, np.nan
    vol = (yw[ok].mean() + fw[ok].mean()).to_numpy()

    def per_zone(A, B):
        return np.array([corr(A[:, j], B[:, j]) for j in range(A.shape[1])])

    rows = []
    for name, (A, B, ca, cb) in {"raw": (Y, F, cy.to_numpy(), cf.to_numpy()),
                                 "deseasonalized": (DY, DF, cy_d.to_numpy(), cf_d.to_numpy())}.items():
        ca, cb = ca.copy(), cb.copy(); ca[~ok] = np.nan; cb[~ok] = np.nan
        pz = per_zone(A, B)
        pz_ok = np.isfinite(pz)
        rows.append({"series": name, "city_total": corr(ca, cb), "zone_pooled": corr(A.ravel(), B.ravel()),
                     "per_zone_median": float(np.nanmedian(pz)), "per_zone_q25": float(np.nanquantile(pz, .25)),
                     "per_zone_q75": float(np.nanquantile(pz, .75)),
                     "per_zone_weighted_mean": float(np.average(pz[pz_ok], weights=vol[pz_ok])),
                     "n_zones": int(pz_ok.sum()), "n_hours": int(ok.sum())})
        pd.DataFrame({"zone_id": zones, "corr": pz, "mean_pickups_yellow_plus_fhvhv": vol}).to_csv(
            OUT / f"correlations_per_zone_{name}.csv", index=False)
    summ = pd.DataFrame(rows)
    summ.to_csv(OUT / "correlations_summary.csv", index=False)
    print(summ.round(4).to_string(index=False))

    # lagged cross-correlation on deseasonalized series
    lag_rows = []
    cyd, cfd = cy_d.to_numpy().copy(), cf_d.to_numpy().copy(); cyd[~ok] = np.nan; cfd[~ok] = np.nan
    for k in LAGS:
        # B shifted: fhvhv at t-k aligned with yellow at t
        if k >= 0:
            a, b = DY[k:], DF[:len(DF) - k]; ca, cb = cyd[k:], cfd[:len(cfd) - k]
        else:
            a, b = DY[:k], DF[-k:]; ca, cb = cyd[:k], cfd[-k:]
        pz = per_zone(a, b)
        lag_rows.append({"lag_k_fhvhv_leads": k, "city_total": corr(ca, cb),
                         "zone_pooled": corr(a.ravel(), b.ravel()),
                         "per_zone_median": float(np.nanmedian(pz)),
                         "per_zone_weighted_mean": float(np.average(pz[np.isfinite(pz)], weights=vol[np.isfinite(pz)]))})
    lag = pd.DataFrame(lag_rows)
    lag.to_csv(OUT / "correlations_lagged_deseasonalized.csv", index=False)
    print(lag[lag.lag_k_fhvhv_leads.isin([-24, -3, -2, -1, 0, 1, 2, 3, 24])].round(4).to_string(index=False))
    for c in ["city_total", "zone_pooled", "per_zone_median"]:
        i = lag[c].idxmax()
        print(f"peak {c}: k={lag.loc[i, 'lag_k_fhvhv_leads']} r={lag.loc[i, c]:.4f}")


if __name__ == "__main__":
    main()
