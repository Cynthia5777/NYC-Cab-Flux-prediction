"""Feature engineering for next-hour pickup forecasting.

Row convention
--------------
Every row of the feature table is one (zone, target hour ``ts``) pair.

* The target is ``y = log1p(pickups during [ts, ts + 1h))``.
* The forecast is issued at time ``ts`` (the start of the target hour), so every
  feature may only use trip records from hours strictly before ``ts``. The one
  exception is the calendar block (hour of day, holiday flags, ...), which is
  deterministic and known in advance.

So ``lag_1`` is the pickup count of hour ``ts - 1h`` (the last fully observed
hour), ``lag_24`` is the same hour yesterday and ``lag_168`` the same hour last
week. All count-like features are stored on the ``log1p`` scale so that they
live on the same scale as the target; tree models are invariant to this
monotone transform, and linear models fit much better with it.

Leakage guards built into the definitions
-----------------------------------------
* Congestion is measured on trips that have already *ended*: the target is
  aggregated by pickup time, but ``zone_rel_speed`` uses trips whose drop-off
  falls in ``[ts-1h, ts)`` (``dropoff_speed_hourly.parquet``), all fully known
  at ``ts``. Trips still on the road at ``ts`` are missing, which biases speed
  slightly upward in heavy traffic; the same-hour baseline is a normalization, not proof that this selection bias
  disappears. Known source gaps are repaired before pooling and flagged.
* Drop-offs are counted by drop-off time, so the drop-off count of hour ``ts-1``
  is complete at ``ts``.
* Weather is taken from archived reanalysis at hour ``ts-1``; historical
  publication availability is not verified. In
  Open-Meteo, precipitation at time ``T`` is the total of the hour ending at ``T``.
  Each zone uses its own borough's series (``weather_hourly_borough.csv``: one
  point per borough plus EWR), so local rain differs across the city.
  ``weather_type`` groups the WMO ``weather_code`` of hour ``ts-1`` into
  clear / cloudy / drizzle / rain / snow (ids in :data:`WEATHER_TYPES`); it is
  categorical, so linear models one-hot encode it (see :data:`CATEGORICAL`).

Known data gaps
---------------
The TLC yellow-taxi records for 2023-09-21 13:00 .. 2023-09-24 23:00 are
almost empty (about 95% of trips missing for both vendors while FHVHV is
normal): a suspected recording gap, not an officially confirmed cause. For hours listed in :data:`DATA_GAPS`

* the target is NaN, so they are excluded from training and evaluation
  (``is_data_gap`` flags them);
* every *feature* that reads a gap hour sees the value of the same hour one
  week earlier instead (chained further back if that hour is also a gap).
  This seasonal fill is identical for all models, keeps the feature table free
  of artificial NaN, and ``imputed`` = 1 marks rows whose lag / rolling /
  neighbour / drop-off / congestion / cross features read a filled hour, so
  their effect can be checked.

DST artefacts (all services)
----------------------------
Timestamps are naive local time, so the panel has two artefacts per year,
fixed at panel level before any feature is computed:

* Spring-forward hours (:data:`DST_SPRING_HOURS`) do not exist (0 trips). They
  are treated exactly like a data gap: never a target, seasonally filled for
  features, counted in ``imputed``.
* Fall-back hours (:data:`DST_FALL_HOURS`) contain two clock hours of trips.
  Pickups and drop-offs are halved (average durations/distances are left as
  is) so that the doubled count does not leak into ``lag_24`` / ``lag_168`` /
  rolling features of later rows; the hour itself is still excluded as a target.

Both kinds are flagged ``is_dst_anomaly`` and excluded from training and
scoring by :func:`nyc_flux.cv.evaluate`.

Statistics that are *estimated* from data (scalers, imputers, one-hot levels)
are deliberately not computed here: they belong in a model pipeline that is fit
on each training fold only (see :func:`make_preprocessor`).
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from .calendar_events import EVENT_COLUMNS, HOLIDAY_COLUMNS, SPECIAL_EVENT_COLUMNS, event_flags

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"
CACHE_DIR = Path(__file__).resolve().parents[1] / "data" / "features"

SERVICES = ("yellow", "green", "fhvhv", "fhv")
# Default "other service" used for the cross-service feature block.
DEFAULT_CROSS = {"yellow": "fhvhv", "fhvhv": "yellow", "green": "fhvhv", "fhv": "fhvhv"}

# Recording gaps in the raw TLC data: [start, end) in local time, per service.
DATA_GAPS: dict[str, list[tuple[str, str]]] = {
    "yellow": [("2023-09-21 13:00", "2023-09-25 00:00")],
}

# Naive-local-time DST artefacts: spring-forward hour (0 trips) and fall-back hour (doubled).
DST_SPRING_HOURS = ["2023-03-12 02:00", "2024-03-10 02:00"]  # non-existent hour, 0 trips
DST_FALL_HOURS = ["2023-11-05 01:00", "2024-11-03 01:00"]    # two clock hours merged into one
DST_HOURS = DST_SPRING_HOURS + DST_FALL_HOURS

LAGS = (1, 2, 3, 24, 168)
SHORT_WINDOW = 3      # hours: short-term level (reacts within a few hours)
DAY_WINDOW = 24       # hours: full daily cycle, removes intra-day seasonality
N_WEEKS_SAME_HOUR = 8  # weeks averaged for the "same hour of week" level (8 beat 2 and 4 in CV)
N_WEEKS_ANOM_BASE = 4  # weeks in the median baseline of anom_3h
CONGESTION_SERVICES = ("yellow", "fhvhv")  # trips pooled for road speed
CONGESTION_BASE_WEEKS = 6  # weeks in the same-hour-of-week speed baseline (median)
CONGESTION_SHRINK_K = 20.0  # pseudo-trips pulling a sparse zone's speed toward its borough

FEATURE_GROUPS: dict[str, list[str]] = {
    "zone": ["zone_id", "borough"],
    "calendar": [
        "hour", "dow", "month", "is_weekend", "hour_sin", "hour_cos", "dow_sin", "dow_cos",
    ],
    "holidays": list(HOLIDAY_COLUMNS),
    "special_events": list(SPECIAL_EVENT_COLUMNS),
    "lags": [f"lag_{k}" for k in LAGS],
    "rolling": ["roll_mean_3", "roll_mean_24", "trend_3_24", "anom_3h", "same_hour_8wk_mean"],
    "neighbors": ["nbr_lag_1", "nbr_wlag_1", "nbr_roll_mean_3", "nbr_anom_3h"],
    "weather": ["temp_c", "precip_mm", "precip_3h_mm", "snowfall_cm", "is_snow", "wind_kmh", "humidity",
                "weather_type"],
    "dropoffs": ["drop_lag_1", "drop_sum_3"],
    "congestion": ["zone_rel_speed"],
    "cross": ["x_lag_1", "x_lag_24", "x_roll_mean_3"],
    "data_quality": ["imputed"],
}
# Columns that a linear model should one-hot encode rather than treat as numbers.
CATEGORICAL = ["zone_id", "borough", "hour", "dow", "month", "weather_type"]
ID_COLS = ["ts", "zone_id", "borough"]
TARGET = "y"


# Groups left out of the default feature set, used only in explicit
# with/without experiments, e.g. feature_columns(DEFAULT_GROUPS + ["cross"]):
# * special_events: not in the project brief's feature list;
# * cross: the other service's demand (brief part 4 compares own-service-only
#   models with models that also see the other service). The main model uses
#   its own service's data only.
OPTIONAL_GROUPS = ("special_events", "cross")
DEFAULT_GROUPS = [g for g in FEATURE_GROUPS if g not in OPTIONAL_GROUPS]


def feature_columns(groups=None, exclude=()) -> list[str]:
    """Return feature names for the requested groups.

    Default: every group except :data:`OPTIONAL_GROUPS` (no special events, no cross-service demand).
    """
    groups = DEFAULT_GROUPS if groups is None else list(groups)
    cols: list[str] = []
    for g in groups:
        if g in exclude:
            continue
        for c in FEATURE_GROUPS[g]:
            if c not in cols:
                cols.append(c)
    return cols


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_panel(service: str, data_dir: Path | str = DATA_DIR) -> pd.DataFrame:
    """Load the dense zone x hour panel of one service, sorted by (hour, zone)."""
    if service not in SERVICES:
        raise ValueError(f"unknown service {service!r}; choose from {SERVICES}")
    df = pd.read_parquet(Path(data_dir) / f"hourly_{service}.parquet")
    return df.sort_values(["pickup_hour", "zone_id"], kind="stable").reset_index(drop=True)


def _wide(panel: pd.DataFrame, col: str) -> pd.DataFrame:
    """Pivot one panel column to a (hours x zones) frame."""
    return panel.pivot(index="pickup_hour", columns="zone_id", values=col).astype("float64")


def gap_mask(service: str, hours: pd.DatetimeIndex) -> np.ndarray:
    """True for hours with no usable data: recording gaps of ``service`` and spring-forward hours."""
    m = np.asarray(hours.isin(pd.to_datetime(DST_SPRING_HOURS)), dtype=bool).copy()
    for start, end in DATA_GAPS.get(service, []):
        m |= (hours >= pd.Timestamp(start)) & (hours < pd.Timestamp(end))
    return m


def _seasonal_fill(w: pd.DataFrame, gap: np.ndarray, period: int = 168) -> pd.DataFrame:
    """Replace each gap row by the most recent non-gap row k * ``period`` hours earlier."""
    w = w.copy()
    vals = w.to_numpy().copy()
    for t in np.flatnonzero(gap):
        src = t - period
        while src >= 0 and gap[src]:
            src -= period
        vals[t] = vals[src] if src >= 0 else np.nan
    w = pd.DataFrame(vals, index=w.index, columns=w.columns)
    return w


def _load_wide(service: str, cols: list[str], data_dir) -> dict[str, pd.DataFrame]:
    """Wide (hours x zones) frames of a service, gap hours seasonally filled (for features only)."""
    panel = load_panel(service, data_dir)
    out = {c: _wide(panel, c) for c in cols}
    fall = out[cols[0]].index.isin(pd.to_datetime(DST_FALL_HOURS))
    for c in ("pickups", "dropoffs"):
        if c in out:
            out[c].loc[fall] = out[c].loc[fall] / 2.0
    gap = gap_mask(service, out[cols[0]].index)
    if gap.any():
        out = {c: _seasonal_fill(w, gap) for c, w in out.items()}
    return out


def _reads_gap(gap: np.ndarray, weekly: bool = True) -> np.ndarray:
    """True for target hours whose features read a gap hour.

    Own-service features read ts-1 .. ts-24 and the same hour (and the three
    hours before it) 1-``N_WEEKS_SAME_HOUR`` weeks back
    (``weekly=True``); cross-service features only read ts-1 .. ts-24.
    """
    g = pd.Series(gap.astype(float))
    offsets = list(range(1, DAY_WINDOW + 1))
    if weekly:
        offsets += [168 * j + d for j in range(1, N_WEEKS_SAME_HOUR + 1) for d in range(4)]
    hit = np.zeros(len(gap), dtype=bool)
    for o in offsets:
        hit |= g.shift(o).fillna(0).to_numpy() > 0
    return hit


def _check_dense(wide: pd.DataFrame) -> None:
    steps = wide.index.to_series().diff().dropna()
    if not (steps == pd.Timedelta(hours=1)).all():
        raise ValueError("hourly index has gaps; positional shifts would be wrong")


# ---------------------------------------------------------------------------
# Building blocks on (hours x zones) frames. Row i of the output describes
# target hour index[i] and only uses input rows < i.
# ---------------------------------------------------------------------------

def _lag(w: pd.DataFrame, k: int) -> pd.DataFrame:
    return w.shift(k)


def _past_mean(w: pd.DataFrame, window: int, offset: int = 1) -> pd.DataFrame:
    """Mean over hours ts-offset-window+1 .. ts-offset (all strictly in the past)."""
    return w.shift(offset).rolling(window, min_periods=window).mean()


def _past_sum(w: pd.DataFrame, window: int, offset: int = 1) -> pd.DataFrame:
    return w.shift(offset).rolling(window, min_periods=window).sum()


def _same_hour_mean(w: pd.DataFrame, n_weeks: int) -> pd.DataFrame:
    """Average of the same hour of week over the last ``n_weeks`` weeks.

    Uses whatever weeks are available (>= 1), so it is defined from day 8 on.
    """
    stack = np.stack([w.shift(168 * j).to_numpy() for j in range(1, n_weeks + 1)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN slices in the first week
        mean = np.nanmean(stack, axis=0)
    return pd.DataFrame(mean, index=w.index, columns=w.columns)


def _neighbor_matrices(zone_ids: np.ndarray, neighbors: pd.DataFrame):
    """Row-normalised adjacency matrices (plain mean and inverse-distance weighted)."""
    pos = {z: i for i, z in enumerate(zone_ids)}
    nb = neighbors[neighbors.zone_id.isin(pos) & neighbors.neighbor_id.isin(pos)]
    i = nb.zone_id.map(pos).to_numpy()
    j = nb.neighbor_id.map(pos).to_numpy()
    n = len(zone_ids)
    a = np.zeros((n, n))
    a[i, j] = 1.0
    # Clip distance so that touching tiny zones do not dominate the weights.
    wd = np.zeros((n, n))
    wd[i, j] = 1.0 / np.clip(nb.dist_km.to_numpy(), 0.5, None)
    a /= a.sum(axis=1, keepdims=True)
    wd /= wd.sum(axis=1, keepdims=True)
    return a, wd


def _neighbor_avg(w: pd.DataFrame, m: np.ndarray) -> pd.DataFrame:
    """For each zone, the m-weighted average of the other zones' values."""
    vals = np.nan_to_num(w.to_numpy())
    out = vals @ m.T
    out[np.isnan(w.to_numpy()).all(axis=1)] = np.nan
    return pd.DataFrame(out, index=w.index, columns=w.columns)


def congestion_gap_mask(service, hours):
    """Completion aggregates may be affected up to three hours after a pickup gap."""
    mask = gap_mask(service, hours)
    for start, end in DATA_GAPS.get(service, []):
        mask |= (hours >= pd.Timestamp(start)) & (hours < pd.Timestamp(end) + pd.Timedelta(hours=3))
    return mask


def congestion_reads_gap(services, hours):
    """Track repaired speed inputs, including six seasonal reference weeks."""
    hit = np.zeros(len(hours), dtype=bool)
    for service in services:
        mask = pd.Series(congestion_gap_mask(service, hours).astype(float))
        for offset in [1] + [1 + 168*k for k in range(1, CONGESTION_BASE_WEEKS + 1)]:
            hit |= mask.shift(offset).fillna(0).to_numpy() > 0
    return hit


def _zone_rel_speed(data_dir: Path, hours: pd.DatetimeIndex, zone_ids: np.ndarray,
                    zone_borough: pd.Series, services=None) -> np.ndarray:
    """Log congestion index per (hour, zone): log(baseline speed / last-hour speed).

    * last-hour speed: total miles / total hours of trips (yellow + FHVHV) whose
      drop-off zone is the zone and drop-off time is in ``[ts-1h, ts)``;
    * sparse zones are shrunk toward their borough's speed:
      ``(n * zone + K * borough) / (n + K)``;
    * baseline: median of that shrunk speed at the same hour of week over the
      previous ``CONGESTION_BASE_WEEKS`` weeks.
    > 0 means slower (more congested) than usual for this zone and hour of week.
    """
    path = Path(data_dir) / "dropoff_speed_hourly.parquet"
    if not path.exists():
        warnings.warn(f"{path} missing (run scripts/aggregate_dropoff_speed.py); zone_rel_speed is NaN")
        return np.full(len(hours) * len(zone_ids), np.nan, dtype="float32")
    d = pd.read_parquet(path)
    services = tuple(CONGESTION_SERVICES if services is None else services)
    d = d[d["service"].isin(services)]
    # Repair each source before pooling; otherwise a missing service changes the mix.
    parts = {}
    for c in ["n_trips", "miles", "minutes"]:
        total = pd.DataFrame(0.0, index=hours, columns=zone_ids)
        for svc in services:
            subset = d[d.service == svc]
            w = subset.groupby(["dropoff_hour", "zone_id"], observed=True)[c].sum().unstack()
            w = w.reindex(index=hours, columns=zone_ids).fillna(0.0)
            w.loc[hours.isin(pd.to_datetime(DST_FALL_HOURS))] /= 2.0
            w = _seasonal_fill(w, congestion_gap_mask(svc, hours))
            total += w
        parts[c] = total.shift(1)
    n, mi, mn = parts["n_trips"], parts["miles"], parts["minutes"]
    zone_speed = 60.0 * mi / mn.where(mn > 0)
    bor = zone_borough.to_numpy()
    b_mi, b_mn = mi.T.groupby(bor).sum().T, mn.T.groupby(bor).sum().T
    bor_speed = (60.0 * b_mi / b_mn.where(b_mn > 0))[bor].set_axis(zone_ids, axis=1)
    speed = (n * zone_speed.fillna(0.0) + CONGESTION_SHRINK_K * bor_speed) / (n + CONGESTION_SHRINK_K)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN slices in the first weeks
        base = np.nanmedian(np.stack([speed.shift(168 * k).to_numpy()
                                      for k in range(1, CONGESTION_BASE_WEEKS + 1)]), axis=0)
        out = np.log(base / speed.to_numpy())
    return out.ravel().astype("float32")


def _long(w: pd.DataFrame) -> np.ndarray:
    """Flatten (hours x zones) to the (hour, zone) row order of the feature table."""
    return w.to_numpy(dtype="float64").reshape(-1)


def _log1p(w: pd.DataFrame) -> pd.DataFrame:
    return np.log1p(w)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

# WMO weather codes (Open-Meteo `weather_code`) grouped into 5 classes; the
# integer is the category id used by `weather_type` (one-hot for linear models).
WEATHER_TYPES = {0: "clear", 1: "cloudy", 2: "drizzle", 3: "rain", 4: "snow"}
_WMO_GROUP = {0: 0, 1: 0, 2: 1, 3: 1, 45: 1, 48: 1,          # clear / cloudy (fog -> cloudy)
              51: 2, 53: 2, 55: 2, 56: 2, 57: 2,               # drizzle (incl. freezing)
              61: 3, 63: 3, 65: 3, 66: 3, 67: 3, 80: 3, 81: 3, 82: 3, 95: 3, 96: 3, 99: 3,  # rain/showers/thunder
              71: 4, 73: 4, 75: 4, 77: 4, 85: 4, 86: 4}        # snow


def _weather_type(code: pd.Series) -> pd.Series:
    """Map WMO weather codes to the 5 ``WEATHER_TYPES`` ids (NaN where unknown)."""
    return code.map(_WMO_GROUP).astype("float64")


def _weather_by_zone(data_dir: Path, hours: pd.DatetimeIndex,
                     zone_borough: pd.Series) -> dict[str, np.ndarray]:
    """Weather features as (n_hours, n_zones) arrays, taken from hour ``ts-1``.

    Uses ``weather_hourly_borough.csv`` (one Open-Meteo point per borough, plus EWR)
    so each zone gets its own borough's weather; falls back to the single
    Central Park series ``weather_hourly.csv`` if the borough file is absent.
    """
    path = data_dir / "weather_hourly_borough.csv"
    if path.exists():
        wb = pd.read_csv(path, parse_dates=["ts"])
        per_b = {b: g.set_index("ts").reindex(hours) for b, g in wb.groupby("borough")}
        boroughs = zone_borough.to_numpy()
        missing = set(boroughs) - set(per_b)
        if missing:
            raise ValueError(f"no weather series for boroughs {missing}")
    else:
        single = pd.read_csv(data_dir / "weather_hourly.csv", parse_dates=["ts"]).set_index("ts").reindex(hours)
        per_b, boroughs = {"_all": single}, np.full(len(zone_borough), "_all")

    def feats(wx: pd.DataFrame) -> dict[str, pd.Series]:
        prev = wx.shift(1)
        return {
            "temp_c": prev["temperature_2m"],
            "precip_mm": prev["precipitation"],
            "precip_3h_mm": wx["precipitation"].shift(1).rolling(3, min_periods=1).sum(),
            "snowfall_cm": prev["snowfall"],
            "is_snow": (prev["snowfall"] > 0).astype(float).where(prev["snowfall"].notna()),
            "wind_kmh": prev["wind_speed_10m"],
            "humidity": prev["relative_humidity_2m"],
            "weather_type": _weather_type(prev["weather_code"]),
        }

    by_b = {b: feats(wx) for b, wx in per_b.items()}
    out = {}
    for name in next(iter(by_b.values())):
        table = pd.DataFrame({b: f[name].to_numpy(dtype="float64") for b, f in by_b.items()})
        out[name] = table[list(boroughs)].to_numpy()  # column j = zone j's borough
    return out


def build_features(service: str = "yellow", cross_with: str | None = "default",
                   data_dir: Path | str = DATA_DIR, cache: bool = True,
                   refresh: bool = False) -> pd.DataFrame:
    """Build the full feature table (2023-01-01 .. 2024-12-31) for one service.

    Parameters
    ----------
    service : which panel provides the target and the "own" features.
    cross_with : service used for the ``cross`` feature group ("default" picks
        FHVHV for taxis and yellow for FHVHV; ``None`` skips the group).
    cache : store / reuse a parquet copy under ``data/features/``.

    Returns
    -------
    DataFrame with ``ts, zone_id, borough, pickups, y, is_data_gap, is_dst_anomaly`` and every column in
    :data:`FEATURE_GROUPS`. Rows are ordered by (ts, zone_id). Early rows have
    NaN in long-lag features (e.g. ``lag_168`` in the first week); see
    :func:`nyc_flux.cv.make_folds` (``warmup_hours``) for how they are dropped.
    """
    data_dir = Path(data_dir)
    if cross_with == "default":
        cross_with = DEFAULT_CROSS[service]
    tag = f"{service}__x_{cross_with}" if cross_with else service
    cache_path = CACHE_DIR / f"{tag}__v7.parquet"  # suffix: feature-table version (bump when columns change)
    if cache and cache_path.exists() and not refresh:
        df = pd.read_parquet(cache_path)
        df["borough"] = df["borough"].astype("category")
        return df

    own = _load_wide(service, ["pickups", "dropoffs"], data_dir)
    pick, drop = own["pickups"], own["dropoffs"]
    _check_dense(pick)
    hours, zone_ids = pick.index, pick.columns.to_numpy()
    n_h, n_z = pick.shape

    cols: dict[str, np.ndarray] = {}

    # --- ids and target ---------------------------------------------------
    zones = pd.read_csv(data_dir / "zones.csv").set_index("zone_id")
    cols["ts"] = np.repeat(hours.to_numpy(), n_z)
    cols["zone_id"] = np.tile(zone_ids, n_h)
    own_gap = gap_mask(service, hours)
    # Counts as observed (fall-back hours halved), NaN in gaps.
    cols["pickups"] = np.where(np.repeat(own_gap, n_z), np.nan, _long(pick))
    cols["y"] = np.log1p(cols["pickups"])
    cols["is_data_gap"] = np.repeat(own_gap, n_z)
    cols["is_dst_anomaly"] = np.repeat(hours.isin(pd.to_datetime(DST_HOURS)), n_z)
    reads = _reads_gap(own_gap, weekly=True)
    if cross_with:
        reads |= _reads_gap(gap_mask(cross_with, hours), weekly=False)
    speed_services = (service,) if cross_with is None else CONGESTION_SERVICES
    reads |= congestion_reads_gap(speed_services, hours)
    cols["imputed"] = np.repeat(reads.astype("int8"), n_z)

    # --- calendar of the target hour (known in advance) --------------------
    cal = pd.read_csv(data_dir / "calendar_hourly.csv", parse_dates=["ts"]).set_index("ts")
    cal = cal.reindex(hours)
    for c in ["hour", "dow", "month", "is_weekend"]:
        cols[c] = np.repeat(cal[c].to_numpy(), n_z)
    ev = event_flags(hours)
    for c in EVENT_COLUMNS:
        cols[c] = np.repeat(ev[c].to_numpy(), n_z)
    hr, dw = cal["hour"].to_numpy(), cal["dow"].to_numpy()
    for name, arr in {
        "hour_sin": np.sin(2 * np.pi * hr / 24), "hour_cos": np.cos(2 * np.pi * hr / 24),
        "dow_sin": np.sin(2 * np.pi * dw / 7), "dow_cos": np.cos(2 * np.pi * dw / 7),
    }.items():
        cols[name] = np.repeat(arr, n_z)

    # --- own pickup lags (log1p scale) -------------------------------------
    for k in LAGS:
        cols[f"lag_{k}"] = _long(_log1p(_lag(pick, k)))

    # --- rolling level and trend ------------------------------------------
    r3 = _past_mean(pick, SHORT_WINDOW)
    r24 = _past_mean(pick, DAY_WINDOW)
    cols["roll_mean_3"] = _long(_log1p(r3))
    cols["roll_mean_24"] = _long(_log1p(r24))
    # Log ratio of short-term to daily level: > 0 means demand is ramping up.
    cols["trend_3_24"] = cols["roll_mean_3"] - cols["roll_mean_24"]
    # Today's anomaly: last 3 hours vs. the median of the same 3 hours over the
    # previous N_WEEKS_ANOM_BASE weeks. Removes the daily and weekly pattern, so
    # > 0 means busier than usual for this zone and time (rain, events, ...).
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN slices in the first weeks
        r3_base = np.nanmedian(np.stack([r3.shift(168 * j).to_numpy()
                                         for j in range(1, N_WEEKS_ANOM_BASE + 1)]), axis=0)
    cols["anom_3h"] = cols["roll_mean_3"] - np.log1p(r3_base).reshape(-1)
    cols["same_hour_8wk_mean"] = _long(_log1p(_same_hour_mean(pick, N_WEEKS_SAME_HOUR)))

    # --- nearby-zone demand -------------------------------------------------
    nbrs = pd.read_csv(data_dir / "zone_neighbors.csv")
    a_mean, a_dist = _neighbor_matrices(zone_ids, nbrs)
    lag1 = _lag(pick, 1)
    cols["nbr_lag_1"] = _long(_log1p(_neighbor_avg(lag1, a_mean)))
    cols["nbr_wlag_1"] = _long(_log1p(_neighbor_avg(lag1, a_dist)))
    cols["nbr_roll_mean_3"] = _long(_log1p(_neighbor_avg(r3, a_mean)))
    # Neighbours' mean of anom_3h: a demand shock shared by the surrounding area (rain, an event,
    # a transit outage). Averaged over neighbours that have a value (anom_3h is NaN in the first weeks).
    # Improved 5-fold CV RMSE on every fold for Ridge and HistGradientBoosting, yellow and FHVHV.
    anom = cols["anom_3h"].reshape(len(hours), n_z)
    with np.errstate(invalid="ignore", divide="ignore"):
        nb_sum = np.nan_to_num(anom) @ a_mean.T
        nb_w = (~np.isnan(anom)).astype("float64") @ a_mean.T
        cols["nbr_anom_3h"] = np.where(nb_w > 0, nb_sum / nb_w, np.nan).reshape(-1)

    # --- weather observed in the previous hour, per borough -----------------
    for name, arr in _weather_by_zone(data_dir, hours, zones.loc[zone_ids, "borough"]).items():
        cols[name] = arr.ravel()

    # --- recent drop-offs into the zone ------------------------------------
    cols["drop_lag_1"] = _long(_log1p(_lag(drop, 1)))
    cols["drop_sum_3"] = _long(_log1p(_past_sum(drop, SHORT_WINDOW)))

    # --- congestion: last-hour speed of finished trips vs. its usual level ---
    cols["zone_rel_speed"] = _zone_rel_speed(data_dir, hours, zone_ids, zones.loc[zone_ids, "borough"], speed_services)

    # --- cross-service demand ----------------------------------------------
    if cross_with:
        other = _load_wide(cross_with, ["pickups"], data_dir)["pickups"].reindex(index=hours, columns=zone_ids)
        cols["x_lag_1"] = _long(_log1p(_lag(other, 1)))
        cols["x_lag_24"] = _long(_log1p(_lag(other, 24)))
        cols["x_roll_mean_3"] = _long(_log1p(_past_mean(other, SHORT_WINDOW)))

    df = pd.DataFrame(cols)
    df["zone_id"] = df["zone_id"].astype("int16")
    df["borough"] = pd.Categorical(df["zone_id"].map(zones["borough"]))
    for c in ["hour", "dow", "month", "is_weekend", "imputed", *EVENT_COLUMNS]:
        df[c] = df[c].astype("int8")
    float_cols = [c for c in df.columns if df[c].dtype == "float64" and c not in ("y",)]
    df[float_cols] = df[float_cols].astype("float32")
    df = df[["ts", "zone_id", "borough", "pickups", "y", "is_data_gap", "is_dst_anomaly"]
            + [c for c in feature_columns(list(FEATURE_GROUPS)) if c in df.columns and c not in ("zone_id", "borough")]]

    if cache:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        df.to_parquet(cache_path, index=False)
    return df


# ---------------------------------------------------------------------------
# Fold-safe preprocessing for linear models
# ---------------------------------------------------------------------------

def make_preprocessor(numeric: list[str], categorical: list[str] | None = None, scale: bool = True):
    """ColumnTransformer: median-impute (+ standardise) numerics, one-hot categoricals.

    Put it inside an sklearn ``Pipeline`` together with the estimator. The CV
    loop clones and fits the whole pipeline on each training fold, so medians,
    means/stds and category levels never see validation data.
    """
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    transformers = [("num", Pipeline(num_steps), list(numeric))]
    if categorical:
        # float64, not float32: scikit-learn's sparse Ridge solvers run in the input
        # precision, and in float32 they stop far from the optimum on this
        # rank-deficient design (validation RMSE 0.51 instead of 0.31 on fold 1).
        transformers.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=True,
                                                  dtype=np.float64), list(categorical)))
    # The float32 numeric block is upcast to float64 when the blocks are stacked.
    return ColumnTransformer(transformers, sparse_threshold=0.3)
