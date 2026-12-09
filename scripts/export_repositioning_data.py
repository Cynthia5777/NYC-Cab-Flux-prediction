"""Export the inputs of the vehicle-repositioning LP for the test year.

Writes to ``data/repositioning/``:

* ``hourly_2024.parquet`` - one row per (hour, zone) in 2024 with yellow and
  FHVHV pickups and drop-offs. Drop-offs are counted by drop-off time, so
  ``hour = 08:00`` covers drop-offs in [08:00, 09:00). For a decision made at
  the start of hour t, available supply should be built from hour t-1 (or
  earlier), never from hour t itself. The DST fall-back hour (two clock hours
  merged into one row) is halved, as in ``nyc_flux.features``.
* ``zone_distance_km.parquet`` - all 263 x 263 zone pairs with straight-line
  (``euclid_km``) and grid (``manhattan_km``) distance between zone centroids.
  Centroids are in EPSG:2263 (feet), so distances need no lat/lon handling.
  They ignore rivers and bridges.
* ``zone_centroids.csv`` - zone id, borough, name, lon/lat, planar centroid
  and area.

Usage::

    python scripts/export_repositioning_data.py [--year 2024]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
OUT = ROOT / "data" / "repositioning"
SERVICES = ("yellow", "fhvhv")
DST_FALL_HOURS = {2023: "2023-11-05 01:00", 2024: "2024-11-03 01:00"}
FT_TO_KM = 0.3048 / 1000


def hourly_counts(year: int) -> pd.DataFrame:
    frames = []
    for s in SERVICES:
        p = pd.read_parquet(PROCESSED / f"hourly_{s}.parquet",
                            columns=["pickup_hour", "zone_id", "pickups", "dropoffs"])
        p = p[p["pickup_hour"].dt.year == year].rename(columns={
            "pickup_hour": "hour", "pickups": f"{s}_pickups", "dropoffs": f"{s}_dropoffs"})
        frames.append(p.set_index(["hour", "zone_id"]).astype("float32"))
    df = pd.concat(frames, axis=1).reset_index()
    if year in DST_FALL_HOURS:
        fall = df["hour"] == pd.Timestamp(DST_FALL_HOURS[year])
        count_cols = [c for c in df.columns if c.endswith(("_pickups", "_dropoffs"))]
        df.loc[fall, count_cols] = df.loc[fall, count_cols] / 2
    return df.sort_values(["hour", "zone_id"], ignore_index=True)


def zone_distances(zones: pd.DataFrame) -> pd.DataFrame:
    x = zones["centroid_x"].to_numpy() * FT_TO_KM
    y = zones["centroid_y"].to_numpy() * FT_TO_KM
    dx = np.abs(x[:, None] - x[None, :])
    dy = np.abs(y[:, None] - y[None, :])
    ids = zones["zone_id"].to_numpy()
    n = len(ids)
    return pd.DataFrame({
        "from_zone": np.repeat(ids, n).astype("int16"),
        "to_zone": np.tile(ids, n).astype("int16"),
        "euclid_km": np.hypot(dx, dy).ravel().astype("float32"),
        "manhattan_km": (dx + dy).ravel().astype("float32"),
    })


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--year", type=int, default=2024)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    counts = hourly_counts(args.year)
    counts.to_parquet(OUT / f"hourly_{args.year}.parquet", index=False)

    zones = pd.read_csv(PROCESSED / "zones.csv")
    zone_distances(zones).to_parquet(OUT / "zone_distance_km.parquet", index=False)
    zones[["zone_id", "borough", "zone", "lon", "lat", "centroid_x", "centroid_y", "area_km2"]].to_csv(
        OUT / "zone_centroids.csv", index=False)
    print(f"wrote {len(counts):,} zone-hours and {len(zones) ** 2:,} zone pairs to {OUT}")


if __name__ == "__main__":
    main()
