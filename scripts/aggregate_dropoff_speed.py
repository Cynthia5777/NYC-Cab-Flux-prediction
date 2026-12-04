"""Aggregate raw TLC trips by drop-off zone and drop-off hour (congestion source).

The demand target is aggregated by *pickup* time, but road conditions are best
described by trips that have already *finished*: a trip that ended in
[ts-1h, ts) is fully known at ts, so its speed can be used to predict hour ts
without leakage.

For every (service, drop-off zone, drop-off hour) we store additive sums, so
any window / zone grouping (borough, city) can be built later:
  n_trips, miles, minutes

Clean trip: deduplicated, fare reversals removed (tlc_clean.py), pickup inside
the file's month, zones 1..263, 1 <= duration <= 180 min, 0 < distance < 100 mi, average speed <= 80 mph.
Output: <out>/dropoff_speed_hourly.parquet, sparse (rows with >= 1 trip only).

Usage: python scripts/aggregate_dropoff_speed.py --raw data/raw --out data/processed
"""
import argparse, glob, os, re
import duckdb
import pandas as pd

from tlc_clean import clean_trips_sql  # dedup + fare-reversal removal

COLS = {
    "yellow": ("tpep_pickup_datetime", "tpep_dropoff_datetime", "DOLocationID", "trip_distance"),
    "fhvhv": ("pickup_datetime", "dropoff_datetime", "DOLocationID", "trip_miles"),
}


def agg_file(con, svc, path, start, end):
    pu_t, do_t, do_z, dist = COLS[svc]
    ym = re.search(r"(\d{4}-\d{2})\.parquet$", path).group(1)
    return con.execute(f"""
      WITH t AS (
        SELECT CAST({do_z} AS INTEGER) z, CAST({do_t} AS TIMESTAMP) do_t, CAST({dist} AS DOUBLE) mi,
               date_diff('second', CAST({pu_t} AS TIMESTAMP), CAST({do_t} AS TIMESTAMP)) / 60.0 mins
        FROM ({clean_trips_sql(svc, path)})
        WHERE CAST({pu_t} AS TIMESTAMP) >= DATE '{ym}-01'
          AND CAST({pu_t} AS TIMESTAMP) <  DATE '{ym}-01' + INTERVAL 1 MONTH)
      SELECT '{svc}' service, z zone_id, date_trunc('hour', do_t) dropoff_hour,
             COUNT(*) n_trips, SUM(mi) AS miles, SUM(mins) AS "minutes"
      FROM t
      WHERE z BETWEEN 1 AND 263 AND mins BETWEEN 1 AND 180 AND mi > 0 AND mi < 100
        AND mi / (mins / 60.0) <= 80
        AND do_t >= TIMESTAMP '{start}' AND do_t < TIMESTAMP '{end}'
      GROUP BY 1, 2, 3""").df()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--services", nargs="+", default=list(COLS))
    ap.add_argument("--start", default="2023-01-01")
    ap.add_argument("--end", default="2025-01-01")  # exclusive
    a = ap.parse_args()
    con = duckdb.connect()
    parts = []
    for svc in a.services:
        for f in sorted(glob.glob(os.path.join(a.raw, svc, f"{svc}_tripdata_*.parquet"))):
            p = agg_file(con, svc, f, a.start, a.end)
            parts.append(p)
            print(svc, os.path.basename(f), int(p.n_trips.sum()), flush=True)
    # A trip that ends in the next month sits in the previous month's file: sum across files.
    df = (pd.concat(parts).groupby(["service", "zone_id", "dropoff_hour"], as_index=False).sum()
          .sort_values(["service", "dropoff_hour", "zone_id"]))
    df["service"] = df["service"].astype("category")
    df["zone_id"] = df["zone_id"].astype("int16")
    df["n_trips"] = df["n_trips"].astype("int32")
    for c in ["miles", "minutes"]:
        df[c] = df[c].astype("float32")
    out = os.path.join(a.out, "dropoff_speed_hourly.parquet")
    df.to_parquet(out, index=False, compression="zstd")
    print("wrote", out, len(df), "rows", os.path.getsize(out) // 1024, "KB")


if __name__ == "__main__":
    main()
