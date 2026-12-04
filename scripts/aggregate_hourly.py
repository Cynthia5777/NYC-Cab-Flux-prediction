"""Aggregate raw TLC trip Parquet files into an hourly zone-level panel.

For every (service, zone, hour) we compute
  pickups            number of trips starting in the zone during the hour (target source)
  dropoffs           number of trips ending in the zone during the hour ("recent drop-offs")
  avg_duration_min   mean trip duration of trips picked up in that zone-hour ("congestion")
  avg_distance_mi    mean trip distance of those trips (NaN for the 'fhv' service)

Cleaning rules (documented in data/README.md):
  * exact duplicate rows are counted once, and yellow/green fare reversals
    (negative-fare twin of a positive-fare trip) are dropped (tlc_clean.py)
  * keep only trips whose pickup timestamp falls in the file's own month
  * zones 1..263 only (264/265 = Unknown / Outside NYC)
  * duration statistics use trips with 1 <= duration <= 180 minutes only;
    pickups/dropoffs count every trip with a valid zone and timestamp
Output: one Parquet per service at <out>/hourly_<service>.parquet, dense
(all 263 zones x all hours, missing -> 0 pickups/dropoffs).

Usage: python scripts/aggregate_hourly.py --raw data/raw --out data/processed
"""
import argparse, glob, os, re
import duckdb

from tlc_clean import clean_trips_sql  # dedup + fare-reversal removal

COLS = {
    "yellow": ("tpep_pickup_datetime", "tpep_dropoff_datetime", "PULocationID", "DOLocationID", "trip_distance"),
    "green": ("lpep_pickup_datetime", "lpep_dropoff_datetime", "PULocationID", "DOLocationID", "trip_distance"),
    "fhv": ("pickup_datetime", "dropOff_datetime", "PUlocationID", "DOlocationID", None),
    "fhvhv": ("pickup_datetime", "dropoff_datetime", "PULocationID", "DOLocationID", "trip_miles"),
}


def agg_file(con, svc, path):
    pu_t, do_t, pu_z, do_z, dist = COLS[svc]
    ym = re.search(r"(\d{4}-\d{2})\.parquet$", path).group(1)
    start = f"{ym}-01"
    dist_expr = f"CAST({dist} AS DOUBLE)" if dist else "CAST(NULL AS DOUBLE)"
    base = f"""
      SELECT CAST({pu_t} AS TIMESTAMP) pu_t, CAST({do_t} AS TIMESTAMP) do_t,
             CAST({pu_z} AS INTEGER) pu_z, CAST({do_z} AS INTEGER) do_z, {dist_expr} dist
      FROM ({clean_trips_sql(svc, path)})
      WHERE CAST({pu_t} AS TIMESTAMP) >= DATE '{start}'
        AND CAST({pu_t} AS TIMESTAMP) <  DATE '{start}' + INTERVAL 1 MONTH"""
    pu = con.execute(f"""
      WITH t AS ({base})
      SELECT pu_z zone, date_trunc('hour', pu_t) ts, COUNT(*) pickups,
             AVG(CASE WHEN date_diff('second', pu_t, do_t) BETWEEN 60 AND 10800
                      THEN date_diff('second', pu_t, do_t)/60.0 END) avg_duration_min,
             AVG(CASE WHEN date_diff('second', pu_t, do_t) BETWEEN 60 AND 10800
                      AND dist > 0 AND dist < 100 THEN dist END) avg_distance_mi
      FROM t WHERE pu_z BETWEEN 1 AND 263 GROUP BY 1,2""").df()
    do = con.execute(f"""
      WITH t AS ({base})
      SELECT do_z zone, date_trunc('hour', do_t) ts, COUNT(*) dropoffs
      FROM t WHERE do_z BETWEEN 1 AND 263 AND do_t IS NOT NULL GROUP BY 1,2""").df()
    return pu, do


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--services", nargs="+", default=list(COLS))
    ap.add_argument("--start", default="2023-01-01")
    ap.add_argument("--end", default="2025-01-01")  # exclusive
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    con = duckdb.connect()
    for svc in a.services:
        files = sorted(glob.glob(os.path.join(a.raw, svc, f"{svc}_tripdata_*.parquet")))
        if not files:
            continue
        pus, dos = [], []
        for f in files:
            pu, do = agg_file(con, svc, f)
            pus.append(pu); dos.append(do)
            print(svc, os.path.basename(f), int(pu.pickups.sum()), flush=True)
        con.register("pu_all", __import__("pandas").concat(pus))
        con.register("do_all", __import__("pandas").concat(dos))
        out = os.path.join(a.out, f"hourly_{svc}.parquet")
        con.execute(f"""
          COPY (
            WITH grid AS (
              SELECT z.zone, h.ts FROM range(1, 264) z(zone)
              CROSS JOIN (SELECT unnest(generate_series(TIMESTAMP '{a.start}',
                          TIMESTAMP '{a.end}' - INTERVAL 1 HOUR, INTERVAL 1 HOUR)) ts) h),
            d AS (SELECT zone, ts, SUM(dropoffs) dropoffs FROM do_all GROUP BY 1,2)
            SELECT g.ts AS pickup_hour, CAST(g.zone AS SMALLINT) AS zone_id,
                   CAST(COALESCE(p.pickups,0) AS INTEGER) pickups,
                   CAST(COALESCE(d.dropoffs,0) AS INTEGER) dropoffs,
                   CAST(p.avg_duration_min AS FLOAT) avg_duration_min,
                   CAST(p.avg_distance_mi AS FLOAT) avg_distance_mi
            FROM grid g LEFT JOIN pu_all p ON p.zone=g.zone AND p.ts=g.ts
                        LEFT JOIN d ON d.zone=g.zone AND d.ts=g.ts
            ORDER BY 1,2)
          TO '{out}' (FORMAT PARQUET, COMPRESSION ZSTD)""")
        con.unregister("pu_all"); con.unregister("do_all")
        print("wrote", out, os.path.getsize(out) // 1024, "KB", flush=True)


if __name__ == "__main__":
    main()
