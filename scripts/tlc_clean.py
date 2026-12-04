"""Shared trip-level cleaning applied before any TLC trips are counted.

1. Exact duplicate rows (identical in every column) are kept once. FHVHV has
   4,041 such pairs (Aug 2023 Lyft; 23 Oct - 6 Nov 2023 Uber, one base), a
   publishing glitch rather than distinct demand.
2. Yellow / green fare reversals are dropped: a record with a negative fare
   whose vendor, pickup/drop-off timestamps and zones match a positive-fare
   record is the void of that trip, not a second trip (~1.2% of yellow rows).
   Negative-fare rows without such a twin are kept.
"""

# Service -> fare column used to detect reversals (None: no reversal check).
FARE_COL = {"yellow": "fare_amount", "green": "fare_amount", "fhv": None, "fhvhv": None}
TIME_COLS = {
    "yellow": ("tpep_pickup_datetime", "tpep_dropoff_datetime"),
    "green": ("lpep_pickup_datetime", "lpep_dropoff_datetime"),
}


def clean_trips_sql(svc: str, path: str) -> str:
    """SQL (a sub-query) returning the cleaned raw rows of one TLC file."""
    dedup = f"SELECT DISTINCT * FROM read_parquet('{path}')"
    fare = FARE_COL.get(svc)
    if fare is None:
        return dedup
    pu, do = TIME_COLS[svc]
    return f"""
      WITH r AS ({dedup}),
      pos AS (SELECT DISTINCT VendorID, {pu}, {do}, PULocationID, DOLocationID FROM r WHERE {fare} > 0)
      SELECT r.* FROM r ANTI JOIN pos
        ON r.{fare} < 0 AND r.VendorID = pos.VendorID AND r.{pu} = pos.{pu} AND r.{do} = pos.{do}
       AND r.PULocationID = pos.PULocationID AND r.DOLocationID = pos.DOLocationID"""
