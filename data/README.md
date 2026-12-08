# Data

All tables cover **2023-01-01 00:00 → 2024-12-31 23:00** (local New York time, hourly),
i.e. the CV period (2023) and the hold-out test year (2024) from the project brief.

## Processed tables (committed, `data/processed/`)

| File | Grain | Columns |
| --- | --- | --- |
| `hourly_yellow.parquet` | zone × hour, dense (263 × 17,544) | `pickup_hour, zone_id, pickups, dropoffs, avg_duration_min, avg_distance_mi` |
| `hourly_green.parquet` | same | same |
| `hourly_fhvhv.parquet` | same (Uber/Lyft/Via, "high-volume FHV") | same (`avg_distance_mi` from `trip_miles`) |
| `hourly_fhv.parquet` | same (traditional for-hire / black car) | same, `avg_distance_mi` empty |
| `dropoff_speed_hourly.parquet` | service × drop-off zone × drop-off hour, sparse (yellow, fhvhv) | `service, zone_id, dropoff_hour, n_trips, miles, minutes` — additive sums over clean trips (1–180 min, 0–100 mi, ≤ 80 mph). Source of the congestion feature `zone_rel_speed` |
| `weather_hourly.csv` | hour | `ts, temperature_2m (°C), precipitation (mm), rain, snowfall (cm), relative_humidity_2m, wind_speed_10m (km/h), weather_code` — Open-Meteo archive (ERA5-based) at Central Park |
| `weather_hourly_borough.csv` | hour × borough | same columns + `borough`; one Open-Meteo point per borough (Manhattan = Central Park, Brooklyn, Queens, Bronx, Staten Island) plus EWR. **Used by the features** (each zone gets its borough's weather) |
| `calendar_hourly.csv` | hour | `ts, hour, dow (0=Mon), month, is_weekend, holiday_name, is_holiday, is_holiday_eve, near_holiday (±3 days)` — US + New York State holidays from the `holidays` package |
| `zones.csv` | zone | `zone_id, borough, zone, service_zone, centroid_x/y (EPSG:2263 ft), lon, lat, area_km2` |
| `zone_neighbors.csv` | zone pair | `zone_id, neighbor_id, shared_border, dist_km` — polygons touching (50 ft tolerance) ∪ 5 nearest centroids |

Definitions in the hourly panels:
* `pickups` – trips whose pickup time falls in `[pickup_hour, pickup_hour+1h)` and pickup zone = `zone_id` (this is the target, use `log1p(pickups)` of the *next* hour).
* `dropoffs` – trips whose drop-off time falls in that hour and drop-off zone = `zone_id`.
* `avg_duration_min` / `avg_distance_mi` – mean over trips *picked up* in that zone-hour with 1–180 min duration (NaN when no trips). Note: these are only fully known once the trips end, so lag them by ≥1 h before using as features.
* `dropoff_speed_hourly` is keyed by **drop-off** time: trips ending in `[h, h+1)` are all known at `h+1`, so the hour-`ts-1` row can be used for target hour `ts` with no lag. Speed = `60 * miles / minutes`.
* Trip cleaning before counting (`scripts/tlc_clean.py`): exact duplicate rows are counted once (FHVHV: 4,041 pairs, Aug 2023 Lyft and 23 Oct–6 Nov 2023 Uber; yellow: 6), and yellow/green **fare reversals** are dropped — a negative-fare record whose vendor, pickup/drop-off times and zones match a positive-fare record is the void of that trip, not a second trip (yellow: ~1.0M rows, ~1.2% of all rows; ~88% of negative-fare rows). Other negative-fare, zero-distance or odd-duration trips are still counted as pickups. The plain `fhv` panel was not rebuilt with these rules (unused).
* Zones 264/265 (Unknown / Outside NYC) are dropped; only trips with pickup timestamps inside the file's own month are kept (raw files contain a few mis-dated records).
* Hours with no trips are explicit rows with 0.

Known caveats:
* **`fhv` zone coverage is poor**: in the raw `fhv` files ~80% of trips have no `PUlocationID`, so its counts are a small, biased subset. Prefer `fhvhv` for the "ride-hail" comparison.
* Timestamps are naive local time; the DST "missing" hour in March has 0 trips and the repeated November hour is merged into one.
* Weather is one reanalysis grid point per borough (≈10–25 km model grid), not station observations; `weather_hourly.csv` keeps the single Central Park series for reference.

## Raw data (not committed — ~13 GB)

```bash
pip install -r requirements.txt
python scripts/download_tlc.py --out data/raw --start 2023-01 --end 2024-12   # TLC parquet + zone lookup/shapefile
python scripts/aggregate_hourly.py --raw data/raw --out data/processed
python scripts/aggregate_dropoff_speed.py --raw data/raw --out data/processed   # yellow + fhvhv by drop-off zone/hour
unzip data/raw/taxi_zones.zip -d data/raw/zones
python scripts/build_zone_features.py --shp data/raw/zones/taxi_zones/taxi_zones.shp --lookup data/raw/taxi_zone_lookup.csv --out data/processed
python scripts/build_calendar.py --out data/processed
python scripts/fetch_weather.py --out data/processed/weather_hourly.csv
python scripts/fetch_weather_borough.py --out data/processed/weather_hourly_borough.csv
```

Sources: NYC TLC Trip Record Data <https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page>
(files served from `https://d37ci6vzurychx.cloudfront.net/trip-data/`), Open-Meteo Historical Weather API
<https://open-meteo.com/en/docs/historical-weather-api>.

## Repositioning inputs (`data/repositioning/`)

Built by `python scripts/export_repositioning_data.py` (default `--year 2024`) from the processed panels:

| File | Grain | Columns |
| --- | --- | --- |
| `hourly_2024.parquet` | zone × hour, 2024 | `hour, zone_id, yellow_pickups, yellow_dropoffs, fhvhv_pickups, fhvhv_dropoffs` (drop-offs by drop-off time; DST fall-back hour halved) |
| `zone_distance_km.parquet` | zone pair (263 × 263) | `from_zone, to_zone, euclid_km, manhattan_km` between zone centroids (EPSG:2263); rivers and bridges are ignored |
| `zone_centroids.csv` | zone | `zone_id, borough, zone, lon, lat, centroid_x, centroid_y, area_km2` |

Supply for a decision at the start of hour `t` should come from drop-offs in hour `t-1` or earlier.
