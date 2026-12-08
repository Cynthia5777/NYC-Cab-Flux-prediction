# Taxi-zone geometry

`taxi_zones.zip` is the official TLC zone shapefile archive from
[TLC Trip Record Data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page)
([archive URL](https://d37ci6vzurychx.cloudfront.net/misc/taxi_zones.zip)).
The exact archive SHA-256 is recorded in
`nyc_taxi_project/results/environment.json`.

`scripts/build_boundary_neighbors.py` dissolves multipart records by LocationID
and creates `data/processed/zone_boundary_neighbors.csv` using polygon `touches`.
Point contacts count; no buffer, distance threshold, or nearest-neighbor edges
are added. Islands without touching zones have zero neighbor means. This graph
is used for descriptive EDA. Predictive features retain the team's
`zone_neighbors.csv` graph (50-foot tolerance plus five nearest neighbors).
Neither graph implies that vehicles can drive across every connected boundary.
The separate repositioning network uses geographic centroid distances.
