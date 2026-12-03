"""Build zone metadata and a zone-adjacency list from the TLC taxi-zone shapefile.

Outputs (in --out):
  zones.csv           zone_id, borough, zone, service_zone, centroid_x/y (EPSG:2263 feet),
                      lon/lat, area_km2
  zone_neighbors.csv  zone_id, neighbor_id, shared_border (1 if polygons touch),
                      dist_km (centroid distance). Includes touching zones plus,
                      for every zone, its k nearest zones by centroid (default k=5),
                      so islands / isolated zones still get "nearby" demand.
Usage: python scripts/build_zone_features.py --shp data/raw/zones/taxi_zones/taxi_zones.shp \
          --lookup data/raw/taxi_zone_lookup.csv --out data/processed
"""
import argparse, os
import geopandas as gpd
import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shp", required=True)
    ap.add_argument("--lookup", required=True)
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--k", type=int, default=5)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    g = gpd.read_file(a.shp).to_crs(2263)  # NY State Plane, feet
    g = g.dissolve(by="LocationID", as_index=False)  # a few IDs have multiple rows
    g["zone_id"] = g["LocationID"].astype(int)
    c = g.geometry.centroid
    g["centroid_x"], g["centroid_y"] = c.x, c.y
    ll = gpd.GeoSeries(c, crs=2263).to_crs(4326)
    g["lon"], g["lat"] = ll.x, ll.y
    g["area_km2"] = g.geometry.area * 0.3048**2 / 1e6
    lk = pd.read_csv(a.lookup).rename(columns={"LocationID": "zone_id", "Borough": "borough",
                                                "Zone": "zone", "service_zone": "service_zone"})
    zones = lk[lk.zone_id <= 263].merge(
        g[["zone_id", "centroid_x", "centroid_y", "lon", "lat", "area_km2"]], on="zone_id", how="left")
    zones.to_csv(os.path.join(a.out, "zones.csv"), index=False)

    # touching polygons (small buffer absorbs digitising gaps)
    gb = g[["zone_id", "geometry"]].copy()
    gb["geometry"] = gb.buffer(50)  # 50 ft
    j = gpd.sjoin(gb, gb, predicate="intersects")
    pairs = set((int(r.zone_id_left), int(r.zone_id_right)) for r in j.itertuples() if r.zone_id_left != r.zone_id_right)
    touch = set(pairs)
    # k nearest by centroid
    xy = g[["centroid_x", "centroid_y"]].to_numpy()
    ids = g["zone_id"].to_numpy()
    D = np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1)) * 0.3048 / 1000
    for i in range(len(ids)):
        for jdx in np.argsort(D[i])[1:a.k + 1]:
            pairs.add((int(ids[i]), int(ids[jdx])))
    pos = {z: i for i, z in enumerate(ids)}
    rows = [(a_, b_, int((a_, b_) in touch), round(float(D[pos[a_], pos[b_]]), 3)) for a_, b_ in sorted(pairs)]
    pd.DataFrame(rows, columns=["zone_id", "neighbor_id", "shared_border", "dist_km"]).to_csv(
        os.path.join(a.out, "zone_neighbors.csv"), index=False)
    print(len(zones), "zones;", len(rows), "neighbor pairs;", len(touch), "touching")


if __name__ == "__main__":
    main()
