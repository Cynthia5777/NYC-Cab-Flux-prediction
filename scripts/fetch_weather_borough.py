"""Hourly weather for one representative point per borough (Open-Meteo archive API).

Same variables and local-time grid as fetch_weather.py, but one series per borough so
spatial differences (mainly local rain) are kept. Zones join on zones.csv `borough`.
The EWR zone (Newark Airport) gets its own point.

Usage: python scripts/fetch_weather_borough.py --out data/processed/weather_hourly_borough.csv
"""
import argparse, json, urllib.request
import pandas as pd

POINTS = {  # borough: (lat, lon) – geographic centre of each borough's taxi zones
    "Manhattan": (40.7812, -73.9665),      # Central Park (same as the single-point file)
    "Brooklyn": (40.6501, -73.9496),
    "Queens": (40.7282, -73.7949),
    "Bronx": (40.8448, -73.8648),
    "Staten Island": (40.5795, -74.1502),
    "EWR": (40.6895, -74.1745),
}
VARS = "temperature_2m,precipitation,rain,snowfall,relative_humidity_2m,wind_speed_10m,weather_code"
URL = ("https://archive-api.open-meteo.com/v1/archive?latitude={lat}&longitude={lon}"
       "&start_date={s}&end_date={e}&timezone=America%2FNew_York&hourly=" + VARS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2023-01-01")
    ap.add_argument("--end", default="2024-12-31")
    ap.add_argument("--out", default="data/processed/weather_hourly_borough.csv")
    a = ap.parse_args()
    names = list(POINTS)
    lat = ",".join(str(POINTS[n][0]) for n in names)
    lon = ",".join(str(POINTS[n][1]) for n in names)
    with urllib.request.urlopen(URL.format(lat=lat, lon=lon, s=a.start, e=a.end), timeout=300) as r:
        js = json.load(r)
    if isinstance(js, dict):
        if js.get("error"):
            raise SystemExit(js.get("reason"))
        js = [js]
    frames = []
    for name, block in zip(names, js):
        df = pd.DataFrame(block["hourly"]).rename(columns={"time": "ts"})
        df.insert(1, "borough", name)
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    out["ts"] = pd.to_datetime(out["ts"])
    out.to_csv(a.out, index=False)
    print(out.shape, out.isna().sum().sum(), out.groupby("borough").size().to_dict())


if __name__ == "__main__":
    main()
