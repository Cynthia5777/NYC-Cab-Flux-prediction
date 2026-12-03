"""Hourly NYC weather (Central Park, 40.7812N, -73.9665W) from the Open-Meteo archive API.

Variables: temperature_2m (degC), precipitation (mm), rain, snowfall (cm), relative_humidity_2m,
           wind_speed_10m (km/h), weather_code. Times are America/New_York local time to
           match TLC timestamps (which are local, no timezone).
Usage: python scripts/fetch_weather.py --out data/processed/weather_hourly.csv
Note: Open-Meteo applies a daily request cap per IP; if you see
"Daily API request limit exceeded", rerun later.
"""
import argparse, io, json, urllib.request
import pandas as pd

URL = ("https://archive-api.open-meteo.com/v1/archive?latitude=40.7812&longitude=-73.9665"
       "&start_date={s}&end_date={e}&timezone=America%2FNew_York"
       "&hourly=temperature_2m,precipitation,rain,snowfall,relative_humidity_2m,wind_speed_10m,weather_code")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2023-01-01")
    ap.add_argument("--end", default="2024-12-31")
    ap.add_argument("--out", default="data/processed/weather_hourly.csv")
    a = ap.parse_args()
    with urllib.request.urlopen(URL.format(s=a.start, e=a.end), timeout=120) as r:
        js = json.load(r)
    if js.get("error"):
        raise SystemExit(js.get("reason"))
    df = pd.DataFrame(js["hourly"]).rename(columns={"time": "ts"})
    df["ts"] = pd.to_datetime(df["ts"])
    df.to_csv(a.out, index=False)
    print(df.shape, df.isna().sum().to_dict())


if __name__ == "__main__":
    main()
