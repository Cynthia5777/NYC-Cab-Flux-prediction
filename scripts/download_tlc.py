"""Download NYC TLC trip-record Parquet files (monthly) for the project.

Usage:
    python scripts/download_tlc.py --out data/raw --start 2023-01 --end 2024-12 \
        --services yellow green fhv fhvhv

Source: https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page
Files are served from https://d37ci6vzurychx.cloudfront.net/trip-data/
Raw files are large (fhvhv ~450 MB/month), so they are NOT committed to git.
"""
import argparse, os, sys, time, urllib.request

BASE = "https://d37ci6vzurychx.cloudfront.net/trip-data/{svc}_tripdata_{ym}.parquet"
MISC = {
    "taxi_zone_lookup.csv": "https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv",
    "taxi_zones.zip": "https://d37ci6vzurychx.cloudfront.net/misc/taxi_zones.zip",
}


def months(start, end):
    y, m = map(int, start.split("-"))
    ey, em = map(int, end.split("-"))
    while (y, m) <= (ey, em):
        yield f"{y:04d}-{m:02d}"
        m += 1
        if m == 13:
            y, m = y + 1, 1


def fetch(url, dest, retries=4):
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return "skip"
    tmp = dest + ".part"
    for k in range(retries):
        try:
            urllib.request.urlretrieve(url, tmp)
            os.replace(tmp, dest)
            return "ok"
        except Exception as e:  # network hiccup -> back off
            print(f"  retry {k+1} {url}: {e}", file=sys.stderr)
            time.sleep(2 ** k)
    return "fail"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--start", default="2023-01")
    ap.add_argument("--end", default="2024-12")
    ap.add_argument("--services", nargs="+", default=["yellow", "green", "fhv", "fhvhv"])
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for name, url in MISC.items():
        print(name, fetch(url, os.path.join(a.out, name)))
    for svc in a.services:
        os.makedirs(os.path.join(a.out, svc), exist_ok=True)
        for ym in months(a.start, a.end):
            dest = os.path.join(a.out, svc, f"{svc}_tripdata_{ym}.parquet")
            print(svc, ym, fetch(BASE.format(svc=svc, ym=ym), dest), flush=True)


if __name__ == "__main__":
    main()
