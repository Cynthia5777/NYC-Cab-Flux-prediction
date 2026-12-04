"""Download the complete 2023-2024 TLC study inputs, with resumable caching."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import urllib.request, json, subprocess, hashlib, time

ROOT = Path(__file__).resolve().parents[1]
BASE = 'https://d37ci6vzurychx.cloudfront.net'

def fetch(url, dest):
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    partial = dest.with_suffix(dest.suffix + '.partial')
    subprocess.run(['curl', '-fL', '--retry', '5', '--retry-delay', '2',
                    '--connect-timeout', '30', '-sS', '-C', '-', url, '-o', str(partial)], check=True)
    partial.replace(dest)
    return dest

def download_one(spec):
    import pyarrow.parquet as pq
    fleet, year, month = spec
    filename = f'{fleet}_tripdata_{year}-{month:02d}.parquet'
    url = f'{BASE}/trip-data/{filename}'
    path = fetch(url, ROOT/'data/raw'/filename)
    meta = pq.ParquetFile(path).metadata
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024), b''): digest.update(block)
    result = dict(fleet=fleet, year=year, month=month, url=url,
                  filename=filename, bytes=path.stat().st_size, rows=meta.num_rows,
                  sha256=digest.hexdigest())
    print(f'OK {filename}: {meta.num_rows:,} trips, {path.stat().st_size/1e6:.1f} MB', flush=True)
    return result

def main():
    specs = [(f,y,m) for y in (2023,2024) for m in range(1,13) for f in ('yellow','green','fhvhv')]
    records=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for future in as_completed([pool.submit(download_one,s) for s in specs]):
            records.append(future.result())
            (ROOT/'data/download_manifest.json').write_text(json.dumps(sorted(records,key=lambda x:x['filename']),indent=2))
    fetch(f'{BASE}/misc/taxi_zone_lookup.csv',ROOT/'data/external/taxi_zone_lookup.csv')
    fetch(f'{BASE}/misc/taxi_zones.zip',ROOT/'data/external/taxi_zones.zip')
    # NOAA/NCEI hourly observations from Central Park, including report timestamps.
    for year in (2023,2024):
        fetch(f'https://noaa-global-hourly-pds.s3.amazonaws.com/{year}/72505394728.csv',
              ROOT/f'data/external/weather_{year}.csv')
    print(f'COMPLETE: {len(records)} monthly trip files',flush=True)

if __name__=='__main__': main()
