"""Person 1: full monthly downloads, quality checks and hourly aggregation."""
from pathlib import Path
import json, time
import numpy as np
import pandas as pd
import duckdb

ROOT = Path(__file__).resolve().parents[1] if '__file__' in globals() else Path.cwd()
FLEETS = ['yellow', 'green', 'fhvhv']
START, END = pd.Timestamp('2023-01-01'), pd.Timestamp('2025-01-01')
DST_DAYS = pd.to_datetime(['2023-03-12','2023-11-05','2024-03-10','2024-11-03'])

def aggregate_month(path, valid_zones):
    fleet = path.name.split('_')[0]
    month = path.stem.rsplit('_',1)[1]
    start = pd.Timestamp(month+'-01'); end = start + pd.offsets.MonthBegin(1)
    pickup, dropoff = {'yellow':('tpep_pickup_datetime','tpep_dropoff_datetime'),
                       'green':('lpep_pickup_datetime','lpep_dropoff_datetime'),
                       'fhvhv':('pickup_datetime','dropoff_datetime')}[fleet]
    con=duckdb.connect(); con.execute("SET threads=3; SET memory_limit='2GB'")
    # A view permits column projection and bounded-memory scans of large files.
    con.execute(f'''CREATE VIEW trips AS SELECT {pickup} AS pu, {dropoff} AS do_time,
        PULocationID AS pz, DOLocationID AS dz,
        date_diff('second', {pickup}, {dropoff})/60.0 AS duration
        FROM read_parquet('{path.as_posix()}')''')
    zone_sql=','.join(map(str,valid_zones))
    valid_time=f"pu >= TIMESTAMP '{start}' AND pu < TIMESTAMP '{end}'"
    valid_pu=f'{valid_time} AND pz IN ({zone_sql})'
    pickups=con.execute(f'''SELECT date_trunc('hour',pu) AS time, pz AS zone,
        count(*)::INTEGER AS pickups FROM trips WHERE {valid_pu} GROUP BY 1,2''').df()
    # Duration is indexed by completion time, never by pickup time.
    dropoffs=con.execute(f'''SELECT date_trunc('hour',do_time) AS time, dz AS zone,
        count(*)::INTEGER AS dropoffs, sum(duration) AS duration_sum,
        count(*)::INTEGER AS duration_n FROM trips
        WHERE {valid_time} AND dz IN ({zone_sql}) AND duration > 0 AND duration <= 180
        AND do_time >= TIMESTAMP '{START}' AND do_time < TIMESTAMP '{END}' GROUP BY 1,2''').df()
    audit=con.execute(f'''SELECT count(*) AS raw_rows,
        count(*) FILTER (WHERE {valid_time}) AS in_month_rows,
        count(*) FILTER (WHERE {valid_pu}) AS valid_pickups,
        count(*) FILTER (WHERE {valid_time} AND (duration <= 0 OR duration > 180 OR duration IS NULL)) AS invalid_duration_rows
        FROM trips''').df().iloc[0].to_dict()
    audit.update(fleet=fleet,month=month)
    con.close()
    return pickups,dropoffs,audit

def prepare_data():
    lookup=pd.read_csv(ROOT/'data/external/taxi_zone_lookup.csv')
    lookup=lookup[lookup.Borough.isin(['Manhattan','Brooklyn','Queens','Bronx','Staten Island'])].copy()
    zones=sorted(lookup.LocationID.astype(int).tolist())
    lookup.to_csv(ROOT/'data/processed/zones.csv',index=False)
    audits=[]
    cache=ROOT/'data/processed/monthly'; cache.mkdir(exist_ok=True)
    for fleet in FLEETS:
        pu_parts=[]; do_parts=[]
        for year in (2023,2024):
            for month in range(1,13):
                stem=f'{fleet}_tripdata_{year}-{month:02d}'
                p=cache/f'{stem}_pu.parquet'; d=cache/f'{stem}_do.parquet'; a=cache/f'{stem}.json'
                if not (p.exists() and d.exists() and a.exists()):
                    pu,do,audit=aggregate_month(ROOT/f'data/raw/{stem}.parquet',zones)
                    pu.to_parquet(p,index=False); do.to_parquet(d,index=False)
                    a.write_text(json.dumps(audit,default=int))
                    print('Aggregated',stem,flush=True)
                pu_parts.append(pd.read_parquet(p)); do_parts.append(pd.read_parquet(d)); audits.append(json.loads(a.read_text()))
        index=pd.MultiIndex.from_product([pd.date_range(START,END,freq='h',inclusive='left'),zones],names=['time','zone'])
        pu=pd.concat(pu_parts).groupby(['time','zone']).pickups.sum()
        do=pd.concat(do_parts).groupby(['time','zone'])[['dropoffs','duration_sum','duration_n']].sum()
        panel=pd.DataFrame(index=index).join(pu).join(do).fillna(0).reset_index()
        for c in ['pickups','dropoffs','duration_n']: panel[c]=panel[c].astype('int32')
        panel['duration_sum']=panel.duration_sum.astype('float32')
        panel.to_parquet(ROOT/f'data/processed/hourly_{fleet}.parquet',index=False)
    audit=pd.DataFrame(audits); audit.to_csv(ROOT/'results/data_audit.csv',index=False)
    print(audit.groupby('fleet')[['raw_rows','valid_pickups']].sum(),flush=True)
    return audit

if __name__=='__main__': prepare_data()
