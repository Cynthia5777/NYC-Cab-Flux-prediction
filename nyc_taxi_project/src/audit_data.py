"""Audit suspected gaps and Green trip types without deleting any records."""
import argparse,json,hashlib
from pathlib import Path
import duckdb
import pandas as pd
from part1_data import ROOT,REPO

def audit(raw_root):
    con=duckdb.connect();con.execute('SET threads=2')
    records=[];manifest=[]
    for year in [2023,2024]:
        for month in range(1,13):
            name=f'green_tripdata_{year}-{month:02d}.parquet'
            path=raw_root/name
            if not path.exists():path=raw_root/'green'/name
            if not path.exists():raise FileNotFoundError(path)
            start=pd.Timestamp(year,month,1);end=start+pd.offsets.MonthBegin(1)
            q=con.execute('''SELECT CAST(PULocationID AS INTEGER) zone_id,
                CASE WHEN trip_type=1 THEN 'Street-hail' WHEN trip_type=2 THEN 'Dispatch'
                ELSE 'Unknown' END trip_type,count(*) trips
                FROM read_parquet(?) WHERE lpep_pickup_datetime>=? AND lpep_pickup_datetime<?
                GROUP BY 1,2''',[str(path),start,end]).df()
            q['month']=f'{year}-{month:02d}';records.append(q)
            manifest.append(dict(file=name,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    detail=pd.concat(records,ignore_index=True)
    eligibility=pd.read_csv(ROOT/'results/green_eligibility.csv')
    detail=detail.merge(eligibility[['zone_id','green_pickup_eligibility','green_dispatch_eligibility']],how='left')
    detail['green_pickup_eligibility']=detail.green_pickup_eligibility.fillna(-1)
    detail.to_csv(ROOT/'results/green_trip_type_audit.csv',index=False)
    detail.groupby(['trip_type','green_pickup_eligibility']).trips.sum().reset_index().to_csv(ROOT/'results/green_trip_type_summary.csv',index=False)
    (ROOT/'results/green_raw_sha256.json').write_text(json.dumps(manifest,indent=2))
    rows=[]
    for fleet in ['yellow','green','fhvhv']:
        d=pd.read_parquet(REPO/f'data/processed/hourly_{fleet}.parquet')
        city=d.groupby('pickup_hour').pickups.sum()
        airport=d[d.zone_id.isin([1,132,138])].groupby('pickup_hour').pickups.sum()
        for t in pd.date_range('2023-09-21 13:00','2023-09-24 23:00',freq='h'):
            rows.append(dict(fleet=fleet,time=t,pickups=city.loc[t],previous_week=city.loc[t-pd.Timedelta(hours=168)],airport_pickups=airport.loc[t]))
    pd.DataFrame(rows).to_csv(ROOT/'results/september_gap_audit.csv',index=False)
    print(detail.groupby('trip_type').trips.sum())
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--raw',type=Path,required=True)
    audit(p.parse_args().raw)
