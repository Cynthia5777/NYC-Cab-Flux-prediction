"""Person 1: reuse and audit the team's canonical hourly panels."""
from pathlib import Path
import os, json, hashlib, sys
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
FLEETS = ['yellow', 'green', 'fhvhv']
START, END = pd.Timestamp('2023-01-01'), pd.Timestamp('2025-01-01')
BOROUGHS = ['Bronx','Brooklyn','EWR','Manhattan','Queens','Staten Island']
SOURCE = 'https://www.nyc.gov/assets/tlc/downloads/pdf/SHL_Pilot_Resolution_05_03_2023.pdf'

def green_eligibility(zones):
    """Conservative subset, NOT a complete legal map. -1 means unresolved.

    Manhattan zones require boundary geometry, so none is assumed ineligible.
    EWR requires separate jurisdictional rules. Airport dispatch permissions are
    not inferred from the street-hail ban. No records are deleted by this map.
    """
    out=zones[['zone_id','borough','zone']].copy()
    outer=out.borough.isin(['Bronx','Brooklyn','Queens','Staten Island'])
    airport=out.zone_id.isin([132,138])
    out['green_pickup_eligibility']=np.where(outer & ~airport,1,np.where(airport,0,-1))
    out['green_dispatch_eligibility']=np.where(outer & ~airport,1,-1)
    out['green_dispatch_subset']=(out.green_pickup_eligibility==1) & ~out.zone_id.isin([2,103,104,105,110,199])
    out['reason']=np.where(outer & ~airport,'Outer borough, outside JFK/LGA',
        np.where(airport,'Street hail excluded; dispatch requires separate checks',
        'Manhattan boundary or EWR jurisdiction not resolved at zone level'))
    out['source']=SOURCE
    return out

def prepare_data():
    for d in ['data/processed','data/examples','data/external','results','figures','tmp']:
        (ROOT/d).mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(REPO))
    from nyc_flux.calendar_events import event_flags,HOLIDAY_COLUMNS
    days=pd.date_range('2023-01-01','2024-12-31',freq='D')
    calendar=event_flags(days)
    calendar.index.name='date'
    calendar.to_csv(ROOT/'results/calendar_dates.csv')
    calendar[HOLIDAY_COLUMNS].sum().rename('days').to_csv(ROOT/'results/holiday_counts.csv')
    source=REPO/'data/processed'
    zones=pd.read_csv(source/'zones.csv').sort_values('zone_id')
    zones.rename(columns={'zone_id':'LocationID','borough':'Borough'}).to_csv(ROOT/'data/processed/zones.csv',index=False)
    eligibility=green_eligibility(zones)
    eligibility.to_csv(ROOT/'results/green_eligibility.csv',index=False)
    np.savez_compressed(ROOT/'data/processed/spatial.npz',zones=zones.zone_id.to_numpy(),
        distance=cdist(zones[['centroid_x','centroid_y']].to_numpy()*0.0003048,
                       zones[['centroid_x','centroid_y']].to_numpy()*0.0003048))
    records=[]
    for fleet in FLEETS:
        path=source/f'hourly_{fleet}.parquet'
        df=pd.read_parquet(path)
        assert len(df)==17544*263 and not df.duplicated(['pickup_hour','zone_id']).any()
        df.rename(columns={'pickup_hour':'time','zone_id':'zone'}).to_parquet(ROOT/f'data/processed/hourly_{fleet}.parquet',index=False)
        records.append(dict(fleet=fleet,zone_hours=len(df),zones=df.zone_id.nunique(),
            valid_pickups=int(df.pickups.sum()),bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    audit=pd.DataFrame(records);audit.to_csv(ROOT/'results/data_audit.csv',index=False)
    manifest={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in source.iterdir() if p.is_file()}
    (ROOT/'results/input_sha256.json').write_text(json.dumps(manifest,indent=2))
    return audit

if __name__=='__main__': prepare_data()
