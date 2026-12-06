"""Person 2: adapter around nyc_flux; one feature definition for the whole team."""
import sys,json,gc
import numpy as np
import pandas as pd
from part1_data import ROOT,REPO,FLEETS,BOROUGHS
sys.path.insert(0,str(REPO))
from nyc_flux import features as team
WEATHER_TYPES=team.WEATHER_TYPES
WMO_GROUP=team._WMO_GROUP

def build_features():
    catalog={}
    eligibility=pd.read_csv(ROOT/'results/green_eligibility.csv').set_index('zone_id')
    for fleet in FLEETS:
        f=team.build_features(fleet,cross_with="default",cache=False).rename(columns={'ts':'time','zone_id':'zone','y':'target_log'})
        f['borough']=pd.Categorical(f.borough,categories=BOROUGHS).codes.astype('int8')
        f['eligible']=f.target_log.notna() & f.lag_168.notna() & ~f.is_dst_anomaly
        f['hour_of_week']=(f.dow*24+f.hour).astype('int16')
        f['seasonal_count']=np.expm1(f.lag_168)
        f['dropoffs_lag1']=np.expm1(f.drop_lag_1)
        hours=pd.DatetimeIndex(f.time.unique())
        own_flag=team._reads_gap(team.gap_mask(fleet,hours),weekly=True)
        if fleet in team.CONGESTION_SERVICES:
            zones=pd.read_csv(REPO/'data/processed/zones.csv').set_index('zone_id')
            ids=np.sort(f.zone.unique())
            f['own_zone_rel_speed']=team._zone_rel_speed(REPO/'data/processed',hours,ids,zones.loc[ids,'borough'],services=(fleet,))
            own_flag |= team.congestion_reads_gap((fleet,),hours)
        f['own_imputed']=np.repeat(own_flag.astype('int8'),f.zone.nunique())
        rename={'zone_id':'zone'}
        combined=[rename.get(c,c) for c in team.feature_columns(team.DEFAULT_GROUPS+['cross'])]
        own=[rename.get(c,c) for c in team.feature_columns(exclude=('cross',))]
        own=['own_imputed' if c=='imputed' else 'own_zone_rel_speed' if c=='zone_rel_speed' else c for c in own if c!='zone_rel_speed' or fleet in team.CONGESTION_SERVICES]
        if fleet=='green':
            for c in ['green_pickup_eligibility','green_dispatch_eligibility']:
                f[c]=f.zone.map(eligibility[c]).astype('int8');combined.append(c);own.append(c)
        combined=own+[c for c in combined if c.startswith('x_')]+['imputed']
        catalog[fleet]={'combined':combined,'own':own,'target':'log1p(pickups)','rows':len(f),
            'eligible_rows':int(f.eligible.sum()),'cross_service':team.DEFAULT_CROSS[fleet], 'main':own, 'event_augmented':own+list(team.SPECIAL_EVENT_COLUMNS)}
        f.to_parquet(ROOT/f'data/processed/features_{fleet}.parquet',index=False)
        if fleet=='yellow':
            f[(f.zone==161)&(f.time>='2023-01-08')&(f.time<'2023-01-11')].to_csv(ROOT/'data/examples/features_yellow_zone161.csv',index=False)
        print('Unified features',fleet,len(f),int(f.eligible.sum()),flush=True)
        del f;gc.collect()
    for folder in ['data/processed','results']:
        (ROOT/folder/'feature_catalog.json').write_text(json.dumps(catalog,indent=2))
    return catalog
if __name__=='__main__':build_features()
