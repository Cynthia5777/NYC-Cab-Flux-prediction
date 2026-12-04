"""Use already-complete 2023 inputs while 2024 downloads continue.

Only the preprocessing workspace is separate. June tuning uses exactly the same
2023 rows/features/seed as the full pipeline; no future observations are used.
"""
from pathlib import Path
import json,shutil
import pandas as pd
import part2_features as features
import part3_models as models
from part1_data import ROOT,FLEETS,START

early=ROOT/'tmp/training_only'
(early/'data/processed').mkdir(parents=True,exist_ok=True)
(early/'results').mkdir(exist_ok=True)
if not (early/'data/external').exists(): (early/'data/external').symlink_to(ROOT/'data/external',target_is_directory=True)
lookup=pd.read_csv(ROOT/'data/external/taxi_zone_lookup.csv')
lookup=lookup[lookup.Borough.isin(['Manhattan','Brooklyn','Queens','Bronx','Staten Island'])]
lookup.to_csv(early/'data/processed/zones.csv',index=False)
zones=sorted(lookup.LocationID.tolist())
index=pd.MultiIndex.from_product([pd.date_range(START,'2024-01-01',freq='h',inclusive='left'),zones],names=['time','zone'])
for fleet in FLEETS:
    cache=ROOT/'data/processed/monthly'
    pu=pd.concat([pd.read_parquet(cache/f'{fleet}_tripdata_2023-{m:02d}_pu.parquet') for m in range(1,13)]).groupby(['time','zone']).pickups.sum()
    do=pd.concat([pd.read_parquet(cache/f'{fleet}_tripdata_2023-{m:02d}_do.parquet') for m in range(1,13)]).groupby(['time','zone'])[['dropoffs','duration_sum','duration_n']].sum()
    panel=pd.DataFrame(index=index).join(pu).join(do).fillna(0).reset_index()
    for c in ['pickups','dropoffs','duration_n']:panel[c]=panel[c].astype('int32')
    panel['duration_sum']=panel.duration_sum.astype('float32')
    panel.to_parquet(early/f'data/processed/hourly_{fleet}.parquet',index=False)
features.ROOT=early
catalog=features.build_features()
for fleet in FLEETS:
    choice=ROOT/f'results/params_{fleet}.json'
    if choice.exists():continue
    frame=pd.read_parquet(early/f'data/processed/features_{fleet}.parquet')
    frame=frame[frame.eligible].reset_index(drop=True)
    params=models.tune_models(frame,catalog[fleet]['combined'],fleet)
    choice.write_text(json.dumps(params,indent=2))
    print('Saved June parameters',fleet,flush=True)
print('TRAINING-ONLY TUNING COMPLETE',flush=True)
