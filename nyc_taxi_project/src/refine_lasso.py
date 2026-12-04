"""Refresh Lasso tuning after enabling the equivalent Gram-design solver."""
import json,gc
import pandas as pd
from part3_models import *

early=ROOT/'tmp/training_only'
catalog=json.loads((early/'data/processed/feature_catalog.json').read_text())
for fleet in FLEETS:
    frame=pd.read_parquet(early/f'data/processed/features_{fleet}.parquet')
    frame=frame[frame.eligible].reset_index(drop=True)
    train=frame[frame.time<'2023-06-01'];valid=frame[(frame.time>='2023-06-01')&(frame.time<'2023-07-01')]
    cols=catalog[fleet]['combined'];scale=mase_scale(train);records=[]
    for alpha in [.0001,.001,.01,.1]:
        model,info=fit_model('Lasso',train,cols,{'alpha':alpha},TUNE_CAP)
        p=predict_model(model,'Lasso',valid,cols)
        record=dict(fleet=fleet,model='Lasso',variant=str(alpha),parameters=json.dumps({'alpha':alpha}),**metrics(valid.pickups,p,scale),**info)
        records.append(record);print(record,flush=True);del model;gc.collect()
    table=pd.read_csv(ROOT/f'results/tuning_{fleet}.csv');table=table[table.model!='Lasso']
    pd.concat([table,pd.DataFrame(records)],ignore_index=True).to_csv(ROOT/f'results/tuning_{fleet}.csv',index=False)
    path=ROOT/f'results/params_{fleet}.json';params=json.loads(path.read_text())
    params['Lasso']=json.loads(pd.DataFrame(records).sort_values('MAE').iloc[0].parameters)
    path.write_text(json.dumps(params,indent=2));print('Updated',fleet,params['Lasso'],flush=True)
