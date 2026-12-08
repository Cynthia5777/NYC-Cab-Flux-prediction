"""Resume the authorized checklist with at most two model processes.

Run after data/features are built. Existing worker locks prevent duplicate fits.
"""
from pathlib import Path
import os,sys,subprocess,json,hashlib,time,fcntl
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
from part1_data import ROOT,REPO,FLEETS
PYTHON=sys.executable

def command(args,label):
    with (ROOT/f'tmp/{label}.log').open('a') as log:
        subprocess.run([PYTHON,'-u',*map(str,args)],cwd=REPO,stdout=log,stderr=subprocess.STDOUT,check=True)
    print('Completed',label,flush=True)

def worker(fleet,stage):
    target=ROOT/f'results/{"params" if stage=="tune" else "test" if stage=="final" else stage}_{fleet}.{"json" if stage=="tune" else "csv"}'
    expected={'cv':35,'final':10,'learning':21}.get(stage)
    if target.exists() and (stage=='tune' or expected is not None and len(pd.read_csv(target))==expected):return
    command([ROOT/'src/run_pipeline.py','--stage',stage,'--worker',fleet],f'checklist_{stage}_{fleet}')

def freeze_plan():
    with (ROOT/'tmp/freeze.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        params={f:json.loads((ROOT/f'results/params_{f}.json').read_text()) for f in FLEETS}
        catalog=json.loads((ROOT/'results/feature_catalog.json').read_text())
        from datetime import datetime,timezone
        path=ROOT/'results/frozen_plan.json'
        record={'parameters':params,'features':catalog,'selection':'2023 five-fold mean log RMSE excluding six zones',
            'formal_training':'all eligible rows; no cap','tuning_cap':120000,'seed':4525,
            'gap_hours':0,'hour_of_week':'diagnostic only; excluded from formal models','team_input_commit':'ac4ad98',
            'test_context':'2024 excluded from current tuning; historical test archive was examined in earlier project versions'}
        if path.exists():
            old=json.loads(path.read_text());old.pop('frozen_utc');assert old==record,'Frozen choices changed'
        else:
            record['frozen_utc']=datetime.now(timezone.utc).isoformat();path.write_text(json.dumps(record,indent=2))

def queue_a():
    worker('yellow','tune');worker('green','tune')
    for fleet in ['yellow','green']:worker(fleet,'cv')
    command([ROOT/'src/supplementary.py','--fleet','yellow','--stage','solver'],'solver_yellow')
    command([ROOT/'src/supplementary.py','--fleet','yellow','--stage','ablation'],'ablation_yellow')
    freeze_plan()
    for fleet in ['yellow','green']:worker(fleet,'final');worker(fleet,'learning')

def queue_b():
    worker('fhvhv','tune');worker('fhvhv','cv')
    command([ROOT/'src/supplementary.py','--fleet','fhvhv','--stage','solver'],'solver_fhvhv')
    command([ROOT/'src/supplementary.py','--fleet','fhvhv','--stage','ablation'],'ablation_fhvhv')
    while not all((ROOT/f'results/params_{f}.json').exists() for f in FLEETS):time.sleep(10)
    freeze_plan();worker('fhvhv','final');worker('fhvhv','learning')

def main():
    from run_pipeline import check_fingerprint
    check_fingerprint()
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures=[executor.submit(queue_a),executor.submit(queue_b)]
        for f in futures:f.result()
    for stem,out in [('cv','cross_validation'),('test','test_metrics'),('learning','learning_curves')]:
        pd.concat([pd.read_csv(ROOT/f'results/{stem}_{f}.csv') for f in FLEETS]).to_csv(ROOT/f'results/{out}.csv',index=False)
    from part4_evaluation import evaluate_all,special_event_ablation,plot_learning_curves
    evaluate_all();special_event_ablation();plot_learning_curves(pd.read_csv(ROOT/'results/learning_curves.csv'))
    from part5_optimization import run_optimization
    run_optimization()
    # Retrospective annual comparison only after every predictive choice is frozen.
    annual=[]
    for fleet in FLEETS:
        d=pd.read_parquet(REPO/f'data/processed/hourly_{fleet}.parquet',columns=['pickup_hour','pickups'])
        totals=d.groupby(d.pickup_hour.dt.year).pickups.sum()
        annual.append(dict(fleet=fleet,pickups_2023=int(totals.loc[2023]),pickups_2024=int(totals.loc[2024]),growth=totals.loc[2024]/totals.loc[2023]-1))
    pd.DataFrame(annual).to_csv(ROOT/'results/annual_drift.csv',index=False)
    print('CHECKLIST COMPUTATION COMPLETE',flush=True)
if __name__=='__main__':main()
