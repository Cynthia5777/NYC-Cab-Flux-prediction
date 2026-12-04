"""Run each stage with checkpoints. Use --watch to aggregate while downloads finish."""
import time,json,argparse
from pathlib import Path
import pandas as pd
from part1_data import ROOT,aggregate_month,prepare_data

def watch_downloads():
    lookup=pd.read_csv(ROOT/'data/external/taxi_zone_lookup.csv')
    zones=sorted(lookup[lookup.Borough.isin(['Manhattan','Brooklyn','Queens','Bronx','Staten Island'])].LocationID.tolist())
    cache=ROOT/'data/processed/monthly';cache.mkdir(exist_ok=True)
    while True:
        files=sorted((ROOT/'data/raw').glob('*.parquet'))
        for path in files:
            stem=path.stem
            p=cache/f'{stem}_pu.parquet';d=cache/f'{stem}_do.parquet';a=cache/f'{stem}.json'
            if p.exists() and d.exists() and a.exists():continue
            pu,do,audit=aggregate_month(path,zones)
            pu.to_parquet(p,index=False);do.to_parquet(d,index=False)
            a.write_text(json.dumps(audit,default=int))
            print('Aggregated',stem,flush=True)
        if len(files)==72:break
        time.sleep(10)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--watch',action='store_true');parser.add_argument('--stage',default='all')
    args=parser.parse_args()
    if args.watch:watch_downloads()
    if args.stage in ['all','data']:prepare_data()
    if args.stage in ['all','features']:
        from part2_features import build_features
        build_features()
    if args.stage in ['all','resume','models']:
        from part3_models import train_all
        train_all()
    if args.stage in ['all','resume','evaluation']:
        from part4_evaluation import evaluate_all,learning_curves
        evaluate_all();learning_curves()
    if args.stage in ['all','resume','optimization']:
        from part5_optimization import run_optimization
        run_optimization()
    print('PIPELINE COMPLETE',flush=True)

if __name__=='__main__':main()
