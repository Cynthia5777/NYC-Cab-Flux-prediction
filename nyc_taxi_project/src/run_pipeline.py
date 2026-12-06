"""Run/restart independent service jobs, then assemble the unified study."""
import argparse,subprocess,sys,json,hashlib,fcntl
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd
from part1_data import ROOT,FLEETS

def check_fingerprint():
    """Refuse to mix checkpoint results from different code or canonical inputs."""
    repo=ROOT.parent
    sources=list((repo/'nyc_flux').glob('*.py'))+list((ROOT/'src').glob('part*.py'))
    inputs=[p for p in (repo/'data/processed').iterdir() if p.is_file()]
    fingerprint={p.relative_to(repo).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sources+inputs}
    path=ROOT/'results/experiment_fingerprint.json'
    if path.exists() and json.loads(path.read_text()) != fingerprint:
        raise RuntimeError('Inputs/code changed: archive the old results directory and rerun --stage all; stale checkpoints cannot be reused.')
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(fingerprint,indent=2))

def parallel_stage(stage,jobs):
    def run(fleet):
        path=ROOT/f'tmp/{stage}_{fleet}.log'
        with path.open('w') as log:
            subprocess.run([sys.executable,'-u',__file__,'--stage',stage,'--worker',fleet],
                           stdout=log,stderr=subprocess.STDOUT,check=True)
        print('Completed',stage,fleet,flush=True)
    with ThreadPoolExecutor(max_workers=jobs) as executor:
        list(executor.map(run,FLEETS))
    if stage in ['models','tune','cv','final']:
        for src,dst in [('cv','cross_validation'),('test','test_metrics')]:
            paths=[ROOT/f'results/{src}_{f}.csv' for f in FLEETS]
            if all(p.exists() for p in paths):pd.concat([pd.read_csv(p) for p in paths]).to_csv(ROOT/f'results/{dst}.csv',index=False)
    else:
        from part4_evaluation import plot_learning_curves
        table=pd.concat([pd.read_csv(ROOT/f'results/learning_{f}.csv') for f in FLEETS])
        table.to_csv(ROOT/'results/learning_curves.csv',index=False);plot_learning_curves(table)

def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',default='all',choices=['all','data','features','models','evaluation','learning','optimization','resume','tune','cv','final'])
    p.add_argument('--jobs',type=int,default=1,choices=[1,2,3]);p.add_argument('--worker',choices=FLEETS)
    args=p.parse_args();stage=args.stage
    if args.worker:
        # Separate processes may resume the same service; never duplicate a fit.
        with (ROOT/f'tmp/{stage}_{args.worker}.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if stage in ['models','tune','cv','final']:
                from part3_models import train_all
                train_all([args.worker],aggregate=False,phase='all' if stage=='models' else stage)
            elif stage=='learning':
                from part4_evaluation import learning_curves
                learning_curves([args.worker],aggregate=False)
            else:raise ValueError('Worker requires models or learning stage')
        return
    if stage in ['all','data']:
        from part1_data import prepare_data
        prepare_data()
    if stage in ['all','features']:
        from part2_features import build_features
        build_features()
    if stage in ['all','resume','models','tune','cv','final']:
        check_fingerprint()
        for phase in (['tune','cv','final'] if stage in ['all','resume','models'] else [stage]):
            parallel_stage(phase,args.jobs)
    if stage in ['all','resume','evaluation']:
        from part4_evaluation import evaluate_all,special_event_ablation
        evaluate_all();special_event_ablation()
    if stage in ['all','resume','evaluation','learning']:parallel_stage('learning',args.jobs)
    if stage in ['all','resume','optimization']:
        from part5_optimization import run_optimization
        run_optimization()
    print('PIPELINE COMPLETE',flush=True)
if __name__=='__main__':main()
