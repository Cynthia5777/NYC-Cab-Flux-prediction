"""Record the canonical input and implementation fingerprints for this study."""
import hashlib,json,platform,sys,importlib.metadata,subprocess
from pathlib import Path
from datetime import datetime,timezone
from part1_data import ROOT,REPO
files=list((REPO/'nyc_flux').glob('*.py'))+list((ROOT/'src').glob('part*.py'))
files += [REPO/'scripts/tlc_clean.py',REPO/'scripts/aggregate_hourly.py',REPO/'scripts/aggregate_dropoff_speed.py']
record={'created_utc':datetime.now(timezone.utc).isoformat(),'team_input_commit':'ce629cabae87814a168e227fd0980ac1d0ab1790',
    'python':sys.version,'platform':platform.platform(),'max_concurrent_jobs_observed':3,'default_service_jobs':2,'model_threads':3,
    'training_cap':250000,'tuning_cap':120000,'seed':4525,
    'packages':{name:importlib.metadata.version(name) for name in ['numpy','pandas','scipy','scikit-learn','xgboost','duckdb','pyarrow','matplotlib','nbformat','python-docx']},
    'source_sha256':{p.relative_to(REPO).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
    'input_sha256':json.loads((ROOT/'results/input_sha256.json').read_text()),
    'notes':['Canonical team inputs at pinned commit; root feature patch repairs completion-source gaps and permits service-specific congestion.',
             '2024 is excluded from fitting and hyperparameter selection; inherited feature design is not an independent external validation.',
             'Raw trip files and archived weather are retrospective inputs; streaming availability is an offline assumption.']}
(ROOT/'results/environment.json').write_text(json.dumps(record,indent=2))
print('Recorded environment, code and input hashes')
