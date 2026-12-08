"""Record the canonical input and implementation fingerprints for this study."""
import hashlib,json,platform,sys,importlib.metadata,subprocess
from pathlib import Path
from datetime import datetime,timezone
from part1_data import ROOT,REPO
files=list((REPO/'nyc_flux').glob('*.py'))+list((ROOT/'src').glob('*.py'))
files += list((REPO/'scripts').rglob('*.py'))
record={'created_utc':datetime.now(timezone.utc).isoformat(),'team_input_commit':subprocess.check_output(['git','rev-parse','ac4ad98'],cwd=REPO,text=True).strip(),
    'python':sys.version,'platform':platform.platform(),'max_concurrent_model_jobs':2,'default_service_jobs':1,'model_threads':3,
    'training_cap':None,'tuning_cap':120000,'seed':4525,
    'packages':{name:importlib.metadata.version(name) for name in ['numpy','pandas','scipy','scikit-learn','xgboost','duckdb','pyarrow','matplotlib','nbformat','python-docx']},
    'source_sha256':{p.relative_to(REPO).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
    'input_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (REPO/'data/processed').iterdir() if p.is_file()},
    'zone_geometry_sha256':hashlib.sha256((REPO/'data/external/taxi_zones.zip').read_bytes()).hexdigest(),
    'notes':['Canonical team inputs at pinned commit; root feature patch repairs completion-source gaps and permits service-specific congestion.',
             '2024 is excluded from fitting and hyperparameter selection; inherited feature design is not an independent external validation.',
             'Raw trip files and archived weather are retrospective inputs; streaming availability is an offline assumption.']}
(ROOT/'results/environment.json').write_text(json.dumps(record,indent=2))
print('Recorded environment, code and input hashes')
