"""Create a compact hand-in archive; keep bulk data and model caches local."""
from pathlib import Path
import zipfile,json,hashlib

ROOT=Path(__file__).resolve().parents[1]
required=['NYC_Taxi_Project.ipynb','NYC_Taxi_Report.docx','NYC_Taxi_Report.pdf','README_中文.md','requirements.txt']
for name in required:assert (ROOT/name).is_file(),name
files=[ROOT/name for name in required]
files+=list((ROOT/'src').glob('*.py'))+list((ROOT/'figures').glob('*.png'))
files+=list((ROOT/'results').glob('*.csv'))+list((ROOT/'results').glob('*.json'))
files+=[ROOT/'data/download_manifest.json',ROOT/'data/external/taxi_zone_lookup.csv',ROOT/'reference/project_brief.pdf']
manifest=[]
archive=ROOT/'NYC_Taxi_Submission.zip'
with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for p in sorted(set(files)):
        relative=p.relative_to(ROOT).as_posix()
        z.write(p,arcname=f'nyc_taxi_project/{relative}')
        manifest.append({'file':relative,'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
    z.writestr('nyc_taxi_project/PACKAGE_CONTENTS.json',json.dumps(manifest,indent=2))
print('Compact archive',archive,round(archive.stat().st_size/1e6,2),'MB')
print('Raw monthly files, feature matrices, per-row predictions and fitted model caches remain in the local project folder.')
