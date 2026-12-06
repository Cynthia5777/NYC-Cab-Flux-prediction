"""Package the unified project together with its canonical source/data dependencies."""
from pathlib import Path
import zipfile,json,hashlib
ROOT=Path(__file__).resolve().parents[1]
REPO=ROOT.parent
required=['NYC_Taxi_Project.ipynb','NYC_Taxi_Report.docx','NYC_Taxi_Report.pdf','README_中文.md','CHECKLIST.md','requirements.txt']
files=[ROOT/n for n in required]
for n in files:assert n.is_file(),n
for folder,pattern in [('src','*.py'),('figures','*.png'),('results','*.csv'),('results','*.json'),
                       ('data/examples','*'),('data/external','*.json'),('data/external','README.md')]:
    files.extend(p for p in (ROOT/folder).glob(pattern) if p.is_file())
files.extend([ROOT/'data/download_manifest.json',ROOT/'reference/project_brief.pdf',REPO/'README.md',REPO/'requirements.txt',REPO/'data/README.md'])
files.extend((REPO/'data/external').glob('*.zip'))
files.extend((REPO/'data/external').glob('*.md'))
files.extend((REPO/'notebooks').glob('*.ipynb'));files.extend((REPO/'nyc_flux').glob('*.py'));files.extend((REPO/'scripts').rglob('*.py'))
files.extend(p for folder in ['reports/feature_engineering','results/linear','scripts/eda'] for p in (REPO/folder).rglob('*') if p.is_file() and p.suffix in ['.md','.csv','.json','.png','.tex','.pdf'])
files.extend(p for p in (REPO/'data/processed').iterdir() if p.is_file())
manifest=[]
archive=ROOT/'NYC_Taxi_Submission.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for p in sorted(set(files)):
        rel=p.relative_to(REPO).as_posix();z.write(p,'NYC-Cab-Flux-prediction/'+rel)
        manifest.append(dict(file=rel,bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    z.writestr('NYC-Cab-Flux-prediction/PACKAGE_CONTENTS.json',json.dumps(manifest,indent=2))
print('Packaged',len(manifest),'files;',round(archive.stat().st_size/1e6,1),'MB')
