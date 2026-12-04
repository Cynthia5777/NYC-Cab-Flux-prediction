"""Download canonical raw inputs using the team's root script (about 13 GB)."""
from pathlib import Path
import subprocess,sys
ROOT=Path(__file__).resolve().parents[2]
if __name__=='__main__':
    subprocess.run([sys.executable,str(ROOT/'scripts/download_tlc.py'),'--out',str(ROOT/'data/raw'),
        '--start','2023-01','--end','2024-12','--services','yellow','green','fhvhv'],check=True,cwd=ROOT)
