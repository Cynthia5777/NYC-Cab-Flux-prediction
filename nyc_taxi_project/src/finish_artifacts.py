"""Build and execute presentation artifacts after the full experiment finishes.

Use the study Python for figures/notebook; optionally pass bundled document Python.
PDF rendering is a separate step so the rendered pages can be reviewed before delivery.
"""
import argparse,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser();p.add_argument('--document-python',default=sys.executable);a=p.parse_args()
    commands=[(sys.executable,'record_run.py',[]),(sys.executable,'export_examples.py',[]),
        (sys.executable,'build_notebook.py',[]),(sys.executable,'execute_notebook.py',[]),
        (sys.executable,'build_report.py',['--figures-only']),
        (a.document_python,'build_report.py',['--skip-figures']),
        (sys.executable,'verify_project.py',['--completed'])]
    for python,script,args in commands:
        print('Running',script,' '.join(args),flush=True)
        subprocess.run([python,str(ROOT/'src'/script),*args],cwd=ROOT.parent,check=True)
    print('Artifacts built; render and inspect the final report before packaging.',flush=True)
if __name__=='__main__':main()
