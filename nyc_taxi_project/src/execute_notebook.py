"""Execute every notebook cell using the project environment and preserve outputs."""
from pathlib import Path
import json,os,sys
import nbformat
from nbclient import NotebookClient
from jupyter_client.kernelspec import KernelSpecManager

ROOT=Path(__file__).resolve().parents[1]
os.environ['JUPYTER_PATH']=str(ROOT/'.jupyter')
os.environ['JUPYTER_RUNTIME_DIR']=str(ROOT/'.jupyter/runtime')
os.environ['IPYTHONDIR']=str(ROOT/'.ipython')
os.environ['XDG_CACHE_HOME']=str(ROOT/'.cache')
os.environ['MPLCONFIGDIR']=str(ROOT/'.mplconfig')
kernel=ROOT/'.jupyter/kernels/project-python';kernel.mkdir(parents=True,exist_ok=True)
(kernel/'kernel.json').write_text(json.dumps({'argv':[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],
    'display_name':'NYC Taxi Project','language':'python'}))
path=ROOT/('tmp/kernel_smoke.ipynb' if '--smoke' in sys.argv else 'NYC_Taxi_Project.ipynb')
notebook=nbformat.read(path,as_version=4)
client=NotebookClient(notebook,timeout=7200,kernel_name='project-python',resources={'metadata':{'path':str(ROOT)}},allow_errors=False)
client.execute()
notebook.metadata.kernelspec={'display_name':'Python 3','language':'python','name':'python3'}
nbformat.write(notebook,path)
print('Executed all',len([c for c in notebook.cells if c.cell_type=='code']),'code cells without errors')
