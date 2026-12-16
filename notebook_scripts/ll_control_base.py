from pathlib import Path
import sys,copy,json
from textwrap import dedent
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'.venv/notebook_tools'))
import nbformat as nb
from nbclient import NotebookClient
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager
path=next((root/'notebooks').glob('LungLens*.ipynb'))
book=nb.read(path,as_version=4)
key='lunglens_control_v1'
cells=[]
def md(t): cells.append(nb.v4.new_markdown_cell(dedent(t).strip()))
def code(p,t):
    md('**코드의 목적**  '+p)
    cells.append(nb.v4.new_code_cell(dedent(t).strip()))
def execute(extra=None,end=None):
    init=copy.deepcopy(next(c for c in book.cells if c.cell_type=='code'))
    prefix=[init]+([nb.v4.new_code_cell(extra)] if extra else [])
    work=nb.v4.new_notebook(cells=prefix+cells+([nb.v4.new_code_cell(end)] if end else []))
    km=KernelManager(kernel_name='python3',kernel_spec_manager=KernelSpecManager(kernel_dirs=[str(root/'.venv/notebook_kernels')]))
    client=NotebookClient(work,km=km,timeout=600,allow_errors=False,resources={'metadata':{'path':str(root)}},record_timing=True)
    try: client.execute()
    finally:
        if km.has_kernel: km.shutdown_kernel(now=True)
    book.cells.extend(work.cells[len(prefix):len(prefix)+len(cells)])
    if end: return json.loads(''.join(o.text for o in work.cells[-1].outputs if o.output_type=='stream'))
def save():
    tmp=path.with_suffix('.ipynb.tmp')
    nb.write(book,tmp)
    tmp.replace(path)
    print('저장 완료',path,len(book.cells))

