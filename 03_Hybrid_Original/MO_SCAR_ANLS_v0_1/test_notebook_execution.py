from pathlib import Path
import os,nbformat
from IPython.core.interactiveshell import InteractiveShell
P=Path(__file__).resolve().parent;os.chdir(P)
n=nbformat.read(P/'MO_SCAR_ANLS_VSCode.ipynb',as_version=4);nbformat.validate(n)
shell=InteractiveShell.instance()
for i,c in enumerate(n.cells):
    if c.cell_type!='code':continue
    print('RUN CELL',i+1,flush=True)
    result=shell.run_cell(c.source,store_history=True)
    if not result.success:raise RuntimeError(f'Notebook cell {i+1} failed') from (result.error_in_exec or result.error_before_exec)
print('PASS: all notebook code cells, including tests and a fresh 3,000-evaluation search, executed successfully.')
