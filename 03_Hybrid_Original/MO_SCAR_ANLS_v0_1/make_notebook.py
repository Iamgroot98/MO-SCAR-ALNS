from pathlib import Path
import nbformat as nbf
P=Path(__file__).resolve().parent
cells=[]
def md(s):cells.append(nbf.v4.new_markdown_cell(s.strip()))
def code(s):cells.append(nbf.v4.new_code_cell(s.strip()))
md('''# MO-SCAR-ANLS v0.1 — implementation walkthrough
**Moshiur Ahmed — ICS 611**

Open the extracted project folder in VS Code, install Microsoft's **Python** and **Jupyter** extensions, select a Python 3.10+ kernel, and run cells from the top. The notebook requires the source files from the ZIP.

This is the adaptive version of the earlier MO-SCAR-LNS proposal: a Pareto/HV archive, scenario/conflict-aware destroy operators, adaptive repair, exact restricted subset repair and annealing acceptance. It runs the unchanged term-paper scheduling model. It does not claim a global optimum or validated algorithm superiority.''')
code('''import sys,subprocess,re
from pathlib import Path
from importlib.metadata import version,PackageNotFoundError
requirements={"numpy":("numpy>=1.24",(1,24)),"scipy":("scipy>=1.10",(1,10)),
              "matplotlib":("matplotlib>=3.9",(3,9)),"pandas":("pandas>=2.0",(2,0))}
missing=[]
for name,(requirement,minimum) in requirements.items():
    try:installed=tuple(int(x) for x in version(name).split(".")[:2])
    except PackageNotFoundError:installed=(0,0)
    if installed<minimum:missing.append(requirement)
if missing:subprocess.check_call([sys.executable,"-m","pip","install",*missing])
import json,copy
import numpy as np
import pandas as pd
from IPython.display import display,Image
ROOT=Path.cwd().resolve()
if not (ROOT/'mo_scar_anls.py').exists():raise FileNotFoundError('Open the extracted project folder in VS Code first.')
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from uowsn import Instance,LAM
from mo_scar_anls import Config,run_hybrid,feasible
from pareto import hypervolume_3d,dominates
print('Python kernel:',sys.executable)
print('Project:',ROOT)''')
md('''## 1. Run correctness tests
The tests check exact 3-D hypervolume against independent box-union calculations, bounded archive behavior, budget edge cases, the exact restricted-repair minimum against an independent enumeration, deterministic search, operator probabilities, warm-archive rescoring and stability constraints.''')
code('''RUN_UNIT_TESTS=True
if RUN_UNIT_TESTS:
    completed=subprocess.run([sys.executable,'-m','unittest','-v','test_hybrid'],cwd=ROOT,
                             stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    print(completed.stdout)
    if completed.returncode:raise RuntimeError('Correctness tests failed')''')
md(r'''## 2. Run a short new search
The default is a 3,000-objective-evaluation **development run** on the small instance. Increase `BUDGET` for a larger run; this is not the 20,000-counter scalar-method benchmark. All initialization and repair trial objectives consume the central counter. Auxiliary diagnostics and post-run verification are separately identified.

Repairs use changing scalar directions while **all feasible evaluated nondominated trials** are offered to the archive. The stored `best_scalar` monitors $(0.4,0.3,0.3)$ separately and is not the sole search objective.''')
code('''RUN_NEW_SEARCH=True
BUDGET=3000
SEED=6000
INSTANCE='small'
INSTANCES={'small':(20,120),'medium':(30,130),'large':(40,140)}
if RUN_NEW_SEARCH:
    instance=Instance(*INSTANCES[INSTANCE])
    config=Config(budget=BUDGET,archive_size=40)
    result=run_hybrid(instance,seed=SEED,config=config)
    assert result['evaluations']==BUDGET
    for entry in result['archive']:
        x=np.asarray(entry['x'],bool)
        assert feasible(instance,x)
        full=instance.full_eval(x,(instance.avail,instance.rate,instance.C))[0]
        assert np.allclose(full,entry['f'],atol=1e-12,rtol=0)
        entry['f_test']=instance.full_eval(x,instance.test)[0].tolist()
    output=ROOT/f'notebook_{INSTANCE}_{SEED}_{BUDGET}.json'
    output.write_text(json.dumps(result))
else:
    saved=json.loads((ROOT/'initial_results.json').read_text())
    result=saved['runs'][f'{INSTANCE}|hybrid|0']
print('Search objective calls:',result['evaluations'])
print('Retained archive:',len(result['archive']))
print('Hypervolume:',result['initial_hypervolume'],'->',result['hypervolume'])
print('Best observed historical scalar:',result['best_scalar'])
print('Exact restricted repairs:',sum(c['components']>0 for c in result['exact_certificates']))
print('Elapsed search seconds (contextual):',result['elapsed'])''')
md('''## 3. Inspect nondominated schedules and progress
The archive is a bounded approximation, not a certified global Pareto front. Dominance/HV use twelve-decimal objective keys to handle numerical ties; full-precision objectives are retained. Lower shortfall, energy and risk are better. Hypervolume uses the fixed reference `(1.05,1.05,1.05)`.

The figure below displays this run directly and writes a PNG to `notebook_outputs/`. Holdout objectives were evaluated after search; they did not guide it.''')
code('''import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT=ROOT/'notebook_outputs';OUT.mkdir(exist_ok=True)
f=np.asarray([e['f'] for e in result['archive']])
table=pd.DataFrame(f,columns=['throughput_shortfall','energy','tail_loss'])
table['assignments']=[int(np.asarray(e['x']).sum()) for e in result['archive']]
display(table)
table.to_csv(OUT/'archive_training_objectives.csv',index=False)
fig,axes=plt.subplots(1,2,figsize=(11,3.8))
scatter=axes[0].scatter(f[:,0],f[:,1],c=f[:,2],vmin=0,vmax=1,cmap='viridis')
axes[0].set(xlabel='Normalized throughput shortfall',ylabel='Normalized energy',title='Retained nondominated approximation')
fig.colorbar(scatter,ax=axes[0],label='Normalized CVaR loss')
axes[1].plot([t['evaluations'] for t in result['trace']],[t['hypervolume'] for t in result['trace']])
axes[1].set(xlabel='Search objective evaluations',ylabel='Training hypervolume',title='This run')
fig.tight_layout();fig.savefig(OUT/'this_run.png',dpi=160);plt.close(fig)
display(Image(filename=str(OUT/'this_run.png')))''')
md('''## 4. Inspect operator adaptation and exact-repair certificates
`operator_history` records selection weights/probabilities at segment boundaries and the final state. Every complete exact certificate identifies its fixed core, sampled addition pool, direction, feasible subset count and selected minimum. The claim is restricted to that pool; seven default components mean at most 128 subset combinations, not exact optimization over the full network.''')
code('''last=result['operator_history'][-1]
for kind in ['destroy','repair']:
    print(kind.upper())
    display(pd.DataFrame(last[kind]).T)
certificates=[c for c in result['exact_certificates'] if c['components']>0]
if certificates:
    certificate=certificates[0]
    display({k:v for k,v in certificate.items() if k!='core_active'})
    print('Fixed-core active assignments:',len(certificate['core_active']))
else:print('No nontrivial exact repair in this run; inspect a larger budget or another seed.')''')
md('''## 5. Review the included initial development study
The saved study uses three seeds per topology at 5,000 search objective calls. It also has three-seed small-instance ablations with fixed selection probabilities or exact repair disabled. These results were used for implementation development. They are **not** an untouched, tuned, adequately powered benchmark; the ablations do not establish superiority of either feature.''')
code('''summary=pd.read_csv(ROOT/'outputs'/'development_summary.csv')
display(summary)
for name in ['hypervolume_progress.png','pareto_examples.png','operator_adaptation.png','exploratory_ablations.png']:
    display(Image(filename=str(ROOT/'outputs'/name)))
print((ROOT/'outputs'/'INITIAL_RESULTS.txt').read_text())''')
md('''## 6. Changed-snapshot and bounded-change API
The stored demonstration preserves directed-link identities, generates new channel/interference scenarios, rebuilds robust conflicts, and warm-starts from the preceding schedule. All retained archive schedules obey the change limit. This demonstrates an API constraint; it is not a live underwater deployment or deadline guarantee.

Set `RUN_NEW_SNAPSHOT=True` to repeat that demonstration. A greedy projection failure under a tight change bound is not an infeasibility proof.''')
code('''saved=json.loads((ROOT/'initial_results.json').read_text())
RUN_NEW_SNAPSHOT=False
if RUN_NEW_SNAPSHOT:
    base=saved['runs']['small|hybrid|0']
    updated=Instance(20,120)
    updated.avail,updated.rate,updated.C=updated.gen(np.random.default_rng(9120),updated.S)
    robust=updated.C.mean(0)>=updated.theta;np.fill_diagonal(robust,False)
    updated.HC=(robust|updated.share).astype(np.int16)
    updated.test=updated.gen(np.random.default_rng(9121),updated.S_test)
    previous=np.asarray(base['best_x'],bool)
    warm=run_hybrid(updated,7000,Config(budget=2000),warm_start=previous,
                    initial_archive=base['archive'],max_changes=12)
    for entry in warm['archive']:assert feasible(updated,np.asarray(entry['x'],bool),previous,12)
else:
    warm=saved['snapshot_demo']['result']
print('Changed-snapshot search objective calls:',warm['evaluations'])
print('Assignment changes:',warm['changes'],'<=',warm['stability_limit'])
print('Retained archive size:',len(warm['archive']))
print('Finished. See README.md and IMPLEMENTATION_NOTES.md for scope and next research steps.')''')
nb=nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'}})
nbf.validate(nb);nbf.write(nb,P/'MO_SCAR_ANLS_VSCode.ipynb');print('Notebook:',len(cells),'cells')
