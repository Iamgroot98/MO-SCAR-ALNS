"""Audit saved schedules/objectives/archives without repeating optimizer runs."""
from pathlib import Path
import json,hashlib,copy,itertools,argparse
import numpy as np
from uowsn import Instance,LAM
from mo_scar_anls import feasible
from pareto import hypervolume_3d,dominates
P=Path(__file__).resolve().parent
ap=argparse.ArgumentParser();ap.add_argument('--input',default='initial_results.json');args=ap.parse_args()
R=json.load(open(P/args.input));count=0

def audit(I,r,reference=None,limit=None):
    global count
    assert r['evaluations']==r['config']['budget']
    assert len(r['archive'])<=r['config']['archive_size']
    f=[]
    for item in r['archive']:
        x=np.asarray(item['x'],bool)
        assert feasible(I,x,reference,limit)
        train=I.full_eval(x,(I.avail,I.rate,I.C))[0];test=I.full_eval(x,I.test)[0]
        assert np.allclose(train,item['f'],atol=1e-12,rtol=0)
        assert np.allclose(test,item['f_test'],atol=1e-12,rtol=0)
        f.append(np.round(item['f'],12));count+=1
    for a,b in itertools.permutations(f,2):assert not dominates(a,b)
    assert abs(hypervolume_3d(f,r['reference_point'])-r['hypervolume'])<1e-12
    assert np.all(np.diff([t['hypervolume'] for t in r['trace']])>=-1e-12)
    assert np.all(np.diff([t['best_scalar'] for t in r['trace']])<=1e-12)
    x=np.asarray(r['best_x'],bool);assert feasible(I,x,reference,limit)
    assert abs(float(LAM@I.full_eval(x,(I.avail,I.rate,I.C))[0])-r['best_scalar'])<1e-12
    assert abs(float(LAM@I.full_eval(x,I.test)[0])-r['best_scalar_test'])<1e-12
    # Initialization and every iteration account for the complete search budget.
    assert r['trace'][0]['evaluations']+sum(v['objective_calls'] for v in r['iterations'])==r['evaluations']

instances={n:Instance(N,seed) for n,(N,seed) in {'small':(20,120),'medium':(30,130),'large':(40,140)}.items()}
for key,r in R['runs'].items():audit(instances[key.split('|')[0]],r)
if 'snapshot_demo' in R:
    demo=R['snapshot_demo'];I=copy.deepcopy(instances['small'])
    I.avail,I.rate,I.C=I.gen(np.random.default_rng(demo['scenario_seed']),I.S)
    robust=I.C.mean(0)>=I.theta;np.fill_diagonal(robust,False);I.HC=(robust|I.share).astype(np.int16)
    I.test=I.gen(np.random.default_rng(demo['test_seed']),I.S_test)
    audit(I,demo['result'],np.asarray(demo['previous_x'],bool),demo['max_changes'])
code=hashlib.sha256(b''.join((P/f).read_bytes() for f in ['uowsn.py','aco.py','pareto.py','mo_scar_anls.py'])).hexdigest()
assert code==R['config']['code_sha256']
print('PASS:',len(R['runs']),'development trials + snapshot demo;',count,'archive schedules, scalar monitors, held-out scores, nondominance, HV, source hash and budgets independently audited.')
