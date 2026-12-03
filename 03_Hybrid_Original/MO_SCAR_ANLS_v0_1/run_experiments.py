"""Initial validation study; deliberately not a full paper benchmark."""
import os
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[name]='1'
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from dataclasses import asdict
import copy,json,argparse,time,hashlib,sys,platform,scipy
import numpy as np
from uowsn import Instance,LAM
from mo_scar_anls import Config,run_hybrid,feasible

P=Path(__file__).resolve().parent
INSTANCES={'small':(20,120),'medium':(30,130),'large':(40,140)}
def score_final(I,r,previous=None,limit=None):
    for e in r['archive']:
        x=np.asarray(e['x'],bool)
        assert feasible(I,x,previous,limit)
        train=I.full_eval(x,(I.avail,I.rate,I.C))[0];test=I.full_eval(x,I.test)[0]
        assert np.allclose(train,e['f'],atol=1e-12,rtol=0)
        e['f_test']=test.tolist()
    bx=np.asarray(r['best_x'],bool)
    assert feasible(I,bx,previous,limit)
    train=I.full_eval(bx,(I.avail,I.rate,I.C))[0];test=I.full_eval(bx,I.test)[0]
    assert abs(float(LAM@train)-r['best_scalar'])<1e-12
    r['best_f_test']=test.tolist();r['best_scalar_test']=float(LAM@test)
    r['all_final_schedules_verified']=True
    return r

def task(job):
    name,replicate,variant,budget=job;I=Instance(*INSTANCES[name])
    cfg=Config(budget=budget,adaptive=variant!='fixed_weights',exact_enabled=variant!='no_exact')
    r=run_hybrid(I,6000+replicate,cfg)
    score_final(I,r)
    return f'{name}|{variant}|{replicate}',r

def save_json(path,data):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(data));temp.replace(path)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--budget',type=int,default=5000)
    ap.add_argument('--runs',type=int,default=3);ap.add_argument('--workers',type=int,default=4)
    ap.add_argument('--output',default='initial_results.json');args=ap.parse_args()
    out=P/args.output
    code=hashlib.sha256(b''.join((P/f).read_bytes() for f in ['uowsn.py','aco.py','pareto.py','mo_scar_anls.py'])).hexdigest()
    cfg=dict(budget=args.budget,runs=args.runs,code_sha256=code)
    results=json.load(open(out)) if out.exists() else dict(config=cfg,runs={},environment=dict(python=sys.version,platform=platform.platform(),numpy=np.__version__,scipy=scipy.__version__))
    if results['config']!=cfg:raise ValueError('Existing checkpoint differs; choose another --output filename')
    jobs=[(n,r,'hybrid',args.budget) for n in INSTANCES for r in range(args.runs)]
    jobs += [('small',r,v,args.budget) for v in ['fixed_weights','no_exact'] for r in range(args.runs)]
    jobs=[j for j in jobs if f'{j[0]}|{j[2]}|{j[1]}' not in results['runs']]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for f in as_completed([pool.submit(task,j) for j in jobs]):
            key,r=f.result();results['runs'][key]=r;save_json(out,results)
            print(key,'calls',r['evaluations'],'archive',len(r['archive']),'HV',round(r['hypervolume'],6),
                  'best scalar',round(r['best_scalar'],6),'seconds',round(r['elapsed'],1),'done',len(results['runs']),flush=True)
    # One snapshot-change demonstration with preserved link identities.
    baseline=results['runs']['small|hybrid|0'];I=Instance(20,120);updated=copy.deepcopy(I)
    updated.avail,updated.rate,updated.C=updated.gen(np.random.default_rng(9120),updated.S)
    robust=updated.C.mean(0)>=updated.theta;np.fill_diagonal(robust,False)
    updated.HC=(robust|updated.share).astype(np.int16)
    updated.test=updated.gen(np.random.default_rng(9121),updated.S_test)
    previous=np.asarray(baseline['best_x'],bool);limit=12
    warm=run_hybrid(updated,7000,Config(budget=2000),warm_start=previous,
                    initial_archive=baseline['archive'],max_changes=limit)
    score_final(updated,warm,previous,limit)
    results['snapshot_demo']=dict(result=warm,previous_x=previous.astype(int).tolist(),scenario_seed=9120,
                                  test_seed=9121,max_changes=limit,topology='small: unchanged candidate links')
    save_json(out,results)
    print('Snapshot demo: changes',warm['changes'],'<=',limit,'HV',round(warm['hypervolume'],6),flush=True)
    print('COMPLETED',len(results['runs']),'initial trials + one changed-snapshot demonstration.',flush=True)
