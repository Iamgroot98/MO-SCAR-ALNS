"""Cold comparisons, one-factor/interaction ablations, and shared warm starts."""
from pathlib import Path
from dataclasses import asdict
import argparse,hashlib,json
import numpy as np
from diagnostics import (Config,MAIN_METHODS,ALL_METHODS,run_job,atomic_json,
                         array_hash,code_hash)

def suite_definition(budget=2000,seeds=(6000,6001,6002),instances=((20,120),),
                     methods=ALL_METHODS,warm=False,test_offset=2,warm_sources=None):
    definition=dict(budget=int(budget),seeds=list(seeds),instances=[list(x) for x in instances],
                    methods=list(methods),warm=bool(warm),test_offset=int(test_offset),code_hash=code_hash())
    if warm:
        if warm_sources is None:raise ValueError('Warm suite definition needs its source records')
        eligible=[r for r in warm_sources if r['method'] in ('SA','ILS')
                  and [r['spec']['N'],r['spec']['instance_seed']] in definition['instances']]
        definition['warm_source_job_ids']=sorted(r['job_id'] for r in eligible)
        definition['warm_hash_by_instance']={}
        for N,inst in instances:
            candidates=[r for r in eligible if r['spec']['N']==N and r['spec']['instance_seed']==inst]
            if not candidates:raise ValueError('Missing warm source for an instance')
            definition['warm_hash_by_instance'][f'{N}|{inst}']=array_hash(min(candidates,key=lambda r:r['best_scalar'])['best_x'])
    return definition

def suite_path(output,definition):
    key=hashlib.sha256(json.dumps(definition,sort_keys=True).encode()).hexdigest()[:12]
    return Path(output)/'suites'/f'{"warm" if definition["warm"] else "cold"}_B{definition["budget"]}_{key}.json'

def load_suite(path,expected=None):
    data=json.loads(Path(path).read_text())
    if expected is not None and data['definition']!=expected:
        raise ValueError('Saved suite does not match requested budget/seeds/methods/code. Run the requested suite.')
    if not data.get('complete'):raise ValueError('Suite incomplete; rerun run_suite to continue')
    results=[]
    for p in data['result_files']:
        q=Path(path).resolve().parents[1]/p
        r=json.loads(q.read_text())
        if r['evaluations']!=data['definition']['budget']:raise ValueError('Mixed budgets in suite')
        if r['spec']['code_hash']!=data['definition']['code_hash']:raise ValueError('Mixed code versions in suite')
        if r['method'] not in data['definition']['methods'] or r['spec']['seed'] not in data['definition']['seeds']:
            raise ValueError('Unexpected method or seed in suite')
        if bool(r['spec']['warm_hash'])!=data['definition']['warm']:raise ValueError('Mixed warm/cold results')
        results.append(r)
    expected_count=len(data['definition']['methods'])*len(data['definition']['seeds'])*len(data['definition']['instances'])
    if len(results)!=expected_count or len({r['job_id'] for r in results})!=expected_count:
        raise ValueError('Missing or duplicated jobs in completed suite')
    return results,data

def run_suite(output='results',budget=2000,seeds=(6000,6001,6002),instances=((20,120),),
              methods=ALL_METHODS,warm_sources=None,test_offset=2,progress_seconds=5.,checkpoint_seconds=20.):
    output=Path(output);warm=warm_sources is not None
    definition=suite_definition(budget,seeds,instances,methods,warm,test_offset,warm_sources)
    path=suite_path(output,definition);results=[];files=[]
    for N,inst_seed in instances:
        warm_x=None;source_info=None
        if warm:
            source=[r for r in warm_sources if r['method'] in ('SA','ILS')
                    and r['spec']['N']==N and r['spec']['instance_seed']==inst_seed]
            if not source:raise ValueError('Run SA and ILS cold sources first')
            chosen=min(source,key=lambda r:r['best_scalar'])
            warm_x=np.array(chosen['best_x'],bool)
            source_info=dict(source_job_ids=[r['job_id'] for r in source],
                             selected_job_id=chosen['job_id'],
                             offline_source_evaluations=sum(r['evaluations'] for r in source),
                             source_selection='Lowest training scalar among these SA/ILS results; test scores unused',
                             warm_hash=array_hash(warm_x))
        for seed in seeds:
            for method in methods:
                r=run_job(method,N,inst_seed,seed,Config(budget=budget),output/'jobs',warm_x,
                          inst_seed+test_offset,progress_seconds,checkpoint_seconds)
                results.append(r);files.append('jobs/'+r['job_id']+'.json')
                # Progress manifest is atomic. A rerun loads finished jobs and resumes partial ones.
                atomic_json(path,dict(definition=definition,complete=False,result_files=files,
                                      warm_source_note='Warm phase is diagnostic; its offline source cost is additional.'))
        if warm:
            atomic_json(output/'warm_sources'/f'N{N}_I{inst_seed}_B{budget}.json',source_info)
    source_records=[]
    if warm:
        for N,inst_seed in instances:
            source_records.append(json.loads((output/'warm_sources'/f'N{N}_I{inst_seed}_B{budget}.json').read_text()))
    atomic_json(path,dict(definition=definition,complete=True,result_files=files,
                          warm_sources=source_records,
                          purpose='Exploratory development pilot; no superiority or tuned-parameter claim'))
    return results,path

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--budget',type=int,default=2000)
    p.add_argument('--seeds',type=int,nargs='+',default=[6000,6001,6002])
    p.add_argument('--output',default='results');p.add_argument('--all-instances',action='store_true')
    p.add_argument('--main-only',action='store_true');p.add_argument('--warm',action='store_true')
    args=p.parse_args();inst=((20,120),(30,130),(40,140)) if args.all_instances else ((20,120),)
    methods=MAIN_METHODS if args.main_only else ALL_METHODS
    results,path=run_suite(args.output,args.budget,args.seeds,inst,methods)
    print('Cold suite:',path)
    if args.warm:
        _,wp=run_suite(args.output,args.budget,args.seeds,inst,MAIN_METHODS,warm_sources=results)
        print('Warm diagnostic:',wp)
