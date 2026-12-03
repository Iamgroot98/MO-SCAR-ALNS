"""Matched diagnostics. Original model/operators are retained; accounting is shared.

Checkpoints are complete Python states at iteration/generation boundaries.
Only load checkpoints created locally by this package.
"""
from dataclasses import dataclass,asdict,replace
from pathlib import Path
import hashlib,json,math,os,pickle,time
import numpy as np
from uowsn import Instance,State,LAM,tweak,revert,kick
from ga_operators import clone,crossover
from aco import BatchEvaluator
from pareto import ParetoArchive,hypervolume_3d
from original_hybrid import (DESTROY,REPAIR,destroy_solution,greedy_repair,
                             exact_subset_repair)

VERSION='matched-diagnostics-1.0'
MAIN_METHODS=('SA','ILS','GA','MO_original')
ALL_METHODS=MAIN_METHODS+('MO_balanced','MO_uniform','MO_low_floor',
                        'MO_reward10','MO_low_floor_reward10','MO_no_exact','MO_scalar')

@dataclass
class Config:
    budget:int=2000
    archive_size:int=40
    initial_solutions:int=8
    max_destroy:int=8
    removal_fraction:float=.25
    candidate_pool:int=20
    greedy_steps:int=4
    exact_components:int=7
    segment:int=20
    reaction:float=.2
    exploration:float=.1
    restart_probability:float=.25
    temperature_start:float=.01
    temperature_end:float=.0001
    log_every:int=100
    adaptive:bool=True
    exact_enabled:bool=True
    validate_evaluations:bool=False
    weight_floor:float=.05
    reward_scale:float=1.
    historical_probability:float=.1
    sa_start:float=.002
    sa_end:float=1e-5
    ils_cycles:int=5
    ils_start:float=.0003
    ils_end:float=1e-5
    ils_kick:float=.3
    ga_population:int=40
    ga_tournament:int=3
    ga_crossover:float=.9
    ga_mutation:float=.1
    ga_elite:int=2

    def validate(self):
        ints=('budget','archive_size','initial_solutions','max_destroy','candidate_pool',
              'greedy_steps','exact_components','segment','log_every','ils_cycles',
              'ga_population','ga_tournament')
        if any(getattr(self,k)<1 for k in ints):raise ValueError('Positive integer controls required')
        if not 1<=self.exact_components<=12:raise ValueError('Exact pool must be 1..12')
        for k in ('removal_fraction','reaction','exploration','restart_probability',
                  'historical_probability','ils_kick','ga_crossover','ga_mutation'):
            if not 0<=getattr(self,k)<=1:raise ValueError('Invalid probability: '+k)
        if self.ga_elite<0 or self.ga_elite>=self.ga_population:raise ValueError('Invalid elitism')
        if min(self.temperature_start,self.temperature_end,self.sa_start,self.sa_end,
               self.ils_start,self.ils_end,self.weight_floor,self.reward_scale)<=0:
            raise ValueError('Temperatures, floor and reward scale must be positive')

def variant_config(method,base):
    if method not in ALL_METHODS:raise ValueError('Unknown method '+method)
    changes={
      'MO_balanced':{'max_destroy':base.greedy_steps},
      'MO_uniform':{'adaptive':False},
      'MO_low_floor':{'weight_floor':.0005},
      'MO_reward10':{'reward_scale':10.},
      'MO_low_floor_reward10':{'weight_floor':.0005,'reward_scale':10.},
      'MO_no_exact':{'exact_enabled':False},
      'MO_scalar':{'historical_probability':1.}}
    cfg=replace(base,**changes.get(method,{}));cfg.validate();return cfg

def code_hash():
    root=Path(__file__).resolve().parent
    names=['diagnostics.py','uowsn.py','pareto.py','aco.py','original_hybrid.py','ga_operators.py']
    return hashlib.sha256(b''.join((root/n).read_bytes() for n in names)).hexdigest()

def array_hash(x):
    return None if x is None else hashlib.sha256(np.asarray(x,dtype=bool).tobytes()).hexdigest()

def signature(method,N,instance_seed,seed,cfg,warm_start=None,test_seed=None):
    return dict(version=VERSION,code_hash=code_hash(),method=method,N=int(N),
                instance_seed=int(instance_seed),seed=int(seed),config=asdict(cfg),
                warm_hash=array_hash(warm_start),test_seed=int(test_seed or instance_seed+2))

def job_id(spec):
    h=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()[:12]
    return f"N{spec['N']}_I{spec['instance_seed']}_{spec['method']}_s{spec['seed']}_B{spec['config']['budget']}_{h}"

def atomic_json(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(data,allow_nan=False));os.replace(temp,path)

class Selector:
    def __init__(self,names,cfg):
        self.names=tuple(names);self.cfg=cfg;self.weights=np.ones(len(names))
        self.score=np.zeros(len(names));self.uses=np.zeros(len(names),int)
        self.total_uses=np.zeros(len(names),int)
    def probabilities(self):
        if not self.cfg.adaptive:return np.ones(len(self.names))/len(self.names)
        return ((1-self.cfg.exploration)*self.weights/self.weights.sum()
                +self.cfg.exploration/len(self.names))
    def choose(self,rng):return int(rng.choice(len(self.names),p=self.probabilities()))
    def credit(self,i,r):self.score[i]+=r;self.uses[i]+=1;self.total_uses[i]+=1
    def update(self):
        active=self.uses>0
        if self.cfg.adaptive:
            self.weights[active]=(1-self.cfg.reaction)*self.weights[active]+self.cfg.reaction*self.score[active]/self.uses[active]
            self.weights=np.maximum(self.weights,self.cfg.weight_floor)
        self.score[:]=0;self.uses[:]=0
    def snapshot(self):
        return dict(weights=self.weights.tolist(),probabilities=self.probabilities().tolist(),
                    uses=self.total_uses.tolist(),all_at_floor=bool(np.all(np.abs(self.weights-self.cfg.weight_floor)<1e-12)))

class Evaluator:
    """All algorithms use this objective counter and the same reporting archive."""
    def __init__(self,I,cfg):
        self.I=I;self.cfg=cfg;self.model=BatchEvaluator(I);self.archive=ParetoArchive(cfg.archive_size)
        self.used=0;self.insertions=0;self.best_scalar=float('inf');self.best_x=None;self.best_f=None
        self.trace=[];self.diagnostic_calls=0;self.verification_calls=0
        self.reference=None;self.max_changes=None
        self.model_seconds=0.;self.archive_seconds=0.;self.feasibility_seconds=0.
    @property
    def remaining(self):return self.cfg.budget-self.used
    def evaluate(self,X):
        X=np.asarray(X,dtype=bool)
        if X.ndim==2:X=X[None]
        if len(X)>self.remaining:raise ValueError('Budget exceeded')
        t=time.perf_counter()
        if any(not self.I.check_feasible(x) for x in X):raise AssertionError('Infeasible objective submission')
        self.feasibility_seconds+=time.perf_counter()-t
        t=time.perf_counter();F=self.model.objectives(X);self.model_seconds+=time.perf_counter()-t
        for x,f in zip(X,F):
            self.used+=1
            if self.cfg.validate_evaluations:
                check=self.I.full_eval(x,(self.I.avail,self.I.rate,self.I.C))[0];self.verification_calls+=1
                if not np.allclose(check,f,atol=1e-12,rtol=0):raise AssertionError('Objective mismatch')
            t=time.perf_counter();inserted,_=self.archive.add(x,f);self.archive_seconds+=time.perf_counter()-t
            self.insertions+=int(inserted);score=float(LAM@f)
            if score<self.best_scalar:self.best_scalar=score;self.best_x=x.copy();self.best_f=f.copy()
            if self.used%self.cfg.log_every==0:self.record()
        return F
    def record(self):
        if self.trace and self.trace[-1]['evaluations']==self.used:return
        self.trace.append(dict(evaluations=self.used,best_scalar=self.best_scalar,
                               hypervolume=self.archive.hv,archive_size=len(self.archive)))
    def diagnostic_success(self,x):
        self.diagnostic_calls+=1;I=self.I
        counts=(self.model.C@x.astype(np.int16)).reshape(I.S,I.E,I.H)
        return x[None]&I.avail[:,:,None]&(counts==0)

class Engine:
    def __init__(self,method,N,instance_seed,seed,cfg,warm_start=None,test_seed=None):
        t=time.perf_counter();cfg.validate();self.method=method;self.cfg=cfg
        self.spec=signature(method,N,instance_seed,seed,cfg,warm_start,test_seed)
        self.I=Instance(N,instance_seed)
        if test_seed is not None:self.I.test=self.I.gen(np.random.default_rng(test_seed),self.I.S_test)
        self.rng=np.random.default_rng(seed);self.ev=Evaluator(self.I,cfg)
        self.iterations=0;self.accepted=0;self.operator_history=[];self.certificates=[]
        self.operator_calls={};self.operator_hv={};self.max_removed=0
        self.warm_f=None
        if warm_start is not None:
            warm_start=np.asarray(warm_start,bool)
            if warm_start.shape!=(self.I.E,self.I.H) or not self.I.check_feasible(warm_start):
                raise ValueError('Warm start does not match this instance')
        if method in ('SA','ILS'):
            self.st=State(self.I)
            if warm_start is None:self.st.random_feasible(self.rng)
            else:self.st.load(warm_start)
            f=self.ev.evaluate(self.st.x)[0];self.current_F=float(LAM@f)
            if method=='ILS':
                cycles=min(cfg.ils_cycles,cfg.budget);q,rem=divmod(cfg.budget,cycles)
                self.segment_targets=[q+int(i<rem) for i in range(cycles)]
                self.segment_index=0;self.segment_used=1
                self.local_best_F=self.current_F;self.local_best_x=self.st.x.copy()
                self.ils_current_F=self.current_F;self.ils_current_x=self.st.x.copy()
        elif method=='GA':
            self.P=[];scores=[]
            for i in range(min(cfg.ga_population,cfg.budget)):
                st=State(self.I)
                if i==0 and warm_start is not None:st.load(warm_start)
                else:
                    st.random_feasible(self.rng);act=np.flatnonzero(st.x);keep=self.rng.uniform(.3,1.)
                    for p in act[self.rng.random(len(act))>keep]:
                        e,slot=divmod(int(p),self.I.H);st.remove(e,slot)
                scores.append(float(LAM@self.ev.evaluate(st.x)[0]));self.P.append(st)
            self.F=np.array(scores)
        else:
            initial=[]
            if warm_start is not None:initial.append(warm_start.copy())
            initial.append(np.zeros((self.I.E,self.I.H),bool))
            while len(initial)<min(cfg.initial_solutions,cfg.budget):
                st=State(self.I);st.random_feasible(self.rng);x=st.x.copy()
                retain=float(self.rng.uniform(.15,1));x&=self.rng.random(x.shape)<retain;initial.append(x)
            for x in initial[:min(cfg.initial_solutions,cfg.budget)]:self.ev.evaluate(x)
            self.current=self.ev.best_x.copy();self.current_f=self.ev.best_f.copy()
            self.ds=Selector(DESTROY,cfg);self.rs=Selector(REPAIR if cfg.exact_enabled else REPAIR[:2],cfg)
        if warm_start is not None:
            # No additional hidden evaluation: warm schedule is always evaluated first.
            self.warm_f=self.I.full_eval(warm_start,(self.I.avail,self.I.rate,self.I.C))[0]
            # This independent verification call is outside the search counter and reported.
            self.ev.verification_calls+=1
        self.ev.record();self.initial_hv=self.ev.archive.hv;self.elapsed_seconds=time.perf_counter()-t
        self.finished=False

    def _neighbor(self,T):
        ops=None
        for _ in range(50):
            ops=tweak(self.st,self.rng)
            if ops is not None:break
        # Even an unchanged trial receives a full counted objective calculation.
        f=self.ev.evaluate(self.st.x)[0];score=float(LAM@f);delta=score-self.current_F
        accepted=bool(delta<=0 or self.rng.random()<math.exp(-delta/T))
        if accepted:self.current_F=score;self.accepted+=1
        elif ops is not None:revert(self.st,ops)

    def _ils_transition(self):
        if self.local_best_F<=self.ils_current_F:
            self.ils_current_F=self.local_best_F;self.ils_current_x=self.local_best_x.copy()
        self.st.load(self.ils_current_x);self.current_F=self.ils_current_F
        self.segment_index+=1;self.segment_used=0
        if self.ev.remaining>0:
            kick(self.st,self.rng,self.cfg.ils_kick)
            self.current_F=float(LAM@self.ev.evaluate(self.st.x)[0]);self.segment_used=1
            self.local_best_F=self.current_F;self.local_best_x=self.st.x.copy()

    def step(self):
        if self.ev.remaining<=0:return
        cfg=self.cfg;ev=self.ev;self.iterations+=1
        if self.method=='SA':
            progress=(ev.used-1)/max(1,cfg.budget-2)
            self._neighbor(cfg.sa_start*(cfg.sa_end/cfg.sa_start)**progress)
        elif self.method=='ILS':
            if self.segment_used>=self.segment_targets[self.segment_index]:self._ils_transition();return
            progress=(self.segment_used-1)/max(1,self.segment_targets[self.segment_index]-2)
            self._neighbor(cfg.ils_start*(cfg.ils_end/cfg.ils_start)**progress);self.segment_used+=1
            if self.current_F<self.local_best_F:self.local_best_F=self.current_F;self.local_best_x=self.st.x.copy()
        elif self.method=='GA':
            order=np.argsort(self.F,kind='stable');nelite=min(cfg.ga_elite,len(self.P)-1)
            elites=[self.P[i] for i in order[:nelite]];elite_F=self.F[order[:nelite]]
            def pick():
                idx=self.rng.choice(len(self.P),min(cfg.ga_tournament,len(self.P)),replace=False)
                return int(idx[np.argmin(self.F[idx])])
            children=[];scores=[]
            for _ in range(min(cfg.ga_population-nelite,ev.remaining)):
                a,b=pick(),pick();child=clone(self.P[a])
                if self.rng.random()<cfg.ga_crossover:crossover(child,self.P[b],self.rng,'uniform')
                for _ in range(int(self.rng.binomial(self.I.H,cfg.ga_mutation))):tweak(child,self.rng)
                children.append(child);scores.append(float(LAM@ev.evaluate(child.x)[0]))
            self.P=elites+children;self.F=np.r_[elite_F,scores]
        else:
            if self.rng.random()<cfg.restart_probability:
                e=ev.archive.entries[int(self.rng.integers(len(ev.archive)))];self.current=e.x.copy();self.current_f=e.f.copy()
            w=LAM.copy() if self.rng.random()<cfg.historical_probability else self.rng.dirichlet(np.ones(3))
            di=self.ds.choose(self.rng);ri=self.rs.choose(self.rng);dn=self.ds.names[di];rn=self.rs.names[ri]
            q=min(cfg.max_destroy,max(1,int(math.ceil(self.current.sum()*cfg.removal_fraction))))
            if rn=='exact_subset':q=min(q,max(1,cfg.exact_components//2))
            before=ev.used;hv=ev.archive.hv;ins=ev.insertions
            core,removed=destroy_solution(self.I,self.current,dn,q,self.rng,ev)
            core_f=ev.evaluate(core)[0];self.max_removed=max(self.max_removed,len(removed))
            if rn=='exact_subset':
                candidate,cf,cert=exact_subset_repair(self.I,core,core_f,removed,w,self.rng,ev,cfg)
                self.certificates=(self.certificates+[cert])[-10:]
            else:candidate,cf,_=greedy_repair(self.I,core,core_f,removed,w,self.rng,ev,cfg,rn=='regret2')
            T=cfg.temperature_start*(cfg.temperature_end/cfg.temperature_start)**(ev.used/cfg.budget)
            delta=float(w@(cf-self.current_f));accepted=bool(delta<=0 or self.rng.random()<math.exp(-delta/T))
            if accepted:self.current=candidate.copy();self.current_f=cf.copy();self.accepted+=1
            gain=max(0.,ev.archive.hv-hv);new=ev.insertions-ins;calls=ev.used-before
            reward=cfg.reward_scale*(5*(gain>1e-13)+2*(new>0)+.5*accepted+100*gain)/max(1,calls)
            self.ds.credit(di,reward);self.rs.credit(ri,reward)
            for name in (dn,rn):
                self.operator_calls[name]=self.operator_calls.get(name,0)+1
                self.operator_hv[name]=self.operator_hv.get(name,0.)+gain
            if self.iterations%cfg.segment==0:self._update_selectors()

    def _update_selectors(self):
        self.ds.update();self.rs.update()
        self.operator_history.append(dict(iteration=self.iterations,evaluations=self.ev.used,
                                          destroy=self.ds.snapshot(),repair=self.rs.snapshot()))

    def finish(self):
        if not self.finished:
            if self.method.startswith('MO_'):self._update_selectors()
            self.ev.record();self.finished=True

    def result(self):
        if self.ev.used!=self.cfg.budget:raise AssertionError('Incomplete budget')
        self.finish();I=self.I;ev=self.ev;archive=[];outside=0;t=time.perf_counter()
        for entry in ev.archive.entries:
            assert I.check_feasible(entry.x)
            train=I.full_eval(entry.x,(I.avail,I.rate,I.C))[0];test=I.full_eval(entry.x,I.test)[0];outside+=2
            assert np.allclose(train,entry.f,atol=1e-12,rtol=0)
            archive.append(dict(x=entry.x.astype(int).tolist(),f=train.tolist(),f_test=test.tolist()))
        assert I.check_feasible(ev.best_x)
        best_train=I.full_eval(ev.best_x,(I.avail,I.rate,I.C))[0];best_test=I.full_eval(ev.best_x,I.test)[0];outside+=2
        assert np.allclose(best_train,ev.best_f,atol=1e-12,rtol=0)
        return dict(spec=self.spec,method=self.method,evaluations=ev.used,iterations=self.iterations,
             best_scalar=ev.best_scalar,best_f=best_train.tolist(),best_x=ev.best_x.astype(int).tolist(),
             best_test_scalar=float(LAM@best_test),best_f_test=best_test.tolist(),archive=archive,
             hypervolume=ev.archive.hv,test_hypervolume=hypervolume_3d([a['f_test'] for a in archive]),
             initial_hypervolume=self.initial_hv,trace=ev.trace,operator_history=self.operator_history,
             operator_calls=self.operator_calls,operator_hv_gain=self.operator_hv,max_removed=self.max_removed,
             accepted=self.accepted,diagnostic_calls=ev.diagnostic_calls,
             search_verification_calls=ev.verification_calls,postsearch_verification_calls=outside,
             all_final_schedules_verified=True,warm_f=None if self.warm_f is None else self.warm_f.tolist(),
             elapsed_seconds=self.elapsed_seconds,postsearch_seconds=time.perf_counter()-t,
             profile=dict(model_seconds=ev.model_seconds,archive_seconds=ev.archive_seconds,
                          feasibility_seconds=ev.feasibility_seconds),
             archive_policy='Same 40-point reporting archive on all evaluated schedules. Passive for SA/ILS/GA; active in hybrid.',
             last_exact_certificates=self.certificates)

def save_checkpoint(path,engine):
    path=Path(path);temp=path.with_suffix('.tmp');path.parent.mkdir(parents=True,exist_ok=True)
    with temp.open('wb') as f:pickle.dump(dict(spec=engine.spec,engine=engine),f,pickle.HIGHEST_PROTOCOL)
    os.replace(temp,path)

def load_checkpoint(path,expected_spec):
    with Path(path).open('rb') as f:state=pickle.load(f)
    if state['spec']!=expected_spec:raise ValueError('Checkpoint code/config/seed/instance differs; cannot resume')
    return state['engine']

def run_job(method,N=20,instance_seed=120,seed=6000,base=None,output='results',
            warm_start=None,test_seed=None,progress_seconds=5.,checkpoint_seconds=20.,
            stop_after_steps=None):
    cfg=variant_config(method,base or Config());spec=signature(method,N,instance_seed,seed,cfg,warm_start,test_seed)
    directory=Path(output);directory.mkdir(parents=True,exist_ok=True);jid=job_id(spec)
    final=directory/(jid+'.json');cp=directory/(jid+'.checkpoint.pkl')
    if final.exists():
        r=json.loads(final.read_text())
        if r['spec']!=spec:raise ValueError('Result fingerprint differs')
        return r
    was_resumed=cp.exists()
    engine=load_checkpoint(cp,spec) if was_resumed else Engine(method,N,instance_seed,seed,cfg,warm_start,test_seed)
    # Write a valid starting checkpoint before the first long iteration.
    save_checkpoint(cp,engine);elapsed_base=engine.elapsed_seconds;t0=time.perf_counter();last_print=t0;last_save=t0;steps=0
    try:
        while engine.ev.remaining>0:
            engine.step();steps+=1;now=time.perf_counter();engine.elapsed_seconds=elapsed_base+now-t0
            if now-last_print>=progress_seconds:
                rate=engine.ev.used/max(engine.elapsed_seconds,1e-9);eta=engine.ev.remaining/max(rate,1e-9)
                print(f'{method} seed={seed} {engine.ev.used:,}/{cfg.budget:,} ({100*engine.ev.used/cfg.budget:.1f}%) '
                      f'F={engine.ev.best_scalar:.6f} HV={engine.ev.archive.hv:.6f} '
                      f'elapsed={engine.elapsed_seconds:.1f}s ETA~{eta:.1f}s',flush=True);last_print=now
            if now-last_save>=checkpoint_seconds:
                save_checkpoint(cp,engine);last_save=now
            if stop_after_steps is not None and steps>=stop_after_steps and engine.ev.remaining:
                save_checkpoint(cp,engine);return dict(status='checkpointed',checkpoint=str(cp),spec=spec)
        engine.elapsed_seconds=elapsed_base+time.perf_counter()-t0
        save_checkpoint(cp,engine);r=engine.result();r['job_id']=jid
        r['resumed_from_checkpoint']=was_resumed
        r['runtime_note']='Retained active execution including common instrumentation. Discarded work after interruptions is not reconstructed; use fresh uninterrupted jobs for clean timing.'
        atomic_json(final,r)
        print(f'DONE {method} seed={seed} evals={r["evaluations"]:,} F={r["best_scalar"]:.6f} '
              f'HV={r["hypervolume"]:.6f} search={r["elapsed_seconds"]:.1f}s',flush=True)
        return r
    except KeyboardInterrupt:
        # A signal can arrive mid-iteration. Preserve the last completed-boundary
        # checkpoint, never serialize a partially executed repair/generation.
        print('Interrupted. Rerun the same job to resume its last safe checkpoint.',flush=True)
        raise
