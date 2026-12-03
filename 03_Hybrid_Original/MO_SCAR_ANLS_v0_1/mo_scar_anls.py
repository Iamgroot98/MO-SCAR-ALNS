"""MO-SCAR-ANLS v0.1: scenario/conflict-aware adaptive large-neighborhood search.

Hybrid of adaptive destroy/repair, exact restricted repair, changing scalar
search directions, SA acceptance and a bounded Pareto/HV archive. The original
UOWSN simulator is unchanged. No GA/ACO search operator is called.
"""
from dataclasses import dataclass,asdict
import math,time
import numpy as np
from uowsn import State,EPS_TX,EPS_RX,LAM
from aco import BatchEvaluator,singleton_gain
from pareto import ParetoArchive

DESTROY=('random','conflict_related','tail_scenario','energy_bottleneck')
REPAIR=('greedy','regret2','exact_subset')

@dataclass
class Config:
    budget:int=5000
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
    def validate(self):
        if self.budget<1 or self.archive_size<1 or self.initial_solutions<1:
            raise ValueError('Positive budget/archive/initial count required')
        if not 1<=self.exact_components<=12:raise ValueError('exact_components must be 1..12')
        if self.segment<1 or self.candidate_pool<1 or self.greedy_steps<1 or self.max_destroy<1 or self.log_every<1:
            raise ValueError('Invalid integer control')
        for value in [self.reaction,self.exploration,self.restart_probability,self.removal_fraction]:
            if not 0<=value<=1:raise ValueError('Probabilities/fractions must be in [0,1]')
        if min(self.temperature_start,self.temperature_end)<=0:raise ValueError('Temperatures must be positive')

class AdaptiveSelector:
    def __init__(self,names,reaction=.2,exploration=.1,enabled=True):
        self.names=tuple(names);self.weights=np.ones(len(names));self.score=np.zeros(len(names))
        self.uses=np.zeros(len(names),int);self.total_uses=np.zeros(len(names),int)
        self.total_reward=np.zeros(len(names));self.reaction=reaction;self.exploration=exploration;self.enabled=enabled
    def probabilities(self):
        if not self.enabled:return np.ones(len(self.names))/len(self.names)
        return (1-self.exploration)*self.weights/self.weights.sum()+self.exploration/len(self.names)
    def choose(self,rng):return int(rng.choice(len(self.names),p=self.probabilities()))
    def credit(self,index,reward):
        self.score[index]+=reward;self.uses[index]+=1;self.total_uses[index]+=1;self.total_reward[index]+=reward
    def update(self):
        active=self.uses>0
        if self.enabled:
            self.weights[active]=(1-self.reaction)*self.weights[active]+self.reaction*self.score[active]/self.uses[active]
            self.weights=np.maximum(self.weights,.05)
        self.uses[:]=0;self.score[:]=0
    def state(self):
        return {n:dict(weight=float(self.weights[i]),probability=float(self.probabilities()[i]),
                       uses=int(self.total_uses[i]),reward=float(self.total_reward[i])) for i,n in enumerate(self.names)}

def energy(I,x):
    count=x.sum(1)
    return (np.bincount(I.u,weights=EPS_TX*count,minlength=I.N)+
            np.bincount(I.v,weights=EPS_RX*count,minlength=I.N))

def stability_ok(x,reference=None,max_changes=None):
    return max_changes is None or np.count_nonzero(x!=reference)<=max_changes

def feasible(I,x,reference=None,max_changes=None):
    return bool(I.check_feasible(x) and stability_ok(x,reference,max_changes))

def project_warm_start(I,x,reference=None,max_changes=None):
    x=np.asarray(x,dtype=bool)
    if x.shape!=(I.E,I.H):raise ValueError('Link/slot mapping changed; map the warm schedule to current link IDs first')
    state=State(I);priority=I.w*I.rate.mean(0)
    positions=np.flatnonzero(x)
    positions=sorted(positions,key=lambda p:-priority[int(p)//I.H])
    for p in positions:
        e,t=divmod(int(p),I.H)
        if state.can_add(e,t):state.add(e,t)
    if not stability_ok(state.x,reference,max_changes):
        raise ValueError('Greedy warm-start projection exceeds change bound; this does not prove infeasibility. '
                         'Provide a feasible warm schedule, map changed links, or increase max_changes.')
    return state.x.copy()

class SearchEvaluator:
    """Central counter for ALL feasible candidate objective computations."""
    def __init__(self,I,config,archive,reference=None,max_changes=None):
        self.I=I;self.config=config;self.archive=archive;self.reference=reference;self.max_changes=max_changes
        self.model=BatchEvaluator(I);self.used=0;self.best_scalar=float('inf');self.best_x=None;self.best_f=None
        self.trace=[];self.insertions=0;self.diagnostic_calls=0
    @property
    def remaining(self):return self.config.budget-self.used
    def evaluate(self,X):
        X=np.asarray(X,dtype=bool)
        if X.ndim==2:X=X[None]
        if len(X)>self.remaining:raise ValueError('Objective-call budget exceeded')
        for x in X:
            if not feasible(self.I,x,self.reference,self.max_changes):raise ValueError('Infeasible candidate submitted')
        F=self.model.objectives(X)
        for x,f in zip(X,F):
            self.used+=1
            if self.config.validate_evaluations:
                full=self.I.full_eval(x,(self.I.avail,self.I.rate,self.I.C))[0]
                assert np.allclose(full,f,atol=1e-12,rtol=0)
            inserted,_=self.archive.add(x,f);self.insertions+=int(inserted)
            scalar=float(LAM@f)
            if scalar<self.best_scalar:self.best_scalar=scalar;self.best_x=x.copy();self.best_f=f.copy()
            if self.used%self.config.log_every==0:self.record()
        return F
    def record(self):
        if self.trace and self.trace[-1]['evaluations']==self.used:return
        self.trace.append(dict(evaluations=self.used,hypervolume=self.archive.hv,
                               archive_size=len(self.archive),best_scalar=self.best_scalar))
    def diagnostic_success(self,x):
        self.diagnostic_calls+=1
        I=self.I
        counts=(self.model.C@x.astype(np.int16)).reshape(I.S,I.E,I.H)
        return x[None]&I.avail[:,:,None]&(counts==0)


def destroy_solution(I,x,kind,q,rng,evaluator,reference=None,max_changes=None):
    active=np.flatnonzero(x)
    if not len(active):return x.copy(),[]
    edges=active//I.H;slots=active%I.H
    if kind=='random':score=rng.random(len(active))
    elif kind=='conflict_related':
        seed=int(rng.choice(active));e,t=divmod(seed,I.H)
        score=I.HC[edges,e]+I.C[:,edges,e].mean(0)+.5*(slots==t)+.05*rng.random(len(active))
    elif kind=='tail_scenario':
        success=evaluator.diagnostic_success(x)
        losses=((x[None]&~success)*I.lossw[None,:,None]).sum((1,2))
        tail=np.argsort(losses)[-I.k_tail:]
        score=I.lossw[edges]*(~success[tail][:,edges,slots]).mean(0)+.05*rng.random(len(active))
    elif kind=='energy_bottleneck':
        pressure=energy(I,x)/I.B
        score=pressure[I.u[edges]]+pressure[I.v[edges]]+.05*rng.random(len(active))
    else:raise ValueError(kind)
    out=x.copy();removed=[]
    for pos in active[np.argsort(-score,kind='stable')]:
        e,t=divmod(int(pos),I.H);out[e,t]=False
        if stability_ok(out,reference,max_changes):removed.append((e,t))
        else:out[e,t]=True
        if len(removed)>=q:break
    return out,removed

def addable_mask(I,x,reference=None,max_changes=None):
    count=x.sum(1);en=energy(I,x)
    can=(~x)&((I.HC@x.astype(np.int16))==0)&(count[:,None]<I.n[:,None])
    can&=(en[I.u,None]+EPS_TX<=I.B[I.u,None]+1e-10)
    can&=(en[I.v,None]+EPS_RX<=I.B[I.v,None]+1e-10)
    if max_changes is not None:
        distance=np.count_nonzero(x!=reference)
        can&=(distance+np.where(reference,-1,1)<=max_changes)
    return can

def candidate_components(I,x,removed,rng,limit,reference=None,max_changes=None):
    can=addable_mask(I,x,reference,max_changes);selected=[]
    for e,t in removed:
        if can[e,t] and (e,t) not in selected:selected.append((int(e),int(t)))
    # In this implementation q is capped for exact repair, so all removed bits fit.
    selected=selected[:limit]
    if len(selected)>=limit:return selected
    gain=singleton_gain(I);scale=max(np.median(np.abs(gain)),1e-12)
    related=np.zeros(I.E)
    if removed:related=I.HC[:,[e for e,t in removed]].mean(1)
    edge_score=gain/scale+.5*related+rng.gumbel(size=I.E)
    for e in np.argsort(-edge_score):
        slots=np.flatnonzero(can[e]);rng.shuffle(slots)
        # Two sampled slot alternatives per link support approximate regret-2 repair.
        added=0
        for t in slots:
            pair=(int(e),int(t))
            if pair in selected:continue
            selected.append(pair);added+=1
            if len(selected)>=limit:return selected
            if added>=2:break
    return selected

def greedy_repair(I,core,core_f,removed,w,rng,evaluator,config,regret=False):
    x=core.copy();f=core_f.copy()
    for _ in range(config.greedy_steps):
        if evaluator.remaining<=0:break
        pool=candidate_components(I,x,removed,rng,min(config.candidate_pool,evaluator.remaining),
                                  evaluator.reference,evaluator.max_changes)
        if not pool:break
        X=np.repeat(x[None],len(pool),axis=0)
        for i,(e,t) in enumerate(pool):X[i,e,t]=True
        F=evaluator.evaluate(X);cost=F@w;base=float(f@w)
        improving=np.flatnonzero(cost<base-1e-12)
        if not len(improving):break
        chosen=int(improving[np.argmin(cost[improving])])
        if regret:
            options=[]
            for e in sorted(set(pool[i][0] for i in improving)):
                ids=[i for i,p in enumerate(pool) if p[0]==e]
                ids=sorted(ids,key=lambda i:cost[i]);best=ids[0]
                if cost[best]>=base-1e-12:continue
                second=cost[ids[1]] if len(ids)>1 else base
                options.append((float(second-cost[best]),float(-cost[best]),-best,best))
            chosen=max(options)[3]
        x=X[chosen].copy();f=F[chosen].copy()
    return x,f,None

def exact_subset_repair(I,core,core_f,removed,w,rng,evaluator,config):
    # Include core (already evaluated), then enumerate EVERY feasible nonempty
    # subset of an explicitly bounded addition pool. Adapt k to remaining budget.
    k=min(config.exact_components,int(math.floor(math.log2(evaluator.remaining+1))))
    pool=candidate_components(I,core,removed,rng,k,evaluator.reference,evaluator.max_changes) if k>0 else []
    k=len(pool);X=[];masks=[]
    for mask in range(1,1<<k):
        x=core.copy()
        for j,(e,t) in enumerate(pool):
            if mask>>j&1:x[e,t]=True
        if feasible(I,x,evaluator.reference,evaluator.max_changes):X.append(x);masks.append(mask)
    best_x=core.copy();best_f=core_f.copy();best_value=float(w@core_f);chosen=0
    if X:
        F=evaluator.evaluate(np.asarray(X));cost=F@w;i=int(np.argmin(cost))
        if cost[i]<best_value:
            best_x=X[i].copy();best_f=F[i].copy();best_value=float(cost[i]);chosen=masks[i]
    certificate=dict(complete=True,components=k,feasible_subsets=len(X)+1,
                     core_active=np.flatnonzero(core).tolist(),pool=[e*I.H+t for e,t in pool],
                     weights=w.tolist(),selected_mask=chosen,restricted_minimum=best_value)
    return best_x,best_f,certificate


def run_hybrid(I,seed=6000,config=None,warm_start=None,initial_archive=None,reference=None,max_changes=None):
    config=config or Config();config.validate();rng=np.random.default_rng(seed);started=time.perf_counter()
    if max_changes is not None:
        if max_changes<0:raise ValueError('max_changes must be nonnegative')
        if reference is None:
            if warm_start is None:raise ValueError('A previous/reference schedule is required with max_changes')
            reference=np.array(warm_start,dtype=bool,copy=True)
    if reference is not None:
        reference=np.asarray(reference,dtype=bool)
        if reference.shape!=(I.E,I.H):raise ValueError('Reference link/slot mapping differs')
        if max_changes is not None and warm_start is None:warm_start=reference.copy()
    archive=ParetoArchive(config.archive_size)
    evaluator=SearchEvaluator(I,config,archive,reference,max_changes)
    initial=[]
    if warm_start is not None:initial.append(project_warm_start(I,warm_start,reference,max_changes))
    if initial_archive:
        for item in initial_archive:
            x=np.asarray(item['x'] if isinstance(item,dict) else item.x if hasattr(item,'x') else item,dtype=bool)
            if x.shape==(I.E,I.H) and feasible(I,x,reference,max_changes):initial.append(x.copy())
    empty=np.zeros((I.E,I.H),bool)
    if feasible(I,empty,reference,max_changes):initial.append(empty)
    while len(initial)<min(config.initial_solutions,config.budget):
        if max_changes is None:
            st=State(I);st.random_feasible(rng);x=st.x.copy()
            retain=float(rng.uniform(.15,1));x&=rng.random(x.shape)<retain
        else:
            x=initial[0].copy()
            for _ in range(10):
                if rng.random()<.5:
                    a=np.flatnonzero(x)
                    if len(a):
                        p=int(rng.choice(a));trial=x.copy();trial.flat[p]=False
                        if stability_ok(trial,reference,max_changes):x=trial
                else:
                    a=np.flatnonzero(addable_mask(I,x,reference,max_changes))
                    if len(a):x.flat[int(rng.choice(a))]=True
        initial.append(x)
    for x in initial[:min(config.initial_solutions,config.budget)]:evaluator.evaluate(x)
    evaluator.record()
    initial_hv=archive.hv;initial_size=len(archive);initial_scalar=evaluator.best_scalar
    # Scalar anchor is monitoring only; repairs use changing weight vectors.
    current=evaluator.best_x.copy();current_f=evaluator.best_f.copy()
    dselect=AdaptiveSelector(DESTROY,config.reaction,config.exploration,config.adaptive)
    rnames=REPAIR if config.exact_enabled else REPAIR[:2]
    rselect=AdaptiveSelector(rnames,config.reaction,config.exploration,config.adaptive)
    iterations=[];weights_trace=[];certificates=[]
    while evaluator.remaining>0:
        iteration=len(iterations)+1
        if rng.random()<config.restart_probability:
            parent=archive.entries[int(rng.integers(len(archive)))];current=parent.x.copy();current_f=parent.f.copy()
        w=LAM.copy() if rng.random()<.1 else rng.dirichlet(np.ones(3))
        di=dselect.choose(rng);ri=rselect.choose(rng);dn=DESTROY[di];rn=rnames[ri]
        nactive=int(current.sum());q=min(config.max_destroy,max(1,int(math.ceil(nactive*config.removal_fraction))))
        if rn=='exact_subset':q=min(q,max(1,config.exact_components//2))
        before=evaluator.used;before_hv=archive.hv;before_insertions=evaluator.insertions
        core,removed=destroy_solution(I,current,dn,q,rng,evaluator,reference,max_changes)
        core_f=evaluator.evaluate(core)[0]
        if rn=='exact_subset':
            candidate,candidate_f,certificate=exact_subset_repair(I,core,core_f,removed,w,rng,evaluator,config)
            certificate.update(iteration=iteration,evaluations_after=evaluator.used);certificates.append(certificate)
        else:
            candidate,candidate_f,_=greedy_repair(I,core,core_f,removed,w,rng,evaluator,config,rn=='regret2')
        progress=evaluator.used/config.budget
        temperature=config.temperature_start*(config.temperature_end/config.temperature_start)**progress
        delta=float(w@(candidate_f-current_f))
        accepted=bool(delta<=0 or rng.random()<math.exp(-delta/temperature))
        if accepted:current=candidate.copy();current_f=candidate_f.copy()
        calls=evaluator.used-before;hv_gain=max(0.,archive.hv-before_hv);new=evaluator.insertions-before_insertions
        reward=(5*(hv_gain>1e-13)+2*(new>0)+.5*accepted+100*hv_gain)/max(1,calls)
        dselect.credit(di,reward);rselect.credit(ri,reward)
        iterations.append(dict(iteration=iteration,evaluations=evaluator.used,destroy=dn,repair=rn,removed=len(removed),
            objective_calls=calls,accepted=accepted,hv_gain=hv_gain,archive_insertions=new,reward=float(reward),
            temperature=float(temperature),direction=w.tolist(),archive_size=len(archive)))
        if iteration%config.segment==0:
            dselect.update();rselect.update()
            weights_trace.append(dict(iteration=iteration,evaluations=evaluator.used,destroy=dselect.state(),repair=rselect.state()))
    if not evaluator.trace or evaluator.trace[-1]['evaluations']!=evaluator.used:evaluator.record()
    dselect.update();rselect.update()
    weights_trace.append(dict(iteration=len(iterations),evaluations=evaluator.used,destroy=dselect.state(),repair=rselect.state()))
    return dict(name='MO-SCAR-ANLS',version='0.1',seed=int(seed),config=asdict(config),evaluations=evaluator.used,
                diagnostic_calls=evaluator.diagnostic_calls,elapsed=time.perf_counter()-started,
                initial_hypervolume=initial_hv,initial_archive_size=initial_size,initial_best_scalar=initial_scalar,
                verification_objective_calls=evaluator.used if config.validate_evaluations else 0,
                archive=[dict(x=e.x.astype(int).tolist(),f=e.f.tolist()) for e in archive.entries],
                hypervolume=archive.hv,reference_point=archive.reference.tolist(),
                best_scalar=evaluator.best_scalar,best_x=evaluator.best_x.astype(int).tolist(),
                best_f=evaluator.best_f.tolist(),trace=evaluator.trace,iterations=iterations,
                operator_history=weights_trace,exact_certificates=certificates,
                stability_limit=max_changes,changes=None if reference is None else int(np.count_nonzero(evaluator.best_x!=reference)))
