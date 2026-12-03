"""Feasible slot-set GA adapted from the supplied implementation; minimises F."""
import numpy as np
from uowsn import State, tweak, EPS_TX, EPS_RX

def clone(st):
    child=State(st.I)
    for k,v in vars(st).items():
        if isinstance(v,np.ndarray): setattr(child,k,v.copy())
    return child

def diversity(P):
    # Mean pairwise normalised Hamming distance, including finite-population correction.
    p=np.mean([s.x for s in P],axis=0); n=len(P)
    return float(np.mean(2*p*(1-p))*n/(n-1)) if n>1 else 0.

def set_slot(st,t,links):
    I=st.I; old=np.flatnonzero(st.x[:,t])
    st.act[old]-=1
    np.subtract.at(st.en,I.u[old],EPS_TX); np.subtract.at(st.en,I.v[old],EPS_RX)
    st.x[:,t]=False
    if len(links):
        st.x[links,t]=True; st.act[links]+=1
        np.add.at(st.en,I.u[links],EPS_TX); np.add.at(st.en,I.v[links],EPS_RX)
        st.hc[:,t]=I.HC[:,links].sum(1); st.cnt[:,:,t]=I.C[:,links,:].sum(1)
    else: st.hc[:,t]=0; st.cnt[:,:,t]=0
    st._refresh(t)

def repair_slot(st,t,rng):
    I=st.I
    while True:
        bl=st.act>I.n; bn=st.en>I.B+1e-9
        if not bl.any() and not bn.any(): return
        act=np.flatnonzero(st.x[:,t]); cand=act[bl[act]|bn[I.u[act]]|bn[I.v[act]]]
        if not len(cand): raise AssertionError('repair failed')
        st.remove(int(rng.choice(cand)),t)

def crossover(child,other,rng,kind='uniform'):
    H=child.I.H
    slots=range(int(rng.integers(1,H)),H) if kind=='onepoint' and H>1 else np.flatnonzero(rng.random(H)<.5)
    for t in slots:
        if np.array_equal(child.x[:,t],other.x[:,t]): continue
        set_slot(child,t,np.flatnonzero(other.x[:,t])); repair_slot(child,t,rng)

def selection_probs(F,sel,s=1.7):
    n=len(F)
    if n==1:return np.ones(1)
    if sel=='rank':
        from scipy.stats import rankdata
        r=rankdata(-F,method='average')-1
        p=(2-s)/n+2*r*(s-1)/(n*(n-1))
    else:
        w=F.max()-F+1e-12; p=w/w.sum()
    return p/p.sum()

def run_ga(inst,seed,budget=20000,pop=40,sel='tour',k=3,pc=.9,pm=.1,elite=2,xover='uniform',log_every=200,validate=False):
    assert budget>=pop and 0<=elite<pop and 1<=k<=pop
    rng=np.random.default_rng(seed); P=[]; log=[]; best=np.inf; ev=0; best_x=None
    def record(st):
        nonlocal ev,best,best_x
        f=st.fitness();ev+=1
        if validate:
            assert inst.check_feasible(st.x)
            assert np.allclose(st.objectives(),inst.full_eval(st.x,(inst.avail,inst.rate,inst.C))[0],atol=1e-12)
        if f<best:best=f;best_x=st.x.copy()
        if ev%log_every==0:log.append(float(best))
        return f
    F=[]
    for _ in range(pop):
        st=State(inst);st.random_feasible(rng);act=np.flatnonzero(st.x);keep=rng.uniform(.3,1.)
        for q in act[rng.random(len(act))>keep]:
            e,t=divmod(int(q),inst.H);st.remove(e,t)
        P.append(st);F.append(record(st))
    F=np.asarray(F);gens=[]
    def genrec(offspring_best):
        gens.append(dict(ev=ev,best=float(F.min()),mean=float(F.mean()),worst=float(F.max()),std=float(F.std()),div=diversity(P),offspring_best=float(offspring_best)))
    genrec(F.min())
    while ev<budget:
        order=np.argsort(F,kind='stable'); elites=[P[i] for i in order[:elite]];eF=F[order[:elite]]
        probs=selection_probs(F,sel) if sel!='tour' else None
        def pick():
            if sel=='tour':
                idx=rng.choice(len(P),min(k,len(P)),replace=False);return int(idx[np.argmin(F[idx])])
            return int(rng.choice(len(P),p=probs))
        kids=[];kf=[]
        for _ in range(min(pop-elite,budget-ev)):
            a,b=pick(),pick();child=clone(P[a])
            if rng.random()<pc:crossover(child,P[b],rng,xover)
            for _ in range(int(rng.binomial(inst.H,pm))):tweak(child,rng)
            kf.append(record(child));kids.append(child)
        P=elites+kids;F=np.r_[eF,kf];genrec(min(kf))
    return best_x,float(best),log,gens
