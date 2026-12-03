"""Feasible constructive ACO for the unchanged scalar UOWSN problem.
Components: link-count choices (e,k) and active link-slot choices (e,t).
No local search; only completed ant schedules consume candidate counter units.
"""
import math
import numpy as np
from scipy.sparse import csr_matrix
from uowsn import EPS_TX, EPS_RX, TAU, LAM

class BatchEvaluator:
    """Same model as Instance.full_eval, using sparse conflict multiplication."""
    def __init__(self,I,scenarios=None):
        self.I=I
        self.avail,self.rate,C=(I.avail,I.rate,I.C) if scenarios is None else scenarios
        self.S=self.avail.shape[0]
        self.C=csr_matrix(C.reshape(self.S*I.E,I.E),dtype=np.int16)
        self.tail=int(math.ceil((1-I.alpha)*self.S))
    def objectives(self,X):
        I=self.I;X=np.asarray(X,dtype=bool)
        if X.ndim==2:X=X[None]
        A=len(X)
        flat=X.transpose(1,0,2).reshape(I.E,A*I.H).astype(np.int16)
        counts=(self.C@flat).reshape(self.S,I.E,A,I.H).transpose(2,0,1,3)
        success=(X[:,None]&self.avail[None,:,:,None]&(counts==0)).sum(3)
        act=X.sum(2)
        D=np.minimum(I.q[None,None,:],TAU*self.rate[None]*success)
        f1=1-(D*I.w[None,None,:]).sum((1,2))/(self.S*I.Tub)
        f2=(EPS_TX+EPS_RX)*act.sum(1)/I.Eub
        loss=((act[:,None,:]-success)*I.lossw[None,None,:]).sum(2)
        tail=np.partition(loss,self.S-self.tail,axis=1)[:,self.S-self.tail:].mean(1)/I.Lub
        return np.column_stack((f1,f2,tail))
    def fitness(self,X):return self.objectives(X)@LAM

def singleton_gain(I):
    """Isolated one-activation improvement from empty; no test data used."""
    loss=(~I.avail)*I.lossw[None,:]
    risk=np.partition(loss,I.S-I.k_tail,axis=0)[I.S-I.k_tail:].mean(0)
    return (LAM[0]*(I.w*np.minimum(I.q[None,:],TAU*I.rate).mean(0))/I.Tub
            -LAM[1]*(EPS_TX+EPS_RX)/I.Eub-LAM[2]*risk/I.Lub)

def construct(I,rng,count_weights,slot_weights):
    x=np.zeros((I.E,I.H),dtype=bool)
    blocked=np.zeros_like(x)
    used=np.zeros(I.N)
    # Random order is redrawn for every ant; slots have identical physical roles.
    for e in rng.permutation(I.E):
        u,v=I.u[e],I.v[e]
        capacity=min(int(I.n[e]),int(np.floor((I.B[u]-used[u]+1e-10)/EPS_TX)),
                     int(np.floor((I.B[v]-used[v]+1e-10)/EPS_RX)))
        if capacity<=0:continue
        slots=np.flatnonzero(~blocked[e]);maximum=min(capacity,len(slots))
        if maximum==0:continue
        w=count_weights[e,:maximum+1]
        k=int(np.searchsorted(np.cumsum(w),rng.random()*w.sum(),side='right'))
        k=min(k,maximum)  # guards a possible endpoint rounding at the CDF bound
        if k==0:continue
        sw=slot_weights[e,slots]
        chosen=rng.choice(slots,size=k,replace=False,p=sw/sw.sum())
        x[e,chosen]=True
        blocked[:,chosen] |= I.HC[:,e,None].astype(bool)
        used[u]+=EPS_TX*k;used[v]+=EPS_RX*k
    return x

def entropy(count_ph,I):
    h=[]
    for e,n in enumerate(I.n):
        p=count_ph[e,:int(n)+1];p=p/p.sum()
        h.append(-np.sum(p*np.log(p))/np.log(len(p)))
    return float(np.mean(h))

def run_aco(I,seed,budget=20000,ants=20,alpha_ph=1.,beta=2.,rho=.1,
            tau_min=.05,tau_max=5.,tau0=1.,Q=1.,global_every=5,log_every=200,
            validate=False):
    if not (budget>=1 and ants>=1 and 0<rho<1 and 0<tau_min<=tau0<=tau_max
            and alpha_ph>=0 and beta>=0 and global_every>=1):raise ValueError('Invalid ACO parameters')
    rng=np.random.default_rng(seed);K=int(I.n.max())+1
    count_ph=np.full((I.E,K),float(tau0));slot_ph=np.full((I.E,I.H),float(tau0))
    gain=singleton_gain(I);scale=max(float(np.median(np.abs(gain))),1e-12)
    # A positive bounded construction heuristic; k=0 always has eta=1.
    eta=np.exp(np.clip(gain[:,None]*np.arange(K)[None,:]/scale,-6,6))
    ev=0;best=float('inf');best_x=None;log=[];generations=[]
    evaluate=BatchEvaluator(I)
    while ev<budget:
        m=min(ants,budget-ev)
        cw=np.power(count_ph,alpha_ph)*np.power(eta,beta)
        sw=np.power(slot_ph,alpha_ph)
        X=np.array([construct(I,rng,cw,sw) for _ in range(m)])
        F=evaluate.fitness(X)
        if validate:
            for x,f in zip(X,F):
                assert I.check_feasible(x)
                full=I.full_eval(x,(I.avail,I.rate,I.C))[0]
                assert np.allclose(evaluate.objectives(x)[0],full,rtol=0,atol=1e-12)
                assert abs(float(LAM@full)-f)<1e-12
        for x,f in zip(X,F):
            ev+=1
            if f<best:best=float(f);best_x=x.copy()
            if ev%log_every==0:log.append(best)
        ib=int(np.argmin(F));generation=len(generations)+1
        deposit=best_x if generation%global_every==0 else X[ib]
        deposit_f=best if generation%global_every==0 else float(F[ib])
        count_ph*=1-rho;slot_ph*=1-rho
        amount=Q/(deposit_f+1e-12)
        count_ph[np.arange(I.E),deposit.sum(1)]+=amount
        slot_ph[deposit]+=amount
        np.clip(count_ph,tau_min,tau_max,out=count_ph)
        np.clip(slot_ph,tau_min,tau_max,out=slot_ph)
        generations.append(dict(ev=ev,best=float(F.min()),mean=float(F.mean()),worst=float(F.max()),
                                std=float(F.std()),best_so_far=best,entropy=entropy(count_ph,I),
                                assignments=float(X.sum((1,2)).mean()),colony=m))
    return best_x,best,log,generations
