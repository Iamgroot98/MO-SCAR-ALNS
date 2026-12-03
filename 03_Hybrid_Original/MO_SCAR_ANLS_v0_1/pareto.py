"""Bounded nondominated archive with exact three-objective hypervolume."""
from dataclasses import dataclass
import numpy as np

def dominates(a,b):
    a=np.asarray(a);b=np.asarray(b)
    return bool(np.all(a<=b) and np.any(a<b))

def hypervolume_3d(points,reference=(1.05,1.05,1.05)):
    """Union volume of minimization boxes [point,reference]; no sampling."""
    r=np.asarray(reference,float)
    p=np.asarray(points,float).reshape(-1,3)
    if not np.all(np.isfinite(p)) or not np.all(np.isfinite(r)):
        raise ValueError('Non-finite objective/reference')
    p=p[np.all(p<r,axis=1)]
    if not len(p):return 0.
    p=p[np.argsort(p[:,0],kind='stable')]
    volume=0.
    for i in range(len(p)):
        right=p[i+1,0] if i+1<len(p) else r[0]
        if right==p[i,0]:continue
        yz=p[:i+1,1:]
        yz=yz[np.argsort(yz[:,0],kind='stable')]
        z=np.minimum.accumulate(yz[:,1])
        widths=np.diff(np.r_[yz[:,0],r[1]])
        area=float(widths@(r[2]-z))
        volume+=(right-p[i,0])*area
    return float(volume)

@dataclass
class Entry:
    x:np.ndarray
    f:np.ndarray
    key:np.ndarray

class ParetoArchive:
    """12-decimal objective ties; remove least HV contribution at capacity.

    The new point is eligible for removal. Therefore the retained bounded
    archive cannot lose HV when a point is considered (up to roundoff).
    Full-precision objective values are retained for reporting.
    """
    def __init__(self,capacity=40,reference=(1.05,1.05,1.05)):
        if capacity<1:raise ValueError('capacity must be positive')
        self.capacity=capacity;self.reference=np.asarray(reference,float)
        self.entries=[];self.hv=0.;self.insertions=0;self.pruned=0
    def __len__(self):return len(self.entries)
    def objectives(self):return np.array([e.f for e in self.entries]).reshape(-1,3)
    def add(self,x,f):
        f=np.asarray(f,float);key=np.round(f,12)
        if any(np.array_equal(e.key,key) or dominates(e.key,key) for e in self.entries):
            return False,0.
        trial=[e for e in self.entries if not dominates(key,e.key)]
        new=Entry(np.array(x,dtype=bool,copy=True),f.copy(),key.copy())
        trial.append(new)
        full=hypervolume_3d([e.key for e in trial],self.reference)
        if len(trial)>self.capacity:
            losses=[full-hypervolume_3d([e.key for j,e in enumerate(trial) if j!=i],self.reference)
                    for i in range(len(trial))]
            # Tie preference removes the latest point, preserving old representatives.
            minimum=min(losses)
            remove=max(i for i,v in enumerate(losses) if v<=minimum+1e-14)
            trial.pop(remove);self.pruned+=1
            full=hypervolume_3d([e.key for e in trial],self.reference)
        if full<self.hv-1e-13:return False,0.
        old=self.hv;self.entries=trial;self.hv=full
        kept=any(e is new for e in trial)
        if kept:self.insertions+=1
        return kept,max(0.,full-old)
