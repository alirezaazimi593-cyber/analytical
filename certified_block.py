"""Adaptive rational block Krylov with exact small-matrix verification."""
import numpy as np
from scipy.linalg import eigh
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import splu
from exact_certificate import Certificate, outward_difference

def solve(h,g,rtol=1e-8,atol=1e-12,block=4,maxdim=64,seed=0):
    h,g=csc_matrix(h),csc_matrix(g)
    cert=Certificate(h,g)
    n=h.shape[0]; rng=np.random.default_rng(seed)
    q=np.empty((n,0)); w=rng.standard_normal((n,min(block,n)))
    lo=0.; hi=np.inf; shifts=0
    lu=splu(h)
    while q.shape[1]<min(n,maxdim):
        for _ in range(2): w=w-q@(q.T@w)
        u,s,_=np.linalg.svd(w,full_matrices=False)
        k=min(np.count_nonzero(s>max(1e-14,s[0]*1e-12)),min(n,maxdim)-q.shape[1])
        if not k: break
        q=np.column_stack((q,u[:,:k]))
        mu,z=eigh(q.T@(g@q),q.T@(h@q))
        if mu[-1]<=0:
            w=rng.standard_normal((n,min(block,n))); continue
        v=q@z[:,-1]; hi=min(hi,cert.upper(v))
        target=max(atol,rtol*abs(hi))
        candidate=max(0.,hi-target)
        if cert.lower(candidate):
            lo=max(lo,candidate)
            if hi-lo<=target: return dict(lower=lo,upper=hi,dimension=q.shape[1],shifts=shifts,converged=True)
        # Exact positive shift search. Failure never updates the reported upper bound.
        left=lo; right=hi
        for _ in range(5):
            mid=left+(right-left)/2
            if cert.lower(mid): left=mid
            else: right=mid
        lo=left
        ids=np.flatnonzero(mu>=.95*mu[-1])[-block:]
        modes=q@z[:,ids]
        # Shift-invert enrichment retains near-pole Ritz vectors in the common basis.
        try:
            w=splu(h-lo*g).solve(g@modes); shifts+=1
        except RuntimeError:
            w=lu.solve(g@modes)
        w=np.column_stack((w,rng.standard_normal((n,1))))
    if not np.isfinite(hi): raise RuntimeError("No positive Ritz estimate")
    left=lo; right=hi
    for _ in range(80):
        if hi-left<=max(atol,rtol*abs(hi)): break
        mid=left+(right-left)/2
        if mid==left or mid==right: break
        if cert.lower(mid): left=mid
        else: right=mid
    return dict(lower=left,upper=hi,dimension=q.shape[1],shifts=shifts,converged=hi-left<=max(atol,rtol*abs(hi)))

def increment(h0,hc,g,relative=.01,absolute=1e-10,**kwargs):
    # No monotonicity assumption: signed increment between supplied matrices.
    for tol in (1e-5,1e-7,1e-9,1e-11,1e-13,1e-15):
        a=solve(h0,g,rtol=tol,atol=absolute/16,**kwargs)
        b=solve(hc,g,rtol=tol,atol=absolute/16,**kwargs)
        low=outward_difference(b["lower"],a["upper"],False)
        high=outward_difference(b["upper"],a["lower"],True)
        done=high-low<=absolute or (low>0 and high-low<=relative*low)
        if done: break
    return dict(lower=low,upper=high,converged=done,base=a,connected=b)
