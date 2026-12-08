"""Block Krylov prototype: numerical brackets, not verified arithmetic."""
import numpy as np
from scipy.linalg import eigh, cholesky, LinAlgError
from scipy.sparse.linalg import splu
from operator_buckling import assemble

def solve(h,g,rtol=1e-8,atol=1e-12,block=4,maxdim=256,seed=0):
    n=h.shape[0]
    if n>2048: raise ValueError("Dense positivity backend limited to 2048")
    hd=h.toarray(); gd=g.toarray()
    cholesky(hd)
    lu=splu(h)
    rng=np.random.default_rng(seed)
    q=np.empty((n,0)); w=rng.standard_normal((n,min(block,n)))
    lo=0.; hi=np.inf
    def positive(s):
        a=hd-s*gd
        margin=32*n*np.finfo(float).eps*max(1.,np.linalg.norm(a,np.inf))
        try: cholesky(a-margin*np.eye(n)); return True
        except LinAlgError: return False
    while q.shape[1]<min(n,maxdim):
        for _ in range(2): w=w-q@(q.T@w)
        u,s,_=np.linalg.svd(w,full_matrices=False)
        if not len(s) or s[0]==0: break
        k=min(np.count_nonzero(s>max(1e-14,s[0]*1e-12)),min(n,maxdim)-q.shape[1])
        if k==0: break
        q=np.column_stack((q,u[:,:k]))
        hp=q.T@(h@q); gp=q.T@(g@q)
        mu,z=eigh(gp,hp)
        if mu[-1]<=0: raise ValueError("No positive Ritz value")
        hi=min(hi,1/mu[-1])
        target=max(atol,rtol*abs(hi))
        candidate=max(0.,hi-target)
        if positive(candidate):
            lo=max(lo,candidate)
            return lo,hi,q.shape[1],True
        # Thick enrichment: retain the entire current basis and enrich
        # with residuals of the largest reciprocal Ritz cluster.
        ids=np.flatnonzero(mu>=mu[-1]*0.95)[-block:]
        v=q@z[:,ids]
        w=lu.solve(g@v)-(v*mu[ids])
        # Include random directions to avoid exact invariant-subspace stagnation.
        w=np.column_stack((w,rng.standard_normal((n,1))))
    # Failed positivity is inconclusive; never use it as an upper bound.
    if not np.isfinite(hi): raise RuntimeError("No Ritz estimate")
    left=lo; right=hi
    for _ in range(80):
        mid=left+(right-left)/2
        if mid==left or mid==right: break
        if positive(mid): left=mid
        else: right=mid
    return left,hi,q.shape[1],hi-left<=max(atol,rtol*abs(hi))

def increment(ke,kg,j,kc,relative=0.01,absolute=1e-10,**kwargs):
    # Assumes Ke SPD, Kg PSD, Kc PSD. No exact rank certificate.
    base=assemble(ke,kg); connected=assemble(ke,kg,j,kc)
    for tol in (1e-5,1e-7,1e-9,1e-11,1e-13,1e-15):
        a=solve(*base,rtol=tol,atol=absolute/16,**kwargs)
        b=solve(*connected,rtol=tol,atol=absolute/16,**kwargs)
        low=max(0.,b[0]-a[1]); high=b[1]-a[0]
        if high<low: raise ArithmeticError("Inconsistent numerical intervals")
        if high-low<=absolute or (low>0 and high-low<=relative*low):
            return dict(lower=low,upper=high,converged=True,base=a,connected=b)
    return dict(lower=low,upper=high,converged=False,base=a,connected=b)
