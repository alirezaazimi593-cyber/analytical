"""Exact rational verification for small assembled binary64 matrix problems.

The certificate refers to the supplied matrix entries, not continuum or
assembly errors. No eigenvalue decomposition is used.
"""
from fractions import Fraction as F
import numpy as np
from scipy.sparse import issparse

def rational_matrix(a):
    a=a.toarray() if issparse(a) else np.asarray(a)
    if a.ndim!=2 or a.shape[0]!=a.shape[1]: raise ValueError("square matrix required")
    r=[[F(float(x)) for x in row] for row in a]
    if any(r[i][j]!=r[j][i] for i in range(len(r)) for j in range(i)):
        raise ValueError("exact symmetry required")
    return r

def positive(a, semidefinite=False):
    a=[row[:] for row in a]
    n=len(a)
    for k in range(n):
        d=a[k][k]
        if d<0: return False
        if d==0:
            if not semidefinite or any(a[i][k] for i in range(k+1,n)): return False
            continue
        for i in range(k+1,n):
            for j in range(i,n):
                a[j][i]-=a[i][k]*a[j][k]/d
                a[i][j]=a[j][i]
    return True

class Certificate:
    def __init__(self,h,g,limit=64):
        if h.shape!=g.shape or h.shape[0]>limit: raise ValueError("exact backend size limit")
        self.h=rational_matrix(h); self.g=rational_matrix(g)
        if not positive(self.h) or not positive(self.g,True):
            raise ValueError("requires SPD H and PSD G")
    def lower(self,s):
        s=F(float(s))
        return positive([[x-s*y for x,y in zip(a,b)] for a,b in zip(self.h,self.g)])
    def upper(self,v):
        v=[F(float(x)) for x in v]
        def quadratic(a):
            return sum(x*sum(y*z for y,z in zip(row,v)) for x,row in zip(v,a))
        den=quadratic(self.g)
        if den<=0: raise ValueError("nonpositive geometric energy")
        r=quadratic(self.h)/den
        u=float(r)
        if F(u)<r: u=np.nextafter(u,np.inf)
        return float(u)

def outward_difference(a,b,up):
    r=F(float(a))-F(float(b)); x=float(r)
    if (up and F(x)<r) or (not up and F(x)>r):
        x=np.nextafter(x,np.inf if up else -np.inf)
    return float(x)
