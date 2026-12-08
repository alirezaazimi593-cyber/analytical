"""Operator-based generalized buckling analysis with numerical SPD bracketing.

H = Ke + J.T @ Kc @ J, H SPD; G PSD. The first buckling load is
the smallest positive generalized eigenvalue of H u = load G u.
Ritz upper bounds are mathematical in exact arithmetic. Dense Cholesky
SPD checks are numerical only, NOT rigorous floating-point certificates.
"""
from dataclasses import dataclass
import numpy as np
import scipy.sparse as sp
from scipy.linalg import cholesky, LinAlgError
from scipy.sparse.linalg import eigsh, splu, LinearOperator


def _matrix(a, name):
    a = sp.csc_matrix(a, dtype=float)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError(f'{name} must be square')
    if a.nnz and not np.isfinite(a.data).all():
        raise ValueError(f'{name} has nonfinite values')
    scale = max(1.0, np.max(abs(a.data)) if a.nnz else 0.0)
    if (a - a.T).nnz and np.max(np.abs((a-a.T).data)) > 1e-11 * scale:
        raise ValueError(f'{name} must be symmetric')
    return ((a+a.T)*0.5).tocsc()


def assemble(ke, kg, jacobian=None, kc=None):
    """Assemble structural stiffness and connector observation operators."""
    ke, kg = _matrix(ke, 'Ke'), _matrix(kg, 'Kg')
    if ke.shape != kg.shape:
        raise ValueError('Ke/Kg dimensions mismatch')
    h = ke
    if jacobian is not None:
        j = sp.csr_matrix(jacobian, dtype=float)
        if j.shape[1] != ke.shape[0]:
            raise ValueError('connector observation dimensions mismatch')
        if kc is None:
            raise ValueError('connector stiffness is required')
        k = sp.eye(j.shape[0],format='csc')*float(kc) if np.isscalar(kc) else _matrix(kc,'Kc')
        if k.shape != (j.shape[0],j.shape[0]):
            raise ValueError('connector stiffness dimensions mismatch')
        h = (ke+j.T @ k @ j).tocsc()
    elif kc is not None:
        raise ValueError('connector stiffness without observation matrix')
    return h, kg


@dataclass(frozen=True)
class BucklingInterval:
    lower: float
    upper: float
    ritz: float
    residual_relative: float
    n: int
    certification: str
    iterations: int


def _positive_definite_dense(a, *, roundoff_safety=1e-12):
    """Conservative numerical SPD check for small problems; NOT formal certification."""
    dense = a.toarray()
    scale = max(1., np.linalg.norm(dense,ord=np.inf))
    dense = dense - roundoff_safety*scale*np.eye(dense.shape[0])
    try:
        cholesky(dense,lower=True,check_finite=True)
        return True
    except LinAlgError:
        return False


def buckling_interval(h, g, *, relative_width=1e-6, absolute_width=1e-9,
                      dense_spd_limit=2048, max_bisections=100, random_seed=0):
    """Iterative Ritz upper bound and numerical SPD-tested lower bound.

    Uses one sparse LU and iterative generalized eigsh. Dense SPD-check
    backend is intentionally limited; larger sizes fail closed.
    Validity assumes SPD H and PSD G.
    """
    h, g = _matrix(h,'H'), _matrix(g,'G')
    n = h.shape[0]
    if n < 3:
        raise ValueError('n must be >=3')
    if n > dense_spd_limit:
        raise RuntimeError('No certified SPD backend for this size: refusing to label bounds certified')
    if not _positive_definite_dense(h):
        raise ValueError('H not verified positive definite')
    if not _positive_definite_dense(g+sp.eye(n,format='csc')*(1e-9*max(1.,abs(g).max()))):
        raise ValueError('G not established PSD by regularized SPD check')
    lu=splu(h)
    inverse=LinearOperator((n,n), matvec=lu.solve, matmat=lu.solve, dtype=float)
    rng=np.random.default_rng(random_seed)
    mu, vec=eigsh(g,k=1,M=h,Minv=inverse,which='LA',tol=1e-11,
                  v0=rng.standard_normal(n),maxiter=max(2000,15*n))
    v=vec[:,0]
    gv=float(v@(g@v)); hv=float(v@(h@v))
    if gv <= 0:
        raise ValueError('no positive geometric stiffness eigenmode')
    ub=hv/gv
    relative_residual=float(np.linalg.norm(h@v-ub*(g@v))/max(np.linalg.norm(h@v),1e-300))
    lo=0.0
    iterations=0
    # Lower SPD checks; a failed SPD test is inconclusive, but its
    # location remains a safe right bracket because the Ritz value is.
    right=ub
    for k in range(max_bisections):
        if right-lo <= max(absolute_width,relative_width*max(right,1.)):
            break
        mid=lo+(right-lo)*0.5
        if _positive_definite_dense(h-mid*g):
            lo=mid
        else:
            right=mid
        iterations+=1
    return BucklingInterval(float(lo),float(ub),float(ub),relative_residual,n,
          'dense Cholesky SPD check (numerical, not rigorous IEEE certification)',iterations)


@dataclass(frozen=True)
class IncrementInterval:
    lower: float
    upper: float
    unconnected: BucklingInterval
    connected: BucklingInterval


def connector_increment(ke,kg,j,kc,**kwargs):
    """Bound a nonnegative connector-induced critical load increment numerically."""
    base=buckling_interval(*assemble(ke,kg),**kwargs)
    assembled=buckling_interval(*assemble(ke,kg,j,kc),**kwargs)
    low=max(0.,assembled.lower-base.upper)
    high=max(0.,assembled.upper-base.lower)
    return IncrementInterval(low,high,base,assembled)
