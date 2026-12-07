import unittest
import numpy as np
from scipy.linalg import eigh
from operator_buckling import assemble,buckling_interval,connector_increment


class OperatorBucklingTests(unittest.TestCase):
    def test_exact_generalized_reference(self):
        rng=np.random.default_rng(42)
        for n in (12,40,90):
            a=rng.standard_normal((n,n)); ke=a.T@a+n*np.eye(n)
            g=np.diag(np.linspace(.1,2.0,n))
            j=np.zeros((3,n));j[0,0]=1;j[0,1]=-1;j[1,2]=1;j[1,3]=-1;j[2,4]=1;j[2,5]=-1
            h,gg=assemble(ke,g,j,20.)
            out=buckling_interval(h,gg,relative_width=1e-7)
            exact=eigh(h.toarray(),g,subset_by_index=[0,0],eigvals_only=True)[0]
            self.assertLessEqual(out.lower,exact*(1+1e-11))
            self.assertGreaterEqual(out.upper*(1+1e-11),exact)
            self.assertLess(out.upper-out.lower,1e-6*exact)

    def test_repeated_modes_and_unaffected_mode(self):
        ke=np.diag([2.,2.,3.,5.,8.,12.]);g=np.eye(6)
        j=np.array([[1.,-1.,0.,0.,0.,0.]])
        result=connector_increment(ke,g,j,100.,relative_width=1e-9)
        self.assertLessEqual(result.lower,1e-7)
        self.assertGreaterEqual(result.upper,0.)
        self.assertLess(result.upper,1e-6)

    def test_positive_tiny_increment_and_stiffness(self):
        ke=np.diag([2.,3.,4.,5.,6.,7.]);g=np.eye(6)
        j=np.array([[1.,0.,0.,0.,0.,0.]])
        for k in (1e-5,1.0,1e5):
            delta=connector_increment(ke,g,j,k,relative_width=1e-9)
            exact=min(2+k,3.)-2
            self.assertLessEqual(delta.lower,exact+1e-8)
            self.assertGreaterEqual(delta.upper+1e-8,exact)

    def test_large_problem_fails_closed(self):
        with self.assertRaises(RuntimeError):
            buckling_interval(np.eye(8),np.eye(8),dense_spd_limit=5)

if __name__=='__main__': unittest.main()
