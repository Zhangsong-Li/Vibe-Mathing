"""Unit checks independent of LP search and of the saved box coefficients."""
import itertools
import subprocess
import tempfile
import unittest
from pathlib import Path
import numpy as np
from boundary import modes, tables, radial, initial, bulk
import verify_boundary as verify

def sym(v):
    x=np.log(np.array(list(itertools.permutations(v))))
    w=np.zeros((len(modes.modes()),4),dtype=complex)
    for j,row in enumerate(modes.modes()):
        for k,(s,t) in enumerate(row):w[j,k]=(s+1j*t)/60.
    a=np.exp(x@w.T).mean(0)
    np.testing.assert_allclose(a.imag,0.,atol=2.e-14)
    return a.real
def direct(v):
    m=sum(v)/4
    h=np.array([sum(np.delete(v,i))/3 for i in range(4)])
    return np.r_[m-sym(v),m-sym(h),m]
class CheckBoundary(unittest.TestCase):
    def testConstants(self):
        verify.interpolation()
    def testJets(self):
        v=(8,-4,-3,-1)
        p=[0,0,*[sum(x**j for x in v) for j in range(2,5)]]
        for j,a in modes.coefficients().items():
            y=np.array([np.prod([p[k] for k in part]).item() for part in modes.PARTS[j]],dtype=object)
            np.testing.assert_array_equal(modes.jets(v)[j],modes.factorial(j)*(y@a))
        self.assertEqual(list(initial.N[:5]),[1,modes.Q(3,4),modes.Q(5,4),modes.Q(4,3),modes.Q(3,2)])
    def testRegular(self):
        with tempfile.TemporaryDirectory() as d:
            r=Path(d)/'in'
            tables.write(r)
            m=np.frombuffer(subprocess.check_output([str(verify.root/'grid'),str(r),'1','2']),dtype='<f8').reshape(19,19,19,31)
        for i,j,k in itertools.product([0,1],repeat=3):
            v=np.exp(-np.cumsum([0.,i/2,j/2,(4+k*11)/8]))
            np.testing.assert_allclose(direct(v),m[i*18,j*18,k*18],atol=3.e-14)
    def testRadial(self):
        for a,b,c in [(12,10,110),(339,158,133),(768,0,200)]:
            v=np.exp(-a/512*np.array([0.,b/256,c/256,1.]))
            p=radial.nodal(a,b,c,False)
            np.testing.assert_allclose(np.array(p,dtype=float)/float(radial.W),direct(v),atol=3.e-14)
    def testMaxima(self):
        rng=np.random.default_rng(3511)
        W=rng.normal(size=(24,31));W[:,30]=abs(W[:,30])
        t=rng.integers(-15,16,size=len(W))
        k=W[:,15:30]+np.sign(t)[:,None]*np.eye(15)[abs(t)-1]
        l=rng.random(15);h=l+rng.random(15)*5
        z=bulk.upper(50000000,2170000000,24,l,h,W,t)
        for s in np.linspace(.05,2.17,49):
            u=l+rng.random(15)*(h-l)
            H=-np.expm1(-s*u)/s
            self.assertTrue((W[:,30]/s+W[:,:15]@H+k@u<z).all())
    def testPropagation(self):
        rows=verify.scalar(verify.root/'proof.npz')
        self.assertEqual(sum(map(len,rows.values())),897)
if __name__=='__main__':unittest.main()
