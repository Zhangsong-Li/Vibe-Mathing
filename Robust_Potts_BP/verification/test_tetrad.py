"""Independent checks on the four-state assortative comparison."""
import math
import unittest
from fractions import Fraction as Q
from types import SimpleNamespace

import numpy as np
from numpy.testing import assert_allclose

import verify_four_positive as check
from tetrad import marks as m, exact, envelope, rectangle, scanner, scalar, junction


def direct(w,b,field):
    """Permutation sums without the exponential table, including r d/dr."""
    q=len(w)
    p=np.array(m.PA)
    u=w[p]
    s=(b/w)[p]
    power=m.terms_complex()[0] if field else [(z,(0,1)) for z in m.mode_complex()]
    imag=m.imag_terms() if field else m.imag_marks()
    values=[]
    for z,(i,j) in power:
        r=np.pad(z,(0,q-len(z)))
        v=np.exp(np.log(u)@r)
        h=(1.-1./u)@r
        if field:
            d=s[:,i]-s[:,j]
            t=s[:,j]*(1.-1./u[:,j])-s[:,i]*(1.-1./u[:,i])
            a=6*v*d*d
            c=a*h+12*v*d*t
        else:
            a=1.-v
            c=-v*h-2.*a
        values.append((a.mean(),c.mean()))
    y=np.array(values)
    return np.vstack((y.real,y[imag].imag)).T.ravel()


class Four(unittest.TestCase):
    def table_check(self,field):
        rng=np.random.default_rng(420)
        ex,co,den=m.table(kind=int(field))
        for x in (np.zeros(3),np.array([0.,1.2,.37]),
                  *rng.uniform(.01,3,(5,3))):
            v=np.exp(-np.r_[0.,np.cumsum(x)])
            w=v/v.mean()
            z=rng.normal(size=3)
            b=w*np.r_[-v[1:]@z,z]
            p=np.exp(-ex@x/m.UNIT).real
            h=np.exp(-ex@x/m.UNIT).imag
            vals=(p@co.real.reshape(len(ex),-1)-h@co.imag.reshape(len(ex),-1))/den
            if field:
                R=np.array([z[i]*z[j]*(1+(i!=j)) for i,j in m.IJ])
                vals=R@vals.reshape(6,-1)
            norm=v.mean()*v[-1]**(1. if field else 31./32.)
            assert_allclose(vals,norm*direct(w,b,field),rtol=2.e-12,atol=3.e-14)

    def test_scalar_table(self):
        self.table_check(False)

    def test_field_table(self):
        self.table_check(True)

    def test_affine_constraints(self):
        for f in ('s','c','a','x','t','p'):
            a,h=exact.constraints(f)
            v=np.arange(a.shape[1])/13.
            z=exact.lift(v,f)
            self.assertTrue((a@z==h).all())
            self.assertTrue((z.astype(float)==exact.fix(v,f)).all())

    def test_complex_pairing(self):
        u=np.arange(23)/23.
        z=np.cos(np.arange(23))
        b=np.asarray(exact.mulop(),float)@u
        assert_allclose(b@z,u@envelope.tpack(envelope.N*envelope.tun(z)),atol=2.e-15)
        self.assertEqual(len(m.terms()[0]),32)
        self.assertEqual(len(m.imag_terms()),14)
        self.assertEqual(m.terms()[1].tolist()[-2:],[18,19])

    def test_radial_restriction(self):
        rng=np.random.default_rng(582)
        e=sum(Q(1,math.factorial(j)) for j in range(19))
        self.assertLess(scalar._E,e)
        for l in (.0125,.15,.81,.95,.999999999,1.):
            for x in rng.integers(0,20,(20,3)):
                u=scalar.cap(l,x)
                a=np.exp(x[::-1].cumsum()).sum()-3.
                target=1. if not a or l==1 else min(1.,4*l/((1.-l)*a))
                self.assertTrue(u<=1. and u>=target*(1.-2.e-15))
        y=rng.random(9)
        a=rng.normal(size=(9,6,14))
        t=rng.uniform(0.,.02,(9,14))
        c=np.stack([(envelope.cut(u)@v.reshape(2,3,14)).reshape(6,-1) for u,v in zip(y,a)])
        assert_allclose(scanner.curves(a,y,t),(c.min(1)-t).min(0),atol=2.e-15)

    def test_matrix_scanner(self):
        r=np.random.default_rng(108)
        w=r.normal(size=(14,8,3,3))
        W=w@w.swapaxes(-1,-2)+.05*np.eye(3)
        W[0,:,1,2]=W[0,:,2,1]=99.
        W[1,0,1,1]=-9.
        t=r.uniform(0.,.2,8)
        s=r.uniform(.5,1.3,(14,3))
        v=np.stack([W[:,:,i,j] for i,j in m.IJ],1)
        n,f=scanner.signs(v,s,t)
        eig=np.linalg.eigvalsh(W-np.eye(3)*s[:,None,:,None]*t[None,:,None,None])
        bad=eig[:,:,0]<0.
        self.assertTrue((np.flatnonzero(bad)==f).all())
        self.assertTrue((bad.sum(0)==n).all())

    def test_small_size_and_critical_limit(self):
        z=np.array([0.,1.e-16,3.e-7j,.1+.7j,5.-4.j,7.7j,8.])
        a,b,c=rectangle.phis(z)
        for j,t in enumerate((a,b,c)):
            u=sum((-z)**n/float(math.factorial(n+j)) for n in range(60))
            assert_allclose(t,u,rtol=1.e-11,atol=1.e-13)
        self.assertEqual(c[0],.5)

    def test_correlation_coverage(self):
        self.assertEqual((check.SLABS[0][0],check.SLABS[-1][1]),(0.,1.))
        for (l,h),(g,r) in zip(check.SLABS,check.SLABS[1:]):
            self.assertTrue(l<h==g<r)
        # A valid exit via the small-delta inequality. Check that a gap
        # remains a failure even if the first chart can terminate early.
        p=SimpleNamespace(l=.99,h=1.,E=np.array([.99,1.]),y=np.array([150.]),
                          z=dict(X=np.full((2,1,23),.5),V=np.full((2,1,23),.01)))
        self.assertGreater(junction.leave(p),50.)
        with self.assertRaises(AssertionError):
            check.reach(p,[SimpleNamespace(l=1.01,h=1.02)])
        p.z['V'][:]=.21
        with self.assertRaises(AssertionError):
            junction.leave(p)

    def test_threshold_for_terminal_face(self):
        # The second termination option alone must be strict, even at h=1.
        p=SimpleNamespace(l=.999,h=1.,E=np.array([.999,1.]),y=np.array([100.]),
                          z=dict(X=np.full((2,1,23),.625),V=np.full((2,1,23),.125)))
        with self.assertRaises(AssertionError):
            junction.leave(p)


if __name__=='__main__':
    unittest.main()
