"""Checks of separate identities used by the five-color calculation."""
import unittest,json,lzma,math,itertools
from fractions import Fraction as F
import numpy as np
from cascade.rational import weights
from cascade.orbit import fixed
from cascade.trace import lower,traced,RAW
from cascade.link import Chain
from cascade.boost import Two
from cascade.surface import radial,interp,Machine
from tilted.coeff import records,CO
from poisson.coefficients import pp
from collections import Counter

def orbit(p,n):
    out=[]
    for h in pp(n,len(p)):
        z=h+(0,)*(len(p)-len(h))
        out.append(math.factorial(n)/math.prod(math.factorial(i) for i in z)*
                   sum(math.prod(u**i for u,i in zip(p,a)) for a in set(itertools.permutations(z))))
    return np.array(out)
import verify_cascade as vc

class Five(unittest.TestCase):
    def test_coverage(self):
        with lzma.open(vc.ROOT/'cascade/five.xz','rt') as f:a,b=json.load(f)
        self.assertEqual(len(list(vc.bands(a,500,5200))),62)
        self.assertEqual(len(list(vc.bands(b,5200,8770))),79)
        with self.assertRaises(AssertionError):list(vc.bands(b[1:],5200,8770))

    def test_majority_identity(self):
        for m,n,s in [(7,18,F(1,12)),(12,27,F(3,5)),(19,50,F(239,250))]:
            V,E=weights(s,m,n)
            d=n//2
            for a in [.12,.41,.63,.95,.998]:
                def law(d,a):
                    return np.array([math.comb(d,j)*a**j*(1.-a)**(d-j) for j in range(d+1)])
                L=law(n,a);z=1.-float(s)*a;r=(1.-float(s))*a/z
                B=np.convolve(L[d+1:],law(m+1,r))
                X=B@(E[:,:n-d]/CO)
                np.testing.assert_allclose(X,L[d+1:],atol=2.e-12,rtol=0.)
                A=L[:d+1]@(V/CO)+B@(E[:,n-d:]/CO)
                np.testing.assert_allclose(A,law(m,r)/z,atol=2.e-11,rtol=0.)

    def test_higher_precision(self):
        for m,k,t,Y in [(7,11,F(1,6),F(1,3)),(10,13,F(31,50),F(3,5))]:
            r,d,u,_,e0,ec,_=fixed(5,m,k,t,Y,t)
            R,D,U,_,f0,fc,_=records(5,m,k,t,Y,t)
            self.assertEqual(e0,f0)
            self.assertGreaterEqual(ec,0)
            for a,b in ((r,R),(u,U),(d[0],D[0])):
                self.assertLess(np.max(np.abs(a-b))/CO,max(float(fc),1.e-9))
    def test_trace(self):
        n=18;s=F(91,100);g=F(98,100)
        H=traced(5,n,s,g)/RAW
        x=np.array([.85,.05,.04,.039,.021])
        w=float(g)*x+(1.-float(g))/5
        a=orbit(w,n)
        target=(5*(5-float(s))/4)*np.sum(x*x*((1.-x)**2+x@x-x*x)/(1.-float(s)*x))
        self.assertLessEqual(a@H,target+2.e-11)
        self.assertLess(target-a@H,.15)
    def test_radial(self):
        x=np.array([.75,.17,.02,.03,.03]);n=46
        a=orbit(x,n)
        for j in [400,800,930,960]:
            b=radial(n,j)/RAW
            t=np.sum(x*(1.-x)/(1.-j*.001*x))
            self.assertTrue(t-.003<a@b<t+1.e-9)
    def test_direct_summation(self):
        # Equal mark parameters reduce to independent sums of two Poissons.
        # Enumerate counts, without a logarithmic mesh.
        t=.20;S=.40;x=5*t/(1+t);mu=S*(5-x)/x**2
        N=np.array(list(itertools.combinations_with_replacement(range(21),5)))
        weights=np.array([120/math.prod(math.factorial(z) for z in Counter(c).values()) for c in N])
        pois=[math.exp(-mu)*mu**j/math.factorial(j) for j in range(21)]
        R=np.exp(mu*x)*(1.-x)**N
        Z=R.sum(1);p=R/Z[:,None];b=weights*np.prod(np.array(pois)[N],axis=1)*Z/5
        v=(5*(p*p).sum(1)-1)/4
        tau=(25*(p**3).sum(1)-15*(p*p).sum(1)+2)/12
        prob=(p**12*(12-11*p)).sum(1)
        one=Chain();two=Two();a=Machine('radial')
        try:
            y,g,G=one.bounds(5,20000000,40000000)
            self.assertTrue(float(y)<b@v<float(y)+1.e-6)
            self.assertTrue(float(g)<(b@tau)/(b@v)<float(G))
            Q=(20000000,21000000,20000000,19000000)
            z,halves=two.bounds(*Q)
            self.assertTrue(float(z)<b@v<float(z)+1.e-7)
            for flag,info in zip([prob,1.-prob],halves,strict=True):
                c=b*flag;m=c@v;h=c@tau/m
                self.assertTrue(float(info[0])<m<float(info[0])+1.e-4)
                self.assertTrue(float(info[1])<m/c.sum()<float(info[1])+1.e-4)
                self.assertTrue(float(info[2])<h<float(info[3]))
            J=(400,930,960)
            w=.99*p+.002
            T=a.radial(F(99,125),F(4,5),Q,J)
            for j,t0 in zip(J,T,strict=True):
                d=b@np.sum(w*(1.-w)/(1.-j*.001*w),axis=1)
                self.assertTrue(d<float(t0)<d+.00001)
        finally:one.close();two.close();a.close()

    def test_two_interpolation_bounds(self):
        for x,z in [(0,500000),(61000000,63000000)]:
            for a in [-8,7,50]:
                e=interp(x,z,F(a),F(0))
                f=lambda u: math.exp(-a*u)*(1.+.2*u+u**10)
                r=max(f(x*1.e-8),f(z*1.e-8))*math.exp(float(e))
                self.assertLessEqual(max(f(w) for w in np.linspace(x*1.e-8,z*1.e-8,301)),r*(1.+1.e-12))

if __name__=='__main__':unittest.main()
