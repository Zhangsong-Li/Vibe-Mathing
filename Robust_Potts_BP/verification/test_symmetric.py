"""Independent checks for the polynomial and Poisson comparisons."""
import itertools
import math
from fractions import Fraction as F
from pathlib import Path
import unittest
import numpy as np
from poisson import coefficients as pc
from poisson.compare import Program, UNIT, expcheck, jensen
import verify_symmetric as sy

def occupancies(n,p):
    out={}
    for w in itertools.product(range(len(p)),repeat=n):
        y=tuple(w.count(i) for i in range(len(p)))
        out[y]=out.get(y,0.)+math.prod(p[i] for i in w)
    return out

def direct_series(k,q,W,p,b):
    U=p@W
    Z=b@W
    # Coefficients by direct products and (1-sU)^(-3).
    Y=[b,-U*b+p*Z-W*b,W*(U*b-p*Z)]
    return sum((a@d)*math.comb(k-i-j+2,2)*U**(k-i-j)
      for i,a in enumerate(Y) for j,d in enumerate(Y) if i+j<=k)

def ref_integral(q,x,B,S):
    # Direct Poisson masses on a fine translated grid.
    mu=S*(q-x)/x**2
    h=-math.log1p(-x)
    n=np.arange(int(mu+16*math.sqrt(mu)+200))
    p=np.exp(-mu+n*math.log(mu)-np.array([math.lgamma(j+1) for j in n]))
    y=np.arange(-28.,28.,.0625)
    T=np.exp(y[:,None]+mu*x-h*n)
    r=q-1
    def factors(t):
        a=np.exp(-t*T)
        return [a@p,(T*a)@p,(T*T*a)@p]
    m=1-B;v=1+B/r
    a,b,c=factors(v);g,j,d=factors(m)
    w=q*np.exp(-y)/32.
    A=w@(q*d*(2*c*a**(r-1)+(r-1)*b**2*a**(r-2)))
    Z=w@(2*m*m*d*c*a**(r-1)+2*m*v*r*j*b*c*a**(r-2)+
           v*v*g*(2*r*c*c*a**(r-2)+r*(r-2)*c*b*b*a**(r-3)))
    return max(A,Z)

class TestSymmetric(unittest.TestCase):
    def test_affine_minimum_right_endpoint(self):
        # A fictitious cost giving v >= 1 - .45(1+beta/6) suffices
        # at zero but cannot certify v >= .53+.37 beta on [0,.14].
        from unittest.mock import patch
        with patch.object(sy, 'cost', return_value=(100, ((0,1,315),))):
            with self.assertRaises(ArithmeticError):
                sy.minimum(7,14,14,53,37,depth=20)

    def test_shift_and_linear(self):
        for q in range(5,12):
            k=3
            h=sy.indices(q,k)
            w=[int(sum(a)==1) for a,j in h]
            a,b=sy.cost(q,k,w)
            C={(i,j):F(x,a) for i,j,x in b}
            self.assertEqual(C,{(1,0):F(1),(0,1):F(q-1)})
            w[-1]=1
            with self.assertRaises(ArithmeticError):
                sy.cost(q,k,w)

    def test_lifted_matrix(self):
        q=5
        p=np.array([.05,.32,.08,.13,.42])
        v=np.array([.04,.03,.80,.06,.07])
        b=np.array([.2,-.2,.1,.3,-.4])
        n=5
        P=occupancies(n,p);W=occupancies(n,v)
        basis={a:i for i,a in enumerate(pc.pp(n,q))}
        coeff=np.zeros(len(basis))
        for a,x in W.items():coeff[basis[pc.perm(a)]]+=x
        for k in (2,3,4,5):
            Z=pc.projected(q,k,n,n)/pc.UNIT
            A=np.einsum("ijkl,j->ikl",Z,coeff)
            result=0
            for a,x in P.items():
                bb=b[np.argsort(-np.array(a))]
                result+=x*bb@A[basis[pc.perm(a)]]@bb
            def val(w):
                x=direct_series(k,q,w,p,b)
                if k>=3:x-=direct_series(k-1,q,w,p,b)/q
                return q*q*x
            direct=np.mean([val(np.array(w)) for w in itertools.permutations(v)])
            self.assertLess(abs(result-direct),2e-8)

    def test_quadrature(self):
        a=Program(Path(__file__).resolve().parent/'poisson/reference')
        try:
            for q,x,b,s in ((9,.32,.35,.85),(10,.05,.06,1.2),(9,.14,.15,1.5)):
                upper=float(a.check(q,round(x*UNIT),round(b*UNIT),round(s*UNIT)))
                v=ref_integral(q,x,b,s)
                self.assertLess(v,upper)
                self.assertLess(upper-v,.0003)
        finally:
            a.close()

    def test_integer_slacks(self):
        A=np.array([[[0,2000000],[2000000,2000000]]],dtype=np.int64)
        pc.check_upper(A,F(324,100))
        with self.assertRaises(ArithmeticError):pc.check_upper(A,F(323,100))
        self.assertEqual(jensen(10,F(0)),1)
        self.assertTrue(expcheck(F(1),F(3678794,10**7)))
        self.assertFalse(expcheck(F(1),F(3678795,10**7)))

    def test_count_moment(self):
        # Compare the compressed mesh rule to a second Poisson quadrature.
        from verify_fisher import Count
        c=Count()
        try:
            for q,n,s in ((5,900,870),(6,210,540),(8,340,710)):
                x=n/1000
                low=float(c.value(q,F(s,1000),F(n,1000*q-n)))
                mu=s/1000*(q-x)/x**2
                h=-math.log1p(-x)
                j=np.arange(int(mu+16*math.sqrt(mu)+150))
                p=np.exp(-mu+j*math.log(mu)-np.array([math.lgamma(k+1) for k in j]))
                y=np.arange(-32.,32.,.125)
                z=np.exp(y[:,None]+mu*x-h*j)
                A=np.exp(-z)@p
                B=(z*np.exp(-z))@p
                v=1-q/8*np.exp(-y)@(B*B*A**(q-2))
                self.assertTrue(0<v-low<2e-7)
        finally:
            c.close()

    def test_fisher_comparison(self):
        rng=np.random.default_rng(278)
        for q in (5,6,7,8):
            a=.82/(q-1)
            P=np.eye(q)-1/q
            for v,g in ((.28,.24),(.8,.905),(.98,.995)):
                p=rng.dirichlet(np.ones(q))
                y=p-1/q
                T=P@np.diag(q*p)@P
                C=(1+a*g)*P-a*g*T-q*a*a*v*np.outer(y,y)
                t=a*min(g,(g+a*v)/(1+a*g))
                c=1/(1-a*a*max(0,g*g-v)/(1+a*g)**2)
                f=(1+t)/q-t*p
                J=q*(np.diag(f)-np.outer(f,f))
                self.assertGreater(np.linalg.eigvalsh(c*J-C).min(),-2e-14)
                D=np.diag(p)-np.outer(p,p)
                self.assertGreater(np.diff(np.diag(D@D)[np.argsort(p)]).min(),-2e-14)

if __name__=='__main__':unittest.main()
