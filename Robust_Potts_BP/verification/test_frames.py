"""Elementary cross-checks for the large-alphabet calculation."""
from fractions import Fraction as F
from math import factorial
from itertools import product
import unittest
import numpy as np
import verify_plurality as pc

class TestFrames(unittest.TestCase):
    def test_conditional_grams(self):
        # Build two exact experiments from orbits under permutations fixing X.
        for q in (3,4,8,16):
            r=q-1;m=q-2;x=1/m
            X=(np.eye(q)-1/q)*np.sqrt(q/r)
            def law(a):
                p=np.full(q,(1-a)/q);p[0]+=a
                t=X@X[0];A=p@t**2
                return p,A,1-A
            for u,v in ((.6,.77),(.13,.24)):
                p,A,B=law(u);h,C,D=law(v)
                L=np.zeros((3,3));N=L.copy();mean=np.zeros(3)
                for i,j in product(range(q),repeat=2):
                    z=X[i]*X[j]
                    z=(z-z.mean())*(q*r)**.5/m
                    Y=np.array([X[i],X[j],z])
                    c=Y@X[0]
                    mean+=p[i]*h[j]*c
                    L+=p[i]*h[j]*np.outer(c,c)
                    N+=p[i]*h[j]*(Y@Y.T-np.outer(c,c))
                np.testing.assert_allclose(mean,[u,v,u*v],atol=2e-14)
                np.testing.assert_allclose(L,[[A,u*v,A*v],[u*v,C,C*u],
                    [A*v,C*u,A*C+x**3*B*D]],atol=2e-14)
                np.testing.assert_allclose(N,[[B,0,-x*B*v],[0,D,-x*D*u],
                    [-x*B*v,-x*D*u,x*x*(A*D+B*C)+x*(1+x-2*x*x)*B*D]],atol=2e-14)
    def test_directed_votes(self):
        Q=pc.Q
        for q in (2,3,21,64,113,149):
            for a,b in ((0,0),(0,1),(1,1),(5,7),(7,8)):
                ans=sum(F(a,8)**i*F(b,8)**(q-1-i) for i in range(q))/q
                v=F(pc.success(a*Q//8,b*Q//8,q),Q)
                self.assertTrue(0<=ans-v<=F(1000,Q))
        self.assertLess(F(242*72**241,factorial(242))/(1-F(72,243)),F(1,10**23))
if __name__=='__main__':unittest.main()
