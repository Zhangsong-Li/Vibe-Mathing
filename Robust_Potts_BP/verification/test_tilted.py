"""Checks for Appendix R independent of the interval cover."""
import unittest
import math
import itertools
from fractions import Fraction as F
from pathlib import Path
import json,lzma
import numpy as np
from tilted import coeff as c
from tilted.boxes import Grid,support,split,U
from verify_tilted import parse
from poisson.coefficients import pp,vt,perm
from test_symmetric import occupancies

def mass(n,x):
    return np.array([math.comb(n,i)*x**i*(1-x)**(n-i) for i in range(n+1)])

def orbit(x,n):
    q=len(x)
    ix={k:i for i,k in enumerate(pp(n,q))}
    a=np.zeros(len(ix))
    for y,P in occupancies(n,x).items():a[ix[perm(y)]]+=P
    return a

def value(p,n,T):
    q=len(p)
    ix={k:i for i,k in enumerate(pp(n,q))}
    a=np.zeros((q,q))
    for y,P in occupancies(n,p).items():
        t=np.argsort(np.argsort(-np.array(y)))
        a+=P*T[ix[perm(y)]][t[:,None],t]
    return a

def reference6(x,S,B,s,den):
    # Direct high-resolution quadrature, with no reduction to a matrix
    # of aggregated sums. Use every partition of the uniform mesh.
    q=6
    mu=S*(q-x)/x**2
    n=np.arange(int(mu+18.*math.sqrt(mu)+110))
    p=np.exp(-mu+n*math.log(mu)-np.array([math.lgamma(j+1) for j in n]))
    y=np.arange(-29.,29.,.09)
    t=np.exp(y[:,None]+mu*x+n*np.log1p(-x))
    b=np.eye(q)[:,:q-1]-np.eye(q)[:,[-1]]
    factor=q*.09*.5*np.exp(-y)
    A=1.+B/5*(1.-q*np.arange(den+1)/den)
    D=[]
    for a in A:
        f=np.exp(-t*a)
        d=f@p;g=(t*f)@p
        # Integrate the fourth kernel in theta by Gauss quadrature.
        h,w=np.polynomial.legendre.leggauss(24)
        W=sum(w0*(1.-h0)*.5*((t*t*np.exp(-t*a*(1.-s*(1.+h0)*.5)))@p) for w0,h0 in zip(w,h))
        D.append(np.stack([d,g,(t*t*f)@p,W]))
    D=np.stack(D)
    opt=0.
    for tag in pp(den,q):
        j=np.array(tag+(0,)*(q-len(tag)))
        f=D[j];a=A[j]
        R=np.zeros((q-1,q-1))
        for i in range(q):
            for l in range(q):
                if i==l:continue
                v=b[i]*a[l]-b[l]*a[i]
                for k in range(q):
                    if i==k:continue
                    u=b[i]*a[k]-b[k]*a[i]
                    z=np.zeros(q,int);z[i]=3;z[l]+=1;z[k]+=1
                    R+=np.outer(v,u)*(factor@f[np.arange(q),z].prod(axis=0))
        X=np.linalg.inv(np.linalg.cholesky(b.T@(b/(1.-s*j[:,None]/den))))
        opt=max(opt,np.linalg.eigvalsh(X@R@X.T)[-1])
    return opt

class TestTilted(unittest.TestCase):
    def test_homogeneous_source(self):
        q,m,k=5,4,5
        p=np.array([.42,.06,.13,.27,.12])
        x=np.array([.34,.05,.02,.52,.07])
        a=orbit(x,k)
        T=c.source(q,m,k)
        for h,z in enumerate(T):
            b=value(p,m,np.einsum('paij,a->pij',z/c.BIG,a))
            D=np.zeros((q,q))
            for w in itertools.permutations(x):
                f=np.array(w);y=f-p@f
                D+=q*q*np.outer(y,y)*(p@f)**h/math.factorial(q)
            np.testing.assert_allclose(b,D,rtol=0.,atol=2.e-13)
        d=np.array([float(vt(q,r)[0]) for r in pp(k,q)])
        self.assertAlmostEqual(a@d,(q*(x@x)-1)/(q-1))

    def test_polynomial_and_secant(self):
        for m,t in [(6,F(1,7)),(9,F(4,9)),(15,F(84,100))]:
            r,e=c.polynomial(t,m)
            for i in range(210):
                z=F(i,209)
                self.assertLessEqual(abs(sum(w*z**j for j,w in enumerate(r))-1/(1-t*z)),e)
        q,m,k=5,5,6
        t=F(3,5);Y=F(2,5);s=F(2,3)
        R,D,A,W,*_=c.records(q,m,k,t,Y,s)
        p=np.array([.1,.2,.4,.05,.25]);y=.69
        w=mass(m-1,(y-float(Y))/(1.-float(Y)))
        z=np.einsum('k,kpij->pij',w,D/c.CO)
        a=np.einsum('k,kpij->pij',w,W[:m]/c.CO)
        np.testing.assert_allclose(z*(1.-y),R/c.CO-a,rtol=0.,atol=1.e-10)
        coef=np.array(c.polynomial(t,m)[0],float)
        d=np.eye(q)-p[:,None]
        v=(q-y*float(t))*np.polynomial.polynomial.polyval(y*p,coef)
        np.testing.assert_allclose(value(p,m,a),d.T@np.diag(v)@d,rtol=0.,atol=1.e-10)

    def test_univariate_substitution(self):
        with lzma.open(Path(__file__).resolve().parent/'tilted/six.xz','rt') as f:
            data=json.load(f)
        for row in [data[0],data[-1]]:
            q,b,B,m,k,n,mesh,s,Y,detail,V,C=parse(row)
            err,end=c.pieces(s,m,n,V)
            self.assertEqual(len(end),2*(m+n+2))
            s=float(s)
            for x in np.linspace(0.,1.,181):
                a=1.-s*x
                exact=mass(m,x*(1.-s)/a)/a-mass(n,x)@(V/c.CO)
                if x<=.5:self.assertLessEqual(np.abs(exact).sum(),err/c.CO+1.e-12)
                if x>=.5:
                    u=m+n+2
                    j=int(x>=.75)
                    w=mass(u-1,(x-.5)*4-j)
                    R=c.substitute(u-1,2+j,3+j,4)
                    # Bernstein denominator is (1-s*x)^(m+1), elevated to u-1.
                    a0=1.-s*(.5+.25*j);a1=a0-.25*s
                    z=np.convolve([math.comb(m+1,i)*a0**(m+1-i)*a1**i for i in range(m+2)],
                                  [math.comb(n,i) for i in range(n+1)])/np.array([math.comb(u-1,i) for i in range(u)])
                    self.assertEqual(R.shape,(u,u))
                    v=(w*z)@(end[j*u:(j+1)*u]/c.CO)/(w@z)
                    np.testing.assert_allclose(v,np.r_[mass(n,x),exact],rtol=0.,atol=2.e-12)

    def test_dual_bounds(self):
        rng=np.random.default_rng(45)
        E=rng.integers(0,6*U,(10,7))
        H=rng.integers(0,U//2,(10,7))
        B=rng.integers(0,U,(10,7))
        Z=np.stack([E,H,-H,B,-B],axis=2)
        for i,R in enumerate(split(Z)):
            V=support(R)[1]
            for t in np.linspace(0.,1.,12):
                x=mass(6,(i+t)*.5)
                p,h,b=[(T@x)[:,None]/U for T in [E,H,B]]
                self.assertGreaterEqual(np.min(V[:,0]*(1.-h)+V[:,1]*h+V[:,2]*b-p),-1.e-10)

    def test_products_at_arbitrary_priors(self):
        # Reconstruct all product coefficients by ordinary convolution
        # and evaluate the shifted matrix via unrestricted multinomials.
        with lzma.open(Path(__file__).resolve().parent/'tilted/six.xz','rt') as f:
            q,b,B,m,k,n,grid,s,Y,detail,V,C=parse(json.load(f)[0])
        T=q*B/(q-1+B)
        costs,bd,e0=c.bound(q,m,k,n,T,Y,s,V,C)
        R,D,A,W,*_=c.records(q,m,k,T,Y,s)
        self.assertEqual(costs.shape,(len(A),2*m-1))
        ix={h:i for i,h in enumerate(pp(m,q))}
        shapes=[]
        for a in itertools.combinations(range(m+q-1),q-1):
            j=np.diff((-1,)+a+(m+q-1,))-1
            shapes.append(j)
        tags=np.array(shapes)
        weight=np.array([math.factorial(m)/math.prod(math.factorial(i) for i in w) for w in tags])
        order=np.argsort(np.argsort(-tags,axis=1),axis=1)
        ids=np.array([ix[perm(w)] for w in tags])
        rng=np.random.default_rng(158)
        P=np.vstack([np.eye(q)[-1],rng.dirichlet(np.ones(q)*.2,5)])
        I=np.eye(q);s=float(s)
        D0=I-s*I[:,None,:]*I[:,:,None]
        zz=1.-s*P
        priors=(D0@P[:,None,:,None])[:,:,:,0]/zz[:,:,None]
        points=np.vstack([P,priors.reshape(-1,q)])
        Yp=np.prod(points[:,None,:]**tags[None],axis=2)*weight
        def evaluate(X):
            values=X[ids[:,None,None],order[:,:,None],order[:,None,:]]/c.CO
            K=np.einsum('pa,aij->pij',Yp,values)
            H=K[len(P):].reshape(-1,q,q,q)
            F=((D0@H@D0)/zz[:,:,None,None]).sum(1)-(q-s)*K[:len(P)]
            return F/s**2
        diag=(1/zz)[:,:,None]*I
        Q=I[:,:-1]-I[:,[-1]]
        r=evaluate(R)
        L=np.array([evaluate(T) for T in D])
        for j in [0,len(A)//2,-1]:
            X=evaluate(A[j])
            E=np.zeros((2*m-1,)+X.shape)
            for u,v in itertools.product(range(m),repeat=2):
                prob=math.comb(m-1,u)*math.comb(m-1,v)/math.comb(2*m-2,u+v)
                b0,h0=C[j,u]/c.CO
                E[u+v]+=prob*(X-h0*r+b0*L[v])
            delta=(costs[j,:,None,None,None]/U)*diag-E
            self.assertGreater(np.linalg.eigvalsh(Q.T@delta@Q).min(),0.)

    def test_reference(self):
        g=Grid()
        try:
            for x,S,B,s in [(.46,.6,.52,.63),(.79,.84,.82,.89)]:
                test=reference6(x,S,B,s,4)
                v=float(g.value(6,4,F(str(B)),F(str(s)),round(x*1.e8),round(S*1.e8)))
                self.assertGreater(v,test)
                # Mesh and denominator factors are significant even at the vertex.
                u=6*B/(5*(1-B)*4)
                k=s/(4*(1-s))
                self.assertLess(v,(1+(3+u)*u*u/4)*(1+k*k/4)*test+.001)
        finally:g.close()

if __name__=='__main__':unittest.main()
