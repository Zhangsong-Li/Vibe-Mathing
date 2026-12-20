"""Independent direct checks of the identities used in Appendix J."""
from fractions import Fraction as Q
from itertools import permutations, product
from math import comb
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import unittest
import numpy as np
from coloring import nodes, character as ch, field_nodes, weights

SRC=Path(__file__).resolve().parent/'coloring'
OM=np.array([[a/24+1j*b*4/25 for a,b in w] for w in nodes.coefficients(5)])
IX=[i for i,w in enumerate(OM) if sorted(w.tolist(),key=lambda v:(v.real,v.imag))!=
    sorted(w.conj().tolist(),key=lambda v:(v.real,v.imag))]
NORM=1.5*(1-(OM**2).sum(axis=1))
PERMS=np.array(list(permutations(range(3))))
def pp(x):
    return np.concatenate((x.real,x[IX].imag),axis=0)
def bv(d,x):
    return np.array([comb(d,k)*x**k*(1-x)**(d-k) for k in range(d+1)])
def phi(p):
    if min(p)>0:
        return .5*np.exp(np.log(p[PERMS])@OM.T).sum(axis=0)
    return np.array([.5*sum(np.prod([1 if a==0 else x**a if x>0 else 0
                                     for x,a in zip(r,w)]) for r in p[PERMS]) for w in OM])
def direct_hess(p,G):
    values=np.zeros((len(OM),2,2),complex);upper=np.zeros((len(OM),2,2))
    for w in OM[:,PERMS].transpose(1,0,2):
        g=G/p
        W=np.exp(w@np.log(p))
        f=w@g.T
        values+=.5*W[:,None,None]*(np.einsum('ni,ai,bi->nab',w,g,g)-f[:,:,None]*f[:,None,:])
        for i,j in [(0,1),(0,2),(1,2)]:
            b=g[:,i]-g[:,j]
            upper+=.5*abs(W*w[:,i]*w[:,j])[:,None,None]*np.outer(b,b)
    values/=NORM[:,None,None]
    upper/=abs(NORM)[:,None,None]
    return (values[:,[0,0,1],[0,1,1]],upper[:,[0,0,1],[0,1,1]])
class TestColoring(unittest.TestCase):
    def test_exponential_identity(self):
        for base in (np.array([.64,.21,.15]),np.array([1.,0.,0.])):
            inp=base[PERMS]
            K=.5*(1-inp)
            for n in (1,2,3):
                acc=0.
                for w in product(K,repeat=n):
                    L=np.prod(3*np.array(w),axis=0)
                    if L.sum()>0:acc+=L.mean()*phi(L/L.sum())
                np.testing.assert_allclose(acc/len(K)**n,phi(K[0])**n,atol=5.e-14,rtol=1.e-13)
    def test_small_moment_expansion(self):
        for eps in [1.e-2,1.e-3]:
            X=eps*(3*np.eye(3)-1)
            delta=0.
            for a,b in product(X,repeat=2):
                L=(1-a/2)*(1-b/2)
                p=L/L.sum()
                v=1.5*np.sum((p-1/3)**2)
                delta+=L.mean()*np.array([v,v*v])/9
            ratios=(delta-2*np.array([eps**2/4,eps**4/16]))/(eps**4/16)
            np.testing.assert_allclose(ratios,[-1,4],atol=6*eps,rtol=0.)
    def test_slope_correction(self):
        i,j,row=weights.loadrows(SRC/'fields.txt')[0]
        self.assertEqual((i,j),(0,40))
        c=[Q(v,1<<40) for v in row]
        weights.correct(c)
        S=ch.packed([weights.critical_slope(z) for z in ch.CO])
        self.assertEqual(sum(x*y for x,y in zip(S,c)),0)
        np.testing.assert_allclose(list(map(float,S)),pp((OM*(1-OM)**2).sum(axis=1)/NORM),atol=1.e-15)
    def test_scalar_control(self):
        f,h,m=ch.getfile(SRC/'profile.xz')
        f.seek(len(h)*110*110*8,1)
        for k in [0,17,75,127,149]:
            start=f.tell()
            f.seek(start+6*55*8*sum(m[:k]))
            c=[ch.readrow(f) for _ in range(4)]
            f.seek(start)
            u,hs=ch.evaluate(h[k],h[k+1],m[k],0,c)
            for t in (.021,.234,.884):
                y=bv(3,t)@np.array(c)/ch.W
                s=y[0];a=y[:37].astype(complex);a[0]=1.
                a[IX]+=1j*y[37:]
                z=(h[k]+t*(h[k+1]-h[k])/m[k])*1.e-8
                x=-np.log1p(-z)
                C=np.exp(-x*a)
                actual=np.r_[pp(-np.expm1(-x*a)/z),pp((x/z)*s*a),pp(x/z*a),pp(x/z*C),x/z*s,pp(C)]
                got=bv(12,t)@np.array(u)/ch.B
                np.testing.assert_allclose(got,actual,atol=4.e-14,rtol=4.e-15)
    def test_charts_and_hessians(self):
        self.assertEqual(list(ch.IM),IX)
        with TemporaryDirectory() as t:
            t=Path(t)
            for field in (False,True):
                cuts=[0,1,4,8] if field else [0,1,4,7]
                if field:field_nodes.field_nodes(t/'in',cut=cuts)
                else:nodes.write_input(t/'in',knots=cuts)
                args=[SRC/'grid',t/'in',t/'out']+(['field'] if field else [])
                subprocess.run(args,check=True)
                v=np.fromfile(t/'out',dtype='<f8')
                for i,j in product(range(3),repeat=2):
                    k=3*i+j
                    first=606 if field else 110
                    later=441 if field else 110
                    offset=0 if k==0 else (first+(k-1)*later)*361
                    width=first if k==0 else later
                    mat=v[offset:offset+width*361].reshape(19,19,width)
                    for a,b in ((.28,.65),(.91,.04)):
                        u=bv(18,a);w=bv(18,b)
                        calc=np.einsum('i,j,ijk->k',u,w,mat)
                        if k==0:
                            x=a*b/(2 if field else 1);y=a*(1-b)/(2 if field else 1)
                        else:
                            x=(cuts[i]+a*(cuts[i+1]-cuts[i]))/(4 if field else 2)
                            y=(cuts[j]+b*(cuts[j+1]-cuts[j]))/(4 if field else 2)
                        r=np.array([1,np.exp(-x),np.exp(-x-y)])
                        K=(r.sum()-r)/2
                        if not field:
                            exact=np.r_[pp(r.sum()-phi(r)),4*pp(r.sum()-phi(K))]
                            if k==0:exact/=a*a
                        else:
                            G=r[1:,None]**.875*np.array([[-1.,1.,0.],[-1.,0.,1.]])
                            B=direct_hess(r,G)[0];A,U=direct_hess(K,G)
                            exact=np.c_[pp(B).T,pp(A).T,U.T].ravel()
                            if k==0:
                                slope=3*(OM*(1.-OM)**2).sum(axis=1)/NORM
                                val=B-A-slope[:,None]*(B[0]-A[0])
                                exact=np.r_[exact,pp(val).T.ravel()/(x+y)**2]
                        np.testing.assert_allclose(calc,exact,atol=4.e-12,rtol=1.e-12)
if __name__=='__main__':unittest.main()
