"""Reconstruct and check a moment enclosure, given real witness vertices."""
from . import critical as cr,connect,rectangle as rc,scalar,exact,envelope as ev
import numpy as np
from fractions import Fraction as Q
from functools import cache
@cache
def nodal(a,b,x,y):
    a,b,x,y=map(Q,(a,b,x,y))
    assert x<=a<b<=y
    return tuple(float((a-x+(b-a)*j/3)/(y-x)) for j in range(4))
def parameters(P,lo,hi,j,k,crit):
    E=P.E[lo:hi+1];Y=P.y[j:k+1]
    if crit:Y=np.r_[P.early[:-1],Y]
    v=np.array([nodal(a,b,E[0],E[-1]) for a,b in zip(E,E[1:])])
    w=np.array([nodal(a,b,Y[0],Y[-1]) for a,b in zip(Y,Y[1:])])
    A,B=np.broadcast_arrays(v[:,None,:,None],w[None,:,None,:])
    return A.ravel(),B.ravel()
def record(rows):
    return tuple(np.concatenate(v) for v in zip(*rows))
def ynodes(y,a,b,n):
    z=(y-a)/(b-a)
    if n==2:return np.stack([1.-z,z],1)
    assert n==3
    # Degree three Bernstein coefficients of the global quadratic after
    # restriction to each narrow subinterval of the enclosure.
    t=z.reshape(-1,4)
    width=t[:,3]-t[:,0]
    second=z*z-(width[:,None]**2*np.array([0.,1./9.,1./9.,0.])).ravel()
    return np.stack([1.-2.*z+second,2.*(z-second),second],1)
def increasing(y):
    assert y.ndim==1 and len(y)>1 and np.all(np.diff(y)>0.) and np.all(np.isfinite(y))
class Profile:
    def __init__(self,z,extended=False):
        self.z=z
        self.extended=extended
        E=z['E'];Y=z['Y']
        A=None if extended else z['Y0']
        increasing(E);increasing(Y)
        if A is not None:
            increasing(A);assert 0.==A[0] and A[-1]==Y[0]
        l,h=E[0],E[-1]
        assert 0.<=l<h<=1. and Y[0]>=1.e-6
        assert Y[-1]<500.
        for k in z:
            assert np.isfinite(z[k]).all()
        self.l=l;self.h=h;self.E=E;self.y=Y;self.early=A
        self.values=scalar.Tests(l,h)
        if not extended:
            assert z['b'].shape==(69,) and z['zero'].shape==(69,44)
            self.b=self.values.alpha(z['b'])
            self.t=self.values.add(z['zero'],4,0.)
        X=z['X'];V=z['V'];c=z['counts'];d=z['ds'];S=z['T'];O=z['orders']
        assert np.all((O==4)|(O==2)) and np.issubdtype(c.dtype,np.integer)
        assert S.shape==(len(c)+1,69,46) and len(O)==len(S)
        assert X.shape==V.shape==(len(E),len(Y),23) and V.min()>1.e-9
        assert np.max(abs(X))<=1.e4 and np.max(V)<=1.e4
        assert np.max(d)<=1.e4
        assert d.shape==(len(Y)-1,2,2) and np.min(d)>=0. and d.max()<=1.e4 and np.min(d.sum(-1))>1.e-8
        assert np.min(c)>0 and sum(map(int,c))==len(Y)-1
        self.end=np.r_[0,np.cumsum(c)]
        self.T=np.stack([self.values.add(S[j],int(O[j]),float(Y[r])) for j,r in enumerate(self.end)])
        self.smallrows={}
        self.largerows={}
        self.seen=False
        self.cubics=[];self.better={}
        if 'C3' in z:
            ys=z['y3'];S3=z['C3']
            increasing(ys)
            assert S3.shape==(len(ys),69,44) and ys[0]==0.
            self.cubics=[(u,self.values.add(q,4,'c'+str(u),cubic=True)) for u,q in zip(ys,S3)]
    def cells(self):
        # Lower positive endpoint signal computed at the final y vertex.
        E=self.E;Y=self.y;z=self.z
        A=self.early
        if not self.extended:
            U=z['U0'];B=z['V0']
            assert U.shape==B.shape==(len(E),len(A),22)
            assert np.min(B)>1.e-9 and B.max()<1000. and abs(U).max()<1000.
        X=z['X'];d=z['V']
        score=0.;J=[0]
        for i in range(0 if self.extended else len(E)-1):
            a=slice(i,i+2)
            for j in range(len(A)-1):
                b=slice(j,j+2)
                Z=cr.Tube(E[a],A[b],U[a,b],B[a,b])
                alpha=Z.alpha(self.b)
                assert 0.<alpha<100.
                s=Z.faces(self.t,alpha)
                assert s<.999995,(self.l,'initial',i,j,s)
                score=max(score,s)
                self.smallrows[i,j-len(A)+1]=Z.samples(self.b)
            k=connect.entry(E[a],A[-1],U[a,-1],B[a,-1],alpha,X[a,0],d[a,0],self.T[0])
            assert k>=0,(self.l,'bridge',i)
            J.append(k)
        for t,(j0,j1) in enumerate(zip(self.end,self.end[1:])):
            V=self.T[t:t+2,:46].reshape(2,-1)
            for j in range(j0,j1):
                b=slice(j,j+2)
                D=(z['ds'][j]@V).reshape(2,46,46)
                scale=(z['ds'][j]@np.abs(V)).reshape(2,46,46)
                for i in range(len(E)-1):
                    a=slice(i,i+2)
                    r=rc.secants(E[a],Y[b],X[a,b],d[a,b],D,scale=scale)
                    assert r<.999995,(self.l,'bulk',i,j,r)
                    score=max(score,r)
        self.seen=True
        return score,max(J)
    def lower(self):
        # lower bound on delta*y*a at final endpoint by bilinear subdivision
        x=self.z['X'][:,-1,0]-self.z['V'][:,-1,0]
        assert x.min()>0.
        # (1-lambda) x is a quadratic. Include the mixed coefficient.
        g=1.-self.E
        return self.y[-1]*min(np.min(g*x),.5*np.min(g[:-1]*x[1:]+g[1:]*x[:-1]))-1.e-10
    def samples(self,j,k,crit=False,lo=0,hi=None):
        assert self.seen and 0<=j<=k<len(self.y)
        if hi is None:hi=len(self.E)-1
        assert 0<=lo<hi<len(self.E)
        cache=self.smallrows if crit else self.largerows
        rows=[]
        if crit:
            assert j==0 and not self.extended
            j=1-len(self.early)
        assert j<k
        for i in range(lo,hi):
            a=slice(i,i+2)
            for n in range(j,k):
                if (i,n) not in cache:
                    assert n>=0
                    b=slice(n,n+2)
                    v=self.E[a],self.y[b],self.z['X'][a,b],self.z['V'][a,b]
                    if crit:
                        Z=cr.low(*v)
                        row=Z.samples(self.b)
                        cap=np.max((v[2][...,0]+v[3][...,0])/v[1][None,:])
                        row[4][:]=np.minimum(row[4],cap+1.e-9)
                    else:row=cr.high(*v)
                    cache[i,n]=row
                if self.cubics and (n<0 or self.y[n+1]<=self.z['cut3']):
                    from . import refine
                    key=i,n,crit
                    if key not in self.better:self.better[key]=refine.refine(self,i,n,self.cubics,crit)
                    rows.append(self.better[key])
                else:rows.append(cache[i,n])
        return record(rows)
    def verify_fit(self,j,k,crit,lo,hi,V,e,A):
        x,y,m,r,f=self.samples(j,k,crit,lo,hi)
        l,h=self.E[[lo,hi]]
        a,b=(0. if crit else self.y[j]),self.y[k]
        u,v=parameters(self,lo,hi,j,k,crit)
        assert u.shape==v.shape==x.shape==y.shape
        assert b-a>1.e-8 and h-l>1.e-9
        assert V.shape==e.shape==(*A.shape,len(ev.N))
        assert A.shape in [(1,2),(2,2)] or (not crit and A.shape in [(1,3),(2,3)])
        assert np.min(e)>=0. and np.max(e)<1.e4 and np.max(abs(V))<1.e4 and np.max(abs(A))<1.e4
        g=np.stack([1.-u,u],1) if len(V)>1 else np.ones((len(x),1))
        t=ynodes(y,a,b,A.shape[1])
        M=(g[:,:,None]*t[:,None,:]).reshape(len(t),-1)
        left=abs(m-M@V.reshape(A.size,-1))+r
        assert np.min(M@A.ravel()-f)>1.e-9
        assert np.min(M@e.reshape(A.size,-1)-left)>1.e-10
