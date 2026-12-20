"""Verifier for nonnegative scalar radial derivatives on the whole simplex."""
from . import envelope as ev, exact, initial, scanner, axis, stream
from fractions import Fraction as Q
from functools import cache
from math import ceil
import numpy as np
import time
_E=Q(2718281828459045,10**15)
@cache
def upper(i):
    return _E**int(i)
def dyadic(z):
    if z>=1:return 1.
    if not z:return 0.
    k=0
    while z<Q(1,2):z*=2;k+=1
    return float(Q(ceil(128*z),128*(1<<k)))
def cap(h,L):
    if h==1 or not sum(L):return 1.
    x,y,z=map(int,L)
    u=upper(z)+upper(y+z)+upper(x+y+z)-3
    return dyadic(4*Q(h)/(u*(1-Q(h))))
@cache
def radii(h):
    vs=[int(a[0]) for a in axis.mesh(0)]
    return np.array([[[cap(h,(i,j,k)) for k in vs] for j in vs] for i in vs])
def envelope(t,l,h):
    b=np.abs(t).reshape(3,-1)
    return (np.array([[0.,1.,2.],[1.,1.-l,1.-l]])@b).reshape(46,-1)
def tail(w,T):
    assert 22<=T<=75 and (Q(1084,1000)**31>12)
    r=float(Q(1084,1000)*Q(3102,3200)**int(T))
    # 3102/3200 > exp(-1/32), by exp(-x)<=1-x+x^2/2.
    c=w[:,:23];d=w[:,23:];p=abs(d).sum(1)
    z=(3.*p+2.*abs(c).sum(1))*(32*r**31)
    z+=192*r**7*(p-abs(d[:,12])-abs(d[:,18]))
    z+=(2*r+8*r**7+22*r**21)*np.maximum(-d[:,18],0.)
    return d[:,12]-z
def coefficients(t,l,h,flags,r=1.):
    W=ev.controls(t,l,h,r)
    W[:,:23,flags]-=W[:,23:,flags]
    return W
def horizon(t,l,h,flags=None):
    B=envelope(t,l,h).sum(0)
    H=np.full(t.shape[1],99,dtype=np.int32)
    for j in range(23,76,2):
        # minimum posterior is at most 4 exp(-j)
        z=dyadic(4*Q(h)/((1-Q(h))*(upper(j)-4))) if h<1. else 1.
        w=ev.controls(t,l,h,z) if flags is None else coefficients(t,l,h,flags,z)
        ok=np.min(tail(w,j),axis=0)>3.e-11*B
        H[(H==99)&ok]=j
        if H.max()<=75:break
    return H
class Tests:
    """A batch sharing a correlation interval."""
    def __init__(self,l,h):
        assert 0.<=l<h<=1.
        self.l=l;self.h=h
        self.T=[];self.index=[];self.degree=[];self.cubic=[]
    def add(self,t,order,name,project=True,cubic=False):
        assert order in (2,4,6)
        if cubic:assert order==4 and project
        if order==4 and project:t=exact.fix(t,'c' if cubic else 's')
        assert np.isfinite(t).all() and abs(t).max()<1.e7
        assert t.ndim==2 and len(t)==69
        self.T.append(t);self.index.extend([(name,i) for i in range(t.shape[1])])
        self.degree.extend([order]*t.shape[1]);self.cubic.extend([cubic]*t.shape[1])
        return t
    def alpha(self,z,name='a'):
        z=exact.lift(z,'a')
        b,a,f=np.split(z,3)
        w=exact.mulop()@b
        self.add(np.r_[b,np.zeros(46)][:,None].astype(float),6,name+'0')
        self.add(np.r_[a,w,f][:,None].astype(float),4,name+'1',False)
        return z.astype(float)
    def start(self,X):
        t=np.concatenate(self.T,axis=1)
        self.D=np.array(self.degree)
        f=np.array(self.cubic)
        self.K=coefficients(t,self.l,self.h,f).transpose(1,0,2)
        self.B=envelope(t,self.l,self.h)
        self.B[:23,f]+=self.B[23:,f]
        self.H=horizon(t,self.l,self.h,f)
        self.e=(2.8e-13*(X.E@self.B)).ravel()
        self.radius=radii(self.h)
        self.score=np.full(t.shape[1],1.e100)
        assert np.max(self.H)<=75,[(self.index[i],x) for i,x in enumerate(self.H) if x>75][:12]
        assert np.min(self.e)>1.e-26
        return int(max(self.H))
    def check(self,X,I,V,chunk=4500,kmax=280):
        S=X.i[I];L=X.lo[I].sum(1)
        tiny=L==0
        if tiny.any():
            ids=I[tiny];p=initial.first()[tuple(ids.T)]
            for o in np.unique(self.D):
                b=ids.sum(1)>=o
                j=np.where(self.D==o)[0]
                R=self.K[:,:,j]
                Y=(p[b]@R.reshape(46,-1)).reshape(np.sum(b),6,-1)
                # First cube includes exact powers through order five.
                tol=2.e-14*(abs(p[b])@self.B[:,j])+self.e[j]*(1.2e-20/2.8e-13)
                s=scanner.curves(Y,np.ones(len(Y)),tol)
                self.score[j]=np.minimum(self.score[j],s)
        active=(L>0)&(L<self.H.max())
        if not active.any():return
        keep=np.flatnonzero(active)
        r=self.radius[tuple(S[keep].T)]
        # sort by the geometric domain, discarding columns already certified by the tail
        m=np.argsort(L[keep]);q=keep[m]
        r=r[m]
        for i in range(0,len(q),chunk):
            u=q[i:i+chunk]
            z=r[i:i+len(u)]
            j=np.flatnonzero(self.H>L[u[0]])
            W=V[u,0]
            for a in range(0,len(j),kmax):
                jj=j[a:a+kmax]
                K=self.K[:,:,jj].reshape(46,-1)
                C=(W@K).reshape(len(u),6,-1)
                v=scanner.curves(C,z,self.e[jj])
                self.score[jj]=np.minimum(self.score[jj],v)
    def close(self):
        bad=np.where(~(self.score>0.))[0]
        if len(bad):raise ValueError(self.l,self.h,len(bad),[(self.index[i],float(self.score[i])) for i in bad[:10]])
        return len(self.score)
