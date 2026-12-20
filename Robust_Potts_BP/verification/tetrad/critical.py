"""Taylor majorants and Bernstein enclosures near the bifurcation."""
import math
import numpy as np
from . import rectangle as rc, envelope as ev
N=ev.N
mu=ev.mu
n,r=23,19
d=3
_,W,R,L,P=rc.nodegrid(d)
K=d+1
def times(a,b):
    s=np.broadcast_shapes(a.shape[2:],b.shape[2:])
    out=np.zeros((2,K+1)+s)
    for i in range(K+1):
        out[:,i:]+=a[:,i:i+1]*b[:,:K+1-i]
    return out
def get(x):
    return x if isinstance(x,Jet) else const(x)
class Jet:
    def __init__(self,v,b):
        self.v=v
        self.b=b
    def __neg__(x):return Jet(-x.v,x.b)
    def __add__(x,y):
        y=get(y)
        return Jet(x.v+y.v,x.b+y.b)
    def __sub__(x,y):return x+-get(y)
    def __rsub__(x,y):return -x+y
    def __mul__(x,y):
        if not isinstance(y,Jet):return Jet(x.v*y,x.b*abs(y))
        return Jet(x.v*y.v,times(x.b,y.b))
    __rmul__=__mul__
    __radd__=__add__
    def bern(x):
        A,B=x.b[:,K]
        # The interpolation error is bounded in modulus, also for complex outputs.
        z=R*np.minimum(A+L*B,B+L*A)
        e=z+5.e-12*P*P*x.b[0,0]+1.e-14
        val=(W@x.v.reshape(16,-1)).reshape(x.v.shape)
        return val,e
def const(c):
    u=np.asarray(c)
    s=u.shape or (1,)
    b=np.zeros((2,K+1)+s);b[:,0]=np.abs(u)
    return Jet(np.broadcast_to(u,(16,)+s),b)
def panel(c):
    # corner values at l,h and y0,y1
    a=np.asarray(c)
    if a.ndim==2:a=a[...,None]
    b=np.zeros((2,K+1)+a.shape[2:])
    b[:,0]=rc.posupper(a)
    b[0,1]=rc.change(a,0)
    b[1,1]=rc.change(a,1)
    return Jet(rc.grid(a,d).reshape((16,)+a.shape[2:]),b)
def genphi(w,m,small):
    # phi_m(z)=sum (-z)^j/(m+j)!
    if small:
        assert np.max(abs(w.v))<=1.
        x=1./math.factorial(23+m)
        for j in reversed(range(23)):x=1./math.factorial(m+j)-w.v*x
    else:
        assert np.max(abs(w.v))<=8. and m<=2
        x=rc.phis(w.v)[m]
    assert np.min(w.v.real)>=0.
    h=w.b.copy();h[:,0]=0.
    a=np.zeros_like(h);a[:,0]=1.
    q=a/math.factorial(m)
    for j in range(1,K+1):
        a=times(a,h)
        q+=a/math.factorial(m+j)
    return Jet(x,q)
def bpack(x):return np.concatenate([x,x[...,mu]],axis=-1)
def lin(x,b):
    return Jet(ev.tpack(x.v)@b,bpack(x.b)@abs(b))
def mat(x,b):
    # operator acting on a column of coefficients, dropping coordinate 0.
    v=x.v
    i=np.r_[np.arange(r),mu]
    q=v[:,i,None].real*b
    q[:,mu]+=v[:,mu,None].imag*b[r:]
    q[:,r:]-=v[:,mu,None].imag*b[mu]
    s=abs(b).copy()
    s[mu]+=abs(b[r:]);s[r:]+=abs(b[mu])
    return Jet(q[:,1:],x.b[:,:,i[1:],None]*s[1:])
def diag(x):
    return Jet(x.v[...,None],x.b[...,None])
def radius(g):
    return abs(ev.tun(np.concatenate([np.zeros(g.shape[:-1]+(1,)),g],axis=-1)))
def preparation(ell,y):
    ell=np.array(ell);y=np.array(y)
    assert 0.<=ell[0]<=ell[1]<=1. and 0.<=y[0]<=y[1]
    G=np.broadcast_to(1.-ell[:,None],(2,2))
    Y=np.broadcast_to(y[None,:],(2,2))
    return panel(G),panel(Y)
class Tube:
    def __init__(self,ell,y,U,dU):
        assert U.shape==dU.shape==(2,2,22)
        assert np.min(dU)>0. and 0.<y[-1]<=.1
        self.l=ell;self.y=y
        self.g,self.s=g,s=preparation(ell,y)
        self.d=diag(panel(dU));self.dd=dU
        w=np.empty((2,2,23));w[:,:,0]=0.;w[:,:,1:]=U
        self.w=w=panel(ev.tun(w))
        self.u=u=const(N)+s*w
        t=g*s*u
        assert np.min(N.real-y[-1]*(w.b[0,0]+rc.maximum(radius(dU))))>1.e-6
        assert np.max(t.b[:,0])<=.999
        self.Z=u*genphi(t,1,True)
        self.H=u*u*genphi(t,2,True)
        self.E=g*u*u*u*genphi(t,3,True)-.5*s*w*w
    def quad(self,b,c,p=2):
        m=self.y[-1]
        w=rc.maximum(radius(self.dd))
        W=np.stack([b+(1.-l)*c for l in self.l])
        V=np.max(abs(ev.tun(W.transpose(0,2,1))),axis=0)
        return .5*m**p*(V@(w*w))
    def alpha(self,z,base=None,details=False):
        # Explicit upper bound on alpha from the sixth-order scalar comparison.
        b,a,f=np.split(z[:,None],3,axis=0)
        from .exact import mulop
        c=mulop().astype(float)@b
        g,s,u,H,Z,E=self.g,self.s,self.u,self.H,self.Z,self.E
        if base is None:
            x=float(self.l[0]);base=(7./3.)*(1.-x)+12.*x-5.*x*x/(1.+x)
        val=lin(E,b)-lin(H,a)-g*lin(H,c)+base*(lin(u,b)+s*lin(u,a))
        # at fixed alpha the gradient in U is c-Z*(b+y*(a+g*c))+y*alpha*(b+y*a)
        grad=mat(const(1.),c) if False else mat(const(np.ones(r)),c)
        grad=grad+mat(s*base-Z,b)+mat(s*(s*base-Z),a)-mat(g*s*Z,c)
        grad=grad*self.d
        v,e=val.bern();G,T=grad.bern()
        m=self.y[-1]
        w=rc.maximum(radius(self.dd))
        q=.5*m*((abs(ev.tun(b.T))+m*(abs(ev.tun(a.T))+(1.-self.l[0])*abs(ev.tun(c.T))))@(w*w))
        hi=(v+e+(abs(G)+T).sum(1)+q)[:,0]
        # upper/lower bound on partial alpha, whose sign must be negative
        slope=lin(u,b)+s*lin(u,a)
        h,k=slope.bern()
        rad=m*(rc.maximum(self.dd)@(abs(b[1:])+m*abs(a[1:])))
        lo=-h[:,0]-k-rad;up=-h[:,0]+k+rad
        assert np.min(lo)>1.e-6
        alpha=base+np.maximum(hi/lo,hi/up)
        # A single constant is used unless the caller checks an affine bound.
        return (alpha,h,k,rad,hi) if details else float(alpha.max()+3.e-9)
    def faces(self,t,a,verbose=False):
        b,c,f=np.split(t,3)
        assert b.shape==(23,44)
        g,s,u,H,Z,W0=self.g,self.s,self.u,self.H,self.Z,self.w
        q=self.quad(b,c)
        result=[]
        for ex in [0.,a]:
            v=lin(W0,c)+lin((s*ex)*u-H,b)-lin(g*H,c)
            G=mat(const(np.ones(r)),c)+mat(s*(s*ex-Z),b)-mat(g*s*Z,c)
            G=G*self.d
            x,e=v.bern();M,p=G.bern()
            j=np.arange(44)
            diag=M[:,j//2,j]*np.tile([1.,-1.],22)
            if diag.min()<=1.e-12:return np.inf
            val=(x+e+q+(abs(M)+p).sum(1)-abs(diag))/diag
            result.append(val.max())
            if verbose:print('jet',result[-1],'diag',diag.min(),'err',np.max((e+p.sum(0))/diag))
        return max(result)
    def samples(self,z):
        a=self.alpha(z)
        v=self.w-self.g*self.H
        x,e=v.bern()
        d=rc.grid(radius(self.dd),3).reshape(16,-1)
        return records(self.l,self.y,x,d+e,np.full(16,a))
def points(ell,y):
    x=rc.points(*ell,d);t=rc.points(*y,d)
    return np.repeat(x,d+1),np.tile(t,d+1)
def records(ell,y,z,e,A):
    return (*points(ell,y),z,e,A)
def high(ell,y,x,d0):
    u=rc.centeru(x)
    v=d0.copy();v[...,0]=0.
    w=abs(ev.tun(v))
    g,s=preparation(ell,y)
    a=panel(u);t=g*s*a
    assert rc.minimum(u.real).min()>0.
    Z=s*a*genphi(t,1,False)
    h,e=Z.bern()
    b=rc.minimum(u.real)-y[-1]*rc.maximum(w)
    assert b.min()>=0.
    b=b*((1.-ell[-1])*y[0])
    assert b.max()<=8.
    exp=rc.phis(b)[0]+1.e-12
    # degree three in y, degree one in lambda
    R=s*s*panel(w)
    vr,r0=R.bern()
    A=s*panel(x[...,0]+d0[...,0])
    p,q=A.bern()
    return records(ell,y,h,e+exp*(vr+r0),(p+q)[:,0])
def low(ell,y,x,d0):
    # Turn a bilinear chart for u into one for U=(u-N)/y.
    assert y[0]>0.
    A=(x[...,1:]-ev.tpack(N)[1:])/np.asarray(y)[None,:,None]
    slope=abs(A[:,1]-A[:,0])
    extra=(y[1]-y[0])/(4.*y[0])*slope
    err=d0[...,1:]+extra[:,None,:]+4.e-14/y[0]
    return Tube(ell,y,A,err)
