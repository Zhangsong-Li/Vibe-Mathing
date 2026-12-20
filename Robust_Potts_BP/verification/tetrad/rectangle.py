"""The pointwise support test with interpolation in correlation and size."""
from . import envelope as ev
from functools import cache
from fractions import Fraction as F
import numpy as np
import math
n=23;r=19;mu=ev.mu
@cache
def nodegrid(D):
    # Bernstein coefficients from equidistant ordinates
    assert D in (2,3,4,5,6)
    # use rationals throughout the small matrix inversion
    C=np.array([[math.comb(D,k)*F(i,D)**k*F(D-i,D)**(D-k) for k in range(D+1)] for i in range(D+1)],dtype=object)
    p=np.concatenate([C,np.eye(D+1,dtype=int)],axis=1)
    for i in range(D+1):
        p[i]/=p[i,i]
        for j in range(D+1):
            if j!=i:p[j]-=p[i]*p[j,i]
    W=p[:,D+1:]
    assert np.all(W@C==np.eye(D+1))
    B=np.array(W,dtype=float)
    # product of nodal factors on [k/D,(k+1)/D]; Bernstein bound
    R=F(0);L=F(0)
    import itertools
    def vmax(vs):
        t=len(vs)
        b=[F(1)]
        for j,(a,c) in enumerate(vs):
            b=[(b[i]*a if i<=j else F(0))+(b[i-1]*c if i else F(0)) for i in range(j+2)]
        return max(abs(x)/math.comb(t,i) for i,x in enumerate(b))
    for i in range(D):
        vs=[(F(i-j,D),F(i+1-j,D)) for j in range(D+1)]
        R=max(R,vmax(vs))
        L=max(L,sum(vmax(vs[:k]+vs[k+1:])*F(D**D,math.factorial(k)*math.factorial(D-k)) for k in range(D+1)))
    return B,np.kron(B,B),float(R),float(L),float(max(sum(map(abs,t)) for t in W))
def norms(k):
    u=np.abs(k[...,0:r]).copy()
    u[...,mu]+=np.abs(k[...,r:])
    return u
def cmod(a):
    return np.hypot(a.real,a.imag)
def phis(z):
    # |z|<=8, real part nonnegative. Include the constant term.
    t=-.125*z
    y=1./math.factorial(21)
    for i in range(20,1,-1):
        y=1./math.factorial(i)+t*y
    f=1.+t*y;e=1.+t*f
    for i in range(3):
        y=.25*((1.+e)*y+f);f=.5*(1.+e)*f;e=e*e
    return e,f,y
def centeru(x):
    w=np.array(x,copy=True)
    w[...,0]=1.
    return ev.tun(w)
def points(a,b,D):
    s=np.arange(D+1)/D
    return (1.-s)*a+s*b
def grid(k,D):
    # k.shape=(2,2,n)
    s=np.arange(D+1)/D
    w=np.stack([1.-s,s],axis=1)
    return (np.kron(w,w)@k.reshape(4,-1)).reshape(D+1,D+1,-1)
def vals(ell,y,x,d,t,D=3):
    Delta=points(*(1.-np.asarray(ell)),D)[:,None,None]
    Y=points(*y,D)[None,:,None]
    A=grid(x,D)
    a=A[...,:1];u=centeru(A)
    V=grid(d,D)
    W=u*(Delta*Y)
    assert W.real.min()>=0. and np.max(cmod(W))<=8.
    E,F,H=phis(W);Z=u*F;H=u*u*H
    m=t.shape[2]
    B=grid(np.stack([t,t]),D).reshape(D+1,D+1,2*n,m)
    b,c=B[:,:,:n],B[:,:,n:]
    h=ev.tpack(Y*(a*u-H))[...,None,:]@b+ev.tpack(Z)[...,None,:]@c
    ga=ev.tpack(Y*u)[...,None,:]@b
    # real block representation
    p=Y*Y*(a-Z);q=Y*E
    ix=np.r_[np.arange(r),mu]
    G=p[...,ix,None].real*b+q[...,ix,None].real*c
    G[...,mu,:]+=p[...,mu,None].imag*b[...,r:,:]+q[...,mu,None].imag*c[...,r:,:]
    G[...,r:,:]-=p[...,mu,None].imag*b[...,mu,:]+q[...,mu,None].imag*c[...,mu,:]
    G[...,:1,:]=ga
    return np.concatenate([h,G*V[...,None]],axis=2)
def posupper(p):
    # slice of a multi-affine array at all corners
    return np.max(abs(p),axis=(0,1))
def maximum(g):
    return np.max(g,axis=(0,1))
def minimum(g):
    return np.min(g,axis=(0,1))
def change(p,ax):
    return np.max(abs(np.diff(p,axis=ax)),axis=(0,1))
def coef(z,ax):
    return np.stack([posupper(z),change(z,ax)])
def product(p,q,k):
    # nonnegative Taylor majorants up to index k
    n=min(k+1,len(p)+len(q)-1)
    a=np.zeros((n,)+np.broadcast_shapes(p.shape[1:],q.shape[1:]))
    for i in range(min(n,len(p))):
        j=min(len(q),n-i)
        a[i:i+j]+=p[i]*q[:j]
    return a
def plus(p,q):
    if len(q)>len(p):return plus(q,p)
    a=p.copy();a[:len(q)]+=q
    return a
def phi_jet(t,u,K):
    d=t[1]*u[0]+t[0]*u[1];e=t[1]*u[1]
    # v^r/r! = ((d t + e t^2)^r)/r!
    h=np.zeros((3,K+1,r))
    for j in range(K+1):
        for m in range(j+1):
            if j+m>K:break
            b=math.comb(j,m)*(d**(j-m))*(e**m)
            for i in range(3):
                h[i,j+m]+=b/math.factorial(j+i)
    return h
def remainder(ell,y,x,d,t,D,ax,scale=None):
    a=x[...,0,None];u=centeru(x)
    Y=np.array(y)[None,:,None]+np.zeros((2,1,1))
    T=Y*(1.-np.array(ell)[:,None,None])
    w=coef(u,ax);T=coef(T,ax);Y=coef(Y,ax);A=coef(a,ax)
    V=coef(d,ax);da=V[:,:1]
    V=norms(V);V[:,0]=0.
    def col(p):
        H=np.stack([p,p]).transpose(0,1,3,2)
        return coef(H,ax).transpose(0,2,1)
    # for error in one real output from real/complex rows
    def pack(q):
        return np.concatenate([q,q[:,mu]],axis=1)
    K=D+1
    E,P,Q=phi_jet(T,w,K)
    def mul(s,t):return product(s,t,K)
    Z=mul(P,w);H=mul(Q,mul(w,w))
    # scalar value + sum of absolute products of first derivatives and radii
    S0=mul(Y,plus(plus(mul(A,w),H),mul(da,w)))
    S1=mul(mul(Y,Y),mul(plus(A,Z),V))
    S2=plus(Z,mul(Y,mul(E,V)))
    b,c=col(t[:,:n]),col(t[:,n:])
    pb,pc=pack(plus(S0,S1)),pack(S2)
    out=np.zeros(t.shape[-1])
    for i in range(len(b)):
        if K-i<len(pb):out+=pb[K-i]@b[i]
        if K-i<len(pc):out+=pc[K-i]@c[i]
    if scale is None:
        return out,pb[0]@b[0]+pc[0]@c[0]
    # Use unsigned summands, including cancellation in the two endpoint supports.
    assert scale.shape==t.shape
    return out,pb[0]@np.max(scale[:,:n],0)+pc[0]@np.max(scale[:,n:],0)
def products(ell,y,x,d,t,loose=False):
    # second order terms in the enclosure variables
    b=t[:,:n];c=t[:,n:]
    Y=max(y)
    w=maximum(d);da=w[0];w[0]=0.
    u=centeru(x)
    v=cmod(ev.tun(w))
    if not loose:
        assert np.min(u.real-v*Y)>=0.
    emin=(1.-max(ell))*min(y)*(minimum(u.real)-v*Y)
    emax=phis(emin)[0]
    # contraction of mixed and quadratic terms
    p=np.max(abs(b),axis=0)
    g=np.stack([b+(1.-a)*c for a in ell])
    q=maximum(cmod(ev.tun(g.transpose(0,1,3,2)))).T
    return Y**2*da*(w@p)+.5*Y**3*((emax*v*v)@q)
def secants(ell,y,x,d,t,D=3,pr=0,returnall=False,scale=None):
    # x,d are stored at ell and y corners; only u-coordinate radii scaled by y
    assert x.shape==d.shape==(2,2,n)
    assert t.shape==(2,2*n,2*n)
    V=vals(ell,y,x,d,t,D)
    _,W,R,L,P=nodegrid(D)
    Q=(W@V.reshape(len(W),-1)).reshape(len(W),n+1,-1)
    e0,bound=remainder(ell,y,x,d,t,D,0,scale)
    e1,_=remainder(ell,y,x,d,t,D,1)
    err=R*np.minimum(e0+L*e1,e1+L*e0)
    # Absolute arithmetic allowance of Appendix T
    ar=3.e-12*P**2*bound+1.e-19
    r=products(ell,y,x,d,t)
    G=Q[:,1:];H=Q[:,0]
    ix=np.arange(2*n)
    diag=G[:,ix//2,ix]*np.tile([1.,-1.],n)
    m=H+abs(G).sum(axis=1)-abs(diag)
    rem=err+ar+r
    if np.any(diag<=1.e-19):return np.inf if not returnall else (np.inf,None)
    bound=np.stack([m/diag,err/diag,ar/diag,r/diag])
    score=bound.sum(0)
    i,j=np.unravel_index(np.argmax(score),score.shape)
    if pr:print('target',j,'parts',np.round(bound[:,i,j],5),'max',np.round(bound.max((1,2)),5))
    if returnall:return score[i,j],score.max(0)
    return score[i,j]
