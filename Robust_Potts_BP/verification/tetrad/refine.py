"""Additional cubic comparison. The numbers produced by the centering
iteration only choose where the Taylor enclosure is evaluated."""
from . import critical as cr, rectangle as rc, envelope as ev, exact
from .critical import lin,mat,panel,const
import numpy as np
N=ev.N
def combine(G):
    A=(G[:,::2]-G[:,1::2])*.5
    B=(G[:,::2]+G[:,1::2])*.5
    L=np.linalg.inv(A)
    P=np.stack([L,-L],2).reshape(22,44)
    R=L@B;Q=P
    for i in range(7):
        Q=P-R@abs(Q)
        if np.max(abs(Q))>1.e3:return np.eye(44)
    W=np.stack([np.maximum(Q,0.),np.maximum(-Q,0.)],1).reshape(44,44)
    return W
def pick(Y,t,with_error=False):
    assert t[0][0]==0. and all(a[0]<b[0] for a,b in zip(t,t[1:]))
    target=np.mean(Y)
    k=sum(q[0]<target for q in t)
    if k==len(t):
        u=t[-1][1]
        return (u,1.e-14*abs(u)) if with_error else u
    s=t[k-1];r=t[k]
    v=float(np.clip((target-s[0])/(r[0]-s[0]),0.,1.))
    a=s[1]*(1.-v);b=r[1]*v
    return (a+b,1.e-14*(abs(a)+abs(b))) if with_error else a+b
def seed(x,y,a,U,t):
    b,c,f=np.split(t,3)
    h=b+(1.-x)*c
    L=x*c-(1.-y*a)*b
    v=U
    for i in range(8):
        u=N+y*ev.tun(np.r_[0.,v])
        _,s,q=rc.phis((1.-x)*y*u)
        r=v@L[1:]-x*ev.tpack(u*u*q)@h
        j=ev.tpack(ev.tun(np.eye(23))[1:]*u*s)
        G=L[1:]-x*y*(j@h)
        if np.max(abs(r[::2]-r[1::2]))<1.e-12:break
        v=v+np.linalg.solve((G[:,::2]-G[:,1::2]).T,r[1::2]-r[::2])
    return v
def source(P,i,n):
    a=slice(i,i+2);l=P.E[a]
    if n<0:
        m=n+len(P.early)-1;b=slice(m,m+2)
        Y=P.early[b];U=P.z['U0'][a,b];d=P.z['V0'][a,b]
        z=cr.Tube(l,Y,U,d)
        At=z.alpha(P.b)
        u=np.stack([Y,Y])*.5*At
        return l,Y,U,d,u,u
    b=slice(n,n+2);Y=P.y[b];X=P.z['X'][a,b];V=P.z['V'][a,b]
    U=(X[...,1:]-ev.tpack(N)[1:])/Y[None,:,None]
    dif=np.abs(U[:,0]-U[:,1])[:,None,:]
    d=V[...,1:]+dif*((Y[1]-Y[0])/(4.*Y[0]))+4.e-13/Y[0]
    return l,Y,U,d,X[...,0],V[...,0]
def transform(l,Y,U,d,a,e,t,pr=0,theta=None):
    if theta is None:theta=abs(t)*1.e-14
    eb,ec,_=np.split(theta,3)
    bound=cr.radius(rc.maximum(abs(U)+d))
    h0=(abs(N)+Y[-1]*bound)**2
    # Entire original box. At the actual point Re(u)>=0 and |H|<=|u|^2/2.
    f=1.+Y[-1]*np.max(abs(a)+e)
    coefferr=cr.bpack(f*bound+l[-1]*h0)@eb+cr.bpack(l[-1]*(bound+h0))@ec
    V=np.stack([[seed(x,y,a[j,k],U[j,k],t) for k,y in enumerate(Y)] for j,x in enumerate(l)])
    assert np.isfinite(V).all() and abs(V).max()<2.e3
    d0=rc.maximum(d+abs(U-V))+2.e-11
    g,s=cr.preparation(l,Y)
    h=panel(np.stack([l,l],axis=1))
    w=panel(ev.tun(np.concatenate([np.zeros((2,2,1)),V],axis=-1)))
    u=const(N)+s*w
    assert np.min(u.v.real)>0. and np.max(abs((g*s*u).v))<=8.
    Z=u*cr.genphi(g*s*u,1,False)
    H=u*u*cr.genphi(g*s*u,2,False)
    b,c,f=np.split(t,3)
    q=const(np.ones(19))
    J=h*lin(w,c)-lin(w,b)-h*lin(H,b)-h*g*lin(H,c)
    A=cr.diag(h)*mat(q,c)-mat(q,b)-cr.diag(h*s)*mat(Z,b)-cr.diag(h*g*s)*mat(Z,c)
    F=[];G=[]
    for k in [-1.,1.]:
        z=s*panel(a+e*k)
        v,p=(J+z*lin(w,b)).bern()
        M,r=(A+cr.diag(z)*mat(q,b)).bern()
        if k<0:
            W=combine(A.v.mean(0)+np.mean(s.v*panel(a).v)*b[1:])
            assert (W>=0.).all() and W.max()<1.e5
        err=5.e-13
        B=np.repeat(np.eye(22),2,axis=1)*np.tile([1.,-1.],22)
        F.append((v+p+err+coefferr)@W)
        G.append(abs(M@W-B)+(r+err)@W)
    F=np.concatenate(F);G=np.concatenate(G)
    # Quadratic remainder on the segment from V to the true value.
    E=np.max(abs(ev.tun(np.stack([(b+(1.-x)*c).T for x in l]))),axis=0)
    R=(.5*l[-1]*Y[-1]**2)*(W.T@E)
    cap=np.min(rc.grid((a+e)[...,None],3))
    rad=d0
    assert rad.max()<1.e4
    un=ev.tun(np.concatenate([np.zeros((2,2,1)),V],axis=-1))
    real=rc.minimum(un.real)
    assert np.min(N.real+np.minimum(Y[0]*real,Y[1]*real))>=0.
    for j in range(12):
        g0=cr.radius(rad)
        mx=np.max(F+np.einsum('r,qrp->qp',rad,G),axis=0)
        r=mx+R@(g0*g0)
        extra=2.e-9+1.e-10*(np.max(abs(F),axis=0)+np.max(G,axis=0).T@rad+R@(g0*g0))
        new=np.maximum(0.,(r+extra).reshape(-1,2).max(1))
        rad=np.minimum(rad,new)
    if pr:print('ref',l,Y,rad.max(),rad[:5],W.max(),flush=True)
    return V,np.broadcast_to(rad,V.shape)
def trial(P,i,n,t):
    l,Y,U,d,a,e=source(P,i,n)
    return transform(l,Y,U,d,a,e,pick(Y,t))
def refine(P,i,n,t,crit):
    l,Y,U,d,a,e=source(P,i,n)
    t0,theta=pick(Y,t,True)
    X,R=transform(l,Y,U,d,a,e,t0,theta=theta)
    if crit:
        tube=cr.Tube(l,Y,X,R)
        row=tube.samples(P.b)
        if n>=0:
            cap=np.max((a+e)/Y[None,:])
            row[4][:]=np.minimum(row[4],cap+1.e-9)
        return row
    g,s=cr.preparation(l,Y)
    v=panel(ev.tun(np.concatenate([np.zeros((2,2,1)),X],axis=-1)))
    u=const(N)+s*v
    Z=s*u*cr.genphi(g*s*u,1,False)
    m,p=Z.bern()
    t=cr.radius(R[0,0])
    b=rc.minimum(ev.tun(np.concatenate([np.zeros((2,2,1)),X],axis=-1)).real)-t
    h=N.real+np.minimum(b*Y[0],b*Y[-1])
    assert h.min()>=0.
    ex=rc.phis(h*((1.-l[-1])*Y[0]))[0]+1.e-11
    r=rc.grid(np.stack([Y*Y,Y*Y])[...,None],3).reshape(-1,1)
    q,w=(s*panel(a+e)).bern()
    return cr.records(l,Y,m,p+r*ex*t,(q+w)[:,0])
