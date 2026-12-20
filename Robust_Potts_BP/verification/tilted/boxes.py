"""Rational subdivision for Appendix R. Floating point may choose a dual
multiplier, but each bound used for acceptance is re-evaluated on rationals."""
from collections import Counter
from fractions import Fraction as F
from pathlib import Path
from functools import lru_cache
import subprocess
import numpy as np

from poisson.compare import expcheck,ceil
from verify_fisher import step
import verify_features as vf
from tilted.coeff import CO,scale

MX=10**8
U=10**7
def lower(q,b,B,oracle,detail=False):
    assert q==6 and F(102,1000)<=b<=B<=F(82,100)
    assert b>=F(18,100) or B<=F(18,100)
    v=F(39,100) if B<=F(18,100) else F(28,100)
    a=[]
    # Improving the signal first gives an initialization for the next row.
    pts=[1000,1015,1040,1080,1140,1230,1330,1440,1500]
    if detail:pts=[1000,1007,1015,1025,1040,1060,1080,1110,1140,1180,1230,1330,1440,1500]
    for i,j in zip(pts,pts[1:]):
        r=F(i,1000);R=F(j,1000)
        for k in range(50 if i==1000 else 16):
            z=step(oracle,q,v,b,B,r,grid=detail or (k>18 and i==1000))
            if z<=v:break
            v=z
        if v>F(1,2):
            h=1-F(1,2)/v
            if R*(1-v)<vf.entropy(F(1,q),-B/5,-b/5,h,F(1),r,R):continue
        a.append((r,R,v))
    return a

class Grid:
    def __init__(self):
        self.p=subprocess.Popen([str(Path(__file__).resolve().parent/'mesh')],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
        self.n=self.calls=0
    @lru_cache(18000)
    def value(self,q,m,B,s,x,S):
        assert int(B*MX)==B*MX and int(s*MX)==s*MX
        self.p.stdin.write(f'{q} {m} {x} {int(B*MX)} {S} {int(s*MX)}\n')
        self.p.stdin.flush()
        v,k,e=self.p.stdout.readline().split()
        assert int(k)>0 and int(v)>0
        self.n+=int(k);self.calls+=1
        return F(int(v),MX)
    def close(self):
        self.p.stdin.close()
        assert self.p.wait()==0
        self.p.stdout.close()

def split(Z):
    # Entries are upper bounds at the same fixed scale.
    X=Z
    l=[X[:,0]];r=[X[:,-1]]
    while X.shape[1]>1:
        X=(X[:,:-1]+X[:,1:]+1)//2
        l.append(X[:,0]);r.append(X[:,-1])
    return np.stack(l,axis=1),np.stack(r[::-1],axis=1)

def support(Z):
    # c(1-h) + ell h + omega b majorizes each cost.
    # ell,omega have denominator 4. c has denominator 4U.
    E,H,H0,B,B0=Z.reshape(-1,5).T
    h=-H0;b=-B0
    assert 0<=h.min() and (h<=H).all() and H.max()<=U//2
    assert 0<=b.min() and (b<=B).all() and B.max()<=U
    assert E.min()>=0 and E.max()<1000*U
    e=(U*E+U-H-1)//(U-H)
    g=U*h//(U-h)
    low=U*b//(U-h)
    high=(U*B+U-H-1)//(U-H)
    rates=np.array([0,3,6,9,12,16,24,32,48,80,140,288,600],np.int64)
    slopes=np.array([-160,-96,-64,-48,-38,-30,-24,-20,-16,-12,-9,-6,-4,-3,-2,-1,
                      0,1,2,3,4,6,8,10,12,16,20,24,32,48,80,160,320],np.int64)
    # Eliminate redundant controls by taking the exact maximum first.
    w=4*e[None]-slopes[:,None]*np.where(slopes[:,None]<0,high[None],low[None])
    c=np.stack([np.maximum(0,(w-l*g[None]).max(axis=1)) for l in rates])
    ell,o=np.meshgrid(rates,slopes,indexing='ij')
    vals=np.stack([c,ell,o],axis=-1).reshape(-1,3)
    return vals,vals/np.array([4.*U,4.,4.])

def cap(q,b,B,Y,s,C,costs,bounds,e0,curve,grid,m,depth=38,verbose=False):
    assert 0<b<B<1 and 0<Y<1 and 0<s<1 and min(bounds)>0 and e0>=0
    assert C.dtype==costs.dtype==np.int64 and C.shape==(len(costs),(costs.shape[1]+1)//2,2) and costs.shape[1]%2==1
    assert C.min()>=0 and C.max()<=CO and C[:,:,1].max()<=CO//2
    assert costs.min()>0 and costs.max()<1000*U
    if not curve:return Counter()
    T=q*B/(q-1+B)
    K=(B/b)**2
    v0=min(v for r,R,v in curve)
    b0=F(int(C[:,0,0].max()),CO)
    # IVT: at Y, P <= b0 (1-w) <= (1-Y) w, w=second moment after dilution.
    assert b0*(K-v0)<=(1-Y)*v0,(float(b0),float(K),float(v0),float(Y))
    M=1+F(int(C[:,:,1].max()),CO)*(K-1)
    J0=1+s/(q-s)*(1-b/B)
    T0=min(r*v for r,R,v in curve)
    T1=M*max(R for r,R,v in curve)
    assert T0<=T1<=F(154,100) and T*Y>=F(2,100)
    hp,dp,hm,dm=bounds
    unit=CO//U
    # Elevate both input polynomials to the degree of the product.
    # Round down after each step. Their upper controls need one unit
    # of 10^-12 per elevation. The coarse upper M above uses the original
    # (unelevated) maximum and remains exact.
    T1d=C
    for j in range(C.shape[1],costs.shape[1]):
        i=np.arange(1,j,dtype=np.int64)[None,:,None]
        Z=(i*T1d[:,:-1]+(j-i)*T1d[:,1:])//j
        T1d=np.concatenate([T1d[:,:1],Z,T1d[:,-1:]],axis=1)
    H=T1d[:,:,1];D=T1d[:,:,0]
    pad=costs.shape[1]-C.shape[1]+unit-1
    top=np.stack([costs,(H+pad)//unit,-(H//unit),(D+pad)//unit,-(D//unit)],axis=2)
    store={(0,0):top}
    st=Counter()
    @lru_cache(None)
    def net(i,j):
        if (i,j) not in store:
            net(i//2,j-1)
            l,r=split(store[i//2,j-1])
            store[i&~1,j]=l;store[i|1,j]=r
        st['supports']+=1
        return support(store[i,j])
    @lru_cache(1024)
    def cover(i,j):
        den=2**j
        a=Y+(1-Y)*i/den
        z=a+(1-Y)/den
        x=int(MX*T*(a*dm+z*dp)/(dm+dp))
        x=max(x,ceil(MX*T*Y))
        x0=F(x,MX)
        assert Y*T<=x0<=T
        dx=max((T*z-x0)*dp,(x0-T*a)*dm)
        return a,z,x,dx
    @lru_cache(2048)
    def limits(l,u):
        ans=[]
        for r,R,v in curve:
            L=max(r,l/M);G=min(R,u/v)
            if G<L:continue
            f=max(l,v*L);g=min(u,M*G)
            assert f<=g
            ans.append((L,G,v,f,g))
        return ans

    def price(i,j,l,u):
        a,z,xi,dx=cover(i,j)
        iz,flt=net(i,j)
        co,el,om=flt.T
        Q=el-co+om*np.where(om>=0,float(1-a),float(1-z))
        E=[]
        for r,R,v,f,g in limits(l,u):
            # log(rho/R) <= rho/R - 1, rho in [r,R].
            P=co*float(K)-el*float(v)
            scores=P*float(R)+np.maximum(0.,-1./float(R)-P)*float(R-r)+np.maximum(Q*float(f),Q*float(g))
            c,h,w=map(int,iz[scores.argmin()])
            c=F(c,4*U);h=F(h,4);w=F(w,4)
            p=c*K-h*v
            t=h-c+w*(1-(a if w>=0 else z))
            e=p*R+max(F(0),(-1/R-p)*(R-r))+max(t*f,t*g)
            if max(p*R,p*r)+max(t*f,t*g)>=0:
                E.append((R,max(F(0),e)))
        return E

    def visit(i,j,l,u,n):
        st['nodes']+=1
        if not limits(l,u):return
        a,z,xi,dx=cover(i,j)
        x=F(xi,MX)
        ex=u*dx
        # Either one generator interpolation or log convexity of the
        # nonnegative Poisson series after multiplication by exp(c S).
        mid=int(MX*(l*hm+u*hp)/(hp+hm))
        s0=F(mid,MX)
        e1=max((s0-l)*hm,(u-s0)*hp)+(s0+u)*e0
        lo=int(l*MX);hi=ceil(u*MX)
        e2=((q-x)/x)**2*F(hi,(8*MX))*F(hi-lo,lo)**2+2*u*e0
        es=min(e1,e2)
        # These cutoffs affect scheduling only.
        if ex+es<F(13,100)+(l-v0)*F(7,10) or n>=depth:
            rows=price(i,j,l,u)
            if not rows:return
            st['trials']+=1
            keys=[mid] if e1<=e2 else [lo,hi]
            ref=max(grid.value(q,m,B,s,xi,key) for key in keys)
            if all(expcheck(e+ex+es,R*J0*ref) for R,e in rows):
                st['ok']+=1;st['two']+=int(len(keys)==2)
                st['maxdepth']=max(st['maxdepth'],n)
                return
            if n>=depth:
                raise ArithmeticError(('failed',q,*map(float,(b,B,Y,s,a,z,l,u,ex,es,ref,J0)),[(float(R),float(E)) for R,E in rows]))
        if ex>es-(u+s0)*e0 and j<22 or l==u:
            visit(2*i,j+1,l,u,n+1);visit(2*i+1,j+1,l,u,n+1)
        else:
            w=(l+u)/2
            visit(i,j,l,w,n+1);visit(i,j,w,u,n+1)
    try:
        visit(0,0,T0,T1,0)
    finally:
        if verbose:print('stats',st,'grid',grid.calls,grid.n,flush=True)
    return st
