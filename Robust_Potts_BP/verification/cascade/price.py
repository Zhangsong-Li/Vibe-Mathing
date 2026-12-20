from fractions import Fraction as F
from functools import lru_cache
from collections import Counter
from cascade.trace import RAW, transformed
from poisson.compare import ceil,expcheck
from tilted.boxes import split, Grid
import numpy as np
from time import monotonic
M=10**8
D=10**4

def half(A):
    # Subdivide at the midpoint with downward rounding.
    t=A.shape[1]
    U=A.copy();V=A.copy()
    for j in range(1,t):
        A=(A[:,1:]+A[:,:-1])//2
        U[:,j]=A[:,0];V[:,-j-1]=A[:,-1]
    return U,V

def support(base,rows):
    V,T,N,J,E=base
    assert len(rows)>=2
    A=np.asarray(rows,dtype=np.int64)
    assert A.shape==(len(rows),4) and abs(A).max()<=300000
    assert A[:,1].min()>=0 and A[:,3].min()==0 and A[:,3].max()<=5500
    for v in (V,N,J,T,E):assert np.abs(v).max()<=100*RAW
    # floor errors in E,V,N,J are <300 units at 10^-10
    # after at most 16 substitutions. T is rounded DOWN.
    P=[]
    for a,i,w,g in A:
        W=D*E-a*N-w*J+(i*V-g*T)[:,None]
        C=(W.max(axis=0)+D-1)//D+30000
        P.append(C)
    return np.stack(P),A

def tree(base,planes):
    V,T,N,J,E=base
    assert len(planes) in (1,2,4,8,16,32)
    def rec(l,r,A):
        if l+1==r:
            yield support((V,T,*np.split(A,3,axis=0)),planes[l])
            return
        u,w=half(A)
        yield from rec(l,(l+r)//2,u)
        yield from rec((l+r)//2,r,w)
    return list(rec(0,len(planes),np.r_[N,J,E]))

def cap(q,b,B,Y,s,C,costs,bounds,e0,curve,grid,m,n0,planes,base=None,depth=35,verbose=False):
    assert q==5 and 0<b<B<1 and 0<Y<1 and 0<s<1 and min(bounds)>0 and e0>=0
    assert C.dtype==costs.dtype==np.int64 and C.shape==(len(costs),(costs.shape[1]+1)//2,2)
    assert C.min()>=0 and C.max()<=10**12 and C[:,:,1].max()<=5*10**11
    assert costs.min()>0 and costs.max()<100*10**7
    if not curve:return Counter()
    T=q*B/(q-1+B)
    K=(B/b)**2
    v0=min(v for r,R,v,*_ in curve)
    b0=F(int(C[:,0,0].max()),10**12)
    assert b0*(K-v0)<=(1-Y)*v0,(float(b0),float(K),float(v0),float(Y))
    M0=1+F(int(C[:,:,1].max()),10**12)*(K-1)
    J0=1+s/(q-s)*(1-b/B)
    T0=min(r*v for r,R,v,*_ in curve)
    T1=M0*max(R for r,R,v,*_ in curve)
    assert T0<=T1<=F(154,100) and T*Y>=F(2,100)
    hp,dp,hm,dm=bounds
    if base is None:base=transformed(q,b,B,Y,s,C,costs,n0)
    start=monotonic()
    L=tree(base,planes)
    level=len(planes).bit_length()-1
    store={(i,level):z for i,z in enumerate(L)}
    st=Counter()
    @lru_cache(None)
    def net(i,j):
        if (i,j) not in store:
            if (i//2,j-1) not in store:net(i//2,j-1)
            A,pre=store[i//2,j-1]
            l,r=split(A)
            store[i&~1,j]=l,pre;store[i|1,j]=r,pre
        A,pre=store[i,j]
        c=A.max(1)
        z=pre.astype(float)/D
        h,t,o,g=z.T
        return c,pre,np.maximum(c/RAW,c/RAW*float(K)),h,t,g*float(K)
    @lru_cache(None)
    def cover(i,j):
        den=2**j
        a=Y+(1-Y)*i/den
        z=a+(1-Y)/den
        x=int(M*T*(a*dm+z*dp)/(dm+dp))
        x=max(x,ceil(M*T*Y))
        x0=F(x,M)
        assert Y*T<=x0<=T
        dx=max((T*z-x0)*dp,(x0-T*a)*dm)
        return a,z,x,dx
    @lru_cache(4096)
    def limits(l,u):
        ans=[]
        for r,R,v,*_ in curve:
            L=max(r,l/M0);G=min(R,u/v)
            if G<L:continue
            f=max(l,v*L);g=min(u,M0*G)
            assert f<=g
            ans.append((L,G,v,f,g))
        return ans
    def price(i,j,l,u):
        c,pre,ci,hs,vs,gs=net(i,j)
        rows=[]
        for r,R,v,f,g in limits(l,u):
            p=ci-vs*float(v)
            Z=p*float(R)+np.maximum(0.,-1./float(R)-p)*float(R-r)+np.maximum(hs*float(f),hs*float(g))
            j0=int(np.argmin(np.where(gs==0.,Z,1.e9)))
            j1=int(np.argmin(Z+gs))
            def adj(a,check=False):
                co=F(int(c[a]),RAW)
                h,t,o,z=(F(int(x),D) for x in pre[a])
                p=max(co,co*K)-v*t
                if check and max(p*R,p*r)+max(h*f,h*g)<0:return None
                return R*p+max(0,(-1/R-p)*(R-r))+max(h*f,h*g)+z*K
            assert int(pre[j0,3])==0
            e=adj(j0,True)
            if e is None:continue
            if j0==j1 or 2*int(pre[j1,3])*K>D:j1=j0
            G=min(e,adj(j1)) if j1!=j0 else e
            rows.append((R,max(F(0),e),max(F(0),G)))
        return rows
    def visit(i,j,l,u,n):
        st['nodes']+=1
        if not limits(l,u):return
        a,z,xi,dx=cover(i,j)
        x=F(xi,M)
        ex=u*dx
        mid=int(M*(l*hm+u*hp)/(hp+hm))
        s0=F(mid,M)
        e1=max((s0-l)*hm,(u-s0)*hp)+(s0+u)*e0
        lo=int(l*M);hi=ceil(u*M)
        e2=((q-x)/x)**2*F(hi,(8*M))*F(hi-lo,lo)**2+2*u*e0
        es=min(e1,e2)
        if ex+es<F(11,100)+(l-v0)*F(3,5) or n>=depth:
            rows=price(i,j,l,u)
            if not rows:return
            st['trials']+=1
            keys=[mid] if e1<=e2 else [lo,hi]
            ref=max(grid.value(q,m,B,s,xi,key) for key in keys)
            if all(expcheck(e+ex+es,R*J0*ref/2) and expcheck(max(F(0),E)+ex+es,R*J0*ref) for R,e,E in rows):
                st['ok']+=1;st['two']+=int(len(keys)==2)
                st['maxdepth']=max(st['maxdepth'],n)
                return
            if n>=depth:
                raise ArithmeticError(('failed',q,*map(float,(b,B,Y,s,a,z,l,u,ex,es,ref,J0)),[(float(R),float(e),float(E)) for R,e,E in rows]))
        if ex>es-(u+s0)*e0 and j<22 or l==u:
            visit(2*i,j+1,l,u,n+1);visit(2*i+1,j+1,l,u,n+1)
        else:
            w=(l+u)/2
            visit(i,j,l,w,n+1);visit(i,j,w,u,n+1)
    try:
        for i in range(len(planes)):
            visit(i,level,T0,T1,0)
            if verbose:print('part',i,len(planes),st['ok'],grid.calls,round(monotonic()-start,3),flush=True)
    finally:
        if verbose:print('stats',st,'grid',grid.calls,grid.n,flush=True)
    return st
