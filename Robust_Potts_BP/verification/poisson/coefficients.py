"""Symmetric generator coefficient inequalities. All acceptance tests are integer.
The basis uses ordered color coordinates, grouped by the occupancy of draws.
"""
from collections import Counter, defaultdict
from fractions import Fraction as F
from functools import lru_cache
from math import comb, prod, factorial
import numpy as np
import sys
@lru_cache(None)
def pp(n,q):
    if n==0:return [()]
    if q==0:return []
    return [(j,)+v for j in range(n,0,-1) for v in pp(n-j,q-1) if not v or j>=v[0]]
def fall(n,k):
    return factorial(n)//factorial(n-k)
def perm(a):
    return tuple(sorted([j for j in a if j],reverse=True))

@lru_cache(None)
def options(a,n):
    if n<0 or n>sum(a):return []
    if not a:return [((),1)]
    m=a[0]
    return [((j,)+t,comb(m,j)*v) for j in range(max(0,n-sum(a[1:])),min(m,n)+1) for t,v in options(a[1:],n-j)]
@lru_cache(None)
def moments(q,g,k):
    y=perm(g);n=sum(y)
    S=fall(q,len(y))*factorial(n)//(prod(factorial(i) for i in y)*prod(factorial(v) for v in Counter(y).values()))
    if n==k:return [(y,F(1,S))]
    if n==k-1:
        yy=y+(0,)
        out={}
        for i in range(len(y)+1):
            a=perm(yy[:i]+(yy[i]+1,)+yy[i+1:])
            if len(a)<=q:out[a]=F((yy[i]+1)*a.count(yy[i]+1),k*S)
        return list(out.items())
    raise ArithmeticError((n,k))

def vt(q,a):
    k=sum(a)
    p=F(sum(b*(b-1) for b in a),k*(k-1))
    v=(p*q-1)/(q-1)
    s=F(sum(b*(b-1)*(b-2) for b in a),k*(k-1)*(k-2)) if k>=3 else 0
    t=(q*q*s-3*q*p+2)/((q-1)*(q-2))
    return v,t

def rep(z,i,j):
    h=list(z);h[i]-=1;h[j]+=1
    return tuple(h)

@lru_cache(None)
def move(a,n):
    b=options(a,n)
    return [(z,F(w,comb(sum(a),n))) for z,w in b]
def terms(q,k,a):
    # Matrix coefficient on the orbit of p-occupancy a. Return a dict by W-occupancy.
    a=a+(0,)*(q-len(a))
    X=Counter()
    for s in ([k,k-1] if k>=3 else [k]):
        for l in range(3):
            coeff=((-1)**l)*comb(2,l)*(F(1) if s==k else F(-1,q))
            for y,w in move(a,s-l):
                for i in range(q):
                    c=coeff*w
                    z=y[:i]+(y[i]+l,)+y[i+1:]
                    def add(g,x,h,v):
                        X[perm(g),x,h]+=v
                    add(z,i,i,c)
                    if y[i]>=1:
                        d=y[i]*c
                        for j in range(q):
                            e=rep(z,i,j)
                            add(e,i,j,d);add(e,j,i,d)
                            if y[i]>=2:
                                for h in range(q):
                                    add(rep(e,i,h),j,h,d*F(y[i]-1,2))
    out=defaultdict(Counter)
    for (g,i,j),w in X.items():
        if w:
            for t,v in moments(q,g,k):
                out[t][i,j]+=w*v*q*q
    return out

UNIT=10**9
def scale(M):
    return max(int(M.max()),-int(M.min()))

def lift(q,n,M,child):
    idx={a:i for i,a in enumerate(pp(n,q))}
    out=np.zeros((len(pp(n+1,q)),)+M.shape[1:],dtype=np.int64)
    assert n<=20 and scale(M)<10000*UNIT
    for j,h in enumerate(pp(n+1,q)):
        for i,c in enumerate(h):
            a=list(h)+[0]*(q-len(h))
            a[i]-=1
            view=M[idx[perm(a)]]
            if not child:
                inv=np.argsort(np.argsort(-np.array(a)))
                view=view[...,inv[:,None],inv]
            out[j]+=c*view
    return out//(n+1)

def projected(q,k,L,R):
    assert 5<=q<=11 and 2<=k<=min(L,R) and max(L,R)<=20
    Y=pp(k,q)
    Z=np.zeros((len(Y),len(Y),q,q),dtype=np.int64)
    for j,a in enumerate(Y):
        result=terms(q,k,a)
        for i,h in enumerate(Y):
            for (t,r),w in result[h].items():
                Z[i,j,t,r]=int(UNIT*w)
    # Raise the degree in W, then in p.
    for n in range(k,R):Z=lift(q,n,Z,True)
    Z=Z.transpose(1,0,2,3)
    for n in range(k,L):Z=lift(q,n,Z,False)
    P=q*np.eye(q,dtype=np.int64)-1
    assert scale(Z)<10000*UNIT
    Z=(P@Z@P)//(q*q)
    assert scale(Z)<2000*UNIT and np.array_equal(Z,Z.swapaxes(-1,-2))
    return Z

def check_upper(A,goal):
    """Check M <= goal I, scaled by 10^6. Schur complements rounded down."""
    n=A.shape[-1]
    A=A.reshape(-1,n,n)
    assert abs(goal)<1000 and scale(A)<1000*10**6
    v=int(goal*10**6)
    bad=(np.diagonal(A,axis1=1,axis2=2)+np.sum(np.abs(A),axis=2)-
        np.abs(np.diagonal(A,axis1=1,axis2=2))).max(axis=1)>v
    if not bad.any():return
    M=v*np.eye(n,dtype=np.int64)-A[bad]
    for j in range(n,0,-1):
        assert scale(M)<2100000000
        d=M[:,0,0]
        if np.any(d<=0):raise ArithmeticError(('Schur complement',n,j,v,int(d.min())))
        if j==1:break
        M=M[:,1:,1:]+((-M[:,1:,0,None])*M[:,None,0,1:])//d[:,None,None]
        M-=(j-1)*np.eye(j-1,dtype=np.int64)

def bound(A):
    # Floating point only suggests a rational target.
    top=np.linalg.eigvalsh(A.astype(float)).max()/10**6
    goal=F(int(max(0.,top)*100)+2,100)
    check_upper(A,goal)
    return goal


def bernstein(mats,T):
    """Degree k controls on [0,T] by backward recurrence, unit 10^-6."""
    a,b=T.numerator,T.denominator
    assert 0<a<b<=10000
    V=[mats[-1]]
    for M in reversed(mats[:-1]):
        d=len(V)
        W=[M]
        for j,N in enumerate(V,1):
            assert max(scale(M),scale(N))<=100000*10**6 and d<30
            W.append(M+((a*j)*N)//(b*d))
        V=W
    return V

def combo(q,L,R,kmax,T,alpha=F(17,25)):
    """Return upper bounds for the comparison and reference slopes."""
    assert 5<=q<=11 and kmax>=6 and max(L,R)<=16
    assert alpha==F(17,25) and T<=F(3,5)
    V=[vt(q,a) for a in pp(R,q)[1:]]
    assert all(1-v>=F(1,11) for v,t in V)
    ref=[]
    residual=[]
    prev=None
    for k in range(2,kmax+1):
        Z=projected(q,k,L,R)
        X=Z[:,0]
        ref.append(X//1000)
        if k>=4:
            Y=np.empty_like(Z[:,1:])
            for i,(v,tau) in enumerate(V):
                w=1/(1-v)
                y=(v+(k-2)*(tau-v))*w
                assert abs(y)<100 and 0<w<=11
                from math import lcm
                Q=lcm(y.denominator,w.denominator)
                a=int(w*Q)
                b=int(y*Q)
                assert abs(a)+abs(b)<3000000
                A=(a*Z[:,i+1]-b*X)//(1000*Q)
                g=alpha*(k-3)*(tau-v)*w
                assert abs(g)<=100 and abs(g.numerator)<3000000 and g.denominator<1000000
                Y[:,i]=A+(g.numerator*prev)//(1000*g.denominator)
            residual.append(Y)
        prev=X
    Y=np.empty_like(residual[-1])
    for i,(v,tau) in enumerate(V):
        g=alpha*(kmax-2)*(tau-v)/(1-v)
        assert abs(g)<=100 and abs(g.numerator)<3000000 and g.denominator<1000000
        Y[:,i]=(g.numerator*prev)//(1000*g.denominator)
    residual.append(Y)
    N=bernstein(residual,T)
    c=max(bound(x) for x in N)+F(1,100)
    del N
    phi=bernstein(ref,T)
    d=bernstein([j*x for j,x in enumerate(ref) if j],T)
    dd=bernstein([comb(j,2)*x for j,x in enumerate(ref) if j>=2],T)
    return (c,)+tuple(max(bound(s*M) for M in A)+F(1,100) for s,A in
             [(1,phi),(-1,phi),(1,d),(-1,d),(-1,dd)])

if __name__=='__main__':
    q,L,R,k,b=map(int,sys.argv[1:])
    print(q,L,R,k,b,combo(q,L,R,k,F(b,100)),flush=True)
