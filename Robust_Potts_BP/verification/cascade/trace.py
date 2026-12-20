"""Orbit coefficients for a lower bound on the transferred field at uniform prior."""
from fractions import Fraction as F
from functools import lru_cache
from math import comb
from poisson.coefficients import pp,perm
import numpy as np
UNIT=10**8
RAW=10**10
def times(a,b):
    c=[0]*(len(a)+len(b)-1)
    for i,x in enumerate(a):
        for j,y in enumerate(b):c[i+j]+=x*y
    return c
def add(a,b):
    c=a+[0]*(max(len(a),len(b))-len(a))
    for i,x in enumerate(b):c[i]+=x
    return c
def lower(s,n):
    assert 0<s<1 and n>=10
    r=min(11,(n+1)//2)
    A=[1];B=[-1,2]
    for _ in range(1,r):A,B=B,add(times([-2,4],B),[-x for x in A])
    f=times(B,B)
    d=sum(x/s**i for i,x in enumerate(f))
    assert d>1
    p=[1-f[0]/d]
    for i in range(1,len(f)-1):p.append(s*p[-1]-f[i]/d)
    assert s*p[-1]==f[-1]/d
    # y is the distinguished coordinate. The coefficients are in
    # b_{i,n}(y) and the polynomial is <= 1/(1-s y).
    return [sum(p[i]*comb(j,i)/comb(n,i) for i in range(min(j+1,len(p)))) for j in range(n+1)]

@lru_cache(20)
def counts(q,n):
    return np.array([a+(0,)*(q-len(a)) for a in pp(n,q)],np.int64)
@lru_cache(84)
def lowering(q,d):
    # one degree elevation by deletion from counts of size d
    A=counts(q,d)
    pos={v:i for i,v in enumerate(pp(d-1,q))}
    idx=np.zeros_like(A)
    for i,p in enumerate(pp(d,q)):
        for j,x in enumerate(p):
            u=list(p);u[j]-=1
            idx[i,j]=pos[perm(u)]
    return idx,A
def lift(q,k,n,G):
    assert k<=n<=64 and G.dtype==np.int64 and len(G)==len(pp(k,q))
    assert np.abs(G).max()<=2000*RAW
    for d in range(k+1,n+1):
        ix,C=lowering(q,d)
        V=np.zeros((len(C),G.shape[1]),dtype=np.int64)
        for j in range(q):V+=C[:,j,None]*G[ix[:,j]]
        G=V//d
    return G
def signal(q,n):
    a=counts(q,n)
    b=(q-1)*n*(n-1)
    return q*(a*(a-1)).sum(axis=1)-n*(n-1),b
def traced(q,n,s,dilution):
    # c is at least dilution. W=c p+(1-c)u in the argument.
    assert q==5 and 18<=n<=64 and F(9,10)<=dilution<=1 and 0<s<=F(98,100)
    z=(1-dilution)/q
    p=lower(s,n-4)
    # Upper controls for the term linear in z, by Jensen.
    m=n-3
    r=[1/(1-s*i/m) for i in range(m+1)]
    factor=(1-s*z)*q*(q-s)/(q-1)
    # At each distinguished count a, evaluate symmetric terms using
    # g=sum_{j!=i} A_j(A_j-1) on the remaining counts.
    num=lambda k:comb(n,k)*[1,1,2,6,24][k]
    rec=[]
    for a in range(n+1):
        b=n-a
        # x_i^2 [(1-x_i)^2+sum_{j!=i} x_j^2] P(x_i)
        f0=a*(a-1)*p[a-2]/num(4) if a>=2 and b>=2 else F(0)
        # 2z [x_i(1-x_i)(1+(q-1)x_i)+x_i sum_{j!=i}x_j^2]
        # =2z [x_i(1-x_i)^2+q x_i^2(1-x_i)+x_i sum_{j!=i}x_j^2]
        f1=2*z*a*r[a-1]/num(3) if a>=1 and b>=2 else F(0)
        f2=2*z*q*a*(a-1)*b*r[a-2]/num(3) if a>=2 and b>=1 else F(0)
        A=factor*(f0-f1)
        C=A*b*(b-1)-factor*f2
        rec.append([(C*RAW).__floor__(),(A*RAW).__floor__()])
    P=np.array(rec,np.int64)
    assert abs(P).max()<=1000*RAW
    a=counts(q,n)
    b=a*(a-1)
    g=b.sum(1,keepdims=True)-b
    s=(P[a,0]+g*P[a,1]).sum(1)
    assert abs(s).max()<=1000*RAW
    return s

def elevate(A,degree):
    for j in range(A.shape[1],degree+1):
        i=np.arange(1,j,dtype=np.int64)[None,:]
        A=np.c_[A[:,0],(i*A[:,:-1]+(j-i)*A[:,1:])//j,A[:,-1]]
    return A
def transformed(q,b,B,Y,s,C,cost,n):
    # Returns scaled arrays (V, trace, N, J=B-(1-y)N, cost)
    m=C.shape[1];r=2*m-2
    k=next(j for j in range(m,21) if len(pp(j,q))==len(C)+1)
    assert q==5 and 5<=m<=20 and m<=k<=20 and k<=n<=64
    assert cost.shape==(len(C),r+1) and cost.dtype==C.dtype==np.int64
    assert C.min()>=0 and C.max()<=10**12 and C[:,:,1].max()<=5*10**11
    assert cost.min()>0 and cost.max()<1000*10**7
    assert (C%10**6==0).all() and 0<Y<1 and Y.denominator<=10**6
    v0,den=signal(q,k)
    assert den<2000 and (den-v0).max()<2000
    a=(den-v0[:,None])
    V=(v0[:,None]*RAW)//den
    H=np.vstack([np.zeros(m,dtype=np.int64),C[:,:,1]//10**6])*10000
    H=H*a//den
    B0=np.vstack([np.zeros(m,dtype=np.int64),C[:,:,0]//10**6])*10000*a//den
    E0=np.vstack([np.zeros(r+1,dtype=np.int64),cost])*1000*a//den
    N=V+H
    # Bernstein control j of (1-y)N is (1-Y)(m-j)/m times control j of N.
    a0,b0=(1-Y).as_integer_ratio()
    h=np.arange(m,0,-1,dtype=np.int64)[None]
    assert abs(N).max()<2*RAW
    J=elevate(B0,m)-np.c_[N*h*a0//(m*b0),np.zeros(len(V),dtype=np.int64)]
    M=lift(q,k,n,np.c_[elevate(N,r),elevate(J,r),E0])
    N1,J1,E1=np.split(M,3,axis=1)
    v1,d=signal(q,n)
    T=traced(q,n,s,b/B)
    return v1*RAW//d,T,N1,J1,E1
