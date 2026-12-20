"""Conditional polynomial expressions when one count exceeds half the total."""
from fractions import Fraction as F
from math import comb
from functools import lru_cache
from tilted.coeff import records,integer,CO,scale
import numpy as np,subprocess
from pathlib import Path
@lru_cache(64)
def weights(s,m,n,extra=0):
    # t=a/(1-a), z=1+(1-s)t
    # [1/z_old] b_{h,m}(a')*(1+t)^n=C(m,h)(1-s)^h t^h (1+t)^(n+1)/z^(m+1)
    d=n//2
    assert 2*m+1<=n<=72 and 0<s<1 and 0<=extra<=30
    e=1-s
    Z=[comb(m+1,i)*e**i for i in range(m+2)]
    Y=[[F(0)]*(m+1) for _ in range(d+1)]
    for j in range(d+1):
        for h in range(min(j,m)+1):
            Y[j][h]=comb(m,h)*e**h*comb(n+1,j-h)-sum(Y[j-l][h]*Z[l] for l in range(1,min(m+1,j-h)+1))
    W=[[x/comb(n,i) for x in v] for i,v in enumerate(Y)]
    X=[]
    for j in range(d+1,n+m+2):
        A=[comb(n,i)*Z[j-i] if 0<=j-i<len(Z) else F(0) for i in range(d+1,n+1)]
        B=[comb(m,h)*e**h*comb(n+1,j-h)-sum(Y[i][h]*Z[j-i] for i in range(max(0,j-m-1),d+1)) for h in range(m+1)]
        X.append(A+B)
    for _ in range(extra):
        X=[X[0]]+[[a+b for a,b in zip(x,y)] for x,y in zip(X,X[1:])]+[X[-1]]
    out=[]
    for row in X:
        den=sum(row[:n-d])
        assert den>0
        out.append([x/den for x in row])
    def floor(u):
        assert min(x for row in u for x in row)>=0
        assert max(sum(w) for w in u)<=64
        return np.array([[int(x*CO) for x in row] for row in u],np.int64)
    return floor(W),floor(out)
def bound(q,m,k,n,t,Y,s,choices,penalty=F(0),extra=0):
    # Signed coefficients in units of 10^-12 are integers. The proposals
    # V and choices are arbitrary, subject to the checked restrictions.
    V,E=weights(s,m,n,extra)
    R,D,U,W,e0,ec,ew=records(q,m,k,t,Y,s)
    assert F(45,1000)<=s<=F(98,100) and V.dtype==choices.dtype==np.int64
    assert choices.shape==(len(U),m,2) and choices.min()>=0 and scale(choices)<=2*CO
    assert q==5 and extra==penalty==0 and scale(choices)<=CO
    assert max(scale(U)+scale(R)+scale(D),scale(W))<=10000*s*s*CO
    assert V.sum(1).max()<=3*CO and ec*10**7==int(ec*10**7)
    f=[]
    def put(*x):f.append(np.asarray(x,dtype=np.int64).tobytes())
    def putmat(X):f.append(np.ascontiguousarray(X,np.int64).tobytes())
    def prefix(nt,num):
        put(3176,q,m,n,nt,len(E),integer(s),1500000000,integer(penalty))
        putmat(V);putmat(E);put(num)
    prefix(m,len(U))
    putmat(R);putmat(D)
    for u,v in zip(U,choices):putmat(u);putmat(v)
    # Both signs of the reference generator and its x derivative.
    prefix(1,4*m)
    zero=np.zeros_like(R)
    putmat(zero);putmat(zero)
    for g in [1,-1]:
        for u in W:putmat(g*u);put(0,0)
    out=subprocess.run([str(Path(__file__).resolve().parent/'major')],input=b''.join(f),
                       stdout=subprocess.PIPE,check=True)
    z=np.array([int(row.split()[0]) for row in out.stdout.splitlines()],np.int64)
    assert z.size==len(U)*(2*m-1)+4*m and min(z)>0 and max(z)<1000*10**6
    costs=z[:-4*m].reshape(len(U),2*m-1)*10+int(ec*10**7)
    bounds=[F(int(x),10**6)+ew for x in z[-4*m:].reshape(4,m).max(1)]
    return costs,bounds,e0

def fixed_bound(m,k,n,t,Y,s,C):
    from cascade.orbit import fixed
    assert 0<Y<1 and F(3,10)<=s<=F(975,1000) and 2*m+1<=n<=72
    R,D,U,_,e0,ec,_=fixed(5,m,k,t,Y,s)
    V,E=weights(s,m,n)
    assert C.shape==(len(U),2) and C.min()>=0 and scale(C)<=4*CO
    assert scale(U)+4*(scale(R)+scale(D))<=10000*s*s*CO and V.sum(1).max()<=3*CO
    assert C.dtype==V.dtype==np.int64 and ec*10**7==int(ec*10**7)
    f=[]
    def put(*x):f.append(np.asarray(x,dtype=np.int64).tobytes())
    put(3176,5,m,n,1,len(E),integer(s),1500000000,0)
    put(V);put(E);put(len(U));put(R);put(D)
    for u,w in zip(U,C):put(u);put(w)
    out=subprocess.run([str(Path(__file__).resolve().parent/'major')],input=b''.join(f),
                       stdout=subprocess.PIPE,check=True)
    z=np.array([int(row.split()[0]) for row in out.stdout.splitlines()],np.int64)
    assert z.size==len(U) and min(z)>0 and max(z)<200*10**6
    return z*10+int(ec*10**7),e0
