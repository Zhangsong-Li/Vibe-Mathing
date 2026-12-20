"""Rational constraints annihilating initial Taylor coefficients. No fitted data."""
import numpy as np
from fractions import Fraction as Q
from functools import lru_cache
from itertools import combinations_with_replacement
from math import gcd, lcm
from . import marks as m
def primit(x):
    u=lcm(*(z.denominator for z in x))
    a=[int(z*u) for z in x]
    g=gcd(*a) or 1
    if next((v for v in a if v),1)<0:g=-g
    return tuple(z//g for z in a)
@lru_cache(None)
def jets(k,j):
    """Exact derivatives of the normalized array. Variable signs are common."""
    B,C,_=m.table(kind=k)
    n=C.shape[2]//2
    H=C[:,:,n:]
    t,q,i=np.nonzero(H)
    v=H[t,q,i];i=i+n*q
    c=v.real.astype(np.int64).astype(object);d=v.imag.astype(np.int64).astype(object)
    M=B.real.astype(np.int64).astype(object);N=B.imag.astype(np.int64).astype(object)
    rows={}
    for e in combinations_with_replacement(range(3),j):
        a=np.ones(len(B),object);b=np.zeros(len(B),object)
        for r in e:a,b=a*M[:,r]-b*N[:,r],a*N[:,r]+b*M[:,r]
        z=np.zeros(n*H.shape[1],object)
        np.add.at(z,i,c*a[t]-d*b[t])
        for h in z.reshape(-1,n):
            if any(h):rows[primit(h)]=1
    return np.array(list(rows),object).reshape(-1,n)
def mulop(k=0):
    # rational real representation for columns multiplying a test
    Z=m.powers()
    N=[(2*(m.UNIT**2-sum(x*x-y*y for x,y in v)),-4*sum(x*y for x,y in v)) for v in Z]+[(0,0)]
    if k:
        ts,ix=m.terms()
        entries=[N[v] for v in ix];im=m.imag_terms()
    else:
        entries=N[:-1];im=m.imag_marks()
    n=len(entries)
    v=np.array([a for a,b in entries],object)
    R=np.diag(np.r_[v,v[im]])
    for i,j in enumerate(im):
        R[j,n+i]=entries[j][1];R[n+i,j]=-entries[j][1]
    assert all(b==0 or i in im for i,(a,b) in enumerate(entries))
    return R*Q(1,m.UNIT**2)
def constraints(f):
    k=int(f in ('x','t','p'))
    V=mulop(k)
    n=len(V)
    dm=np.zeros(n,object);dm[:n-len(m.imag_terms() if k else m.imag_marks())]=1
    N=dm@V
    assert not any(len(jets(k,j)) for j in range(1 if k else 3))
    if k:
        if f=='x':A=np.vstack([N]+[jets(1,j) for j in (1,2,3)])
        elif f=='p':A=jets(1,1)
        else:A=np.vstack([dm,jets(1,1)])
        return A,np.zeros(len(A),int)
    J=jets(0,3)
    assert J.shape==(1,n)
    u=J[0]
    O=np.zeros(n,object)
    if f=='c':
        A=np.vstack([np.r_[N,O,O],np.r_[O,N,O],np.r_[O,u,O],np.r_[O,O,N],np.r_[O,O,u]])
        return A,np.zeros(len(A),int)
    if f=='s':
        A=np.vstack([np.r_[O,N,O],np.r_[u,u,O],np.r_[O,O,N],np.r_[O,O,u]])
        return A,np.zeros(len(A),int)
    assert f=='a'
    C=np.vstack([N,N@V]+[jets(0,j) for j in (3,4,5)])
    A=np.vstack([np.c_[C,np.zeros((len(C),2*n),object)],np.r_[u@V,u,O],np.r_[O,O,N],np.r_[O,O,u]])
    return A,np.r_[-1,np.zeros(len(A)-1,int)]
@lru_cache(None)
def solve(f):
    A,h=constraints(f);n=A.shape[1]
    L=[list(map(Q,primit(list(r)+[int(g)]))) for r,g in zip(A,h)]
    M=[];J=[]
    for r in L:
        for j,v in zip(J,M):
            if r[j]:r=[a-r[j]*b for a,b in zip(r,v)]
        j=max(range(n),key=lambda i:abs(r[i]))
        if not r[j]:
            assert not r[-1]
            continue
        v=[z/r[j] for z in r]
        for i,w in enumerate(M):
            if w[j]:M[i]=[a-w[j]*b for a,b in zip(w,v)]
        J.append(j);M.append(v)
    S=np.array(M,object)
    assert (S[:,J]==np.eye(len(J),dtype=int)).all()
    P=np.eye(n,dtype=object);P[J,:]-=S[:,:-1]
    b=np.zeros(n,object);b[J]=S[:,-1]
    assert not np.any(A@P) and np.all(A@b==h)
    return J,P[J,:],b[J]
def lift(z,f=None):
    x=np.array([Q(t) for t in z],object)
    if f is not None:
        J,P,b=solve(f)
        x[J]=P@x+b
    return x
def fix(z,f='s'):
    # The displayed binary64 array is rounded from the exact test vector.
    # Its original nonpivot entries and exact pivot rule define the witness.
    J,P,b=solve(f)
    Z=np.asarray(z,dtype=float).copy()
    t=Z.reshape(len(Z),-1)
    for j,v,h in zip(J,P,b):
        u=np.flatnonzero(v)
        t[j]=[float(h+sum(c*Q(x) for c,x in zip(v[u],r))) for r in t[u].T]
    assert np.isfinite(t).all()
    return Z
if __name__=='__main__':
    for f in ('s','a','t','x'):
        J,P,b=solve(f)
        print(f,J,P.shape,np.max(abs(P.astype(float))))
