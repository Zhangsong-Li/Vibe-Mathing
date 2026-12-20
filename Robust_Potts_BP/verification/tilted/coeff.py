"""Generate the orbit matrices and certify the univariate approximation (Appendix R)."""
from fractions import Fraction as F
from pathlib import Path
from math import comb, isqrt
from functools import lru_cache
import subprocess
import numpy as np
from poisson.coefficients import pp,perm,moments,vt,scale
from poisson.compare import ceil
from hybrid.generator import bern,times,add

CO=10**12
BIG=10**16
def integer(x):
    n=int(x*CO)
    assert n==x*CO
    return n
def hi(x,unit=CO):
    return F(ceil(x*unit),unit)

def polynomial(t,m):
    # p(ty)=sum c_i y^i, 1-(1-ty)p(ty) = Q(2y-1)/Q(2/t-1).
    a=2/t-1
    z=a*a-1
    r=a-F(isqrt(z.numerator*CO**2//z.denominator),CO)
    assert 0<r<1
    L=[[F(1)],[F(-1),F(2)]]
    for j in range(2,m):
        L.append(add(times([-2,4],L[-1]),[-x for x in L[-2]]))
    h=add(L[-1],add([-2*r*x for x in L[-2]],[r*r*x for x in L[-3]]))
    b=sum(x/t**i for i,x in enumerate(h))
    assert b>0
    c=[1-h[0]/b]
    for i in range(1,m-1):c.append(t*c[-1]-h[i]/b)
    assert t*c[-1]==h[-1]/b
    return c,hi(2*max((1-r)**2/(a-1),2*r)/(t*b))

def lift(q,n,A,child,center=False):
    # For center, multiply on the right by I-p 1^T.
    ix={p:i for i,p in enumerate(pp(n,q))}
    B=np.zeros((len(pp(n+1,q)),)+A.shape[1:],np.int64)
    assert n<20 and scale(A)<=12*BIG
    for j,h in enumerate(pp(n+1,q)):
        for l,z in enumerate(h):
            a=list(h)+[0]*(q-len(h));a[l]-=1
            u=A[ix[perm(a)]]
            if not child:
                r=np.argsort(np.argsort(-np.array(a)))
                u=u[...,r[:,None],r]
                if center:u=u-u[...,l,None]
            B[j]+=z*u
    return B//(n+1)
@lru_cache(2)
def source(q,m,k):
    assert 5<=q<=6 and 4<=m<=k<=20
    def one(h):
        ix={a:i for i,a in enumerate(pp(h+2,q))}
        A=np.zeros((len(ix),len(pp(h,q)),q,q),np.int64)
        for j,a in enumerate(pp(h,q)):
            for i in range(q):
                for l in range(q):
                    u=list(a)+[0]*(q-len(a));u[i]+=1;u[l]+=1
                    g=perm(u)
                    A[ix[g],j,i,l]=int(q*q*BIG*moments(q,g,h+2)[0][1])
        assert scale(A)<=6*BIG
        for r in range(h+2,k):A=lift(q,r,A,True)
        A=A.swapaxes(0,1)
        for r in range(h,m-2):A=lift(q,r,A,False)
        A=lift(q,m-2,A,False,True)
        A=lift(q,m-1,A.swapaxes(-1,-2),False,True)
        assert scale(A)<=12*BIG
        return (A+A.swapaxes(-1,-2))//2
    return np.stack([one(h) for h in range(m-1)])

def combine(weights,A):
    # Z/10^16 multiplied by weights truncated toward zero at 10^-14.
    # Separate the signed integer part, and two base-10^7 fractional limbs.
    L=max(sum(abs(x) for x in w) for w in weights)
    assert L<=10**9 and len(A)<=19 and scale(A)<=12*BIG
    w=[[int(x*10**14) for x in a] for a in weights]
    i=np.array([[int(F(v,10**14)) for v in a] for a in w],np.int64)
    j=np.array([[x-int(y)*10**14 for x,y in zip(a,r)] for a,r in zip(w,i)],np.int64)
    W=[i,j//10**7,j%10**7]
    X=A.reshape(len(A),-1)
    P=X//10**8;R=X%10**8
    Z=np.zeros((len(i),X.shape[1]),dtype=np.int64)
    for u,e in zip(W,[0,7,14]):
        assert max(np.abs(u).sum(1))<=10**9
        for M,g in ((P,8),(R,16)):
            T=u@M
            if g+e<12:
                assert scale(T)<10**13
                Z+=T*10**(12-e-g)
            else: Z+=T//10**(e+g-12)
    assert scale(Z)<1000*CO
    # At most 38 degree elevations including the two centerings.
    return Z.reshape((len(i),)+A.shape[1:]),hi(160*L/BIG+F(10,CO))

def records(q,m,k,t,Y,s):
    A=source(q,m,k)
    c,d=polynomial(t,m)
    e0=hi(q*(q-s+(hi_sqrt(q+s/(1-s))+s*hi_sqrt(F(2)))**2)*d/s**2)
    V=[vt(q,a)[0] for a in pp(k,q)[1:]]
    J,ej=combine([[(1-t/q)*x for x in c]],A)
    R=J[0,:,0].copy()
    U=[]
    eu=F(0)
    for i,v in enumerate(V):
        h=v.denominator;l=v.numerator
        assert max(h,abs(l))<2000 and max(scale(J[0,:,i+1]),scale(R))<1000*CO
        Z=(h*J[0,:,i+1]-l*R)//(h-l)
        U.append(Z)
        eu=max(eu,(1+abs(v))*ej/(1-v)+F(1,CO))
    YB=bern(Y,F(1),m-1)
    chord=[];full=[];deriv=[]
    for row in YB:
        chord.append([x*(sum(row[:i])-t*sum(row[:i+1])/q) for i,x in enumerate(c)])
        full.append([x*(row[i]-t*row[i+1]/q) for i,x in enumerate(c)])
        deriv.append([x*((i*row[i-1]/t if i else 0)-(i+1)*row[i]/q) for i,x in enumerate(c)])
    D,ed=combine(chord,A[:,:,0])
    W,ew=combine(full+deriv,A[:,:,0])
    # Operator norm error after the homogenous substitution.
    factor=q*(2*q-s+s/(1-s))/s**2
    return R,D,np.stack(U),W,e0,hi((eu+ej+ed)*factor,10**7),hi(ew*factor,10**7)
def hi_sqrt(x):
    return F(1+isqrt(x.numerator*CO**2//x.denominator),CO)

@lru_cache(128)
def substitute(d,i,j,L):
    # Unnormalized power basis t^k(1-t)^(d-k) restricted to [i/L,j/L].
    # A common L^d and row binomial factors cancel in all ratios.
    a=i;b=L-i;c=j;e=L-j
    A=[[comb(d,h)*b**(d-h)*e**h for h in range(d+1)]]
    for k in range(d):
        out=[]
        for h in range(d+1):
            v=a*A[-1][h]+(c*A[-1][h-1]-e*out[-1] if h else 0)
            out.append(v//b)
        A.append(out)
    return np.array(A,dtype=object).T

def pieces(s,m,n,V,N=8,ext=2):
    assert V.shape==(n+1,m+1) and V.dtype==np.int64 and scale(V)<=30*CO
    d=n+m+1
    # numerator and denominator of 1-s
    a=s.denominator-s.numerator; b=s.denominator
    A=np.zeros((d+1,n+1),dtype=object)
    G=np.zeros((d+1,m+1),dtype=object)
    for j in range(n+1):
        for h in range(m+2):
            A[j+h,j]=comb(n,j)*comb(m+1,h)*a**h*b**(m+1-h)
    for j in range(n+2):
        for h in range(m+1):
            G[j+h,h]=comb(n+1,j)*comb(m,h)*a**h*b**(m+1-h)
    T=A.sum(1)
    H=G*CO-A@V.astype(object)
    def one(i,j,L,external=False):
        R=substitute(d,i,j,L)
        den=R@T
        assert min(den)>0
        if external:
            return np.array((R@np.c_[A*CO,H])//den[:,None],np.int64)
        return max((abs(R@H).sum(1)+den-1)//den)
    err=max(one(i,i+1,2*N) for i in range(N))
    end=np.concatenate([one(i,i+1,2*ext,True) for i in range(ext,2*ext)])
    return err,end

def bound(q,m,k,n,t,Y,s,V,choices,N=8,ext=2):
    # Signed coefficients in units of 10^-12 are integers. The proposals
    # V and choices are arbitrary, subject to the checked restrictions.
    R,D,U,W,e0,ec,ew=records(q,m,k,t,Y,s)
    assert F(45,1000)<=s<=F(93,100) and V.dtype==choices.dtype==np.int64
    assert choices.shape==(len(U),m,2) and choices.min()>=0 and scale(choices)<=CO
    err,E=pieces(s,m,n,V,N,ext)
    assert 0<=err<CO//20
    f=[]
    def put(*x):f.append(np.asarray(x,dtype=np.int64).tobytes())
    def putmat(X):f.append(np.ascontiguousarray(X,np.int64).tobytes())
    def prefix(nt,num):
        put(2117,q,m,n,nt,len(E),integer(s),err,1500000000)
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
    out=subprocess.run([str(Path(__file__).resolve().parent/'bound')],input=b''.join(f),
                       stdout=subprocess.PIPE,check=True)
    z=np.array([int(row.split()[0]) for row in out.stdout.splitlines()],np.int64)
    assert z.size==len(U)*(2*m-1)+4*m and min(z)>0 and max(z)<1000*10**6
    costs=z[:-4*m].reshape(len(U),2*m-1)*10+int(ec*10**7)
    bounds=[F(int(x),10**6)+ew for x in z[-4*m:].reshape(4,m).max(1)]
    return costs,bounds,e0
