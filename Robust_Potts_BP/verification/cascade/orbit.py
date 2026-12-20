"""Fixed abscissas. A carry at each degree elevation keeps the
roundoff of the initial tables below 200 units of 10^-24."""
from tilted.coeff import CO,hi,hi_sqrt,polynomial
from poisson.coefficients import vt,perm,pp,moments,scale
from functools import lru_cache
from fractions import Fraction as F
import numpy as np

BASE=10**12
UNIT=BASE**2
def divide(W,n):
    # Leading dimension is the base 10^12 digit.
    a,b=W
    h=a//n
    l=((a-n*h)*BASE+b)//n
    c=l//BASE
    return np.stack([h+c,l-c*BASE])
def lift(q,n,A,child,center=False):
    ix={p:i for i,p in enumerate(pp(n,q))}
    B=np.zeros((2,len(pp(n+1,q)))+A.shape[2:],np.int64)
    assert n<25 and scale(A)<=12*BASE
    for j,h in enumerate(pp(n+1,q)):
        for l,z in enumerate(h):
            a=list(h)+[0]*(q-len(h));a[l]-=1
            u=A[:,ix[perm(a)]]
            if not child:
                r=np.argsort(np.argsort(-np.array(a)))
                u=u[...,r[:,None],r]
                if center:u=u-u[...,l,None]
            B[:,j]+=z*u
    return divide(B,n+1)

@lru_cache(1)
def source(q,m,k):
    assert q==5 and 4<=m<=20 and m<=k<=25
    def one(h):
        ix={a:i for i,a in enumerate(pp(h+2,q))}
        A=np.zeros((2,len(ix),len(pp(h,q)),q,q),np.int64)
        for j,a in enumerate(pp(h,q)):
            for i in range(q):
                for l in range(q):
                    u=list(a)+[0]*(q-len(a));u[i]+=1;u[l]+=1
                    g=perm(u)
                    v=int(q*q*UNIT*moments(q,g,h+2)[0][1])
                    A[:,ix[g],j,i,l]=divmod(v,BASE)
        assert scale(A)<=6*BASE
        for r in range(h+2,k):A=lift(q,r,A,True)
        A=A.swapaxes(1,2)
        for r in range(h,m-2):A=lift(q,r,A,False)
        A=lift(q,m-2,A,False,True)
        A=lift(q,m-1,A.swapaxes(-1,-2),False,True)
        assert scale(A)<=12*BASE
        return divide(A+A.swapaxes(-1,-2),2)
    return np.stack([one(h) for h in range(m-1)],axis=1)

def combine(weights,A):
    # The input table is at 10^-24, the coefficients at 10^-15.
    # Five decimal chunks in the coefficient, four in each entry.
    L=max(sum(abs(x) for x in w) for w in weights)
    assert L<=10**12 and A.shape[1]<=19 and scale(A)<=12*BASE
    w=[[int(x*10**15) for x in a] for a in weights]
    # Each decimal chunk including the leading one fits a signed integer.
    W=[]
    for i in range(5):
        W.append(np.array([[x//10**(6*i) if i==4 else (x//10**(6*i))%10**6 for x in a] for a in w],np.int64))
    a,b=(x.reshape(A.shape[1],-1) for x in A)
    # Sum from low to high, carrying up at each operation.
    P=[b%10**6,b//10**6,a%10**6,a//10**6]
    Z=np.zeros((len(weights),a.shape[1]),dtype=np.int64)
    Y=np.zeros_like(Z)
    for d in range(8):
        for i in range(5):
            if 0<=d-i<4:Z+=W[i]@P[d-i]
        if d==4:Y+=Z%10**6//1000
        if d in (5,6):Y+=(Z%10**6)*10**(6*d-27)
        if d<7:Z//=10**6
        else:
            assert scale(Z)<10
            Y+=Z*10**15
    assert scale(Y)<=1000*CO
    return Y.reshape((len(weights),)+A.shape[2:]),hi(200*L/UNIT+F(2,CO))

def fixed(q,m,k,t,Y,s):
    # Only R(T) and D(Y) are needed when there are two reference rates.
    assert 0<Y<1 and 0<t<1 and 0<s<1
    c,d=polynomial(t,m)
    v=[vt(q,a)[0] for a in pp(k,q)[1:]]
    e0=hi(q*(q-s+(hi_sqrt(q+s/(1-s))+s*hi_sqrt(F(2)))**2)*d/s**2)
    A=source(q,m,k)
    J,ej=combine([[(1-t/q)*x for x in c]],A)
    R=J[0,:,0].copy()
    U=[];eu=F(0)
    for i,w in enumerate(v):
        h=w.denominator;l=w.numerator
        assert max(h,abs(l))<3000 and max(scale(J[0,:,i+1]),scale(R))<1000*CO
        Z=(h*J[0,:,i+1]-l*R)//(h-l)
        U.append(Z)
        eu=max(eu,(1+abs(w))*ej/(1-w)+F(1,CO))
    row=[c[i]*(1-t/q-(1-t*Y/q)*Y**i)/(1-Y) for i in range(len(c))]
    D,ed=combine([row],A[:,:,:,0])
    factor=q*(2*q-s+s/(1-s))/s**2
    return R,D,np.stack(U),None,e0,hi((eu+4*ej+4*ed)*factor,10**7),None
