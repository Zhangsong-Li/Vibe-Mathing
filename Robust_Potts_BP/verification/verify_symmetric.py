"""Check the integer polynomials for Appendix N. Python 3.10+, NumPy.
All proof comparisons in this file are performed on integers or Fractions.
"""
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
from math import comb, factorial, prod
from pathlib import Path
import json
import lzma
import verify_features as vf

ROOT=Path(__file__).resolve().parent/'symmetric'

def partitions(n,q,lo=0):
    """Weakly increasing q-tuples of nonnegative integers of sum n."""
    if q==1:
        if n>=lo:
            yield (n,)
        return
    for j in range(lo,1+n//q):
        for p in partitions(n-j,q-1,j):
            yield (j,)+p

def indices(q,k):
    return [(a,h) for d in range(1,k+1) for a in partitions(d,q)
            for h in sorted(set(a))[1:]]

def translate(q,k,w):
    """Check the coefficient of every component difference after differentiation."""
    for (a,h) in w:
        if sum(a)>=k:
            continue
        z=0
        for b,n in Counter(a).items():
            p=list(a)
            p.remove(b)
            m=tuple(sorted(p+[b+1]))
            for j,s in ((h,1),(a[0],-1)):
                c=n-int(b==j)
                z+=s*(b+1)*(c*w.get((m,j),0)+int(b==j)*w.get((m,j+1),0))
        if z:
            raise ArithmeticError(('common shift',q,k,a,h,z))

def cost(q,k,coefs):
    """Compute the normalized residual coefficients by orbits of false indices."""
    assert all(type(c) is int for c in coefs)
    w=dict(zip(indices(q,k),coefs,strict=True))
    translate(q,k,w)
    r=q-1
    response=0
    L=Counter()
    for f in range(k+1):
        for a in partitions(f,r):
            cnt=Counter(a)
            weight=factorial(r)//prod(factorial(i) for i in cnt.values())
            weight*=prod(factorial(i) for i in a)
            for t in range(k-f+1):
                u=[0]*q
                for j in range(t,k-f+1):
                    y=(j,)+a
                    p=tuple(sorted(y))
                    for i,h in enumerate(y):
                        u[i]+=comb(j,t)*w.get((p,h),0)
                if not (t+f):
                    response=u[0]-u[1]
                    assert u[1:]==[u[1]]*r
                else:
                    # Project the vector of coefficients off the constants.
                    norm=q*sum(c*c for c in u)-sum(u)**2
                    assert norm>=0
                    L[t,f]+=weight*factorial(t)*norm
    assert response
    return r*response**2,tuple((i,j,x) for (i,j),x in sorted(L.items()) if x)

def strict(costs,k,T,D,u):
    """Compare sum c_ab T^a D^b with mass*u, using a common denominator."""
    assert 0<=T and 0<=D and u>0
    J=T.denominator*D.denominator
    a=T.numerator*D.denominator
    b=D.numerator*T.denominator
    A=[a**i for i in range(k+1)]
    B=[b**i for i in range(k+1)]
    W=[J**i for i in range(k+1)]
    return [sum(x*A[i]*B[j]*W[k-i-j] for i,j,x in c)*u.denominator <
            mass*W[k]*u.numerator for mass,c in costs]

def tau(q,U):
    return max(F(0),1-U/2,((q-1)/(1+U)-1)/(q-2))

def ceiling(q,b,U):
    a=-b*tau(q,U)/(q-1)
    v=(q-4-4*(q-2)*a+2*(q-1)*a*a)/(q+2-4*a)
    return min(U,F(int((1/v-1)*10**6)+1,10**6))

def cover(q,k,costs,start,end=F(1),depth=38):
    """Subdivide channel and u, testing both endpoints after the short interval."""
    assert 7<=q<=11 and 0<=start<end<=1
    stack=[(start,end,F(0),F(6,q-4),0)]
    stat=Counter()
    used=Counter()
    r=q-1
    while stack:
        b,B,low,U,n=stack.pop()
        stat['boxes']+=1
        U=ceiling(q,b,U)
        K=F(0)
        if U<=1:
            K=vf.entropy(F(1,q),-B/r,-b/r,(1-U)/2,F(1),F(1),F(3,2))
        H=vf.hellinger(q,-B/r,-b/r,F(1))
        if max(low,H)>U:
            stat['excluded']+=1
            continue
        assert 0<=K<1
        w=max(low,H,min(K/(1-K),U))
        if w:
            Z=b*tau(q,U)
            def test(u):
                t=min(1+u,u/K) if K else 1+u
                return strict(costs,k,t*(1-Z)/q,t*(1+B/r)/q,u)
            first=test(w)
            if any(first):
                valid=[i for i,(x,y) in enumerate(zip(first,test(U),strict=True)) if x and y]
                if valid:
                    used[valid[0]]+=1
                    stat['proved']+=1
                    continue
        if n>=depth:
            raise ArithmeticError(('unresolved',q,*[float(x) for x in (b,B,low,U,w,H,K)]))
        if 2*(B-b)>U-w or (not w and U<=1):
            m=(B+b)/2
            stack.extend([(b,m,low,U,n+1),(m,B,low,U,n+1)])
        else:
            m=(w+U)/2
            assert low<m<U
            stack.extend([(b,B,low,m,n+1),(b,B,m,U,n+1)])
    return stat,used

def check(q,n,k):
    with lzma.open(ROOT/f'n{q}_{n}_{k}.xz','rt') as f:
        obj=json.load(f)
    assert (obj['q'],obj['bmin'],obj['bmax'],obj['k'])==(q,n,100,k)
    costs=[cost(q,k,p) for p in obj['W']]
    stat,used=cover(q,k,costs,F(n,100))
    print(q,n,k,'polynomials',len(costs),dict(stat),dict(used),flush=True)
    return stat


def minimum(q,k,Bmax,c0,c1,depth=36):
    """Prove v >= (c0 + c1 beta)/100 on 0<=beta<=Bmax/100."""
    assert 6<=q<=11 and 0<Bmax<=100 and c0>0 and c1>=0
    with lzma.open(ROOT/f'v{q}_{k}_{Bmax}_{c0}_{c1}.xz','rt') as f:
        obj=json.load(f)
    assert (obj['q'],obj['k'],obj['Bmax'],obj['c0'],obj['c1'])==(q,k,Bmax,c0,c1)
    costs=[cost(q,k,p) for p in obj['W']]
    stack=[(F(0),F(Bmax,100),F(0),F(6,q-4),0)]
    r=q-1
    stat=Counter()
    while stack:
        b,B,l,U,n=stack.pop()
        stat['boxes']+=1
        U=ceiling(q,b,U)
        # Keep every possible counterexample v <= (c0+beta*c1)/100.
        # Its weakest necessary lower bound on u occurs at the RIGHT endpoint.
        lower=(c0+B*c1)/100
        l=max(l,1/lower-1)
        if l>U:
            stat['excluded']+=1
            continue
        assert 0<l<=U
        z=b*tau(q,U)
        def test(x):
            return strict(costs,k,(1+x)*(1-z)/q,(1+x)*(1+B/r)/q,x)
        if any(t and u for t,u in zip(test(l),test(U),strict=True)):
            stat['proved']+=1
            continue
        if n>=depth:raise ArithmeticError(('unresolved minimum',q,*map(float,(b,B,l,U))))
        if 5*(B-b)>2*(U-l):
            m=(B+b)/2
            stack.extend([(b,m,l,U,n+1),(m,B,l,U,n+1)])
        else:
            m=(l+U)/2
            stack.extend([(b,B,l,m,n+1),(b,B,m,U,n+1)])
    print('minimum',q,k,'polynomials',len(costs),dict(stat),flush=True)
    return stat

FULL=[(11,0,14),(10,20,14),(9,35,18),(8,62,14),(7,98,14)]
SMALL=[(10,12,20,74,21),(9,15,35,71,26)]
def verify():
    if not __debug__:
        raise RuntimeError('Use Python without -O.')
    for row in FULL:check(*row)
    for row in SMALL:minimum(*row)
if __name__=='__main__':verify()
