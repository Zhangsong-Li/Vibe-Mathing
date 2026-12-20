"""Compute the quartic coefficient in the four-state posterior expansion.

All comparisons use rational arithmetic in Q(sqrt(226)). Decimal output
is for readability only. Run with Python 3.10 or later, without -O.
"""
from math import comb, prod, sqrt, factorial
from itertools import product
from fractions import Fraction as F
from collections import defaultdict
from functools import lru_cache

def exps(Q,n,upper=None):
    if Q==1:
        if n>=0 and (upper is None or n<=upper):yield (n,)
    else:
        for i in range(min(n,n if upper is None else upper),-1,-1):
            for b in exps(Q-1,n-i,i):
                yield (i,)+b

@lru_cache(None)
def multinom(a):
    return factorial(sum(a))//prod(factorial(i) for i in a)
@lru_cache(None)
def binoms(a):
    c=defaultdict(int)
    for b in product(*[range(i+1) for i in a]):
        c[tuple(sorted(b,reverse=True))]+=prod(comb(i,j) for i,j in zip(a,b))
    return dict(c)
@lru_cache(None)
def output_coef(a,D):
    q=len(a); r=sum(a)
    # Expand (W - bar(W))^a times the truncated series for bar(W)^(1-r).
    # Index monomials in W by the sorted tuple of their exponents.
    vec=defaultdict(F)
    for h in range(D-r+1):
        for k in range(h+1):
            c0=(-1)**k*comb(r+h-2,h)*comb(h,k)
            for beta,c in binoms(a).items():
                t=r+k-sum(beta)
                for b0 in product(*[range(t+1) for _ in range(q-1)]):
                    if sum(b0)>t:continue
                    b=(*b0,t-sum(b0))
                    aa=tuple(sorted((i+j for i,j in zip(beta,b)), reverse=True))
                    vec[aa]+=F((-1)**(r-sum(beta))*c*c0*multinom(b),q**t)
    return {b:c for b,c in vec.items() if c}

def solve(q,lam,RHO=F(1),M=4,pr=True):
    d=RHO/(lam**2)
    moments={}
    for j in range(2,2*M+1):
        for a in exps(q,j):
            moments[a]=[0]*(M+1)
            if j==2: moments[a][1]=1 if a[0]==2 else -F(1,q-1)
    values=[]
    for n in range(1,M+1):
        # Compute degree n in m of each raw product moment of W. Only
        # lower powers of the moments of degree >=3 are needed at this
        # stage. The current unknowns enter through a single mark only.
        coeff={}
        for j in range(0,2*n+1):
            for a in exps(q,j):
                terms=[0]*(n+1)
                for b,c in binoms(a).items():
                    if sum(b)<2: continue
                    ctr=d*lam**sum(b)*c
                    for k,x in enumerate(moments[b][:n+1]):
                        terms[k]+=x*ctr
                expcoef=[1]
                for k in range(1,n+1):
                    expcoef.append(sum(t*terms[t]*expcoef[k-t] for t in range(1,k+1))*F(1,k))
                coeff[a]=expcoef[n]
        for j in range(2,min(2*n,2*M-2)+1):
            if n==M and j>2:break
            for a in exps(q,j):
                new=sum(c*coeff[b] for b,c in output_coef(a,2*n).items())
                if j==2 and a[0]==2:
                    values.append(new)
                    if pr:print("B",n, float(new), 'exact',new)
                if j>2:moments[a][n]=new/(1-d*lam**j)
    return values,moments


class Surd:
    """An element a+b sqrt(226) of an exact quadratic extension."""
    def __init__(self, a, b=0):
        self.a, self.b = F(a), F(b)
    def __add__(self, other):
        if not isinstance(other, Surd):
            other=Surd(other)
        return Surd(self.a+other.a, self.b+other.b)
    __radd__=__add__
    def __neg__(self):
        return Surd(-self.a, -self.b)
    def __sub__(self, other):
        return self+(-other)
    def __rsub__(self, other):
        return -self+other
    def __mul__(self, other):
        if not isinstance(other, Surd):
            return Surd(self.a*other, self.b*other)
        return Surd(self.a*other.a+226*self.b*other.b,
                    self.a*other.b+self.b*other.a)
    __rmul__=__mul__
    def __rtruediv__(self, other):
        n=self.a**2-226*self.b**2
        return other*Surd(self.a/n,-self.b/n)
    def __truediv__(self, other):
        return (1/other)*self if isinstance(other,Surd) else self*F(1,other)
    def __pow__(self,n):
        ans=Surd(1)
        for _ in range(n): ans=ans*self
        return ans
    def __eq__(self,other):
        t=self-other
        return t.a==t.b==0
    def __repr__(self):
        return f"({self.a}) + ({self.b}) sqrt(226)"
    def __float__(self):
        return float(self.a)+float(self.b)*sqrt(226)

def check_centered(laws, q=4):
    # The moments must annihilate multiples of the sum of coordinates.
    for deg in range(1,7):
        for a in exps(q,deg-1):
            for t in range(1,4):
                value = 0
                for i in range(q):
                    b = tuple(sorted((e+(j==i) for j,e in enumerate(a)),reverse=True))
                    if deg>=2:
                        value += laws[b][t]
                assert value == 0, (a,t,value)

if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    lam = Surd(-18,1)/14
    assert 14*lam**2+36*lam+7 == 0
    B, laws = solve(4,lam)
    check_centered(laws)
    assert B[:3] == [1,0,0]
    assert B[3] == Surd(12488,-1068)/48735
    assert 12488**2 < 226*1068**2
    for l in (F(-1,4), F(-1,5), F(1,2)):
        for r in (F(1), F(101,100)):
            B,laws = solve(4,l,r,M=4,pr=False)
            check_centered(laws)
            assert B[:2] == [r,0]
            assert B[2] == -7*r**3/27 + r**4/9*(5*l*l/(1-r*l*l)-12*l/(1-r*l))
    print("Verified exact quartic coefficient, negative sign and centering identities.")
