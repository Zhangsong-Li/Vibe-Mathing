"""Rational one-sided certificate for the Gaussian inequality in the note.

Run with Python 3.10+ without -O. Standard library only. Every comparison
in this file uses integers or fractions. The analytic tail, aliasing and
interpolation estimates are proved in the accompanying research note.
"""
from collections import defaultdict
from fractions import Fraction as F
from math import factorial, prod, isqrt
from functools import lru_cache

# Part 1. Generator of the categorical posterior diffusion on monomials.
def generator(poly):
    out=defaultdict(int)
    for a,v in poly.items():
        n=sum(a)
        out[a]+=v*sum(k*(k-1)//2 for k in a)
        for i,k in enumerate(a):
            t=list(a)
            t[i]+=1
            out[tuple(t)]-=v*(n-1)*k
            t[i]+=1
            out[tuple(t)]+=v*n*(n-1)//2
    return {a:v for a,v in out.items() if v}

def bernstein_bound(poly,degree):
    # Multiply lower degree monomials by powers of sum_i p_i = 1.
    coeff=defaultdict(int)
    todo=poly
    while todo:
        temp=defaultdict(int)
        for a,v in todo.items():
            assert sum(a)<=degree
            if sum(a)==degree:
                coeff[a]+=v
            else:
                for i in range(len(a)):
                    t=list(a)
                    t[i]+=1
                    temp[tuple(t)]+=v
        todo=temp
    return max(F(abs(v)*prod(factorial(k) for k in a),factorial(degree))
               for a,v in coeff.items())

def small(q):
    p={tuple(2*int(i==j) for i in range(q)):1 for j in range(q)}
    deriv=[]
    for _ in range(6):
        p=generator(p)
        deriv.append(F(q,q-1)*sum(F(v,q**sum(a)) for a,v in p.items()))
    expected={
        3:[F(1,3),-F(1,9),-F(1,9),F(37,27),-F(1033,81)],
        4:[F(1,4),0,-F(7,32),F(27,32),-F(179,64)]
    }
    assert deriv[:5]==expected[q]
    b=F(q,q-1)*bernstein_bound(p,28)
    assert b < 3000
    # g''(u)<0 on 0<u<=1/10, discarding nonpositive terms.
    if q==3:
        assert deriv[1]+deriv[3]/200+F(3000,240000)<0
    else:
        assert deriv[2]+deriv[3]/20+F(3000,24000)<0
    print("small interval   q =",q,"  sixth derivative bound =",b,flush=True)

# Part 2. Positive quadrature. Scores are upper bounds times Q unless
# explicitly labeled as lower bounds. Downward division uses floor.
P=192
Q=1<<P
K=72
R=1<<K
H=10                   # lattice spacing 1/H
Y=80*H                 # y ranges over [-80,80]
SIZE=52                # bytes for one exact integer convolution digit
EPS=F(1,10**8)         # relative infinite lattice error
TAIL=F(1,10**12)       # absolute omitted lattice mass

def up(n,d):
    assert n>=0 and d>0
    return (n+d-1)//d

def mul(a,b):
    return (a*b+Q-1)>>P

def eneg(a,b=1):
    # Upper bound on Q*exp(-a/b) from (1+a/(b*R))**(-R).
    assert a>=0 and b>0
    x=up(Q*b*R,b*R+a)
    for _ in range(K):
        x=mul(x,x)
    return x

def eposlo(a,b):
    # Lower bound on Q*exp(a/b).
    x=Q+(Q*a)//(b*R)
    for _ in range(K):
        x=(x*x)>>P
    return x

def eposhi(a,b):
    # Upper bound on Q*exp(a/b) for a/b < R.
    x=up(Q*b*R,b*R-a)
    for _ in range(K):
        x=mul(x,x)
    return x

@lru_cache(None)
def functions(j):
    # f_k(w)=exp(k*w-exp(w)), k=0,1,2, w=j/H.
    if j>=8*H:
        # exp(8)>200, t^k exp(-t)<=200^2 exp(-200)<2^-192 at t>=200.
        return (1,1,1)
    if j>=0:
        lo=eposlo(j,H)
        hi=eposhi(j,H)
    else:
        hi=eneg(-j,H)
        lo=(Q*Q)//eposhi(-j,H)
    a=eneg(lo,Q)
    b=mul(a,hi)
    c=mul(b,hi)
    return (a,b,c)

def atan_partial(n,m):
    return sum(F((-1)**k,(2*k+1)*n**(2*k+1)) for k in range(m))
PI_LO=16*atan_partial(5,16)-4*atan_partial(239,5)
assert PI_LO>3

def packed(values):
    return int.from_bytes(b''.join(v.to_bytes(SIZE,"little") for v in values),
                          "little")

def discrete_moments(s):
    # Lattice indices -M,...,M with M/H >= s+12*sqrt(s)+1.
    M=H+up(H*s.numerator,s.denominator)+isqrt(
        ((12*H)**2*s.numerator)//s.denominator)+1
    normal=F(Q*Q,2*H**2)/(PI_LO*s)
    coeff=isqrt(normal.numerator//normal.denominator)+1
    weights=[mul(coeff,eneg(i*i*s.denominator,2*H*H*s.numerator))
             for i in range(M+1)]
    weights=weights[:0:-1]+weights
    w=packed(weights)
    result=[]
    # Symmetric Gaussian weights turn each convolution into a dot product.
    for column in zip(*(functions(j) for j in range(-Y-M,Y+M+1))):
        assert max(column)*max(weights)*len(weights) < 1<<(8*SIZE)
        p=packed(column)*w
        data=p.to_bytes(SIZE*(len(column)+len(weights)-1),'little')
        result.append([(int.from_bytes(data[SIZE*i:SIZE*(i+1)],'little')
                        +Q-1)>>P for i in range(2*M,2*M+2*Y+1)])
    return zip(*result)

def integral_upper(s,qs):
    # Upper bounds for 1-g_q(s)+s*g_q'(s), on the truncated lattice.
    n=s.numerator
    d=s.denominator
    sums={q:0 for q in qs}
    for j,(a,b,c) in enumerate(discrete_moments(s),-Y):
        fy=ey[j+Y]
        # Numerator uses 2d*(B^2 A) + n*(2 C^2 A + (q-2) C B^2).
        basic=2*d*b*b*a+2*n*c*c*a
        other=n*c*b*b
        factor=Q
        for q in qs:       # contiguous q from 3, so factor bounds A^(q-3)
            sums[q]+=fy*factor*(basic+(q-2)*other)
            factor=mul(factor,a)
    # fy and factor have scale Q, basic and other have scale Q^3.
    # exp(-s/2) contributes a further Q and dy is 1/H.
    pref=F(eneg(n,2*d),2*d*H*Q**6)
    return {q:(q*pref*sums[q]+TAIL)/(1-EPS) for q in qs}

def grid():
    # Contiguous rational segments, endpoints in thousandths.
    ends=[100,200,400,700,1000,2000,4000,8000,24000]
    steps=[1,5,15,30,100,250,500,1000]
    for a,b,h in zip(ends,ends[1:],steps):
        assert (b-a)%h==0
        for p in range(a,b,h):
            yield F(p,1000)
    yield F(24)

def medium():
    global ey
    ey=[eposhi(-j,H) if j<0 else eneg(j,H) for j in range(-Y,Y+1)]
    points=list(grid())
    total=0
    lower=F(1)
    for k,s in enumerate(points):
        stop=points[min(k+1,len(points)-1)]
        qs=[q for q in range(3,26) if q<=4 or stop>F(q*(q-4),q+2)]
        assert qs==list(range(3,qs[-1]+1))
        vals=integral_upper(s,qs)
        if k:
            for q,left in prev.items():
                assert q in vals
                cost=(s+F(q,2))*(s/a-1)**2/8
                margin=1-cost-max(left,vals[q])
                assert margin>0, (q,a,s)
                lower=min(margin,lower)
                total+=1
        if k%25==0:
            print("quadrature nodes checked",k+1,"of",len(points),flush=True)
        a=s
        prev=vals
    print("nodes",len(points),"interval checks",total,
          "minimum margin exceeds", (lower*10**9).__floor__(),"/ 10^9")
    assert lower>F(37021,10**9)
    # Lower estimates for exp(5), exp(6) and exp(8) by partial sums.
    for x,target in [(5,143),(6,163),(8,200)]:
        assert sum(F(x**k,factorial(k)) for k in range(21))>target

if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run without -O. All verification uses assertions.")
    small(3)
    small(4)
    medium()
    print("All rational checks passed.")
