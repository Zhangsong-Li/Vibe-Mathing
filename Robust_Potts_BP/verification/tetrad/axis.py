"""Separated Bernstein enclosures for the logarithmic simplex in four colors."""
from fractions import Fraction as R
from functools import cache
from math import comb, factorial, isqrt, cos, pi
from coloring.nodes import polynomial, lagrange
U=480
P=536
W=1<<P
M=232
B=1<<M
Z=1<<17
# interval boundaries, degree, 16 times the real shift
SCALAR=( (0,18,22),(1,18,19),(3,20,14),(6,20,7),(10,22,3),
    (16,25,3),(25,29,3),(38,31,3),(54,34,3),(75,33,3),(100,0,0))
MATRIX=( (0,17,37),(1,17,30),(3,17,18),(6,17,11),(10,19,7),
    (16,22,6),(25,25,6),(38,27,6),(54,30,7),(75,33,7),(100,36,8),(131,0,0))
def mesh(k):
    a=MATRIX if k else SCALAR
    return [(x,y,n,s) for (x,n,s),(y,_,_) in zip(a,a[1:])]
def quotient(z):return z.numerator*W//z.denominator
def prod(t,u):
    a,b=t;c,d=u
    return a*c-b*d,a*d+b*c
def seed(x,y):
    # exp(x+i y) to high absolute accuracy
    assert -2048<=x<=16 and abs(y)<=2048
    xr=quotient(x)>>16
    yr=quotient(y)>>16
    a,b=W,0
    for j in range(70,0,-1):
        a,b=W+(a*xr-b*yr)//(j*W),(a*yr+b*xr)//(j*W)
    for j in range(16):
        a,b=(a*a-b*b)//W,2*a*b//W
    return a,b
@cache
def eup(x):
    if x>16:return eup(x/16)**16
    a,b=seed(x,R(0))
    return R(a+(1<<100),W)
def csqrt(x):
    return R(isqrt((x.numerator<<200)//x.denominator)+1,1<<100)
@cache
def basis(n,k):
    # First k derivatives of orders 0,...,k-1, then distinct nodes
    m=n+1-k
    v=tuple(round(Z*(1.-cos((j+.5)*pi/m))*.5) for j in range(m))
    assert tuple(sorted(set(v)))==v and v[0]>=1 and v[-1]<Z
    norm=max(abs(z) for a,b in zip((0,)+v,v+(Z,)) for z in polynomial(a,b,v))/Z**m
    assert norm<8*R(1,4**m)
    co=lagrange(v,0,Z)
    H=[[R(0)]*(n+1) for j in range(n+1)]
    for j in range(n+1):
        for r in range(min(j+1,k)):H[j][r]=R(comb(j,r),comb(n,r))
        if j>=k:
            t=R(comb(j,k),comb(n,k))
            for i,x in enumerate(v):
                p=t*co[j-k][i]*R(Z,x)**k
                H[j][k+i]=p
                for r in range(k):H[j][r]-=p*R(x,Z)**r
    assert max(sum(map(abs,row)) for row in H)<(1<<110)
    return v,norm,tuple(tuple(round(z*W) for z in row) for row in H)
@cache
def make(a,b,n,s,r,i):
    k=6 if a==0 else 0
    v,norm,H=basis(n,k)
    x=R(r,U);y=R(i,U)
    t=b-a;h=R(s,16)
    z=(h-x)*t;w=-y*t
    m=n+1
    err=eup(-a*x+max(z,0))*csqrt((z*z+w*w)**m)*norm/factorial(m)
    assert 7<=n<=45 and max(abs(z),abs(w))<=256 and h*t<=16
    tx=[(W,0)]
    for j in range(1,k):
        u,vv=prod((quotient(z),quotient(w)),tx[-1])
        tx.append((u//(W*j),vv//(W*j)))
    tx=tx[:k]+[seed(-x*a+z*R(g,Z),-y*a+w*R(g,Z)) for g in v]
    out=[]
    for j,row in enumerate(H):
        scale=eup(-h*t*j/n)
        u,vv=(sum(d*z[l] for d,z in zip(row,tx)) for l in (0,1))
        c=seed(-h*t*j/n,R(0))[0]
        val=((u*c)>>(3*P-M),(vv*c)>>(3*P-M))
        errj=err*R(comb(j,k),comb(n,k))*scale
        out.append((val,errj+R(2,B)))
    return tuple(out)
@cache
def generate(kind,axis,code,lower):
    r,i=code
    rows=make(*axis,r,i)
    a,b,n,s=axis
    lower=R(lower,U)
    assert R(r,U)>=lower>=0
    err=R(0);mag=R(0)
    for j,(p,e) in enumerate(rows):
        up=eup(lower*(a+R((b-a)*j,n)))
        err=max(err,e*up)
        mag=max(mag,csqrt(R(p[0]**2+p[1]**2,B**2)*up**2))
    return err,mag
