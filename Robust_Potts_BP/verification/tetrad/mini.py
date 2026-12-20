"""An alternative grid for the single cube containing the uniform posterior."""
from . import stream,grid,marks,axis,scalar
import numpy as np
from fractions import Fraction as Q
from functools import cache
from math import factorial
M=((Q(0),Q(1,8),11,37),(Q(1,8),Q(3,8),13,37),(Q(3,8),Q(1),15,37))
@cache
def axisrow(j):
    row=[];m=grid.limits(1)[j]
    r,i=int(j.real),int(j.imag)
    for c in M:
        err,mag=axis.generate(1,c,(r,abs(i)),m)
        assert err<Q(1,10**15) and mag<Q(1001,1000)
        co=axis.make(*c,r,abs(i))
        row.extend(complex(u/axis.B,(v if i>=0 else -v)/axis.B) for (u,v),e in co)
    return np.array(row)
def mesh():
    t=stream.Mesh.__new__(stream.Mesh)
    t.k=1;t.m=6;t.r=92
    J,C,b=marks.table(5,1)
    K=np.unique(J)
    V=np.stack([axisrow(j) for j in K],axis=1)
    t.val=np.concatenate([np.linspace(float(a),float(q),n+1) for a,q,n,s in M])
    t.lo=np.concatenate([np.full(n+1,float(a)) for a,q,n,s in M])
    t.j=np.concatenate([np.arange(n+1) for a,q,n,s in M])
    t.i=np.concatenate([np.full(n+1,i) for i,(a,q,n,s) in enumerate(M)])
    t.prepare(V,J,C,b)
    k=len(t.val)
    F=np.array([[i,j,k] for i in range(k) for j in range(k)])
    I=stream.index(F,np.arange(k))
    W=t.slice(F)
    return t,I,np.ascontiguousarray(W.transpose(2,0,1))
@cache
def radii(h):
    def e(t):return sum(t**i/factorial(i) for i in range(25))
    def cap(x,y,z):
        u=e(z)+e(z+y)+e(z+y+x)-3
        if h==1. or not u:return 1.
        return scalar.dyadic(4*Q(h)/((1-Q(h))*u))
    p=[k[0] for k in M]
    return np.array([[[cap(x,y,z) for z in p] for y in p] for x in p])
