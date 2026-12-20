"""Radial interpolation after subtracting zero, two, four or six Taylor terms."""
from . import tables,modes
from functools import cache,lru_cache
from math import factorial
import numpy as np
P=220
W=1<<P
D=170
C=tuple(W//factorial(k) for k in range(62))
A=tuple(W//(2*k+1) for k in range(205))
def mul(x,y):return x*y>>P
def exp(x):
    assert abs(x)<=W
    z=C[-1]
    for v in reversed(C[:-1]):z=v+mul(x,z)
    return z
def power(x,q):
    assert -2*W<=q<=0
    a=exp(q//4);b=exp(q//3)
    t=(7*q)//20;u=-mul(t,t)
    c,d=C[60],C[61]
    for k in range(58,-1,-2):
        c=C[k]+mul(c,u);d=C[k+1]+mul(d,u)
    return x,a,b,c,mul(t,d)
@lru_cache(50000)
def basic(p):
    q=-p*W//(256*512)
    t=exp(q//2)
    return power(mul(t,t),q)
@lru_cache(50000)
def upper(x):
    u=(W-x)*W//(W+x)
    assert 0<=u<=W*2//3
    v=mul(u,u)
    t=A[-1]
    for r in reversed(A[:-1]):t=r+mul(t,v)
    return power(x,-2*mul(u,t))
PAIRS=((0,1),(0,2),(0,3),(1,2),(1,3),(2,3))
def moments(a,m):
    g=[x[1] for x in a];h=[x[2] for x in a];p=[mul(x,x) for x in g]
    full=mul(mul(g[0],g[1]),mul(g[2],g[3]))
    v=[];w=[];t=[];c=[];z=0
    for (i,j),(k,l) in zip(PAIRS,reversed(PAIRS)):
        b=mul(g[i],g[j])
        v.append(mul(p[i],p[j]))
        z+=mul(b,p[i]+p[j])
        w.append(mul(b,p[k]+p[l]))
        t.append(mul(mul(h[i],h[j]),h[k]+h[l]))
        c.append(mul(a[i][3],a[j][3])+mul(a[i][4],a[j][4]))
    out=[m-sum(v)//6,m-z//12,m-sum(w)//12,m-sum(t)//12,m-full]
    for bv in (c,[2*mul(x,x)-W for x in c]):
        for f,r in [(v,6),(w,12),(t,12)]:
            out.append(m-sum(mul(x,y) for x,y in zip(f,bv))//r)
        out.append(m-mul(full,sum(bv))//6)
        out.append(m-mul(full,sum(mul(bv[i],bv[5-i]) for i in range(3)))//3)
    return out
@lru_cache(2500)
def scalars(i,j):
    a,d=modes.radial_constants(i,j)
    return [[int(v)*W//u for v in row] for row,u in zip(a,d)]
def nodal(r,i,j,low):
    if i>j:i,j=j,i
    if r==0:
        v=scalars(i,j)
        return v[0]+[W]+v[2]+v[4]+v[6]
    a=[basic(r*k) for k in (0,i,j,256)]
    t=sum(x[0] for x in a)
    b=[upper((t-x[0])//3) for x in a]
    m=t//4
    f=moments(a,m)+moments(b,m)
    v=f+[m]
    if not low:return v
    s=scalars(i,j)
    # At the origin the constant and linear terms vanish.
    y=f.copy()
    for k in (2,4,6):
        v.extend((x*512**k)//r**k for x in y)
        if k==6:break
        for t in (k,k+1):
            u=r**t;d=512**t
            y=[x-c*u//d for x,c in zip(y,s[t])]
    return v
@cache
def trans():
    return np.array([[round((1<<D)*p) for p in row] for row in tables.trans()],dtype=object)
def change(x):
    n=len(x)
    return (trans()@x.reshape(n,-1)).reshape(x.shape)>>D
def tile(a,b,c):
    g=tables.nodes.NODES[18];n=len(g)
    M=121 if a==0 else 31
    A=np.empty((n,n,n,M),dtype=object)
    for i,s in enumerate(g):
        for j,t in enumerate(g):
            for k,u in enumerate(g):
                x,y=t+b*128,u+c*128
                if b==c and j>k:A[i,j,k]=A[i,k,j]
                else:A[i,j,k]=nodal(3*(128*a+s),x,y,a==0)
    for r in range(3):
        assert np.max(abs(A))<=10**4*W
        v=np.moveaxis(A,r,0)
        A=np.moveaxis(change(v),0,r)
    B=A.astype(float).reshape(-1,M)*2.**(-P)
    assert np.max(abs(B))<1.e4
    return B
def tiles():
    for a in range(2):
        for b,c in ((0,0),(0,1),(1,1)):
            yield (a,b,c),tile(a,b,c)
