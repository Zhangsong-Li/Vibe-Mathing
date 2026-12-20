"""Fifteen real, symmetric, degree-one functions on likelihoods."""
from fractions import Fraction as Q
from itertools import permutations
from functools import cache
from math import comb,factorial,lcm
import numpy as np
from . import tables
N=15
L=Q(-1,3)
def modes():
    # (real and imaginary parts), in units of 1/60.
    out=[]
    for k in (0,21,42):
        out.append(((30,k),(30,-k)))
        if not k:out.append(((15,0),(45,0)))
        out.append(((15,k),(15,-k),(30,0)))
        out.append(((20,k),(20,-k),(20,0)))
        out.append(((15,k),(15,-k),(15,0),(15,0)))
        if k:out.append(((15,k),(15,k),(15,-k),(15,-k)))
    return tuple(out)
def inverse(a):
    n=len(a)
    t=np.eye(n,dtype=object)
    v=np.c_[np.asarray(a,dtype=object)*Q(1),t]
    for i in range(n):
        j=next(j for j in range(i,n) if v[j,i])
        v[[i,j]]=v[[j,i]]
        v[i]/=v[i,i]
        for j in range(n):
            if j!=i:v[j]-=v[j,i]*v[i]
    return v[:,n:]
def jets(w):
    # A(1+t w). Store derivatives, not ordinary coefficients.
    assert sum(w)==0
    out=[]
    for a in modes():
        c=[0]*7
        W=tuple(set(permutations(a+((0,0),)*(4-len(a)))))
        for p in W:
            # product rule, each derivative carries a factor 60^j
            r=[1]+[0]*6;z=[0]*7
            for m,(s,t) in zip(w,p):
                if not m or (not s and not t):continue
                h=[1];g=[0]
                for j in range(6):
                    x,y=h[j],g[j]
                    h.append(m*((s-60*j)*x-t*y))
                    g.append(m*(t*x+(s-60*j)*y))
                for j in range(6,0,-1):
                    x,y=0,0
                    for k in range(j+1):
                        l=comb(j,k)
                        x+=l*(r[k]*h[j-k]-z[k]*g[j-k])
                        y+=l*(r[k]*g[j-k]+z[k]*h[j-k])
                    r[j],z[j]=x,y
            for j in range(7):c[j]+=r[j]
        out.append([Q(-v,len(W)*60**j) if j else Q(0) for j,v in enumerate(c)])
    return np.asarray(out,dtype=object).T
DIRECTIONS=((3,-1,-1,-1),(1,1,-1,-1),(1,-1,0,0))
PARTS={2:((2,),),3:((3,),),4:((2,2),(4,)),5:((2,3),),6:((2,2,2),(2,4),(3,3))}
@cache
def coefficients():
    # Coefficients of A(1+w) on the hyperplane sum w=0 in power sums.
    J=np.stack([jets(w) for w in DIRECTIONS])
    out={}
    for k,parts in PARTS.items():
        m=[]
        for w in DIRECTIONS[:len(parts)]:
            m.append([int(np.prod([sum(z**j for z in w) for j in p])) for p in parts])
        v=inverse(m)@J[:len(parts),k]/factorial(k)
        out[k]=v
    return out
def basis(order,both=False):
    u=[]
    for j,x in coefficients().items():
        if j>=order:continue
        u.append(np.c_[x,x*L**j*(9 if both else 1)])
    if not u:return np.zeros((0,30),dtype=object)
    return np.vstack(u)
@cache
def all_coeffs():
    J=[];names=[]
    for k,x in coefficients().items():
        J.extend(np.c_[x,x*L**k])
        names+=list(PARTS[k])
    return names,np.stack(J)
def mul(a,b):
    # exponential generating functions through six
    return [sum(comb(i,j)*a[j]*b[i-j] for j in range(i+1)) for i in range(7)]
@cache
def generators():
    n,M=all_coeffs()
    den=lcm(*(w.denominator for w in M.ravel()))
    return n,np.array([[int(w*den) for w in row] for row in M],dtype=object),den
def radial_constants(i,j):
    # radial exponents [0,i/256,j/256,1]. Scale by 1024^k.
    X=[[(-a)**k for k in range(7)] for a in (0,4*i,4*j,1024)]
    m=[sum(v[k] for v in X)//4 for k in range(7)]
    o=[1]+[0]*6
    inv=o.copy()
    for k in range(1,7):
        inv[k]=-sum(comb(k,r)*inv[k-r]*m[r] for r in range(1,k+1))
    powers=[[0]*7 for k in range(5)]
    for z in X:
        y=[a-b for a,b in zip(z,m)]
        g=y
        for k in range(2,5):
            g=mul(g,y)
            powers[k]=[a+b for a,b in zip(g,powers[k])]
    names,M,den=generators()
    t=[]
    for code in names:
        g=o
        for k in code:g=mul(g,powers[k])
        for k in range(1,sum(code)):g=mul(g,inv)
        t.append(g)
    q=np.asarray(t,dtype=object).T@M
    return q,[den*factorial(k)*1024**k for k in range(7)]
