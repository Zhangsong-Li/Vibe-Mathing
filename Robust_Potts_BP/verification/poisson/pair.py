"""Two-estimator initialization of the scalar bound in Appendix P."""
from fractions import Fraction as F
from math import comb
from functools import lru_cache
import numpy as np
def P(q,v,h,b,w):
    r=q-1;x=F(1,q-2)
    g=v+h*(1-v)
    t=(1-(q-2)*b*g/r)/r
    y=1-t
    H=2*x*x*t*y+x*(1+x-2*x*x)*y*y
    z=(1+(q-2)*h)/r
    A=z+w*(1-z)
    a=t+y/w
    c=2*(t-x*y/w)
    d=2*(t*t+x**3*y*y+H/w)+4*v*(t+x*x*y/w)
    return (1-v)*(d+v*(a-2*c))-A*(a*d-v*c*c)

@lru_cache(None)
def rev(d):
    # Evaluation at j/d, Bernstein controls.
    n=d+1
    mat=[[F(comb(d,k)*j**k*(d-j)**(d-k),d**d) for k in range(n)]+[F(i==j) for i in range(n)] for j in range(n)]
    for i in range(n):
        m=mat[i][i]
        mat[i]=[x/m for x in mat[i]]
        for j in range(n):
            if i!=j:mat[j]=[x-mat[j][i]*y for x,y in zip(mat[j],mat[i],strict=True)]
    return np.array([z[n:] for z in mat],dtype=object)
def transform(a,i,n):
    return np.moveaxis(np.tensordot(rev(n),a,axes=([1],[i])),0,i)
def split(a,i):
    X=np.moveaxis(a,i,0)
    l=[X[0]];r=[X[-1]]
    for _ in range(len(X)-1):
        X=(X[:-1]+X[1:])*F(1,2)
        l.append(X[0]);r.append(X[-1])
    return [np.moveaxis(np.array(x,dtype=object),0,i) for x in (l,r[::-1])]
def cover(q,l,u,b,B,w,hmax=F(1)):
    # degrees in v,h,beta respectively
    deg=(4,4,3)
    v=np.array([l+(u-l)*j/deg[0] for j in range(deg[0]+1)],dtype=object)
    h=np.array([F(-1,q-2)+(hmax+F(1,q-2))*j/deg[1] for j in range(deg[1]+1)],dtype=object)
    t=np.array([b+(B-b)*j/deg[2] for j in range(deg[2]+1)],dtype=object)
    A=P(q,v[:,None,None,None],h[None,:,None,None],t[None,None,:,None],np.array(w,dtype=object))
    for i,d in enumerate(deg):A=transform(A,i,d)
    def check(a,d):
        if np.any((a>0).all(axis=(0,1,2))):return 1
        if d>=18:raise ArithmeticError('inconclusive')
        i=(1,0,1,0,2)[d%5]
        return sum(check(x,d+1) for x in split(a,i))
    return check(A,0)
