"""Exact two-variable checks for the estimates with three labels."""
from math import comb, factorial
from fractions import Fraction as Q
import numpy as np

def add(*polys):
    a=np.zeros(tuple(max(p.shape[j] for p in polys) for j in range(2)),dtype=object)
    for p in polys:a[:len(p),:p.shape[1]]+=p
    return a
def mul(p,*others):
    for v in others:
        a=np.zeros((len(p)+len(v)-1,p.shape[1]+v.shape[1]-1),dtype=object)
        for i,row in enumerate(v):
            for j,t in enumerate(row):
                if t:a[i:i+len(p),j:j+p.shape[1]]+=t*p
        p=a
    return p
def mono(i,j):
    a=np.zeros((i+1,j+1),dtype=object);a[i,j]=1
    return a
def gain():
    w,c,o=mono(1,0),mono(0,1),mono(0,0)
    f=add(o,mul(w,c,c));g=add(o,mul(w,w,c));h=add(5*o,2*mul(c,c))
    p=add(mul(c,w,g,h),mul(w,f,h),mul(f,g,add(h,-5*c)))
    q=mul(f,g,h)
    def up(u):
        a=np.zeros(tuple(6*np.array(u.shape)-5),dtype=object)
        a[::6,::6]=u
        return a
    k=add(50*o,50*mono(3,0),50*mono(3,3),-252*mono(2,1))
    return add(mul(100*mono(0,3),up(p)),mul(k,up(q)))
def ratios():
    h=add(mono(0,0),mono(12,0),mono(12,12))
    d=add(h,-mono(6,0),-mono(6,6),-mono(12,6))
    v=add(2*d,-h,3*mono(8,4))
    u=add(mono(6,3),mono(9,3),mono(9,6),-3*mono(8,4))
    return add(11*d,-100*u),add(6*d,20*v,-100*u)
def transform(n,k):
    # Monomial j becomes k^(n-j) (i+(i+1)s)^j (1+s)^(n-j).
    a=np.zeros((k*(n+1),n+1),dtype=object)
    for i in range(k):
        for j in range(n+1):
            for b in range(j+1):
                t=k**(n-j)*comb(j,b)*i**(j-b)*(i+1)**b
                for c in range(n-j+1):
                    a[i*(n+1)+b+c,j]+=t*comb(n-j,c)
    return a
def expbox(x):
    u=sum(x**n/factorial(n) for n in range(26))
    return u,u+2*x**26/factorial(26)
def check():
    for p,k,shape in zip([gain(),*ratios()],[2,4,2],[(22,34),(13,13),(13,13)]):
        assert p.shape==shape
        assert (transform(len(p)-1,k)@p@transform(p.shape[1]-1,k).T).min()>=0
    assert expbox(Q(135,1000))[1]<Q(1145,1000)
    assert expbox(Q(2475,10000))[1]<Q(1281,1000)
    assert expbox(Q(5425,10000))[0]>Q(17,10)
    c=Q(217,100)
    z=1/expbox(c)[0]
    assert 9*(z-Q(26,100)*z*z)<Q(998,1000)
    assert 9*Q(9,4)/c/expbox(Q(9,4))[0]<Q(985,1000)
if __name__=='__main__':
    check()
