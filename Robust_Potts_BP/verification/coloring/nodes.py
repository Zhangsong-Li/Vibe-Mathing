"""Rational projection and interpolation grids for three colors."""
from fractions import Fraction as Q
from math import comb, factorial
from functools import lru_cache
from itertools import product, permutations
import struct
import sys
from pathlib import Path

NODES={
  18:(0,1,4,9,15,23,32,42,53,64,75,86,96,105,113,119,124,127,128),
  16:(0,1,5,11,19,28,40,52,64,76,88,100,109,117,123,127,128),
  14:(0,2,6,14,24,36,50,64,78,92,104,114,122,126,128),
}
KNOTS=[0,1,4,7,10,14,18,23,29,35,41,47,53,59,65,75,85,95,105,117,129,141,155,169,185,203,222,240]
# Doubled endpoints
def coefficients(k):
    out=[]
    for i in range(k+1):
        out.append(((12,2*i),(12,-2*i),(0,0)))
        out.append(((6,2*i),(18,-2*i),(0,0)))
        for j in sorted(set((-i, -i//2, 0))):
            out.append(((6,2*i),(6,2*j),(12,-2*i-2*j)))
        out.append(((8,2*i),(8,-2*i),(8,0)))
        if i>1:
            out.append(((8,2*i),(8,-i),(8,-i)))
    return out
def imag(a):
    return sorted(a)!=sorted((x,-y) for x,y in a)
def polynomial(a,b,roots):
    # Bernstein coefficients on [a,b] of the product of (x-r)
    c=[1]
    for j,u in enumerate(roots):
        c=[(a-u)*d+(b-u)*e for d,e in zip(c+[0],[0]+c)]
    return [Q(t,comb(len(roots),j)) for j,t in enumerate(c)]
def lagrange(nodes,a,b):
    z=[]
    for k,x in enumerate(nodes):
        rem=nodes[:k]+nodes[k+1:]
        den=1
        for v in rem:den*=x-v
        z.append([t/den for t in polynomial(a,b,rem)])
    return list(zip(*z))
@lru_cache(None)
def transform(n):
    nodes=NODES[n]
    assert len(nodes)==n+1 and nodes[0]==0 and nodes[-1]==128
    T=lagrange(nodes,0,128)
    norm=max(sum(map(abs,row)) for row in T)
    assert norm<2**18
    leb=0;prod=0
    for a,b in zip(nodes,nodes[1:]):
        M=lagrange(nodes,a,b)
        leb=max(leb,*(sum(map(abs,row)) for row in M))
        prod=max(prod,*(abs(t)/128**(n+1) for t in polynomial(a,b,nodes)))
    if n==18:
        assert leb<=3 and prod<=Q(2,10**11)
    elif n==12:
        assert norm<=4096 and leb<=3 and prod<Q(1,10**7)
    print('nodes',n,'norm',float(norm),'Lebesgue',float(leb),'product',float(prod),flush=True)
    return T
# Packed complex exponential seeds with dyadic denominator 2^102.
P=175
U=1<<P
def pair_exp(r,t):
    # Here |r|, |t| <= 100, real part r <= 1.
    w=r//512;u=t//512
    assert abs(w)*4<=U and abs(u)*4<=U and r<=U
    a=b=U;c=0
    for i in range(40,0,-1):
        a=U+(w*a)//(i*U)
        b,c=U-(u*c)//(i*U),(u*b)//(i*U)
    for i in range(9):
        a=a*a//U
        b,c=(b*b-c*c)//U,(2*b*c)//U
    return a,b,c
def seed(x,t):
    assert 0<=x<=592 and t==Q(4,25)
    v=x.numerator*U//x.denominator
    a,b,c=pair_exp((-v)//24,(-v*t.numerator)//t.denominator)
    p=U
    for _ in range(24):p=p*a//U
    # log(1+p)=2 atanh(p/(2+p))
    w=p*U//(2*U+p);w2=w*w//U
    z=0
    for i in range(60,-1,-1):
        z=U//(2*i+1)+w2*z//U
    L=2*w*z//U
    d,e,f=pair_exp(L//24,(L*t.numerator)//t.denominator)
    g=U*U//d
    return [v0>>(P-102) for v0 in (a,b,c,d,e,f,g)]
def ii(f,*z):
    f.write(struct.pack('<'+'i'*len(z),*z))
def wide(f,*z):
    f.write(b''.join(int(w).to_bytes(16,'little',signed=True) for w in z))
def make_tiles(n,knots=KNOTS,radial=True):
    z=NODES[n];rows=[]
    pts=[]
    for a,b in zip(knots,knots[1:]):
        pts.append([Q(a*128+v*(b-a),256) for v in z])
    for i,xs in enumerate(pts):
        for j,ys in enumerate(pts):
            a=bool(i==j==0 and radial)
            if a:
                p=[(Q(x*y,128**2),Q(x*(128-y),128**2)) for x,y in product(z,z)]
            else:
                p=list(product(xs,ys))
            rows.append((a,p))
    return rows
def write_input(path,k=5,freq=Q(4,25),n=18,knots=KNOTS,radial=True,fields=False):
    assert sys.byteorder=='little'
    coeff=coefficients(k);m=len(coeff);d=m+sum(map(imag,coeff))
    tiles=make_tiles(n,knots,radial)
    v={z for _,tile in tiles for x,y in tile for z in (x,y,x+y)}
    points={x:i for i,x in enumerate(sorted(v))}
    print('seeds',len(v),'tiles',len(tiles),'rows',len(tiles)*(n+1)**2,'dim',d,flush=True)
    with open(path,'wb') as f:
        ii(f,n,len(tiles),len(points),m,d,k,int(fields))
        for r in transform(n):wide(f,*(round((1<<81)*w) for w in r))
        im=m
        for j,a in enumerate(coeff):
            ii(f,im if imag(a) else -1,*(u for xy in a for u in xy))
            if imag(a):im+=1
            # limiting value at s=0 after dividing by s^2
            re=Q(3,2)*(1-sum(Q(x*x,24**2)-y*y*freq**2 for x,y in a))
            iy=-3*sum(Q(x*y,24)*freq for x,y in a)
            wide(f,round((1<<102)*re/3),round((1<<102)*iy/3))
        for v in points:wide(f,*seed(v,freq))
        for a,tile in tiles:
            ii(f,int(a))
            ii(f,*(points[z] for x,y in tile for z in (x,y,x+y)))
