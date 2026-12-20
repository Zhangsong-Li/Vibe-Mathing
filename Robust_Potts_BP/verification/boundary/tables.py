"""Exact constants for the scalar tests at the four-state coloring channel."""
from fractions import Fraction as Q
from math import factorial,comb
from pathlib import Path
from functools import cache
import struct
from coloring import nodes,bounds

DEG=18
START=106
N=DEG+1
U=1<<START
KNOTS=[Q(z,8) for z in
    [0,4,15,27,41,60,85,122,166,218,279,350,430,522,632,767,940,1024]]
P=Q(16,10**12)
exp=bounds.exp_upper
def check(knots=KNOTS,verbose=False):
    out=[]
    for a,b in zip(knots,knots[1:]):
        h=b-a
        def near(r):
            return P*(h/r)**N*exp(max(r-a,0)+Q(7,5)*r)
        def pure():
            return P*h**N*max(Q(4,5)**N*exp(-a/4),Q(3,2)**N*exp(-a/2))/factorial(N)
        m=near(Q(31,10))
        if a>=Q(33,8):
            r=min(a-1,25)
            u=P*(h/r)**N*exp(3+max(0,Q(3,4)*r-a/4))
            m=min(m,max(u,pure()),pure()+48*exp(-a))
        out.append(m)
        if verbose:print(float(a),float(b),float(m))
    return max(out)
@cache
def trans():return nodes.transform(DEG)
def points():
    return [[a+(b-a)*i/128 for i in nodes.NODES[DEG]] for a,b in zip(KNOTS,KNOTS[1:])]
def seed(x):
    # e^(-x), fourth root, cube root, cosine and sine of -7x/20.
    L=nodes.U
    def p(r):return r.numerator*L//r.denominator
    def reduce(z):return z>>(nodes.P-START)
    a,b,c=nodes.pair_exp(p(-x/4),p(-7*x/20))
    d=nodes.pair_exp(p(-x/3),0)[0]
    s=a*a//L
    return tuple(map(reduce,(s*s//L,a,d,b,c)))
def write(file):
    p=points()
    with open(file,'wb') as f:
        nodes.ii(f,len(p))
        for row in trans():nodes.wide(f,*(round(U*x) for x in row))
        for row in p:
            for x in row:nodes.wide(f,*seed(x))
if __name__=='__main__':
    print(float(check(verbose=True)))
    write('minus/stencil.bin')
