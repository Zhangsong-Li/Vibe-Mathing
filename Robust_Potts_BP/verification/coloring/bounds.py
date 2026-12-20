"""Rational checks of numerical constants in the interpolation estimates."""
from fractions import Fraction as Q
from math import factorial
from functools import lru_cache
from .nodes import KNOTS
from .field_nodes import CUT

@lru_cache(None)
def exp_upper(x):
    x=Q(x)
    t=abs(x)
    assert t<512
    # Range reduction, Taylor polynomial and geometric upper remainder
    y=t/512
    term=v=Q(1)
    for k in range(1,26):
        term*=y/k
        v+=term
    if x<0:
        z=1/v
    else:
        z=v+2*term*y/26
    # Round up after each squaring
    scale=1<<224
    for _ in range(9):
        z=Q(int(z*z*scale)+1,scale)
    return z
def verify():
    P=Q(2,10**11)
    def lag(m,h,r):return m*P*(h/r)**19
    b=[lag(10**7,Q(1),Q(14,5))]
    for i,j in zip(KNOTS[1:],KNOTS[2:]):
        x=Q(i,2);h=Q(j-i,2)
        r=max(Q(14,5),min(11,x-1))
        if x<Q(65,2):
            a=max(0,r-x) if r==Q(14,5) else Q(34,25)
            b.append(lag(24*exp_upper(a+Q(17,10)*r),h,r))
        else:
            b.append(12*exp_upper(-x/4)*P*(h*Q(19,10))**19/factorial(19)+400*exp_upper(-x))
    assert max(b)<Q(6,10**12)
    assert 100*exp_upper(-30)<Q(1,10**11)
    assert 4*max(b)+Q(1,10**11)+Q(10**5*16384,2**66)+Q(1,10**13)<Q(8,10**11)
    c=[lag(10**8,Q(1),Q(3))]
    for i,j in zip(CUT[1:],CUT[2:]):
        x=Q(i,4);h=Q(j-i,4)
        if x<4:
            r={1:Q(3,2),4:Q(2),8:Q(5,2),12:Q(14,5)}[i]
            # Reciprocal pairs bounded by 12 on the strip
            m=1200*exp_upper(3*max(r-x,0)+Q(17,10)*r)
        else:
            r=min(Q(12),x-1)
            m=100*exp_upper(Q(8,5)*r+Q(34,25))
        c.append(lag(m,h,r))
    assert max(c)<Q(5,10**9)
    tail=120*exp_upper(-Q(256,12))+1000*exp_upper(-256)
    assert tail<Q(7,10**8)
    assert 7*max(c)+tail+Q(10*3*10**6*512**2,2**66)+Q(1,10**12)<Q(25,10**8)
    print('Interpolation constants verified, univariate maxima at most %.5g and %.5g'%
          (float(max(b)),float(max(c))),flush=True)
if __name__=='__main__':verify()
