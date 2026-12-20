"""Upper bounds for the three-color Hellinger Hessian. Exact integers only.

See Appendix D. The strips are in t=-lambda, with a single bound per strip.
Running this script by itself checks the strips. The full verification also
calls verify() before using these constants.
"""
from fractions import Fraction as F
from math import isqrt

STRIPS = [(F(a,1000), F(b,1000), F(c,100)) for a,b,c in
          [(460,480,336), (480,485,338), (485,490,350), (490,497,370), (497,500,410)]]
Q = 3000 << 40


def ceildiv(a, b):
    return (a+b-1)//b


def check(t,T,s,S,v,V,K):
    if s*(Q+v) > Q**2:
        return True
    # Z12, Z13, Z23, divided by s^(3/2) and rounded up in units 1/Q^3.
    z = [isqrt(a**3)+1 for a in
         ((Q-s)*V, (Q-s)*(Q-v), ceildiv(S*V*(Q-v),Q))]
    # Lower bounds for a1/s, a2 and a3. a1/s decreases in t for s<=2/3.
    a = [T+((Q-2*T)*Q)//(3*S)]
    for w in (V,Q-v):
        p = min(Q//2, ceildiv(S*w,Q))
        a.append(min((Q*(Q+j)-3*j*p)//(3*Q) for j in (t,T)))
    val = 0
    for j,(i,k) in enumerate(((0,1),(0,2),(1,2))):
        num = (2*Q-t)**2*z[j]+(Q+T)**2*(sum(z)-z[j])
        den = 9*Q*isqrt((a[i]*a[k])**3)
        if j == 2:
            num *= isqrt((S*Q)**3)+1
            den *= Q**3
        val += ceildiv(num,den)
    return val*K.denominator < K.numerator*Q


def verify(verbose=True):
    counts=[]
    for lo,hi,K in STRIPS:
        assert (Q*lo).denominator == (Q*hi).denominator == 1
        stack=[(int(Q*lo),int(Q*hi),0,2*Q//3,Q//2,Q)]
        n=0
        while stack:
            box=stack.pop()
            if check(*box,K):
                n+=1
                continue
            t,T,s,S,v,V=box
            spans=(2*(T-t),S-s,V-v)
            j=2*spans.index(max(spans))
            if box[j+1]-box[j] < 2:
                raise ArithmeticError(('unresolved',box))
            m=(box[j]+box[j+1])//2
            stack.append(box[:j]+(m,)+box[j+1:])
            stack.append(box[:j+1]+(m,)+box[j+2:])
        counts.append(n)
    if verbose:
        print('Curvature boxes',counts,flush=True)
    return counts


if __name__=='__main__':
    verify()
