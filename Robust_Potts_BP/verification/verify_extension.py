"""Checks for the interval 3/2 <= rho <= 8/5, Appendix H.

Requires NumPy and a compiled tree_core (see README). Optional arguments
limit the run to particular components. Running with no arguments checks
the entire extension. All decisions use exact or outward integer bounds.
"""
import argparse
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
import json
from pathlib import Path

import verify_features as feat
from verify_counts import exp_lower, Q, ceildiv, rat, ratio, check
from verify_curvature import STRIPS, verify as verify_curvature
from verify_field import validate
from verify_signal import expneg
from tree_bounds import Model, calculate, moments, floor


R0=F(3,2)
R1=F(8,5)
LIMITS={3:(-F(8,25), F(7,20)), 4:(-F(1,8), F(2,5)), 5:(F(7,200), F(39,100))}


def cert_data():
    path=Path(__file__).resolve().with_name('field_data.json')
    rows=json.loads(path.read_text(encoding='ascii'))
    if set(v['q'] for v in rows)!=set(LIMITS):
        raise ValueError('incorrect set of alphabets')
    for q,(start,end) in LIMITS.items():
        a=start
        for row in sorted((v for v in rows if v['q']==q),
                          key=lambda v:min(F(v['g']),F(v['g0']))):
            g,h=F(row['g']),F(row['g0'])
            l,L=sorted([g,h])
            if not (-F(1,q-1)<l<L<1 and l==a and 0<=h/g<1):
                raise ValueError('incorrect channel intervals',q,a,l,L)
            a=L
            X,Y,J=F(row['X']),F(row['Y']),F(row['J'])
            if not (0<X<1 and 0<Y<1 and (J==0 or max(X,Y)<J<X+Y)):
                raise ValueError('incorrect moment polygon')
            yield q,l,L,g,h,X,Y,J,row
        if a!=end:raise ValueError('incomplete channel coverage',q,a,end)


def fields():
    count=Counter(); checks=Counter()
    for q,l,L,g,h,X,Y,J,row in cert_data():
        points=[(X,F(0))]
        if J:points.extend([(X,J-X),(J-Y,Y)])
        else:points.append((X,Y))
        nums=validate(q,g,h,row['n'],row['N'],row['m'],row['c'],row['H'],row['D'],points)
        checks[q]+=nums;count[q]+=1
        if count[q]%10==0:
            print('field through',q,L,'checks',checks[q],flush=True)
    print('field intervals',dict(count),'matrix tests',dict(checks),flush=True)


@lru_cache(1024)
def root3(x):
    if not 0<=x<=1:raise ValueError('cube root')
    lo=0;hi=1<<32
    while hi>lo+1:
        m=(lo+hi)//2
        if m**3*x.denominator<=x.numerator*(1<<96):lo=m
        else:hi=m
    return F(lo,1<<32)


def geometric(q,l,L,r,R,u,U,h,H):
    # Return True iff the box is ruled out by the tilted triple.
    v0=1/(1+U);v1=1/(1+u)
    hi=(1-v0)*(1-2*v0*(1-H))
    if hi<=0:return True
    t=r*v0;T=R*v1
    a0=v0+h*(1-v0);a1=v1+H*(1-v1)
    al=min(l*a0,l*a1,L*a0,L*a1)
    a=max(l*a0,l*a1,L*a0,L*a1)
    y=F(2*q,3)-1
    if 1+y*al<=0:raise ArithmeticError("tilt range")
    c=t*t/(2*t*(1+y*a)+1+y*max(a*a,al*al)+(F(q,3)-1)*t*t)
    if q==3:
        b=max(abs(l),abs(L))
        z=root3(1-3*b*b-2*b**3)
        g=(3-2*al)/(1+z+z*z)
    else:g=q/(3*min(1-L,1+(q-1)*l))
    arg=3*g*T
    low=exp_lower(ceildiv(arg.numerator*Q,arg.denominator))
    return hi*Q<low*(1+c)**2


def extra_test(q,X,Y,J):
    def test(l,L,r,R,u,U,h,H,K):
        if geometric(q,l,L,r,R,u,U,h,H):return None
        # At a possible failure, X_actual >= K and
        # Y_actual/X_actual = (1-h_actual)/(1+u_actual).
        for _ in range(3):
            if K:u=max(u,K/(R-K))
            if u>U:return K
            t=(1-h)/(1+u)
            value=X if not t else min(X,Y/t)
            if J:value=min(value,J/(1+t))
            K=max(K,value)
        u=max(u,K/(R-K))
        if u<=U and geometric(q,l,L,r,R,u,U,h,H):return None
        return K
    return test


def fixed(q,l,L,mode,extra=None):
    feat.cover(F(1,q),F(1,q),l,L,mode,R0,R1,extension=True,extra=extra)


def report():
    print(dict(feat.stats),'largest ratio at most',feat.worst,'/ 1000000000',flush=True)


def interior(q0):
    feat.stats.clear();feat.worst=0
    for q,l,L,g,h,X,Y,J,row in cert_data():
        if q!=q0:continue
        mode=(11,4,5) if q==3 else (12,4,5)
        fixed(q,l,L,mode,extra_test(q,X,Y,J))
    print('moment tests, q =',q0,flush=True)
    report()


def outer():
    feat.stats.clear();feat.worst=0
    mode=(12,4,5)
    for q in (3,4,5):
        l,L=LIMITS[q]
        if q==4:fixed(q,-F(3,20),l,mode)
        if q==5:fixed(q,F(0),l,mode)
        fixed(q,L,F(9,20),mode)
        fixed(q,F(9,20),F(9,10),(11,4,5))
        if q==4:fixed(q,-F(1,3),-F(3,20),(11,4,5))
        if q==5:fixed(q,-F(1,4),F(0),(11,4,5))
    for q in range(6,11):
        mode=(11,4,5) if q==6 else (10,3,5)
        fixed(q,-F(1,q-1),F(0),mode)
        fixed(q,F(0),F(9,10),mode)
    fixed(11,-F(1,10),F(0),(9,0,0))
    print('remaining fixed alphabets through 11',flush=True)
    report()


def variable():
    feat.stats.clear();feat.worst=0
    a=F(1,1024);x=F(1,11)
    for l,L,b,B in [(0,F(1,8),a,x),(a,F(1,8),0,a),(F(1,8),F(3,4),0,x),
                    (F(3,4),F(9,10),0,x)]:
        feat.cover(F(b),B,F(l),L,(7,1,4),R0,R1,extension=True)
        print('reciprocal interval',b,B,'channel',l,L,flush=True)
        report()


def plurality():
    xs=[(rat(1,q),ratio(1,q)) for q in (3,4)]
    xs+=[(rat(j,200),ratio(j+1,200)) for j in range(40)]
    counts=Counter()
    for x0,x1 in xs:
        j=check(x0,x1,rat(992,1000),Q,3*Q//2,3*Q//2,ratio(55,100),extra=True)
        if not j:raise ArithmeticError('seed',x0,x1)
        counts['seed',j]+=1
        stack=[(9*Q//10,ratio(992,1000),3*Q//2,ratio(8,5))]
        while stack:
            l,L,r,R=stack.pop()
            j=check(x0,x1,l,L,r,R,extra=True)
            if j:
                counts['compact',j]+=1
                continue
            if max(L-l,R-r)<Q//100000:
                raise ArithmeticError('unresolved',x0,x1,l,L,r,R)
            if 7*(L-l)>R-r:
                m=(l+L)//2
                stack.extend([(l,m,r,R),(m,L,r,R)])
            else:
                m=(r+R)//2
                stack.extend([(l,L,r,m),(l,L,m,R)])
    for kind in ('compact','seed'):
        res={j:n for (k,j),n in counts.items() if k==kind}
        print(kind,'boxes',sum(res.values()),'max updates',max(res),flush=True)


@lru_cache(None)
def side(l,L,r):
    d=r/(l*l)
    if d*L*L<=1:return None
    m=Model(3,d,L,20,16,grouping=3)
    rows=calculate(m)[-1]
    b,a=L.denominator,L.numerator
    laws=[tuple((b-a)*sum(row)+3*a*x for x in row) for row in rows]
    ze=min(F(1),moments(laws,m.W*3*b)[-1][1])
    zn=F(expneg(floor(Q*d*(1-ze))),Q)
    return moments(rows,m.W),zn


def side_test(l,L,r,R):
    value=side(l,L,r)
    if value is None:return None
    ((v,V),(t,T),(_,Z)),zn=value
    if 0<v<=V<1:
        h=(t-V*V)/(V*(1-v));H=min(F(1),(T-v*v)/(v*(1-V)))
        if 0<=h<=H<=1:
            threshold=feat.entropy(F(1,3),l,L,h,H,r,R)
            if R*(1-v)<threshold:return 'entropy'
    for a,b,k in STRIPS:
        if a<=-L<=-l<=b and R*min(zn,Z)*k<1:
            return 'Hellinger'
    return None


def negative():
    verify_curvature(verbose=False)
    stack=[]
    low=-F(1,2)
    for a,b,k in reversed(STRIPS):
        if low!=-b:raise ArithmeticError('gap')
        stack.append((-b,-a,R0,R1))
        low=-a
    stack.append((low,LIMITS[3][0],R0,R1))
    counts=Counter()
    while stack:
        l,L,r,R=stack.pop()
        test=side_test(l,L,r,R) if L-l<F(1,50) else None
        if test:
            counts[test]+=1
            continue
        if max(L-l,R-r)<F(1,20000):
            raise ArithmeticError('unresolved',l,L,r,R)
        if 16*(L-l)>R-r:
            m=(L+l)/2
            stack.extend([(m,L,r,R),(l,m,r,R)])
        else:
            v=(R+r)/2
            stack.extend([(l,L,v,R),(l,L,r,v)])
    print('three-color negative boxes',dict(counts),flush=True)


PARTS={'plurality':plurality,'negative':negative,'outer':outer,'variable':variable,
       'moment3':lambda:interior(3),'moment4':lambda:interior(4),
       'moment5':lambda:interior(5),'fields':fields}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('parts',nargs='*',help=', '.join(PARTS))
    args=parser.parse_args()
    if not __debug__:raise SystemExit("Run with assertions enabled.")
    for name in args.parts or PARTS:
        print('Checking',name,flush=True)
        PARTS[name]()
    print('Passed requested Appendix H checks',flush=True)


if __name__=='__main__':
    main()
