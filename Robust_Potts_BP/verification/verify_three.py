"""Exact coefficient tests for two three-color experiment inequalities."""
from itertools import permutations
from collections import defaultdict

def add(*terms):
    out=defaultdict(int)
    for p in terms:
        for i,v in p.items():
            out[i]+=v
    return {i:v for i,v in out.items() if v}

def scale(c,p):
    return {i:c*v for i,v in p.items() if c*v}

def mul2(p,q):
    if len(p)>len(q): p,q=q,p
    out=defaultdict(int)
    for i,v in p.items():
        for j,w in q.items():
            out[i+j]+=v*w
    return {i:v for i,v in out.items() if v}

def mul(*args):
    p={0:1}
    for q in args: p=mul2(p,q)
    return p

def sq(p): return mul2(p,p)
def cb(p): return mul(p,p,p)

# A(p/S)=a/(2*S**2), H(p/S)=h/(48*S**4), G(p/S)=g/(8*S**6).
# Here A denotes the unit-simplex squared norm v of Appendix B.
def abc(p):
    P=add(*p)
    a=add(scale(3,add(*(sq(v) for v in p))),scale(-1,sq(P)))
    c=add(*(cb(add(scale(3,v),scale(-1,P))) for v in p))
    h=add(scale(8,mul(P,c)),scale(-9,sq(a)))
    g=cb(add(scale(2,sq(P)),scale(-1,a)))
    return P,a,h,g

def polys():
    # Independent sorted triples (u+v+w,v+w,w), set both w=1 by homogeneity.
    u,v,x,y=({1<<(8*i):1} for i in range(4))
    e={0:1}
    p=(add(u,v,e),add(v,e),e)
    q=(add(x,y,e),add(y,e),e)
    P,A,H,G=abc(p)
    Q,B,I,K=abc(q)
    P2,Q2=sq(P),sq(Q)
    P4,Q4=sq(P2),sq(Q2)
    # sumj / denj accumulates a/z or h/z**3 summed over permutations.
    # The six permutations are equally likely under the product law.
    sum1=sum3={}
    den1=den3=e
    for perm in permutations(q):
        n=[scale(3,mul(i,j)) for i,j in zip(p,perm)]
        z,a,h,_=abc(n)
        sum1=add(mul(z,sum1),mul(a,den1))
        sum3=add(mul(cb(z),sum3),mul(h,den3))
        den1=mul(z,den1)
        den3=mul(cb(z),den3)
    # 384 P^4 Q^4 prod(z) times the first gap.
    T=add(scale(192,mul(A,P2,Q4)), scale(192,mul(B,Q2,P4)),
          scale(-6,mul(A,P2,I)),scale(-6,mul(B,Q2,H)),
          scale(-3,mul(A,P2,B,Q2)))
    vgap=add(mul(T,den1),scale(-32,mul(sum1,P,P2,Q,Q2)))
    yield "v",vgap,10
    # 2304 P^6 Q^6 prod(z)^3 times the second gap.
    hp=mul(P2,H,K)
    hq=mul(Q2,I,G)
    hgap=add(scale(8,mul(sum3,P,P4,Q,Q4)),scale(-6,mul(add(hp,hq),den3)))
    yield "H",hgap,24

def digits(i): return tuple(i>>(8*k)&255 for k in range(4))

def main():
    if not __debug__:
        raise RuntimeError("Run without -O. All verification uses assertions.")
    # The first cleared polynomial gets one more positive factor P*Q.
    for label,poly,D in polys():
        if label=="v":
            poly=mul(poly,{1:1,256:2,0:3},{65536:1,16777216:2,0:3})
            D+=1
        for i,v in poly.items():
            x,y,w,z=digits(i)
            assert i < 256**4 and x+y<=D and w+z<=D
            assert v>0, (label,digits(i),v)
        assert len(poly)=={"v":5521,"H":100558}[label]
        print(label,"  bidegree",(D,D),"  positive coefficients",len(poly),
              "  negative coefficients 0")
    print("Both polynomial certificates passed.")

if __name__=="__main__":
    main()
