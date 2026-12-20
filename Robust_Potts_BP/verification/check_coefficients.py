"""Exact checks for the expansion of symmetric Potts experiments.

This standalone file uses only the Python standard library. It checks finite
Taylor coefficients. It does not test convergence or prove remainder bounds.
"""
from fractions import Fraction as F

def plus(p, q, scale=1):
    s = p.copy()
    for a, v in q.items():
        s[a] = s.get(a, 0) + scale * v
    return {a:v for a,v in s.items() if v}

def times(p, q, bounds):
    s = {}
    for a,v in p.items():
        for b,w in q.items():
            c = tuple(x+y for x,y in zip(a,b))
            if all(i<=m for i,m in zip(c,bounds)):
                s[c] = s.get(c, 0) + v*w
    return {a:v for a,v in s.items() if v}

def mean(ps,n):
    p = {}
    for a in ps: p = plus(p, a, F(1,n))
    return p

def expand(xs,bounds, all_tests=True):
    # Likelihoods at each color i are products of 1+t_j x_{j,i}.
    k, q = len(xs),len(xs[0])
    one = {(0,)*k:F(1)}
    prod = lambda p,r:times(p,r,bounds)
    w = []
    for i in range(q):
        poly = one
        for j in range(k):
            u = tuple(int(h==j) for h in range(k))
            poly = prod(poly, plus(one,{u:xs[j][i]}))
        w.append(poly)
    z = mean(w,q)
    h = plus(one,z,-1)
    inv,term=one,one
    for _ in range(sum(bounds)//2):
        term=prod(term,h)
        inv=plus(inv,term)
    assert prod(inv,z)==one
    post = [plus(prod(inv,p),one,-1) for p in w]
    a = mean([prod(p,p) for p in post],q)
    A = prod(z,a)
    if not all_tests: return (A,)
    c = mean([prod(prod(p,p),p) for p in post],q)
    return A,prod(z,c),prod(z,prod(a,a))

def simplex(q,i):
    return tuple(q*int(i==j)-1 for j in range(q))

def verify(q):
    r=q-1
    # By symmetry a centered regular-simplex vector is fixed in the first
    # slot. In other slots we average over independent uniform colors.
    x = simplex(q,0)
    a = F(sum(t**2 for t in x),q)
    c = F(sum(t**3 for t in x),q)
    b = a*a
    laws = [simplex(q,i) for i in range(q)]
    pairs = [expand((x,y),(4,4)) for y in laws]
    A,C,B = [mean(polys,q) for polys in zip(*pairs)]
    assert A[(2,0)] == a == A[(0,2)]
    assert A.get((2,2),0) == F(q-4,r)*a**2
    assert A[(3,2)] == A[(2,3)] == -2*c*a/r
    assert A[(4,2)] == A[(2,4)] == b*a/r
    assert C[(2,2)] == 6*F(q-2,r)*a**2
    assert B[(2,2)] == 2*F(q+1,r)*a**2
    # For three vectors only the equality pattern of the sampled colors
    # matters. Group equal triples, exactly two equal, and all distinct.
    A3 = F(0)
    for i,j,weight in [(0,0,1),(0,1,3*r),(1,2,r*(r-1))]:
        P, = expand((x,laws[i],laws[j]),(2,2,2),False)
        A3 += F(weight,q*q)*P.get((2,2,2),0)
    assert A3/a**3 == F(q*q-18*q+42,r*r)
    print(f"q={q:2d}   pair coefficient = {A.get((2,2),F(0))/a**2!s:>6}"
          f"   triple coefficient = {A3/a**3!s:>7}   all checks passed")

if __name__ == "__main__":
    if not __debug__: raise RuntimeError("Run with assertions enabled.")
    for q in (3,4,5,6,7,8,9,10,20): verify(q)
