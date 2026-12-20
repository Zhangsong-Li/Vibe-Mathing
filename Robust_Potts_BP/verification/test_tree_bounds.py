"""Independent checks for the finite-channel bounds.

Compile tree_core.cpp first for the executable tests. The reference on tiny
trees uses rational arithmetic and all relative permutations, with no
compiled code in its construction.
"""
import math
import unittest
from collections import defaultdict
from fractions import Fraction as F
from itertools import permutations
import subprocess

from tree_bounds import CORE, Model, accuracy, calculate, moments, poisson_weights


def projected(part, h, upper):
    """Exact rational common-offset rounding for a single product orbit."""
    q = len(part)
    L = sum(part)
    if not L:
        return
    cumulative = [F(h*sum(part[:i]), L) for i in range(q+1)]

    def shape(r):
        a = [math.floor(x+r) for x in cumulative]
        return tuple(sorted([z-y for y,z in zip(a, a[1:])],reverse=True))
    if not upper:
        yield shape(F(1,2)), part
        return
    cuts = sorted({F(0), F(1)} | {(-x) % 1 for x in cumulative})
    for a,b in zip(cuts,cuts[1:]):
        yield shape((a+b)/2), [int(L*(b-a))]+[0]*(q-1)


def reference(q, lam, weights, W, seed, n, upper):
    """Match the integer solver via an independent, unaccelerated algorithm."""
    def fill(m, exact=False):
        return (m,)+(0,)*(q-1) if exact else (m//q,)*q
    def add(rows, m, exact=False):
        if m:
            rows.append(fill(m, exact))
    init = list(fill(W-seed))
    init[0] += seed
    start = [tuple(init)] if not upper else [fill(W,True)]
    a,b = lam.numerator, lam.denominator
    D = math.factorial(q)*b*W
    yield start
    for _ in range(n):
        out = []
        for m, h in weights[::-1]:
            target = sum(map(sum, out))
            bins = defaultdict(lambda:[0]*q)
            for x in start:
                edge = [(b-a)*sum(x)+q*a*w for w in x]
                for y in out:
                    for u in permutations(y):
                        c = tuple(sorted([s*t for s,t in zip(edge,u)], reverse=True))
                        for idx, addend in projected(c,h,upper):
                            bins[idx] = [z+w for z,w in zip(bins[idx],addend)]
            out = []
            for key,z in bins.items():
                if upper:
                    row = tuple((sum(z)//(D*h))*i for i in key)
                else:
                    row = [sum(z)//(q*D)]*q
                    for j in range(1,q):
                        a1 = max(0, (z[j-1]-z[j])//(q*D)-1)
                        row = [v+a1*((q if k<j else 0)-j) for k,v in enumerate(row)]
                    row = tuple(row)
                if sum(row):
                    out.append(row)
            add(out, target-sum(map(sum,out)), upper)
            add(out, m)
        add(out, W-sum(map(sum,out)), upper)
        groups = defaultdict(lambda:[0]*q)
        for row in out:
            key = tuple(F(w,sum(row)) for w in row)
            groups[key] = [a1+b1 for a1,b1 in zip(groups[key],row)]
        start = [tuple(row) for row in groups.values()]
        yield start


class TreeArithmeticTests(unittest.TestCase):
    def test_hard_and_soft_moments(self):
        for q in range(3,7):
            for h in range(5):
                law = [(4-h+h*q,)+(4-h,)*(q-1)]
                v, tau, z = moments(law,4*q)
                for interval,exact in ((v,F(h,4)**2), (tau,F(h,4)**3)):
                    self.assertLessEqual(interval[0],exact)
                    self.assertGreaterEqual(interval[1],exact)
                expect = 2*math.sqrt(law[0][0]*law[0][1])/(4*q)+(q-2)*law[0][1]/(4*q)
                self.assertLessEqual(float(z[0]),expect+1.e-14)
                self.assertLessEqual(expect,float(z[1])+1.e-14)

    def test_poisson_subprobabilities(self):
        for d in (F(11,10), F(5), F(48,7), F(50), F(100)):
            q, W = 3, 3 << 35
            a = poisson_weights(q,d,W)
            self.assertTrue(W*F(99999,100000) < sum(a) <= W)
            # A separate, strict upper bound on exp(d) by its series
            # and a geometric bound on the tail from degree 500.
            w = F(1)
            total = w
            for j in range(1,501):
                w = w*d/j
                total += w
            ub = total+w*d/(501-d)
            p = F(1)/ub
            for j, x in enumerate(a):
                self.assertLessEqual(F(x,W), p)
                p = p*d/(j+1)


@unittest.skipUnless(CORE.exists(), "First compile tree_core.cpp")
class CompiledChannelTests(unittest.TestCase):
    def test_tiny_exact_products(self):
        for q, lam in ((3,F(-1,2)),(3,F(2,5)),(4,F(-1,3)),(5,F(2,3)),(6,F(1))):
            W, seed = q*32768, q*15983
            w = [(W//2,8), (W//4,7), (W//8,5)]
            n = 2 if q <= 4 else 1
            for upper in (False,True):
                data = [q,n,len(w),W,lam.numerator,lam.denominator,seed,int(upper),0]
                args = ' '.join(map(str,data))+'\n'+''.join(f'{a} {h}\n' for a,h in w)
                text = subprocess.check_output([str(CORE)],input=args,text=True)
                rows = iter(text.splitlines())
                for j, exact in enumerate(reference(q,lam,w,W,seed,n,upper)):
                    _, level, count = next(rows).split()
                    got = [tuple(map(int,next(rows).split())) for _ in range(int(count))]
                    self.assertEqual(int(level),j)
                    self.assertEqual(sorted(got),sorted(exact))
                self.assertIsNone(next(rows,None))

    def test_depth_one_coloring(self):
        # Exact leaves reveal a set of forbidden colors. At q=3 the
        # numbers of the two wrong colors are independent Poisson(d/2).
        for d in (F(41,10),F(5),F(20)):
            m = Model(3,d,-F(1,2),1,24)
            z = math.exp(-float(d)/2)
            exact = (1-z)**2+z*(1-z)+z*z/3
            up = float(accuracy(calculate(m,True)[-1],m.W))
            self.assertGreaterEqual(up+1.e-14,exact)
            self.assertLess(up-exact,.025)

    def test_noiseless(self):
        m = Model(3,F(3,2),F(1),4,12)
        s = 1.
        for j, y in enumerate(calculate(m,True)):
            exact = s+(1-s)/3
            value = float(accuracy(y,m.W))
            self.assertGreaterEqual(value+1.e-13,exact)
            self.assertLess(value-exact,.04)
            s = 1-math.exp(-1.5*s)

    def test_gap_and_curvature(self):
        from tree_bounds import sufficient
        m = Model(3,F(3),F(7,10),12,24)
        w = calculate(m)[-1]
        z = calculate(m,True)[-1]
        self.assertTrue(F(717,1000) <= accuracy(w,m.W) <= accuracy(z,m.W) <= F(743,1000))
        self.assertEqual(sufficient(m,w),"entropy")


if __name__=='__main__':
    unittest.main()
