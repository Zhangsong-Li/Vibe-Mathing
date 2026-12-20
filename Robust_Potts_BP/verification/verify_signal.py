"""Integer certificate for the positive-channel part of the signal bound.

The companion note gives the analytic tails. All nonnegative real numbers
used here are represented by integers in units of 2**(-80). No floating
point operations are used in a test or in the subdivision procedure.
Run with Python 3.10+ and no external dependencies.
"""
from collections import Counter
from math import factorial, isqrt

Q = 1 << 80


def ceildiv(n, d):
    return (n+d-1)//d


def prod(x, y):
    return (x*y)//Q


def up(x, y):
    return ceildiv(x*y, Q)


def rat(x, y):
    return (x*Q)//y


def ratio(x, y):
    return ceildiv(x*Q, y)


def sqrtlo(x):
    return isqrt(x*Q)


def sqrthi(x):
    return 1 + isqrt(x*Q)


def expneg(x):
    """Upper bound on exp(-x) at an argument rounded down."""
    m = 24
    v = ceildiv((Q << m)*Q, (Q << m)+x)
    for _ in range(m):
        v = up(v, v)
    return v


def pair_exponent(mu, b, x, u):
    """Lower bound on the two-color Poisson exponent from K_b."""
    y = up(x, u-b)
    w = sqrthi(b+y) + sqrthi(y)
    return rat(prod(mu, prod(b, b)), up(w, w))


def curvature(x0, t0, t1, u1):
    """Upper bounds on K. Here x0 and t0 are strictly positive."""
    k1 = up(u1, Q + sqrthi(ratio(t1, x0)))
    k2 = ratio(up(u1, sqrthi(u1)), 3*prod(x0, sqrtlo(3*t0)))
    k4 = ratio(Q, prod(x0, x0))
    if 4*prod(x0, t0) >= Q:
        z = ratio(2*up(u1, x0), Q+2*prod(t1, x0))
        k3 = ceildiv(up(k4, up(z, sqrthi(z))), 4)
        return min(k1, k2, k3, k4)
    return min(k1, k2, k4)


def map_bound(a, b, x0, x1):
    """K-channel loss after plurality at conservative Poisson means."""
    r = ratio(Q, x0) - Q
    pa, pb = expneg(a), expneg(b)
    err = pa
    for j in range(1, 16):
        pa = ceildiv(up(pa, a), j)
        pb = ceildiv(up(pb, b), j)
        if b >= (j+2)*Q:
            loss = Q
        else:
            factor = Q//2 + ratio((j+2)*b, (j+1)*((j+2)*Q-b))
            loss = min(Q, up(r, up(pb, factor)))
        err += up(pa, loss)
    tail = ceildiv(b**16, factorial(16) * Q**15)
    return ratio(err + min(Q, up(r, tail)), Q-x1)


def erasure_bound(z, w, x0, x1, t0, u0):
    """Upper bound on the entropy bracket for the best of k=2,...,5."""
    ratio_xt = 8*Q if not t0 else min(8*Q, ratio(x1, t0))
    extra = ratio(ratio_xt, 4*u0)
    zpow, cumulative = expneg(z), expneg(z)
    best = Q
    for k in range(2, 6):
        zpow = ceildiv(up(zpow, z), k-1)
        cumulative += zpow
        # D*x^(k-2), with D = w^k/k!
        h = ceildiv(w**k * x1**(k-2), factorial(k) * Q**(2*k-3))
        miss = up(Q-x0, up(h, x1))
        loss = up(cumulative, up(h, x1+extra))
        best = min(best, cumulative + miss + loss)
    return best


def certify(x0, x1, t0, t1, r0, r1):
    """r0 and r1 denote endpoints of rho (not the number of colors)."""
    if 8*t1 <= x0 or prod(r0, Q+t0) >= 256*Q:
        return 'analytic', 0
    t0 = max(t0, x0//8)
    x1 = min(x1, 8*t1)
    u0, u1 = Q+t0, Q+t1
    mu, mu1 = prod(r0, u0), up(r0, u1)
    full_mu = up(r1, u1)
    b = 3*Q//4 + rat(9*Q//16, 4*up(u1, u1)+3*Q//4)
    if x0 and t0:
        rk = up(r0, curvature(x0, t0, t1, u1))
        s = Q + 2*up(x1, t1)
        for _ in range(5):
            f1 = rat(prod(mu, b), s+sqrthi(up(s, s)-prod(b, b)))
            f2 = pair_exponent(mu, b, x1, u1)
            z = expneg(max(f1, f2))
            h = up(rk, z)
            if h < Q:
                return 'Hellinger', h
            new = max(b, Q-ratio(z, 2*x0))
            if new == b:
                break
            b = new
    # The variable b now bounds the parameter of a dominated K channel.
    # Only the pair exponent may be used after a plurality improvement.
    for iteration in range(3):
        w = up(mu1, u1-b)
        h = up(full_mu, erasure_bound(prod(mu, b), w, x0, x1, t0, u0))
        if h < Q:
            return 'erasure', h
        if not x0 or not t0 or iteration == 2:
            break
        a = prod(mu, b+prod(x0, u0-b))
        loss = map_bound(a, up(w, x1), x0, x1)
        c = Q+ratio(Q, 4*prod(u0, t0))
        h = up(full_mu, up(c, loss))
        if h < Q:
            return 'plurality', h
        if Q-loss <= b:
            break
        b = Q-loss
        h = up(rk, expneg(pair_exponent(mu, b, x1, u1)))
        if h < Q:
            return 'Hellinger after plurality', h
    return None


def pieces(nodes):
    return list(zip(nodes, nodes[1:]))


def verify():
    xs = pieces([0] + [Q >> j for j in range(23, 1, -1)] + [ceildiv(Q, 3)])
    ts = pieces([0] + [(Q << j) >> 4 for j in range(11)])
    rs = pieces([Q << j for j in range(2, 9)])
    stack = [(x+t+r, 0) for x in xs for t in ts for r in rs]
    counts, depth, worst = Counter(), 0, 0
    while stack:
        box, level = stack.pop()
        answer = certify(*box)
        if answer is not None:
            method, h = answer
            counts[method] += 1
            depth = max(depth, level)
            worst = max(worst, h)
            continue
        if level >= 100:
            raise ArithmeticError('unresolved box, units of 2^-80', box)
        widths = [rat(box[i+1]-box[i], box[i]+offset)
                  for i, offset in [(0, Q >> 22), (2, Q//8), (4, 0)]]
        i = 2*widths.index(max(widths))
        mid = (box[i]+box[i+1])//2
        if not box[i] < mid < box[i+1]:
            raise ArithmeticError('insufficient subdivision precision', box)
        stack.append((box[:i+1]+(mid,)+box[i+2:], level+1))
        stack.append((box[:i]+(mid,)+box[i+1:], level+1))
    print(dict(counts))
    print('certified boxes:', sum(counts.values()), 'max depth:', depth)
    print('minimum margin in units of 2^-80:', Q-worst)


if __name__ == '__main__':
    verify()
