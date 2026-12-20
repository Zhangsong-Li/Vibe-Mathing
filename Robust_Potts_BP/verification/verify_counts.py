"""Directed integer arithmetic for the high positive channel at 8/5 <= rho <= 4.

All endpoints are integers in units of 2**(-80). The elementary tail test
in Appendix D of the note covers lambda >= .99 after the three seed bounds.
Requires Python 3.10+ and verify_signal.py in this directory.
"""
from collections import Counter
from verify_signal import Q, prod, up, rat, ratio, ceildiv, expneg


def exp_lower(x):
    """Lower bound on exp(-x) at x >= 0 in units of Q."""
    k = 36
    y = Q-ceildiv(x, 1 << k)
    if y < 0:
        return 0
    for _ in range(k):
        y = prod(y, y)
    return y


def entropy(s, b, l, r):
    """Strict positivity of a quadratic on the nonnegative half-line."""
    # Exact arithmetic. Each of A, B and C is in units of Q**5.
    c = Q-l
    f = Q*Q-b*l
    A = b*l*(l*Q*Q-r*(Q*Q-s*b))
    B = l*(b*c+f)*Q**2-r*(f*Q*Q-s*b*b*c)
    C = c*f*Q**2
    return A > 0 and C > 0 and (B >= 0 or B*B < 4*A*C)


def announce(x0, x1, D, w, extra=False):
    """Return lower bounds on the new announcement rate and channel."""
    el, eh = prod(D, Q-w), up(D, Q-w)
    a = max(0, D-up(eh, Q-x0))
    y0, y1 = prod(el, x0), up(eh, x1)
    if y1 > 3*Q:
        return 0, 0
    f1 = min(Q, up(expneg(a), Q+a))
    f2 = min(Q, up(expneg(a), Q+a+ceildiv(up(a, a), 2)))
    c2 = min(Q, ceildiv(up(up(Q-x0, eh), y1), 2))
    c3 = min(c2, ceildiv(up(up(Q-x0, eh), up(y1, y1)), 6))
    S = prod(D, exp_lower(D))+prod(Q-f1, Q-c2)+prod(Q-f2, c2-c3)
    if extra:
        # Appendix H adds announcements with one wrong count of two,
        # no other wrong counts and a true count of at most one.
        S += prod(prod(prod(prod(Q-x1, el), y0), exp_lower(D)), (Q+a)//2)
    W = up(eh, expneg(D))+up(up(eh, y1), ceildiv(up(expneg(y0), f1), 2)+ceildiv(y1, 6))
    if W >= S:
        return 0, 0
    assert S <= Q
    return S, Q-ratio(W, S)


def check(x0, x1, lo, hi, r, R, target=None, extra=False):
    # Thin the children, weaken the incoming channel, and erase excess reports.
    d = rat(r, up(hi, hi))
    s = Q
    b = Q-ratio(Q, r)
    b += rat(prod(b, b), ratio(r, prod(lo, lo))+b)
    for j in range(1, 33):
        s, b = announce(x0, x1, prod(d, s), prod(lo, b), extra)
        if not b:
            break
        if target is not None:
            if s >= target and b >= ratio(98, 100):
                return j
        elif entropy(s, b, lo, R) and entropy(s, b, hi, R):
            return j
    return None


def verify():
    # x ranges cover every reciprocal integer from q=3 to infinity.
    xs = [(rat(1, 3), ratio(1, 3)), (rat(1, 4), ratio(1, 4))]
    xs += [(rat(j, 100), ratio(j+1, 100)) for j in range(20)]
    counts = Counter()
    for x0, x1 in xs:
        for r, target in ((8*Q//5, 60), (2*Q, 73), (5*Q//2, 83)):
            j = check(x0, x1, rat(99, 100), Q, r, r, ratio(target, 100))
            if not j:
                raise ArithmeticError(('seed', x0/Q, x1/Q, r/Q))
            counts['seed', j] += 1
        stack = [(13*Q//16, ratio(99, 100), 2*Q, 4*Q),
                 ((9*Q//10 if x1>ratio(1,10) else 7*Q//8), ratio(99, 100), 8*Q//5, 2*Q)]
        while stack:
            l, L, r, R = stack.pop()
            j = check(x0, x1, l, L, r, R)
            if j:
                counts['compact', j] += 1
                continue
            if max(L-l, R-r) < Q//100000:
                raise ArithmeticError(('unresolved', x0/Q, x1/Q, l/Q, L/Q, r/Q, R/Q))
            if 7*(L-l) > R-r:
                m = (l+L)//2
                stack.extend([(l, m, r, R), (m, L, r, R)])
            else:
                m = (r+R)//2
                stack.extend([(l, L, r, m), (l, L, m, R)])
    for kind in ('compact', 'seed'):
        res = {j: n for (k, j), n in counts.items() if k == kind}
        print(kind, 'boxes', sum(res.values()), 'max updates', max(res))


if __name__ == '__main__':
    verify()
