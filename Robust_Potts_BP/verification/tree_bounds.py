"""Rigorous lower and upper finite-channel computations, for 3 to 6 colors.

Compile the C++17 companion with a compiler supporting unsigned __int128.
    c++ -O3 -std=c++17 tree_core.cpp -o tree_core
    python3 tree_bounds.py 3 3 7/10 --depth 8 --grid 24

The arguments are q, d and lambda, with exact rational parsing. The printed
interval contains both tree limits and the limiting superior and inferior
clean graph accuracies. The lower endpoint is attained up to arbitrary
positive slack in the robust asymptotic theorem. See the note and README.
"""
import argparse
from dataclasses import dataclass
from fractions import Fraction as F
from math import isqrt
from functools import lru_cache
from pathlib import Path
import subprocess
import sys

CORE = Path(__file__).resolve().with_name("tree_core")
SCALE = 10**12


def floor(x):
    return x.numerator // x.denominator


def show(x, up=False, digits=7):
    """Round nonnegative rational output in the requested direction."""
    b = 10**digits
    u = -floor(-b*x) if up else floor(b*x)
    return f'{u//b}.{u%b:0{digits}d}'


def poisson_weights(q, d, W):
    """Subprobability weights, rounded down to multiples of q.

    A lower bound on exp(-d) follows by downward squaring. The exact
    remainder, including the entire omitted tail, is handled by a
    perfect observation above and an erasure below.
    """
    unit = 1 << 384
    z = floor(unit*(1-d/(1 << 80)))
    if z < 0:
        raise ValueError("Degree too large for the finite calculation.")
    for _ in range(80):
        z = (z*z)//unit
    p = F(z, unit)
    a = []
    while len(a) < 1000:
        a.append(q*floor(W*p/q))
        if len(a) > d and not a[-1]:
            break
        p *= d/len(a)
    if not (0 < sum(a) <= W):
        raise ArithmeticError("Insufficient mass resolution.")
    return a


@dataclass(frozen=True)
class Model:
    q: int
    d: F
    lam: F
    depth: int
    grid: int
    bits: int = 36
    theta: F | None = None
    grouping: int = 0

    @property
    def W(self):
        return self.q << self.bits

    @property
    def gamma(self):
        return 1-1/(self.d*self.lam**2)

    def inputs(self, upper):
        q, d, lam = self.q, self.d, self.lam
        if not (q in (3, 4, 5, 6) and -F(1, q-1) <= lam <= 1
                and d*lam*lam > 1 and d <= 100):
            raise ValueError("Require q=3..6, d<=100 and a valid model above KS.")
        if not (0 <= self.depth <= 10000 and 2 <= self.grid <= 1000
                and 8 <= self.bits <= 39 and (self.grid+1)**(q-1) <= 30000000):
            raise ValueError("Invalid depth, grid or bit count.")
        W = self.W
        if lam.denominator > 10**8 or 2*q*lam.denominator*W >= 1 << 64:
            raise ValueError("Decrease --bits or use a simpler rational lambda.")
        theta = self.theta if self.theta is not None else self.gamma
        seed = q*floor(W*theta/q)
        if not (0 < seed and theta <= self.gamma):
            raise ValueError("Use an initial channel in (0,gamma] with adequate precision.")
        weights = poisson_weights(q, d, W)
        # Coarsen the grid in very low-probability Poisson tails.
        # Its size affects accuracy and cost, never the direction of a bound.
        tail = 0
        body = []
        for a in reversed(weights):
            h = max(2, round(self.grid*(tail/W)**(1/(q+1))))
            body.append((a, h))
            tail += a
        header = q, self.depth, len(weights), W, lam.numerator, lam.denominator, seed, int(upper)
        header = (*header, self.grouping)
        return ' '.join(map(str, header))+'\n'+''.join(f'{a} {h}\n' for a, h in reversed(body))


def calculate(model, upper=False):
    """Return each level as a list of sorted integer posterior mass vectors."""
    data = model.inputs(upper)
    raw = subprocess.run([str(CORE)], input=data, text=True,
                         capture_output=True, check=False)
    if raw.returncode:
        raise ArithmeticError(raw.stderr)
    it = iter(raw.stdout.splitlines())
    out = []
    for j in range(model.depth+1):
        name, step, count = next(it).split()
        if name != ('U' if upper else 'L') or int(step) != j:
            raise ArithmeticError("Unrecognized solver output.")
        rows = [tuple(map(int, next(it).split())) for _ in range(int(count))]
        if (any(len(x) != model.q or min(x) < 0 or not x[0]
                or any(a < b for a, b in zip(x, x[1:])) for x in rows)
                or sum(map(sum, rows)) != model.W):
            raise ArithmeticError("Invalid posterior law.")
        out.append(rows)
    if next(it, None) is not None:
        raise ArithmeticError("Unexpected trailing output.")
    return out


def accuracy(rows, W):
    return F(sum(x[0] for x in rows), W)


def moments(rows, W):
    """Return lower and upper enclosures of v, tau and Z."""
    q = len(rows[0])
    a = b = z = 0
    for row in rows:
        s = sum(row)
        centered = [q*x-s for x in row]
        a += SCALE*sum(x*x for x in centered)//s
        b += SCALE*sum(x**3 for x in centered)//(s*s)
        z += sum(isqrt(SCALE**2*x*y) for i, x in enumerate(row) for y in row[i+1:])
    n = len(rows)
    den = W*q*(q-1)*SCALE
    v = (F(a, den), F(a+n, den))
    t = (F(b, den*(q-2)), F(b+n, den*(q-2)))
    zz = (F(2*z, W*(q-1)*SCALE), F(2*z+n*q*(q-1), W*(q-1)*SCALE))
    return v, t, zz


@lru_cache(None)
def curvature():
    from verify_curvature import verify
    verify(verbose=False)


def sufficient(model, rows):
    """Optional strict contraction check using a dominated side experiment."""
    from verify_features import entropy, root_up
    from verify_curvature import STRIPS
    (v, V), (tau, T), (_, Z) = moments(rows, model.W)
    q, l = model.q, model.lam
    rho = model.d*l*l
    if l == 1:
        return "noiseless"
    if l < 0:
        z = F(q-1, q)
        beta = -(q-1)*l
        K = q*q*((1-beta)/4+beta*z*root_up(z))
        if q == 3 and l == -F(1,2):
            K = F(4)
        elif q == 3:
            for a,b,c in STRIPS:
                if a <= -l <= b and c < K:
                    curvature()
                    K = c
                    break
    else:
        K = (1+2*root_up(q*(1-l)/l))/l
    if rho*K*Z < 1:
        return "Hellinger"
    from verify_signal import expneg, Q
    a, b = l.numerator, l.denominator
    laws = [tuple((b-a)*sum(row)+a*q*x for x in row) for row in rows]
    zedge = min(F(1), moments(laws, model.W*q*b)[-1][1])
    znext = F(expneg(floor(Q*model.d*(1-zedge))), Q)
    if rho*K*znext < 1:
        return "one more Hellinger"
    if tau >= V**2 and 0 < v <= V < 1 and l > -F(1,q-1):
        h = (tau-V**2)/(V*(1-v))
        H = min(F(1), (T-v**2)/(v*(1-V)))
        # For small negative channels or positive channels, use the
        # entropy test at exactly these parameters. The interval formula
        # needs rho > a_0 on the negative side, true since a_0 <= 1.
        if 0 <= h <= H <= 1:
            bound = entropy(F(1,q), l, l, h, H, rho, rho)
            if rho*(1-v) < bound:
                return "entropy"
    return None


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('q', type=int)
    cli.add_argument('d', type=F)
    cli.add_argument('lam', type=F, help='rational lambda, use -- before negative fractions')
    cli.add_argument('--depth', type=int, default=8)
    cli.add_argument('--grid', type=int, default=24)
    cli.add_argument('--bits', type=int, default=36)
    cli.add_argument('--theta', type=F)
    cli.add_argument('--grouping', type=int, choices=range(4), default=0)
    cli.add_argument('--contract', action='store_true', help='try two strict sufficient conditions')
    args = vars(cli.parse_args())
    contract = args.pop('contract')
    m = Model(**args)
    if not CORE.exists():
        sys.exit("First compile tree_core.cpp as described in the README.")
    lower = calculate(m, False)
    upper = calculate(m, True)
    lo, hi = F(0), F(1)
    print(f'q={m.q}  d={m.d}  lambda={m.lam}  rho={m.d*m.lam**2}')
    print('depth     lower       upper       gap <=     orbit counts')
    best = None
    for j,(x,y) in enumerate(zip(lower, upper, strict=True)):
        if accuracy(x,m.W) > lo:
            lo = accuracy(x,m.W)
            best = j
        hi = min(hi, accuracy(y,m.W))
        if lo > hi:
            raise ArithmeticError("Inconsistent lower and upper bounds.")
        print(f'{j:5d}    {show(lo)}   {show(hi,True)}   {show(hi-lo,True)}'
              f'    {len(x):5d}  {len(y):5d}')
    print('Best lower bound at depth',best)
    if contract:
        for j in range(m.depth,0,-1):
            test = sufficient(m,lower[j])
            if test:
                print(f'Equality certified by {test} test at depth {j}.')
                break
        else:
            print('No strict test verified. The accuracy bounds still apply.')


if __name__ == "__main__":
    main()
