"""Check the endpoint inequalities in Sections 6, 7 and 9 of Robust_Potts_BP.

Run with python3 verify_article_constants.py. Everything below, including
comparisons with exponentials and square roots, uses integer arithmetic
or fractions. The reductions to endpoints and monotonicity arguments
are in the article. This file is independent of the larger certificates.
"""
from fractions import Fraction as F


def check(label, condition):
    if not condition:
        raise ArithmeticError(label)
    print("PASS", label)


def exp_lower(x, n=16):
    """Degree-n Taylor lower bound on exp(x) for x >= 0."""
    if x < 0:
        raise ValueError("negative argument")
    ans = term = F(1)
    for k in range(1, n + 1):
        term *= x / k
        ans += term
    return ans


def moments():
    for q, k, c in [(5, 32, F(37, 20)), (28, 8, F(159, 100))]:
        x, z = F(1, q - 2), c / k
        da = c - 1 - 2*x - (2+4*x*(1-x))*z - 2*(1+x**3)*z**2
        db = 2 - c - (2+4*x**2)*z - 2*x*(1+x)*z**2
        b = 1 - F(1, q-1) - z
        check(f"q >= {q}, k = {k}, D_a(0), D_b(0) > 1/200",
              min(da, db) > F(1, 200))
        check(f"q >= {q}, b > 0.55 and h_* < 0.16",
              b > F(".55") and (1 + F(1, q-1))/k < F(".16"))
        # Drop the positive (4c-3)a and h(4c-1) in the first increment.
        check(f"q >= {q}, both increments positive",
              4*c-2-4*c*x**3-F(".16")*2*c**2*(1+x**3) > 0
              and b > 4*x**2)
    check("unscaled slack > h^2/300", 200*F("1.16")**2 < 300)


def curvature():
    check("negative, q = 3", 45*(F(1, 4)+F(".30")) < exp_lower(F(10, 3)))
    check("negative, q = 4", 80**2 * F(3, 4)**3 < exp_lower(F(4))**2)
    check("positive, power improvement >= 0.11",
          5*F(4, 5)**2/(5*(5+F(4, 5))) >= F(".11"))
    for q in (3, 4):
        a = F(q+4, 6)
        check(f"j <= 4, q = {q}",
              25*F(q, 2)*a**3 < (F(".76")*exp_lower(2*a))**2)
    check("minimum of j_* >= 100", F(9, 4)*F(3, 2)**6/F(1, 2)**2 >= 100)
    B = F(4, 5)
    for s, lower in [(F(3, 2), F("1.44")), (F(9, 8), F("2.08")),
                     (F("1.02"), F("2.4"))]:
        a2 = s*s-B*B
        bound = 5*B/lower - s
        check(f"F(4/5)/(wu) > {lower} at s_0 = {s}",
              bound > 0 and bound**2 > a2)
    # At s=1.02, a=sqrt(s^2-B^2). Show 5s/[a(s+a)] > 50/11.
    r = 5*s*F(11, 50) - a2
    check("tangent coefficient gives 0.5/u", r > 0 and r*r > s*s*a2)


def maxima():
    # Each row list uses the square of the prefactor, then the exponent
    # with the minus sign removed and the logarithmic derivative.
    def first(u, j, slope):
        return ((5*j)**2*(u-1)*u**3/27, slope*u,
                1/(2*(u-1))+3/(2*u)-slope)

    def third(u):
        slope = F("2.08")
        return (5*u*(4*u-3))**2, slope*u, 1/u+4/(4*u-3)-slope

    def last(u):
        z = F(3, 2)*u**3
        return ((5*u*(1+z))**2, F("2.4")*u+1/(2*u),
                (1+4*z)/(u*(1+z))-F("2.4")+1/(2*u*u))

    rows = [(lambda u: first(u, 4, F("1.44")), "1.81", ".63"),
            (lambda u: first(u, 16, F("2.08")), "1.47", ".89"),
            (third, "1.46", ".996"), (last, "1.62", ".90")]
    step, slope, factor = F(".01"), F(".014"), F("1.0002")
    check("tangent factor", 1/(1-step*slope) < factor)
    for i, (row, left, goal) in enumerate(rows, 1):
        u = F(left)
        pref2, x, dl = row(u)
        check(f"row {i}, bracket and slope", 0 < dl < slope and row(u+step)[2] < 0)
        check(f"row {i}, supremum < 0{goal}",
              factor**2*pref2 < (F(goal)*exp_lower(x))**2)


def tails():
    for u, cap in [(F(1), F(".85")), (F(4, 3), F(".50"))]:
        m = 4*u + F(".55")/u
        a = (1+m+m*m/2)/exp_lower(m)
        check(f"u = {u}, A < 0.17 and mu A < {cap}", a < F(".17") and 5*u*a < cap)
    c, h, p = F(40, 243), F(25, 16), F(".17")
    check("small y tail", c*h**3*((1+p)/16+p/4) < F(".08"))
    check("large y tail", c*((1+p)*h+p*h*h) < F(".43"))
    check("entropy totals", max(F(".85")+F(".08"), F(".50")+F(".43")) < 1)
    check("q = 21 quadratic estimate", (17-F(4, 20))/(23+F(4, 20)) > F(".72"))
    for v in [F(".72"), F(".90")]:
        check(f"q = 21 bootstrap at {v}", (1-v)*exp_lower(21*v/4) > F(21, 2))
    check("beta = 0 endpoint", exp_lower(F("4.725")) > F(441, 4))
    check("beta = 0.6 endpoint", exp_lower(F("4.725")/F(".748")) > 441)


def four_coloring():
    # T exp(-T) and T (exp(-T) - .26 exp(-2T)) decrease here.
    # z - .26 z^2 increases for 0 <= z <= 1.
    c, end = F("2.17"), F("2.25")
    z = 1/exp_lower(c)
    check("four-coloring, 2.17 <= T <= 2.25",
          9*(z-F(".26")*z**2) < F(".998"))
    check("four-coloring, T >= 2.25",
          (9/c)*end/exp_lower(end) < F(".985"))


if __name__ == "__main__":
    moments()
    curvature()
    maxima()
    tails()
    four_coloring()
    print("All article endpoint checks passed.")
