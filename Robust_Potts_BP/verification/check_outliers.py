"""Small experiments for the repeated-outlier proposition.

The algebraic test checks the truncated path identity for a symmetric
matrix including negative weights. The optional Monte Carlo run uses
the true labels as a numerical starting frame, exclusively to study the
fluctuations of clean eigenvalues and projections. It is not a detector.
"""
import os
for key in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
from itertools import permutations
import argparse
from math import pi, sqrt
import numpy as np
from example_sbm import simulate
from robust_potts import simplex


def check_identity(n=6):
    rng = np.random.default_rng(204)
    X = np.triu(rng.uniform(-1., 1., (n,n)), 1)
    X = X+X.T
    T = rng.normal(size=(n, 3))
    for z in (1.7, -2.2, 1.6-.13j):
        w = X/z
        H = np.eye(n)+np.diag((w*w/(1-w*w)).sum(1))-w/(1-w*w)
        for K in range(1, n):
            f = T.astype(complex)
            rem = np.zeros_like(f)
            for k in range(1, K+1):
                for v in permutations(range(n), k+1):
                    j = v[0]
                    line = np.prod([w[a,b] for a,b in zip(v,v[1:])]) * T[v[-1]]
                    f[j] += line
                    for i in range(n):
                        if i in v[2:] or (k == K and i not in v):
                            e = w[i,j]
                            rem[i] -= e*line/(1-e*e)
                            rem[j] += e*e*line/(1-e*e)
            np.testing.assert_allclose(H@f, T+rem, atol=5e-13, rtol=5e-13)
    print("Truncated path identity passed.")


def sample(n, d, lam, rng, rounds):
    labels, edges = simulate(n, 3, d, lam, rng)
    psi = simplex(3)[labels]*sqrt(2)
    x = np.column_stack((np.ones(n), psi))
    y = np.vstack((x, x/[d, d*lam, d*lam]))
    src, dst = edges.reshape(-1), edges[:, ::-1].reshape(-1)
    degree = np.bincount(src, minlength=n)

    def mult(y):
        a = np.column_stack([np.bincount(src, weights=col[dst], minlength=n)
                             for col in y[:n].T])
        return np.vstack((a+(1-degree[:,None])*y[n:], y[:n]))

    for _ in range(rounds):
        y, _ = np.linalg.qr(mult(y))
    f = mult(y)
    Z = y.T@f
    residual = np.linalg.norm(f-y@Z)/np.linalg.norm(f)
    z, u = np.linalg.eig(Z)
    order = np.argsort(abs(z))[::-1]
    z, u = z[order][1:], u[:,order][:,1:]
    if np.max(abs(z.imag))>1e-7:
        raise ValueError("A non-real pair remains. Increase n or the iteration count.")
    mu = d*lam
    t = sqrt(n)*(z.real/mu-1)
    h = psi.T @ (y[n:]@u[:,0].real)
    h /= np.linalg.norm(h)
    xi = simplex(3)@h
    gap = np.min(np.diff(np.sort(xi)))
    return (t.mean(), (t[0]-t[1])/2, gap, residual)


def check_distribution(n=2500, trials=200, d=10., lam=.65, rounds=26, seed=123):
    rho = d*lam**2
    rng = np.random.default_rng(seed)
    vals = np.asarray([sample(n,d,lam,rng,rounds) for _ in range(trials)])
    avg, half, gap, residual = vals.T
    print(f"q=3, n={n}, d={d}, lambda={lam}, {trials} independent draws")
    print(f"Maximum relative subspace residual        {residual.max():.3g}")
    print("                                 sample    asymptotic")
    print(f"Variance of scaled midpoint      {avg.var():.4f}    {1/(rho-1)+lam/(rho-lam):.4f}")
    print(f"Mean squared scaled half gap     {(half**2).mean():.4f}    {1+2/(rho-1):.4f}")
    for c in (.1, .3, .6):
        print(f"P(separation <= {c:.1f})             {(gap<=c).mean():.4f}"
              f"    {6/pi*np.arcsin(c/sqrt(3)):.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--simulate', action='store_true')
    parser.add_argument('--n', type=int, default=2500)
    parser.add_argument('--trials', type=int, default=200)
    parser.add_argument('--degree', type=float, default=10.)
    parser.add_argument('--channel', type=float, default=.65)
    parser.add_argument('--rounds', type=int, default=26)
    args = parser.parse_args()
    check_identity()
    if args.simulate:
        check_distribution(args.n, args.trials, args.degree, args.channel, args.rounds)
