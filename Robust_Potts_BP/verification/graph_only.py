"""Matrix-free numerical companion to Appendix F.

This file is separate from the linear-time postprocessor in robust_potts.py.
It works directly with an edited graph. Settings below are for experiments,
not certified finite-sample constants. The proof takes parameters in a
specified asymptotic order. Numerical behavior can be sensitive to walk
length, penalty, truncation and polynomial precision. Only NumPy is required.
"""
from dataclasses import dataclass
from math import sqrt

import numpy as np


@dataclass(frozen=True)
class Settings:
    walk: int = 1
    delta: float = .45
    trim: int = 40
    lift_cut: int = 40
    cap: float = 13.
    penalty: float = .65
    rounds: int = 12
    width: int = 8
    rate: float = 3.
    shift: float = 1.
    order: int = 100
    polynomial: str = "chebyshev"


class Form:
    """Corrected Bethe-Hessian form applied to n-by-k matrices."""

    def __init__(self, n, edges, q, d, lam, cfg):
        e = np.asarray(edges)
        if not (n >= q >= 3 and np.isfinite(d) and -1/(q-1) <= lam <= 1
                and d*lam**2 > 1 and 0 < cfg.delta < sqrt(d*lam**2)-1):
            raise ValueError("Require 0 < delta < sqrt(d*lam^2)-1 and a valid SBM.")
        if (e.ndim != 2 or e.shape[1] != 2 or not np.issubdtype(e.dtype, np.integer)
                or np.any(e < 0) or np.any(e >= n) or np.any(e[:, 0] == e[:, 1])):
            raise ValueError("Use a simple graph with vertices 0,...,n-1.")
        if min(cfg.walk, cfg.trim, cfg.lift_cut, cfg.width, cfg.rounds, cfg.order) < 1:
            raise ValueError("Walk length, cutoffs and solver sizes must be positive.")
        if cfg.penalty < 0 or cfg.rate <= 0 or cfg.cap < 1:
            raise ValueError("Invalid optimization parameters.")
        if cfg.polynomial not in ("chebyshev", "taylor") or cfg.shift <= 0:
            raise ValueError("Choose a valid polynomial and a positive shift.")
        self.n, self.q, self.d, self.lam, self.cfg = n, q, d, lam, cfg
        self.mu = d*lam
        self.t = (1+cfg.delta)/self.mu
        self.g = cfg.delta/(1-1/(d*lam**2))
        self.tails = e.reshape(-1)
        self.heads = e[:, ::-1].reshape(-1)
        self.raw_degree = np.bincount(self.tails, minlength=n)
        mask = np.maximum(self.raw_degree[self.heads],
                          self.raw_degree[self.tails]) <= cfg.trim
        self.src, self.dst = self.tails[mask], self.heads[mask]
        self.degree = np.bincount(self.src, minlength=n).astype(float)

    def adjacency(self, V):
        return np.column_stack([np.bincount(self.src, weights=x[self.dst], minlength=self.n)
                                for x in V.T])

    def paths(self, V):
        """Vertex nonbacktracking matrix A_s, before division by mu^s."""
        a = self.adjacency(V)
        if self.cfg.walk == 1:
            return a
        b = self.adjacency(a)-self.degree[:,None]*V
        for _ in range(3, self.cfg.walk+1):
            a, b = b, self.adjacency(b)-(self.degree[:,None]-1)*a
        return b

    def apply(self, V):
        t = self.t
        Y = self.paths(V) / self.mu**self.cfg.walk
        B = (Y-t*self.adjacency(Y)+t*t*(self.degree[:,None]-1)*Y)/(1-t*t)
        if 0 < self.lam < 1:
            B += (self.d*t-1)*Y.mean(axis=0, keepdims=True)
        return self.paths(B) / self.mu**self.cfg.walk

    def upper_bound(self, steps=10):
        """Upper spectral bound by an entrywise nonnegative majorant.

        The additional diagonal and projection penalties are included.
        For every positive vector x, max_i (M_abs x)_i/x_i bounds the norm.
        Use a few positive power iterations to tighten that inequality.
        """
        x = np.ones((self.n, 1))
        upper = np.inf
        for _ in range(steps):
            t = abs(self.t)
            y = self.paths(x) / abs(self.mu)**self.cfg.walk
            h = (y + t*self.adjacency(y) + t*t*(self.degree[:,None]-1)*y)/(1-t*t)
            if 0 < self.lam < 1:
                h += (self.d*t-1)*y.mean(axis=0, keepdims=True)
            w = self.paths(h) / abs(self.mu)**self.cfg.walk
            upper = min(upper, np.max(w/x))
            x = w/(w.max()+1.e-15)+1.e-8
        return 1.01*(float(upper) + self.g + self.cfg.penalty)

    def lift(self, V):
        """Map a vertex frame to interleaved directed edges, then take its polar frame."""
        if V.shape != (self.n, self.q-1+int(self.lam == 1)):
            raise ValueError("Unexpected vertex frame shape.")
        i, j = self.tails, self.heads
        Y = self.mu*(self.mu*V[j]-V[i])/(sqrt(self.d)*(self.mu**2-1))
        Y[np.maximum(self.raw_degree[i],self.raw_degree[j]) > self.cfg.lift_cut] = 0
        left, s, right = np.linalg.svd(Y, full_matrices=False)
        if len(s) != V.shape[1] or s[-1] < 1e-10:
            raise ValueError("Cutoffs or missing directions left a rank-deficient lift.")
        Y = left @ right
        if self.lam == 1:
            v = Y.sum(axis=0)
            if np.linalg.norm(v) < 1e-10:
                raise ValueError("The constant direction cannot be estimated.")
            Q = np.linalg.qr(v[:,None], mode="complete")[0]
            Y = Y @ Q[:,1:]
        return Y


def _exp_action(A, X, scale, shift, degree):
    """Apply a shifted Taylor polynomial by Horner's method.

    The scalar shift cancels upon normalization for the exact exponential.
    The parameters must keep truncation and roundoff errors small.
    """
    if scale == 0:
        return X.copy()
    Y = X
    for k in range(degree, 0, -1):
        Y = X+(scale/k)*(shift*Y-A(Y))
    return Y


def _cheb_action(A, X, scale, shift, degree, upper):
    """Interpolate exp(-scale*(A+shift*I)) on [-shift,upper].

    A scalar multiplier cancels when the factor is normalized. This
    alternative to Taylor is useful with large positive eigenvalues.
    Its lower endpoint is a numerical setting, not an a priori bound.
    """
    if scale == 0:
        return X.copy()
    mid, rad = .5*(upper-shift), .5*(upper+shift)
    angles = (np.arange(degree+1)+.5)*np.pi/(degree+1)
    values = np.exp(-scale*rad*(1.+np.cos(angles)))
    coef = (2./(degree+1))*(np.cos(np.outer(np.arange(degree+1),angles)) @ values)
    coef[0] *= .5
    # Clenshaw recursion, carrying only two arrays of the size of X.
    b1, b2 = coef[-1]*X, 0.
    for c in coef[-2:0:-1]:
        b1, b2 = c*X+2*(A(b1)-mid*b1)/rad-b2, b1
    return coef[0]*X+(A(b1)-mid*b1)/rad-b2


def _sketch(form, previous, rng):
    cfg, n = form.cfg, form.n
    diagonal = np.zeros(n)
    blocks = []
    if cfg.polynomial == "chebyshev":
        upper = form.upper_bound()
    for j in range(cfg.rounds):
        X = 2.*rng.integers(2, size=(n, cfg.width))-1.
        if j:
            penalty = diagonal/j

            def average(Y):
                return (form.apply(Y)+form.g*(previous@(previous.T@Y))
                        +penalty[:,None]*Y)

            if cfg.polynomial == "chebyshev":
                X = _cheb_action(average, X, cfg.rate*j/2, cfg.shift, cfg.order, upper)
            else:
                X = _exp_action(average, X, cfg.rate*j/2, cfg.shift, cfg.order)
        norm = np.linalg.norm(X)
        if not np.isfinite(norm) or norm <= 1e-14:
            raise ArithmeticError("Unstable numerical exponential. Adjust the settings.")
        X /= norm
        diagonal += cfg.penalty * (np.sum(X*X, axis=1) > cfg.cap/n)
        blocks.append(X)
    return np.column_stack(blocks)/sqrt(cfg.rounds)


def _extract(U, previous):
    """Find a direction in the density matrix, orthogonal to earlier ones."""
    gram = U.T@U
    norm2 = np.diag(gram)
    values = np.divide((gram**2).sum(axis=0), norm2, out=np.zeros_like(norm2),
                       where=norm2 > 0)
    j = np.argmax(values)
    y = U @ gram[:,j]
    y -= previous@(previous.T@y)
    norm = np.linalg.norm(y)
    if norm < 1e-12:
        raise ArithmeticError("No further independent direction was resolved.")
    return y/norm


def estimate_frame(n, edges, q, d, lam, *, settings=Settings(), seed=None,
                   diagnostics=False):
    """Estimate the signal frame directly from an edited graph.

    The returned frame has rows in the order used by robust_potts.robust_bp.
    This is a numerical experiment. The default finite settings are for the
    example and should be checked for convergence when parameters change.
    """
    form = Form(n, edges, q, d, lam, settings)
    rng = np.random.default_rng(seed)
    V = np.empty((n, 0))
    for _ in range(q-1+int(lam == 1)):
        factor = _sketch(form, V, rng)
        v = _extract(factor, V)
        V = np.column_stack((V,v))
    Y = form.lift(V)
    if diagnostics:
        return Y, V.T @ form.apply(V)
    return Y
