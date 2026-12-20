"""Optional scalar score and single-vector postprocessor for small q.

This companion to robust_potts.py uses the single-vector separation criterion.
The Hankel determinant test and polynomial roots are sensitive to sampling
error and roundoff, especially at large q. The full frame is preferable
whenever available. All arrays have the row conventions of robust_potts.
"""
from dataclasses import dataclass
from math import comb, exp, sqrt

import numpy as np

from robust_potts import simplex, rounding_probabilities, _decode_laws


def reference_score(n, edges, frame, d, lam):
    """Pick a clean graph-defined unit score with separated class directions.

    Given an orthonormal basis of the full clean signal subspace, use the
    tensor orientation to select a unit direction. The sign and labeling
    are arbitrary. No knowledge of the ground truth labels is used.
    """
    _, fit = rounding_probabilities(n, edges, frame, d, lam, linear=True)
    q = frame.shape[1] + 1
    values = np.arange(q) - (q-1)/2
    a = simplex(q).T @ values
    return frame @ (fit.rotation @ (a / np.linalg.norm(a)))


def choose_eigenvectors(n, edges, eigenvectors, d, lam):
    """Choose q-2 of the q-1 clean signal eigenvectors, using no labels.

    Returns the selected orthonormal frame, omitted column index, and
    estimated separations for all omissions. The clean eigenvectors must
    be real, linearly independent, and supplied in directed-edge order.
    This is a reference construction on the clean graph for Section 7.
    """
    E = np.asarray(eigenvectors)
    if (E.ndim != 2 or E.shape[1] < 2 or E.shape[0] < E.shape[1]
            or np.iscomplexobj(E) or not np.isfinite(E).all() or lam >= 1):
        raise ValueError("Use a real clean eigenbasis, q >= 3 and lambda < 1.")
    U, singular, Vt = np.linalg.svd(E, full_matrices=False)
    if singular[-1] < 1.e-9*max(1.,singular[0]):
        raise ValueError("Linearly independent signal eigenvectors are required.")
    frame = U @ Vt
    _, fit = rounding_probabilities(n, edges, frame, d, lam, linear=True)
    r = E.shape[1]
    vertices = simplex(r+1) @ fit.rotation.T
    # Avoid large matrices. The original eigenvectors have these coordinates.
    coord = frame.T @ E
    pairs = np.triu_indices(r+1,1)
    differences = vertices[pairs[0]]-vertices[pairs[1]]
    separation = np.empty(r)
    for j in range(r):
        Q = np.linalg.qr(np.delete(coord,j,axis=1))[0]
        separation[j] = np.min(np.linalg.norm(differences @ Q,axis=1))
    omit = int(np.argmax(separation))
    Y = np.linalg.qr(np.delete(E,omit,axis=1))[0]
    return Y, omit, separation


def _tail(d, j):
    """Poisson(d) upper-tail probability from j, including j."""
    if d > 700:
        if d > 10*j:
            return 1.
        raise ValueError("This routine is intended for small q.")
    term = exp(-d)
    if j < d:
        subtotal = term
        for k in range(1, j):
            term *= d/k
            subtotal += term
        return 1 - subtotal
    for k in range(1, j+1):
        term *= d/k
    total = term
    k = j
    while term > total * 1e-16:
        k += 1
        term *= d/k
        total += term
    return total


def _branch_coefficients(n, tails, h, order):
    """Return the elementary symmetric polynomials of outgoing scores."""
    coeff = np.zeros((n, order+1))
    coeff[:, 0] = 1.
    # Newton identities from power sums, simultaneously at every center.
    powers = [None]
    for k in range(1, order+1):
        s = np.bincount(tails, weights=h**k, minlength=n)
        powers.append(s)
        for j in range(1, k+1):
            coeff[:, k] += (-1)**(j-1) * powers[j] * coeff[:, k-j]
        coeff[:, k] /= k
    return coeff


def _choose(count, k):
    a = np.ones_like(count, dtype=float)
    for j in range(k):
        a *= (count-j)/(j+1)
    return a


def _node_polynomial(moments, q):
    """Convert the first q mean power sums to the monic root polynomial."""
    c = np.ones(q+1)
    for i in range(1, q+1):
        c[i] = -(q/i) * (moments[1:i+1] @ c[i-1::-1])
    return c


def _interpolation(nodes):
    """Rows are Lagrange polynomials with coefficients in increasing order."""
    return np.linalg.inv(np.vander(nodes, increasing=True)).T


def _leave_one_out(coeff, degrees, tails, h, r, probability):
    """Q_{e,k} for every incoming e, including the Poisson tail correction."""
    rev = np.arange(len(tails)) ^ 1
    count = degrees[tails]-1
    enough = count >= r
    a = np.zeros((len(tails), r+1))
    a[:, 0] = 1.
    e = np.ones(len(tails))
    for k in range(1, r+1):
        # Divide the center polynomial by 1+h*x. Exclude the edge to u.
        e = coeff[tails, k] - h*e
        a[enough, k] = e[enough] / (_choose(count[enough], k)*probability)
    return a[rev]


def _min_coefficient(c, K, probability):
    """Worst entry of the signed estimate for any list clipped to [-K,K].

    A symmetric multiaffine function on r arguments is minimized on a
    corner of the r-dimensional cube. Every longer-list estimate is an
    average of r-subset estimates. Shorter lists give the constant term.
    """
    r = len(c)-1
    minimum = c[:, 0].min()
    for j in range(r+1):
        poly = np.polynomial.polynomial.polyfromroots(
            [-K]*j+[K]*(r-j))
        # e_k = (-1)^k times the coefficient of x^(r-k).
        column = np.array([(-1)**k * poly[r-k] / comb(r, k) for k in range(r+1)])
        column[1:] /= probability
        minimum = min(minimum, (c @ column).min())
    return float(minimum)


@dataclass
class ScalarFit:
    nodes: np.ndarray
    determinant: float
    theta: float
    moments: np.ndarray


def scalar_probabilities(n, edges, y, q, d, lam, *, clip, kappa=1e-15,
                         theta=None):
    """Return rounding probabilities for an already supplied unit score.

    clip and kappa are model-dependent constants. This routine rejects an
    inconclusive finite-sample fit instead of silently returning a guess.
    theta can be fixed or selected from a dyadic grid using the fitted
    minimum over all lists. The asymptotic theorem uses fixed constants.
    """
    edges = np.asarray(edges)
    y = np.asarray(y, dtype=float)
    r = q - 1
    rho = d*lam**2
    if not (n >= 1 and q >= 3 and -1/r <= lam <= 1 and np.isfinite(rho)
            and rho > 1 and np.isfinite(clip) and clip > 0 and kappa > 0):
        raise ValueError("Invalid model parameters or clipping bounds.")
    if (edges.ndim != 2 or edges.shape[1] != 2
            or not np.issubdtype(edges.dtype, np.integer)
            or np.any(edges < 0) or np.any(edges >= n)
            or np.any(edges[:, 0] == edges[:, 1])):
        raise ValueError("Use a simple, zero-based edge list of shape (m,2).")
    if (y.shape != (2*len(edges),) or not np.isfinite(y).all()
            or not np.isclose(y @ y, 1., rtol=1e-7, atol=1e-7)):
        raise ValueError("Supply a unit scalar score of length 2*m.")
    gamma = 1 - 1/rho
    h = np.clip(sqrt(d*n/(r*gamma)) * y, -clip, clip)
    tails = edges.reshape(-1)
    degrees = np.bincount(tails, minlength=n)
    count = 2*r
    coeff = _branch_coefficients(n, tails, h, count)
    eligible = degrees >= count
    if not eligible.any():
        raise ValueError("No eligible centers for the scalar moment test.")
    moments = np.ones(count+1)
    for k in range(1, count+1):
        avg = coeff[eligible, k] / _choose(degrees[eligible], k)
        moments[k] = avg.sum() / (n * _tail(d, count))
    hankel = moments[np.add.outer(np.arange(q), np.arange(q))]
    determinant = float(np.linalg.det(hankel))
    if determinant < kappa:
        raise ValueError(f"Inconclusive separation test, determinant={determinant:g}.")
    roots = np.roots(_node_polynomial(moments, q))
    if np.max(np.abs(roots.imag)) > 1e-7:
        raise ValueError("Unresolved scalar moments. Try a full signal frame.")
    nodes = np.sort(np.clip(roots.real, -clip, clip))
    if np.min(np.diff(nodes)) <= 1e-9 * clip:
        raise ValueError("The fitted scalar nodes are too close to separate.")
    c = _interpolation(nodes)
    p = _tail(d, r)
    lower = _min_coefficient(c, clip, p)
    cap = min(gamma, .98/(1-q*min(0., lower)))
    if theta is None:
        theta = float(2.**np.floor(np.log2(cap)))
    if not (0 < theta <= cap):
        raise ValueError(f"Try a fixed positive theta at most {cap:g}.")
    Q = _leave_one_out(coeff, degrees, tails, h, r, p)
    laws = (1-theta)/q + theta * (Q @ c.T)
    if (not np.isfinite(laws).all() or laws.min() < -1e-9
            or np.max(np.abs(laws.sum(axis=1)-1)) > 1e-8):
        raise ArithmeticError("Loss of precision in the scalar fit.")
    laws = np.maximum(laws, 0.)
    laws /= laws.sum(axis=1, keepdims=True)
    return laws, ScalarFit(nodes, determinant, theta, moments)


def scalar_bp(n, edges, y, q, d, lam, depth, *, clip, kappa=1e-15, theta=None,
              seed=None, deterministic=False, diagnostics=False):
    """Fit a scalar channel, independently round it, and decode by Potts BP."""
    laws, fit = scalar_probabilities(n, edges, y, q, d, lam, clip=clip,
                                     kappa=kappa, theta=theta)
    result = _decode_laws(n, edges, laws, lam, fit.theta, depth, seed, deterministic)
    return (result, fit) if diagnostics else result
