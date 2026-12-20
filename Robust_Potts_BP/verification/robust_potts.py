"""Postprocessing for the symmetric q-community sparse SBM, q >= 3.

Only NumPy is required. See the accompanying note for the input assumption,
the choice of depth and the accuracy guarantees. This module accepts an
estimated subspace. It does not solve the robust spectral estimation problem.

Vertices and colors use zero-based indexing. An undirected edge list of shape
(m, 2) specifies 2*m directed rows in interleaved order. For edges[j] = (u, v),
row 2*j observes v away from u, and row 2*j+1 observes u away from v.
"""
from dataclasses import dataclass
from math import comb, exp, sqrt

import numpy as np


def trim_vertex_edits(n, edges, Y=None, *, cutoff):
    """Remove disjoint stars to reduce vertex corruption to edge corruption.

    Use a simple undirected edge list without repetitions, the same as for
    robust_bp. The cutoff is a fixed positive integer. The returned triple
    is (remaining_edges, restricted_frame_or_None, removed_vertex_mask).
    Keep n unchanged. Rows retain their original interleaved order. The
    restricted frame is polar-normalized and an error is raised at rank loss.
    """
    edges = np.asarray(edges)
    if not isinstance(cutoff, (int, np.integer)) or cutoff < 1:
        raise ValueError("Choose a positive integer cutoff.")
    if (n < 1 or edges.ndim != 2 or edges.shape[1] != 2
            or not np.issubdtype(edges.dtype, np.integer)
            or np.any(edges < 0) or np.any(edges >= n)
            or np.any(edges[:, 0] == edges[:, 1])):
        raise ValueError("Supply n >= 1 and a simple integer edge list (m, 2).")
    neighbors = [[] for _ in range(n)]
    for u, v in edges:
        neighbors[u].append(v)
        neighbors[v].append(u)
    removed = np.zeros(n, dtype=bool)
    for u, row in enumerate(neighbors):
        if removed[u] or len(row) <= cutoff:
            continue
        star = [u]
        for v in row:
            if not removed[v]:
                star.append(v)
                if len(star) == cutoff + 2:
                    removed[star] = True
                    break
    keep = ~removed[edges].any(axis=1)
    if Y is None:
        return edges[keep], None, removed
    Y = np.asarray(Y, dtype=float)
    if (Y.ndim != 2 or len(Y) != 2*len(edges) or not Y.shape[1]
            or not np.allclose(Y.T @ Y, np.eye(Y.shape[1]), atol=1e-7, rtol=1e-7)):
        raise ValueError("Supply an orthonormal frame on the directed edges.")
    restricted = Y[np.repeat(keep, 2)]
    left, s, right = np.linalg.svd(restricted, full_matrices=False)
    if len(s) < Y.shape[1] or s[-1] <= 1e-12:
        raise ValueError("The restricted frame has lost numerical rank.")
    return edges[keep], left @ right, removed


def simplex(q):
    """The q unit regular-simplex vertices, returned as q rows."""
    if q < 3:
        raise ValueError("The orientation method needs q >= 3.")
    vertices = np.zeros((q, q - 1))
    for j in range(1, q):
        vertices[:j, j - 1] = 1 / sqrt(j * (j + 1))
        vertices[j, j - 1] = -j / sqrt(j * (j + 1))
    return vertices * sqrt(q / (q - 1))


def _reverse(rows):
    """Exchange the two orientations of each undirected edge."""
    return rows.reshape((-1, 2, rows.shape[-1]))[:, ::-1].reshape(rows.shape)


def estimate_parameters(n, Y):
    """Estimate (d, lam) from an edge frame in interleaved row order.

    The graph is undirected, so the number of directed rows is twice its
    number of edges. The sign comes from the edge-reversal quadratic form.
    Call robust_bp(n, edges, Y, *estimate_parameters(n, Y), depth=depth)
    for the plug-in version, using an appropriate fixed depth.
    """
    Y = np.asarray(Y, dtype=float)
    if n < 1 or Y.ndim != 2 or not len(Y) or len(Y) % 2 or Y.shape[1] < 2:
        raise ValueError("Use n >= 1 and a nonempty 2*m by q-1 frame, q >= 3.")
    r = Y.shape[1]
    if not np.allclose(Y.T @ Y, np.eye(r), atol=1e-7, rtol=1e-7):
        raise ValueError("The supplied frame must be orthonormal.")
    d = len(Y) / n
    c = float(2 * np.sum(Y[::2] * Y[1::2]) / r)
    if not c:
        raise ValueError("The edge-reversal statistic has no sign.")
    root = (abs(c) + sqrt(c*c + 4/d))/2
    lam = min(1., root) if c > 0 else max(-1/r, -root)
    if d*lam*lam <= 1:
        raise ValueError("Estimated parameters are outside the above-KS regime.")
    return d, lam


def _distinct_tensor(n, tails, h):
    """The center average in the note, before multiplication by sign(lambda)."""
    r = h.shape[1]
    k = np.bincount(tails, minlength=n).astype(float)
    weight = np.zeros(n)
    valid = k >= 3
    weight[valid] = 1 / (k[valid] * (k[valid] - 1) * (k[valid] - 2))
    sums = np.zeros((n, r))
    pairs = np.zeros((n, r, r))
    np.add.at(sums, tails, h)
    for j in range(r):
        np.add.at(pairs[:, j, :], tails, h[:, j, None] * h)
    full = np.einsum("u,ui,uj,uk->ijk", weight, sums, sums, sums)
    repeated = np.einsum("u,uij,uk->ijk", weight, pairs, sums)
    diagonal = np.einsum("e,ei,ej,ek->ijk", weight[tails], h, h, h)
    return (full - repeated - repeated.transpose(0, 2, 1)
            - repeated.transpose(2, 0, 1) + 2 * diagonal) / n


def _orientation(tensor, vertices):
    """Fit a rotation of mean_i v_i^tensor3 by orthogonal augmentation."""
    q, r = vertices.shape
    augmented = np.zeros((q, q, q))
    augmented[:-1, :-1, :-1] = (r / q)**1.5 * tensor
    cross = np.eye(q) / q**1.5
    augmented[:, :, -1] = cross
    augmented[:, -1, :] = cross
    augmented[-1, :, :] = cross

    def directions():
        # The first group already guarantees separation in exact arithmetic.
        for t in np.linspace(-1., 1., 1 + r * comb(q, 2)):
            yield t**np.arange(q)
        # Extra fixed directions improve numerical conditioning.
        rng = np.random.default_rng(81273)
        yield from rng.normal(size=(4 * q, q))

    best_gap = -1.
    for x in directions():
        contraction = augmented @ (x / np.linalg.norm(x))
        values, columns = np.linalg.eigh((contraction + contraction.T) / 2)
        gap = np.diff(values).min()
        if gap > best_gap:
            best_gap = gap
            basis = columns * np.where(columns[-1] < 0, -1., 1.)
    left, _, right = np.linalg.svd(sqrt(r / q) * basis[:-1] @ vertices,
                                   full_matrices=False)
    return left @ right, float(best_gap)


def simplex_probabilities(a, vertices):
    """Probability rule based on distances to the q unit simplex vertices."""
    q, r = vertices.shape
    # Each tent is zero outside a ball of radius sqrt(q/r) around its vertex.
    a = np.asarray(a, dtype=float)
    if a.ndim != 2 or a.shape[1] != r:
        raise ValueError("The scores must have q-1 coordinates.")
    scores = np.clip(a, -3., 3.)
    squared_norm = np.sum(scores*scores, axis=1, keepdims=True)
    distance = squared_norm + 1 - 2*(scores @ vertices.T)
    mass = np.clip(1 - (r/q) * distance, 0., 1.)
    mass += np.maximum(0., 1 - mass.sum(axis=1, keepdims=True)) / q
    return mass / mass.sum(axis=1, keepdims=True)


def _pair_statistic(n, tails, h):
    """Per-center mean inner product of scores on distinct outgoing edges."""
    k = np.bincount(tails, minlength=n).astype(float)
    sums = np.zeros((n, h.shape[1]))
    np.add.at(sums, tails, h)
    diagonal = np.bincount(tails, weights=np.sum(h*h, axis=1), minlength=n)
    valid = k >= 2
    numerator = np.sum(sums*sums, axis=1) - diagonal
    return np.sum(numerator[valid] / (k[valid]*(k[valid]-1))) / n


@dataclass
class Calibration:
    """The estimated clipped conditional mean coefficient and the fitted frame."""
    alpha: float
    rotation: np.ndarray
    gap: float
    gamma: float
    xi: float | None


def rounding_probabilities(n, edges, Y, d, lam, *, linear=False):
    """Return one categorical law per directed row and the alignment diagnostics.

    Use a simple undirected graph, with each edge listed once. The columns
    of Y must be orthonormal, with the same row order as edges. Their
    number is q-1. Closeness to the clean projector is an assumption that
    cannot be checked from these inputs alone. The default uses the distance
    rule and pair calibration. linear=True selects the simpler weak channel.
    """
    edges = np.asarray(edges)
    Y = np.asarray(Y, dtype=float)
    if n < 1 or edges.ndim != 2 or edges.shape[1] != 2:
        raise ValueError("Use n >= 1 and an edge list of shape (m, 2).")
    if not np.issubdtype(edges.dtype, np.integer):
        raise ValueError("Vertex indices must be integers.")
    if (np.any(edges < 0) or np.any(edges >= n)
            or np.any(edges[:, 0] == edges[:, 1])):
        raise ValueError("Invalid vertex index or self-loop.")
    if Y.ndim != 2 or len(Y) != 2 * len(edges) or not np.isfinite(Y).all():
        raise ValueError("Y must have 2*m finite directed rows.")
    r = Y.shape[1]
    q = r + 1
    vertices = simplex(q)
    if not np.allclose(Y.T @ Y, np.eye(r), atol=1e-7, rtol=1e-7):
        raise ValueError("Supply an orthonormal frame, for example after QR.")
    rho = d * lam**2
    if not (np.isfinite(rho) and -1 / r <= lam <= 1 and rho > 1):
        raise ValueError("Require -1/(q-1) <= lam <= 1 and d*lam**2 > 1.")

    S = 1 / (1 - 1 / rho)
    radius = 2 * S
    gamma = 1 / S
    scores = sqrt(d * n * S / r) * Y
    lengths = np.linalg.norm(scores, axis=1)
    h = scores * (radius / np.maximum(radius, lengths))[:, None]
    tails = edges.reshape(-1)
    tensor = np.sign(lam) * _distinct_tensor(n, tails, h)
    p3 = 1 - exp(-d) * (1 + d + d * d / 2)
    reference_norm = sqrt(q - 2) / r
    coefficient = p3 * abs(lam)**3
    raw = np.linalg.norm(tensor) / (coefficient * reference_norm)
    alpha = float(np.clip(np.cbrt(raw), 0.5, 1.5))
    rotation, gap = _orientation(tensor / (coefficient * alpha**3), vertices)
    if linear:
        gamma = gamma / (8 * r)
        laws = (1 + (r * gamma / alpha) * (h @ rotation @ vertices.T)) / q
        xi = None
    else:
        initial = simplex_probabilities((scores @ rotation) / S, vertices)
        pair = _pair_statistic(n, tails, initial @ vertices)
        p2 = 1 - exp(-d)*(1+d)
        xi = sqrt(float(np.clip(pair / (p2 * lam**2), gamma**2, 1.)))
        # Mix the fitted channel with a uniform report to get strength gamma.
        laws = (gamma / xi) * initial + (1 - gamma / xi) / q
    laws /= laws.sum(axis=1, keepdims=True)
    return laws, Calibration(alpha, rotation, gap, gamma, xi)


def _log_kernel(log_m, lam):
    """Log of (1-lam) + q*lam*m, including the two channel endpoints."""
    q = log_m.shape[1]
    if lam == 1:
        return log_m + np.log(q)
    if lam > 0:
        return np.logaddexp(np.log1p(-lam), np.log(q * lam) + log_m)
    if lam == 0:
        return np.zeros_like(log_m)
    # Negative lam. Write each factor as 1+(q-1)*lam - q*lam*sum_other m.
    # Prefix and suffix log sums avoid cancellation at the coloring endpoint.
    other = np.full_like(log_m, -np.inf)
    other[:, 1:] = np.logaddexp.accumulate(log_m[:, :-1], axis=1)
    suffix = np.logaddexp.accumulate(log_m[:, :0:-1], axis=1)[:, ::-1]
    other[:, :-1] = np.logaddexp(other[:, :-1], suffix)
    shifted = np.log(-q * lam) + other
    constant = 1 + (q - 1) * lam
    return shifted if constant <= 0 else np.logaddexp(np.log(constant), shifted)


def bp_log_scores(n, edges, tau, q, lam, gamma, depth):
    """Root log likelihoods, up to row constants, from fixed rounded colors.

    Depth includes the final readout. Input tau has the same directed
    orientation as the rows of Y. All initial messages are strictly positive.
    """
    if not (isinstance(depth, (int, np.integer)) and depth >= 1):
        raise ValueError("depth must be a positive integer.")
    if not (q >= 3 and -1 / (q - 1) <= lam <= 1 and 0 < gamma < 1):
        raise ValueError("Invalid Potts channel or initialization.")
    tau = np.asarray(tau)
    tails = np.asarray(edges).reshape(-1)
    if (tau.shape != tails.shape or not np.issubdtype(tau.dtype, np.integer)
            or np.any(tau < 0) or np.any(tau >= q)):
        raise ValueError("Supply one zero-based rounded color per directed row.")

    initial = np.full((len(tails), q), (1 - gamma) / q)
    initial[np.arange(len(tau)), tau] += gamma
    log_m = _reverse(np.log(initial))  # m[v -> u] uses the score Y[u -> v].
    for level in range(1, depth + 1):
        incoming = _reverse(_log_kernel(log_m, lam))
        total = np.zeros((n, q))
        np.add.at(total, tails, incoming)
        if level == depth:
            return total
        log_m = total[tails] - incoming
        log_m -= np.logaddexp.reduce(log_m, axis=1, keepdims=True)


def robust_bp(n, edges, Y, d, lam, depth, *, seed=None, deterministic=False,
              diagnostics=False, linear=False):
    """Run the robust postprocessing step and return zero-based labels.

    Pass a fresh seed or a NumPy Generator for independent randomness.
    deterministic=True uses each head vertex index as a common threshold
    for that vertex and selects the least maximizing color. This option
    assumes the clean SBM is exchangeable under vertex permutations.
    linear=True uses a weaker channel with no pair calibration.
    diagnostics=True also returns a Calibration. The function expects
    a supplied Y. It has no access to the unedited graph or true labels.
    """
    laws, fit = rounding_probabilities(n, edges, Y, d, lam, linear=linear)
    labels = _decode_laws(n, edges, laws, lam, fit.gamma, depth, seed, deterministic)
    return (labels, fit) if diagnostics else labels


def _decode_laws(n, edges, laws, lam, theta, depth, seed, deterministic):
    """Round directed-edge probabilities, then reverse and propagate."""
    if deterministic:
        heads = np.asarray(edges)[:, ::-1].reshape(-1)
        uniform = (heads[:, None] + .5) / n
    else:
        rng = np.random.default_rng(seed)
        uniform = rng.random((len(laws), 1))
    q = laws.shape[1]
    cuts = np.cumsum(laws[:, :-1], axis=1)
    tau = (uniform >= cuts).sum(axis=1)
    scores = bp_log_scores(n, edges, tau, q, lam, theta, depth)
    if deterministic:
        labels = scores.argmax(axis=1)
    else:
        maximizers = scores == scores.max(axis=1, keepdims=True)
        labels = np.where(maximizers, rng.random(scores.shape), -1.).argmax(axis=1)
    return labels


def direct_rounding(n, edges, Y, d, lam, *, seed=None):
    """One-shot estimate, with the moment lower bound from Section 5.

    Align the frame and round one simplex score per vertex without BP.
    """
    _, fit = rounding_probabilities(n, edges, Y, d, lam, linear=True)
    q = Y.shape[1]+1
    S = 1/(1-1/(d*lam*lam))
    scale = sqrt(d*n*S/(q-1)) / (d*lam*S)
    aggregate = np.zeros((n, q-1))
    np.add.at(aggregate, np.asarray(edges).reshape(-1), scale*(Y@fit.rotation))
    labels = simplex_probabilities(aggregate, simplex(q))
    draws = np.random.default_rng(seed).random((n, 1))
    return (draws >= np.cumsum(labels[:, :-1], axis=1)).sum(axis=1)
