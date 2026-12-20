"""Small SBM demonstration with a supplied, perturbed clean subspace.

NumPy only. The simulation uses the clean graph to build a frame for the
input to the postprocessor. That access is part of this experiment only.
The depth, finite sizes and amount of perturbation here are illustrative.
The asymptotic theorem does not give a finite-sample error bar for this demo.
"""
from itertools import permutations
import numpy as np

from robust_potts import robust_bp, estimate_parameters, direct_rounding, _reverse
from scalar_potts import reference_score, scalar_bp


def simulate(n, q, d, lam, rng):
    """Sample independent Bernoulli edges by Poisson splitting, then deduplicate."""
    labels = rng.integers(q, size=n)
    blocks = [np.flatnonzero(labels == i) for i in range(q)]
    encoded = []
    for i, a in enumerate(blocks):
        for j, b in enumerate(blocks[:i+1]):
            if not len(a) or not len(b):
                continue
            p = d / n * (1 + lam * (q * (i == j) - 1))
            if not 0 <= p < 1:
                raise ValueError("Choose a larger n for these rates.")
            # Within one block draw twice-ordered pairs, ignoring self-loops.
            intensity = -np.log1p(-p) * len(a) * len(b) / (1 + (i == j))
            count = rng.poisson(intensity)
            u, v = rng.choice(a, count), rng.choice(b, count)
            codes = np.minimum(u, v) * n + np.maximum(u, v)
            encoded.append(codes[u != v])
    keys = np.unique(np.concatenate(encoded))
    return labels, np.column_stack([keys // n, keys % n])


def clean_frame(n, edges, q, rng, rounds=45):
    """Approximate the clean invariant frame by block power iteration.

    Used only for separated, high-signal examples with lam strictly below 1.
    Always inspect the residual. This is not a robust spectral estimator.
    """
    tails = edges.reshape(-1)
    heads = edges[:, ::-1].reshape(-1)

    def multiply(B):
        rows = np.column_stack([np.bincount(tails, weights=col, minlength=n)
                                for col in B.T])
        return rows[heads] - _reverse(B)

    X, _ = np.linalg.qr(rng.normal(size=(len(tails), q)))
    for _ in range(rounds):
        X, _ = np.linalg.qr(multiply(X))
    T = X.T @ multiply(X)
    # The kernel of the left Perron vector of T is invariant under T.
    eigenvalues, left = np.linalg.eig(T.T)
    perron = left[:, np.argmax(np.abs(eigenvalues))].real
    P, _ = np.linalg.qr(perron[:, None], mode="complete")
    frame = X @ P[:, 1:]
    BX = multiply(frame)
    residual = np.linalg.norm(BX - frame @ (frame.T @ BX)) / np.linalg.norm(BX)
    return frame, residual


def corrupt(n, edges, frame, rng):
    """Make a few high-leverage deletions, add a hub and perturb the frame."""
    k = max(1, n // 800)
    leverage = np.linalg.norm(frame.reshape(len(edges), -1), axis=1)
    keep = np.ones(len(edges), dtype=bool)
    keep[np.argsort(leverage)[-k:]] = False
    away = np.setdiff1d(np.arange(1, n), edges[edges[:, 0] == 0, 1])
    added = np.column_stack([np.zeros(k, dtype=int), rng.choice(away, k, replace=False)])
    modified = np.concatenate([edges[keep], added])
    kept_rows = frame[np.repeat(keep, 2)]
    padded = np.vstack([kept_rows, np.zeros((2*k, frame.shape[1]))])
    perturbed = padded + .012 * rng.normal(size=padded.shape) / np.sqrt(len(padded))
    Y, _ = np.linalg.qr(perturbed)
    rotation, _ = np.linalg.qr(rng.normal(size=(Y.shape[1], Y.shape[1])))
    Y = Y @ rotation
    # The deleted rows of Y and the inserted rows of frame are zero.
    loss = frame.shape[1] - np.linalg.norm(padded.T @ Y)**2
    return modified, Y, 2*k, loss


def acc(x, y, q):
    counts = np.bincount(q*x+y, minlength=q*q).reshape(q, q)
    return max(sum(counts[i, j] for i, j in enumerate(pi))
               for pi in permutations(range(q))) / len(x)


def run(q, d, lam, seed, n=12000, depth=4):
    rng = np.random.default_rng(seed)
    truth, edges = simulate(n, q, d, lam, rng)
    frame, residual = clean_frame(n, edges, q, rng)
    modified, Y, edits, loss = corrupt(n, edges, frame, rng)
    print(f"q={q}   d={d}   lambda={lam}   vertices={n}   edges={len(edges)}")
    print(f"  relative invariant-space residual {residual:.3g}")
    print(f"  {edits} edge edits   squared subspace error {loss:.5f}")
    quick = direct_rounding(n, modified, Y, d, lam, seed=seed+2)
    print(f"  direct one-shot accuracy {acc(truth,quick,q):.4f}")
    estimated = estimate_parameters(n, Y)
    print(f"  fitted parameters d={estimated[0]:.3f}  lambda={estimated[1]:.4f}")
    for tag, graph, basis, args in (("clean", edges, frame, (d, lam)),
                                     ("edited", modified, Y, (d, lam)),
                                     ("plug-in", modified, Y, estimated)):
        result, diagnostics = robust_bp(n, graph, basis, *args, depth, seed=seed+2,
                                        diagnostics=True)
        print(f"  {tag:6s}   depth {depth}   accuracy {acc(truth,result,q):.4f}"
              f"   chance {1/q:.4f}   alpha {diagnostics.alpha:.3f}", flush=True)


def scalar_run(n=12000, seed=1183):
    # Only this simulation sees the clean frame before perturbing the score.
    q, d, lam = 3, 14, .74
    rng = np.random.default_rng(seed)
    truth, edges = simulate(n, q, d, lam, rng)
    frame, residual = clean_frame(n, edges, q, rng)
    ref = reference_score(n, edges, frame, d, lam)
    modified, y, edits, loss = corrupt(n, edges, ref[:, None], rng)
    print(f"scalar score   q={q}   d={d}   lambda={lam}   vertices={n}")
    print(f"  clean frame residual {residual:.3g}   edits {edits}"
          f"   squared sine error {loss:.5f}")
    result, fit = scalar_bp(n, modified, y[:,0], q, d, lam, 5,
                            clip=1.2, seed=seed+2, diagnostics=True)
    print(f"  nodes {fit.nodes.round(4)}   determinant {fit.determinant:.4g}"
          f"   theta {fit.theta:g}   accuracy {acc(truth,result,q):.4f}")


if __name__ == "__main__":
    run(3, 14, .74, seed=183)
    run(4, 18, .77, seed=857)
    run(3, 27, -.50, seed=521)
    run(3, 8, .50, seed=994, depth=3)
    scalar_run()
