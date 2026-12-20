"""An illustrative graph-only run. All input to recovery is the edited graph
and the known model parameters. Labels are used only to score the output.
"""
import numpy as np
from example_sbm import simulate, acc
from graph_only import Settings, estimate_frame
from robust_potts import robust_bp


def add_hub(n, edges, rng):
    edits = max(2, n//40)
    keep = np.ones(len(edges), dtype=bool)
    keep[rng.choice(len(edges), size=edits, replace=False)] = False
    absent = np.setdiff1d(np.arange(1,n), edges[edges[:,0] == 0,1])
    added = np.column_stack((np.zeros(edits,dtype=int), rng.choice(absent, edits, replace=False)))
    return np.vstack((edges[keep],added)), 2*edits


def run(n=2000, q=3, d=12., lam=.70, seed=885, settings=Settings()):
    rng = np.random.default_rng(seed)
    truth, graph = simulate(n, q, d, lam, rng)
    edited, edits = add_hub(n, graph, rng)
    Y, objective = estimate_frame(n, edited, q, d, lam, settings=settings, seed=seed+1,
                                  diagnostics=True)
    labels = robust_bp(n, edited, Y, d, lam, 4, seed=seed+2)
    print(f"q={q}, n={n}, d={d}, lambda={lam}, edited edges={edits}")
    print("Eigenvalues of fitted quadratic form", np.linalg.eigvalsh(objective).round(4))
    print(f"Accuracy after best permutation {acc(truth,labels,q):.4f}, chance {1/q:.4f}")


if __name__ == "__main__":
    run()
