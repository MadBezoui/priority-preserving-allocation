"""Two-level feeder tree on the 32 electricity clients.

Same 30 blocks, capacity ratio 0.9 and root drop as the main scenario. Two
feeders of 16 clients each carry four protected and twelve ordinary clients:
  feeder A = clients 1-4 and 9-20, feeder B = clients 5-8 and 21-32 (1-indexed).
Each feeder is rated at 0.6 * rho * s, so the two ratings exceed the root rating
by 20%. Feeder A loses half its rating during zero-indexed observations 56-167,
which overlaps the root drop (112-223).

Rules, all from the exact tree allocation of the first observation:
  tree       projection onto the tree priority face F^T (Proposition 2), gains 1, 0.5, 0.25, 0.1
  root       priority face of the root capacity alone, then each overloaded feeder
             curtailed, ordinary clients first (feasible, tree-blind), gains 1 and 0.25
  budgets    tier totals of F^T but tier-wise projection with coordinate bounds only
             (ignores feeder ratings inside the tier), gains 1 and 0.25
Writes results/extensions/feeder_tree.csv and feeder_tree_epochs.csv.
"""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import argparse
import json
import platform
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
import scipy
import osqp

from abo.allocation import capped_simplex, priority_project, tier_budgets
from abo.extensions import hierarchical_face, hierarchical_project
from abo import comparison as core

OUT = ROOT / "results/extensions"
FEEDER_A = np.r_[0:4, 8:20]
FEEDER_B = np.r_[4:8, 20:32]
RATING = 0.6
OUTAGE = (56, 168)
TREE_GAINS = (1.0, 0.5, 0.25, 0.1)
OTHER_GAINS = (1.0, 0.25)
TOL = 1e-7


def capacities(inst):
    root = inst.capacity
    s = inst.scale
    cA = np.full(len(root), RATING * 0.9 * s)
    cA[OUTAGE[0]:OUTAGE[1]] *= 0.5
    cB = np.full(len(root), RATING * 0.9 * s)
    return np.column_stack([root, cA, cB])


def repair(x, cap, groups):
    """Curtail an overloaded feeder, ordinary clients first, proportionally within a tier."""
    x = x.copy()
    for f, c in zip((FEEDER_A, FEEDER_B), cap[1:]):
        over = x[f].sum() - c
        for g in reversed(groups):
            if over <= 0:
                break
            ids = np.intersect1d(f, g)
            load = x[ids].sum()
            if load > 0:
                cut = min(over, load)
                x[ids] *= 1 - cut / load
                over -= cut
    return x


def budget_project(v, d, budgets, groups):
    out = np.zeros_like(d)
    for g, b in zip(groups, budgets):
        out[g] = capped_simplex(v[g], d[g], min(b, d[g].sum()))
    return out


def block_job(j):
    inst = core.electricity_blocks()[j]
    D, groups, s = inst.demand, inst.tiers, inst.scale
    T, n = D.shape
    cap = capacities(inst)
    subsets = [np.arange(n), FEEDER_A, FEEDER_B]
    faces = [hierarchical_face(d, c, subsets, groups) for d, c in zip(D, cap)]
    tree_b = np.array([f[3] for f in faces])  # cumulative-equality right sides = tier totals
    root_b = np.array([tier_budgets(d, c[0], groups) for d, c in zip(D, cap)])
    exact0, _ = hierarchical_project(D[0], D[0], cap[0], subsets, groups, faces[0])
    configs = [("tree", a) for a in TREE_GAINS] + [("root", a) for a in OTHER_GAINS] + \
              [("budgets", a) for a in OTHER_GAINS]
    rows, epochs = [], []
    for rule, a in configs:
        prev = exact0.copy()
        X = np.zeros((T, n))
        res_max = 0.0
        t0 = time.perf_counter()
        for t in range(T):
            v = (1 - a) * prev + a * D[t]
            if rule == "tree":
                x, info = hierarchical_project(v, D[t], cap[t], subsets, groups, faces[t])
                res_max = max(res_max, info["residual"])
            elif rule == "root":
                x = repair(priority_project(v, D[t], cap[t, 0], groups), cap[t], groups)
            else:
                x = budget_project(v, D[t], tree_b[t], groups)
            X[t] = x
            prev = x
        el = time.perf_counter() - t0
        served = np.column_stack([X[:, g].sum(1) for g in groups])
        deficit = np.maximum(tree_b - served, 0)
        feeder = np.column_stack([X.sum(1) - cap[:, 0], X[:, FEEDER_A].sum(1) - cap[:, 1],
                                  X[:, FEEDER_B].sum(1) - cap[:, 2]])
        prevs = np.vstack([exact0[None, :], X[:-1]])
        rows.append(dict(block=j, rule=rule, alpha=a, seconds=el,
                         Q=float(0.5 * ((X - D) ** 2).sum() / (T * n)),
                         V=float(np.abs(X - prevs).sum() / (T * s)),
                         V2=float(((X - prevs) ** 2).sum() / (T * s)),
                         R1=float(deficit[:, 0].sum() / (T * s)),
                         R1_obs=float(np.mean(deficit[:, 0] > TOL)),
                         deficit_any_obs=float(np.mean(deficit.max(1) > TOL)),
                         unused_capacity=float(np.maximum(tree_b.sum(1) - X.sum(1), 0).sum() / (T * s)),
                         excess_max=float(max(0.0, feeder.max()) / s),
                         excess_obs=float(np.mean(feeder.max(1) > TOL)),
                         demand_excess_max=float(max(0.0, (X - D).max())),
                         qp_residual_max=res_max))
    for t in range(T):
        totals = np.array([D[t, g].sum() for g in groups])
        b = tree_b[t]
        epochs.append(dict(block=j, t=t,
                           tree_high=b[0], tree_ordinary=b[1],
                           root_high=root_b[t, 0], root_ordinary=root_b[t, 1],
                           budgets_differ=bool(np.max(np.abs(b - root_b[t])) > TOL),
                           partial_tiers=int(np.sum((b > TOL) & (b < totals - TOL)))))
    return rows, epochs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    started = time.time()
    with Pool(a.workers) as pool:
        parts = pool.map(block_job, range(core.N_BLOCKS), chunksize=1)
    pd.DataFrame([r for rs, _ in parts for r in rs]).to_csv(OUT / "feeder_tree.csv", index=False)
    pd.DataFrame([e for _, es in parts for e in es]).to_csv(OUT / "feeder_tree_epochs.csv", index=False)
    meta = {"python": sys.version, "numpy": np.__version__, "scipy": scipy.__version__,
            "osqp": osqp.__version__, "platform": platform.platform(),
            "elapsed_seconds": time.time() - started,
            "design": {"feeder_a": (FEEDER_A + 1).tolist(), "feeder_b": (FEEDER_B + 1).tolist(),
                       "rating_fraction_of_root_nominal": RATING, "outage_feeder_a": list(OUTAGE),
                       "tree_gains": TREE_GAINS, "other_gains": OTHER_GAINS}}
    (OUT / "environment_feeder_tree.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("done", meta["elapsed_seconds"])


if __name__ == "__main__":
    main()
