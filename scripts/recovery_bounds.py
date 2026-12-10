"""Data-only bounds on the return to hard feasibility and to full tier service.

For constant data after a shock, with single capacity C, tiers I_1..I_K, ramps
r_i > 0 and initial allocation p0, Proposition 7 gives hard feasibility within
N = max(N_C, N_d). Unrestricted tier service then returns within
  N_F = N + max_k ceil([B_k - sum_{i in I_<=k} [p0_i - N r_i]_+]_+ / r_min),
with B_k = min(sum_{i in I_<=k} d_i, C), for every gain.

Writes results/extensions/priority_recovery_bound.csv for the fixed shock of
run_extensions.py and results/extensions/priority_recovery_random.csv for a
randomized check of both bounds against the closed loop.
"""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import math

import numpy as np
import pandas as pd

from abo.allocation import priority_project
from abo.extensions import reachable_feedback

OUT = ROOT / "results/extensions"
SEED = 20261210


def hard_bound(p0, d, C, r):
    nc = 0
    while np.maximum(p0 - nc * r, 0).sum() > C + 1e-12:
        nc += 1
    nd = int(np.max(np.ceil(np.maximum(p0 - d, 0) / r - 1e-12))) if len(d) else 0
    return max(nc, max(nd, 0))


def priority_bound(p0, d, C, groups, r):
    N = hard_bound(p0, d, C, r)
    rmin = float(r.min())
    floor = np.maximum(p0 - N * r, 0)
    extra = 0
    prefix = np.zeros(len(d), dtype=bool)
    for g in groups:
        prefix[g] = True
        gap = max(0.0, min(d[prefix].sum(), C) - floor[prefix].sum())
        extra = max(extra, math.ceil(gap / rmin - 1e-12))
    return N, N + extra


def closed_loop(p0, d, C, groups, r, alpha, horizon):
    target = priority_project(d, d, C, groups)
    prev = p0.copy()
    first_hard = first_full = None
    for t in range(1, horizon + 1):
        s = reachable_feedback(prev, d, C, groups, r, alpha)
        x = s.allocation
        hard = max(s.capacity_violation, s.demand_violation) <= 1e-9
        full = hard and max(abs(x[g].sum() - target[g].sum()) for g in groups) <= 1e-8
        if hard and first_hard is None:
            first_hard = t
        if full and first_full is None:
            first_full = t
        if first_hard is not None and not hard:
            raise AssertionError("hard feasibility lost under constant data")
        prev = x
    return first_hard, first_full


def fixed_shock():
    groups = [np.arange(8), np.arange(8, 32)]
    d = np.ones(32)
    p0 = priority_project(d, d, 24.0, groups)
    obs = pd.read_csv(OUT / "static_recovery.csv")
    rows = []
    for ramp in (0.1, 0.5, 2.0):
        r = np.full(32, ramp)
        N, NF = priority_bound(p0, d, 12.0, groups, r)
        for alpha in (0.25, 1.0):
            o = obs[(obs.ramp == ramp) & (obs.alpha == alpha)].iloc[0]
            rows.append(dict(ramp=ramp, alpha=alpha, hard_bound=N, priority_bound=NF,
                             hard_observed=int(o.hard_recovery_updates),
                             priority_observed=int(o.priority_recovery_updates)))
    return pd.DataFrame(rows)


def random_check(trials=2000):
    rng = np.random.default_rng(SEED)
    rows = []
    for k in range(trials):
        n = int(rng.integers(2, 13))
        K = int(rng.integers(1, min(n, 4) + 1))
        perm = rng.permutation(n)
        cuts = np.sort(rng.choice(np.arange(1, n), K - 1, replace=False)) if K > 1 else []
        groups = [np.sort(g) for g in np.split(perm, cuts)]
        d = rng.uniform(0, 2, n) * (rng.random(n) > 0.1)
        p0 = rng.uniform(0, 3, n)
        C = float(rng.uniform(0.1, 1.2) * d.sum() + 0.05)
        r = rng.uniform(0.02, 0.6, n)
        alpha = float(rng.choice([0.1, 0.25, 0.5, 1.0]))
        N, NF = priority_bound(p0, d, C, groups, r)
        hard, full = closed_loop(p0, d, C, groups, r, alpha, NF + 5)
        rows.append(dict(trial=k, n=n, tiers=K, alpha=alpha, hard_bound=N, priority_bound=NF,
                         hard_observed=hard, priority_observed=full,
                         hard_ok=hard is not None and hard <= max(N, 1),
                         priority_ok=full is not None and full <= max(NF, 1)))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    f = fixed_shock()
    f.to_csv(OUT / "priority_recovery_bound.csv", index=False)
    print(f.to_string(index=False))
    r = random_check()
    r.to_csv(OUT / "priority_recovery_random.csv", index=False)
    print("random trials", len(r), "hard ok", bool(r.hard_ok.all()), "priority ok", bool(r.priority_ok.all()),
          "median bound/observed", float((r.priority_bound / r.priority_observed.clip(lower=1)).median()))
