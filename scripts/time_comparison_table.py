"""Time every rule of the horizon-cost comparison in one run.

The cost columns of the comparison table come from rules.csv and
forecast_mpc.csv. Their computation times were measured in separate runs, so
this script reruns every configuration of those two files on the 30 blocks in
a single pool, with the jobs in a fixed shuffled order so that any drift in
machine load is shared by all rules. It checks that the horizon costs
reproduce the stored ones and writes results/comparisons/timing.csv, from
which analyze_comparisons.py takes the time column.
Usage: python scripts/time_comparison_table.py [--workers 4]
"""
from __future__ import annotations

import argparse
import json
import platform
import random
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import scipy

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_comparisons as rc  # noqa: E402
import run_forecast_mpc as fm  # noqa: E402

core = rc.core
OUT = rc.OUT


def _job(args):
    j, rule, par = args
    if rule == "mpc" and par["forecast"] in fm.FORECASTS:
        return fm._job((j, par["forecast"], par["mu"]))
    inst = core.electricity_blocks()[j]
    x0 = core.exact_path(core.Instance(inst.demand[:1], inst.capacity[:1], inst.tiers, inst.scale))[0]
    t0 = time.perf_counter()
    X = core.run_rule(inst, rule, **par)
    el = time.perf_counter() - t0
    row = {"block": j, "rule": rule, "config": rc.label(rule, par),
           "param": json.dumps(par, sort_keys=True), "seconds": el}
    for mu in rc.MU_GRID:
        row[f"phi_{mu:g}"] = core.horizon_cost(X, inst.demand, x0, mu)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    meta = {"python": sys.version, "numpy": np.__version__, "scipy": scipy.__version__,
            "platform": platform.platform(), "workers": a.workers,
            "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    cfg = list(rc.configs())
    cfg += [("mpc", {"mu": mu, "window": fm.WINDOW, "forecast": k})
            for k in fm.FORECASTS for mu in fm.MU_GRID]
    jobs = [(j, rule, par) for j in range(core.N_BLOCKS) for rule, par in cfg]
    random.Random(20261210).shuffle(jobs)
    with Pool(a.workers) as pool:
        rows = pool.map(_job, jobs, chunksize=1)
    new = pd.DataFrame(rows)[["block", "rule", "config", "param", "seconds"]
                             + [f"phi_{m:g}" for m in rc.MU_GRID]]
    old = pd.concat([pd.read_csv(OUT / "rules.csv"), pd.read_csv(OUT / "forecast_mpc.csv")],
                    ignore_index=True)
    merged = new.merge(old, on=["block", "config"], suffixes=("", "_old"))
    assert len(merged) == len(new) == len(old)
    err = max(float(np.max(np.abs(merged[f"phi_{m:g}"] - merged[f"phi_{m:g}_old"])
                           / merged[f"phi_{m:g}_old"])) for m in rc.MU_GRID)
    new.sort_values(["config", "block"]).to_csv(OUT / "timing.csv", index=False)
    meta["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    meta["max_relative_phi_difference"] = err
    (OUT / "environment_timing.json").write_text(json.dumps(meta, indent=2))
    print("max relative phi difference", err)


if __name__ == "__main__":
    main()
