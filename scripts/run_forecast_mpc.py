"""Model predictive control with forecasts that are available in practice.

Adds three request forecasts to the comparison of run_comparisons.py, on the
same 30 electricity blocks, window 12 and prices mu in {1, 3, 9}:
  seasonal  seasonal naive, the request one day (96 observations) earlier
  ar        seasonal autoregression per client, lags 1, 2, 96 and 672,
            fitted by least squares on the 2012 training year only
  oracle-requests  true future requests with the current capacity repeated,
            which separates request foresight from capacity foresight
The current request is observed in every version, so the first decision lies
on the current priority face. Except for the oracle, capacity is repeated
from the current observation, as in the persistence version.

Writes results/comparisons/forecast_mpc.csv (same columns as rules.csv) and
results/comparisons/forecast_accuracy.csv.
Usage: python scripts/run_forecast_mpc.py [--workers 4]
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import scipy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from abo import comparison as core  # noqa: E402

OUT = ROOT / "results" / "comparisons"
MU_GRID = (1.0, 3.0, 9.0)
WINDOW = 12
LAGS = (1, 2, 96, 672)
FORECASTS = ("seasonal", "ar", "oracle-requests")


def history():
    train = np.load(ROOT / "data/processed/electricity_train.npz")["demand"]
    test, _, _ = core.load_electricity()
    return np.vstack([train, test]), train.shape[0]


def fit_ar(train):
    """Per-client least-squares coefficients (intercept, then LAGS)."""
    m = max(LAGS)
    coef = []
    for i in range(train.shape[1]):
        y = train[m:, i]
        X = np.column_stack([np.ones(len(y))] + [train[m - k:len(train) - k, i] for k in LAGS])
        coef.append(np.linalg.lstsq(X, y, rcond=None)[0])
    return np.asarray(coef)


def forecast(kind, H, a, coef, window=WINDOW):
    """Requests for absolute rows a, ..., a+window-1; row a is observed."""
    n = H.shape[1]
    F = np.zeros((window, n))
    F[0] = H[a]
    if kind == "persistence":
        F[1:] = H[a]
    elif kind == "seasonal":
        for k in range(1, window):
            F[k] = H[a + k - 96]
    elif kind == "oracle-requests":
        F[:] = H[a:a + window]
    elif kind == "ar":
        for k in range(1, window):
            lag = []
            for L in LAGS:
                j = k - L
                lag.append(F[j] if j >= 0 else H[a + j])
            F[k] = np.maximum(coef[:, 0] + sum(coef[:, 1 + q] * lag[q] for q in range(len(LAGS))), 0.0)
    else:
        raise ValueError(kind)
    return F


def run_mpc(inst, start, offset, H, coef, kind, mu):
    D, C, tiers = inst.demand, inst.capacity, inst.tiers
    T, n = D.shape
    star = core.exact_path(inst)
    prev = star[0].copy()
    X = np.zeros((T, n))
    for t in range(T):
        a = offset + start + t
        if kind == "oracle-requests":
            Dh = D[t:min(T, t + WINDOW)]  # truncated at the block end, as the oracle version
        else:
            Dh = forecast(kind, H, a, coef)
        Ch = np.full(len(Dh), C[t])
        Y, _, _ = core.solve_horizon(Dh, Ch, tiers, prev, mu, tol=1e-8, max_iter=4000)
        X[t] = Y[0]
        prev = X[t]
    return X


def _job(args):
    j, kind, mu = args
    H, offset = history()
    coef = fit_ar(H[:offset])
    inst = core.electricity_blocks()[j]
    start = core.block_starts(H.shape[0] - offset)[j]
    assert np.array_equal(H[offset + start:offset + start + core.BLOCK], inst.demand)
    x0 = core.exact_path(core.Instance(inst.demand[:1], inst.capacity[:1], inst.tiers, inst.scale))[0]
    t0 = time.perf_counter()
    X = run_mpc(inst, start, offset, H, coef, kind, mu)
    el = time.perf_counter() - t0
    m = core.metrics(X, inst)
    prev = np.vstack([x0[None, :], X[:-1]])
    m["V2"] = ((X - prev) ** 2).sum() / (X.shape[0] * inst.scale)
    par = {"mu": mu, "window": WINDOW, "forecast": kind}
    row = {"block": j, "rule": "mpc",
           "config": "mpc[" + ",".join(f"{k}={v}" for k, v in par.items()) + "]",
           "param": json.dumps(par, sort_keys=True), "seconds": el, **m}
    for nu in MU_GRID:
        row[f"phi_{nu:g}"] = core.horizon_cost(X, inst.demand, x0, nu)
    return row


def accuracy():
    """Mean absolute request error per client and observation, by forecast and lead."""
    H, offset = history()
    coef = fit_ar(H[:offset])
    rows = []
    for kind in ("persistence", "seasonal", "ar"):
        err = np.zeros(WINDOW - 1)
        count = 0
        for j, start in enumerate(core.block_starts(H.shape[0] - offset)):
            for t in range(core.BLOCK - WINDOW + 1):
                a = offset + start + t
                F = forecast(kind, H, a, coef)
                err += np.abs(F[1:] - H[a + 1:a + WINDOW]).mean(axis=1)
                count += 1
        err /= count
        rows.append({"forecast": kind, "mae_lead_1": err[0], "mae_lead_4": err[3],
                     "mae_lead_11": err[-1], "mae_mean": err.mean()})
    return rows


def write(name, rows):
    with open(OUT / name, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    meta = {"python": sys.version, "numpy": np.__version__, "scipy": scipy.__version__,
            "platform": platform.platform(), "workers": a.workers,
            "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "lags": LAGS, "window": WINDOW}
    write("forecast_accuracy.csv", accuracy())
    jobs = [(j, kind, mu) for kind in FORECASTS for mu in MU_GRID for j in range(core.N_BLOCKS)]
    with Pool(a.workers) as pool:
        rows = pool.map(_job, jobs, chunksize=1)
    write("forecast_mpc.csv", rows)
    meta["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    (OUT / "environment_forecast_mpc.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
