import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import recovery_bounds as rb  # noqa: E402
import run_feeder_tree as ft  # noqa: E402
import run_forecast_mpc as fm  # noqa: E402


def test_fixed_shock_bounds():
    groups = [np.arange(8), np.arange(8, 32)]
    d = np.ones(32)
    p0 = rb.priority_project(d, d, 24.0, groups)
    for ramp, expected in [(0.1, (4, 36)), (0.5, (1, 9)), (2.0, (1, 7))]:
        assert rb.priority_bound(p0, d, 12.0, groups, np.full(32, ramp)) == expected


def test_random_recovery_bounds_hold():
    r = rb.random_check(trials=150)
    assert r.hard_ok.all() and r.priority_ok.all()


def test_curtailment_spares_protected_tier():
    groups = [np.arange(8), np.arange(8, 32)]
    x = np.ones(32)
    cap = np.array([32.0, 10.0, 16.0])
    y = ft.repair(x, cap, groups)
    assert np.isclose(y[ft.FEEDER_A].sum(), 10.0)
    assert np.allclose(y[np.intersect1d(ft.FEEDER_A, groups[0])], 1.0)
    assert np.allclose(y[ft.FEEDER_B], 1.0)


def test_forecasts_observe_current_request():
    rng = np.random.default_rng(0)
    H = rng.uniform(0, 2, (2000, 3))
    coef = np.zeros((3, 1 + len(fm.LAGS)))
    coef[:, 3] = 1.0  # pure lag-96 model equals the seasonal naive forecast
    a = 1500
    seasonal = fm.forecast("seasonal", H, a, coef)
    ar = fm.forecast("ar", H, a, coef)
    assert np.array_equal(seasonal[0], H[a]) and np.array_equal(ar[0], H[a])
    assert np.allclose(seasonal[1:], H[a - 95:a - 96 + fm.WINDOW])
    assert np.allclose(ar, seasonal)
