import numpy as np
import pytest
from quantgate import ma2_placebo_test


def _lag1_timing_sharpe(r: np.ndarray) -> float:
    sig = np.sign(r[:-1])
    pnl = sig * r[1:]
    sd = np.std(pnl, ddof=1)
    return float(np.mean(pnl) / sd) if sd > 1e-12 else 0.0


def test_ma2_placebo_does_not_reject_null():
    rng = np.random.default_rng(11)
    eps = rng.normal(0.0, 0.01, size=502)
    r_ma2 = eps[2:] + 0.35 * eps[1:-1] + 0.15 * eps[:-2]
    res = ma2_placebo_test(r_ma2, _lag1_timing_sharpe, n_boot=120, seed=11)
    assert res["p_value"] > 0.10, f"Expected non-rejection on MA(2) null, got p={res['p_value']}"


def test_ma2_placebo_detects_nonlinear_signal():
    rng = np.random.default_rng(22)
    r = rng.normal(0.0, 0.01, size=600)
    # Construct nonlinear regime predictability with near-zero linear lag-1/lag-2 ACF
    for t in range(2, len(r)):
        r[t] += 0.008 * np.sign(r[t - 1] * r[t - 2])

    def _nl_sharpe(x: np.ndarray) -> float:
        pnl = np.sign(x[:-2] * x[1:-1]) * x[2:]
        sd = np.std(pnl, ddof=1)
        return float(np.mean(pnl) / sd) if sd > 1e-12 else 0.0

    res = ma2_placebo_test(r, _nl_sharpe, n_boot=150, seed=22)
    assert res["p_value"] < 0.05, f"Expected strong detection of nonlinear signal, got p={res['p_value']}"


def test_ma2_placebo_constant_series_and_errors():
    res = ma2_placebo_test(np.ones(40), lambda x: float(np.std(x)), n_boot=25, seed=1)
    assert res["ma2_theta"] == (0.0, 0.0)
    with pytest.raises(ValueError, match="at least 20"):
        ma2_placebo_test(np.zeros(10), lambda x: 0.0)
    with pytest.raises(ValueError, match="n_boot"):
        ma2_placebo_test(np.zeros(30), lambda x: 0.0, n_boot=5)
