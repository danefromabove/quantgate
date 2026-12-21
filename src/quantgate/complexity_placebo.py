"""Complexity placebo & MA(2) null simulation test (inspired by Nagel 2025)."""
from __future__ import annotations

from collections.abc import Callable

import numpy as np


def _estimate_ma2_coeffs(x: np.ndarray) -> tuple[float, float, float]:
    """Fit centered stationary MA(2) via stable grid search over lag-1/lag-2 ACF."""
    xc = x - np.mean(x)
    var = float(np.var(xc))
    if var < 1e-16:
        return 0.0, 0.0, 0.0
    n = xc.size
    r1_obs = float(np.dot(xc[:-1], xc[1:]) / (n * var)) if n > 2 else 0.0
    r2_obs = float(np.dot(xc[:-2], xc[2:]) / (n * var)) if n > 3 else 0.0

    # Clip to invertibility-friendly region via fast coarse grid matching
    grid = np.linspace(-0.7, 0.7, 29)
    t1, t2 = np.meshgrid(grid, grid, indexing="ij")
    denom = 1.0 + t1 ** 2 + t2 ** 2
    r1_g = (t1 + t1 * t2) / denom
    r2_g = t2 / denom
    err = (r1_g - r1_obs) ** 2 + (r2_g - r2_obs) ** 2
    idx = np.unravel_index(int(np.argmin(err)), err.shape)
    theta1 = float(t1[idx])
    theta2 = float(t2[idx])
    sigma = float(np.sqrt(var / (1.0 + theta1 ** 2 + theta2 ** 2)))
    return theta1, theta2, sigma


def ma2_placebo_test(
    returns: np.ndarray | list[float],
    strategy_fn: Callable[[np.ndarray], float],
    n_boot: int = 200,
    seed: int = 42,
) -> dict:
    """Test whether a strategy's metric exceeds an MA(2)-matched wild-bootstrap null.

    Matches marginal variance and lag 1-2 autocorrelation while destroying
    higher-order nonlinear predictability (Nagel 2025 complexity check).
    """
    r = np.asarray(returns, dtype=float)
    if r.ndim != 1 or r.size < 20:
        raise ValueError("returns must be a 1D array with at least 20 observations.")
    if n_boot < 20:
        raise ValueError("n_boot must be >= 20.")

    obs_metric = float(strategy_fn(r))
    mean_r = float(np.mean(r))
    theta1, theta2, sigma = _estimate_ma2_coeffs(r)

    rng = np.random.default_rng(seed)
    null_metrics = np.empty(n_boot, dtype=float)
    T = r.size

    for b in range(n_boot):
        eps = rng.normal(0.0, sigma, size=T + 2)
        # Preserve mild unconditional drift? Under null of zero timing alpha, center at 0
        # unless strategy_fn measures excess over zero mean.
        sim = eps[2:] + theta1 * eps[1:-1] + theta2 * eps[:-2]
        null_metrics[b] = float(strategy_fn(sim))

    p_val = float((1 + np.sum(null_metrics >= obs_metric)) / (1 + n_boot))
    return {
        "observed_metric": obs_metric,
        "null_mean": float(np.mean(null_metrics)),
        "null_std": float(np.std(null_metrics, ddof=1)),
        "null_p95": float(np.percentile(null_metrics, 95)),
        "p_value": p_val,
        "ma2_theta": (theta1, theta2),
        "sample_mean_excluded": mean_r,
        "n_boot": int(n_boot),
        "null_distribution": null_metrics,
    }
