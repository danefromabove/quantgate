"""Complexity placebo & MA(2) null simulation test (inspired by Nagel 2025)."""
from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy import signal


def _estimate_ma2_coeffs(x: np.ndarray) -> tuple[float, float, float]:
    """Fit centered invertible MA(2) via grid search over lag-1/lag-2 ACF."""
    xc = x - np.mean(x)
    var = float(np.var(xc))
    if var < 1e-16:
        return 0.0, 0.0, 0.0
    n = xc.size
    r1_obs = float(np.dot(xc[:-1], xc[1:]) / (n * var)) if n > 2 else 0.0
    r2_obs = float(np.dot(xc[:-2], xc[2:]) / (n * var)) if n > 3 else 0.0

    # Restrict strictly inside MA(2) invertibility triangle: |t2| < 1, t1 + t2 > -1, t2 - t1 > -1
    grid = np.linspace(-0.95, 0.95, 77)
    t1, t2 = np.meshgrid(grid, grid, indexing="ij")
    denom = 1.0 + t1 ** 2 + t2 ** 2
    r1_g = (t1 + t1 * t2) / denom
    r2_g = t2 / denom
    err = (r1_g - r1_obs) ** 2 + (r2_g - r2_obs) ** 2
    invertible = (np.abs(t2) < 0.98) & (t1 + t2 > -0.98) & (t2 - t1 > -0.98)
    err[~invertible] = np.inf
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
    innovations: str = "wild",
    preserve_mean: bool = True,
) -> dict:
    """Test whether a strategy's metric exceeds a drift-preserving MA(2) wild-bootstrap null.

    Matches unconditional drift (when ``preserve_mean=True``), volatility path / fat tails
    (via Rademacher wild bootstrap over inverted MA(2) innovations when ``innovations='wild'``),
    and lag 1-2 autocorrelation while destroying higher-order nonlinear sign predictability.
    """
    r = np.asarray(returns, dtype=float)
    if r.ndim != 1 or r.size < 20 or not np.all(np.isfinite(r)):
        raise ValueError("returns must be a finite 1D array with at least 20 observations.")
    if n_boot < 20:
        raise ValueError("n_boot must be >= 20.")
    if innovations not in ("wild", "residual", "gaussian"):
        raise ValueError("innovations must be one of {'wild', 'residual', 'gaussian'}.")

    obs_metric = float(strategy_fn(r))
    mean_r = float(np.mean(r))
    theta1, theta2, sigma = _estimate_ma2_coeffs(r)
    T = r.size

    if sigma > 0.0:
        e_hat = signal.lfilter([1.0], [1.0, theta1, theta2], r - mean_r)
        e_hat = e_hat - float(np.mean(e_hat))
        sd_e = float(np.std(e_hat))
        if sd_e > 1e-16:
            e_hat = e_hat * (sigma / sd_e)
    else:
        e_hat = np.zeros(T, dtype=float)

    rng = np.random.default_rng(seed)
    null_metrics = np.empty(n_boot, dtype=float)
    shift = mean_r if preserve_mean else 0.0

    for b in range(n_boot):
        if sigma == 0.0:
            sim = np.full(T, shift, dtype=float)
        elif innovations == "wild":
            signs = rng.choice([-1.0, 1.0], size=T)
            eps = np.concatenate([rng.choice(e_hat, size=2, replace=True), e_hat * signs])
            sim = signal.lfilter([1.0, theta1, theta2], [1.0], eps)[2:] + shift
        elif innovations == "residual":
            eps = rng.choice(e_hat, size=T + 2, replace=True)
            sim = signal.lfilter([1.0, theta1, theta2], [1.0], eps)[2:] + shift
        else:
            eps = rng.normal(0.0, sigma, size=T + 2)
            sim = eps[2:] + theta1 * eps[1:-1] + theta2 * eps[:-2] + shift
        null_metrics[b] = float(strategy_fn(sim))

    p_val = float((1 + np.sum(null_metrics >= obs_metric)) / (1 + n_boot))
    return {
        "observed_metric": obs_metric,
        "null_mean": float(np.mean(null_metrics)),
        "null_std": float(np.std(null_metrics, ddof=1)),
        "null_p95": float(np.percentile(null_metrics, 95)),
        "p_value": p_val,
        "ma2_theta": (theta1, theta2),
        "sample_mean": mean_r,
        "sample_mean_excluded": 0.0 if preserve_mean else mean_r,
        "preserve_mean": bool(preserve_mean),
        "innovations": innovations,
        "n_boot": int(n_boot),
        "null_distribution": null_metrics,
    }
