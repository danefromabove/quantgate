"""Sharpe Ratio inference: PSR, Deflated Sharpe Ratio (Bailey & Lopez de Prado 2014), and Lo (2002) HAC SE."""
from __future__ import annotations

import numpy as np
from scipy import stats

EULER_GAMMA = 0.5772156649015329


def sharpe_variance(returns: np.ndarray | list[float]) -> tuple[float, float]:
    """Compute non-annualized sample Sharpe ratio and Mertens (2002) / Bailey-LdP (2014) variance.

    CRITICAL: Uses Pearson kurtosis (``fisher=False``, Gaussian = 3.0) inside
    ``(1 - g3 * SR + ((g4 - 1) / 4) * SR^2) / (T - 1)`` so Gaussian returns
    collapse identically to ``(1 + 0.5 * SR^2) / (T - 1)``.
    """
    r = np.asarray(returns, dtype=float)
    if r.ndim != 1 or r.size < 5 or not np.all(np.isfinite(r)):
        raise ValueError("returns must be a finite 1D array with at least 5 observations.")
    sd = float(np.std(r, ddof=1))
    if sd <= 1e-15:
        raise ValueError("returns has near-zero standard deviation.")
    t_obs = r.size
    sr = float(np.mean(r) / sd)
    g3 = float(stats.skew(r, bias=False))
    g4 = float(stats.kurtosis(r, fisher=False, bias=False))
    var_sr = (1.0 - g3 * sr + 0.25 * (g4 - 1.0) * (sr ** 2)) / float(t_obs - 1)
    return sr, float(max(var_sr, 1e-300))


def probabilistic_sharpe(returns: np.ndarray | list[float], sr_benchmark: float = 0.0) -> dict:
    """Probabilistic Sharpe Ratio PSR(SR*) on non-annualized per-period returns."""
    sr, var_sr = sharpe_variance(returns)
    se_sr = float(np.sqrt(var_sr))
    z = (sr - float(sr_benchmark)) / se_sr
    return {
        "sr_per_period": sr,
        "se_sr_per_period": se_sr,
        "sr_benchmark": float(sr_benchmark),
        "z_stat": float(z),
        "psr": float(stats.norm.cdf(z)),
    }


def deflated_sharpe(
    returns: np.ndarray | list[float],
    n_trials: int,
    var_sr_trials: float,
) -> dict:
    """Deflated Sharpe Ratio (Bailey & Lopez de Prado 2014) in consistent per-period units."""
    if int(n_trials) < 2:
        raise ValueError("n_trials must be >= 2.")
    if not np.isfinite(var_sr_trials) or float(var_sr_trials) <= 0.0:
        raise ValueError("var_sr_trials must be finite and strictly positive.")
    n = int(n_trials)
    emax_z = (1.0 - EULER_GAMMA) * float(stats.norm.ppf(1.0 - 1.0 / n)) + EULER_GAMMA * float(
        stats.norm.ppf(1.0 - 1.0 / (n * np.e))
    )
    sr0 = float(np.sqrt(float(var_sr_trials))) * emax_z
    res = probabilistic_sharpe(returns, sr_benchmark=sr0)
    return {
        "sr_per_period": res["sr_per_period"],
        "se_sr_per_period": res["se_sr_per_period"],
        "sr0_expected_max": sr0,
        "n_trials": n,
        "var_sr_trials": float(var_sr_trials),
        "z_stat": res["z_stat"],
        "dsr": res["psr"],
    }


def lo_annualisation_factor(autocorrs: np.ndarray | list[float], periods_per_year: int = 252) -> float:
    """Lo (2002) autocorrelation-adjusted Sharpe annualization factor eta(q)."""
    q = int(periods_per_year)
    if q < 2:
        raise ValueError("periods_per_year must be >= 2.")
    rho = np.asarray(autocorrs, dtype=float)
    if rho.ndim != 1:
        raise ValueError("autocorrs must be a 1D array of lag autocorrelations.")
    m = min(rho.size, q - 1)
    if m == 0:
        return float(np.sqrt(q))
    k = np.arange(1, m + 1, dtype=float)
    denom = float(q + 2.0 * np.sum((q - k) * rho[:m]))
    if denom <= 1e-12:
        raise ValueError("Non-positive variance implied by autocorrelation vector.")
    return float(q / np.sqrt(denom))


def lo_sharpe_se_hac(returns: np.ndarray | list[float], lags: int = 4) -> float:
    """Lo (2002) GMM / delta-method standard error of per-period Sharpe with Newey-West HAC."""
    r = np.asarray(returns, dtype=float)
    if r.ndim != 1 or r.size < 10 or not np.all(np.isfinite(r)):
        raise ValueError("returns must be a finite 1D array with at least 10 observations.")
    if int(lags) < 0:
        raise ValueError("lags must be >= 0.")
    t_obs = r.size
    mu = float(np.mean(r))
    s2 = float(np.var(r, ddof=0))
    if s2 <= 1e-30:
        raise ValueError("returns has near-zero variance.")
    u = np.column_stack([r - mu, (r - mu) ** 2 - s2])
    omega = (u.T @ u) / float(t_obs)
    max_l = min(int(lags), t_obs - 1)
    for lag in range(1, max_l + 1):
        gamma_l = (u[lag:].T @ u[:-lag]) / float(t_obs)
        w = 1.0 - lag / float(max_l + 1)
        omega = omega + w * (gamma_l + gamma_l.T)
    grad = np.array([1.0 / np.sqrt(s2), -mu / (2.0 * (s2 ** 1.5))], dtype=float)
    var_hat = float(grad @ omega @ grad) / float(t_obs)
    return float(np.sqrt(max(var_hat, 1e-300)))
