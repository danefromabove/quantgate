"""Multiple-testing adjustments: Harvey-Liu-Zhu (2016) & JKP (2023) Empirical Bayes FDR."""
from __future__ import annotations

import numpy as np
from scipy import optimize, stats


def hlz_adjust(
    t_stats: np.ndarray | list[float],
    method: str = "bhy",
    alpha: float = 0.05,
    df: int | None = None,
) -> dict:
    """Apply multiple-testing p-value adjustment following Harvey, Liu & Zhu (2016).

    Parameters
    ----------
    t_stats : array-like
        Observed t-statistics for M tested factors/strategies.
    method : {"bhy", "bh", "holm", "bonferroni"}
        Adjustment method. "bhy" implements Benjamini-Hochberg-Yekutieli with
        the harmonic factor c(M) = sum_{k=1}^M 1/k for arbitrary dependence.
    alpha : float
        Target FWER/FDR significance level.
    df : int, optional
        Degrees of freedom for Student-t p-values. If None, uses standard normal.
    """
    t = np.asarray(t_stats, dtype=float)
    if t.ndim != 1 or t.size == 0 or not np.all(np.isfinite(t)):
        raise ValueError("t_stats must be a non-empty 1D array of finite values.")
    if not (0.0 < float(alpha) < 1.0):
        raise ValueError("alpha must lie strictly in (0, 1).")
    m = t.size
    dist = stats.norm if df is None else stats.t(df)
    pvals = 2.0 * dist.sf(np.abs(t))

    order = np.argsort(pvals)
    ranked_p = pvals[order]
    ranks = np.arange(1, m + 1, dtype=float)
    adj_ranked = np.empty(m, dtype=float)

    method_low = method.lower()
    if method_low == "bonferroni":
        adj_ranked = np.minimum(1.0, ranked_p * m)
    elif method_low == "holm":
        raw = ranked_p * (m - ranks + 1.0)
        adj_ranked = np.minimum(1.0, np.maximum.accumulate(raw))
    elif method_low in ("bh", "bhy"):
        c_m = 1.0 if method_low == "bh" else float(np.sum(1.0 / ranks))
        raw = ranked_p * (m * c_m / ranks)
        adj_ranked = np.minimum(1.0, np.minimum.accumulate(raw[::-1])[::-1])
    else:
        raise ValueError(f"Unsupported method '{method}'. Choose from bhy, bh, holm, bonferroni.")

    p_adj = np.empty(m, dtype=float)
    p_adj[order] = adj_ranked
    rejected = p_adj <= alpha

    # Critical HLZ threshold rule-of-thumb (|t| > 3.0)
    hlz_3_pass = np.abs(t) > 3.0

    return {
        "method": method_low,
        "alpha": float(alpha),
        "n_tests": int(m),
        "p_values": pvals,
        "p_adjusted": p_adj,
        "rejected": rejected,
        "n_rejected": int(np.sum(rejected)),
        "hlz_t3_pass": hlz_3_pass,
        "n_hlz_t3_pass": int(np.sum(hlz_3_pass)),
        "critical_t_equivalent": (
            float(dist.isf(alpha / (2.0 * m)))
            if method_low == "bonferroni"
            else float(np.min(np.abs(t[rejected])))
            if np.any(rejected)
            else float("inf")
        ),
    }


def empirical_bayes_fdr(
    estimates: np.ndarray | list[float],
    std_errors: np.ndarray | list[float],
    prior_std: float | None = None,
    fdr_level: float = 0.05,
    prior: str = "spike_slab",
) -> dict:
    """Hierarchical Empirical Bayes shrinkage & Bayesian FDR (Jensen, Kelly & Pedersen 2023).

    Supports:
    - ``prior="spike_slab"`` (default): two-group mixture
      theta_i ~ pi_0 * delta_0 + (1 - pi_0) * N(0, tau^2), controlling exact
      local FDR under sparse factor zoos.
    - ``prior="gaussian"``: dense normal prior theta_i ~ N(0, tau^2) using
      local false sign rate (LFSR).
    """
    est = np.asarray(estimates, dtype=float)
    se = np.asarray(std_errors, dtype=float)
    if est.ndim != 1 or se.ndim != 1 or est.size != se.size or est.size == 0:
        raise ValueError("estimates and std_errors must be non-empty 1D arrays of equal length.")
    if np.any(se <= 0):
        raise ValueError("All std_errors must be strictly positive.")

    s2 = se ** 2
    prior_low = prior.lower()
    if prior_low not in ("spike_slab", "gaussian"):
        raise ValueError("prior must be 'spike_slab' or 'gaussian'.")

    if prior_low == "gaussian":
        if prior_std is None:
            upper = max(float(np.max(est ** 2)) * 4.0, float(np.median(s2)) * 4.0, 1e-6)

            def neg_log_lik(tau2: float) -> float:
                var = tau2 + s2
                return 0.5 * float(np.sum(np.log(var) + (est ** 2) / var))

            res = optimize.minimize_scalar(neg_log_lik, bounds=(1e-12, upper), method="bounded")
            tau2_hat = float(res.x)
            if neg_log_lik(0.0) <= neg_log_lik(tau2_hat):
                tau2_hat = 0.0
        else:
            if prior_std < 0:
                raise ValueError("prior_std must be non-negative.")
            tau2_hat = float(prior_std ** 2)

        if tau2_hat == 0.0:
            shrinkage = np.zeros_like(est)
            post_mean = np.zeros_like(est)
            post_std = np.zeros_like(est)
            lfsr = np.full_like(est, 0.5)
        else:
            shrinkage = tau2_hat / (tau2_hat + s2)
            post_mean = shrinkage * est
            post_std = np.sqrt(shrinkage * s2)
            lfsr = stats.norm.cdf(-np.abs(post_mean) / np.maximum(post_std, 1e-15))
        pi0_hat = 0.0
        local_fdr = lfsr
    else:
        # Two-group spike-and-slab Empirical Bayes via MLE over (pi_0, log_tau2)
        upper = max(float(np.max(est ** 2)) * 4.0, float(np.median(s2)) * 4.0, 1e-6)
        log_lo = float(np.log(max(float(np.median(s2)) * 1e-3, 1e-10)))
        log_hi = float(np.log(upper))
        null_logpdf = stats.norm.logpdf(est, loc=0.0, scale=se)

        if prior_std is not None:
            tau2_fixed = float(prior_std ** 2)
            slab_logpdf = stats.norm.logpdf(est, loc=0.0, scale=np.sqrt(tau2_fixed + s2))

            def nll_pi(p0: float) -> float:
                log_mix = np.logaddexp(np.log(p0) + null_logpdf, np.log(1.0 - p0) + slab_logpdf)
                return -float(np.sum(log_mix))

            res_p = optimize.minimize_scalar(nll_pi, bounds=(1e-4, 0.9999), method="bounded")
            pi0_hat = float(res_p.x)
            tau2_hat = tau2_fixed
        else:
            def nll_2d(params: np.ndarray) -> float:
                logit_p0, log_t2 = params
                p0 = 1.0 / (1.0 + np.exp(-np.clip(logit_p0, -12.0, 12.0)))
                t2 = float(np.exp(np.clip(log_t2, log_lo, log_hi)))
                slab_lp = stats.norm.logpdf(est, loc=0.0, scale=np.sqrt(t2 + s2))
                log_mix = np.logaddexp(np.log(p0) + null_logpdf, np.log(1.0 - p0) + slab_lp)
                return -float(np.sum(log_mix))

            best = None
            for p_init in (0.5, 0.85, 0.95):
                for frac in (0.25, 0.6, 0.9):
                    x0 = np.array([np.log(p_init / (1.0 - p_init)), log_lo + frac * (log_hi - log_lo)])
                    r = optimize.minimize(nll_2d, x0, method="Nelder-Mead")
                    if best is None or r.fun < best.fun:
                        best = r
            pi0_hat = float(1.0 / (1.0 + np.exp(-np.clip(best.x[0], -12.0, 12.0))))
            tau2_hat = float(np.exp(np.clip(best.x[1], log_lo, log_hi)))

        slab_lp = stats.norm.logpdf(est, loc=0.0, scale=np.sqrt(tau2_hat + s2))
        log_num_null = np.log(max(pi0_hat, 1e-12)) + null_logpdf
        log_num_slab = np.log(max(1.0 - pi0_hat, 1e-12)) + slab_lp
        log_denom = np.logaddexp(log_num_null, log_num_slab)
        local_fdr = np.exp(log_num_null - log_denom)  # P(theta_i == 0 | data)
        post_prob_signal = 1.0 - local_fdr

        cond_shrink = tau2_hat / (tau2_hat + s2)
        shrinkage = post_prob_signal * cond_shrink
        post_mean = shrinkage * est
        post_var_cond = cond_shrink * s2
        post_mean_cond = cond_shrink * est
        # Mixture marginal posterior variance: E[Var] + Var[E]
        post_var = post_prob_signal * (post_var_cond + (1.0 - post_prob_signal) * (post_mean_cond ** 2))
        post_std = np.sqrt(np.maximum(post_var, 0.0))
        sd_cond = np.sqrt(np.maximum(post_var_cond, 1e-300))
        lfsr = local_fdr + post_prob_signal * stats.norm.cdf(-np.abs(post_mean_cond) / sd_cond)

    order = np.argsort(local_fdr)
    cum_fdr_sorted = np.cumsum(local_fdr[order]) / np.arange(1, est.size + 1, dtype=float)
    q_bayes = np.empty_like(local_fdr)
    q_bayes[order] = cum_fdr_sorted
    discovered = q_bayes <= fdr_level

    return {
        "prior": prior_low,
        "pi0_hat": float(pi0_hat),
        "prior_std_hat": float(np.sqrt(tau2_hat)),
        "shrinkage_factor": shrinkage,
        "posterior_mean": post_mean,
        "posterior_std": post_std,
        "lfsr": lfsr,
        "local_fdr": local_fdr,
        "bayesian_fdr": q_bayes,
        "discovered": discovered,
        "n_discovered": int(np.sum(discovered)),
        "fdr_level": float(fdr_level),
    }
