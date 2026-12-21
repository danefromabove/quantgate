import numpy as np
import pytest
from quantgate import empirical_bayes_fdr, hlz_adjust


def test_hlz_pure_null_controls_false_discoveries():
    rng = np.random.default_rng(123)
    t_null = rng.standard_normal(50)
    res_bhy = hlz_adjust(t_null, method="bhy", alpha=0.05)
    res_holm = hlz_adjust(t_null, method="holm", alpha=0.05)
    assert res_bhy["n_rejected"] == 0
    assert res_holm["n_rejected"] == 0
    assert res_bhy["n_hlz_t3_pass"] <= 1


def test_hlz_detects_planted_strong_signal():
    t_stats = np.array([0.2, -0.5, 1.1, 0.8, 4.6, 5.2, -0.3, 0.9, 1.3, 0.1])
    res = hlz_adjust(t_stats, method="bhy", alpha=0.05)
    assert res["rejected"][4] and res["rejected"][5]
    assert res["n_rejected"] == 2
    assert res["n_hlz_t3_pass"] == 2


def test_hlz_methods_df_and_errors():
    t_stats = np.array([0.1, 4.2, -3.9, 0.5])
    assert hlz_adjust(t_stats, method="bonferroni")["n_rejected"] == 2
    assert hlz_adjust(t_stats, method="bh", df=30)["n_rejected"] == 2
    with pytest.raises(ValueError, match="non-empty 1D"):
        hlz_adjust([])
    with pytest.raises(ValueError, match="Unsupported method"):
        hlz_adjust(t_stats, method="invalid")


def test_eb_fdr_shrinks_null_and_recovers_true_signals():
    rng = np.random.default_rng(7)
    n = 100
    true_eff = np.zeros(n)
    true_eff[:5] = np.array([0.8, 0.9, 1.0, -0.85, 0.95])
    se = np.full(n, 0.15)
    est = true_eff + rng.normal(0.0, se)

    res = empirical_bayes_fdr(est, se, fdr_level=0.05)
    assert np.all(res["shrinkage_factor"] >= 0.0) and np.all(res["shrinkage_factor"] <= 1.0)
    assert np.all(res["discovered"][:5])
    # False discoveries among nulls should be very small
    assert int(np.sum(res["discovered"][5:])) <= 2
    # Shrinkage moves noisy null estimates strictly closer to 0
    assert float(np.mean(np.abs(res["posterior_mean"][5:]))) < float(np.mean(np.abs(est[5:])))


def test_eb_fdr_gaussian_and_fixed_priors_and_errors():
    rng = np.random.default_rng(42)
    est = rng.normal(0.0, 0.25, size=40)
    est[0] = 1.2
    se = np.full(40, 0.15)

    g_auto = empirical_bayes_fdr(est, se, prior="gaussian")
    g_fixed = empirical_bayes_fdr(est, se, prior="gaussian", prior_std=0.2)
    g_zero = empirical_bayes_fdr(est, se, prior="gaussian", prior_std=0.0)
    ss_fixed = empirical_bayes_fdr(est, se, prior="spike_slab", prior_std=0.4)
    assert g_auto["prior"] == "gaussian" and g_fixed["prior_std_hat"] == 0.2
    assert np.all(g_zero["posterior_mean"] == 0.0) and np.all(g_zero["lfsr"] == 0.5)
    assert ss_fixed["prior_std_hat"] == 0.4

    with pytest.raises(ValueError, match="equal length"):
        empirical_bayes_fdr([1.0, 2.0], [0.1])
    with pytest.raises(ValueError, match="strictly positive"):
        empirical_bayes_fdr([1.0, 2.0], [0.1, 0.0])
    with pytest.raises(ValueError, match="prior must be"):
        empirical_bayes_fdr(est, se, prior="laplace")
    with pytest.raises(ValueError, match="non-negative"):
        empirical_bayes_fdr(est, se, prior="gaussian", prior_std=-0.1)
