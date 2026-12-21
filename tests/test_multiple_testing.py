import numpy as np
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
