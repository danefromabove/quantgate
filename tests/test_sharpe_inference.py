import numpy as np
import pytest
from quantgate import (
    cscv_pbo,
    deflated_sharpe,
    empirical_bayes_fdr,
    hlz_adjust,
    lo_annualisation_factor,
    lo_sharpe_se_hac,
    ma2_placebo_test,
    probabilistic_sharpe,
    sharpe_variance,
    staggered_did_att,
)


def test_pearson_kurtosis_in_sharpe_variance_and_dsr():
    rng = np.random.default_rng(2027)
    half = rng.normal(0.0, 0.01, size=10000)
    # Antithetic Gaussian sample: exact zero sample skewness, Pearson kurtosis ~ 3.0
    r = np.concatenate([half, -half]) + 0.005
    sr, v = sharpe_variance(r)
    expected_iid = (1.0 + 0.5 * (sr ** 2)) / (len(r) - 1)
    buggy_fisher = (1.0 - 0.5 * (sr ** 2)) / (len(r) - 1)
    assert abs(v - expected_iid) < abs(v - buggy_fisher) * 0.05

    psr_res = probabilistic_sharpe(r, sr_benchmark=0.0)
    assert psr_res["psr"] > 0.99
    dsr_res = deflated_sharpe(r, n_trials=50, var_sr_trials=1.0 / len(r))
    assert 0.0 <= dsr_res["dsr"] <= 1.0
    assert dsr_res["sr0_expected_max"] > 0.0

    with pytest.raises(ValueError, match="n_trials"):
        deflated_sharpe(r, n_trials=1, var_sr_trials=0.01)


def test_lo_annualisation_and_hac_se():
    assert abs(lo_annualisation_factor([], periods_per_year=252) - np.sqrt(252)) < 1e-10
    # Positive autocorrelation shrinks effective annualization below sqrt(252)
    assert lo_annualisation_factor([0.25, 0.10], periods_per_year=252) < np.sqrt(252)
    rng = np.random.default_rng(12)
    r = rng.normal(0.0005, 0.01, size=500)
    se0 = lo_sharpe_se_hac(r, lags=0)
    se4 = lo_sharpe_se_hac(r, lags=4)
    assert se0 > 0 and se4 > 0


def test_ma2_placebo_preserves_mean_on_long_biased_noise():
    # Regression test for OPUS_02 C3: long-only random exposure on positive-drift asset must NOT false-reject!
    rng = np.random.default_rng(303)
    r = rng.normal(0.0025, 0.01, size=600)  # Strong positive market drift, zero timing alpha
    fixed_mask = rng.random(600) < 0.70

    def _long_biased_random_sharpe(x: np.ndarray) -> float:
        pnl = x * fixed_mask.astype(float)
        return float(np.mean(pnl) / np.std(pnl, ddof=1))

    res = ma2_placebo_test(r, _long_biased_random_sharpe, n_boot=150, seed=303)
    assert res["p_value"] > 0.10, f"Drift-mismatch false rejection persisted: p={res['p_value']}"


def test_cscv_symmetric_sampling_embargo_and_nan_guard():
    rng = np.random.default_rng(91)
    mat = rng.normal(0.0, 0.01, size=(320, 6))
    res = cscv_pbo(mat, n_submatrices=16, max_combinations=20, embargo=1, seed=91)
    assert res["n_combinations"] == 20
    assert "pbo_strict" in res

    bad = mat.copy()
    bad[5, 2] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        cscv_pbo(bad, n_submatrices=8)


def test_hlz_bonferroni_df_nan_and_eb_lfsr():
    res_z = hlz_adjust([2.5, 3.5], method="bonferroni", alpha=0.05, df=None)
    res_t = hlz_adjust([2.5, 3.5], method="bonferroni", alpha=0.05, df=10)
    assert res_t["critical_t_equivalent"] > res_z["critical_t_equivalent"]
    with pytest.raises(ValueError, match="finite"):
        hlz_adjust([1.0, np.nan])

    eb = empirical_bayes_fdr([0.05, 1.2, -0.9, 0.01], [0.2, 0.2, 0.2, 0.2], prior="spike_slab")
    assert np.all(eb["lfsr"] >= eb["local_fdr"])


def test_did_event_study_uniform_bands_and_time_invariant_group():
    rng = np.random.default_rng(88)
    rows = []
    for i in range(60):
        g = 0 if i < 20 else (3 if i < 40 else 4)
        for t in (1, 2, 3, 4, 5):
            tau = 2.0 if (g > 0 and t >= g) else 0.0
            rows.append({"u": i, "t": t, "g": g, "y": tau + rng.normal(0, 0.2)})
    import pandas as pd
    df = pd.DataFrame(rows)
    res = staggered_did_att(df, "u", "t", "g", "y", n_boot=100, seed=88)
    assert "unif_ci_low" in res["event_study"].columns
    assert "event_study_uniform_crit_val" in res

    df_bad = df.copy()
    df_bad.loc[(df_bad["u"] == 25) & (df_bad["t"] == 5), "g"] = 5
    with pytest.raises(ValueError, match="time-invariant"):
        staggered_did_att(df_bad, "u", "t", "g", "y")
