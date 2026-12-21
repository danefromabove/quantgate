import numpy as np
import pytest
from quantgate import cscv_pbo


def test_pbo_high_on_pure_gaussian_noise():
    pbos = []
    for seed in (10, 20, 30, 40, 50, 60):
        rng = np.random.default_rng(seed)
        noise_returns = rng.normal(0.0, 0.01, size=(320, 20))
        res = cscv_pbo(noise_returns, n_submatrices=12, metric="sharpe", max_combinations=300, seed=seed)
        assert res["recommended_weight"] == max(0.0, 1.0 - res["pbo"])
        pbos.append(res["pbo"])
    mean_pbo = float(np.mean(pbos))
    assert 0.35 <= mean_pbo <= 0.65, f"Expected mean PBO ~0.50 across noise draws, got {mean_pbo:.3f} ({pbos})"


def test_pbo_low_with_genuine_signal():
    rng = np.random.default_rng(99)
    mat = rng.normal(0.0, 0.01, size=(480, 15))
    # Inject genuine strong OOS alpha in column 3
    mat[:, 3] = rng.normal(0.004, 0.01, size=480)
    res = cscv_pbo(mat, n_submatrices=12, metric="sharpe", max_combinations=400, seed=99)
    assert res["pbo"] <= 0.10, f"Expected PBO <= 0.10 with genuine alpha, got {res['pbo']}"
    assert res["prob_oos_loss"] <= 0.05
    assert res["recommended_weight"] >= 0.90


def test_pbo_mean_metric_exact_enum_zero_var_and_errors():
    mat = np.zeros((60, 3))
    mat[:, 1] = 0.005
    res_mean = cscv_pbo(mat, n_submatrices=6, metric="mean", max_combinations=100)
    assert res_mean["n_combinations"] == res_mean["total_possible_combinations"] == 20
    assert res_mean["oos_degradation_slope"] == 0.0
    assert res_mean["pbo"] == 0.0

    with pytest.raises(ValueError, match="Unsupported metric"):
        cscv_pbo(mat, n_submatrices=6, metric="sortino")
    with pytest.raises(ValueError, match="2D"):
        cscv_pbo(np.zeros(40))
    with pytest.raises(ValueError, match="At least 2"):
        cscv_pbo(np.zeros((40, 1)))
    with pytest.raises(ValueError, match="even integer"):
        cscv_pbo(mat, n_submatrices=5)
    with pytest.raises(ValueError, match="Need at least"):
        cscv_pbo(mat[:10], n_submatrices=6)
