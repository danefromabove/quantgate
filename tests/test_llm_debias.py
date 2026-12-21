import numpy as np
import pandas as pd
from quantgate import debiased_llm_ols


def test_debiased_llm_ols_fixes_nonclassical_error_and_beats_val_only_se():
    rng = np.random.default_rng(101)
    n = 4000
    m = 300
    w = rng.normal(0.0, 1.0, size=n)
    x_true = rng.normal(0.0, 1.0, size=n) + 0.3 * w
    true_beta = 1.5
    eps = rng.normal(0.0, 1.0, size=n)
    y = 0.5 + true_beta * x_true + 0.8 * w + eps

    # Non-classical LLM measurement error correlated directly with outcome error `eps` and covariate `w`
    llm_noise = -0.75 * eps + 0.60 * w + rng.normal(0.0, 0.55, size=n)
    x_llm = x_true + llm_noise

    val_idx = rng.choice(n, size=m, replace=False)
    x_gold = np.full(n, np.nan)
    x_gold[val_idx] = x_true[val_idx]

    df = pd.DataFrame({"y": y, "x_llm": x_llm, "x_gold": x_gold, "w": w})
    res = debiased_llm_ols(df, "y", "x_llm", "x_gold", covariates=["w"])

    naive_err = abs(res["beta_naive_plugin"] - true_beta)
    deb_err = abs(res["beta_debiased"] - true_beta)

    assert naive_err > 0.25, f"Simulation failed to inject severe bias: naive={res['beta_naive_plugin']}"
    assert deb_err < 0.15, f"Debiased OLS failed to recover true beta: got {res['beta_debiased']}"
    assert res["se_debiased"] < res["se_val_only"], (
        f"Expected debiased SE ({res['se_debiased']:.4f}) < val-only SE ({res['se_val_only']:.4f})"
    )


def test_debiased_llm_ols_binary_diagnostics():
    rng = np.random.default_rng(55)
    n = 1000
    x_true = rng.binomial(1, 0.5, size=n).astype(float)
    y = 1.0 + 2.0 * x_true + rng.normal(0.0, 1.0, size=n)
    flip = rng.random(n) < 0.15
    x_llm = np.where(flip, 1.0 - x_true, x_true)
    x_gold = np.full(n, np.nan)
    val_idx = rng.choice(n, size=200, replace=False)
    x_gold[val_idx] = x_true[val_idx]
    df = pd.DataFrame({"y": y, "x_llm": x_llm, "x_gold": x_gold})
    res = debiased_llm_ols(df, "y", "x_llm", "x_gold")
    diag = res["validation_diagnostics"]
    assert "cohen_kappa" in diag and "f1_binary" in diag
    assert 0.55 < diag["cohen_kappa"] < 0.90
