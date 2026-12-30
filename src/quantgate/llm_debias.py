"""Debiased OLS for LLM-annotated variables (Ludwig, Mullainathan & Rambachan 2026)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm


def _cohen_kappa_binary(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    p_o = float(np.mean(yt == yp))
    p_e = float(np.mean(yt == 1) * np.mean(yp == 1) + np.mean(yt == 0) * np.mean(yp == 0))
    if abs(1.0 - p_e) < 1e-12:
        return 1.0 if p_o == 1.0 else 0.0
    return float((p_o - p_e) / (1.0 - p_e))


def debiased_llm_ols(
    df: pd.DataFrame,
    outcome_col: str,
    llm_col: str,
    gold_col: str,
    covariates: list[str] | None = None,
    tune_lambda: bool = True,
) -> dict:
    """Validation-sample debiased OLS (PPI++) when `llm_col` is a noisy regressor.

    Addresses non-classical, covariate-correlated LLM measurement error highlighted
    by Ludwig, Mullainathan & Rambachan (Annual Review of Economics, 2026).
    Requires the gold-labelled validation subset V to be a simple random sample
    (MCAR); non-uniform active labelling probabilities require an IPW rectifier.

    Solves the unbiased rectified normal equation over full data (N) and random
    human validation set (V, where `gold_col` is non-null):
        (1/N) * sum_{all} lam * X_l (Y - X_l' b)
        + (1/m) * sum_{V} [X_g (Y - X_g' b) - lam * X_l (Y - X_l' b)] = 0
    Returns full vector results plus focused scalars for `llm_col`/`gold_col` coefficient.
    """
    cols = [outcome_col, llm_col] + (covariates or [])
    if df[cols].isna().any().any():
        raise ValueError("outcome_col, llm_col, and covariates must be non-null across the full sample.")

    val_mask = df[gold_col].notna().to_numpy()
    m = int(np.sum(val_mask))
    n = int(len(df))
    if m < len(cols) + 5:
        raise ValueError(f"Validation set too small (m={m}); need at least {len(cols) + 5} human-labeled rows.")
    if n <= m:
        raise ValueError("Full sample must contain unlabeled rows beyond the validation subset.")

    Y = df[outcome_col].to_numpy(dtype=float)
    cov_arr = df[covariates].to_numpy(dtype=float) if covariates else np.empty((n, 0), dtype=float)

    Xl = np.column_stack([np.ones(n), df[llm_col].to_numpy(dtype=float), cov_arr])
    Xg_val = np.column_stack([np.ones(m), df.loc[val_mask, gold_col].to_numpy(dtype=float), cov_arr[val_mask]])
    Xl_val = Xl[val_mask]
    Y_val = Y[val_mask]

    # 1. Naive plug-in OLS on full sample (biased under non-classical error)
    fit_naive = sm.OLS(Y, Xl).fit(cov_type="HC1")
    # 2. Validation-only OLS on Gold Set (unbiased but high variance)
    fit_val = sm.OLS(Y_val, Xg_val).fit(cov_type="HC1")

    p = Xl.shape[1]
    beta_val = fit_val.params

    # Choose scalar lambda in [0, 1] minimizing sandwich variance of target coef (index 1)
    # Using score residuals evaluated at beta_val
    Sg = Xg_val * (Y_val - Xg_val @ beta_val)[:, None]       # (m, p)
    Sl_val = Xl_val * (Y_val - Xl_val @ beta_val)[:, None]   # (m, p)

    # Optimal scalar lambda per PPI++ (Angelopoulos et al. 2023) targeting coef index 1.
    # Because the full sample N = U U V includes V, w_u * (1 + m / n_u) == 1 identically,
    # so minimizing Var(beta_deb[1]) yields lambda* = Cov(z_g, z_l) / Var(z_l).
    A_val_g = (Xg_val.T @ Xg_val) / m
    if tune_lambda:
        e1 = np.zeros(p, dtype=float)
        e1[1] = 1.0
        h_row1 = np.linalg.lstsq(A_val_g, e1, rcond=None)[0]
        z_g = Sg @ h_row1
        z_l = Sl_val @ h_row1
        var_zl = float(np.var(z_l, ddof=1))
        if var_zl > 1e-12:
            lam = float(np.clip(np.cov(z_g, z_l, ddof=1)[0, 1] / var_zl, 0.0, 1.0))
        else:
            lam = 0.0
    else:
        lam = 1.0

    # Closed-form rectified normal equation solution
    A_full = (Xl.T @ Xl) / n
    b_full = (Xl.T @ Y) / n
    b_val_g = (Xg_val.T @ Y_val) / m
    A_val_l = (Xl_val.T @ Xl_val) / m
    b_val_l = (Xl_val.T @ Y_val) / m

    A_deb = lam * A_full + (A_val_g - lam * A_val_l)
    b_deb = lam * b_full + (b_val_g - lam * b_val_l)
    beta_deb = np.linalg.solve(A_deb, b_deb)

    # Sandwich variance (independent terms across full unlabeled and validation residual)
    H_inv = np.linalg.inv(A_deb)
    Sg_d = Xg_val * (Y_val - Xg_val @ beta_deb)[:, None]
    Sl_val_d = Xl_val * (Y_val - Xl_val @ beta_deb)[:, None]

    # Exact variance decomposition across U (size n-m) and V (size m)
    # g_hat = ((n-m)/n)*mean_U(lam*Sl) + mean_V(Sg - (lam*(n-m)/n)*Sl)
    u_mask = ~val_mask
    n_u = int(np.sum(u_mask))
    w_u = n_u / n
    Sl_u_d = Xl[u_mask] * (Y[u_mask] - Xl[u_mask] @ beta_deb)[:, None]
    V_u = np.cov(Sl_u_d.T, ddof=1) if n_u > 1 else np.zeros((p, p))
    diff_v = Sg_d - lam * w_u * Sl_val_d
    V_v = np.cov(diff_v.T, ddof=1)
    # Note: cov term equals Var_U/n_u * w_u^2 * lam^2 + Var_V/m
    omega = (lam ** 2) * (w_u ** 2) * (V_u / max(n_u, 1)) + (V_v / m)
    cov_deb = H_inv @ omega @ H_inv.T
    se_deb = np.sqrt(np.maximum(np.diag(cov_deb), 0.0))

    # Validation accuracy diagnostics
    g_arr = df.loc[val_mask, gold_col].to_numpy(dtype=float)
    l_arr = df.loc[val_mask, llm_col].to_numpy(dtype=float)
    mae = float(np.mean(np.abs(g_arr - l_arr)))
    ss_tot = float(np.sum((g_arr - np.mean(g_arr)) ** 2))
    r2_val = float(1.0 - np.sum((g_arr - l_arr) ** 2) / ss_tot) if ss_tot > 1e-12 else 0.0

    diag = {"mae": mae, "r2_val": r2_val, "bias_mean_llm_minus_gold": float(np.mean(l_arr - g_arr))}
    # If binary {0, 1}, compute Cohen's kappa and F1
    if set(np.unique(g_arr)).issubset({0.0, 1.0}) and set(np.unique(l_arr)).issubset({0.0, 1.0}):
        tp = float(np.sum((g_arr == 1) & (l_arr == 1)))
        fp = float(np.sum((g_arr == 0) & (l_arr == 1)))
        fn = float(np.sum((g_arr == 1) & (l_arr == 0)))
        diag["cohen_kappa"] = _cohen_kappa_binary(g_arr, l_arr)
        diag["f1_binary"] = float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0

    names = ["const", "signal"] + (covariates or [])
    return {
        "names": names,
        "lambda_used": lam,
        "n_total": n,
        "n_validation": m,
        "beta_debiased": float(beta_deb[1]),
        "se_debiased": float(se_deb[1]),
        "beta_naive_plugin": float(fit_naive.params[1]),
        "se_naive_plugin": float(fit_naive.bse[1]),
        "beta_val_only": float(fit_val.params[1]),
        "se_val_only": float(fit_val.bse[1]),
        "params_debiased": beta_deb,
        "se_all_debiased": se_deb,
        "validation_diagnostics": diag,
    }
