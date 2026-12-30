"""Staggered Difference-in-Differences with non-negative weights (Callaway & Sant'Anna 2021)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm


def staggered_did_att(
    df: pd.DataFrame,
    unit_col: str,
    time_col: str,
    group_col: str,
    outcome_col: str,
    covariates: list[str] | None = None,
    control_group: str = "notyettreated",
    never_treated_value: int | float = 0,
    n_boot: int = 250,
    seed: int = 42,
) -> dict:
    """Estimate group-time ATT(g, t), dynamic event-study ATT(e), and overall ATT.

    Uses outcome-regression-adjusted differences with strictly non-negative
    cohort weights and Rademacher multiplier bootstrap simultaneous bands.
    """
    if control_group not in ("notyettreated", "nevertreated"):
        raise ValueError("control_group must be 'notyettreated' or 'nevertreated'.")

    work = df[[unit_col, time_col, group_col, outcome_col] + (covariates or [])].copy()
    work[group_col] = work[group_col].fillna(never_treated_value)
    if (work.groupby(unit_col)[group_col].nunique(dropna=False) > 1).any():
        raise ValueError(f"'{group_col}' must be time-invariant within each unit (absorbing treatment).")

    units = np.sort(work[unit_col].unique())
    times = np.sort(work[time_col].unique())
    n_units = units.size
    unit_to_idx = {u: i for i, u in enumerate(units)}

    # Pivot outcomes into (n_units, n_times) matrix
    piv = work.pivot(index=unit_col, columns=time_col, values=outcome_col).reindex(index=units, columns=times)
    if piv.isna().any().any():
        raise ValueError("staggered_did_att currently requires a balanced panel with no missing outcomes.")
    Y = piv.to_numpy(dtype=float)

    time_to_idx = {t: j for j, t in enumerate(times)}
    unit_groups = work.drop_duplicates(subset=[unit_col]).set_index(unit_col).reindex(units)[group_col].to_numpy()
    treated_cohorts = np.sort([g for g in np.unique(unit_groups) if g != never_treated_value and g > times[0]])

    X_base = None
    if covariates:
        xdf = work.sort_values([unit_col, time_col]).groupby(unit_col)[covariates].first().reindex(units)
        X_base = xdf.to_numpy(dtype=float)

    cells = []
    if_list = []

    for g in treated_cohorts:
        g_mask = unit_groups == g
        n_g = int(np.sum(g_mask))
        if n_g == 0:
            continue
        for t in times:
            if t == times[0]:
                continue
            t_idx = time_to_idx[t]
            if t >= g:
                # Base period = last pre-treatment period prior to g
                pre_times = [tt for tt in times if tt < g]
                if not pre_times:
                    continue
                t0 = pre_times[-1]
            else:
                # Pre-trend placebo: consecutive difference
                t0 = times[t_idx - 1]
            t0_idx = time_to_idx[t0]

            if control_group == "nevertreated":
                c_mask = unit_groups == never_treated_value
            else:
                c_mask = (unit_groups == never_treated_value) | (unit_groups > max(t, g))
            n_c = int(np.sum(c_mask))
            if n_c < 2:
                continue

            dY = Y[:, t_idx] - Y[:, t0_idx]
            p_g = n_g / n_units
            p_c = n_c / n_units

            if X_base is not None:
                Xc = sm.add_constant(X_base[c_mask], has_constant="add")
                beta_or = np.linalg.lstsq(Xc, dY[c_mask], rcond=None)[0]
                Xall = sm.add_constant(X_base, has_constant="add")
                m_hat = Xall @ beta_or
                resid = dY - m_hat
                att_gt = float(np.mean(resid[g_mask]))
                # Influence function for OR-adjusted ATT(g, t)
                inf_g = (g_mask.astype(float) / p_g) * (resid - att_gt)
                # Control estimation adjustment term
                xtx_inv = np.linalg.pinv((Xc.T @ Xc) / n_c)
                w_g = np.mean(Xall[g_mask], axis=0)
                score_c = Xall * resid[:, None] * (c_mask.astype(float) / p_c)[:, None]
                inf_c = -(score_c @ xtx_inv @ w_g)
                psi = inf_g + inf_c
            else:
                mean_g = float(np.mean(dY[g_mask]))
                mean_c = float(np.mean(dY[c_mask]))
                att_gt = mean_g - mean_c
                psi = (g_mask.astype(float) / p_g) * (dY - mean_g) - (c_mask.astype(float) / p_c) * (dY - mean_c)

            cells.append({
                "group": g,
                "time": t,
                "event_time": int(t - g) if np.issubdtype(type(t - g), np.integer) else float(t - g),
                "base_time": t0,
                "n_treated": n_g,
                "n_control": n_c,
                "att": att_gt,
            })
            if_list.append(psi)

    if not cells:
        raise ValueError("No valid (group, time) cells could be estimated.")

    gt_df = pd.DataFrame(cells)
    IF = np.vstack(if_list).T  # shape (n_units, K)
    K = IF.shape[1]

    # Rademacher multiplier bootstrap for simultaneous inference
    rng = np.random.default_rng(seed)
    mult = rng.choice([-1.0, 1.0], size=(n_boot, n_units))
    boot_draws = (mult @ IF) / n_units  # (n_boot, K)

    se_gt = np.std(IF, axis=0, ddof=1) / np.sqrt(n_units)
    gt_df["se"] = se_gt
    gt_df["ci_low"] = gt_df["att"] - 1.96 * se_gt
    gt_df["ci_high"] = gt_df["att"] + 1.96 * se_gt

    # Uniform critical value across all (g, t) cells
    valid_se = np.where(se_gt > 1e-12, se_gt, 1.0)
    sup_t = np.max(np.abs(boot_draws / valid_se[None, :]), axis=1)
    c_unif = float(np.quantile(sup_t, 0.95))
    gt_df["unif_ci_low"] = gt_df["att"] - c_unif * se_gt
    gt_df["unif_ci_high"] = gt_df["att"] + c_unif * se_gt

    # Dynamic event-study aggregation with cohort-weight influence function (wif, CS 2021)
    def _aggregate_cells(idxs: np.ndarray) -> tuple[float, np.ndarray]:
        cohorts = gt_df["group"].to_numpy()[idxs]
        att_k = gt_df["att"].to_numpy(dtype=float)[idxs]
        d_mat = np.column_stack([(unit_groups == g).astype(float) for g in cohorts])
        p_vec = np.mean(d_mat, axis=0)
        s_tot = float(np.sum(p_vec))
        w_vec = p_vec / s_tot
        dev = d_mat - p_vec[None, :]
        wif = dev / s_tot - np.outer(np.sum(dev, axis=1), p_vec) / (s_tot ** 2)
        att_agg = float(w_vec @ att_k)
        psi_agg = (IF[:, idxs] @ w_vec) + (wif @ att_k)
        return att_agg, psi_agg

    dyn_rows = []
    psi_e_cols = []
    for e in sorted(gt_df["event_time"].unique()):
        sub = gt_df["event_time"] == e
        idxs = np.flatnonzero(sub.to_numpy())
        att_e, psi_e = _aggregate_cells(idxs)
        se_e = float(np.std(psi_e, ddof=1) / np.sqrt(n_units))
        psi_e_cols.append(psi_e)
        dyn_rows.append({
            "event_time": e,
            "att": att_e,
            "se": se_e,
            "ci_low": att_e - 1.96 * se_e,
            "ci_high": att_e + 1.96 * se_e,
            "n_cohorts": int(len(idxs)),
        })
    dyn_df = pd.DataFrame(dyn_rows)
    se_e_vec = dyn_df["se"].to_numpy(dtype=float)
    boot_e = (mult @ np.column_stack(psi_e_cols)) / n_units
    sup_e = np.max(np.abs(boot_e / np.where(se_e_vec > 1e-12, se_e_vec, 1.0)[None, :]), axis=1)
    c_unif_e = float(np.quantile(sup_e, 0.95))
    dyn_df["unif_ci_low"] = dyn_df["att"] - c_unif_e * se_e_vec
    dyn_df["unif_ci_high"] = dyn_df["att"] + c_unif_e * se_e_vec

    # Overall post-treatment ATT (strictly non-negative cohort-time weights + wif)
    post_idx = np.flatnonzero((gt_df["event_time"] >= 0).to_numpy())
    if post_idx.size == 0:
        raise ValueError("No post-treatment cells available for overall ATT.")
    att_overall, psi_all = _aggregate_cells(post_idx)
    se_overall = float(np.std(psi_all, ddof=1) / np.sqrt(n_units))

    return {
        "group_time": gt_df,
        "event_study": dyn_df,
        "overall_att": att_overall,
        "overall_se": se_overall,
        "overall_ci": (att_overall - 1.96 * se_overall, att_overall + 1.96 * se_overall),
        "uniform_crit_val": c_unif,
        "event_study_uniform_crit_val": c_unif_e,
        "control_group": control_group,
        "n_units": int(n_units),
    }
