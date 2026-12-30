"""Input validation helpers for return matrices and staggered DiD panels."""
from __future__ import annotations

import numpy as np
import pandas as pd


def validate_returns_matrix(
    returns: np.ndarray | pd.DataFrame,
    min_obs: int = 20,
    min_strategies: int = 2,
) -> np.ndarray:
    """Validate and coerce a (T, N) strategy returns matrix to finite float64."""
    arr = returns.to_numpy(dtype=float) if isinstance(returns, pd.DataFrame) else np.asarray(returns, dtype=float)
    if arr.ndim != 2:
        raise ValueError("returns must be a 2D matrix of shape (T, N).")
    t_obs, n_strat = arr.shape
    if t_obs < min_obs:
        raise ValueError(f"Need at least {min_obs} observations; got {t_obs}.")
    if n_strat < min_strategies:
        raise ValueError(f"Need at least {min_strategies} strategies; got {n_strat}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("returns contains NaN or infinite values.")
    stds = np.std(arr, axis=0, ddof=1)
    if np.any(stds <= 1e-12):
        zero_cols = np.where(stds <= 1e-12)[0].tolist()
        raise ValueError(f"Zero-variance strategy columns detected at indices {zero_cols}.")
    return arr


def validate_panel_frame(
    df: pd.DataFrame,
    unit_col: str,
    time_col: str,
    group_col: str,
    outcome_col: str,
    covariates: list[str] | None = None,
    never_treated_value: int | float = 0,
) -> dict:
    """Validate a panel DataFrame for staggered Difference-in-Differences estimation."""
    if not isinstance(df, pd.DataFrame) or df.empty:
        raise ValueError("df must be a non-empty pandas DataFrame.")
    required = [unit_col, time_col, group_col, outcome_col] + (covariates or [])
    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required panel columns: {missing_cols}.")
    if df.duplicated(subset=[unit_col, time_col]).any():
        raise ValueError(f"Duplicate ({unit_col}, {time_col}) observations found in panel.")
    if df[outcome_col].isna().any():
        raise ValueError(f"Outcome column '{outcome_col}' contains missing values.")
    if covariates and df[covariates].isna().any().any():
        raise ValueError("Covariate columns contain missing values.")
    if (df.groupby(unit_col)[group_col].nunique(dropna=False) > 1).any():
        raise ValueError(f"'{group_col}' must be time-invariant within each unit (absorbing treatment).")

    n_units = int(df[unit_col].nunique())
    n_times = int(df[time_col].nunique())
    is_balanced = len(df) == (n_units * n_times)
    groups = df[group_col].fillna(never_treated_value)
    unique_groups = np.sort(groups.unique())
    has_never_treated = bool(np.any(unique_groups == never_treated_value))
    treated_cohorts = [g.item() if hasattr(g, "item") else g for g in unique_groups if g != never_treated_value]

    return {
        "n_units": n_units,
        "n_times": n_times,
        "n_rows": int(len(df)),
        "is_balanced": is_balanced,
        "treated_cohorts": treated_cohorts,
        "has_never_treated": has_never_treated,
    }
