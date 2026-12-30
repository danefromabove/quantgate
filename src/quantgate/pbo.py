"""Combinatorially Symmetric Cross-Validation (CSCV) & PBO (Bailey et al. 2016)."""
from __future__ import annotations

import itertools
import math

import numpy as np
from scipy import stats


def _score_matrix(mat: np.ndarray, metric: str) -> np.ndarray:
    metric_low = metric.lower()
    if metric_low == "sharpe":
        mu = np.mean(mat, axis=0)
        sd = np.std(mat, axis=0, ddof=1)
        out = np.zeros(mat.shape[1], dtype=float)
        ok = sd > 1e-12
        out[ok] = mu[ok] / sd[ok]
        return out
    if metric_low == "mean":
        return np.mean(mat, axis=0)
    raise ValueError(f"Unsupported metric '{metric}'. Choose 'sharpe' or 'mean'.")


def cscv_pbo(
    returns_matrix: np.ndarray,
    n_submatrices: int = 16,
    metric: str = "sharpe",
    max_combinations: int = 1000,
    seed: int = 42,
    embargo: int = 0,
) -> dict:
    """Compute Probability of Backtest Overfitting (PBO) using CSCV.

    Parameters
    ----------
    returns_matrix : np.ndarray of shape (T, N)
        Return series for N candidate strategies over T periods.
    n_submatrices : int
        Even number of sequential blocks S (default 16). If T is not divisible
        by S, trims earliest T % S rows.
    metric : {"sharpe", "mean"}
        Performance criterion evaluated on IS and OOS halves.
    max_combinations : int
        If C(S, S/2) > max_combinations, deterministically samples subsets.
    """
    M = np.asarray(returns_matrix, dtype=float)
    if M.ndim != 2:
        raise ValueError("returns_matrix must be 2D of shape (T, N).")
    T, N = M.shape
    if N < 2:
        raise ValueError("At least 2 strategies are required for CSCV/PBO.")
    if n_submatrices < 4 or n_submatrices % 2 != 0:
        raise ValueError("n_submatrices must be an even integer >= 4.")
    if T < n_submatrices * 2:
        raise ValueError(f"Need at least {n_submatrices * 2} observations for {n_submatrices} submatrices.")
    if not np.all(np.isfinite(M)):
        raise ValueError("returns_matrix contains NaN or infinite values.")

    usable_T = (T // n_submatrices) * n_submatrices
    M_use = M[T - usable_T :]
    blocks = np.split(M_use, n_submatrices, axis=0)
    blk_len = blocks[0].shape[0]
    if not (0 <= int(embargo) < max(blk_len // 2, 1)):
        raise ValueError("embargo must lie in [0, block_length // 2).")
    half = n_submatrices // 2

    total_combos = math.comb(n_submatrices, half)
    rng = np.random.default_rng(seed)

    if total_combos <= max_combinations:
        combos = list(itertools.combinations(range(n_submatrices), half))
    else:
        if max_combinations < 2:
            raise ValueError("max_combinations must be >= 2 for symmetric CSCV sampling.")
        target_even = (max_combinations // 2) * 2
        full_set = frozenset(range(n_submatrices))
        seen: set[tuple[int, ...]] = set()
        combos = []
        while len(combos) < target_even:
            c = tuple(sorted(rng.choice(n_submatrices, size=half, replace=False).tolist()))
            if c in seen:
                continue
            comp = tuple(sorted(full_set.difference(c)))
            seen.add(c)
            seen.add(comp)
            combos.append(c)
            if comp != c and len(combos) < target_even:
                combos.append(comp)

    all_idx = set(range(n_submatrices))
    logits = np.empty(len(combos), dtype=float)
    is_best_scores = np.empty(len(combos), dtype=float)
    oos_selected_scores = np.empty(len(combos), dtype=float)
    emb = int(embargo)

    for k, is_blocks in enumerate(combos):
        is_set = set(is_blocks)
        oos_blocks = tuple(sorted(all_idx.difference(is_set)))
        J = np.vstack([blocks[i] for i in is_blocks])
        if emb > 0:
            oos_parts = []
            for i in oos_blocks:
                lo = emb if (i - 1) in is_set else 0
                hi = blk_len - (emb if (i + 1) in is_set else 0)
                oos_parts.append(blocks[i][lo:hi])
            J_bar = np.vstack(oos_parts)
        else:
            J_bar = np.vstack([blocks[i] for i in oos_blocks])

        r_is = _score_matrix(J, metric)
        r_oos = _score_matrix(J_bar, metric)

        n_star = int(np.argmax(r_is))
        is_best_scores[k] = r_is[n_star]
        oos_selected_scores[k] = r_oos[n_star]

        # Average rank for ties; omega in (0, 1)
        ranks = stats.rankdata(r_oos, method="average")
        omega = float(ranks[n_star]) / float(N + 1)
        omega = min(max(omega, 1e-6), 1.0 - 1e-6)
        logits[k] = math.log(omega / (1.0 - omega))

    pbo = float(np.mean(logits <= 0.0))
    pbo_strict = float(np.mean(logits < 0.0))
    prob_oos_loss = float(np.mean(oos_selected_scores < 0.0))

    if np.std(is_best_scores) > 1e-12:
        slope, intercept, _, _, _ = stats.linregress(is_best_scores, oos_selected_scores)
    else:
        slope, intercept = 0.0, float(np.mean(oos_selected_scores))

    return {
        "pbo": pbo,
        "pbo_strict": pbo_strict,
        "logits": logits,
        "is_best_scores": is_best_scores,
        "oos_selected_scores": oos_selected_scores,
        "oos_degradation_slope": float(slope),
        "oos_degradation_intercept": float(intercept),
        "prob_oos_loss": prob_oos_loss,
        "n_combinations": len(combos),
        "total_possible_combinations": int(total_combos),
        "recommended_weight": float(max(0.0, 1.0 - pbo)),
    }
