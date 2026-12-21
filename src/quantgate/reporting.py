"""Structured Markdown and strict JSON reporting utilities for quantgate."""
from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
import pandas as pd


def _json_sanitize(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_json_sanitize(v) for v in obj]
    if isinstance(obj, pd.DataFrame):
        return [_json_sanitize(r) for r in obj.to_dict(orient="records")]
    if isinstance(obj, pd.Series):
        return [_json_sanitize(v) for v in obj.tolist()]
    if isinstance(obj, np.ndarray):
        return _json_sanitize(obj.tolist())
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    return obj


def results_to_json(results: dict, indent: int = 2) -> str:
    """Serialize quantgate output dicts into strict RFC 8259 JSON (no NaN/Infinity)."""
    return json.dumps(_json_sanitize(results), indent=indent, allow_nan=False, ensure_ascii=False)


def format_gate_summary(results: dict, title: str = "QuantGate Validation Summary") -> str:
    """Render any subset of quantgate outputs into a compact Markdown scorecard."""
    rows: list[str] = []

    if "hlz" in results:
        h = results["hlz"]
        rows.append(
            f"| **Gate 1 — Multiple Testing** | HLZ (2016) `{h['method'].upper()}` (`alpha={h['alpha']}`) | "
            f"`{h['n_rejected']}/{h['n_tests']}` rejected (`{h['n_hlz_t3_pass']}` passed `|t|>3.0`) | **FILTER APPLIED** |"
        )
    if "eb_fdr" in results:
        e = results["eb_fdr"]
        verdict = "PASS (SPARSE)" if e["pi0_hat"] >= 0.5 else "PASS (DENSE)"
        rows.append(
            f"| **Gate 2 — Empirical Bayes FDR** | JKP (2023) `{e['prior']}` | "
            f"`pi0_hat = {e['pi0_hat']:.3f}` · `{e['n_discovered']}` discovered (`FDR <= {e['fdr_level']}`) | **{verdict}** |"
        )
    if "pbo" in results:
        p = results["pbo"]
        verdict = "FAIL — High Overfitting Risk (Hold Capital)" if p["pbo"] >= 0.40 else "PASS"
        rows.append(
            f"| **Gate 3 — Backtest Overfitting** | CSCV / PBO (Bailey et al. 2016) | "
            f"`PBO = {p['pbo']:.3f}` · `P(OOS < 0) = {p['prob_oos_loss']:.3f}` · Max Wt = `{p['recommended_weight']:.2f}` | **`{verdict}`** |"
        )
    if "placebo" in results:
        pl = results["placebo"]
        verdict = "FAIL — Indistinguishable from MA(2) Null" if pl["p_value"] > 0.05 else "PASS"
        rows.append(
            f"| **Gate 4 — Complexity Placebo** | MA(2) Null Simulation (Nagel 2025) | "
            f"Obs = `{pl['observed_metric']:.4f}` · Null 95th = `{pl['null_p95']:.4f}` · `p = {pl['p_value']:.3f}` | **`{verdict}`** |"
        )
    if "did" in results:
        d = results["did"]
        lo, hi = d["overall_ci"]
        verdict = "SIGNIFICANT" if (lo > 0.0 or hi < 0.0) else "INSIGNIFICANT"
        rows.append(
            f"| **Gate 5 — Staggered Causal Lift** | Callaway & Sant'Anna (2021) ATT (`e >= 0`) | "
            f"ATT = **`{d['overall_att']:.4f}`** (SE `{d['overall_se']:.4f}`, 95% CI `[{lo:.3f}, {hi:.3f}]`) | **{verdict}** |"
        )
    if "llm_debias" in results:
        lm = results["llm_debias"]
        se_red = (1.0 - lm["se_debiased"] / lm["se_val_only"]) * 100.0 if lm["se_val_only"] > 0 else 0.0
        rows.append(
            f"| **Bonus — LLM Measurement Debias** | Ludwig–Mullainathan–Rambachan (2026) | "
            f"Naive = `{lm['beta_naive_plugin']:.3f}` · **Debiased = `{lm['beta_debiased']:.3f}`** "
            f"(SE `{lm['se_debiased']:.3f}`, `{se_red:+.1f}%` vs Val-only `n={lm['n_validation']}`) | **BIAS CORRECTED** |"
        )

    lines = [f"## {title}", ""]
    if not rows:
        lines.append("*No validation gate results supplied.*")
        return "\n".join(lines)

    lines.extend([
        "| Audit Gate | Method / Standard | Computed Result | Verdict |",
        "|---|---|---|:---:|",
        *rows,
    ])
    return "\n".join(lines)
