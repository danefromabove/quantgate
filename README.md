# quantgate

[![CI](https://github.com/danefromabove/quantgate/actions/workflows/ci.yml/badge.svg)](https://github.com/danefromabove/quantgate/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10–3.13](https://img.shields.io/badge/python-3.10--3.13-informational.svg)](pyproject.toml)

Validated, dependency-minimal Python toolkit (`numpy`, `scipy`, `pandas`, `statsmodels`) unifying five core empirical-finance validation gates plus validation-sample LLM debiasing and audit-ready reporting.

## Core Modules

| Gate | Function(s) | Method / Reference |
|---|---|---|
| **1 — Multiple Testing** | `hlz_adjust`, `empirical_bayes_fdr` | Harvey, Liu & Zhu (2016) BHY/Holm/Bonferroni; Jensen, Kelly & Pedersen (2023) spike-and-slab EB-FDR |
| **2 — Backtest Overfitting** | `cscv_pbo` | Combinatorially Symmetric Cross-Validation `PBO` (Bailey, Borwein, López de Prado & Zhu 2016) |
| **3 — Complexity Placebo** | `ma2_placebo_test` | MA(2)-matched null simulation placebo check (inspired by Nagel 2025) |
| **4 — Staggered DiD** | `staggered_did_att` | Group-time `ATT(g, t)`, non-negative weights, Rademacher multiplier bootstrap bands (Callaway & Sant'Anna 2021) |
| **5 — Debiased LLM-OLS** | `debiased_llm_ols` | Validation-sample rectified OLS correcting non-classical LLM error (Ludwig, Mullainathan & Rambachan 2026) |
| **Validation & Reporting** | `validate_returns_matrix`, `validate_panel_frame`, `format_gate_summary`, `results_to_json` | Near-zero variance guards (`<= 1e-12`), Markdown scorecards, strict RFC 8259 JSON (`allow_nan=False`) |

## Install & Test

```bash
pip install -e ".[dev]"
pytest -v
```

## Quickstart

```python
import numpy as np
import pandas as pd
from quantgate import (
    cscv_pbo,
    debiased_llm_ols,
    empirical_bayes_fdr,
    format_gate_summary,
    hlz_adjust,
    ma2_placebo_test,
    results_to_json,
    staggered_did_att,
)

rng = np.random.default_rng(42)

# 1. Multiple testing & Empirical Bayes shrinkage
t_stats = rng.normal(0, 1, size=25)
t_stats[0] = 4.2
se = np.full(25, 0.15)
hlz = hlz_adjust(t_stats, method="bhy", alpha=0.05)
eb = empirical_bayes_fdr(t_stats * se, se, fdr_level=0.05, prior="spike_slab")

# 2. Backtest overfitting (CSCV / PBO) & MA(2) placebo
returns_mat = rng.normal(0, 0.01, size=(240, 10))
pbo = cscv_pbo(returns_mat, n_submatrices=8, metric="sharpe", seed=42)
placebo = ma2_placebo_test(
    returns_mat[:, 0],
    lambda x: float(np.mean(np.sign(x[:-1]) * x[1:]) / np.std(np.sign(x[:-1]) * x[1:], ddof=1)),
    n_boot=80,
    seed=42,
)

# 3. Staggered DiD & Debiased LLM-OLS
panel = pd.DataFrame([
    {"unit": u, "time": t, "group": (0 if u < 20 else 3), "y": (1.0 if (u >= 20 and t >= 3) else 0.0) + rng.normal(0, 0.2)}
    for u in range(40) for t in range(1, 5)
])
did = staggered_did_att(panel, "unit", "time", "group", "y", n_boot=100, seed=42)

x_true = rng.normal(size=300)
y = 0.5 + 1.5 * x_true + rng.normal(0, 0.5, size=300)
x_gold = np.where(np.arange(300) < 80, x_true, np.nan)
llm = debiased_llm_ols(pd.DataFrame({"y": y, "x_llm": x_true + rng.normal(0, 0.6, size=300), "x_gold": x_gold}), "y", "x_llm", "x_gold")

results = {"hlz": hlz, "eb_fdr": eb, "pbo": pbo, "placebo": placebo, "did": did, "llm_debias": llm}
print(format_gate_summary(results))
json_str = results_to_json(results)
```

## Paper, Citation & License

- **JOSS draft manuscript:** [`paper/paper.md`](paper/paper.md) and [`paper/paper.bib`](paper/paper.bib) *(not to be submitted prior to the 6-month open-development gate ~2027-06-21)*.
- **Citation metadata:** [`CITATION.cff`](CITATION.cff) · **Changes:** [`CHANGELOG.md`](CHANGELOG.md)
- **License:** **MIT** ([`LICENSE`](LICENSE)).
- **AI Disclosure:** [`AI_DISCLOSURE.md`](AI_DISCLOSURE.md) (JOSS & COPE 2026 compliant).
