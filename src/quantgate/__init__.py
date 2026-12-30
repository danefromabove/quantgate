"""quantgate: Validated econometric & overfitting guardrails for empirical finance."""

from .complexity_placebo import ma2_placebo_test
from .did import staggered_did_att
from .llm_debias import debiased_llm_ols
from .multiple_testing import empirical_bayes_fdr, hlz_adjust
from .pbo import cscv_pbo
from .reporting import format_gate_summary, results_to_json
from .sharpe_inference import (
    deflated_sharpe,
    lo_annualisation_factor,
    lo_sharpe_se_hac,
    probabilistic_sharpe,
    sharpe_variance,
)
from .validation import validate_panel_frame, validate_returns_matrix

__version__ = "0.2.0"
__all__ = [
    "__version__",
    "hlz_adjust",
    "empirical_bayes_fdr",
    "sharpe_variance",
    "probabilistic_sharpe",
    "deflated_sharpe",
    "lo_annualisation_factor",
    "lo_sharpe_se_hac",
    "cscv_pbo",
    "ma2_placebo_test",
    "staggered_did_att",
    "debiased_llm_ols",
    "validate_returns_matrix",
    "validate_panel_frame",
    "format_gate_summary",
    "results_to_json",
]
