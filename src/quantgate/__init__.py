"""quantgate: Validated econometric & overfitting guardrails for empirical finance."""

from .complexity_placebo import ma2_placebo_test
from .did import staggered_did_att
from .llm_debias import debiased_llm_ols
from .multiple_testing import empirical_bayes_fdr, hlz_adjust
from .pbo import cscv_pbo

__version__ = "0.1.0"
__all__ = [
    "__version__",
    "hlz_adjust",
    "empirical_bayes_fdr",
    "cscv_pbo",
    "ma2_placebo_test",
    "staggered_did_att",
    "debiased_llm_ols",
]
