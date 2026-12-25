# Changelog

All notable changes to `quantgate` are documented in this file.

## `0.2.0` — 2026-12-25

- Added input validation helpers (`validate_returns_matrix`, `validate_panel_frame`) with near-zero variance guards (`<= 1e-12`).
- Added strict RFC 8259 JSON (`results_to_json`) and Markdown scorecard (`format_gate_summary`) exporters.
- Removed unused dead code in `llm_debias.py` and expanded Monte Carlo and edge-case test coverage.
- Finalized JOSS manuscript (`paper/paper.md`) and verified bibliography (`paper/paper.bib`) *(held locally until the 6-month open-development gate ~2027-06-21)*.
- Added PyPI Trove classifiers, project URLs, CI `packaging` verification job (`build` + `twine check`), and `tests/test_package_metadata.py`.

## `0.1.0` — 2026-12-21

- Initial public MIT release initiating the 6-month open development clock for JOSS.
- Core estimators: `hlz_adjust`, `empirical_bayes_fdr`, `cscv_pbo`, `ma2_placebo_test`, `staggered_did_att`, and `debiased_llm_ols`.
- GitHub Actions CI matrix across Python `3.11`, `3.12`, and `3.13`.
