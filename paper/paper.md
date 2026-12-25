---
title: "quantgate: A Validated Python Toolkit for Multiple-Testing, Backtest Overfitting, Complexity Placebos, Staggered DiD, and Debiased LLM-OLS in Empirical Finance"
tags:
  - Python
  - econometrics
  - quantitative finance
  - reproducibility
  - causal inference
  - backtest overfitting
authors:
  - name: Independent Researcher
    orcid: 0000-0000-0000-0000
    affiliation: 1
affiliations:
  - name: Independent Scholar, Vietnam
    index: 1
date: 25 December 2026
bibliography: paper.bib
---

# Summary

*Pre-submission draft — DO NOT SUBMIT to JOSS until this public GitHub repository reaches at least 6 months of transparent open development (first public release `v0.1.0`: 21 December 2026; earliest eligible submission ~21 June 2027) per JOSS policy.*

Empirical finance and systematic research rely on statistical diagnostics that guard against false discoveries, combinatorial overfitting, spurious predictive complexity, biased two-way fixed effects, and measurement error in machine-generated labels. `quantgate` unifies six peer-reviewed validation and inference estimators—paired with strict input validators and deterministic RFC 8259 JSON and Markdown scorecard exporters—inside a single, lightweight Python package built solely on `numpy` [@harris2020numpy], `scipy` [@virtanen2020scipy], `pandas` [@mckinney2010pandas], and `statsmodels` [@seabold2010statsmodels]. Every core routine is verified via deterministic Monte Carlo parameter-recovery and edge-case tests rather than smoke checks alone.

# Statement of Need

Researchers evaluating asset-pricing anomalies, trading rules, or market-structure reforms typically stitch together incompatible scripts across R packages, proprietary spreadsheets, and ad-hoc notebooks. That fragmentation creates three recurring failure modes: (1) selective testing without consistent multiple-hypothesis control [@harvey2016cross; @jensen2023replication], (2) silent overfitting when tuning candidate specifications or complex nonlinear models [@bailey2016pbo; @nagel2025complexity], and (3) invalid inference when applying naive two-way fixed effects to staggered policies [@bertrand2004did; @callaway2021did] or plugging uncalibrated large language model (LLM) annotations directly into econometric regressions [@ludwig2026llm].

`quantgate` addresses these gaps for both academic researchers and institutional model-validation teams by providing:

- **One consistent Python API** covering discovery control, backtest overfitting, placebo falsification, causal panel evaluation, and validation-sample LLM debiasing.
- **Minimal runtime footprint** requiring only the standard scientific Python stack (`>= 3.10`), avoiding heavyweight deep-learning or R-bridge dependencies.
- **Audit-ready serialization** emitting strict RFC 8259 JSON (`allow_nan=False`) and executive Markdown scorecards suitable for continuous integration (CI) pipelines and reproducible research packages.

# Software Architecture and Core Methods

All public estimators reside under `src/quantgate/` and share strict schema validation (`validate_returns_matrix` and `validate_panel_frame`) plus reporting utilities (`format_gate_summary`, `results_to_json`). Table 1 maps each exported function to its underlying econometric method.

| Function | Reference | Core Output |
|---|---|---|
| `hlz_adjust` | @harvey2016cross | BHY / Holm / Bonferroni adjusted $p$-values and $|t| > 3.0$ hurdle flags |
| `empirical_bayes_fdr` | @jensen2023replication | Spike-and-slab / Gaussian Empirical Bayes $\hat{\pi}_0$, local FDR, and discovery indicators |
| `cscv_pbo` | @bailey2016pbo | Combinatorially Symmetric Cross-Validation `PBO`, `P(OOS < 0)`, and allocation weight guidance |
| `ma2_placebo_test` | @nagel2025complexity | MA(2)-matched null simulation distribution, 95th percentile benchmark, and empirical $p$-value |
| `staggered_did_att` | @callaway2021did | Group-time $ATT(g, t)$, dynamic event-study averages, and simultaneous multiplier bootstrap bands |
| `debiased_llm_ols` | @ludwig2026llm | Rectified validation-sample OLS coefficient, sandwich standard errors, and Cohen's $\kappa$ |

Key methodological formulations include:

- **Multiple testing and shrinkage:** `hlz_adjust` implements Benjamini–Hochberg–Yekutieli (BHY) step-up adjustment alongside Holm and Bonferroni controls and flags test statistics exceeding the $|t| > 3.0$ discovery threshold [@harvey2016cross]. `empirical_bayes_fdr` estimates the null share $\hat{\pi}_0$ and posterior tail probabilities under a hierarchical spike-and-slab prior [@jensen2023replication].
- **Combinatorial overfitting:** `cscv_pbo` partitions a $T \times N$ strategy-return matrix into $S$ even submatrices, enumerates train/test splits (capped safely via deterministic sampling when $\binom{S}{S/2}$ is large), and measures the frequency with which the in-sample Sharpe winner falls below the out-of-sample median [@bailey2016pbo].
- **Complexity placebo testing:** `ma2_placebo_test` fits an MA(2) proxy process matching low-order autocorrelation structure and compares any user-supplied strategy metric against simulated null draws, separating genuine predictability from serial-correlation artifacts [@nagel2025complexity].
- **Staggered DiD with non-negative weights:** `staggered_did_att` computes outcome-regression-adjusted $ATT(g, t)$ cells using strictly non-negative cohort weights against either `notyettreated` or `nevertreated` controls, producing simultaneous confidence bands via Rademacher multiplier bootstrap draws over the influence functions [@callaway2021did].
- **Debiased LLM-OLS:** Given full-sample LLM labels $X_l$ ($N$ rows) and a random human-coded validation subset $X_g$ ($m$ rows), `debiased_llm_ols` solves the prediction-powered rectified normal equation:

$$\frac{1}{N} \sum_{i=1}^{N} \hat{\lambda} X_{l,i} (Y_i - X_{l,i}^\top \hat{\beta}) + \frac{1}{m} \sum_{i \in V} \left[ X_{g,i} (Y_i - X_{g,i}^\top \hat{\beta}) - \hat{\lambda} X_{l,i} (Y_i - X_{l,i}^\top \hat{\beta}) \right] = 0$$

eliminating attenuation and covariate-correlated bias induced by uncalibrated LLM annotations while reducing standard errors relative to validation-only estimation [@ludwig2026llm].

# Verification and Monte Carlo Validation

Automated verification runs across Python 3.11, 3.12, and 3.13 via GitHub Actions CI, supplemented by a wheel/sdist build and `twine check` packaging job. Test modules (`tests/*.py`) validate:

- Null calibration and signal recovery for `hlz_adjust`, `empirical_bayes_fdr`, and `ma2_placebo_test` under synthetic factor zoos and MA(2) noise series.
- Elevated `PBO` on pure-noise return matrices and rejection of near-zero-variance (`<= 1e-12`) columns in `validate_returns_matrix`.
- Unbiased dynamic $ATT(e)$ recovery on balanced staggered panels and explicit panel-balance validation errors.
- Bias removal and variance reduction of `debiased_llm_ols` under covariate- and residual-correlated LLM measurement error, plus `allow_nan=False` JSON serialization.

Local `pytest --cov=quantgate` runs confirm passing checks across all exported estimators and reporting utilities (see repository CI status for live logs).

# Research and Industry Use Cases

`quantgate` is actively used in two complementary workflows: (1) reproducible academic replication studies evaluating emerging-market structural reforms (for example, assessing survivorship-adjusted liquidity and foreign-flow responses across market-infrastructure migrations under multiple-testing control), and (2) automated pre-deployment model-validation audits inside quantitative research pipelines, producing SHA-256-provenanced Markdown, JSON, HTML, and PDF diagnostics with explicit go/no-go overfitting gates.

# AI Usage Disclosure

See `AI_DISCLOSURE.md` in the repository root for complete tool, scope, and human verification logs compliant with JOSS and COPE 2026 transparency policies. No generative AI tool is listed as an author.

# References
