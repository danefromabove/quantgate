---
title: "quantgate: A Validated Python Toolkit for Multiple-Testing, Backtest Overfitting, Complexity Placebos, Staggered DiD, and Debiased LLM-OLS in Empirical Finance"
tags:
  - Python
  - econometrics
  - quantitative finance
  - reproducibility
  - causal inference
authors:
  - name: Independent Researcher
    orcid: 0000-0000-0000-0000
    affiliation: 1
affiliations:
  - name: Independent Scholar, Vietnam
    index: 1
date: 21 December 2026
bibliography: paper.bib
---

# Summary

*Draft skeleton — DO NOT SUBMIT to JOSS until this public GitHub repository accumulates at least 6 months of transparent open development (commits, issues, pull requests, tagged releases) per JOSS 2025–2026 policy.*

`quantgate` consolidates five widely cited econometric and backtest-validation methods alongside a validation-sample debiasing estimator for LLM-annotated regressors into a single, dependency-minimal (`numpy`, `scipy`, `pandas`, `statsmodels`) Python package verified via Monte Carlo parameter-recovery tests.

# Statement of Need

Empirical finance and quantitative strategy research suffer from multiple-testing bias, combinatorial backtest overfitting, spurious ML complexity, negative-weight TWFE bias in staggered reforms, and non-classical measurement error when LLM labels are plugged directly into regressions. Existing tools scatter these diagnostics across disconnected notebooks and R/Python ecosystems. `quantgate` provides a unified, reproducible API tailored for independent researchers and institutional validation audits.

# AI Usage Disclosure

See `AI_DISCLOSURE.md` in the repository root. Complete tool/version disclosures and human verification logs will be finalized prior to submission.
