# AI Usage Disclosure (JOSS & COPE 2026 Compliant)

This repository adheres to the *Journal of Open Source Software* (JOSS) and Committee on Publication Ethics (COPE) generative AI transparency guidelines.

- **Tools & versions used:** Google Antigravity IDE (`Gemini` model family, session `2026-12-21`).
- **Scope of AI assistance:** Initial software scaffolding, drafting modular Python implementations (`src/quantgate/*.py`), generating Monte Carlo test skeletons (`tests/*.py`), and drafting boilerplate documentation (`README.md`, `.github/workflows/ci.yml`, `paper/paper.md`).
- **Human verification & accountability:** All econometric specifications, estimator equations, null-hypothesis constructions, validation thresholds, and architectural decisions (`ADR-001`) are selected, reviewed, executed, and verified against Monte Carlo recovery tests by the human author(s). No generative AI tool is listed as an author.
- **Submission gate:** Prior to any future JOSS submission, this repository must maintain at least **6 months** of transparent public Git history (commits, issues, pull requests, releases) with documented human review.
- **Sprint 2 update (`2026-12-21`, `v0.2.0.dev0`):** Added input validation helpers (`src/quantgate/validation.py`), strict RFC 8259 JSON / Markdown scorecard exporters (`src/quantgate/reporting.py`), removed unused dead variables in `llm_debias.py`, and expanded unit/Monte Carlo edge-case test coverage across all modules (`pytest --cov=quantgate`). All changes verified locally under human-approved specification.
