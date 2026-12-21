# AGENTS.md — `quantgate` Repository Rules

- Strictly public open-source library (MIT license). ZERO proprietary data, client NDA info, `.env`, or PDF files.
- Every estimator change in `src/quantgate/` MUST pass Monte Carlo parameter-recovery tests in `tests/` (`pytest -q`).
- Record any AI-assisted coding/writing scope in `AI_DISCLOSURE.md`.
- Work on `dev/*` branches (`<= 400` core diff lines per PR). Never `git push --force` or push without running `pre_push_guard.py` and receiving explicit human approval.
