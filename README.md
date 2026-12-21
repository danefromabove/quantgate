# quantgate

Validated Python toolkit implementing five core empirical-finance validation gates plus validation-sample LLM debiasing:

1. **Multiple-Testing Control (`hlz_adjust`, `empirical_bayes_fdr`)** — Harvey, Liu & Zhu (2016) BHY/Holm/Bonferroni adjustments & Jensen, Kelly & Pedersen (2023) hierarchical Empirical Bayes FDR.
2. **Probability of Backtest Overfitting (`cscv_pbo`)** — Combinatorially Symmetric Cross-Validation (Bailey, Borwein, López de Prado & Zhu 2016).
3. **Complexity Placebo Test (`ma2_placebo_test`)** — MA(2)-matched null simulation check (inspired by Nagel 2025).
4. **Staggered Difference-in-Differences (`staggered_did_att`)** — Group-time `ATT(g, t)`, dynamic event-study weights (strictly non-negative), and Rademacher multiplier bootstrap simultaneous bands (Callaway & Sant'Anna 2021).
5. **Debiased LLM-OLS (`debiased_llm_ols`)** — Validation-sample rectified OLS correcting non-classical covariate-correlated LLM measurement error (Ludwig, Mullainathan & Rambachan, *Annual Review of Economics*, 2026).

## Install & Test

```bash
pip install -e ".[dev]"
pytest -v
```

## License & Disclosure

- Licensed under **MIT**.
- See [`AI_DISCLOSURE.md`](AI_DISCLOSURE.md) for JOSS/COPE 2026 generative AI disclosure and human verification standards.
