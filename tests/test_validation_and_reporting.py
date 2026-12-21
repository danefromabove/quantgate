import json
import numpy as np
import pandas as pd
import pytest

from quantgate import (
    cscv_pbo,
    debiased_llm_ols,
    empirical_bayes_fdr,
    format_gate_summary,
    hlz_adjust,
    ma2_placebo_test,
    results_to_json,
    staggered_did_att,
    validate_panel_frame,
    validate_returns_matrix,
)


def test_validate_returns_matrix_accepts_df_and_rejects_bad_inputs():
    rng = np.random.default_rng(1)
    df = pd.DataFrame(rng.normal(0, 0.01, size=(30, 3)), columns=["s1", "s2", "s3"])
    mat = validate_returns_matrix(df, min_obs=20, min_strategies=2)
    assert mat.shape == (30, 3)

    with pytest.raises(ValueError, match="2D"):
        validate_returns_matrix(np.zeros(30))
    with pytest.raises(ValueError, match="observations"):
        validate_returns_matrix(df.iloc[:5], min_obs=20)
    with pytest.raises(ValueError, match="strategies"):
        validate_returns_matrix(df[["s1"]], min_strategies=2)

    bad_nan = df.copy()
    bad_nan.iloc[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        validate_returns_matrix(bad_nan)

    bad_zero = df.copy()
    bad_zero["s2"] = 0.01
    with pytest.raises(ValueError, match="Zero-variance"):
        validate_returns_matrix(bad_zero)


def test_validate_panel_frame_checks_structure():
    df = pd.DataFrame([
        {"u": 1, "t": 1, "g": 0, "y": 1.0, "x": 0.5},
        {"u": 1, "t": 2, "g": 0, "y": 1.2, "x": 0.5},
        {"u": 2, "t": 1, "g": 2, "y": 2.0, "x": 1.0},
        {"u": 2, "t": 2, "g": 2, "y": 3.0, "x": 1.0},
    ])
    info = validate_panel_frame(df, "u", "t", "g", "y", covariates=["x"])
    assert info["is_balanced"] is True
    assert info["n_units"] == 2 and info["n_times"] == 2
    assert info["treated_cohorts"] == [2]
    assert info["has_never_treated"] is True

    with pytest.raises(ValueError, match="non-empty"):
        validate_panel_frame(df.iloc[:0], "u", "t", "g", "y")
    with pytest.raises(ValueError, match="Missing required"):
        validate_panel_frame(df.drop(columns=["x"]), "u", "t", "g", "y", covariates=["x"])
    with pytest.raises(ValueError, match="Duplicate"):
        validate_panel_frame(pd.concat([df, df.iloc[:1]]), "u", "t", "g", "y")
    df_na = df.copy()
    df_na.loc[0, "y"] = np.nan
    with pytest.raises(ValueError, match="Outcome"):
        validate_panel_frame(df_na, "u", "t", "g", "y")
    df_xna = df.copy()
    df_xna.loc[0, "x"] = np.nan
    with pytest.raises(ValueError, match="Covariate"):
        validate_panel_frame(df_xna, "u", "t", "g", "y", covariates=["x"])


def test_results_to_json_and_format_gate_summary():
    rng = np.random.default_rng(7)
    t_stats = np.array([0.1, 0.2, 4.5, -0.3])
    hlz = hlz_adjust(t_stats, method="bhy")
    eb = empirical_bayes_fdr(t_stats * 0.1, np.full(4, 0.1))
    ret = rng.normal(0.0, 0.01, size=(60, 4))
    pbo = cscv_pbo(ret, n_submatrices=6, metric="sharpe")
    placebo = ma2_placebo_test(ret[:, 0], lambda x: float(np.mean(x)), n_boot=30, seed=7)

    rows = []
    for u in range(40):
        g = 0 if u < 20 else 3
        for t in range(1, 5):
            rows.append({"u": u, "t": t, "g": g, "y": (1.0 if (g == 3 and t >= 3) else 0.0) + rng.normal(0, 0.1)})
    did = staggered_did_att(pd.DataFrame(rows), "u", "t", "g", "y", n_boot=40, seed=7)

    n, m = 120, 40
    xt = rng.normal(size=n)
    y = 1.0 + 1.5 * xt + rng.normal(0, 0.5, size=n)
    xl = xt + rng.normal(0, 0.5, size=n)
    xg = np.full(n, np.nan)
    xg[:m] = xt[:m]
    llm = debiased_llm_ols(pd.DataFrame({"y": y, "xl": xl, "xg": xg}), "y", "xl", "xg")

    bundle = {
        "hlz": hlz,
        "eb_fdr": eb,
        "pbo": pbo,
        "placebo": placebo,
        "did": did,
        "llm_debias": llm,
        "non_finite_edge": float("inf"),
        "tuple_edge": (np.int64(1), np.bool_(True), pd.Series([1.0, float("nan")])),
    }
    raw_json = results_to_json(bundle)
    parsed = json.loads(raw_json)
    assert parsed["non_finite_edge"] is None
    assert parsed["tuple_edge"][0] == 1 and parsed["tuple_edge"][1] is True and parsed["tuple_edge"][2][1] is None
    assert isinstance(parsed["did"]["event_study"], list)

    md = format_gate_summary(bundle, title="Full Scorecard")
    for token in ["Full Scorecard", "Gate 1", "Gate 2", "Gate 3", "Gate 4", "Gate 5", "LLM Measurement Debias"]:
        assert token in md

    empty_md = format_gate_summary({})
    assert "No validation gate results supplied" in empty_md
