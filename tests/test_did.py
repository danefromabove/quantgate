import numpy as np
import pandas as pd
import pytest
from quantgate import staggered_did_att


def test_staggered_did_recovers_heterogeneous_dynamic_att():
    rng = np.random.default_rng(2026)
    n_units = 300
    times = np.array([1, 2, 3, 4, 5, 6])
    # Cohorts: 0 (never treated), 3, 5
    groups = np.repeat([0, 3, 5], repeats=100)
    unit_fe = rng.normal(0.0, 1.0, size=n_units)
    time_fe = np.array([0.0, 0.5, 1.0, 1.6, 2.1, 2.8])

    rows = []
    for i in range(n_units):
        g = groups[i]
        for j, t in enumerate(times):
            # Dynamic heterogeneous effect: cohort 3 gains +2.0 + 1.0*e; cohort 5 gains +0.5 + 0.5*e
            tau = 0.0
            if g == 3 and t >= 3:
                tau = 2.0 + 1.0 * (t - 3)
            elif g == 5 and t >= 5:
                tau = 0.5 + 0.5 * (t - 5)
            y = unit_fe[i] + time_fe[j] + tau + rng.normal(0.0, 0.3)
            rows.append({"unit": i, "time": t, "group": g, "y": y})

    df = pd.DataFrame(rows)
    res = staggered_did_att(df, "unit", "time", "group", "y", control_group="notyettreated", n_boot=200, seed=42)
    gt = res["group_time"]

    # Pre-trends near zero
    pre = gt[gt["event_time"] < 0]
    assert np.all(np.abs(pre["att"]) < 0.20), f"Pre-trends unexpectedly large:\n{pre}"

    # Check exact heterogeneous recovery
    att_3_3 = float(gt[(gt["group"] == 3) & (gt["time"] == 3)]["att"].iloc[0])
    att_3_6 = float(gt[(gt["group"] == 3) & (gt["time"] == 6)]["att"].iloc[0])
    att_5_5 = float(gt[(gt["group"] == 5) & (gt["time"] == 5)]["att"].iloc[0])
    assert abs(att_3_3 - 2.0) < 0.20
    assert abs(att_3_6 - 5.0) < 0.25
    assert abs(att_5_5 - 0.5) < 0.20

    # Overall true post-treatment weighted ATT:
    # cohort 3 has 4 post periods (2,3,4,5) * 100, cohort 5 has 2 post periods (0.5,1.0) * 100 -> mean = (14 + 1.5)/6 = 2.5833
    assert abs(res["overall_att"] - 2.5833) < 0.20


def test_staggered_did_covariates_nevertreated_and_errors():
    rng = np.random.default_rng(77)
    n_units = 200
    rows = []
    for i in range(n_units):
        g = 0 if i < 100 else 3
        x1 = rng.normal(1.0 if g == 3 else 0.0, 1.0)
        fe = rng.normal(0.0, 0.5)
        for t in (1, 2, 3, 4):
            tau = 1.5 if (g == 3 and t >= 3) else 0.0
            trend = (0.5 + 0.8 * x1) * t
            rows.append({"unit": i, "time": t, "group": g, "x1": x1, "y": fe + trend + tau + rng.normal(0, 0.2)})
    df = pd.DataFrame(rows)
    res = staggered_did_att(df, "unit", "time", "group", "y", covariates=["x1"], control_group="nevertreated", n_boot=80, seed=7)
    assert abs(res["overall_att"] - 1.5) < 0.25
    assert res["control_group"] == "nevertreated"

    with pytest.raises(ValueError, match="control_group"):
        staggered_did_att(df, "unit", "time", "group", "y", control_group="invalid")
    with pytest.raises(ValueError, match="balanced panel"):
        staggered_did_att(df.iloc[1:], "unit", "time", "group", "y")
    with pytest.raises(ValueError, match="No valid"):
        df_only_ctrl = df[df["group"] == 0].copy()
        staggered_did_att(df_only_ctrl, "unit", "time", "group", "y")
