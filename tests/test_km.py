import numpy as np
import pandas as pd

from brca_survival import km


def test_median_followup_reverse_km():
    # everyone censored at 10, 20, 30 -> reverse KM median is 20
    df = pd.DataFrame({"os_time": [10.0, 20.0, 30.0], "os_event": [0, 0, 0]})
    assert km.median_followup(df) == 20.0


def test_logrank_detects_clear_difference():
    rng = np.random.default_rng(0)
    n = 200
    df = pd.DataFrame(
        {
            "os_time": np.r_[rng.exponential(10, n), rng.exponential(40, n)],
            "os_event": 1,
            "grp": ["a"] * n + ["b"] * n,
        }
    )
    assert km.logrank(df, "os", "grp") < 1e-6


def test_survival_at_horizon():
    df = pd.DataFrame(
        {"os_time": [5.0, 15.0, 25.0, 35.0], "os_event": [1, 0, 1, 0], "grp": ["x"] * 4}
    )
    out = km.survival_at(df, "os", "grp", 30)
    # S(30) = (3/4) * (1/2) = 0.375
    assert out.loc[0, "surv_30m"] == 0.375
    assert out.loc[0, "events"] == 2
