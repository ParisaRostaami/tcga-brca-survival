import numpy as np
import pandas as pd

from brca_survival import cox


def synthetic(n=600, seed=1):
    """Exponential survival with a known hazard ratio of 2 for stage III."""
    rng = np.random.default_rng(seed)
    stage = rng.choice(["I", "II", "III"], n)
    subtype = rng.choice(["LumA", "LumB", "Her2", "Basal", "Normal-like"], n)
    rate = 0.01 * np.where(stage == "III", 2.0, 1.0)
    t = rng.exponential(1 / rate)
    c = rng.uniform(0, 150, n)
    return pd.DataFrame(
        {
            "age": rng.normal(58, 12, n),
            "stage": pd.Categorical(stage, ["I", "II", "III"]),
            "subtype": pd.Categorical(subtype, ["LumA", "LumB", "Her2", "Basal", "Normal-like"]),
            "os_time": np.minimum(t, c),
            "os_event": (t <= c).astype(int),
        }
    )


def test_design_reference_levels():
    x = cox.design(synthetic(50), "os")
    assert "stage_I" not in x and "subtype_LumA" not in x
    assert {"stage_II", "stage_III", "subtype_Basal", "age_10y", "T", "E"} <= set(x.columns)


def test_recovers_known_hazard_ratio():
    x = cox.design(synthetic(), "os")
    t = cox.hazard_table(cox.fit(x), "os").set_index("term")
    hr = t.loc["Stage III vs I", "HR"]
    assert 1.5 < hr < 2.7
    assert t.loc["Stage III vs I", "CI_low"] < 2 < t.loc["Stage III vs I", "CI_high"]
