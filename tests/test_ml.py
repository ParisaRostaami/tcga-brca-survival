import numpy as np
import pandas as pd
from sksurv.util import Surv

from brca_survival import ml


def synthetic(n=400, seed=3):
    rng = np.random.default_rng(seed)
    x = pd.DataFrame({"age": rng.normal(0, 1, n), "noise": rng.normal(0, 1, n)})
    t = rng.exponential(1 / (0.02 * np.exp(1.0 * x["age"])))
    c = rng.uniform(0, 120, n)
    y = Surv.from_arrays(t <= c, np.minimum(t, c))
    return x, y


def test_kaplan_meier_baseline_has_no_discrimination():
    x, y = synthetic()
    m = ml.evaluate_fold(ml.KaplanMeierBaseline(), x[:300], y[:300], x[300:], y[300:])
    assert m["harrell_c"] == 0.5
    assert 0 < m["ibs"] < 0.25


def test_informative_covariate_is_found_and_beats_baseline():
    x, y = synthetic()
    est = ml.make_pipeline(ml.CoxnetCV(penalty_factor=np.array([0.0, 1.0])))
    m = ml.evaluate_fold(est, x[:300], y[:300], x[300:], y[300:])
    base = ml.evaluate_fold(ml.KaplanMeierBaseline(), x[:300], y[:300], x[300:], y[300:])
    assert m["harrell_c"] > 0.65
    assert m["ibs"] < base["ibs"]
