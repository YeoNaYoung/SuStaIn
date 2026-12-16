import numpy as np
import pandas as pd

from strucsustain.posthoc import stats
from strucsustain.sustain.config import Config
from strucsustain.sustain.data import wscore_normalize


def test_wscore_controls_are_standardised_and_atrophy_is_positive():
    rng = np.random.default_rng(0)
    n = 400
    age = rng.normal(70, 8, n)
    label = np.where(np.arange(n) < 200, 0, 2)
    vol = 5000 - 20 * (age - 70) + rng.normal(0, 100, n) - 300 * (label == 2)
    cfg = Config({"features": [{"name": "v"}], "labels": {"control_value": 0, "disease_value": 2},
                  "normalization": {"sign_convention": "atrophy_positive"}}, base_dir=".")
    z, qc = wscore_normalize(cfg, pd.DataFrame({"v": vol}), pd.Series(label), pd.DataFrame({"age": age}))
    ctrl = z["v"][label == 0]
    assert abs(ctrl.mean()) < 1e-9 and abs(ctrl.std() - 1) < 1e-9
    assert qc[0]["flipped"] and z["v"][label == 2].mean() > 2


def test_cliffs_delta_bounds():
    assert stats.cliffs_delta([1, 2, 3], [4, 5, 6]) == 1.0
    assert stats.cliffs_delta([4, 5, 6], [1, 2, 3]) == -1.0
    assert stats.cliffs_delta([1, 2], [1, 2]) == 0.0


def test_holm_matches_hand_calculation():
    assert np.allclose(stats.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


def test_onset_stage_is_earlier_when_impairment_starts_earlier():
    stage = np.repeat(np.arange(0, 31), 20).astype(float)
    early = np.where(stage >= 5, -2.0, 0.0)
    late = np.where(stage >= 15, -2.0, 0.0)
    kw = dict(n_events=30, bandwidth=1.0)
    assert stats.onset_stage(stage, early, **kw) < stats.onset_stage(stage, late, **kw)


def test_bootstrap_is_reproducible():
    x = np.arange(50.0)
    a = stats.bootstrap(lambda i: x[i].mean(), 50, 100, seed=1)
    b = stats.bootstrap(lambda i: x[i].mean(), 50, 100, seed=1)
    assert np.array_equal(a, b)
