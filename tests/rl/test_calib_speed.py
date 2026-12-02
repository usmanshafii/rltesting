"""CR-M1-02: the fast scalar paths in CalibratedSensorModel give the same numbers as the general ones."""
import math

import numpy as np
from scipy.special import expit

from rl import contracts as C
from rl.calib import CalibratedSensorModel
from rl.calib.fit_dprime import predict_dprime
from rl.calib.score_model import pd_from_dprime
from rl.env.scenario import sample_episode_spec


def _reference_dprime(m, band, size, spec):
    """The pre-CR-M1-02 formula: full feature vector at every call."""
    if size == 0:
        return 0.
    base = "mwir" if band == "mwir_shared" else band
    d = predict_dprime(m.model, base, m._features(size, spec))
    d *= math.exp(m._effects[base]) * min(size, 1.) ** 2
    return d / (1 + m._plume_ratio) if band == "mwir_shared" else d


def test_cached_linear_dprime_matches_full_features():
    m = CalibratedSensorModel()
    sizes = [0., .05, .5, 1., math.e, 7.3, 40., 400.]
    n = 0
    for seed in range(400):
        spec = sample_episode_spec(seed)
        if spec.engine != "hot":
            continue
        m.begin_episode(spec, np.random.default_rng(seed))
        for b in C.MODELLED_BANDS:
            for s in sizes:
                ref = _reference_dprime(m, b, s, spec)
                assert math.isclose(m.dprime(b, s, spec), ref, rel_tol=1e-13, abs_tol=0.)
        n += 1
        if n == 60:
            break
    assert n == 60


def test_scalar_logistic_matches_expit():
    a, b = C.FROZEN["detector"]["logistic_a"], C.FROZEN["detector"]["logistic_b"]
    for d in np.geomspace(1e-300, 1e300, 2001):
        assert math.isclose(pd_from_dprime("lwir", float(d)), float(expit(a + b * math.log(d))),
                            rel_tol=1e-14, abs_tol=1e-300)
