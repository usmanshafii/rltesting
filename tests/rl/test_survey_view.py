"""Optional survey view of the privileged cameras (SkyEnv(privileged_view="survey")): it covers every cell every
step and never changes what the student sees or confirms."""
import numpy as np

from rl import contracts as C
from rl.env import SkyEnv


def test_survey_tiles_cover_every_cell_once():
    env = SkyEnv(privileged_view="survey")
    for band, tiles in env._survey.items():
        total = sum(cells.astype(int) for _, cells in tiles)
        assert (total == 1).all(), band


def test_survey_does_not_change_the_student_stream():
    a, b = SkyEnv(privileged_view="head"), SkyEnv(privileged_view="survey")
    oa, _ = a.reset(seed=90_010)
    ob, ib = b.reset(seed=90_010)
    rng = np.random.default_rng(0)
    for _ in range(300):
        act = int(rng.integers(C.N_ACTIONS))
        oa, ra, ta, tra, _ = a.step(act)
        ob, rb, tb, trb, ib = b.step(act)
        for k in C.STUDENT_OBS_KEYS:
            assert np.array_equal(oa[k], ob[k])
        assert ra == rb
        assert (b.pointing, b.zoom) == (a.pointing, a.zoom)
        if ta or tra:
            break
    assert (ib["privileged"]["coverage_mwir"] == 1).all()
