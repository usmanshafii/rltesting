"""M4-02 to M4-05: baselines and evaluation. Each test skips until its task lands; replace the skip with the real test."""
import numpy as np
import pytest

from rl import contracts as C
from rl.baselines.pointing import PointingTracker
from rl.baselines.random_policy import RandomPolicy
from rl.baselines.raster import RasterPolicy, raster_pointings
from rl.env import SkyEnv
from rl.evaluation.bootstrap import two_level_bootstrap
from rl.evaluation.episodes import episode_set, episode_set_hash
from rl.evaluation.evaluate import evaluate, sweep_thresholds


# ============================================================================ M4-02 episode sets
def test_episode_set_hash_is_stable():
    specs = episode_set("pinned", list(range(5)))
    h = episode_set_hash(specs)
    assert h == episode_set_hash(episode_set("again", list(range(5))))
    assert h == episode_set_hash([s.to_dict() for s in specs])          # dicts and specs hash alike
    # pinned: the same value on every laptop (a change means the episode generator changed: a new env version)
    assert h == "eabb92e7bf4155bb98fd9f4460eb823f4e7831f7558851163dedc65c6618fe7d"
    assert episode_set_hash(episode_set("other", list(range(1, 6)))) != h


# ============================================================================ M4-03 baselines
@pytest.mark.parametrize("zoom", range(C.N_ZOOM))
def test_raster_pointings_cover_the_sector(zoom):
    from rl.baselines.pointing import coverage_of
    union = np.zeros(C.GRID_SHAPE, dtype=bool)
    for p in raster_pointings(zoom):
        union |= coverage_of(C.STUDENT_BANDS, zoom, p)
    assert union.all()


@pytest.mark.parametrize("zoom,dwell", [(0, 3), (1, 10), (2, 1)])
def test_raster_visits_every_cell_in_a_fixed_cycle(zoom, dwell):
    env = SkyEnv(compute_privileged=False)
    pol = RasterPolicy(zoom=zoom, dwell=dwell)
    spec = next(s for s in episode_set("raster", list(range(100))) if not s.drone_present)   # nothing ends it early
    obs, _ = env.reset(options={"episode_spec": spec})
    pointings, covs, zooms = [], [], []
    for _ in range(C.FROZEN["episode"]["max_steps"]):
        where = env.pointing
        a = pol(obs)
        assert pol.tracker.pointing in (None, where)                # read from coverage, never from the env
        obs, _, term, trunc, _ = env.step(a)
        pointings.append(env.pointing)
        covs.append(obs["coverage"] > 0.5)
        zooms.append(env.zoom)
        if term or trunc:
            break
    # after the start-up (zoom, localisation, first slews) the pointing sequence repeats with a fixed period
    start = 20
    seq = pointings[start:]
    period = next(p for p in range(1, len(seq) // 3) if seq[p:] == seq[:-p])
    assert set(zooms[start:]) == {zoom}                             # a fixed zoom
    cycle_cov = np.any(covs[start:start + period], axis=0)
    assert cycle_cov.all()                                          # every cell seen in every cycle
    assert set(pol.cycle) <= set(seq[:period])                      # every pointing of the cycle visited


def test_pointing_tracker_localises_from_any_start():
    env = SkyEnv(compute_privileged=False)
    for start in [(0, 0), (2, 11), (1, 6), (0, 7)]:
        obs, _ = env.reset(seed=3)
        env.pointing = start                                        # test-only: put the head somewhere else
        obs = env._obs() | {"coverage": env._coverage_union(env._bands_actor).astype(np.float32)}
        t = PointingTracker()
        t.update(obs)
        for _ in range(4):
            if t.pointing is not None and t.zoom == 0:
                break
            obs, *_ = env.step(t.steer((1, 6), 0))
            t.update(obs)
        assert t.pointing == env.pointing


def test_random_policy_is_seeded_per_episode():
    a, b = RandomPolicy(seed=7), RandomPolicy(seed=7)
    a.reset(11)
    b.reset(12)
    b.reset(11)
    assert [a({}) for _ in range(20)] == [b({}) for _ in range(20)]


@pytest.mark.parametrize("bands", ["student", "four"])
def test_bayes_search_looks_at_the_highest_posterior_cell(bands):
    from rl.baselines.bayes_search import BayesSearchPolicy
    from rl.env.sky_env import slew_toward
    env = SkyEnv(actor_bands=bands, compute_privileged=False)
    pol = BayesSearchPolicy(bands=bands)
    checked = 0
    for spec in episode_set("bayes", list(range(400, 404))):
        obs, _ = env.reset(options={"episode_spec": spec})
        done = False
        while not done:
            a = pol(obs)
            post = obs["evidence"].astype(float) + np.log(obs["since_look"].astype(float)
                                                          + 1.0 / C.FROZEN["observation"]["since_look_cap_steps"])
            assert post[pol.target] >= post.max() - 1e-9               # the target is a highest-posterior cell
            if pol.tracker.pointing is not None and env.zoom == pol.zoom:
                assert pol.tracker.pointing == env.pointing
                assert a == slew_toward(env.pointing, pol.target)      # and the head goes straight there
                checked += 1
            obs, _, te, tr, _ = env.step(a)
            done = te or tr
    assert checked > 100


def test_bayes_search_goes_to_planted_evidence():
    from rl.baselines.bayes_search import best_cell
    obs = {"evidence": np.zeros(C.GRID_SHAPE, np.float32), "since_look": np.ones(C.GRID_SHAPE, np.float32)}
    obs["evidence"][2, 9] = 3.0
    assert best_cell(obs, (0, 0)) == (2, 9)
    obs["evidence"][2, 9] = 0.0
    obs["since_look"][:] = 0.0
    obs["since_look"][0, 3] = 0.5
    assert best_cell(obs, (1, 1)) == (0, 3)
    obs["since_look"][:] = 1.0                                       # a tie: nearest to the pointing wins
    assert best_cell(obs, (1, 7)) == (1, 7)


# ============================================================================ M4-04 evaluation and bootstrap
def test_evaluation_reproduces_every_number():
    specs = episode_set("repro", list(range(200, 212)))
    r1 = evaluate(RandomPolicy(seed=1), specs, seed=1)
    r2 = evaluate(RandomPolicy(seed=1), list(reversed(specs))[::-1], seed=1)
    assert r1["rows"] == r2["rows"]
    assert repr(r1["metrics"]) == repr(r2["metrics"]) and repr(r1["by_class"]) == repr(r2["by_class"])
    assert r1["meta"]["config_hash"] == r2["meta"]["config_hash"]
    for row in r1["rows"]:
        assert row["episode_set_hash"] == episode_set_hash(specs) and row["threshold_A"] == r1["meta"]["threshold_A"]
        assert row["env_version"] == C.ENV_VERSION and row["seed"] == 1
    assert {row["obs_class"] for row in r1["rows"]} <= {"absent", "never", "dwell", "at_once"}
    assert r1["leak_test"]["status"] in ("PASS", "FAIL", "n/a")


def test_threshold_sweep_is_monotone_in_false_confirmations():
    A = C.FROZEN["confirmation"]["threshold_A"]
    ts = sweep_thresholds(A)
    assert len(ts) == C.FROZEN["evaluation"]["thresholds_sweep"] and ts[len(ts) // 2] == A
    specs = [s for s in episode_set("sweep", list(range(300, 340))) if not s.drone_present][:6]
    res = evaluate(RasterPolicy(), specs, sweep=True)
    fph = [p["false_per_hour"] for p in res["sweep"]]
    assert all(x >= y for x, y in zip(fph, fph[1:]))               # a higher A never confirms more falsely here


def test_bootstrap_recovers_a_planted_difference():
    rng = np.random.default_rng(0)
    planted = 0.10
    by_seed = {}
    for s in range(5):
        seed_effect = rng.normal(0, 0.02)
        base = rng.random(200) < 0.5
        better = rng.random(200) < 0.5 + planted + seed_effect
        by_seed[s] = (better.astype(float), base.astype(float))
    r = two_level_bootstrap(by_seed, n_boot=4000, seed=1)
    assert r["ci95"][0] < planted < r["ci95"][1]
    assert r["ci95"][0] > 0 and r["verdict"] == "shown"
    null = {s: (rng.random(200) < 0.5).astype(float) - (rng.random(200) < 0.5) for s in range(5)}
    r0 = two_level_bootstrap(null, n_boot=4000, seed=1)
    assert r0["ci95"][0] < 0 < r0["ci95"][1] and r0["verdict"] != "shown"
    assert two_level_bootstrap(by_seed, n_boot=500, seed=3) == two_level_bootstrap(by_seed, n_boot=500, seed=3)
