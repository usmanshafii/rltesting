"""M4-05: the episode viewer / demo simulator (rl/evaluation/viewer.py, rl/evaluation/demo_policies.py)."""
import csv

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PIL import Image  # noqa: E402

from rl import contracts as C  # noqa: E402
from rl.baselines.bayes_search import BayesSearchPolicy  # noqa: E402
from rl.baselines.raster import RasterPolicy  # noqa: E402
from rl.env.scenario import sample_episode_spec  # noqa: E402
from rl.evaluation import demo_policies as D  # noqa: E402
from rl.evaluation import viewer as V  # noqa: E402
from rl.evaluation.evaluate import evaluate  # noqa: E402

SEEDS = (91_001, 91_003, 91_010)


@pytest.fixture(scope="module")
def logs():
    spec = sample_episode_spec(SEEDS[0], "train")
    return [V.record_episode(RasterPolicy(), spec), V.record_episode(BayesSearchPolicy(), spec)]


@pytest.mark.parametrize("make", [RasterPolicy, BayesSearchPolicy])
def test_replay_ends_as_in_the_evaluation_runner(make):
    """The viewer turns the privileged cameras on to draw them; that must not change the student's episode."""
    rows = evaluate(make(), [sample_episode_spec(s, "train") for s in SEEDS])["rows"]
    for s, row in zip(SEEDS, rows):
        o = V.record_episode(make(), s)["outcome"]
        assert (o["correct"], o["steps"], o["false_confirmations"]) == (row["correct"], row["steps"],
                                                                         row["false_confirmations"])
        assert o["ret"] == pytest.approx(row["ret"], abs=1e-9)


def test_log_contents(logs):
    log = logs[0]
    st = log["steps"]
    assert st[0]["t"] == 0 and st[-1]["t"] == log["outcome"]["steps"]
    for s in st:
        assert np.asarray(s["evidence"]).shape == C.GRID_SHAPE
        assert set(s["priv"]) == set(C.PRIVILEGED_BANDS)
        assert set(s["pd_now"]) == set(C.BANDS) == set(s["pd_best"])
        assert all(0.0 <= s["pd_now"][b] <= s["pd_best"][b] + 1e-9 for b in C.BANDS)   # best zoom >= now
        if s["drone"]["in_sector"]:
            assert s["drone"]["cell"] is not None
    assert any(s["target"] is not None for s in st[1:])                                # raster exposes its target


def test_log_round_trip(tmp_path, logs):
    p = tmp_path / "ep.json"
    V.save_log(logs, p)
    back = V.load_log(p)
    assert [l["outcome"] for l in back] == [l["outcome"] for l in logs]
    assert back[1]["steps"][-1] == logs[1]["steps"][-1]


def test_save_gif_html_png(tmp_path, logs):
    g = tmp_path / "ep.gif"
    V.save_gif(logs, str(g), stride=25, fps=10)
    im = Image.open(g)
    assert im.n_frames == len(set(V.frame_steps(logs, 25, fps=10)))
    h = V.save_animation(logs, tmp_path / "ep.html", stride=50)
    assert "data:image/jpeg;base64" in h.read_text()
    p = V.save_animation(logs[:1], tmp_path / "ep.png", at_step=3)
    assert Image.open(p).size[0] > 300


def test_fast_frames_match_a_full_redraw(logs):
    """Blitting draws only the changing artists over a cached background; it must give the full figure."""
    import matplotlib.pyplot as plt
    r = V.FastRenderer(logs, dpi=50)
    fast = np.asarray(r.frame(40), dtype=int)
    r.close()
    fig, update = V.build_figure(logs, dpi=50)
    for a in update(40):
        a.set_animated(False)
    fig.canvas.draw()
    full = np.asarray(fig.canvas.buffer_rgba())[..., :3].astype(int)
    plt.close(fig)
    assert fast.shape == full.shape
    assert np.mean(np.abs(fast - full) > 40) < 0.01                    # drawing order differs only in a few pixels


def test_make_policy_names_and_stand_ins(tmp_path):
    assert D.make_policy("raster").label.startswith("Raster")
    assert D.make_policy("My label=bayes2").label == "My label"
    assert D.make_policy("bayes4").bands == "four"
    p = D.make_policy("ppo:no_such_run_s9", [tmp_path], fallback="bayes2")
    assert p.label.startswith("STAND-IN") and "not found" in p.note
    with pytest.raises(FileNotFoundError):
        D.make_policy("ppo:no_such_run_s9", [tmp_path])
    with pytest.raises(ValueError):
        D.make_policy("nonsense")


def test_stand_in_reads_info_but_confirms_on_student_evidence():
    log = V.record_episode(D.PrivilegedHintStandIn(), SEEDS[0])
    assert log["actor_bands"] == "student" and log["label"].startswith("STAND-IN")


def _write(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def test_story_episodes_rank_and_leave_out_drones_without_photons(tmp_path):
    def row(ep, cls, correct, present=True, rng=3000.0, false=0):
        return dict(episode_seed=ep, drone_present=present, obs_class=cls, correct=correct, false_confirmations=false,
                    range_at_confirmation_m=rng if correct else "")
    for s in (1, 2):
        _write(tmp_path / f"good_s{s}_test.csv", [row(1, "dwell", True), row(2, "never", True), row(3, "at_once", s == 1),
                                                  row(4, "dwell", True), row(5, "absent", False, False)])
        _write(tmp_path / f"plain_s{s}_test.csv", [row(1, "dwell", False), row(2, "never", False),
                                                   row(3, "at_once", False), row(4, "dwell", True),
                                                   row(5, "absent", False, False, false=2)])
    got = D.story_episodes("good", "plain", n=5, results_dir=tmp_path)
    assert [d["episode_seed"] for d in got] == [1, 3]                  # 2 has no photons, 4 has no gap
    assert got[0]["better_rate"] == 1.0 and got[0]["worse_rate"] == 0.0
    free = D.story_episodes("good", "plain", results_dir=tmp_path, drone=False)
    assert [d["episode_seed"] for d in free] == [5]


def test_trained_checkpoint_plays_like_the_evaluation_runner(tmp_path):
    """A saved ppo_vec student loads by tag and gives the evaluation runner's episode (skips without the PPO code)."""
    torch = pytest.importorskip("torch")
    ppo_vec = pytest.importorskip("rl.agents.ppo_vec")
    torch.manual_seed(0)
    cfg = ppo_vec.VecPPOConfig(seed=3, threshold_a=float(C.FROZEN["confirmation"]["threshold_A"]))
    model = ppo_vec.ScaledActorCritic(ppo_vec.actor_layout(cfg.actor_inputs), ppo_vec.critic_layout(cfg.critic_variant),
                                      cfg.threshold_a, ppo_vec.n_decisions(cfg.action_space), cfg.hidden_dim, cfg.arch)
    ppo_vec.save(model, cfg, str(tmp_path / "f_symmetric_s3" / "model.pt"))
    pol = D.make_policy("ppo:f_symmetric_s3", [tmp_path])
    assert isinstance(pol, D.TrainedStudent) and "Plain PPO" in pol.label and D.arm_of(pol) == "f_symmetric"
    ref = ppo_vec.StudentPolicy(model, greedy=True, seed=cfg.seed, action_repeat=cfg.action_repeat,
                                action_space=cfg.action_space)
    row = evaluate(ref, [sample_episode_spec(SEEDS[1], "train")])["rows"][0]
    o = V.record_episode(pol, SEEDS[1])["outcome"]
    assert (o["correct"], o["steps"]) == (row["correct"], row["steps"])
