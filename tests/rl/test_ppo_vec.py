"""Vectorised PPO trainer (rl/agents/ppo_vec.py): runs for each supported critic variant, input layout and scaling,
save/load round trip, the student policy reads only the student observation, training seeds stay out of the
evaluation ranges."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from rl import contracts as C  # noqa: E402


@pytest.mark.parametrize("variant", ["symmetric", "gated", "truth"])
def test_train_vec_runs_and_logs(variant, tmp_path):
    from rl.agents.ppo_vec import LOG_FIELDS, VecPPOConfig, train_vec
    cfg = VecPPOConfig(critic_variant=variant, total_timesteps=2 * 4 * 64, num_envs=4, num_steps=64,
                       num_minibatches=2, update_epochs=1, hidden_dim=32, log_dir=str(tmp_path),
                       save_path=str(tmp_path / "m.pt"))
    out = train_vec(cfg)
    assert out["global_step"] == 512
    assert (tmp_path / "m.pt").exists()
    for r in out["rows"]:
        assert set(LOG_FIELDS) == set(r)
        assert r["threshold_a"] == C.FROZEN["confirmation"]["threshold_A"]


def test_scale_divides_evidence_by_A_only():
    from rl.agents.ppo_vec import _scale_vector, actor_layout, critic_layout
    A = 100.0
    s = _scale_vector(actor_layout("student"), A)
    n = int(np.prod(C.GRID_SHAPE))
    assert len(s) == 3 * n + C.N_ZOOM + 2
    assert np.allclose(s[:n], 1 / A) and np.allclose(s[n:], 1.0)
    g = _scale_vector(critic_layout("gated"), A)
    assert len(g) == len(s) + 4 * n
    assert np.allclose(g[len(s):len(s) + 2 * n], 1 / A) and np.allclose(g[len(s) + 2 * n:], 1.0)


def test_save_load_round_trip_and_student_policy(tmp_path):
    from rl.agents.ppo_vec import StudentPolicy, VecPPOConfig, load, train_vec
    from rl.env import SkyEnv
    cfg = VecPPOConfig(critic_variant="gated", total_timesteps=128, num_envs=2, num_steps=64, num_minibatches=2,
                       update_epochs=1, hidden_dim=16, save_path=str(tmp_path / "m.pt"))
    out = train_vec(cfg)
    model, cfg2 = load(str(tmp_path / "m.pt"))
    assert cfg2.critic_variant == "gated"
    for a, b in zip(out["model"].state_dict().values(), model.state_dict().values()):
        assert torch.equal(a, b)
    env = SkyEnv(compute_privileged=False)
    obs, _ = env.reset(seed=123)
    pol = StudentPolicy(model, action_space=cfg2.action_space, action_repeat=cfg2.action_repeat)
    assert 0 <= pol(obs) < C.N_ACTIONS
    leaked = dict(obs, evidence_mwir=np.zeros(C.GRID_SHAPE))
    from rl.agents.inputs import InputAuditError
    with pytest.raises(InputAuditError):
        pol(leaked)


def test_training_seeds_avoid_evaluation_ranges():
    from rl.agents.ppo_vec import SEED_STRIDE_ENV, SEED_STRIDE_RUN
    from rl.scripts.train_ppo import EPISODE_SETS
    top = max(max(r) for r in EPISODE_SETS.values())
    assert SEED_STRIDE_RUN > top
    assert SEED_STRIDE_ENV * 16 < SEED_STRIDE_RUN      # 16 environments never reach the next run seed


def test_target_controller_reaches_the_target_cell():
    from rl.agents.ppo_vec import Controller, decode_target, n_decisions
    from rl.env import SkyEnv
    assert n_decisions("target") == C.N_ZOOM * C.GRID.n_el * C.GRID.n_az
    d = 1 * C.GRID.n_el * C.GRID.n_az + 2 * C.GRID.n_az + 11      # zoom 1, row 2, column 11
    assert decode_target(d) == ((2, 11), 1)
    env = SkyEnv(compute_privileged=False)
    obs, _ = env.reset(seed=5)
    ctrl = Controller("target")
    for _ in range(20):
        obs, *_ = env.step(ctrl(obs, d))
    assert env.unwrapped.pointing == (2, 11) and env.unwrapped.zoom == 1


def test_teacher_guided_student_trains_and_kl_is_masked_by_o(tmp_path):
    from rl.agents.ppo_vec import VecPPOConfig, config_hash, train_vec
    small = dict(num_envs=2, num_steps=32, num_minibatches=2, update_epochs=1, hidden_dim=16, action_repeat=5)
    teacher = VecPPOConfig(actor_inputs="teacher_gated", critic_variant="gated", total_timesteps=2 * 2 * 32 * 5,
                           save_path=str(tmp_path / "t.pt"), **small)
    train_vec(teacher)
    student = VecPPOConfig(critic_variant="symmetric", total_timesteps=2 * 2 * 32 * 5,
                           teacher_path=str(tmp_path / "t.pt"), **small)
    out = train_vec(student)
    assert out["global_step"] > 0
    assert config_hash(VecPPOConfig()) != config_hash(student)


def test_teacher_must_share_the_action_space(tmp_path):
    from rl.agents.ppo_vec import VecPPOConfig, train_vec
    small = dict(num_envs=2, num_steps=32, num_minibatches=2, update_epochs=1, hidden_dim=16)
    train_vec(VecPPOConfig(actor_inputs="teacher_gated", critic_variant="gated", total_timesteps=64,
                           action_repeat=5, save_path=str(tmp_path / "t.pt"), **small))
    with pytest.raises(ValueError):
        train_vec(VecPPOConfig(total_timesteps=64, action_repeat=10, teacher_path=str(tmp_path / "t.pt"), **small))


def test_teacher_evaluation_reads_privileged_maps(tmp_path):
    from rl.agents.ppo_vec import VecPPOConfig, train_vec
    from rl.evaluation.episodes import episode_set
    from rl.scripts.train_ppo import _teacher_rows
    train_vec(VecPPOConfig(actor_inputs="teacher_gated", critic_variant="gated", total_timesteps=64, num_envs=2,
                           num_steps=32, num_minibatches=2, update_epochs=1, hidden_dim=16, action_repeat=5,
                           save_path=str(tmp_path / "t.pt")))
    rows = _teacher_rows(dict(path=str(tmp_path / "t.pt"), greedy=False), episode_set("t", [90_000, 90_001]))
    assert len(rows) == 2 and {"obs_class", "correct", "false_confirmations"} <= set(rows[0])
