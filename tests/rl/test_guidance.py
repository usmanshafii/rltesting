"""Teacher guidance options of the vectorised trainer (rl/agents/ppo_vec.py): the TGRL-style adaptive teacher weight,
the ADVISOR-style imitability weight, the drone-free guidance mask and the Filter-1 teacher input. Defaults leave the
earlier runs' config hashes unchanged, so their results stay identified."""
import csv

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from rl import contracts as C  # noqa: E402

SMALL = dict(num_envs=2, num_steps=32, num_minibatches=2, update_epochs=1, hidden_dim=16, action_repeat=5)


def _teacher(tmp_path, actor_inputs="teacher_gated"):
    from rl.agents.ppo_vec import VecPPOConfig, train_vec
    path = tmp_path / f"{actor_inputs}.pt"
    train_vec(VecPPOConfig(actor_inputs=actor_inputs, critic_variant="gated", total_timesteps=2 * 2 * 32 * 5,
                           save_path=str(path), **SMALL))
    return str(path)


def test_default_guidance_fields_keep_earlier_hashes():
    from rl.agents.ppo_vec import VecPPOConfig, config_hash
    guided = VecPPOConfig(teacher_path="t.pt")
    d = config_hash(guided)
    assert config_hash(VecPPOConfig(teacher_path="t.pt", kl_adapt="fade", advisor_alpha=0.0)) == d
    assert config_hash(VecPPOConfig(teacher_path="t.pt", kl_adapt="tgrl", tgrl_ref="r.csv")) != d
    assert config_hash(VecPPOConfig(teacher_path="t.pt", advisor_alpha=1.0)) != d
    assert config_hash(VecPPOConfig(teacher_path="t.pt", kl_mask_free=True)) != d
    # an unguided run's hash ignores every guidance field
    assert config_hash(VecPPOConfig()) == config_hash(VecPPOConfig(advisor_alpha=0.0))


def test_tgrl_step_moves_weight_towards_the_better_learner():
    from rl.agents.ppo_vec import VecPPOConfig, tgrl_step
    cfg = VecPPOConfig(tgrl_lr=1.0, tgrl_max=2.0, tgrl_window=3)
    assert tgrl_step(1.0, [], cfg) == 1.0
    assert tgrl_step(1.0, [0.1, 0.1, 0.1], cfg) == pytest.approx(1.1)          # guided student ahead: more teacher
    assert tgrl_step(1.0, [0.1, -0.2, -0.2, -0.2], cfg) == pytest.approx(0.8)  # only the last window counts
    assert tgrl_step(0.05, [-1.0], cfg) == 0.0                                 # clipped at 0
    assert tgrl_step(1.95, [1.0], cfg) == 2.0                                  # and at tgrl_max


def test_tgrl_and_advisor_student_trains_and_logs_weights(tmp_path):
    from rl.agents.ppo_vec import VecPPOConfig, train_vec
    t = _teacher(tmp_path)
    # a teacher-free reference log whose episode seeds match the student's stream (seed 1, env e, episode k)
    ref = tmp_path / "ref.csv"
    with open(ref, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["episode_seed", "ep_return"])
        w.writeheader()
        for e in range(2):
            for k in range(50):
                w.writerow(dict(episode_seed=1_000_000 + e * 50_000 + k, ep_return=-5.0))
    out = train_vec(VecPPOConfig(total_timesteps=3 * 2 * 32 * 5, teacher_path=t, kl_adapt="tgrl", tgrl_ref=str(ref),
                                 tgrl_lr=0.5, advisor_alpha=1.0, **SMALL))
    rows = out["rows"]
    assert rows, "no finished training episode"
    klw = [r["kl_weight"] for r in rows if not np.isnan(r["kl_weight"])]
    assert klw and max(klw) > 1.0          # every guided episode beat the -5 reference, so the weight rose
    ws = [r["advisor_w"] for r in rows if not np.isnan(r["advisor_w"])]
    assert all(0.0 <= w_ <= 1.0 for w_ in ws)


def test_tgrl_needs_a_reference(tmp_path):
    from rl.agents.ppo_vec import VecPPOConfig, train_vec
    t = _teacher(tmp_path)
    with pytest.raises(ValueError):
        train_vec(VecPPOConfig(total_timesteps=320, teacher_path=t, kl_adapt="tgrl", **SMALL))
    with pytest.raises(ValueError):
        train_vec(VecPPOConfig(total_timesteps=320, advisor_alpha=1.0, **SMALL))


def test_filter1_teacher_sees_privileged_maps_without_o():
    from rl.agents.inputs import privileged_from_info
    from rl.agents.ppo import actor_input
    a = {k: np.zeros(s, dtype=np.float32) for k, s in C.observation_shapes().items() if k in C.STUDENT_OBS_KEYS}
    priv = {k: np.ones(C.GRID_SHAPE) for k in C.PRIVILEGED_KEYS}
    p = privileged_from_info({"privileged": priv, "truth": {"confirmable": False, "drone_present": False}})
    gated = actor_input("teacher_gated", a, p)
    f1 = actor_input("teacher_filter1", a, p)
    assert gated.shape == f1.shape
    n_student = sum(int(np.prod(s)) for k, s in C.observation_shapes().items() if k in C.STUDENT_OBS_KEYS)
    assert float(gated[0, n_student:].abs().sum()) == 0.0      # Filter 2 zeroes the maps when o = 0
    assert float(f1[0, n_student:].sum()) > 0.0                  # Filter 1 alone keeps them


def test_drone_free_mask_student_with_filter1_teacher_trains(tmp_path):
    from rl.agents.ppo_vec import VecPPOConfig, train_vec
    t = _teacher(tmp_path, "teacher_filter1")
    out = train_vec(VecPPOConfig(total_timesteps=2 * 2 * 32 * 5, teacher_path=t, kl_mask_free=True,
                                 advisor_alpha=1.0, **SMALL))
    assert out["global_step"] > 0


def test_scripted_teachers_choose_targets_and_guide_a_student():
    from rl.agents.ppo_vec import VecPPOConfig, decode_target, train_vec
    from rl.agents.scripted_teacher import SCRIPTED, choose_target, log_probs, target_index
    A = 100.0
    obs = {"evidence": np.zeros(C.GRID_SHAPE), "since_look": np.zeros(C.GRID_SHAPE)}
    priv = {k: np.zeros(C.GRID_SHAPE) for k in C.PRIVILEGED_KEYS}
    priv["evidence_mwir_shared"][1, 2] = 80.0               # privileged cameras see a drone in cell (1, 2)
    obs["evidence"][1, 2] = 5.0                              # the student's evidence there is weak
    cell, z = choose_target(obs, priv, None, SCRIPTED["script:privsearch"], A)
    assert cell == (1, 2) and z == C.N_ZOOM - 1           # it goes there at the narrowest field
    cell_b, z_b = choose_target(obs, priv, None, SCRIPTED["script:blindsearch"], A)
    assert cell_b == (1, 2) and z_b == 0                   # the blind twin sees only weak evidence: stays wide
    idx = target_index(cell, z)
    assert decode_target(idx) == (cell, z)
    lp = log_probs(idx, SCRIPTED["script:privsearch"])
    assert torch.isclose(lp.exp().sum(), torch.tensor(1.0)) and int(lp.argmax()) == idx
    out = train_vec(VecPPOConfig(total_timesteps=2 * 2 * 32 * 5, teacher_path="script:privsearch",
                                 kl_mask_free=True, **SMALL))
    assert out["global_step"] > 0
