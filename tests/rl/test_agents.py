"""Unit tests for M3 agents: input audit (I1), critic switches, shaping (I7), DAgger mask, declare flag, PPO wiring.

All key names come from rl/contracts.py.
"""

import numpy as np
import pytest
import torch

from rl import contracts as C
from rl.agents.dagger import compute_masked_imitation_loss
from rl.agents.inputs import (
    CRITIC_VARIANTS,
    ActorCriticNet,
    InputAuditError,
    actor_obs,
    audit_actor_inputs,
    build_critic_input,
    privileged_from_info,
)
from rl.agents.shaping import PotentialShaper

CELLS = int(np.prod(C.GRID_SHAPE))
H_DIM = sum(int(np.prod(s)) for s in C.observation_shapes().values())


def student_obs(fill: float = 0.5) -> dict:
    return {k: np.full(s, fill, dtype=np.float32) for k, s in C.observation_shapes().items()}


def info(o: bool, seed: int = 0, cell=(1, 4)) -> dict:
    """An info dict shaped like SkyEnv's; privileged map k is filled with a distinct value per key and seed."""
    priv = {k: np.full(C.GRID_SHAPE, 1.0 + i + 10 * seed, dtype=np.float32) for i, k in enumerate(C.PRIVILEGED_KEYS)}
    truth = dict(drone_present=True, drone_in_sector=True, drone_cell=cell, confirmable=o, ever_confirmable=o)
    return {"privileged": priv, "truth": truth}


def critic(variant: str, o: bool = True, shuffled=None) -> torch.Tensor:
    return build_critic_input(variant, student_obs(), privileged_from_info(info(o)), torch.device("cpu"),
                              shuffled_priv_obs=shuffled)


def test_input_audit_passes_student_obs_and_fires_on_privileged_channel():
    audit_actor_inputs(student_obs())
    for leak in list(C.PRIVILEGED_KEYS) + ["privileged", "truth", "confirmable", "drone_cell"]:
        leaked = {**student_obs(), leak: np.ones(C.GRID_SHAPE, dtype=np.float32)}
        with pytest.raises(InputAuditError):
            audit_actor_inputs(leaked)
        with pytest.raises(InputAuditError):
            actor_obs(leaked)


def test_actor_obs_requires_every_student_key():
    obs = student_obs()
    obs.pop("evidence")
    with pytest.raises(InputAuditError):
        actor_obs(obs)


@pytest.mark.parametrize("variant", CRITIC_VARIANTS)
def test_critic_variants_build_expected_shapes(variant):
    tensor = critic(variant, shuffled=privileged_from_info(info(True, seed=1)))
    assert tensor.ndim == 2 and tensor.shape[0] == 1 and tensor.shape[1] > 0


EXPECTED_PRIV = {   # variant -> (h included, privileged map keys in order)
    "symmetric": (True, ()),
    "gated": (True, ("evidence_lwir_cooled", "evidence_mwir_shared", "coverage_lwir_cooled", "coverage_mwir")),
    "ungated": (True, ("evidence_lwir_cooled", "evidence_mwir", "coverage_lwir_cooled", "coverage_mwir")),
    "cooled_lwir_only": (True, ("evidence_lwir_cooled", "coverage_lwir_cooled")),
    "mwir_only": (True, ("evidence_mwir_shared", "coverage_mwir")),
    "without_h": (False, ("evidence_lwir_cooled", "evidence_mwir_shared", "coverage_lwir_cooled", "coverage_mwir")),
}


@pytest.mark.parametrize("variant", sorted(EXPECTED_PRIV))
def test_each_switch_passes_exactly_its_channels(variant):
    with_h, keys = EXPECTED_PRIV[variant]
    x = critic(variant, o=True).numpy().ravel()
    expect = []
    if with_h:
        expect.append(np.full(H_DIM, 0.5, dtype=np.float32))
    priv = info(True)["privileged"]
    expect += [priv[k].ravel() for k in keys]
    np.testing.assert_array_equal(x, np.concatenate(expect))


@pytest.mark.parametrize("variant", ["gated", "cooled_lwir_only", "mwir_only", "without_h"])
def test_gated_switches_zero_privileged_when_o_is_zero(variant):
    with_h, keys = EXPECTED_PRIV[variant]
    x = critic(variant, o=False).numpy().ravel()
    priv_part = x[H_DIM:] if with_h else x
    assert priv_part.size == CELLS * len(keys) and not priv_part.any()
    assert critic(variant, o=True).shape == critic(variant, o=False).shape      # width never changes


def test_ungated_switch_ignores_o_and_carries_raw_mwir():
    x = critic("ungated", o=False).numpy().ravel()[H_DIM:]
    priv = info(False)["privileged"]
    assert np.array_equal(x[CELLS:2 * CELLS], priv["evidence_mwir"].ravel())


def test_shuffled_switch_uses_other_episodes_maps():
    other = privileged_from_info(info(True, seed=7))
    x = critic("shuffled", o=True, shuffled=other).numpy().ravel()[H_DIM:]
    gated_other = critic("gated", o=True).numpy().ravel()[H_DIM:] + 70.0     # info(seed=7) adds 70 to every map
    np.testing.assert_array_equal(x, gated_other)
    with pytest.raises(ValueError):
        critic("shuffled")


def test_truth_switch_carries_ground_truth_only():
    x = critic("truth").numpy().ravel()[H_DIM:]
    cell = np.zeros(C.GRID_SHAPE, np.float32)
    cell[1, 4] = 1.0
    np.testing.assert_array_equal(x, np.concatenate([cell.ravel(), [1.0, 1.0, 1.0]]))


def test_privileged_from_skyenv_info_has_contract_keys():
    from rl.env import SkyEnv
    env = SkyEnv()
    obs, inf = env.reset(seed=3)
    assert set(actor_obs(obs)) == set(C.STUDENT_OBS_KEYS)
    p = privileged_from_info(inf)
    assert set(C.PRIVILEGED_KEYS) <= set(p)
    for v in CRITIC_VARIANTS:
        build_critic_input(v, actor_obs(obs), p, torch.device("cpu"), shuffled_priv_obs=p)


def test_shaping_zero_at_episode_end_and_telescoping_sum():
    shaper = PotentialShaper(gamma=1.0, scale=0.1, enabled=True)
    p0 = privileged_from_info(info(True, seed=0))
    p1 = privileged_from_info(info(True, seed=1))
    p_end = privileged_from_info(info(True, seed=2))

    phi0 = shaper.potential(p0, episode_ended=False)
    phi1 = shaper.potential(p1, episode_ended=False)
    phi_end = shaper.potential(p_end, episode_ended=True)
    assert phi0 > 0.0 and phi_end == 0.0

    r0 = shaper.shaped_reward(0.0, phi0, phi1, terminated_or_truncated=False)
    r1 = shaper.shaped_reward(0.0, phi1, phi_end, terminated_or_truncated=True)
    assert np.isclose(r0 + r1, -phi0, atol=1e-6)


def test_shaping_sum_over_full_skyenv_episode_is_minus_phi0():
    """Invariant I7 on a real episode: sum of shaping terms = -phi(s0) to 1e-6 (gamma = 1)."""
    from rl.env import SkyEnv
    env = SkyEnv()
    shaper = PotentialShaper(gamma=1.0, scale=0.05, enabled=True)
    rng = np.random.default_rng(0)
    _, inf = env.reset(seed=11)
    phi = phi0 = shaper.potential(privileged_from_info(inf))
    total, done = 0.0, False
    while not done:
        _, r, te, tr, inf = env.step(int(rng.integers(C.N_ACTIONS)))
        done = te or tr
        phi_next = shaper.potential(privileged_from_info(inf), episode_ended=done)
        total += shaper.shaped_reward(r, phi, phi_next, done) - r
        phi = phi_next
    assert abs(total + phi0) < 1e-6


def test_shaping_potential_ignores_ungated_mwir():
    p = privileged_from_info(info(True))
    base = PotentialShaper(scale=1.0, enabled=True).potential(p)
    p["evidence_mwir"] = p["evidence_mwir"] + 1000.0                  # the plume's signal must not pass Filter 1
    assert PotentialShaper(scale=1.0, enabled=True).potential(p) == base
    assert PotentialShaper(scale=1.0, enabled=True).potential(privileged_from_info(info(False))) == 0.0


def test_dagger_loss_zero_when_o_is_zero():
    logits = torch.tensor([[2.0, 0.1], [0.2, 3.0]], requires_grad=True)
    targets = torch.tensor([0, 1])
    loss = compute_masked_imitation_loss(logits, targets, torch.tensor([0.0, 0.0]))
    assert float(loss.item()) == 0.0


def test_declare_action_disabled_by_default():
    from rl.agents.ppo import train
    out = train({"total_timesteps": 32, "num_steps": 32, "update_epochs": 1})
    assert out["model"].actor[-1].out_features == C.N_ACTIONS          # no declare logit
    net = ActorCriticNet(actor_dim=4, critic_dim=4, num_actions=C.N_ACTIONS, hidden_dim=32)
    act, _, _, _ = net.get_action_and_value(torch.zeros((1, 4)), torch.zeros((1, 4)))
    assert 0 <= int(act.item()) < C.N_ACTIONS


@pytest.mark.parametrize("variant", CRITIC_VARIANTS)
def test_ppo_runs_on_skyenv_for_every_variant(variant, tmp_path):
    from rl.agents.ppo import LOG_FIELDS, train
    out = train({"critic_variant": variant, "total_timesteps": 64, "num_steps": 32, "update_epochs": 1,
                 "minibatch_size": 16, "shaping_enabled": variant == "gated", "log_dir": str(tmp_path)})
    assert out["global_step"] == 64
    assert np.isfinite(out["last_value_loss"])
    assert out["config"].env_version == C.ENV_VERSION
    assert out["config"].threshold_a == float(C.FROZEN["confirmation"]["threshold_A"])
    for row in out["rows"]:
        assert tuple(row) == LOG_FIELDS


def test_ppo_on_stub_writes_log_with_schema(tmp_path):
    import csv

    from rl.agents.ppo import LOG_FIELDS, PPOConfig, train_ppo
    from rl.env import StubSkyEnv
    out = train_ppo(StubSkyEnv(end_prob=0.05), PPOConfig(total_timesteps=512, num_steps=128, update_epochs=1,
                                                         critic_variant="gated", log_dir=str(tmp_path)))
    assert out["episodes"] > 0 and out["csv_path"]
    with open(out["csv_path"], newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert tuple(rows[0]) == LOG_FIELDS and len(rows) == out["episodes"]


def test_teacher_actor_sees_privileged_and_student_never_does():
    from rl.agents.ppo import actor_input
    a, p = student_obs(), privileged_from_info(info(True))
    assert actor_input("student", a, p).shape[-1] == H_DIM
    assert actor_input("teacher_gated", a, p).shape[-1] == H_DIM + 4 * CELLS
    with pytest.raises(ValueError):
        actor_input("four_band_magic", a, p)


def test_dagger_loop_trains_student_from_privileged_teacher():
    from rl.agents.dagger import train_dagger_student
    from rl.agents.ppo import policy_fn, train
    from rl.env import SkyEnv
    teacher = train({"actor_inputs": "teacher_gated", "critic_variant": "gated", "total_timesteps": 64,
                     "num_steps": 32, "update_epochs": 1})["model"]
    out = train_dagger_student(SkyEnv(), teacher, iterations=2, steps_per_iteration=64, epochs=1, minibatch_size=32)
    student = out["student"]
    assert student.actor[0].in_features == H_DIM                        # deployable: student inputs only
    assert [h["samples"] for h in out["history"]] == [64, 128]
    env = SkyEnv(compute_privileged=False)
    obs, _ = env.reset(seed=5)
    assert 0 <= policy_fn(student)(env, obs) < C.N_ACTIONS
    tuned = train({"total_timesteps": 32, "num_steps": 32, "update_epochs": 1}, init_model=student)
    assert tuned["global_step"] == 32
