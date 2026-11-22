"""Unit tests for M3 agents aligned with rl/contracts.py."""

import numpy as np
import pytest
import torch

from rl import contracts as C
from rl.agents.dagger import compute_masked_imitation_loss
from rl.agents.inputs import InputAuditError, audit_actor_inputs, build_critic_input
from rl.agents.ppo import _extract_priv_dict, _map_action_to_env
from rl.agents.shaping import PotentialShaper


def _sample_student_obs() -> dict[str, np.ndarray]:
    shapes = C.observation_shapes()
    return {k: np.zeros(shapes[k], dtype=np.float32) for k in C.STUDENT_OBS_KEYS}


def _sample_privileged_info() -> dict:
    return {
        "privileged": {
            "evidence_lwir_cooled": np.full(C.GRID_SHAPE, 1.5, dtype=np.float32),
            "evidence_mwir": np.full(C.GRID_SHAPE, 2.5, dtype=np.float32),
            "evidence_mwir_shared": np.full(C.GRID_SHAPE, 1.2, dtype=np.float32),
            "coverage_lwir_cooled": np.ones(C.GRID_SHAPE, dtype=np.float32),
            "coverage_mwir": np.ones(C.GRID_SHAPE, dtype=np.float32),
            "coverage_mwir_shared": np.ones(C.GRID_SHAPE, dtype=np.float32),
        },
        "truth": {"confirmable": 1.0},
    }


def test_input_audit_catches_privileged_key():
    clean = _sample_student_obs()
    audit_actor_inputs(clean, allowed_keys=C.STUDENT_OBS_KEYS, forbidden_keys=C.PRIVILEGED_KEYS)

    leaked = dict(clean)
    leaked["evidence_mwir"] = np.ones(C.GRID_SHAPE, dtype=np.float32)
    with pytest.raises(InputAuditError):
        audit_actor_inputs(leaked, allowed_keys=C.STUDENT_OBS_KEYS, forbidden_keys=C.PRIVILEGED_KEYS)


def test_extract_priv_dict_reads_info_privileged():
    info = _sample_privileged_info()
    priv = _extract_priv_dict(info)
    assert "evidence_lwir_cooled" in priv
    assert "evidence_mwir" in priv
    assert priv["evidence_mwir"].shape == C.GRID_SHAPE


def test_dwell_fallback_is_zero():
    class _DummySpace:
        n = C.N_ACTIONS_LEARNED_DECLARE

    class _DummyEnv:
        action_space = _DummySpace()

    env = _DummyEnv()
    assert _map_action_to_env(C.DECLARE, env, allow_declare=False) == C.DWELL
    assert C.DWELL == 0
    assert _map_action_to_env(C.ZOOM_OUT, env, allow_declare=False) == C.ZOOM_OUT


@pytest.mark.parametrize(
    "variant",
    ["symmetric", "gated", "ungated", "cooled_lwir_only", "mwir_only", "shuffled", "without_h", "truth"],
)
def test_critic_variants_with_contract_shapes(variant):
    student_obs = _sample_student_obs()
    priv_obs = _extract_priv_dict(_sample_privileged_info())
    shuffled_priv = {k: v * 0.5 for k, v in priv_obs.items()}
    x = build_critic_input(
        variant=variant,
        student_obs=student_obs,
        priv_obs=priv_obs,
        device=torch.device("cpu"),
        shuffled_priv_obs=shuffled_priv,
    )
    assert x.ndim == 2 and x.shape[0] == 1 and x.shape[1] > 0


def test_shaping_zero_at_end_and_dagger_zero_when_o_zero():
    shaper = PotentialShaper(gamma=1.0, scale=0.1, enabled=True)
    priv = _extract_priv_dict(_sample_privileged_info())
    phi0 = shaper.potential(priv, episode_ended=False)
    phi_end = shaper.potential(priv, episode_ended=True)
    assert phi_end == 0.0
    r0 = shaper.shaped_reward(0.0, phi0, phi0, terminated_or_truncated=False)
    r1 = shaper.shaped_reward(0.0, phi0, phi_end, terminated_or_truncated=True)
    assert np.isclose(r0 + r1, -phi0, atol=1e-6)

    logits = torch.tensor([[1.0, 2.0], [0.5, 0.2]], requires_grad=True)
    loss = compute_masked_imitation_loss(logits, torch.tensor([1, 0]), torch.tensor([0.0, 0.0]))
    assert float(loss.item()) == 0.0