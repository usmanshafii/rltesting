"""Actor input audit, privileged-signal gating, and critic input builders (M3-02, M3-04).

Every key name here comes from rl/contracts.py (AGENTS.md rule 2):
  * the actor sees exactly `C.STUDENT_OBS_KEYS` (evidence, since_look, coverage, zoom, time_left, is_day), in that
    order (invariant I1);
  * privileged maps come only from `info["privileged"]` (`C.PRIVILEGED_KEYS`), ground truth only from
    `info["truth"]` (`C.TRUTH_KEYS`), and the student-confirmability flag o is `info["truth"]["confirmable"]`.

The two filters of the gated critic (rl/PLAN.md section 1):
  * Filter 1, shared photons: MWIR reaches a gated critic only as `evidence_mwir_shared` (the plume removed);
  * Filter 2, confirmable by the student: every privileged map is multiplied by o, so it is 0 on steps where the
    student could not confirm the drone.

Every critic variant has a fixed input width, whatever the episode, so one network serves a whole run.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn

from rl import contracts as C

CONFIRMABLE_KEY = "confirmable"          # o, copied from info["truth"]["confirmable"] (shape (1,))
TRUTH_VEC_KEY = "truth_vec"              # ground-truth features for the "truth" critic only

CRITIC_VARIANTS: tuple[str, ...] = (
    "symmetric",
    "gated",
    "ungated",
    "cooled_lwir_only",
    "mwir_only",
    "shuffled",
    "without_h",
    "truth",
)

# Privileged maps each variant gives the critic, and whether Filter 2 (mask by o) applies.
_GATED_KEYS = ("evidence_lwir_cooled", "evidence_mwir_shared", "coverage_lwir_cooled", "coverage_mwir")
_UNGATED_KEYS = ("evidence_lwir_cooled", "evidence_mwir", "coverage_lwir_cooled", "coverage_mwir")
VARIANT_SPEC: Dict[str, tuple[bool, tuple[str, ...], bool]] = {
    # variant: (includes h, privileged keys, masked by o)
    "symmetric": (True, (), False),
    "gated": (True, _GATED_KEYS, True),
    "ungated": (True, _UNGATED_KEYS, False),
    "cooled_lwir_only": (True, ("evidence_lwir_cooled", "coverage_lwir_cooled"), True),
    "mwir_only": (True, ("evidence_mwir_shared", "coverage_mwir"), True),
    "shuffled": (True, _GATED_KEYS, True),         # the same channels, from another episode
    "without_h": (False, _GATED_KEYS, True),
    "truth": (True, (TRUTH_VEC_KEY,), False),
    # Teacher input only (not a critic arm): Filter 1 without Filter 2, so the teacher also sees the cooled-LWIR and
    # plume-free MWIR maps on steps where no drone is confirmable, which is where it can learn to leave clouds.
    "filter1": (True, _GATED_KEYS, False),
}


class InputAuditError(AssertionError):
    """Raised when privileged information leaks into the student actor's input."""


def get_student_keys() -> tuple[str, ...]:
    return tuple(C.STUDENT_OBS_KEYS)


def get_privileged_keys() -> tuple[str, ...]:
    return tuple(C.PRIVILEGED_KEYS)


def _forbidden_keys() -> set[str]:
    return (set(C.PRIVILEGED_KEYS) | set(C.TRUTH_KEYS) | {"privileged", "truth", CONFIRMABLE_KEY, TRUTH_VEC_KEY}
            | {f"evidence_{b}" for b in C.PRIVILEGED_EVIDENCE_BANDS}) - set(C.STUDENT_OBS_KEYS)


def audit_actor_inputs(
    obs_dict: Dict[str, Any],
    allowed_keys: Optional[Sequence[str]] = None,
    forbidden_keys: Optional[Sequence[str]] = None,
) -> None:
    """Assert that no privileged channel or key reaches the actor (invariant I1)."""
    allowed = set(allowed_keys) if allowed_keys is not None else set(get_student_keys())
    forbidden = set(forbidden_keys) if forbidden_keys is not None else _forbidden_keys()

    leaked = sorted(k for k in obs_dict if k in forbidden)
    if leaked:
        raise InputAuditError(f"Input audit failed! Privileged keys in actor input: {leaked}")
    unexpected = sorted(k for k in obs_dict if k not in allowed)
    if unexpected:
        raise InputAuditError(f"Input audit failed! Non-student keys in actor input: {unexpected}")


# ---------------------------------------------------------------------------- reading the environment's outputs


def actor_obs(obs: Dict[str, Any]) -> Dict[str, np.ndarray]:
    """The actor's observation: exactly the student keys, audited. Raises if any is missing or extra."""
    if not isinstance(obs, dict):
        raise InputAuditError(f"expected a dict observation with keys {C.STUDENT_OBS_KEYS}, got {type(obs)}")
    audit_actor_inputs(obs)
    missing = [k for k in C.STUDENT_OBS_KEYS if k not in obs]
    if missing:
        raise InputAuditError(f"actor observation lacks student keys {missing}")
    return {k: np.asarray(obs[k], dtype=np.float32) for k in C.STUDENT_OBS_KEYS}


def truth_vector(truth: Dict[str, Any]) -> np.ndarray:
    """Ground truth as fixed-width features: one-hot drone cell over the grid, drone_present, drone_in_sector, o."""
    cell = np.zeros(C.GRID_SHAPE, dtype=np.float32)
    r, c = truth.get("drone_cell", (-1, -1)) or (-1, -1)
    if 0 <= int(r) < C.GRID_SHAPE[0] and 0 <= int(c) < C.GRID_SHAPE[1]:
        cell[int(r), int(c)] = 1.0
    flags = np.array([float(bool(truth.get("drone_present", False))), float(bool(truth.get("drone_in_sector", False))),
                      float(bool(truth.get("confirmable", False)))], dtype=np.float32)
    return np.concatenate([cell.ravel(), flags])


def privileged_from_info(info: Dict[str, Any]) -> Dict[str, np.ndarray]:
    """The critic's privileged inputs from one step's info: the maps of C.PRIVILEGED_KEYS (0 where absent, for
    example when the environment skips the privileged cameras), o, and the truth vector."""
    info = info if isinstance(info, dict) else {}
    priv_in = info.get("privileged", {}) or {}
    out = {k: np.asarray(priv_in.get(k, np.zeros(C.GRID_SHAPE)), dtype=np.float32) for k in C.PRIVILEGED_KEYS}
    truth = info.get("truth", {}) or {}
    out[CONFIRMABLE_KEY] = np.array([float(bool(truth.get("confirmable", False)))], dtype=np.float32)
    out[TRUTH_VEC_KEY] = truth_vector(truth)
    return out


def zero_privileged() -> Dict[str, np.ndarray]:
    return privileged_from_info({})


# ---------------------------------------------------------------------------- gating and flattening


@dataclass(frozen=True)
class GateConfig:
    """Filter 1 (MWIR only without the plume) and Filter 2 (mask by o) and the band selection."""

    gated: bool = True
    allow_cooled_lwir: bool = True
    allow_mwir: bool = True


def apply_privileged_gate(priv: Dict[str, np.ndarray], gate_cfg: GateConfig) -> Dict[str, np.ndarray]:
    """Privileged maps (keys of C.PRIVILEGED_KEYS) after the filters. Shapes never change: a removed channel is
    dropped from the dict, a masked one is zeroed."""
    o = float(np.max(priv.get(CONFIRMABLE_KEY, np.zeros(1)))) > 0.5
    out: Dict[str, np.ndarray] = {}
    for key in C.PRIVILEGED_KEYS:
        if key not in priv:
            continue
        if "lwir_cooled" in key and not gate_cfg.allow_cooled_lwir:
            continue
        if "mwir" in key and not gate_cfg.allow_mwir:
            continue
        if gate_cfg.gated and key == "evidence_mwir":           # Filter 1: the plume's signal never passes
            continue
        arr = np.asarray(priv[key], dtype=np.float32)
        if gate_cfg.gated and not o:                            # Filter 2
            arr = np.zeros_like(arr)
        out[key] = arr
    return out


def flatten_obs(d: Dict[str, Any], keys: Sequence[str], device: torch.device = torch.device("cpu")) -> torch.Tensor:
    """One unbatched observation dict -> a (1, n) tensor, keys in the given order. Missing keys are an error, so
    the width of a network's input never depends on the episode."""
    parts: List[np.ndarray] = []
    for k in keys:
        if k not in d:
            raise KeyError(f"input key {k!r} missing")
        parts.append(np.asarray(d[k], dtype=np.float32).ravel())
    if not parts:
        raise ValueError("No tensors found to flatten for network input.")
    return torch.as_tensor(np.concatenate(parts), dtype=torch.float32, device=device).unsqueeze(0)


# Kept under its old name for callers (dagger.py).
flatten_dict_tensors = flatten_obs


def critic_channels(variant: str) -> tuple[bool, tuple[str, ...], bool]:
    if variant not in VARIANT_SPEC:
        raise ValueError(f"Unknown critic variant '{variant}'. Expected one of {CRITIC_VARIANTS}")
    return VARIANT_SPEC[variant]


def build_critic_input(
    variant: str,
    student_obs: Dict[str, np.ndarray],
    priv_obs: Dict[str, np.ndarray],
    device: torch.device = torch.device("cpu"),
    shuffled_priv_obs: Optional[Dict[str, np.ndarray]] = None,
) -> torch.Tensor:
    """The critic's (1, n) input for one of the eight variants (M3-04). `priv_obs` is privileged_from_info(info);
    `shuffled_priv_obs` is the same from another episode (required by "shuffled")."""
    with_h, keys, masked = critic_channels(variant)
    parts: List[torch.Tensor] = []
    if with_h:
        parts.append(flatten_obs(student_obs, C.STUDENT_OBS_KEYS, device))
    if keys:
        source = priv_obs
        if variant == "shuffled":
            if shuffled_priv_obs is None:
                raise ValueError("Critic variant 'shuffled' requires shuffled_priv_obs from another episode.")
            source = shuffled_priv_obs
        if variant == "truth":
            parts.append(flatten_obs(source, keys, device))
        else:
            gated = apply_privileged_gate(source, GateConfig(gated=masked))
            parts.append(flatten_obs(gated, keys, device))
    return torch.cat(parts, dim=-1)


class ActorCriticNet(nn.Module):
    """Separate actor and critic MLPs (small, CPU-friendly)."""

    def __init__(self, actor_dim: int, critic_dim: int, num_actions: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(actor_dim, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, num_actions),
        )
        self.critic = nn.Sequential(
            nn.Linear(critic_dim, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def get_value(self, critic_x: torch.Tensor) -> torch.Tensor:
        return self.critic(critic_x).squeeze(-1)

    def get_action_and_value(
        self,
        actor_x: torch.Tensor,
        critic_x: torch.Tensor,
        action: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = self.actor(actor_x)
        dist = torch.distributions.Categorical(logits=logits)
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action), dist.entropy(), self.critic(critic_x).squeeze(-1)
