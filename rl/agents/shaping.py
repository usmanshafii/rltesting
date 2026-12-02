"""Potential-based reward shaping with phi(s_terminal) == 0 at every episode end (M3-06, invariant I7).

r'_t = r_t + gamma * phi(s_{t+1}) - phi(s_t), with phi = 0 at every episode end (termination or time limit), so the
shaping summed over a full episode with gamma = 1 is exactly -phi(s_0) (Ng, Harada and Russell 1999).

phi reads only the gated privileged evidence (Filter 1: MWIR without the plume; Filter 2: masked by o), from
rl.agents.inputs.privileged_from_info(info). It never reaches the actor and never changes the environment's reward.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from rl.agents.inputs import GateConfig, apply_privileged_gate

SHAPING_EVIDENCE_KEYS = ("evidence_lwir_cooled", "evidence_mwir_shared")


def potential(priv_obs: Optional[Dict[str, np.ndarray]], scale: float = 0.05, episode_ended: bool = False) -> float:
    """phi(s): `scale` x the largest gated privileged evidence over the grid; 0 at every episode end."""
    if episode_ended or priv_obs is None:
        return 0.0
    gated = apply_privileged_gate(priv_obs, GateConfig(gated=True))
    peaks = [float(np.max(np.maximum(0.0, gated[k]))) for k in SHAPING_EVIDENCE_KEYS
             if k in gated and np.asarray(gated[k]).size]
    return float(scale) * (max(peaks) if peaks else 0.0)


class PotentialShaper:
    """Computes r'_t = r_t + gamma * phi(s_{t+1}) - phi(s_t), enforcing phi == 0 at episode ends."""

    def __init__(self, gamma: float = 0.99, scale: float = 0.05, enabled: bool = False) -> None:
        self.gamma = float(gamma)
        self.scale = float(scale)
        self.enabled = bool(enabled)

    def potential(self, priv_obs: Optional[Dict[str, np.ndarray]], episode_ended: bool = False) -> float:
        if not self.enabled:
            return 0.0
        return potential(priv_obs, self.scale, episode_ended)

    def shaped_reward(self, raw_reward: float, phi_current: float, phi_next: float,
                      terminated_or_truncated: bool) -> float:
        if not self.enabled:
            return float(raw_reward)
        effective_next_phi = 0.0 if terminated_or_truncated else float(phi_next)
        return float(raw_reward) + self.gamma * effective_next_phi - float(phi_current)
