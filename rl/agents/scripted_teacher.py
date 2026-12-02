"""Scripted search teachers for teacher-guided PPO: a privileged one that reads the cooled-LWIR and plume-free MWIR
maps, and its blind twin that reads the student's evidence only (the matched control).

Both are the Bayesian search of rl/baselines/bayes_search.py with one addition, a zoom rule: search at the widest
field, and zoom to the narrowest field on the chosen cell once the trigger evidence there reaches `t_zoom` x A.

    privileged:  look score = student evidence + w x (cooled-LWIR + MWIR-shared evidence) + log prior
                 trigger    = cooled-LWIR + MWIR-shared evidence at the cell (the privileged cameras see a drone)
    blind:       look score = student evidence + log prior;  trigger = student evidence at the cell

The privileged maps are Filter 1 only (the MWIR plume removed: shared photons) and are not masked by o, so on clouds
the privileged teacher keeps its wide field, which is where its false-alarm rejection comes from. Confirmation is
always the environment's test on the student's evidence, so the teacher can only lead the student to drones the
student's cameras can confirm. The teacher is never deployed: it gives the KL target during training only.

Probe (dev set, 300 episodes, student confirmation; /tmp probe, grade C settings w = 0.3, t_zoom = 0.5 chosen on the
dev set): privileged confirms 0.921 of student-confirmable drones with 0 false confirmations in 93 drone-free episodes;
plain PPO students confirm about 0.85 of them. On the test set's 89 hard drones (plain PPO misses them in at least
half its seeds) the oracle confirms 0.90 and the privileged rule about 0.56.

As a policy distribution: probability 1 - eps on the chosen look target (cell, zoom), eps spread evenly over all 108,
so KL(teacher || student) stays finite.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import torch

from rl import contracts as C
from rl.baselines.bayes_search import PRIOR_FLOOR

PRIV_KEYS = ("evidence_lwir_cooled", "evidence_mwir_shared")


@dataclass(frozen=True)
class ScriptedTeacherConfig:
    privileged: bool = True
    w: float = 0.3
    t_zoom: float = 0.5
    z_search: int = 0
    z_dwell: int = C.N_ZOOM - 1
    eps: float = 0.1


SCRIPTED = {
    "script:privsearch": ScriptedTeacherConfig(privileged=True),
    "script:blindsearch": ScriptedTeacherConfig(privileged=False),
}


def is_scripted(path: Optional[str]) -> bool:
    return bool(path) and str(path).startswith("script:")


def choose_target(obs: Dict[str, np.ndarray], priv: Dict[str, np.ndarray], pointing: Optional[Tuple[int, int]],
                  cfg: ScriptedTeacherConfig, A: float) -> Tuple[Tuple[int, int], int]:
    """(cell, zoom) the teacher would look at. `priv` holds the raw privileged maps (info["privileged"])."""
    ev = np.asarray(obs["evidence"], float)
    pe = np.zeros_like(ev)
    if cfg.privileged:
        for k in PRIV_KEYS:
            pe = pe + np.asarray(priv.get(k, 0.0), float)
    score = ev + cfg.w * pe + np.log(np.asarray(obs["since_look"], float) + PRIOR_FLOOR)
    cand = np.argwhere(score >= score.max() - 1e-9)
    if pointing is not None:
        d = np.max(np.abs(cand - np.asarray(pointing)), axis=1)
        cell = tuple(int(v) for v in cand[int(np.argmin(d))])
    else:
        cell = tuple(int(v) for v in cand[0])
    trig = pe[cell] if cfg.privileged else ev[cell]
    return cell, (cfg.z_dwell if trig >= cfg.t_zoom * A else cfg.z_search)


def target_index(cell: Tuple[int, int], zoom: int) -> int:
    """Inverse of rl.agents.ppo_vec.decode_target."""
    return int(zoom) * C.GRID.n_el * C.GRID.n_az + int(cell[0]) * C.GRID.n_az + int(cell[1])


def log_probs(idx: int, cfg: ScriptedTeacherConfig) -> torch.Tensor:
    n = C.N_ZOOM * C.GRID.n_el * C.GRID.n_az
    p = torch.full((n,), cfg.eps / n)
    p[idx] += 1.0 - cfg.eps
    return torch.log(p)
