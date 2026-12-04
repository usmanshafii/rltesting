"""Vectorised PPO for the training runs (M3-07, M3-09): N environments stepped in one process, one batched forward
pass per step, fixed input scaling, learning-rate annealing and per-seed disjoint training episodes.

    from rl.agents.ppo_vec import VecPPOConfig, train_vec, StudentPolicy
    out = train_vec(VecPPOConfig(critic_variant="gated", total_timesteps=2_000_000, seed=1, log_dir="rl/runs/x"))
    policy = StudentPolicy(out["model"])          # policy(obs) -> action, for rl.evaluation.evaluate

Why a second trainer next to rl.agents.ppo: the single-environment loop runs about 500-800 steps per second on one
core because every step is a batch-of-one forward pass; batching 16 environments gives several times that, which
decides how many seeds fit into the course's week. The actor's inputs, the I1 audit, the critic variants and the
gates are the same functions (rl.agents.inputs); nothing about who sees what changes.

Input scaling (grade C): evidence maps (the student's and the privileged ones) are cumulative log-likelihood ratios
clipped at 2 A, so they are divided by A before the network (1 = the confirmation threshold); every other input is
already in [0, 1]. The scale is a fixed buffer inside the network, so a saved model takes raw observations.

Training episodes: environment e of run seed s draws episode seeds s * 1,000,000 + e * 50,000 + k (k = 0, 1, ...),
disjoint from every evaluation and tuning seed range (all below 1,000,000) and from the other run seeds.
"""

from __future__ import annotations

import csv
import hashlib
import json
import time
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from rl import contracts as C
from rl.agents.inputs import (
    CONFIRMABLE_KEY,
    TRUTH_VEC_KEY,
    VARIANT_SPEC,
    actor_obs,
    build_critic_input,
    critic_channels,
    flatten_obs,
    privileged_from_info,
)
from rl.agents.ppo import ACTOR_INPUTS, actor_input
from rl.agents.scripted_teacher import SCRIPTED, choose_target, is_scripted, target_index
from rl.agents.scripted_teacher import log_probs as st_log_probs

SEED_STRIDE_RUN = 1_000_000
SEED_STRIDE_ENV = 50_000


@dataclass
class VecPPOConfig:
    seed: int = 1
    total_timesteps: int = 2_000_000
    num_envs: int = 16
    num_steps: int = 256                 # per environment, so a batch is num_envs x num_steps
    learning_rate: float = 2.5e-4
    anneal_lr: bool = True
    gamma: float = 0.995                 # C: a confirmation takes about A / (LLR per step) ~ 100+ steps of dwell
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    update_epochs: int = 4
    num_minibatches: int = 8
    hidden_dim: int = 256
    arch: str = "conv"                   # "mlp" or "conv" (per-cell scoring of look targets)
    action_space: str = "target"         # "slew": the environment's 11 actions; "target": look at (cell, zoom),
                                         # steered by the baselines' pointing tracker (see Controller)
    action_repeat: int = 1               # C: each decision is held for this many environment steps (temporal
                                         # abstraction); rewards are summed and gamma applies per decision
    critic_variant: str = "symmetric"
    actor_inputs: str = "student"
    condition: str = "train"
    # Teacher guidance (teacher-guided PPO): the loss adds kl_coef(t) x KL(teacher || student) on the student's
    # actions, kl_coef fading linearly from kl_coef to 0 over kl_fade_frac of the run; with kl_mask_o the term counts
    # only on steps where the student could confirm the drone (o = 1, Filter 2), so the teacher never pulls the
    # student towards what only the privileged cameras could see.
    teacher_path: Optional[str] = None
    kl_coef: float = 1.0
    kl_fade_frac: float = 0.5
    kl_mask_o: bool = True
    # Adaptive teacher weight (TGRL, Shenfeld et al., ICML 2023: the teacher weight adapts against a teacher-free
    # learner). kl_adapt "fade" is the fixed linear fade above; "tgrl" starts at kl_coef, ignores the fade and after
    # every update moves kl(t) <- clip(kl(t) + tgrl_lr * d, 0, tgrl_max), where d is the mean return difference,
    # guided student minus teacher-free learner, over the last tgrl_window training episodes the two played on the
    # same episode seed. The teacher-free learner is a plain-PPO run of the same seed (its training log, tgrl_ref),
    # so it saw the same episode stream; the reference costs no extra environment steps.
    kl_adapt: str = "fade"
    tgrl_ref: Optional[str] = None
    tgrl_lr: float = 1.0
    tgrl_max: float = 2.0
    tgrl_window: int = 1000
    # Per-state imitability weight (ADVISOR, Weihs et al., NeurIPS 2021): an auxiliary actor on the student's inputs
    # is trained by imitation of the teacher alone; the guidance term on a step is weighted by
    # exp(-advisor_alpha * KL(teacher || auxiliary)), so the student is pulled only where its own observation lets it
    # reproduce the teacher's choice, and learns from reward alone where the choice rests on the privileged maps.
    # 0 = off.
    advisor_alpha: float = 0.0
    # Also apply the guidance term on every step of drone-free episodes (ground truth, training only), where a teacher
    # that sees the privileged maps there (actor_inputs "teacher_filter1") turns away from clouds; with kl_mask_o
    # the term then counts where o = 1 or no drone is present, never on drones the student could not confirm.
    kl_mask_free: bool = False
    # Scripted teachers only: the share of the teacher's probability spread evenly over all look targets (the rest is
    # on its chosen target).
    teacher_eps: float = 0.1
    log_dir: Optional[str] = None
    save_path: Optional[str] = None
    torch_num_threads: int = 1
    env_version: str = "unset"
    threshold_a: float = float("nan")


_NEW_GUIDANCE_DEFAULTS = dict(kl_adapt="fade", tgrl_ref=None, tgrl_lr=1.0, tgrl_max=2.0, tgrl_window=1000,
                              advisor_alpha=0.0, kl_mask_free=False, teacher_eps=0.1)


def config_hash(cfg: VecPPOConfig) -> str:
    d = asdict(cfg)
    if d.get("teacher_path") is None:                    # hashes of unguided runs stay as they were
        for k in ("teacher_path", "kl_coef", "kl_fade_frac", "kl_mask_o"):
            d.pop(k)
    for k, default in _NEW_GUIDANCE_DEFAULTS.items():          # hashes of earlier guided runs stay as they were
        if d.get(k) == default:
            d.pop(k)
    for k in ("log_dir", "save_path", "env_version", "threshold_a", "torch_num_threads"):
        d.pop(k)
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode("utf-8")).hexdigest()[:12]


def _scale_vector(keys_and_sizes: List[tuple[str, int]], A: float) -> np.ndarray:
    parts = []
    for k, n in keys_and_sizes:
        parts.append(np.full(n, 1.0 / A if k.startswith("evidence") else 1.0, dtype=np.float32))
    return np.concatenate(parts)


def _layout(keys: List[str]) -> List[tuple[str, int]]:
    shapes = C.observation_shapes()
    out = []
    for k in keys:
        if k in shapes:
            out.append((k, int(np.prod(shapes[k]))))
        elif k == "truth_vec":
            out.append((k, int(np.prod(C.GRID_SHAPE)) + 3))
        else:
            out.append((k, int(np.prod(C.GRID_SHAPE))))
    return out


def actor_layout(actor_inputs: str) -> List[tuple[str, int]]:
    if ACTOR_INPUTS[actor_inputs] is None:
        return _layout(list(C.STUDENT_OBS_KEYS))
    with_h, keys, _ = critic_channels(ACTOR_INPUTS[actor_inputs])
    return _layout((list(C.STUDENT_OBS_KEYS) if with_h else []) + list(keys))


def critic_layout(variant: str) -> List[tuple[str, int]]:
    with_h, keys, _ = critic_channels(variant)
    return _layout((list(C.STUDENT_OBS_KEYS) if with_h else []) + list(keys))


def _mlp(n_in: int, n_out: int, hidden: int, out_std: float) -> nn.Sequential:
    def init(layer: nn.Linear, std: float) -> nn.Linear:
        nn.init.orthogonal_(layer.weight, std)
        nn.init.constant_(layer.bias, 0.0)
        return layer
    return nn.Sequential(init(nn.Linear(n_in, hidden), np.sqrt(2)), nn.Tanh(),
                         init(nn.Linear(hidden, hidden), np.sqrt(2)), nn.Tanh(),
                         init(nn.Linear(hidden, n_out), out_std))


def _grid_and_scalar_index(layout: List[tuple[str, int]]) -> tuple[np.ndarray, np.ndarray]:
    """Positions of the flattened input that are sky-grid maps (in blocks of one grid each) and that are scalars."""
    n = int(np.prod(C.GRID_SHAPE))
    grid, scal, pos = [], [], 0
    for k, size in layout:
        if size == n:
            grid.extend(range(pos, pos + n))
        elif k == "truth_vec":                         # one-hot drone cell (a map) and three flags
            grid.extend(range(pos, pos + n))
            scal.extend(range(pos + n, pos + size))
        else:
            scal.extend(range(pos, pos + size))
        pos += size
    return np.asarray(grid, dtype=np.int64), np.asarray(scal, dtype=np.int64)


class _GridTrunk(nn.Module):
    """Sky-grid maps as image channels, plus two position channels and the scalars broadcast to every cell; two 3x3
    convolutions keep one feature vector per cell (the same weights for every cell, as a search rule should)."""

    def __init__(self, n_maps: int, n_scalars: int, width: int):
        super().__init__()
        H, W = C.GRID_SHAPE
        rr, cc = np.meshgrid(np.linspace(0, 1, H), np.linspace(0, 1, W), indexing="ij")
        self.register_buffer("pos", torch.as_tensor(np.stack([rr, cc]), dtype=torch.float32))
        self.n_maps, self.n_scalars = n_maps, n_scalars
        self.net = nn.Sequential(nn.Conv2d(n_maps + 2 + n_scalars, width, 3, padding=1), nn.ReLU(),
                                 nn.Conv2d(width, width, 3, padding=1), nn.ReLU())

    def forward(self, maps: torch.Tensor, scalars: torch.Tensor) -> torch.Tensor:
        B = maps.shape[0]
        H, W = C.GRID_SHAPE
        x = [maps.reshape(B, self.n_maps, H, W), self.pos.expand(B, 2, H, W)]
        if self.n_scalars:
            x.append(scalars[:, :, None, None].expand(B, self.n_scalars, H, W))
        return self.net(torch.cat(x, dim=1))


class ScaledActorCritic(nn.Module):
    """Separate actor and critic, each with a fixed input scale (evidence / A).

    arch "mlp": two hidden layers. arch "conv" (look-target actions only): the actor scores every (zoom, cell) from a
    per-cell convolutional trunk, so a rule learnt for one cell applies to all; the critic uses the same kind of trunk
    over its maps (the student's and, for an asymmetric critic, the privileged ones) and a linear head.
    """

    def __init__(self, actor_layout: List[tuple[str, int]], critic_layout: List[tuple[str, int]], A: float,
                 num_actions: int, hidden: int = 256, arch: str = "mlp"):
        super().__init__()
        self.arch = arch
        a_scale, c_scale = _scale_vector(actor_layout, A), _scale_vector(critic_layout, A)
        self.register_buffer("actor_scale", torch.as_tensor(a_scale, dtype=torch.float32))
        self.register_buffer("critic_scale", torch.as_tensor(c_scale, dtype=torch.float32))
        if arch == "mlp":
            self.actor_net = _mlp(len(a_scale), num_actions, hidden, 0.01)
            self.critic_net = _mlp(len(c_scale), 1, hidden, 1.0)
        elif arch == "conv":
            if num_actions != N_TARGETS:
                raise ValueError("arch 'conv' scores look targets; use action_space 'target'")
            n = int(np.prod(C.GRID_SHAPE))
            width = 32
            for side, layout in (("a", actor_layout), ("c", critic_layout)):
                g, sc = _grid_and_scalar_index(layout)
                self.register_buffer(f"{side}_grid", torch.as_tensor(g))
                self.register_buffer(f"{side}_scal", torch.as_tensor(sc))
                setattr(self, f"{side}_trunk", _GridTrunk(len(g) // n, len(sc), width))
            self.actor_head = nn.Conv2d(width, C.N_ZOOM, 1)
            nn.init.orthogonal_(self.actor_head.weight, 0.01)
            nn.init.constant_(self.actor_head.bias, 0.0)
            self.critic_head = nn.Sequential(nn.Flatten(), nn.Linear(width * n, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        else:
            raise ValueError("arch must be 'mlp' or 'conv'")

    def actor(self, x: torch.Tensor) -> torch.Tensor:
        x = x * self.actor_scale
        if self.arch == "mlp":
            return self.actor_net(x)
        f = self.a_trunk(x[:, self.a_grid], x[:, self.a_scal])
        return self.actor_head(f).reshape(x.shape[0], -1)           # (zoom, row, col) order = decode_target

    def get_value(self, critic_x: torch.Tensor) -> torch.Tensor:
        x = critic_x * self.critic_scale
        if self.arch == "mlp":
            return self.critic_net(x).squeeze(-1)
        return self.critic_head(self.c_trunk(x[:, self.c_grid], x[:, self.c_scal])).squeeze(-1)

    def get_action_and_value(self, actor_x, critic_x, action=None):
        dist = torch.distributions.Categorical(logits=self.actor(actor_x))
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action), dist.entropy(), self.get_value(critic_x)


N_TARGETS = C.N_ZOOM * C.GRID.n_el * C.GRID.n_az


def n_decisions(action_space: str) -> int:
    if action_space == "slew":
        return C.N_ACTIONS
    if action_space == "target":
        return N_TARGETS
    raise ValueError("action_space must be 'slew' or 'target'")


def decode_target(d: int) -> tuple[tuple[int, int], int]:
    """Decision index -> ((row, col), zoom); index = zoom * cells + row * n_az + col."""
    cells = C.GRID.n_el * C.GRID.n_az
    z, rc = divmod(int(d), cells)
    return divmod(rc, C.GRID.n_az), z


class Controller:
    """Turns the policy's decision into one environment action per step, from the actor's observation only.

    "slew": the decision is the environment action. "target": the decision is a look target (cell, zoom); the head
    zooms, then slews one cell per step towards it and dwells there (rl.baselines.pointing.PointingTracker, the
    same controller the raster and Bayes baselines use, which reads only the student's coverage map). This is a
    temporally extended action (an option, Sutton, Precup and Singh 1999); the policy still chooses every
    `action_repeat` steps and PPO still learns from the environment's reward alone.
    """

    def __init__(self, action_space: str):
        n_decisions(action_space)
        self.action_space = action_space
        if action_space == "target":
            from rl.baselines.pointing import PointingTracker
            self.tracker = PointingTracker("student")

    def reset(self) -> None:
        if self.action_space == "target":
            self.tracker.reset()

    def __call__(self, obs: Dict[str, Any], decision: int) -> int:
        if self.action_space == "slew":
            return int(decision)
        self.tracker.update(obs)
        cell, zoom = decode_target(decision)
        return self.tracker.steer(cell, zoom)


class StudentPolicy:
    """policy(obs) -> action for rl.evaluation.evaluate; reads the audited student observation only (I1)."""

    bands = "student"

    def __init__(self, model: ScaledActorCritic, greedy: bool = True, seed: int = 0, tag: str = "ppo",
                 action_repeat: int = 1, action_space: str = "slew"):
        self.model, self.greedy, self.seed, self.tag = model, bool(greedy), int(seed), tag
        self.action_repeat = max(1, int(action_repeat))
        self.action_space = action_space
        self.ctrl = Controller(action_space)
        self.gen = torch.Generator().manual_seed(self.seed)
        self._held, self._left = C.DWELL, 0

    def config(self) -> dict:
        return dict(name=self.tag, greedy=self.greedy, seed=self.seed, action_repeat=self.action_repeat,
                    action_space=self.action_space)

    def reset(self, episode_seed: Optional[int] = None) -> None:
        self.gen = torch.Generator().manual_seed(self.seed * 1_000_003 + int(episode_seed or 0))
        self._held, self._left = C.DWELL, 0
        self.ctrl.reset()

    def __call__(self, obs: Dict[str, Any]) -> int:
        x = flatten_obs(actor_obs(obs), C.STUDENT_OBS_KEYS)      # audited every step, held or not
        if self._left > 0:
            self._left -= 1
            return self.ctrl(obs, self._held)
        with torch.no_grad():
            logits = self.model.actor(x)
        if self.greedy:
            a = int(torch.argmax(logits, dim=-1).item())
        else:
            a = int(torch.multinomial(torch.softmax(logits, dim=-1), 1, generator=self.gen).item())
        self._held, self._left = a, self.action_repeat - 1
        return self.ctrl(obs, a)


def _needs_privileged(cfg: VecPPOConfig) -> bool:
    # the teacher's maps, and o for the KL mask, come from info; o is always there, the maps only when computed
    return bool(critic_channels(cfg.critic_variant)[1]) or cfg.actor_inputs != "student" or (
        cfg.teacher_path is not None)


LOG_FIELDS = ("actor_inputs", "env_version", "episode_set_hash", "threshold_a", "config_hash", "seed",
              "critic_variant", "global_step", "episode", "episode_seed", "drone_present", "ever_confirmable",
              "ep_return", "ep_length", "correct", "false_confirmations", "entropy", "value_loss", "kl", "sps",
              "kl_weight", "advisor_w")


def load_reference_returns(path: str) -> Dict[int, float]:
    """episode_seed -> training return, from a ppovec_*.csv training log (the teacher-free learner for kl_adapt
    'tgrl')."""
    with open(path, encoding="utf-8") as fh:
        return {int(r["episode_seed"]): float(r["ep_return"]) for r in csv.DictReader(fh)}


def tgrl_step(kl: float, diffs: List[float], cfg: "VecPPOConfig") -> float:
    """One TGRL update of the teacher weight: up when the guided student out-earns the teacher-free learner on the
    same episodes, down when it falls behind."""
    if not diffs:
        return kl
    d = float(np.mean(diffs[-cfg.tgrl_window:]))
    return float(min(cfg.tgrl_max, max(0.0, kl + cfg.tgrl_lr * d)))


def train_vec(cfg: VecPPOConfig) -> Dict[str, Any]:
    from rl.env import SkyEnv
    if cfg.critic_variant == "shuffled":
        raise ValueError("the vectorised trainer does not implement the 'shuffled' critic; use rl.agents.ppo")
    if cfg.actor_inputs not in ACTOR_INPUTS:
        raise ValueError(f"actor_inputs must be one of {tuple(ACTOR_INPUTS)}")
    critic_channels(cfg.critic_variant)
    torch.set_num_threads(max(1, int(cfg.torch_num_threads)))
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    N, T = cfg.num_envs, cfg.num_steps
    envs = [SkyEnv(compute_privileged=_needs_privileged(cfg), condition=cfg.condition) for _ in range(N)]
    ep_counter = [0] * N

    def ep_seed(e: int) -> int:
        return cfg.seed * SEED_STRIDE_RUN + e * SEED_STRIDE_ENV + ep_counter[e]

    obs, infos = [], []
    for e, env in enumerate(envs):
        o, i = env.reset(seed=ep_seed(e))
        obs.append(o)
        infos.append(i)
    cfg.env_version = str(infos[0].get("env_version", "unset"))
    A = float(infos[0].get("threshold_A", C.FROZEN["confirmation"]["threshold_A"]))
    cfg.threshold_a = A

    def inputs(o, i):
        a = actor_obs(o)                                         # audit (I1) every step
        p = privileged_from_info(i)
        return actor_input(cfg.actor_inputs, a, p), build_critic_input(cfg.critic_variant, a, p)

    def batch_inputs():
        xs = [inputs(o, i) for o, i in zip(obs, infos)]
        return torch.cat([x[0] for x in xs]), torch.cat([x[1] for x in xs])

    ax, cx = batch_inputs()
    a_lay, c_lay = actor_layout(cfg.actor_inputs), critic_layout(cfg.critic_variant)
    assert sum(n for _, n in a_lay) == ax.shape[1] and sum(n for _, n in c_lay) == cx.shape[1], "input layout mismatch"
    model = ScaledActorCritic(a_lay, c_lay, A, n_decisions(cfg.action_space), cfg.hidden_dim, cfg.arch)
    teacher = t_cfg = scripted = None
    if is_scripted(cfg.teacher_path):                     # a scripted search teacher (rl/agents/scripted_teacher.py)
        if cfg.teacher_path not in SCRIPTED:
            raise ValueError(f"scripted teachers: {tuple(SCRIPTED)}")
        if cfg.action_space != "target" or cfg.actor_inputs != "student":
            raise ValueError("a scripted teacher guides a student actor with look-target actions")
        teacher, scripted = "scripted", replace(SCRIPTED[cfg.teacher_path], eps=float(cfg.teacher_eps))
    elif cfg.teacher_path is not None:
        teacher, t_cfg = load(cfg.teacher_path)
        teacher.eval()
        if t_cfg.action_space != cfg.action_space or t_cfg.action_repeat != cfg.action_repeat:
            raise ValueError("teacher and student must share the action space and the decision interval")
        if cfg.actor_inputs != "student":
            raise ValueError("only a student actor is guided by a teacher")
    if cfg.kl_adapt not in ("fade", "tgrl"):
        raise ValueError("kl_adapt must be 'fade' or 'tgrl'")
    ref_returns: Dict[int, float] = {}
    pair_diffs: List[float] = []
    kl_tgrl = cfg.kl_coef
    if cfg.kl_adapt == "tgrl":
        if teacher is None or not cfg.tgrl_ref:
            raise ValueError("kl_adapt 'tgrl' needs a teacher and tgrl_ref (the teacher-free learner's training log)")
        ref_returns = load_reference_returns(cfg.tgrl_ref)
    aux = aux_opt = None
    last_w = float("nan")
    if cfg.advisor_alpha > 0.0:
        if teacher is None:
            raise ValueError("advisor_alpha needs a teacher")
        aux = ScaledActorCritic(a_lay, a_lay, A, n_decisions(cfg.action_space), cfg.hidden_dim, cfg.arch)
        aux_opt = optim.Adam(aux.parameters(), lr=cfg.learning_rate, eps=1e-5)

    def teacher_batch() -> tuple[torch.Tensor, torch.Tensor]:
        """(teacher log-probabilities, o) for the current observations of every environment."""
        xs, os_ = [], []
        for e_, (o, i) in enumerate(zip(obs, infos)):
            p = privileged_from_info(i)
            if scripted is not None:                     # raw maps: Filter 1 only (the MWIR key is the shared one)
                cell, z = choose_target(o, p, ctrls[e_].tracker.pointing, scripted, A)
                xs.append(st_log_probs(target_index(cell, z), scripted)[None])
            else:
                xs.append(actor_input(t_cfg.actor_inputs, actor_obs(o), p))
            o_ = float(p[CONFIRMABLE_KEY][0])
            if cfg.kl_mask_free:                                 # truth_vec flags: drone_present, in_sector, o
                o_ = max(o_, 1.0 - float(p[TRUTH_VEC_KEY][-3]))
            os_.append(o_)
        if scripted is not None:
            return torch.cat(xs), torch.as_tensor(os_, dtype=torch.float32)
        with torch.no_grad():
            lp = torch.log_softmax(teacher.actor(torch.cat(xs)), dim=-1)
        return lp, torch.as_tensor(os_, dtype=torch.float32)
    ctrls = [Controller(cfg.action_space) for _ in range(N)]
    optimizer = optim.Adam(model.parameters(), lr=cfg.learning_rate, eps=1e-5)

    cfg_h = config_hash(cfg)
    rows: List[Dict[str, Any]] = []
    csv_path = None
    if cfg.log_dir:
        Path(cfg.log_dir).mkdir(parents=True, exist_ok=True)
        csv_path = Path(cfg.log_dir) / f"ppovec_{cfg.actor_inputs}_{cfg.critic_variant}_seed{cfg.seed}_{cfg_h}.csv"

    batch = N * T
    num_updates = max(1, cfg.total_timesteps // (batch * cfg.action_repeat))   # total_timesteps: env steps
    mb = batch // cfg.num_minibatches
    ep_ret = np.zeros(N)
    ep_len = np.zeros(N, dtype=int)
    ep_false = np.zeros(N, dtype=int)
    global_step = episodes = env_steps = 0           # global_step counts decisions, env_steps environment steps
    last_ent = last_vl = last_kl = last_klw = float("nan")
    t0 = time.perf_counter()

    for update in range(num_updates):
        if cfg.anneal_lr:
            optimizer.param_groups[0]["lr"] = cfg.learning_rate * (1.0 - update / num_updates)
        b_ax = torch.zeros((T, N, ax.shape[1]))
        b_cx = torch.zeros((T, N, cx.shape[1]))
        b_act = torch.zeros((T, N), dtype=torch.long)
        b_lp = torch.zeros((T, N))
        b_val = torch.zeros((T, N))
        b_rew = np.zeros((T, N), dtype=np.float32)
        b_done = np.zeros((T, N), dtype=np.float32)
        if teacher is not None:
            b_tlp = torch.zeros((T, N, n_decisions(cfg.action_space)))
            b_o = torch.zeros((T, N))
        for t in range(T):
            with torch.no_grad():
                act, lp, _, val = model.get_action_and_value(ax, cx)
            b_ax[t], b_cx[t], b_act[t], b_lp[t], b_val[t] = ax, cx, act, lp, val
            if teacher is not None:
                b_tlp[t], b_o[t] = teacher_batch()
            acts = act.numpy()
            for e, env in enumerate(envs):
                r_sum, done = 0.0, False
                for _k in range(cfg.action_repeat):
                    o, r, te, tr, i = env.step(ctrls[e](obs[e], int(acts[e])))
                    obs[e] = o
                    r_sum += r
                    ep_len[e] += 1
                    env_steps += 1
                    ep_false[e] += int(i["events"]["false_confirmation"])
                    done = te or tr
                    if done:
                        break
                ep_ret[e] += r_sum
                b_rew[t, e] = r_sum
                b_done[t, e] = float(done)
                if done:
                    truth = i["truth"]
                    rows.append(dict(
                        actor_inputs=cfg.actor_inputs, env_version=cfg.env_version, episode_set_hash="train-stream",
                        threshold_a=A, config_hash=cfg_h, seed=cfg.seed, critic_variant=cfg.critic_variant,
                        global_step=env_steps, episode=episodes, episode_seed=ep_seed(e),
                        drone_present=int(bool(truth["drone_present"])),
                        ever_confirmable=int(bool(truth["ever_confirmable"])), ep_return=float(ep_ret[e]),
                        ep_length=int(ep_len[e]), correct=int(bool(i["events"]["correct"])),
                        false_confirmations=int(ep_false[e]), entropy=last_ent, value_loss=last_vl, kl=last_kl,
                        sps=env_steps / (time.perf_counter() - t0), kl_weight=last_klw, advisor_w=last_w))
                    if ref_returns and ep_seed(e) in ref_returns:
                        pair_diffs.append(float(ep_ret[e]) - ref_returns[ep_seed(e)])
                    episodes += 1
                    ep_ret[e], ep_len[e], ep_false[e] = 0.0, 0, 0
                    ep_counter[e] += 1
                    o, i = env.reset(seed=ep_seed(e))
                    ctrls[e].reset()
                obs[e], infos[e] = o, i
            ax, cx = batch_inputs()
        global_step += batch

        with torch.no_grad():
            next_val = model.get_value(cx).numpy()
        vals = b_val.numpy()
        adv = np.zeros((T, N), dtype=np.float32)
        last = np.zeros(N, dtype=np.float32)
        for t in reversed(range(T)):
            nv = next_val if t == T - 1 else vals[t + 1]
            nonterm = 1.0 - b_done[t]
            delta = b_rew[t] + cfg.gamma * nv * nonterm - vals[t]
            last = delta + cfg.gamma * cfg.gae_lambda * nonterm * last
            adv[t] = last
        ret = adv + vals

        f_ax, f_cx = b_ax.reshape(batch, -1), b_cx.reshape(batch, -1)
        f_act, f_lp = b_act.reshape(-1), b_lp.reshape(-1)
        f_adv, f_ret = torch.as_tensor(adv.reshape(-1)), torch.as_tensor(ret.reshape(-1))
        kl_now = 0.0
        if teacher is not None:
            f_tlp = b_tlp.reshape(batch, -1)
            f_w = b_o.reshape(-1) if (cfg.kl_mask_o or cfg.kl_mask_free) else torch.ones(batch)
            if cfg.kl_adapt == "tgrl":
                kl_tgrl = tgrl_step(kl_tgrl, pair_diffs, cfg) if update > 0 else kl_tgrl
                kl_now = kl_tgrl
            else:
                fade = max(1.0, cfg.kl_fade_frac * num_updates)
                kl_now = cfg.kl_coef * max(0.0, 1.0 - update / fade)
            last_klw = kl_now
        for _ in range(cfg.update_epochs):
            idx = np.random.permutation(batch)
            for s in range(0, batch, mb):
                j = idx[s:s + mb]
                _, nlp, ent, nv = model.get_action_and_value(f_ax[j], f_cx[j], f_act[j])
                ratio = torch.exp(nlp - f_lp[j])
                a = f_adv[j]
                a = (a - a.mean()) / (a.std() + 1e-8)
                pg = torch.max(-a * ratio, -a * torch.clamp(ratio, 1 - cfg.clip_coef, 1 + cfg.clip_coef)).mean()
                vl = 0.5 * ((nv - f_ret[j]) ** 2).mean()
                loss = pg - cfg.ent_coef * ent.mean() + cfg.vf_coef * vl
                if aux is not None:                                    # imitation-only auxiliary actor
                    w0 = f_w[j]
                    if float(w0.sum()) > 0:
                        t_lp = f_tlp[j]
                        x_lp = torch.log_softmax(aux.actor(f_ax[j]), dim=-1)
                        kl_aux = (t_lp.exp() * (t_lp - x_lp)).sum(-1)
                        aux_loss = (kl_aux * w0).sum() / w0.sum()
                        aux_opt.zero_grad()
                        aux_loss.backward()
                        nn.utils.clip_grad_norm_(aux.parameters(), cfg.max_grad_norm)
                        aux_opt.step()
                if kl_now > 0.0:
                    w = f_w[j]
                    n_w = w.sum()                    # steps under the o mask; the imitability weight is not renormalised
                    if aux is not None and float(w.sum()) > 0:
                        with torch.no_grad():
                            x_lp = torch.log_softmax(aux.actor(f_ax[j]), dim=-1)
                            imit = torch.exp(-cfg.advisor_alpha * (f_tlp[j].exp() * (f_tlp[j] - x_lp)).sum(-1))
                        last_w = float(((imit * w).sum() / w.sum()).item())
                        w = w * imit
                    if float(w.sum()) > 0:
                        s_lp = torch.log_softmax(model.actor(f_ax[j]), dim=-1)
                        t_lp = f_tlp[j]
                        kl = (t_lp.exp() * (t_lp - s_lp)).sum(-1)          # KL(teacher || student) per step
                        loss = loss + kl_now * (kl * w).sum() / n_w
                        last_kl = float(((kl * w).sum() / w.sum()).item())
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                optimizer.step()
                last_ent, last_vl = float(ent.mean().item()), float(vl.item())

        if csv_path is not None and (update % 10 == 9 or update == num_updates - 1):
            _write(csv_path, rows)
        if cfg.save_path and (update % 25 == 24 or update == num_updates - 1):
            save(model, cfg, cfg.save_path)

    return dict(model=model, config=cfg, config_hash=cfg_h, global_step=env_steps, decisions=global_step, episodes=episodes, rows=rows,
                csv_path=str(csv_path) if csv_path else None,
                sps=env_steps / (time.perf_counter() - t0))


def _write(path: Path, rows: List[Dict[str, Any]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(LOG_FIELDS))
        w.writeheader()
        w.writerows(rows)


def save(model: ScaledActorCritic, cfg: VecPPOConfig, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state_dict=model.state_dict(), config=asdict(cfg), config_hash=config_hash(cfg)), path)


def load(path: str) -> tuple[ScaledActorCritic, VecPPOConfig]:
    blob = torch.load(path, map_location="cpu", weights_only=False)
    cfg = VecPPOConfig(**{k: v for k, v in blob["config"].items() if k in {f.name for f in fields(VecPPOConfig)}})
    model = ScaledActorCritic(actor_layout(cfg.actor_inputs), critic_layout(cfg.critic_variant), cfg.threshold_a,
                              n_decisions(cfg.action_space), cfg.hidden_dim, cfg.arch)
    model.load_state_dict(blob["state_dict"])
    return model, cfg
