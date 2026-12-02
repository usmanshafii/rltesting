"""M4-05: the policies the demo simulator plays, by name, and the choice of episodes that tell the story.

    make_policy("raster")                     the raster-scan baseline        (rl/baselines/raster.py)
    make_policy("bayes2") / "bayes4"          Bayesian search on 2 or 4 bands (rl/baselines/bayes_search.py;
                                              bayes4 confirms on all four cameras: a non-deployable reference)
    make_policy("random")                     uniform random actions
    make_policy("ppo:f_symmetric_s2")         a trained checkpoint, by run tag (searched in the model folders)
    make_policy("rl/runs/ppo/x/model.pt")     a trained checkpoint, by path
    make_policy("Guided student=ppo:g_priv_s2")   any of the above with a display label
    make_policy("standin-guided")             STAND-IN until the guided student's checkpoint is available

Checkpoints are those of rl/agents/ppo_vec.py (VecPPOConfig + state dict; loaded with its `load`). A student checkpoint
(actor_inputs "student") plays exactly as in the evaluation runner (StudentPolicy, greedy). A teacher checkpoint
(actor_inputs other than "student") reads info["privileged"] and is marked "training only": it is shown to explain the
method, never as a deployed result.

Model folders searched for `ppo:<tag>`, in order: the `--models` folders given, $RL_MODELS (os.pathsep-separated),
rl/runs/ppo/ (where training writes), models/ (a copy of the project's shared models folder). A tag is the run folder's
name: <folder>/<tag>/model.pt.

Story episodes (`story_episodes`): from the test-set rows the training code writes (rl/results/ppo/<arm>_s<seed>_test.csv),
the drone episodes that one arm confirms and another misses most often, across seeds, restricted to drones the deployed
cameras could confirm (observability class `dwell` or `at_once`): drones whose photons reach RGB or uncooled LWIR.
Drones never confirmable by the deployed cameras (class `never`) are left out, as the project goal says.
"""
from __future__ import annotations

import csv
import os
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from rl import contracts as C

RL_ROOT = C.RL_ROOT
DEFAULT_MODEL_DIRS = (RL_ROOT / "runs" / "ppo", RL_ROOT.parent / "models")
RESULTS_DIR = RL_ROOT / "results" / "ppo"
TEST_SEEDS = range(91_000, 92_000)          # rl/scripts/train_ppo.py EPISODE_SETS["test"]

NICE_NAMES = {                              # run-tag prefix -> display name (grade: naming only)
    "f_symmetric": "Plain PPO (deployed cameras)",
    "f_gated": "PPO + privileged critic",
    "g_priv": "Teacher-guided PPO (privileged teacher)",
    "g_ctrl": "Teacher-guided PPO (control teacher)",
    "teacher": "Privileged teacher (training only)",
}


def model_dirs(extra=()) -> list[Path]:
    env = [Path(p) for p in os.environ.get("RL_MODELS", "").split(os.pathsep) if p]
    return [Path(p) for p in extra] + env + list(DEFAULT_MODEL_DIRS)


def find_model(tag: str, extra_dirs=()) -> Path | None:
    for d in model_dirs(extra_dirs):
        p = d / tag / "model.pt"
        if p.is_file():
            return p
    return None


def nice_name(tag: str) -> str:
    m = re.match(r"(.+?)_s(\d+)$", tag)
    base, seed = (m.group(1), m.group(2)) if m else (tag, None)
    for k, v in NICE_NAMES.items():
        if base == k or base.startswith(k + "_") or base.startswith(k):
            return v + (f", seed {seed}" if seed else "")
    return tag


# ------------------------------------------------------------------------------------------------ policies
class TrainedStudent:
    """A student checkpoint, played as the evaluation runner plays it (rl.agents.ppo_vec.StudentPolicy, greedy)."""

    bands = "student"
    needs_info = False

    def __init__(self, path, label: str | None = None, greedy: bool = True):
        from rl.agents.ppo_vec import StudentPolicy, load
        model, cfg = load(str(path))
        self.cfg, self.path = cfg, Path(path)
        tag = self.path.parent.name
        self.inner = StudentPolicy(model, greedy=greedy, seed=cfg.seed, tag=tag, action_repeat=cfg.action_repeat,
                                   action_space=cfg.action_space)
        self.label = label or nice_name(tag)
        self.note = f"{cfg.critic_variant} critic, {cfg.action_space} actions" + (
            ", guided by a teacher" if cfg.teacher_path else "")

    def config(self) -> dict:
        return dict(policy="ppo_student", path=str(self.path), **self.inner.config())

    def reset(self, seed=None) -> None:
        self.inner.reset(seed)

    def __call__(self, obs):
        return self.inner(obs)

    def look_target(self):
        if self.inner.action_space != "target":
            return None
        from rl.agents.ppo_vec import decode_target
        return decode_target(self.inner._held)


class TrainedTeacher:
    """A privileged teacher checkpoint: reads the privileged maps in info (training only; never a deployed arm).
    It acts like rl/scripts/train_ppo._teacher_rows: one decision every action_repeat steps, greedy, steered by the
    same look-target controller."""

    bands = "student"
    needs_info = True

    def __init__(self, path, label: str | None = None):
        from rl.agents.ppo_vec import Controller, load
        model, cfg = load(str(path))
        self.model, self.cfg, self.path = model, cfg, Path(path)
        self.ctrl = Controller(cfg.action_space)
        self.label = label or nice_name(self.path.parent.name)
        self.note = "TRAINING ONLY: sees the cooled LWIR and MWIR maps"
        self._held, self._left = C.DWELL, 0

    def config(self) -> dict:
        return dict(policy="ppo_teacher", path=str(self.path), actor_inputs=self.cfg.actor_inputs)

    def reset(self, seed=None) -> None:
        self.ctrl.reset()
        self._held, self._left = C.DWELL, 0

    def __call__(self, obs, info):
        import torch
        from rl.agents.inputs import actor_obs, privileged_from_info
        from rl.agents.ppo import actor_input
        if self._left == 0:
            x = actor_input(self.cfg.actor_inputs, actor_obs(obs), privileged_from_info(info))
            with torch.no_grad():
                self._held = int(torch.argmax(self.model.actor(x)).item())
            self._left = self.cfg.action_repeat
        self._left -= 1
        return self.ctrl(obs, self._held)

    def look_target(self):
        if self.cfg.action_space != "target":
            return None
        from rl.agents.ppo_vec import decode_target
        return decode_target(self._held)


class PrivilegedHintStandIn:
    """STAND-IN for a guided student until its checkpoint is available (grade C, for rehearsing the demo only).
    Bayesian search whose posterior also adds the training-only evidence maps, so it looks where the privileged
    cameras saw something. It confirms on the deployed evidence like every arm, but it reads info["privileged"], so it
    is NOT deployable and its result is not a result of the project."""

    bands = "student"
    needs_info = True
    label = "STAND-IN guided student"
    note = "STAND-IN: Bayes search + privileged hint"

    def __init__(self, zoom: int | None = None):
        from rl.baselines.bayes_search import BayesSearchPolicy
        self.inner = BayesSearchPolicy("student") if zoom is None else BayesSearchPolicy("student", zoom)

    def config(self) -> dict:
        return dict(policy="standin_privileged_hint", zoom=self.inner.zoom)

    def reset(self, seed=None) -> None:
        self.inner.reset(seed)

    def __call__(self, obs, info):
        from rl.baselines.bayes_search import best_cell
        priv = info.get("privileged", {})
        hint = sum(np.asarray(priv.get(f"evidence_{b}", 0.0), float) for b in C.PRIVILEGED_BANDS)
        o = dict(obs)
        o["evidence"] = np.asarray(obs["evidence"], float) + hint
        self.inner.tracker.update(obs)
        self.inner.target = best_cell(o, self.inner.tracker.pointing)
        return self.inner.tracker.steer(self.inner.target, self.inner.zoom)

    def look_target(self):
        return None if self.inner.target is None else (self.inner.target, self.inner.zoom)


def _labelled(policy, label: str | None):
    if label:
        policy.label = label
    return policy


def make_policy(name: str, model_dirs_extra=(), fallback: str | None = None):
    """A policy from its name (module docstring). `fallback`: used, and marked STAND-IN, when a checkpoint is
    missing (so the demo still runs before training ends)."""
    label = None
    if "=" in name:
        label, name = (s.strip() for s in name.split("=", 1))
    key = name.lower()
    if key == "raster":
        from rl.baselines.raster import RasterPolicy
        p = RasterPolicy()
        p.label = "Raster scan (baseline)"
        return _labelled(p, label)
    if key in ("bayes", "bayes2", "bayes4"):
        from rl.baselines.bayes_search import BayesSearchPolicy
        p = BayesSearchPolicy("four" if key == "bayes4" else "student")
        p.label = "Bayes search, 4 cameras (reference)" if key == "bayes4" else "Bayes search (baseline)"
        if key == "bayes4":
            p.note = "not deployable: confirms on all four cameras"
        return _labelled(p, label)
    if key == "random":
        from rl.baselines.random_policy import RandomPolicy
        p = RandomPolicy(seed=0)
        p.label = "Random (floor)"
        return _labelled(p, label)
    if key in ("standin-guided", "standin"):
        return _labelled(PrivilegedHintStandIn(), label)
    path = None
    if key.startswith("ppo:"):
        path = find_model(name[4:], model_dirs_extra)
        if path is None:
            if fallback:
                p = make_policy(fallback, model_dirs_extra)
                p.label = "STAND-IN for " + (label or nice_name(name[4:]))
                p.note = f"model '{name[4:]}' not found: playing {fallback}"
                return p
            raise FileNotFoundError(f"no model.pt for tag {name[4:]!r} in {[str(d) for d in model_dirs(model_dirs_extra)]}")
    elif name.endswith(".pt"):
        path = Path(name)
        if not path.is_file():
            raise FileNotFoundError(name)
    else:
        raise ValueError(f"unknown policy {name!r}")
    from rl.agents.ppo_vec import load
    _, cfg = load(str(path))
    if cfg.actor_inputs == "student":
        return TrainedStudent(path, label)
    return TrainedTeacher(path, label)


# The default line-up: baselines, plain PPO, and the guided student (stand-ins until the checkpoints exist).
DEFAULT_LINEUP = (
    ("Bayes search (baseline)=bayes2", None),
    ("ppo:f_symmetric_s2", "bayes2"),
    ("ppo:g_priv_s2", "standin-guided"),
)


def default_lineup(model_dirs_extra=()) -> list:
    return [make_policy(n, model_dirs_extra, fallback=f) for n, f in DEFAULT_LINEUP]


# ------------------------------------------------------------------------------------------------ story episodes
def _read_rows(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _true(v) -> bool:
    return str(v) in ("True", "true", "1")


def arm_rows(arm: str, results_dir=RESULTS_DIR, split: str = "test") -> dict[int, list[dict]]:
    """{run seed: rows} for an arm's per-episode test rows (<arm>_s<seed>_<split>.csv), or a baseline's."""
    out = {}
    d = Path(results_dir)
    for p in sorted(d.glob(f"{arm}_s*_{split}.csv")):
        m = re.match(rf"{re.escape(arm)}_s(\d+)_{split}$", p.stem)
        if m:
            out[int(m.group(1))] = _read_rows(p)
    base = d / f"baseline_{arm}_{split}.csv"
    if not out and base.is_file():
        out[0] = _read_rows(base)
    return out


def story_episodes(better: str = "g_priv", worse: str = "f_symmetric", n: int = 5, results_dir=RESULTS_DIR,
                   drone: bool = True, seeds: tuple[int, ...] | None = None) -> list[dict]:
    """Episodes where `better` confirms the drone and `worse` misses it most often (rate over run seeds), among
    drones confirmable by the deployed cameras. drone=False instead ranks drone-free episodes by fewer false
    confirmations (the clutter story). Ties go to the longer-range confirmation, then the lower episode seed."""
    rb, rw = arm_rows(better, results_dir), arm_rows(worse, results_dir)
    if seeds:
        rb = {s: r for s, r in rb.items() if s in seeds}
        rw = {s: r for s, r in rw.items() if s in seeds}
    if not rb or not rw:
        return []

    def per_episode(rows_by_seed):
        acc = defaultdict(list)
        for rows in rows_by_seed.values():
            for r in rows:
                acc[int(r["episode_seed"])].append(r)
        return acc

    B, W = per_episode(rb), per_episode(rw)
    out = []
    for ep in sorted(set(B) & set(W)):
        b0 = B[ep][0]
        if _true(b0["drone_present"]) != drone:
            continue
        if drone:
            if b0["obs_class"] not in ("dwell", "at_once"):
                continue                                        # no photons for the deployed cameras: left out
            pb = float(np.mean([_true(r["correct"]) for r in B[ep]]))
            pw = float(np.mean([_true(r["correct"]) for r in W[ep]]))
            rng = [float(r["range_at_confirmation_m"]) for r in B[ep] if r["range_at_confirmation_m"]]
            out.append(dict(episode_seed=ep, obs_class=b0["obs_class"], better_rate=pb, worse_rate=pw,
                            gap=pb - pw, better_range_m=float(np.mean(rng)) if rng else 0.0))
        else:
            fb = float(np.mean([int(r["false_confirmations"]) for r in B[ep]]))
            fw = float(np.mean([int(r["false_confirmations"]) for r in W[ep]]))
            out.append(dict(episode_seed=ep, obs_class="absent", better_false=fb, worse_false=fw, gap=fw - fb,
                            better_range_m=0.0))
    out.sort(key=lambda d: (-d["gap"], -d["better_range_m"], d["episode_seed"]))
    return [d for d in out if d["gap"] > 0][:n]


def run_seed_of(policy) -> int | None:
    """The run seed of a trained policy (from its run tag), to pick story episodes for that very checkpoint."""
    p = getattr(policy, "path", None)
    m = re.search(r"_s(\d+)$", p.parent.name) if p is not None else None
    return int(m.group(1)) if m else None


def arm_of(policy) -> str | None:
    p = getattr(policy, "path", None)
    m = re.match(r"(.+?)_s\d+$", p.parent.name) if p is not None else None
    return m.group(1) if m else None
