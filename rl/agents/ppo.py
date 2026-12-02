"""CleanRL-style single-file PPO on rl.env.SkyEnv, with the I1 input audit, critic variants and CSV logging (M3).

    from rl.agents.ppo import PPOConfig, train, train_ppo
    train({"quick": True})                            # the short run of `python -m rl.scripts.check --quick`
    train({"critic_variant": "gated", "total_timesteps": 50_000, "log_dir": "rl/runs/ppo"})

The actor sees only the student observation (C.STUDENT_OBS_KEYS, audited every step); the critic sees what its
variant allows (rl.agents.inputs.VARIANT_SPEC), built from `info["privileged"]` and `info["truth"]` only.

PPO settings: the defaults below are CleanRL's published defaults for discrete-action PPO (Huang et al. 2022,
"The 37 implementation details of PPO"), not yet tuned for this task: grade C placeholders until M3-07 chooses and
freezes them in frozen.yaml (rl/PLAN.md section 2, "PPO settings: none yet").
"""

from __future__ import annotations

import csv
import hashlib
import json
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Dict, List, Optional

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from rl import contracts as C
from rl.agents.inputs import (
    ActorCriticNet,
    actor_obs,
    build_critic_input,
    critic_channels,
    flatten_obs,
    privileged_from_info,
    zero_privileged,
)
from rl.agents.shaping import PotentialShaper


@dataclass
class PPOConfig:
    seed: int = 1
    total_timesteps: int = 500_000
    num_steps: int = 128
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    update_epochs: int = 4
    minibatch_size: int = 64
    critic_variant: str = "symmetric"
    # The actor's inputs: "student" (deployable: C.STUDENT_OBS_KEYS only) or a privileged TEACHER, never deployed:
    # "teacher_gated" (h + gated privileged maps, Filter 1 and 2) or "teacher_ungated" (h + raw privileged maps).
    actor_inputs: str = "student"
    shaping_enabled: bool = False
    shaping_scale: float = 0.05
    allow_declare_action: bool = False  # learned declaration stays off unless the Tier-2 flag is on
    env_version: str = "unset"          # filled from the environment's info on reset (invariant I5)
    episode_set_hash: str = "none"
    threshold_a: float = float("nan")   # filled from the environment's info on reset (invariant I2)
    log_dir: Optional[str] = None
    torch_num_threads: int = 1


# The log schema: every row carries env version, episode-set hash, threshold A, config hash and seed (AGENTS.md 6).
ACTOR_INPUTS = {"student": None, "teacher_gated": "gated", "teacher_ungated": "ungated", "teacher_filter1": "filter1"}
LOG_FIELDS = ("actor_inputs", "env_version", "episode_set_hash", "threshold_a", "config_hash", "seed", "critic_variant",
              "global_step", "episode", "ep_return", "ep_length", "correct", "false_confirmations",
              "false_conf_per_hour", "entropy", "value_loss")


def config_hash(cfg: PPOConfig) -> str:
    payload = json.dumps(asdict(cfg), sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:12]


def _map_action_to_env(action: int, env: gym.Env, allow_declare: bool) -> int:
    n_actions = int(getattr(env.action_space, "n", C.N_ACTIONS))
    if not allow_declare and action >= C.N_ACTIONS:
        return C.DWELL                    # declare is not an action unless learned declaration is on
    return int(np.clip(action, 0, n_actions - 1))


def _needs_privileged(cfg: PPOConfig) -> bool:
    _, keys, _ = critic_channels(cfg.critic_variant)
    return bool(keys) or cfg.shaping_enabled or cfg.actor_inputs != "student"


def actor_input(actor_inputs: str, a: Dict[str, np.ndarray], p: Dict[str, np.ndarray],
                device: torch.device = torch.device("cpu")) -> torch.Tensor:
    """The actor's (1, n) input. "student" is the audited student observation only (invariant I1); the teacher
    variants add privileged maps and exist only in training (the teacher is never evaluated as a deployed arm)."""
    if actor_inputs not in ACTOR_INPUTS:
        raise ValueError(f"actor_inputs must be one of {tuple(ACTOR_INPUTS)}")
    if ACTOR_INPUTS[actor_inputs] is None:
        return flatten_obs(a, C.STUDENT_OBS_KEYS, device)
    return build_critic_input(ACTOR_INPUTS[actor_inputs], a, p, device)


def policy_fn(model: ActorCriticNet, actor_inputs: str = "student", greedy: bool = True):
    """policy(env, obs, info=None) -> action, for evaluation. A student policy reads `obs` only."""
    def act(env: gym.Env, obs: Any, info: Optional[Dict[str, Any]] = None) -> int:
        a = actor_obs(obs)
        p = privileged_from_info(info) if actor_inputs != "student" else {}
        with torch.no_grad():
            logits = model.actor(actor_input(actor_inputs, a, p))
        if greedy:
            return int(torch.argmax(logits, dim=-1).item())
        return int(torch.distributions.Categorical(logits=logits).sample().item())
    return act


def train_ppo(
    env: gym.Env,
    cfg: PPOConfig,
    shuffled_priv_pool: Optional[List[Dict[str, np.ndarray]]] = None,
    init_model: Optional[ActorCriticNet] = None,
) -> Dict[str, Any]:
    """Run PPO and return the model, summary metrics and the episode log rows.

    `init_model`: start the actor from these weights (for example a DAgger-trained student, then PPO fine-tuning);
    the critic starts fresh because its inputs depend on the critic variant.

    `shuffled_priv_pool`: privileged inputs (privileged_from_info) from other episodes for the "shuffled" critic.
    Without it, the "shuffled" critic reads the previous training episode's maps at the same step (all zeros during
    the first episode), so it never sees the current episode's maps.
    """
    critic_channels(cfg.critic_variant)                     # fail early on an unknown variant
    if cfg.actor_inputs not in ACTOR_INPUTS:
        raise ValueError(f"actor_inputs must be one of {tuple(ACTOR_INPUTS)}")
    torch.set_num_threads(max(1, int(cfg.torch_num_threads)))
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    device = torch.device("cpu")

    obs, info = env.reset(seed=cfg.seed)
    if isinstance(info, dict):
        cfg.env_version = str(info.get("env_version", cfg.env_version))
        cfg.threshold_a = float(info.get("threshold_A", cfg.threshold_a))

    prev_ep_priv: List[Dict[str, np.ndarray]] = []
    cur_ep_priv: List[Dict[str, np.ndarray]] = []
    pool_i = 0

    def shuffled_for(t: int) -> Optional[Dict[str, np.ndarray]]:
        if cfg.critic_variant != "shuffled":
            return None
        if shuffled_priv_pool:
            return shuffled_priv_pool[(pool_i + t) % len(shuffled_priv_pool)]
        return prev_ep_priv[t % len(prev_ep_priv)] if prev_ep_priv else zero_privileged()

    def inputs(o: Any, inf: Dict[str, Any], t: int) -> tuple[torch.Tensor, torch.Tensor, Dict[str, np.ndarray]]:
        a = actor_obs(o)                                    # audit (I1) every step
        p = privileged_from_info(inf)
        return (actor_input(cfg.actor_inputs, a, p, device),
                build_critic_input(cfg.critic_variant, a, p, device, shuffled_priv_obs=shuffled_for(t)), p)

    ep_length = 0
    actor_x, critic_x, priv = inputs(obs, info, ep_length)
    raw_n_actions = int(getattr(env.action_space, "n", C.N_ACTIONS))
    num_actions = raw_n_actions if cfg.allow_declare_action else min(raw_n_actions, C.N_ACTIONS)

    model = ActorCriticNet(actor_dim=actor_x.shape[-1], critic_dim=critic_x.shape[-1],
                           num_actions=num_actions).to(device)
    if init_model is not None:
        model.actor.load_state_dict(init_model.actor.state_dict())
    optimizer = optim.Adam(model.parameters(), lr=cfg.learning_rate, eps=1e-5)
    shaper = PotentialShaper(gamma=cfg.gamma, scale=cfg.shaping_scale, enabled=cfg.shaping_enabled)

    cfg_h = config_hash(cfg)
    csv_path: Optional[Path] = None
    csv_rows: List[Dict[str, Any]] = []
    if cfg.log_dir is not None:
        Path(cfg.log_dir).mkdir(parents=True, exist_ok=True)
        csv_path = Path(cfg.log_dir) / f"ppo_{cfg.critic_variant}_seed{cfg.seed}_{cfg_h}.csv"

    num_updates = max(1, -(-cfg.total_timesteps // cfg.num_steps))
    global_step = episode_idx = 0
    ep_return, ep_false_conf, ep_correct = 0.0, 0, 0
    completed_returns: List[float] = []
    start_time = time.perf_counter()
    last_entropy = last_vloss = float("nan")
    phi_curr = shaper.potential(priv, episode_ended=False)

    for _update in range(num_updates):
        b_actor, b_critic, b_actions, b_logprobs, b_values = [], [], [], [], []
        b_rewards: List[float] = []
        b_dones: List[float] = []

        for _ in range(cfg.num_steps):
            if global_step >= cfg.total_timesteps:
                break
            global_step += 1
            cur_ep_priv.append(priv)

            with torch.no_grad():
                action, logprob, _, value = model.get_action_and_value(actor_x, critic_x)
            env_action = _map_action_to_env(int(action.item()), env, cfg.allow_declare_action)
            next_obs, raw_reward, terminated, truncated, next_info = env.step(env_action)
            done = bool(terminated or truncated)
            ep_length += 1

            next_priv = privileged_from_info(next_info)
            phi_next = shaper.potential(next_priv, episode_ended=done)
            reward = shaper.shaped_reward(float(raw_reward), phi_curr, phi_next, terminated_or_truncated=done)

            ep_return += float(raw_reward)
            events = next_info.get("events", {}) if isinstance(next_info, dict) else {}
            ep_false_conf += int(bool(events.get("false_confirmation", False)))
            ep_correct = max(ep_correct, int(bool(events.get("correct", False))))

            b_actor.append(actor_x.squeeze(0))
            b_critic.append(critic_x.squeeze(0))
            b_actions.append(action.squeeze(0))
            b_logprobs.append(logprob.squeeze(0))
            b_values.append(value.squeeze(0))
            b_rewards.append(reward)
            b_dones.append(float(done))

            if done:
                completed_returns.append(ep_return)
                elapsed_hours = max((time.perf_counter() - start_time) / 3600.0, 1e-6)
                csv_rows.append(dict(
                    actor_inputs=cfg.actor_inputs, env_version=cfg.env_version,
                    episode_set_hash=cfg.episode_set_hash, threshold_a=cfg.threshold_a,
                    config_hash=cfg_h, seed=cfg.seed, critic_variant=cfg.critic_variant, global_step=global_step,
                    episode=episode_idx, ep_return=ep_return, ep_length=ep_length, correct=ep_correct,
                    false_confirmations=ep_false_conf, false_conf_per_hour=ep_false_conf / elapsed_hours,
                    entropy=last_entropy, value_loss=last_vloss))
                episode_idx += 1
                ep_return, ep_length, ep_false_conf, ep_correct = 0.0, 0, 0, 0
                prev_ep_priv, cur_ep_priv = cur_ep_priv, []
                pool_i += 1
                next_obs, next_info = env.reset(seed=cfg.seed + episode_idx)
                next_priv = privileged_from_info(next_info)
                phi_next = shaper.potential(next_priv, episode_ended=False)

            obs, info, phi_curr = next_obs, next_info, phi_next
            actor_x, critic_x, priv = inputs(obs, info, ep_length)

        if not b_rewards:
            break

        with torch.no_grad():
            next_value = model.get_value(critic_x).item()

        rewards_arr = np.asarray(b_rewards, dtype=np.float32)
        dones_arr = np.asarray(b_dones, dtype=np.float32)
        values_arr = torch.stack(b_values).detach().cpu().numpy()

        # GAE; b_dones[t] = 1 when step t ended its episode (time limits treated as ends: time_left is observed).
        advantages = np.zeros_like(rewards_arr)
        last_gae = 0.0
        for t in reversed(range(len(rewards_arr))):
            next_val = next_value if t == len(rewards_arr) - 1 else values_arr[t + 1]
            next_non_terminal = 1.0 - dones_arr[t]
            delta = rewards_arr[t] + cfg.gamma * next_val * next_non_terminal - values_arr[t]
            last_gae = delta + cfg.gamma * cfg.gae_lambda * next_non_terminal * last_gae
            advantages[t] = last_gae

        returns = advantages + values_arr
        adv_t = torch.as_tensor(advantages, device=device)
        ret_t = torch.as_tensor(returns, device=device)
        act_t = torch.stack(b_actor)
        crit_t = torch.stack(b_critic)
        actions_t = torch.stack(b_actions)
        old_logprobs_t = torch.stack(b_logprobs)

        batch_size = len(rewards_arr)
        mb_size = min(cfg.minibatch_size, batch_size)
        for _ in range(cfg.update_epochs):
            idxs = np.random.permutation(batch_size)
            for start in range(0, batch_size, mb_size):
                mb_idx = idxs[start: start + mb_size]
                _, new_logprob, entropy, new_value = model.get_action_and_value(
                    act_t[mb_idx], crit_t[mb_idx], actions_t[mb_idx])
                ratio = torch.exp(new_logprob - old_logprobs_t[mb_idx])

                mb_adv = adv_t[mb_idx]
                if len(mb_idx) > 1:
                    mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                pg_loss = torch.max(-mb_adv * ratio,
                                    -mb_adv * torch.clamp(ratio, 1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef)).mean()
                v_loss = 0.5 * ((new_value - ret_t[mb_idx]) ** 2).mean()
                ent_loss = entropy.mean()
                loss = pg_loss - cfg.ent_coef * ent_loss + cfg.vf_coef * v_loss

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                optimizer.step()

                last_entropy = float(ent_loss.item())
                last_vloss = float(v_loss.item())

    if csv_path is not None and csv_rows:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(LOG_FIELDS))
            writer.writeheader()
            writer.writerows(csv_rows)

    return {
        "model": model,
        "config": cfg,
        "config_hash": cfg_h,
        "global_step": global_step,
        "episodes": episode_idx,
        "completed_returns": completed_returns,
        "mean_return_last_100": float(np.mean(completed_returns[-100:])) if completed_returns else float("nan"),
        "last_entropy": last_entropy,
        "last_value_loss": last_vloss,
        "csv_path": str(csv_path) if csv_path else None,
        "rows": csv_rows,
    }


# The short run of `python -m rl.scripts.check --quick`: two PPO updates on the real environment, enough to show the
# environment, the audit, the critic inputs and the update all connect. Not a learning test.
QUICK = dict(total_timesteps=256, num_steps=128, update_epochs=1, minibatch_size=64)


def train(config: Optional[Dict[str, Any] | PPOConfig] = None, env: Optional[gym.Env] = None,
          init_model: Optional[ActorCriticNet] = None) -> Dict[str, Any]:
    """Build PPOConfig from a dict and train on rl.env.SkyEnv (or the given env).

    Dict keys: any PPOConfig field; "quick": True for the check's short run; "actor_bands" ("student", "four",
    "four_shared") and "condition" for the environment. Privileged cameras are simulated only when the critic or
    shaping reads them.
    """
    if isinstance(config, PPOConfig):
        cfg, env_kw = config, {}
    else:
        d = dict(config or {})
        quick = bool(d.pop("quick", False))
        env_kw = {k: d.pop(k) for k in ("actor_bands", "condition") if k in d}
        names = {f.name for f in fields(PPOConfig)}
        unknown = sorted(set(d) - names)
        if unknown:
            raise ValueError(f"unknown PPO settings {unknown}")
        cfg = PPOConfig(**{**(QUICK if quick else {}), **d})
    if env is None:
        from rl.env import SkyEnv
        env = SkyEnv(compute_privileged=_needs_privileged(cfg), learned_declaration=cfg.allow_declare_action,
                     **env_kw)
    return train_ppo(env, cfg, init_model=init_model)
