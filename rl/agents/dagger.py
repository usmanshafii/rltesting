"""DAgger imitation with step mask on student confirmability o == 1 (M3-06)."""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from rl import contracts as C
from rl.agents.inputs import CONFIRMABLE_KEY, audit_actor_inputs, flatten_obs


def compute_masked_imitation_loss(
    student_logits: torch.Tensor,
    teacher_actions: torch.Tensor,
    confirmable_mask_o: torch.Tensor,
) -> torch.Tensor:
    """Cross-entropy loss applied ONLY on steps where student confirmability o == 1.

    If no steps have o == 1 in the batch, returns 0.0 (zero gradient, zero loss).
    """
    mask = (confirmable_mask_o.reshape(-1) > 0.5).to(dtype=torch.float32, device=student_logits.device)
    active_count = mask.sum()
    if active_count <= 0.0:
        return torch.zeros((), dtype=torch.float32, device=student_logits.device)

    per_step_ce = F.cross_entropy(student_logits, teacher_actions.reshape(-1).long(), reduction="none")
    return (per_step_ce * mask).sum() / active_count


def dagger_step_update(
    student_policy: nn.Module,
    optimizer: torch.optim.Optimizer,
    trajectories: List[Tuple[Dict[str, np.ndarray], int, float]],
    teacher_action_fn: Callable[[Dict[str, np.ndarray], Dict[str, np.ndarray]], int],
    priv_trajectories: List[Dict[str, np.ndarray]],
    device: torch.device = torch.device("cpu"),
) -> float:
    """Relabel visited states with teacher actions and update student only where o == 1.

    `priv_trajectories` holds rl.agents.inputs.privileged_from_info(info) per step; o is its "confirmable".
    """
    if not trajectories:
        return 0.0

    actor_batches: List[torch.Tensor] = []
    teacher_acts: List[int] = []
    o_masks: List[float] = []

    for actor_obs, _action_taken, _reward in trajectories:
        audit_actor_inputs(actor_obs)
        actor_batches.append(flatten_obs(actor_obs, C.STUDENT_OBS_KEYS, device=device).squeeze(0))

    for priv_obs in priv_trajectories:
        o_val = float(np.max(priv_obs.get(CONFIRMABLE_KEY, 0.0)))
        o_masks.append(1.0 if o_val > 0.5 else 0.0)

    while len(o_masks) < len(actor_batches):
        o_masks.append(0.0)

    for idx, (actor_obs, _, _) in enumerate(trajectories):
        priv_obs = priv_trajectories[idx] if idx < len(priv_trajectories) else {}
        t_act = teacher_action_fn(actor_obs, priv_obs)
        teacher_acts.append(int(t_act))

    student_policy.train()
    actor_x = torch.stack(actor_batches, dim=0)
    logits = student_policy.actor(actor_x) if hasattr(student_policy, "actor") else student_policy(actor_x)
    t_tensor = torch.as_tensor(teacher_acts, dtype=torch.long, device=device)
    o_tensor = torch.as_tensor(o_masks, dtype=torch.float32, device=device)

    loss = compute_masked_imitation_loss(logits, t_tensor, o_tensor)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return float(loss.item())

# ============================================================================ teacher -> student (DAgger loop)


def train_dagger_student(
    env,
    teacher: nn.Module,
    teacher_inputs: str = "teacher_gated",
    iterations: int = 5,
    steps_per_iteration: int = 2048,
    epochs: int = 4,
    minibatch_size: int = 256,
    learning_rate: float = 1e-3,
    beta0: float = 1.0,
    seed: int = 1,
    student: Optional[nn.Module] = None,
) -> Dict[str, object]:
    """DAgger (Ross, Gordon and Bagnell 2011) from a privileged teacher to a deployable student.

    Iteration i rolls out the mixture policy (teacher with probability beta0 * 0.5**i, else the student) in the
    student's environment, labels every visited state with the teacher's greedy action, adds it to the aggregated
    data set and fits the student's actor with the cross-entropy masked on o = 1 (steps the student could confirm;
    rl/PLAN.md, Filter 2). The student reads C.STUDENT_OBS_KEYS only (audited); the teacher reads its privileged
    inputs from `info`. Returns the student (an ActorCriticNet whose critic is untrained: fine-tune with
    rl.agents.ppo.train(..., init_model=student) to train it and to learn the steps with o = 0).
    """
    from rl.agents.inputs import ActorCriticNet, actor_obs, privileged_from_info
    from rl.agents.ppo import actor_input

    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    device = torch.device("cpu")
    obs, info = env.reset(seed=seed)
    h_dim = flatten_obs(actor_obs(obs), C.STUDENT_OBS_KEYS).shape[-1]
    n_actions = int(teacher.actor[-1].out_features)
    if student is None:
        student = ActorCriticNet(actor_dim=h_dim, critic_dim=h_dim, num_actions=n_actions)
    optimizer = torch.optim.Adam(student.actor.parameters(), lr=learning_rate)

    data_x: List[torch.Tensor] = []
    data_y: List[int] = []
    data_o: List[float] = []
    history: List[Dict[str, float]] = []
    episode = 0
    for it in range(iterations):
        beta = beta0 * 0.5 ** it
        for _ in range(steps_per_iteration):
            a = actor_obs(obs)
            p = privileged_from_info(info)
            sx = flatten_obs(a, C.STUDENT_OBS_KEYS, device)
            with torch.no_grad():
                t_act = int(torch.argmax(teacher.actor(actor_input(teacher_inputs, a, p, device)), -1).item())
                if rng.random() < beta:
                    act = t_act
                else:
                    act = int(torch.distributions.Categorical(logits=student.actor(sx)).sample().item())
            data_x.append(sx.squeeze(0))
            data_y.append(t_act)
            data_o.append(float(p[CONFIRMABLE_KEY][0]))
            obs, _, te, tr, info = env.step(act)
            if te or tr:
                episode += 1
                obs, info = env.reset(seed=seed + episode)

        X = torch.stack(data_x)
        Y = torch.as_tensor(data_y, dtype=torch.long)
        O = torch.as_tensor(data_o, dtype=torch.float32)
        student.train()
        last = 0.0
        for _ in range(epochs):
            perm = torch.as_tensor(rng.permutation(len(X)))
            for s in range(0, len(X), minibatch_size):
                idx = perm[s: s + minibatch_size]
                loss = compute_masked_imitation_loss(student.actor(X[idx]), Y[idx], O[idx])
                if loss.requires_grad:
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                last = float(loss.item())
        with torch.no_grad():
            on = O > 0.5
            agree = float((student.actor(X[on]).argmax(-1) == Y[on]).float().mean()) if on.any() else float("nan")
        history.append(dict(iteration=it, beta=beta, samples=len(X), o_share=float(O.mean()), loss=last,
                            agreement_on_o=agree))
    return {"student": student, "history": history}
