"""M3-07/M3-09: train vectorised PPO arms and evaluate them, and the baselines, on one frozen episode set.

    python -m rl.scripts.train_ppo train --arm symmetric --seed 1 --steps 2000000 [--set KEY=VALUE ...]
    python -m rl.scripts.train_ppo eval  --model rl/runs/ppo/<tag>/model.pt [--episodes dev]
    python -m rl.scripts.train_ppo baselines [--episodes dev]
    python -m rl.scripts.train_ppo table                      # one line per arm/seed from rl/results/ppo/*.json

Arms (the actor is always the deployable student: RGB + uncooled LWIR, invariant I1):
    symmetric  critic sees what the actor sees (plain PPO)
    gated      critic also sees the privileged cooled-LWIR and MWIR maps through Filters 1 and 2
    ungated    critic sees the raw privileged maps (no filters)
    truth      critic sees ground truth (an upper reference for the asymmetric-critic idea)

Episode sets (seed ranges used for nothing else; all draw the 'train' condition unless named):
    dev   seeds 90,000-90,299  (300 episodes: tuning and the per-run report)
    test  seeds 91,000-91,999  (1,000 episodes: the final numbers, run once per finished arm)
Results go to rl/results/ppo/<name>.json (summary) and .csv (per episode); models to rl/runs/ppo/ (git-ignored).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

EPISODE_SETS = {"dev": range(90_000, 90_300), "test": range(91_000, 92_000)}
RUNS = Path("rl/runs/ppo")
RESULTS = Path("rl/results/ppo")


def _parse_set(items):
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        try:
            v = json.loads(v)
        except json.JSONDecodeError:
            pass
        out[k] = v
    return out


def _episodes(name: str, condition: str = "train"):
    from rl.evaluation.episodes import episode_set
    return episode_set(name, list(EPISODE_SETS[name]), condition)


def _eval_chunk(args):
    kind, payload, seeds, condition = args
    import torch
    torch.set_num_threads(1)                        # one process per core
    from rl.evaluation.episodes import episode_set
    from rl.evaluation.evaluate import evaluate
    specs = episode_set("chunk", seeds, condition)
    if kind == "model":
        from rl.agents.ppo_vec import StudentPolicy, load
        model, cfg = load(payload["path"])
        pol = StudentPolicy(model, greedy=payload["greedy"], seed=cfg.seed, tag=payload["tag"],
                            action_repeat=cfg.action_repeat, action_space=cfg.action_space)
    elif kind == "random":
        from rl.baselines.random_policy import RandomPolicy
        pol = RandomPolicy(seed=0)
    elif kind == "raster":
        from rl.baselines.raster import RasterPolicy
        pol = RasterPolicy()
    elif kind == "teacher":
        return _teacher_rows(payload, specs)
    else:
        from rl.baselines.bayes_search import BayesSearchPolicy
        pol = BayesSearchPolicy(bands=payload["bands"])
    return evaluate(pol, specs, seed=payload.get("seed"))["rows"]


def _teacher_rows(payload: dict, specs: list) -> list:
    """A privileged teacher reads info["privileged"], which the evaluation runner never passes to a policy, so it
    has its own loop: the same environment (student bands, so it confirms on the student's evidence) with the
    privileged cameras on, the same per-episode rows as rl.evaluation.evaluate (observability class included)."""
    import torch
    from rl.agents.inputs import actor_obs, privileged_from_info
    from rl.agents.ppo import actor_input
    from rl.agents.ppo_vec import Controller, load
    from rl.env import SkyEnv
    model, cfg = load(payload["path"])
    env = SkyEnv(compute_privileged=True)
    ctrl = Controller(cfg.action_space)
    rows = []
    for spec in specs:
        gen = torch.Generator().manual_seed(cfg.seed * 1_000_003 + int(spec.seed))
        obs, info = env.reset(options={"episode_spec": spec})
        ctrl.reset()
        held, left, done = 0, 0, False
        ret, steps, in_sector, false_n, at_once, rng_conf = 0.0, 0, 0, 0, False, None
        while not done:
            if left == 0:
                x = actor_input(cfg.actor_inputs, actor_obs(obs), privileged_from_info(info))
                with torch.no_grad():
                    logits = model.actor(x)
                held = (int(torch.argmax(logits).item()) if payload["greedy"] else
                        int(torch.multinomial(torch.softmax(logits, -1), 1, generator=gen).item()))
                left = cfg.action_repeat
            left -= 1
            obs, r, te, tr, info = env.step(ctrl(obs, held))
            ret += r
            steps += 1
            false_n += int(info["events"]["false_confirmation"])
            if info["truth"]["drone_in_sector"]:
                in_sector += 1
                at_once = at_once or env._best_zoom(env.drone)[1] >= env.A
            if info["events"]["correct"]:
                rng_conf = float(info["truth"]["range_m"])
            done = te or tr
        t = info["truth"]
        cls = ("absent" if not t["drone_present"] else "never" if not t["ever_confirmable"]
               else "at_once" if at_once else "dwell")
        rows.append(dict(episode_seed=int(spec.seed), condition=spec.condition, drone_present=bool(t["drone_present"]),
                         obs_class=cls, correct=bool(info["events"]["correct"]), false_confirmations=false_n,
                         steps=steps, steps_in_sector=in_sector, range_at_confirmation_m=rng_conf, ret=float(ret),
                         threshold_A=env.A, seed=cfg.seed))
    return rows


def evaluate_parallel(kind: str, payload: dict, set_name: str, workers: int, condition: str = "train") -> dict:
    """Evaluate on a named set, split over processes; metrics computed on the joined rows (same as one process)."""
    from rl.evaluation.evaluate import CLASSES, _summary, leak_test
    from rl.evaluation.episodes import episode_set_hash
    seeds = list(EPISODE_SETS[set_name])
    chunks = [seeds[i::workers] for i in range(workers)]
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(workers) as p:          # spawn: torch threads do not survive fork
        parts = p.map(_eval_chunk, [(kind, payload, c, condition) for c in chunks])
    by_seed = {r["episode_seed"]: r for part in parts for r in part}
    rows = [by_seed[s] for s in seeds]
    h = episode_set_hash(_episodes(set_name, condition))
    for r in rows:
        r["episode_set_hash"] = h
    student = payload.get("bands", "student") == "student"
    return dict(episode_set=set_name, condition=condition, episode_set_hash=h, metrics=_summary(rows),
                by_class={c: _summary([r for r in rows if r["obs_class"] == c]) for c in CLASSES},
                leak_test=leak_test(rows) if student else {"status": "n/a"}, rows=rows)


def _write_result(name: str, res: dict, extra: dict) -> None:
    import csv
    RESULTS.mkdir(parents=True, exist_ok=True)
    rows = res.pop("rows")
    with open(RESULTS / f"{name}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (RESULTS / f"{name}.json").write_text(json.dumps({**extra, **res}, indent=1, default=str), encoding="utf-8")
    m = res["metrics"]
    print(f"{name}: confirm {m['confirm_rate']:.3f} (confirmable {m['confirm_rate_confirmable']:.3f}), "
          f"false/h {m['false_per_hour']:.2f}, return {m['mean_return']:.3f}, leak {res['leak_test'].get('status')}",
          flush=True)


def cmd_train(a) -> None:
    from rl.agents.ppo_vec import VecPPOConfig, train_vec
    tag = a.tag or f"{a.arm}_s{a.seed}"
    if a.teacher:
        a.set = list(a.set or []) + [f"teacher_path={json.dumps(a.teacher)}"]
    over = _parse_set(a.set)
    cfg = VecPPOConfig(seed=a.seed, total_timesteps=a.steps, critic_variant=a.arm, log_dir=str(RUNS / tag),
                       save_path=str(RUNS / tag / "model.pt"), **over)
    out = train_vec(cfg)
    rows = out["rows"]
    tail = rows[-300:]
    drone = [r for r in tail if r["drone_present"]]
    print(f"{tag}: {out['global_step']} steps, {out['sps']:.0f} steps/s; last 300 training episodes: confirm "
          f"{sum(r['correct'] for r in drone) / max(1, len(drone)):.3f}, return "
          f"{sum(r['ep_return'] for r in tail) / max(1, len(tail)):.3f}", flush=True)
    if a.eval and cfg.actor_inputs != "student":
        res = evaluate_parallel("teacher", dict(path=cfg.save_path, greedy=not a.stochastic, tag=tag, seed=a.seed,
                                                bands="teacher"), a.eval, a.workers)
        _write_result(f"{tag}_{a.eval}", res, dict(arm=f"teacher:{cfg.actor_inputs}", seed=a.seed, tag=tag,
                                                    steps=out["global_step"], config_hash=out["config_hash"],
                                                    config=vars(cfg), greedy=not a.stochastic, train_sps=out["sps"]))
    elif a.eval:
        res = evaluate_parallel("model", dict(path=cfg.save_path, greedy=not a.stochastic, tag=tag, seed=a.seed),
                                a.eval, a.workers)
        _write_result(f"{tag}_{a.eval}", res, dict(arm=a.arm, seed=a.seed, tag=tag, steps=out["global_step"],
                                                    config_hash=out["config_hash"], config=vars(cfg),
                                                    greedy=not a.stochastic, train_sps=out["sps"]))


def cmd_eval(a) -> None:
    from rl.agents.ppo_vec import load
    _, cfg = load(a.model)
    tag = a.tag or Path(a.model).parent.name
    res = evaluate_parallel("model", dict(path=a.model, greedy=not a.stochastic, tag=tag, seed=cfg.seed),
                            a.episodes, a.workers, a.condition)
    suffix = "" if a.condition == "train" else f"_{a.condition}"
    _write_result(f"{tag}_{a.episodes}{suffix}{'_stoch' if a.stochastic else ''}", res,
                  dict(arm=cfg.critic_variant, seed=cfg.seed, tag=tag, config=vars(cfg), greedy=not a.stochastic))


def cmd_baselines(a) -> None:
    for kind, payload, name in (("random", {}, "random"), ("raster", {}, "raster"),
                                ("bayes", {"bands": "student"}, "bayes2"), ("bayes", {"bands": "four"}, "bayes4")):
        res = evaluate_parallel(kind, payload, a.episodes, a.workers, a.condition)
        suffix = "" if a.condition == "train" else f"_{a.condition}"
        _write_result(f"baseline_{name}_{a.episodes}{suffix}", res, dict(arm=name, seed=None, tag=name))


def cmd_table(a) -> None:
    for p in sorted(RESULTS.glob("*.json")):
        d = json.loads(p.read_text())
        m = d["metrics"]
        print(f"{p.stem:40s} confirm {m['confirm_rate']:.3f}  confirmable {m['confirm_rate_confirmable']:.3f}  "
              f"false/h {m['false_per_hour']:6.2f}  return {m['mean_return']:7.3f}  "
              f"range {m['range_at_confirmation_mean_m']:6.0f}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--arm", default="symmetric")
    t.add_argument("--seed", type=int, default=1)
    t.add_argument("--steps", type=int, default=2_000_000)
    t.add_argument("--tag")
    t.add_argument("--teacher", help="path of a saved teacher model: teacher-guided PPO")
    t.add_argument("--set", nargs="*", help="VecPPOConfig overrides, KEY=VALUE")
    t.add_argument("--eval", default="dev", help="episode set to evaluate on after training ('' to skip)")
    t.add_argument("--stochastic", action="store_true")
    t.add_argument("--workers", type=int, default=1)
    e = sub.add_parser("eval")
    e.add_argument("--model", required=True)
    e.add_argument("--tag")
    e.add_argument("--episodes", default="dev")
    e.add_argument("--condition", default="train")
    e.add_argument("--stochastic", action="store_true")
    e.add_argument("--workers", type=int, default=4)
    b = sub.add_parser("baselines")
    b.add_argument("--episodes", default="dev")
    b.add_argument("--condition", default="train")
    b.add_argument("--workers", type=int, default=4)
    sub.add_parser("table")
    a = ap.parse_args(argv)
    {"train": cmd_train, "eval": cmd_eval, "baselines": cmd_baselines, "table": cmd_table}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
