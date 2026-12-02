"""M4-05: the demo simulator. Plays the same episode for several policies side by side.

    python -m rl.scripts.demo                                   # default line-up on a story episode, in a window
    python -m rl.scripts.demo --episode 91234                   # a chosen episode (seed of the 'train' condition)
    python -m rl.scripts.demo --story                           # episodes the guided student catches, plain PPO misses
    python -m rl.scripts.demo --story --out demo/story.gif      # save instead of showing (.gif, .mp4, .html, .png)
    python -m rl.scripts.demo --policies raster bayes2 ppo:f_symmetric_s2 "Guided=ppo:g_priv_s2"
    python -m rl.scripts.demo --save-log demo/ep.json ...       # record once ...
    python -m rl.scripts.demo --log demo/ep.json                # ... and replay anywhere (no torch needed)
    python -m rl.scripts.demo --list-story                      # print the story episodes and exit

Policy names: rl/evaluation/demo_policies.py (raster, bayes2, bayes4, random, ppo:<run tag>, a path to model.pt,
standin-guided; "Label=name" sets the column title). Missing checkpoints in the default line-up are replaced by
clearly marked stand-ins, so the demo runs before training ends. Models are looked up in --models, $RL_MODELS,
rl/runs/ppo/ and models/ (copy the project's shared models folder there).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

FALLBACK_EPISODES = (91_001, 91_000, 91_002)


def _policies(a) -> list:
    from rl.evaluation import demo_policies as D
    if not a.policies:
        return D.default_lineup(a.models)
    fallbacks = {"ppo:g_priv": "standin-guided", "ppo:f_": "bayes2"}
    out = []
    for name in a.policies:
        fb = next((v for k, v in fallbacks.items() if name.split("=")[-1].startswith(k)), None)
        out.append(D.make_policy(name, a.models, fallback=fb))
    return out


def _story(a, pols) -> list[int]:
    """Story episodes, checked on the very checkpoints shown: the guided column confirms, the plain column misses."""
    from rl.evaluation import demo_policies as D
    from rl.evaluation.viewer import record_episode
    better = next((p for p in pols if D.arm_of(p) == a.better), None)
    worse = next((p for p in pols if D.arm_of(p) == a.worse), None)
    cands = D.story_episodes(a.better, a.worse, n=40, results_dir=a.results)
    if not cands:
        print(f"no rows for {a.better} and {a.worse} in {a.results}; using episodes {FALLBACK_EPISODES}")
        return list(FALLBACK_EPISODES[:a.n])
    if better is None or worse is None or a.no_verify:
        return [c["episode_seed"] for c in cands[:a.n]]
    keep = []
    for c in cands:
        b = record_episode(better, c["episode_seed"])["outcome"]["correct"]
        w = record_episode(worse, c["episode_seed"])["outcome"]["correct"]
        print(f"  episode {c['episode_seed']} ({c['obs_class']}): {a.better} {c['better_rate']:.0%} of seeds, "
              f"{a.worse} {c['worse_rate']:.0%}; shown checkpoints: {'hit' if b else 'miss'} / {'hit' if w else 'miss'}")
        if b and not w:
            keep.append(c["episode_seed"])
        if len(keep) >= a.n:
            break
    return keep or [c["episode_seed"] for c in cands[:a.n]]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policies", nargs="*", help="policy names, one column each (default: the line-up)")
    ap.add_argument("--episode", type=int, nargs="*", help="episode seed(s) ('train' condition)")
    ap.add_argument("--condition", default="train")
    ap.add_argument("--story", action="store_true", help="play episodes where --better confirms and --worse misses")
    ap.add_argument("--list-story", action="store_true")
    ap.add_argument("--better", default="g_priv")
    ap.add_argument("--worse", default="f_symmetric")
    ap.add_argument("--results", default=str(Path("rl/results/ppo")))
    ap.add_argument("--no-verify", action="store_true", help="--story without re-checking the shown checkpoints")
    ap.add_argument("-n", type=int, default=1, help="number of story episodes")
    ap.add_argument("--models", nargs="*", default=[], help="extra folders holding <run tag>/model.pt")
    ap.add_argument("--out", help="save to .gif/.mp4/.html/.png instead of opening a window (one file per episode)")
    ap.add_argument("--save-log", help="also save the recorded episodes as JSON (replay with --log)")
    ap.add_argument("--log", help="replay a saved JSON log instead of running policies")
    ap.add_argument("--stride", type=int, default=0, help="steps per drawn frame (default 1 live, 3 saved)")
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--dpi", type=int, default=80)
    ap.add_argument("--title")
    a = ap.parse_args(argv)

    from rl.evaluation import viewer as V
    if a.list_story:
        from rl.evaluation.demo_policies import story_episodes
        for d in story_episodes(a.better, a.worse, n=20, results_dir=a.results):
            print(d)
        return 0

    if a.log:
        groups = _group(V.load_log(a.log))
    else:
        from rl.env.scenario import sample_episode_spec
        pols = _policies(a)
        eps = a.episode or (_story(a, pols) if a.story else list(FALLBACK_EPISODES[:a.n]))
        groups = []
        for ep in eps:
            spec = sample_episode_spec(int(ep), a.condition)
            logs = [V.record_episode(p, spec) for p in pols]
            for l in logs:
                print(f"[{ep}] " + V.summary_line(l))
            groups.append(logs)
        if a.save_log:
            Path(a.save_log).parent.mkdir(parents=True, exist_ok=True)
            V.save_log([l for g in groups for l in g], a.save_log)
            print(f"log: {a.save_log}")

    for k, logs in enumerate(groups):
        if a.out:
            out = Path(a.out)
            if len(groups) > 1:
                out = out.with_name(f"{out.stem}_{logs[0]['spec']['seed']}{out.suffix}")
            V.save_animation(logs, out, stride=a.stride or 3, fps=a.fps, title=a.title, dpi=a.dpi)
            print(f"saved {out}")
        else:
            V.show(logs, stride=a.stride or 1, fps=a.fps, title=a.title)
    return 0


def _group(logs: list[dict]) -> list[list[dict]]:
    """Logs of the same episode go side by side, in the order recorded."""
    groups: dict = {}
    for l in logs:
        groups.setdefault(l["spec"]["seed"], []).append(l)
    return list(groups.values())


if __name__ == "__main__":
    sys.exit(main())
