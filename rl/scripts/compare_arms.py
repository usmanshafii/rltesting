"""Compare trained arms on the test set: per-arm means over seeds and paired two-level bootstrap differences.

    python -m rl.scripts.compare_arms                       # every arm found in rl/results/ppo/*_test.csv
    python -m rl.scripts.compare_arms --pairs gated:symmetric g_priv:g_ctrl

An arm is the tag prefix before `_s<seed>_test` (for example f_gated, g_priv). Baselines are baseline_<name>_test.
Paired differences use the same seeds in both arms and the same evaluation episodes (invariant I3); the bootstrap and
its decision rule are rl.evaluation.bootstrap.two_level_bootstrap. Measures: return per episode (the RL objective),
confirmation of drones (drone episodes), false confirmations per drone-free hour.
"""
from __future__ import annotations

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from rl.evaluation.bootstrap import two_level_bootstrap

RESULTS = Path("rl/results/ppo")
STEP_H = 0.2 / 3600.0


def _rows(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _b(v) -> bool:
    return str(v) in ("True", "true", "1")


def measures(rows: list[dict]) -> dict:
    drone = [r for r in rows if _b(r["drone_present"])]
    free = [r for r in rows if not _b(r["drone_present"])]
    hours = sum(int(r["steps"]) for r in free) * STEP_H
    return dict(ret=float(np.mean([float(r["ret"]) for r in rows])),
                confirm=float(np.mean([_b(r["correct"]) for r in drone])),
                false_h=sum(int(r["false_confirmations"]) for r in free) / hours if hours else float("nan"))


def per_episode(rows: list[dict], what: str) -> np.ndarray:
    """Per-episode values in episode order (for pairing). false_h: false confirmations per hour, drone-free only."""
    rows = sorted(rows, key=lambda r: int(r["episode_seed"]))
    if what == "ret":
        return np.array([float(r["ret"]) for r in rows])
    if what == "confirm":
        return np.array([float(_b(r["correct"])) for r in rows if _b(r["drone_present"])])
    free = [r for r in rows if not _b(r["drone_present"])]
    return np.array([int(r["false_confirmations"]) / (int(r["steps"]) * STEP_H) for r in free])


def load_arms(suffix: str = "test") -> dict:
    arms: dict = defaultdict(dict)
    for p in sorted(RESULTS.glob(f"*_{suffix}.csv")):
        m = re.match(rf"(.+)_s(\d+)_{suffix}$", p.stem)
        if m:
            arms[m.group(1)][int(m.group(2))] = _rows(p)
        elif p.stem.startswith("baseline_"):
            arms[p.stem[len("baseline_"):-len(suffix) - 1]][0] = _rows(p)
    return arms


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", default="test")
    ap.add_argument("--pairs", nargs="*", default=["f_gated:f_symmetric", "g_priv:g_ctrl", "g_priv:f_symmetric"])
    a = ap.parse_args(argv)
    arms = load_arms(a.set)
    print(f"| arm | seeds | return | confirm | false/h |\n|---|---|---|---|---|")
    for name, by_seed in sorted(arms.items()):
        ms = [measures(r) for r in by_seed.values()]
        def f(k):
            v = np.array([m[k] for m in ms])
            return f"{v.mean():.3f}" + (f" ± {v.std(ddof=1):.3f}" if len(v) > 1 else "")
        print(f"| {name} | {len(ms)} | {f('ret')} | {f('confirm')} | {f('false_h')} |")
    for pair in a.pairs:
        x, y = pair.split(":")
        if x not in arms or y not in arms:
            continue
        seeds = sorted(set(arms[x]) & set(arms[y]))
        if not seeds:
            continue
        print(f"\n{x} - {y}, paired over seeds {seeds}:")
        for what in ("ret", "confirm", "false_h"):
            res = two_level_bootstrap({s: (per_episode(arms[x][s], what), per_episode(arms[y][s], what))
                                       for s in seeds})
            lo, hi = res["ci95"]
            print(f"  {what:8s} {res['mean']:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  seeds agree "
                  f"{res['seeds_agree']}/{res['n_seeds']}  {res['verdict']}")


if __name__ == "__main__":
    main()
