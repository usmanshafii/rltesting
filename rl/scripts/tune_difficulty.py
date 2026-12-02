"""M1-09: reproduce the difficulty tuning recorded in rl/config/frozen.yaml (threshold A, entry range).

    python -m rl.scripts.tune_difficulty --A 90 100 110            false confirmations per hour of raster scan
    python -m rl.scripts.tune_difficulty --A 100 --confirm          plus the share of drones raster confirms

Plan rule (rl/PLAN.md section 2): A at about 1 false confirmation per hour for raster scan, from drone-free episodes;
then the entry range so that raster scan confirms 40-70 % of drones. Seeds 70,000-72,399 (drone-free episodes only)
and 80,000-80,299 (drone episodes only) are used for nothing else. Result on 2026-12-02 (calibrated sensor model,
4 cores): A = 90 / 100 / 110 gave 1.60 / 1.08 / 0.86 per hour over 36.2 drone-free hours; every false confirmation was
on a cloud cell, 0 in clear sky even at A = 20. At A = 100 with entry range 4-7 km raster confirmed 0.635 of 208
drones (random about 0.5, oracle about 0.86 at A = 80-120), so the entry range stayed.
"""
from __future__ import annotations

import argparse
from multiprocessing import Pool

FREE_SEEDS = range(70_000, 72_400)
DRONE_SEEDS = range(80_000, 80_300)


def _run(args):
    A, kind = args
    from rl.baselines.raster import RasterPolicy
    from rl.env import SkyEnv
    from rl.env.scenario import sample_episode_spec
    want_drone = kind == "confirm"
    specs = [s for s in (sample_episode_spec(x) for x in (DRONE_SEEDS if want_drone else FREE_SEEDS))
             if s.drone_present == want_drone]
    env, pol = SkyEnv(compute_privileged=False, threshold_A=A), RasterPolicy()
    false_n = correct = steps = 0
    for s in specs:
        pol.reset(s.seed)
        obs, _ = env.reset(options={"episode_spec": s})
        done = False
        while not done:
            obs, _, te, tr, info = env.step(pol(obs))
            steps += 1
            false_n += int(info["events"]["false_confirmation"])
            done = te or tr
        correct += int(info["events"]["correct"])
    hours = steps * 0.2 / 3600
    if want_drone:
        return f"A = {A:g}: raster confirms {correct / len(specs):.3f} of {len(specs)} drones"
    return f"A = {A:g}: {false_n} false confirmations in {hours:.1f} drone-free hours = {false_n / hours:.2f} per hour"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--A", type=float, nargs="+", default=[100.0])
    ap.add_argument("--confirm", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    jobs = [(A, "false") for A in a.A] + ([(A, "confirm") for A in a.A] if a.confirm else [])
    with Pool(a.workers) as p:
        for line in p.imap(_run, jobs):
            print(line, flush=True)


if __name__ == "__main__":
    main()
