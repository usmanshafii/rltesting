"""M4-04: run a policy on a frozen episode set; reruns at five thresholds; metrics (confirmation rate, range at
confirmation, false confirmations per hour, return), by observability class; the leak test.

    result = evaluate(policy, episodes, threshold_A=None, sweep=False, config=None, seed=None)

`policy(obs) -> action` sees only the actor's observation. If it has `reset(episode_seed)`, that is called before each
episode (so a random policy's stream depends on the episode, not on the order), and `config()` is folded into the
configuration hash. Every per-episode row carries the environment version, the episode-set hash, threshold A, the
configuration hash and the run seed (invariants I2, I3, I5).

Observability classes (Course project plan, "Measures"), from the environment's gate flag, which uses the deployed
detector and the confirmation test (Filter 2):
  * `absent`: no drone (the drone-free episodes, which give the false confirmations per hour);
  * `never`: a drone that was never confirmable;
  * `dwell`: confirmable at some step, but only with dwell (K steps at the best zoom reach A, one step never does);
  * `at_once`: at some step one step at the best zoom is expected to reach A.
The `at_once` test reads the environment's expected evidence per step (`SkyEnv._best_zoom`, the quantity behind the
gate flag); only this runner reads it, never a policy. (A truth key for it would be cleaner: change request for M1.)

Leak test (plan, "Checks"): on never-confirmable drones the confirmation rate must not exceed what the drone-free
false-confirmation rate predicts; pass when the 95 % intervals overlap. The prediction is the chance of at least one
false confirmation anywhere in the sector while the drone is in it, 1 - exp(-lambda * steps in sector), with lambda
the false confirmations per step of the drone-free episodes: an upper bound, since a chance confirmation also has to
land in the drone's cell to count as correct. Intervals: Clopper-Pearson for the rate, exact Poisson for lambda. It applies to student-band actors only.

Threshold sweep: five thresholds (frozen.yaml evaluation.thresholds_sweep) spaced geometrically from A/2 to 2A
(grade C), each a full rerun of the same episodes, giving the detection-versus-false-confirmation curve.

Done when: rerunning an evaluation reproduces every number to the last digit.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math

import numpy as np
from scipy import stats

from rl import contracts as C
from rl.evaluation.episodes import episode_set_hash

STEP_S = C.FROZEN["cameras"]["frames_per_step"] / C.FROZEN["cameras"]["frame_hz"]   # 0.2 s
CLASSES = ("absent", "never", "dwell", "at_once")
ROW_META = ("env_version", "sensor_version", "episode_set_hash", "threshold_A", "config_hash", "seed")


def sweep_thresholds(A: float, n: int = int(C.FROZEN["evaluation"]["thresholds_sweep"])) -> list[float]:
    """n thresholds from A/2 to 2A, geometrically spaced, A in the middle (grade C)."""
    return [float(A * 2.0 ** e) for e in np.linspace(-1.0, 1.0, n)]


def config_hash(config: dict) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]


def _run_episode(env, policy, spec) -> dict:
    e = env.unwrapped
    if hasattr(policy, "reset"):
        policy.reset(spec.seed)
    obs, info = env.reset(options={"episode_spec": spec})
    ret, steps, in_sector, false_n, at_once, rng_conf, done = 0.0, 0, 0, 0, False, None, False
    while not done:
        obs, r, term, trunc, info = env.step(policy(obs))
        ret += r
        steps += 1
        ev, tr = info["events"], info["truth"]
        false_n += int(ev["false_confirmation"])
        if tr["drone_in_sector"]:
            in_sector += 1
            at_once = at_once or e._best_zoom(e.drone)[1] >= e.A
        if ev["correct"]:
            rng_conf = float(tr["range_m"])
        done = term or trunc
    tr = info["truth"]
    cls = ("absent" if not tr["drone_present"] else "never" if not tr["ever_confirmable"]
           else "at_once" if at_once else "dwell")
    return dict(episode_seed=int(spec.seed), condition=spec.condition, drone_present=bool(tr["drone_present"]),
                obs_class=cls, correct=bool(info["events"]["correct"]), false_confirmations=false_n, steps=steps,
                steps_in_sector=in_sector, range_at_confirmation_m=rng_conf, ret=float(ret))


def _rate_ci(k: int, n: int) -> tuple[float, float]:
    """Clopper-Pearson 95 % interval."""
    lo = 0.0 if k == 0 else float(stats.beta.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(0.975, k + 1, n - k))
    return lo, hi


def _poisson_ci(k: int) -> tuple[float, float]:
    lo = 0.0 if k == 0 else float(stats.chi2.ppf(0.025, 2 * k) / 2)
    return lo, float(stats.chi2.ppf(0.975, 2 * k + 2) / 2)


def _summary(rows: list[dict]) -> dict:
    present = [r for r in rows if r["drone_present"]]
    confirmable = [r for r in present if r["obs_class"] in ("dwell", "at_once")]
    absent = [r for r in rows if not r["drone_present"]]
    ranges = [r["range_at_confirmation_m"] for r in present if r["correct"]]
    hours_absent = sum(r["steps"] for r in absent) * STEP_S / 3600.0
    hours_all = sum(r["steps"] for r in rows) * STEP_S / 3600.0

    def rate(rs):
        return float(np.mean([r["correct"] for r in rs])) if rs else math.nan

    return dict(
        n_episodes=len(rows), n_present=len(present), n_confirmable=len(confirmable), n_absent=len(absent),
        confirm_rate=rate(present), confirm_rate_confirmable=rate(confirmable),
        range_at_confirmation_mean_m=float(np.mean(ranges)) if ranges else math.nan,
        range_at_confirmation_median_m=float(np.median(ranges)) if ranges else math.nan,
        false_per_hour=(sum(r["false_confirmations"] for r in absent) / hours_absent) if hours_absent else math.nan,
        false_per_hour_all=(sum(r["false_confirmations"] for r in rows) / hours_all) if hours_all else math.nan,
        mean_return=float(np.mean([r["ret"] for r in rows])) if rows else math.nan)


def leak_test(rows: list[dict]) -> dict:
    never = [r for r in rows if r["obs_class"] == "never"]
    absent = [r for r in rows if r["obs_class"] == "absent"]
    if not never or not absent:
        return dict(status="n/a", detail="needs never-confirmable and drone-free episodes")
    k = sum(r["correct"] for r in never)
    obs_lo, obs_hi = _rate_ci(k, len(never))
    f, steps = sum(r["false_confirmations"] for r in absent), sum(r["steps"] for r in absent)
    lam_lo, lam_hi = (v / steps for v in _poisson_ci(f))
    exposure = float(np.mean([r["steps_in_sector"] for r in never]))
    pred = 1.0 - math.exp(-f / steps * exposure)
    pred_lo, pred_hi = 1.0 - math.exp(-lam_lo * exposure), 1.0 - math.exp(-lam_hi * exposure)
    ok = obs_lo <= pred_hi
    return dict(status="PASS" if ok else "FAIL", n_never=len(never), confirmed=k, rate=k / len(never),
                rate_ci=[obs_lo, obs_hi], predicted=pred, predicted_ci=[pred_lo, pred_hi],
                false_per_step=f / steps, mean_steps_in_sector=exposure)


def _env(bands: str, A: float, env_kwargs: dict, sensor):
    from rl.env import SkyEnv
    kw = dict(actor_bands=bands, compute_privileged=False)
    kw.update(env_kwargs)
    return SkyEnv(threshold_A=A, sensor_model=sensor, **kw)


def evaluate(policy, episodes: list, threshold_A: float | None = None, *, sweep: bool = False,
             env_kwargs: dict | None = None, config: dict | None = None, seed: int | None = None) -> dict:
    """Run `policy` on every episode of `episodes` (EpisodeSpec or dicts) at threshold A, and at the sweep's
    thresholds if `sweep`. Returns {"meta", "rows", "metrics", "by_class", "leak_test", "sweep"}."""
    from rl.env import default_sensor_model
    specs = [s if isinstance(s, C.EpisodeSpec) else C.EpisodeSpec.from_dict(s) for s in episodes]
    env_kwargs = dict(env_kwargs or {})
    sensor = env_kwargs.pop("sensor_model", None) or default_sensor_model()
    bands = env_kwargs.pop("actor_bands", getattr(policy, "bands", "student"))
    A = float(threshold_A if threshold_A is not None else C.FROZEN["confirmation"]["threshold_A"])
    cfg = dict(config or {})
    if hasattr(policy, "config"):
        cfg.setdefault("policy", policy.config())
    cfg.update(actor_bands=bands, env_kwargs={k: env_kwargs[k] for k in sorted(env_kwargs)})
    meta = dict(env_version=C.ENV_VERSION, sensor_version=sensor.version, interface_version=C.INTERFACE_VERSION,
                frozen_sha256=C.frozen_hash(), episode_set_hash=episode_set_hash(specs), threshold_A=A,
                config_hash=config_hash(cfg), config=cfg, seed=seed, n_episodes=len(specs))

    def run_at(a: float) -> list[dict]:
        env = _env(bands, a, env_kwargs, sensor)
        rows = []
        for spec in specs:
            row = dict(env_version=meta["env_version"], sensor_version=meta["sensor_version"],
                       episode_set_hash=meta["episode_set_hash"], threshold_A=a, config_hash=meta["config_hash"],
                       seed=seed)
            row.update(_run_episode(env, policy, spec))
            rows.append(row)
        return rows

    rows = run_at(A)
    out = dict(meta=meta, rows=rows, metrics=_summary(rows),
               by_class={c: _summary([r for r in rows if r["obs_class"] == c]) for c in CLASSES},
               leak_test=leak_test(rows) if bands == "student" else dict(
                   status="n/a", detail="the gate is defined on the student's bands; a four-band actor confirms on "
                                        "its own evidence, so it may confirm drones the student never could"),
               sweep=None)
    if sweep:
        out["sweep"] = []
        for a in sweep_thresholds(A):
            m = out["metrics"] if a == A else _summary(run_at(a))
            out["sweep"].append(dict(threshold_A=a, confirm_rate=m["confirm_rate"],
                                     false_per_hour=m["false_per_hour"], false_per_hour_all=m["false_per_hour_all"]))
    return out


def write_rows_csv(result: dict, path) -> None:
    """The per-episode rows as CSV, the identifying columns first (log schema, M4-02)."""
    rows = result["rows"]
    if not rows:
        return
    cols = list(ROW_META) + [k for k in rows[0] if k not in ROW_META]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
