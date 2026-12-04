"""Probe scripted search teachers in the student environment (confirmation on the student evidence): the oracle (truth),
the privileged search (student + cooled-LWIR + MWIR-shared evidence) and its blind twin, on the hard test drones or the dev set.

    python -m rl.scripts.probe_teachers priv dev '{"trig": "priv", "z_search": 0, "t_zoom": 0.5, "w": 0.3}'

on the dev set. Variants: oracle (truth), privileged search (student + cooled + MWIR-shared evidence), blind search."""
import sys, csv, json, numpy as np
from collections import defaultdict

from rl import contracts as C
from rl.env import SkyEnv
from rl.env.oracle import OraclePolicy
from rl.baselines.pointing import PointingTracker
from rl.baselines.bayes_search import PRIOR_FLOOR
from rl.evaluation.episodes import episode_set

class Search:
    def __init__(self, priv, w=1.0, t_zoom=0.2, z_search=1, z_dwell=2, A=100.0, trig="sum"):
        self.trig = trig
        self.priv, self.w, self.tz, self.zs, self.zd, self.A = priv, w, t_zoom, z_search, z_dwell, A
        self.tr = PointingTracker("student")
    def reset(self): self.tr.reset()
    def __call__(self, obs, info):
        self.tr.update(obs)
        ev = np.asarray(obs["evidence"], float)
        pe = np.zeros_like(ev)
        if self.priv:
            p = info.get("privileged", {})
            pe = np.asarray(p.get("evidence_lwir_cooled", 0), float) + np.asarray(p.get("evidence_mwir_shared", 0), float)
        post = ev + self.w * pe + np.log(np.asarray(obs["since_look"], float) + PRIOR_FLOOR)
        cand = np.argwhere(post >= post.max() - 1e-9)
        if self.tr.pointing is not None:
            d = np.max(np.abs(cand - np.asarray(self.tr.pointing)), axis=1); cell = tuple(cand[int(np.argmin(d))])
        else: cell = tuple(cand[0])
        strong = ((pe[cell] if self.trig == "priv" else ev[cell] if self.trig == "student" else ev[cell] + self.w * pe[cell]) >= self.tz * self.A)
        return self.tr.steer(cell, self.zd if strong else self.zs)

def run(pol, seeds, oracle=False):
    env = SkyEnv(compute_privileged=True)
    out = []
    for spec in episode_set("p", seeds, "train"):
        obs, info = env.reset(options={"episode_spec": spec}); 
        if not oracle: pol.reset()
        done, fa = False, 0
        while not done:
            a = pol(env) if oracle else pol(obs, info)
            obs, r, te, tr, info = env.step(a); done = te or tr
            fa += int(info["events"]["false_confirmation"])
        t = info["truth"]
        out.append(dict(seed=spec.seed, present=t["drone_present"], conf=t["ever_confirmable"], ok=bool(info["events"]["correct"]), fa=fa))
    return out

def summ(rows):
    c = [r for r in rows if r["conf"]]; f = [r for r in rows if not r["present"]]
    return dict(n=len(rows), confirm_c=round(float(np.mean([r["ok"] for r in c])),3) if c else float("nan"), fa=sum(r["fa"] for r in rows), fa_free=sum(r["fa"] for r in f), n_free=len(f))

if __name__ == "__main__":
    which, setname = sys.argv[1], sys.argv[2]
    seeds = json.load(open("rl/results/ppo/hard_slice_test_seeds.json")) if setname == "hard" else list(range(90000, 90300))
    kw = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
    if which == "oracle": rows = run(OraclePolicy(), seeds, oracle=True)
    else: rows = run(Search(priv=(which == "priv"), **kw), seeds)
    print(which, setname, kw, summ(rows), flush=True)
