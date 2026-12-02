"""M4-03: Bayesian search: looks at the cell with the highest posterior from the evidence map (2 bands, or 4 for
the non-RL headroom estimate), with the environment's confirmation test.

Posterior, per cell, up to a constant (log scale):
    log posterior = evidence + log prior,    prior proportional to since_look + 1 / since_look_cap
`evidence` is the CUSUM log-likelihood ratio the actor sees (the data term). The prior says a drone is more likely to
be, undetected, in a cell nobody has looked at for a while: it grows with the time since the last look (the
observation's `since_look`, 0 to 1 over frozen.yaml observation.since_look_cap_steps), and the small floor keeps a cell
just looked at possible (grade C: the simplest search prior that sends a searcher to stale cells, as in classical
search theory, and lets strong evidence hold it in place). Ties go to the cell nearest the pointing, then the lowest
row and column. The head steers to that cell at a fixed zoom (default that of raster scan) and dwells while it stays
the best; the pointing is read from the actor's coverage map (rl/baselines/pointing.py).

With bands="four" the policy must run in SkyEnv(actor_bands="four"), so that its evidence and its confirmation use all
four cameras; the evaluation runner does this from `policy.bands`.

Done when: a unit test shows it always looks at the highest-posterior cell.
"""
from __future__ import annotations

import numpy as np

from rl import contracts as C
from rl.baselines.pointing import PointingTracker
from rl.baselines.raster import DEFAULT_ZOOM

PRIOR_FLOOR = 1.0 / float(C.FROZEN["observation"]["since_look_cap_steps"])


def log_posterior(obs: dict) -> np.ndarray:
    return np.asarray(obs["evidence"], float) + np.log(np.asarray(obs["since_look"], float) + PRIOR_FLOOR)


def best_cell(obs: dict, pointing: tuple[int, int] | None) -> tuple[int, int]:
    post = log_posterior(obs)
    cand = np.argwhere(post >= post.max() - 1e-9)
    if pointing is None:
        return tuple(int(v) for v in cand[0])
    d = np.max(np.abs(cand - np.asarray(pointing)), axis=1)    # slews needed (diagonal slews allowed)
    return tuple(int(v) for v in cand[int(np.argmin(d))])


class BayesSearchPolicy:
    def __init__(self, bands: str = "student", zoom: int = DEFAULT_ZOOM):
        if bands not in C.BAND_SETS:
            raise ValueError(f"bands must be one of {tuple(C.BAND_SETS)}")
        self.bands, self.zoom = bands, int(zoom)
        self.tracker = PointingTracker(bands)
        self.target = None

    def config(self) -> dict:
        return dict(policy="bayes_search", bands=self.bands, zoom=self.zoom)

    def reset(self, seed: int | None = None) -> None:
        self.tracker.reset()

    def __call__(self, obs: dict) -> int:
        self.tracker.update(obs)
        self.target = best_cell(obs, self.tracker.pointing)
        return self.tracker.steer(self.target, self.zoom)
