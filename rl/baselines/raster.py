"""M4-03: raster scan: visits every cell in a fixed cycle at a fixed zoom; confirmation is the environment's test.

The scan is a pan-and-tilt sweep, the way a fixed surveillance pattern works. At the chosen zoom it picks the fewest
pointing columns and rows whose frames, together, cover every cell of the sector (from the repo's coverage tables, so
it follows `frozen.yaml` if the grid or the fields change), and orders them as a serpentine: along the first row, back
along the next, and so on. It holds each pointing for `dwell` steps and slews one cell per step between them; after the
last pointing it runs the serpentine backwards, so the cycle never makes a long empty slew. The pointing is read from
the actor's own coverage map (rl/baselines/pointing.py), never from the environment's state.

Defaults (grade C): zoom 1 (15 deg) and dwell 10 steps (2 s, the plan's original dwell K for "confirmable"; a literal, so
retuning K does not change the baseline). Chosen on seeds 50,000-50,099, which no check uses, with the calibrated sensor
model and A = 10 on 2026-12-02: drones confirmed at zoom 0 / 1 / 2 with dwell 1, 3, 10, 25 steps were 0.80-0.82,
0.87-0.89 and 0.59-0.89 of 76 (one standard error about 0.04), so zoom 1 is the best field and dwell barely matters
there. False confirmations were 141-151, 707-772 and 831-998 in the 100 episodes: zoom 0 is the quieter scan, which
matters when M1-09 sets A at about 1 false confirmation per hour for this baseline; rerun the comparison then, because
the difficulty is tuned against this baseline and its settings freeze with the environment at env-v1.

Done when: a unit test shows it visits every cell in a fixed cycle. Then M1-07's "random < raster < oracle" check in
`python -m rl.scripts.check wp1` stops reporting PENDING.
"""
from __future__ import annotations

import numpy as np

from rl import contracts as C
from rl.baselines.pointing import PointingTracker, coverage_of

DEFAULT_ZOOM = 1                                        # C: see the module docstring
DEFAULT_DWELL = 10                                      # C: see the module docstring (2 s)


def _cover_1d(covers: list[np.ndarray]) -> list[int]:
    """Fewest positions whose 1-D coverage masks (intervals), together, cover every index: the classic greedy, from
    the low edge, each time the position that covers the lowest uncovered index and reaches furthest."""
    n = covers[0].size
    chosen, done = [], np.zeros(n, dtype=bool)
    while not done.all():
        first = int(np.argmin(done))                    # lowest uncovered index
        cand = [p for p, m in enumerate(covers) if m[first]]
        if not cand:
            raise ValueError(f"no pointing covers index {first}")
        best = max(cand, key=lambda p: (int(np.flatnonzero(covers[p]).max()), -p))
        chosen.append(best)
        done |= covers[best]
    return sorted(chosen)


def raster_pointings(zoom: int, bands: str = "student") -> list[tuple[int, int]]:
    """The serpentine of pointing cells whose frames at `zoom` cover the whole sector."""
    b = C.BAND_SETS[bands]
    n_el, n_az = C.GRID.n_el, C.GRID.n_az
    mid_c = n_az // 2
    rows = _cover_1d([coverage_of(b, zoom, (r, mid_c)).any(axis=1) for r in range(n_el)])
    path = []
    for i, r in enumerate(rows):
        cols = _cover_1d([coverage_of(b, zoom, (r, c)).any(axis=0) for c in range(n_az)])
        path += [(r, c) for c in (cols if i % 2 == 0 else cols[::-1])]
    union = np.zeros(C.GRID_SHAPE, dtype=bool)
    for p in path:
        union |= coverage_of(b, zoom, p)
    if not union.all():                                 # rows and columns chosen apart: fall back to every cell
        path = [(r, c) for r in range(n_el) for c in (range(n_az) if r % 2 == 0 else range(n_az - 1, -1, -1))]
    return path


class RasterPolicy:
    """policy(obs) -> action. Stateless across episodes: a new episode restarts the cycle at its first pointing."""

    def __init__(self, zoom: int = DEFAULT_ZOOM, dwell: int = DEFAULT_DWELL, bands: str = "student"):
        if not 0 <= zoom < C.N_ZOOM or dwell < 1:
            raise ValueError("zoom must be a zoom step and dwell >= 1")
        self.zoom, self.dwell, self.bands = int(zoom), int(dwell), bands
        path = raster_pointings(self.zoom, bands)
        self.cycle = path + path[-2:0:-1] if len(path) > 2 else path   # serpentine there and back
        self.tracker = PointingTracker(bands)
        self.reset()

    def config(self) -> dict:
        return dict(policy="raster", zoom=self.zoom, dwell=self.dwell, bands=self.bands)

    def reset(self, seed: int | None = None) -> None:
        self.tracker.reset()
        self.i, self.held = 0, 0

    def __call__(self, obs: dict) -> int:
        if self.tracker.update(obs):
            self.i, self.held = 0, 0
        t = self.tracker
        target = self.cycle[self.i]
        if t.pointing == target and t.zoom == self.zoom:
            self.held += 1
            if self.held > self.dwell:                  # done here: move on (this step already slews)
                self.i, self.held = (self.i + 1) % len(self.cycle), 0
                target = self.cycle[self.i]
        return t.steer(target, self.zoom)
