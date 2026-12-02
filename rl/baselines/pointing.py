"""Shared by the baselines (M4-03): where the head points, read from the actor's own observation.

The actor's observation does not carry the pointing cell, and a baseline may not read the environment's state
(rl/PLAN.md section 3; only the oracle may). A baseline therefore works it out the way a real operator would, from what
its own cameras cover: the `coverage` map, compared with the coverage tables of the repo's geometry
(`rl.env.geometry.coverage_tables`) for the actor's bands at the current zoom. At the widest field several pointings
can give the same map; the tracker then zooms in one step (narrower frames identify the cell) and dead-reckons after
that, applying the same edge clipping as the environment. Every step it checks its belief against the observed map and
re-localises on a mismatch, so it never drifts.

A new episode is recognised by `time_left == 1` (only the observation returned by `reset` has it) or by an explicit
`reset()` call from the evaluation runner.
"""
from __future__ import annotations

import numpy as np

from rl import contracts as C
from rl.env import geometry as geo
from rl.env.sky_env import slew_toward

_TABLES: dict = {}


def _union_tables(bands: tuple[str, ...]) -> np.ndarray:
    """Boolean [zoom, row, col, n_el, n_az]: cells the actor's bands cover at each zoom and pointing."""
    key = tuple(bands)
    if key not in _TABLES:
        t = geo.coverage_tables(bands)
        u = np.zeros((C.N_ZOOM, C.GRID.n_el, C.GRID.n_az) + C.GRID_SHAPE, dtype=bool)
        for b in bands:
            for z in range(C.N_ZOOM):
                for r in range(C.GRID.n_el):
                    for c in range(C.GRID.n_az):
                        u[z, r, c] |= t[b][z][r][c][0]
        _TABLES[key] = u
    return _TABLES[key]


def coverage_of(bands: tuple[str, ...], zoom: int, pointing: tuple[int, int]) -> np.ndarray:
    return _union_tables(bands)[zoom, pointing[0], pointing[1]]


def clip_slew(pointing: tuple[int, int], action: int) -> tuple[int, int]:
    """The environment's slew rule: one cell, clipped at the sector edge (rl/env/sky_env.SkyEnv.step)."""
    dr, dc = C.SLEW[action]
    return (min(max(pointing[0] + dr, 0), C.GRID.n_el - 1), min(max(pointing[1] + dc, 0), C.GRID.n_az - 1))


class PointingTracker:
    """Belief about the head's pointing and zoom, from the observation only. Use: `update(obs)` first in every call,
    then `steer(target, zoom)` for the action, which also records the action for dead reckoning."""

    def __init__(self, bands: str = "student"):
        self.bands = C.BAND_SETS[bands]
        self.pointing: tuple[int, int] | None = None
        self.zoom: int | None = None
        self._last = None

    def reset(self) -> None:
        self.pointing, self.zoom, self._last = None, None, None

    def update(self, obs: dict) -> bool:
        """Read one observation. Returns True when it starts a new episode."""
        new = float(np.asarray(obs["time_left"]).ravel()[0]) >= 1.0
        if new:
            self.reset()
        self.zoom = int(np.argmax(obs["zoom"]))
        cov = np.asarray(obs["coverage"]) > 0.5
        if self.pointing is not None and self._last in C.SLEW:
            self.pointing = clip_slew(self.pointing, self._last)
        if self.pointing is None or not np.array_equal(coverage_of(self.bands, self.zoom, self.pointing), cov):
            self.pointing = self._locate(cov)
        return new

    def _locate(self, cov: np.ndarray) -> tuple[int, int] | None:
        u = _union_tables(self.bands)[self.zoom]
        match = np.argwhere((u == cov).all(axis=(2, 3)))
        return tuple(int(v) for v in match[0]) if len(match) == 1 else None

    def steer(self, target: tuple[int, int], zoom: int) -> int:
        """The action that brings the head towards `target` at `zoom`: zoom first, then one slew per step."""
        if self.pointing is None:                       # ambiguous at this field: a narrower frame tells the cell
            a = C.ZOOM_IN if self.zoom < C.N_ZOOM - 1 else C.ZOOM_OUT
        elif self.zoom < zoom:
            a = C.ZOOM_IN
        elif self.zoom > zoom:
            a = C.ZOOM_OUT
        else:
            a = slew_toward(self.pointing, target)
        self._last = a
        return a
