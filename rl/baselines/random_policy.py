"""M4-03: uniform random actions (the floor).

Its random stream is seeded from (policy seed, episode seed) at each `reset(episode_seed)`, so an evaluation gives the
same numbers in any episode order and on any laptop. Called without `reset`, it keeps one stream from `seed`.
"""
from __future__ import annotations

import numpy as np

from rl import contracts as C


class RandomPolicy:
    def __init__(self, seed: int = 0, n_actions: int = C.N_ACTIONS):
        self.seed, self.n_actions = int(seed), int(n_actions)
        self.rng = np.random.default_rng(self.seed)

    def config(self) -> dict:
        return dict(policy="random", seed=self.seed, n_actions=self.n_actions)

    def reset(self, seed: int | None = None) -> None:
        self.rng = np.random.default_rng(self.seed if seed is None else [self.seed, int(seed)])

    def __call__(self, obs: dict) -> int:
        return int(self.rng.integers(self.n_actions))
