"""M4-04: two-level bootstrap (seeds, then episodes) for the pre-registered comparisons.

    two_level_bootstrap({seed: values}) or two_level_bootstrap({seed: (values_a, values_b)})

Each resample draws the training seeds with replacement, then, inside each drawn seed, its episodes with replacement,
and takes the mean over seeds of the per-seed means. With pairs, the values are per-episode differences a - b on the
same evaluation episodes (invariant I3), so the episode resampling keeps the pairing.

The result carries the plan's decision rule for the primary comparison (Course project plan, "Experiments"): "shown"
if the 95 % interval excludes 0 and at least 4 of 5 seeds agree in sign (the same share for other seed counts);
"suggestive" if the mean is positive and at least 80 % of resamples are; otherwise "not shown".

Done when: it recovers a known difference planted in synthetic data.
"""
from __future__ import annotations

import numpy as np


def _per_seed(v) -> np.ndarray:
    if isinstance(v, tuple) and len(v) == 2:
        a, b = (np.asarray(x, dtype=float).ravel() for x in v)
        if a.shape != b.shape:
            raise ValueError("paired values need the same episodes in both arms")
        return a - b
    return np.asarray(v, dtype=float).ravel()


def two_level_bootstrap(by_seed: dict, n_boot: int = 10000, seed: int = 0) -> dict:
    keys = sorted(by_seed)
    data = [_per_seed(by_seed[k]) for k in keys]
    if not data or any(d.size == 0 for d in data):
        raise ValueError("every seed needs at least one episode")
    rng = np.random.default_rng(seed)
    n_s = len(data)
    pick = rng.integers(0, n_s, size=(n_boot, n_s))           # level 1: seeds
    seed_means = np.empty((n_boot, n_s))
    for j, d in enumerate(data):                              # level 2: episodes, drawn for every seed in every resample
        idx = rng.integers(0, d.size, size=(n_boot, d.size))
        seed_means[:, j] = d[idx].mean(axis=1)
    boot = np.take_along_axis(seed_means, pick, axis=1).mean(axis=1)
    per_seed = np.array([d.mean() for d in data])
    mean = float(per_seed.mean())
    lo, hi = (float(v) for v in np.quantile(boot, [0.025, 0.975]))
    share_pos = float(np.mean(boot > 0))
    agree = int(np.sum(np.sign(per_seed) == np.sign(mean))) if mean != 0 else 0
    if (lo > 0 or hi < 0) and agree >= int(np.ceil(0.8 * n_s)):
        verdict = "shown"
    elif mean > 0 and share_pos >= 0.8:
        verdict = "suggestive"
    else:
        verdict = "not shown"
    return dict(mean=mean, ci95=[lo, hi], share_positive=share_pos, seeds_agree=agree, n_seeds=n_s,
                per_seed_mean=per_seed.tolist(), n_boot=n_boot, verdict=verdict)
