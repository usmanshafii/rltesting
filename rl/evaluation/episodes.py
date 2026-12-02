"""M4-02: frozen evaluation sets: lists of rl.contracts.EpisodeSpec drawn by rl.env.scenario.sample_episode_spec
from pre-registered seeds, held-in and held-out conditions; each set has a hash recorded in every result row (I3).

The hash is SHA-256 of the specs as canonical JSON (sorted keys, floats written by `repr`, which is exact and the same
on every platform), so two laptops that draw the same set get the same hash.

Done when: the generator gives the same episode-set hash on two laptops.
"""
from __future__ import annotations

import hashlib
import json

from rl import contracts as C
from rl.env.scenario import sample_episode_spec


def episode_set(name: str, seeds: list[int], condition: str = "train") -> list:
    """The episodes of `seeds` under `condition`. `name` labels the set in logs; it does not change the episodes."""
    del name
    return [sample_episode_spec(int(s), condition) for s in seeds]


def episode_set_hash(specs: list) -> str:
    rows = [(s if isinstance(s, C.EpisodeSpec) else C.EpisodeSpec.from_dict(s)).to_dict() for s in specs]
    text = json.dumps(rows, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
