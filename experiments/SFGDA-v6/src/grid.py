"""One canonical Phase 1 roster shared by source, blind and scoring processes."""
from functools import lru_cache
from itertools import product
import json
from pathlib import Path

import numpy as np


def ascii_json(obj):
    return json.dumps(obj, ensure_ascii=True, sort_keys=True, allow_nan=False,
                      separators=(',', ':')).encode('ascii')


def parse(raw):
    def unique(items):
        data = dict(items)
        if len(data) != len(items):
            raise ValueError('duplicate JSON key')
        return data
    obj = json.loads(raw, object_pairs_hook=unique)
    ascii_json(obj)  # Reject overflows and non-finite numeric literals.
    return obj


PLAN = parse((Path(__file__).resolve().parents[1] / 'configs/plan.json').read_bytes())
ALIASES = {name: tuple(key) for name, key in PLAN['registered_aliases'].items()}
DEFAULT = ALIASES['V6_default']
MAIN = DEFAULT[:4]
grid = PLAN['full_grid']
axes = ('delta', 'lam', 'mode', 'endpoint_types', 'neighbors', 'ray_scale', 'policy')
FULL_GRID = sorted((*pair, *values) for pair in grid['projection_pairs']
                   for values in product(*(grid[axis] for axis in axes)))


def expand():
    keys = set(FULL_GRID).union(ALIASES.values())
    for model in sorted({key[:4] for key in keys}):
        # Always retain f so the coordinator can independently replay K0 for every track.
        keys.add((*model, 'none', 0, 0, 0., 'zero_thresh'))
        keys.add((*model, 'ordinary', 0, 10, 2., 'fixed_k0'))
    return sorted(keys)


ALL_KEYS = expand()
budget = PLAN['budget']
if (len(FULL_GRID) != len(set(FULL_GRID)) or len(FULL_GRID) != budget['grid']
        or len(ALL_KEYS) != budget['keys'] or len({k[:-1] for k in ALL_KEYS}) != budget['tracks']
        or len({k[:4] for k in ALL_KEYS}) != budget['models']
        or len(ALL_KEYS) * budget['transfers'] != budget['logical_rows']
        or budget['models'] * budget['sources'] != budget['fits']):
    raise ValueError('expanded keys disagree with the registered budget')


def roster(phase, candidate=None):
    if phase != 1 or candidate is not None:
        raise ValueError('only the complete Phase 1 roster is registered')
    return tuple(ALL_KEYS)


@lru_cache(None)
def layout(keys):
    tracks = sorted({key[:-1] for key in keys})
    index = {track: i for i, track in enumerate(tracks)}
    models = sorted({key[:4] for key in keys})
    return models, tracks, np.array([index[key[:-1]] for key in keys], np.int64)
