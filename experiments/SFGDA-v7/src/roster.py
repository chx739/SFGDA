"""Pinned V7 readouts and the three same-source V6 references."""
import csv
import io
from pathlib import Path

from sfgda._arrays import checked_bytes
from .config import BASE_KEY, Config, source_configs
from .legacy import grid

EXP = Path(__file__).resolve().parents[1]
CONFIGS = tuple(source_configs())
MAIN = Config()
DEFAULT = 'V7-0374'
BASE, ORDINARY, SHARED = 'V6-2875', 'V6-2876', 'V6-2941'
ANCHORS = {
    BASE: (*BASE_KEY, 'none', 0, 0, 0., 'zero_thresh'),
    ORDINARY: (*BASE_KEY, 'ordinary', 0, 10, 2., 'fixed_k0'),
    SHARED: (*BASE_KEY, 'shared', 4, 10, 4., 'fixed_k0'),
}


def _roster():
    plan = grid.parse((EXP/'configs/plan.json').read_bytes())
    pin = plan['search']['roster']['sha256']
    raw = checked_bytes(EXP/'reports/SEARCH_ROSTER.csv', pin)
    rows, anchors, eligible = {}, {}, []
    for row in csv.DictReader(io.StringIO(raw.decode('utf-8'))):
        name = row['condition_id']
        if name in ANCHORS:
            key = tuple(grid.parse(row['key_json']))
            if name in anchors or key not in grid.ALL_KEYS or key != ANCHORS[name]:
                raise ValueError('inconsistent V6 anchor')
            anchors[name] = key
        if row['version'] == 'v7':
            *params, policy = grid.parse(row['key_json'])
            config = Config(*params)
            if name != f'V7-{len(rows)+1:04d}':
                raise ValueError('invalid V7 condition order')
            rows[name] = config, policy
            member = (config.feature == 'gradient' and config.neighbors == 10
                      and config.ray_scale == 2 and policy == 'g_fixed_k0')
            if row['eligible_for_family_selection'] != str(int(member)):
                raise ValueError('invalid V7 eligibility flag')
            if member:
                eligible.append(name)
    required = {(cfg, policy) for cfg in CONFIGS for policy in ('f_zero', 'g_fixed_k0', 'g_zero')}
    required.update(((MAIN, 'rank_g0_count_f'), (MAIN, 'rank_g_count_f0')))
    if (len(CONFIGS) != 160 or len(rows) != 482 or len(eligible) != 144
            or anchors != ANCHORS or set(rows.values()) != required
            or rows.get(DEFAULT) != (MAIN, 'g_fixed_k0')):
        raise ValueError('incomplete or inconsistent V7 roster')
    return rows, tuple(eligible)


V7_ROWS, ELIGIBLE = _roster()
KEYS = (*ANCHORS, *V7_ROWS)
ROW = {name: i for i, name in enumerate(KEYS)}
READOUT = {pair: name for name, pair in V7_ROWS.items()}
FROZEN_FOR = {ORDINARY: BASE, SHARED: BASE,
              READOUT[MAIN, 'rank_g0_count_f']: READOUT[MAIN, 'f_zero'],
              READOUT[MAIN, 'rank_g_count_f0']: BASE}
FROZEN_FOR.update({READOUT[cfg, 'g_fixed_k0']: READOUT[cfg, 'f_zero'] for cfg in CONFIGS})
ZERO_KEYS = tuple(key for key in KEYS if key not in FROZEN_FOR)
