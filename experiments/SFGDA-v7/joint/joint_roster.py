"""Bind the pinned CSV to the native, typed key expansions before any role is confined."""
import csv
from dataclasses import astuple, dataclass
import io
from itertools import product
from pathlib import Path

from sfgda._arrays import checked_bytes
from src import roster as v7
from historical import v31, v4, v5, v6_grid

EXP = Path(__file__).resolve().parents[1]
SEARCH = v31.parse((EXP/'configs/plan.json').read_bytes())['search']
PIN = '96d4967ed42275796a3683fda092a69a476f58d05b0a2192f2190d6e96649268'
ANCHORS = SEARCH['roster']['anchors']
VERSIONS = ('v3.1', 'v4', 'v5', 'v6', 'v7')


@dataclass(frozen=True, slots=True)
class Condition:
    version: str
    key: tuple
    eligible: bool
    aliases: tuple
    block: str


def _cut_key(name):
    if name in (v4.DEFAULT, *v4.RADII, *v4.RIDGES):
        return ('cut', format(v4.RADII.get(name, v4.cut.ALPHA), '.2f'),
                str(v4.RIDGES.get(name, v4.cut.RIDGE)))
    return (name,)


V4_NATIVE = {_cut_key(name): name for name in v4.DEV}
QP = {('cut', a, r) for a, r in product(('0.10', '0.20', '0.40'), ('0.001', '0.01', '0.1'))}
CORNERS = tuple(sorted(QP.difference(V4_NATIVE)))


def _expected():
    main = {(v31.MAIN, *key) for key in v31.GRID}
    controls = {(model, *key) for model, key in v31.ALIASES.values()}
    yield 'v3.1', sorted(main | controls), main
    yield 'v4', sorted(set(V4_NATIVE) | QP), QP
    yield 'v5', v5.ALL_KEYS, set(v5.ELIGIBLE_KEYS)
    yield 'v6', v6_grid.ALL_KEYS, set(v6_grid.ALL_KEYS)
    keys = {name: (*astuple(cfg), policy) for name, (cfg, policy) in v7.V7_ROWS.items()}
    yield 'v7', list(keys.values()), {keys[name] for name in v7.ELIGIBLE}


def _read():
    if (PIN != SEARCH['roster']['sha256'] or len(CORNERS) != 4
            or v31.GRID_SHA != SEARCH['v31']['grid_sha256']):
        raise ValueError('unregistered roster or parameters')
    for version in (*VERSIONS[:-1], 'v6.1'):
        path = EXP.parent / ('SFGDA-' + version) / 'configs/plan.json'
        checked_bytes(path, SEARCH[version.replace('.', '')]['plan_sha256'])
    raw = checked_bytes(EXP/'reports/SEARCH_ROSTER.csv', PIN)
    records = iter(csv.DictReader(io.StringIO(raw.decode('utf-8'))))
    rows = {}
    for version, keys, eligible in _expected():
        for i, key in enumerate(keys, 1):
            name = f'{version.upper().replace(".", "")}-{i:04d}'
            row = next(records, None)
            # Canonical JSON distinguishes 1, 1.0, "1" and true.
            if (row is None or row['condition_id'] != name or row['version'] != version
                    or v31.ascii_json(v31.parse(row['key_json'])) != v31.ascii_json(key)
                    or row['eligible_for_family_selection'] != str(int(key in eligible))):
                raise ValueError(f'misbound roster row {name}')
            aliases = tuple(row['aliases'].split('|')) if row['aliases'] else ()
            rows[name] = Condition(version, tuple(key), key in eligible, aliases, row['block'])
    if next(records, None) is not None:
        raise ValueError('extra roster rows')
    return rows


ROWS = _read()
KEYS = tuple(ROWS)
ROW = {name: i for i, name in enumerate(KEYS)}
GROUPS = {v: tuple(k for k, r in ROWS.items() if r.version == v) for v in VERSIONS}
HIST = tuple(name for name in KEYS if ROWS[name].version != 'v7')
BY_KEY = {(row.version, row.key): name for name, row in ROWS.items()}


def _check():
    if (len(BY_KEY) != len(KEYS) or tuple(map(len, GROUPS.values())) != (113, 22, 1528, 2984, 482)
            or [sum(ROWS[k].eligible for k in group) for group in GROUPS.values()]
            != [109, 9, 1526, 2984, 144]):
        raise ValueError('unexpected registered search size')
    for alias, name in ANCHORS.items():
        if alias not in ROWS[name].aliases:
            raise ValueError('missing historical anchor')
    aliases = {
        'v3.1': {a: (m, *k) for a, (m, k) in v31.ALIASES.items()},
        'v4': {a: k for k, a in V4_NATIVE.items()},
        'v5': v5.ALIASES, 'v6': v6_grid.ALIASES,
    }
    for version, mapping in aliases.items():
        for alias, key in mapping.items():
            if alias not in ROWS[BY_KEY[version, key]].aliases:
                raise ValueError(f'wrong historical alias {alias}')
    if (ROWS['V31-0021'].key != (v31.MAIN, *v4.base.RANKING)
            or ROWS['V4-0002'].key != (v4.STABLE,)
            or any(ROWS[k].key != key for k, key in v7.ANCHORS.items())
            or tuple(v7.V7_ROWS) != GROUPS['v7']):
        raise ValueError('incompatible cross-version references')


_check()


def _track_name(row):
    if row.version == 'v3.1':
        return row.version, row.key
    if row.version == 'v4':
        return row.version, 'f' if row.key == (v4.FROZEN,) else 'g'
    return row.version, row.key[:-1]


def _frozen(row):
    if row.version == 'v3.1':
        key = (row.key[0], *v31.FROZEN)
    elif row.version == 'v4':
        key = (v4.FROZEN,)
    elif row.version == 'v5':
        key = (*row.key[:4], 'none', '0.0', 'none', 0, 'none', 'none_0.0', 'zero_thresh')
    else:
        key = (*row.key[:4], 'none', 0, 0, 0., 'zero_thresh')
    return BY_KEY[row.version, key]


# Version identities are retained, even for the equal V3.1 / V4 f and g.
FROZEN = {k: _frozen(ROWS[k]) for k in HIST}
TRACKS = tuple(dict.fromkeys(_track_name(ROWS[k]) for k in HIST))
_INDEX = {key: i for i, key in enumerate(TRACKS)}
TRACK = {k: _INDEX[_track_name(ROWS[k])] for k in HIST}
RAW_TRACKS = tuple(sorted({TRACK[k] for k in HIST if FROZEN[k] == k or ROWS[k].aliases}))
if (len(TRACKS) != 2443 or len(set(FROZEN.values())) != 108
        or not all(TRACK[k] in RAW_TRACKS for k in v7.ANCHORS)):
    raise ValueError('invalid transport mapping')
