"""Exact five-seed aggregation and predeclared development comparisons."""
from fractions import Fraction as Q
from itertools import permutations

from .grid import ALIASES, PLAN, layout, roster

PAIRS = tuple(permutations(range(4), 2))
DIRECTIONS = [f'{s}→{t}' for s, t in PAIRS]
DEV = tuple(f'{d}_{s}' for d in ('Mutagenicity', 'NCI1', 'PROTEINS') for s in ('node', 'edge'))
SYNTHETIC = tuple(f'Synthetic{i}_{s}' for i in range(3) for s in ('node', 'edge'))
REQUIRED = ('approved', 'roster_verified', 'authenticated', 'numerically_clean', 'no_retries',
            'joint_complete', 'fresh_success', 'byte_identical', 'auc_parity', 'rescored')
BUDGET = {k: PLAN['budget'][k] for k in ('sources', 'transfers', 'logical_rows')}
ACC_CONTROLS = PLAN['gate']['strict_acc']
AUC_CONTROLS = PLAN['gate']['noninferior_auc_zero_margin']


def mean(values):
    values = list(values)
    return sum(values, Q(0)) / len(values)


def aggregate(cells, phase, keys=None):
    """Average seeds within direction before any direction or benchmark mean."""
    if keys is None:
        keys = roster(phase)
    _, tracks, index = layout(keys)
    if [r['cell'] for r in cells] != [[s, t, i] for s, t in PAIRS for i in range(5)]:
        raise ValueError('missing or repeated transfer')
    rows = []
    for cell in cells:
        n, p = cell['n'], cell['positive']
        if type(n) is not int or type(p) is not int or not 0 < p < n:
            raise ValueError('both classes required')
        den = 2 * p * (n - p)
        acc, auc = cell['counts']
        if (len(acc) != len(keys) or len(auc) != len(tracks)
                or any(type(v) is not int or not 0 <= v <= n for v in acc)
                or any(type(v) is not int or not 0 <= v <= den for v in auc)):
            raise ValueError('invalid counts')
        rows.append(([Q(v, n) for v in acc], [Q(v, den) for v in auc]))
    aggregated = []
    for j in range(0, 60, 5):
        accuracy, auc = zip(*rows[j:j+5])
        by_track = [mean(v) for v in zip(*auc)]
        aggregated.append([(mean(col), by_track[t]) for col, t in zip(zip(*accuracy), index, strict=True)])
    return aggregated


def group_means(results):
    rows = [row for table in results.values() for row in table]
    return [tuple(map(mean, zip(*cells))) for cells in zip(*rows, strict=True)]


def gate(metrics, valid):
    if valid is not True:
        return 'INVALID'
    acc, auc = metrics['V6_default']
    if (all(acc > metrics[name][0] for name in ACC_CONTROLS)
            and all(auc >= metrics[name][1] for name in AUC_CONTROLS)):
        return 'SUPPORTED_DEV'
    return 'HOLD_DEV_STOP'


def best_key(means):
    return min(means, key=lambda key: (-means[key][0], -means[key][1], key))


def decide(results, phase, synthetic, counts, evidence):
    keys = roster(phase)
    valid = (not synthetic and set(results) == set(DEV) and counts == BUDGET
             and all(evidence.get(k) is True for k in REQUIRED))
    means = dict(zip(keys, group_means(results), strict=True))
    metrics = {name: means[key] for name, key in ALIASES.items()}
    return dict(valid=valid, status=gate(metrics, valid), metrics=metrics,
                V6_DevBest=best_key(means), confirm_authorized=False)
