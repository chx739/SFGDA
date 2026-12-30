"""Exact aggregation of a fixed confirmatory roster. No target-dependent selection."""
from fractions import Fraction as Q
from itertools import permutations

from .methods import KEYS

PAIRS = tuple(permutations(range(4), 2))
DIRECTIONS = tuple(f'{s}→{t}' for s, t in PAIRS)
BENCHMARKS = ('FRANKENSTEIN_node', 'FRANKENSTEIN_edge', 'DD_node',
              'ogbg-molhiv_node', 'ogbg-molhiv_edge')
SYNTHETIC = tuple('Synthetic' + name for name in BENCHMARKS)
# Each group's tuple contains the benchmark slice and the column of (accuracy, AUC).
GROUPS = {'TU36_accuracy': (slice(0, 3), 0), 'OGB24_roc_auc': (slice(3, 5), 1)}
REQUIRED = ('approved', 'roster_verified', 'authenticated', 'numerically_clean', 'no_retries',
            'joint_complete', 'fresh_success', 'byte_identical', 'auc_parity', 'rescored')
BUDGET = dict(sources=100, transfers=300, logical_rows=5100)
PRIMARY = 'V6_default'
CONTROL = 'V6_overlap'
SAME_RANKING = ('V31_devbest', 'V4_default', 'V4_fixed_k0')


def mean(values):
    values = list(values)
    return sum(values, Q(0)) / len(values)


def cell_metrics(cell):
    """Convert exact counts into rates before any averaging over tasks."""
    n, positive = cell['n'], cell['positive']
    if type(n) is not int or type(positive) is not int or not 0 < positive < n:
        raise ValueError('both classes required')
    den = 2 * positive * (n - positive)
    correct, wins = cell['counts']
    if (len(correct) != len(KEYS) or len(wins) != len(KEYS)
            or any(type(v) is not int or not 0 <= v <= n for v in correct)
            or any(type(v) is not int or not 0 <= v <= den for v in wins)):
        raise ValueError('invalid score counts')
    if len({wins[KEYS.index(key)] for key in SAME_RANKING}) != 1:
        raise ValueError('V4 decision changed AUC on its shared ranking')
    return [(Q(a, n), Q(u, den)) for a, u in zip(correct, wins, strict=True)]


def aggregate(cells, phase, keys=None):
    """Each direction receives equal weight after its five paired seeds are averaged."""
    if phase != 2 or (keys is not None and tuple(keys) != KEYS):
        raise ValueError('unexpected phase or variant order')
    if [c['cell'] for c in cells] != [[s, t, i] for s, t in PAIRS for i in range(5)]:
        raise ValueError('missing or repeated transfer')
    sizes = {}
    rows = []
    for cell in cells:
        target = cell['cell'][1]
        shape = cell['n'], cell['positive']
        if sizes.setdefault(target, shape) != shape:
            raise ValueError('target population changed across transfers')
        rows.append(cell_metrics(cell))
    return [[tuple(map(mean, zip(*values))) for values in zip(*rows[j:j+5], strict=True)]
            for j in range(0, len(rows), 5)]


def benchmark_order(results):
    for names in (BENCHMARKS, SYNTHETIC):
        if set(results) == set(names):
            return names
    raise ValueError('unregistered or incomplete benchmark set')


def group_means(results):
    names = benchmark_order(results)
    for table in results.values():
        if len(table) != 12 or any(len(row) != len(KEYS) for row in table):
            raise ValueError('incomplete direction table')
    metrics = {key: {} for key in KEYS}
    for group, (subset, metric) in GROUPS.items():
        rows = [row for name in names[subset] for row in results[name]]
        for i, key in enumerate(KEYS):
            metrics[key][group] = mean(row[i][metric] for row in rows)
    return metrics


def decide(results, phase, synthetic, counts, evidence):
    metrics = group_means(results)
    valid = (phase == 2 and synthetic is False and set(results) == set(BENCHMARKS)
             and counts == BUDGET and all(evidence.get(k) is True for k in REQUIRED))
    delta = {name: metrics[PRIMARY][name] - metrics[CONTROL][name] for name in GROUPS}
    status = 'INVALID'
    if valid:
        status = 'SUPPORTED' if all(d > 0 for d in delta.values()) else 'NOT_SUPPORTED'
    return dict(valid=valid, status=status, primary=PRIMARY, comparator=CONTROL,
                primary_delta=delta, metrics=metrics)
