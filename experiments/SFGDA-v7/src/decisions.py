"""Exact paired development summaries. No selection feeds back to blind inference."""
from dataclasses import astuple
from fractions import Fraction as Q
from itertools import permutations

from .config import Config
from .roster import (BASE as FROZEN, DEFAULT, ELIGIBLE, KEYS, ORDINARY as CONTROL,
                     READOUT as ROW_ID, ROW as INDEX, SHARED, V7_ROWS)

PAIRS = tuple(permutations(range(4), 2))
DIRECTIONS = tuple(f'{s}→{t}' for s, t in PAIRS)
BENCHMARKS = ('Mutagenicity_node', 'Mutagenicity_edge', 'NCI1_node', 'NCI1_edge',
              'PROTEINS_node', 'PROTEINS_edge', 'FRANKENSTEIN_node', 'FRANKENSTEIN_edge',
              'DD_node', 'ogbg-molhiv_node', 'ogbg-molhiv_edge')
# (benchmark slice, accuracy=0 or AUC=1, number of directions per benchmark)
GROUPS = {
    'legacy72_accuracy': (slice(6), 0, 12),
    'legacy72_roc_auc': (slice(6), 1, 12),
    'TU108_accuracy': (slice(9), 0, 12),
    'TU108_roc_auc': (slice(9), 1, 12),
    'OGB24_roc_auc': (slice(9, 11), 1, 12),
    'MN48_accuracy': (slice(4), 0, 12),
    'MN48_roc_auc': (slice(4), 1, 12),
    'PROTEINS24_accuracy': (slice(4, 6), 0, 12),
    'PROTEINS24_roc_auc': (slice(4, 6), 1, 12),
    'USBD12_accuracy': (slice(4), 0, 3),
}
PROFILES = {
    'legacy72': ('legacy72_accuracy', 'legacy72_roc_auc'),
    'TU108': ('TU108_accuracy', 'TU108_roc_auc'),
    'OGB24': ('OGB24_roc_auc',),
}
MAIN_GROUPS = ('legacy72_accuracy', 'TU108_accuracy', 'OGB24_roc_auc')
REQUIRED = ('approved', 'roster_verified', 'authenticated', 'numerically_clean', 'no_retries',
            'joint_complete', 'fresh_success', 'byte_identical', 'auc_parity', 'rescored')
BUDGET = dict(sources=220, transfers=660, logical_rows=660 * len(KEYS))
PRIMARY = ROW_ID[Config(), 'g_fixed_k0']
BEFORE = ROW_ID[Config(), 'f_zero']
if (len(KEYS) != 485 or len(INDEX) != 485 or len(ROW_ID) != 482
        or len(set(ELIGIBLE)) != 144 or DEFAULT != PRIMARY or PRIMARY != 'V7-0374'):
    raise ValueError('unexpected V7 execution roster')

# Same continuous vector under different decisions. Do not score a threshold as an AUC.
AUC_SOURCE = {key: key for key in KEYS}
for key, (config, readout) in V7_ROWS.items():
    if readout in ('g_zero', 'rank_g_count_f0'):
        AUC_SOURCE[key] = ROW_ID[config, 'g_fixed_k0']
    if readout == 'rank_g0_count_f':
        AUC_SOURCE[key] = CONTROL

FEATURE_CONTROLS = tuple(ROW_ID[Config(feature=f), 'g_fixed_k0']
                         for f in ('extra_global_18_groups', 'counts_shares', 'counts_shares_means'))
SUPERVISION = tuple(ROW_ID[Config(direction_prop_weight=a, fit_prop_weight=b), 'g_fixed_k0']
                    for a, b in ((0, 0), (0, .5), (.5, 0)))


def mean(values):
    values = list(values)
    return sum(values, Q(0)) / len(values)


def cell_metrics(cell):
    n, positive = cell['n'], cell['positive']
    if type(n) is not int or type(positive) is not int or not 0 < positive < n:
        raise ValueError('both classes required')
    den = 2 * positive * (n - positive)
    correct, wins = cell['counts']
    if (len(correct) != len(KEYS) or len(wins) != len(KEYS)
            or any(type(v) is not int or not 0 <= v <= n for v in correct)
            or any(type(v) is not int or not 0 <= v <= den for v in wins)
            or any(wins[INDEX[k]] != wins[INDEX[source]] for k, source in AUC_SOURCE.items())):
        raise ValueError('invalid score counts or shared AUC mismatch')
    return [(Q(a, n), Q(u, den)) for a, u in zip(correct, wins, strict=True)]


def aggregate(cells, phase, keys=None):
    """Pair seeds before giving each direction one vote."""
    if phase != 1 or (keys is not None and tuple(keys) != KEYS):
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


def group_means(results):
    if set(results) != set(BENCHMARKS):
        raise ValueError('unregistered or incomplete benchmark set')
    for table in results.values():
        if len(table) != 12 or any(len(row) != len(KEYS) for row in table):
            raise ValueError('incomplete direction table')
    metrics = {key: {} for key in KEYS}
    for group, (subset, metric, count) in GROUPS.items():
        rows = [row for name in BENCHMARKS[subset] for row in results[name][:count]]
        for i, key in enumerate(KEYS):
            metrics[key][group] = mean(row[i][metric] for row in rows)
    return metrics


def typed_key(key):
    config, readout = V7_ROWS[key]
    return (*astuple(config), readout)


def ranking(metrics, profile):
    columns = PROFILES[profile]
    return sorted(ELIGIBLE, key=lambda k: (*(-metrics[k][c] for c in columns), typed_key(k)))


def decide(results, phase, synthetic, counts, evidence):
    metrics = group_means(results)
    valid = (phase == 1 and synthetic is False and counts == BUDGET
             and all(evidence.get(k) is True for k in REQUIRED))
    default = metrics[PRIMARY]
    delta = {g: default[g] - metrics[CONTROL][g] for g in MAIN_GROUPS[1:]}
    if not valid:
        return dict(valid=False, status='INVALID', winners={})

    winners = {name: ranking(metrics, name)[0] for name in PROFILES}
    best_auc = metrics[winners['OGB24']]['OGB24_roc_auc']
    ties = sorted((k for k in ELIGIBLE if metrics[k]['OGB24_roc_auc'] == best_auc), key=typed_key)
    h1 = all(d > 0 for d in delta.values())
    h2 = all(default['legacy72_accuracy'] > metrics[k]['legacy72_accuracy']
             for k in (CONTROL, SHARED))
    h3 = {}
    for g in MAIN_GROUPS:
        h3[g] = dict(
            structural=all(default[g] > metrics[k][g] for k in FEATURE_CONTROLS),
            supervision=all(default[g] > metrics[k][g] for k in SUPERVISION),
            propagation_interaction=(default[g] - metrics[CONTROL][g]
                                     - metrics[BEFORE][g] + metrics[FROZEN][g]))
    return dict(valid=True, status='SUPPORTED' if h1 else 'NOT_SUPPORTED',
                primary=PRIMARY, comparator=CONTROL, primary_delta=delta,
                H1=h1, H2=h2, H3=h3, winners=winners, OGB24_exact_ties=ties,
                metrics=metrics)
