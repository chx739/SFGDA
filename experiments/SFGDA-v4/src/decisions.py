"""Exact paired aggregation and the predeclared R1 release decision."""
from fractions import Fraction as Q
from itertools import permutations

from .controls import DEFAULT, SINGLE, STABLE, GROUPED, FROZEN, variants

PAIRS = tuple(permutations(range(4), 2))
DIRECTIONS = [f'{s}→{t}' for s, t in PAIRS]
DEV = tuple(f'{d}_{s}' for d in ('Mutagenicity', 'NCI1', 'PROTEINS') for s in ('node', 'edge'))
SYNTHETIC = tuple(f'Synthetic{i}_{s}' for i in range(3) for s in ('node', 'edge'))
TU = ('FRANKENSTEIN_node', 'FRANKENSTEIN_edge', 'DD_node')
OGB = ('ogbg-molhiv_node', 'ogbg-molhiv_edge')
METRICS = ('accuracy', 'roc_auc')
SIMPLE = (STABLE, GROUPED, 'ctrl_oof_threshold', 'ctrl_platt', 'ctrl_isotonic')
NOGRAPH = 'ctrl_nograph'
BUDGET = {1: dict(sources=120, transfers=360, logical_rows=6480),
          2: dict(sources=100, transfers=300, logical_rows=3000)}
REQUIRED = ('approved', 'roster_verified', 'authenticated', 'numerically_clean', 'no_retries',
            'joint_complete', 'fresh_success', 'byte_identical', 'auc_parity', 'rescored')


def mean(values):
    values = list(values)
    return None if not values or None in values else sum(values, Q(0))/len(values)


def average(rows):
    return {metric: mean(row[metric] for row in rows) for metric in METRICS}


def aggregate(cells, phase):
    keys = {(s, t, i) for s, t in PAIRS for i in range(5)}
    by_id = {tuple(row['cell']): row for row in cells}
    names = variants(phase)
    if (len(cells) != len(keys) or set(by_id) != keys
            or any(set(r['counts']) != set(names) or any(type(x) is not int for x in r['cell'])
                   for r in cells)):
        raise ValueError('incomplete or repeated cells')
    tables = {}
    for name in names:
        directions = {}
        for s, t in PAIRS:
            rows = []
            for seed in range(5):
                cell = by_id[s, t, seed]
                n, pos = cell['n'], cell['positive']
                correct, wins, ties, pred = cell['counts'][name]
                denom = 2*pos*(n-pos)
                if (type(n) is not int or n < 1 or any(type(x) is not int or not 0 <= x <= n
                        for x in (pos, correct, ties, pred)) or (denom == 0 and wins is not None)
                        or (denom > 0 and (type(wins) is not int or not 0 <= wins <= denom))
                        or (name != FROZEN and wins != cell['counts'][SINGLE][1])):
                    raise ValueError('bad integral counts or per-transfer AUC mismatch')
                rows.append(dict(accuracy=Q(correct, n), roc_auc=Q(wins, denom) if denom else None))
            directions[f'{s}→{t}'] = average(rows)
        tables[name] = dict(directions=directions, overall=average(list(directions.values())))
    return tables


def complete_metrics(results, phase):
    if len(results) != BUDGET[phase]['transfers']//60:
        return False
    for table in results.values():
        if set(table) != set(variants(phase)):
            return False
        for name, item in table.items():
            dirs = item['directions']
            if (set(dirs) != set(DIRECTIONS)
                    or any(type(row.get(m)) is not Q or not 0 <= row[m] <= 1
                           for row in dirs.values() for m in METRICS)
                    or item['overall'] != average(list(dirs.values()))
                    or (name != FROZEN and any(row['roc_auc'] != table[SINGLE]['directions'][d]['roc_auc']
                                                for d, row in dirs.items()))):
                return False
    return True


def group_means(results, phase):
    groups = {'development': (tuple(results), METRICS)} if phase == 1 else {
        'TU': (TU, ('accuracy',)), 'OGB': (OGB, ('roc_auc',))}
    return {group: {name: {m: mean(results[b][name]['overall'][m] for b in benches)
                           for m in metrics} for name in variants(phase)}
            for group, (benches, metrics) in groups.items()}


def release(acc):
    """All gates refer to the same 72-direction equal-weight means."""
    if any(type(v) is not Q or not 0 <= v <= 1 for v in acc.values()):
        raise ValueError('exact accuracy fractions required')
    def beats(name):
        return acc[name]-acc[SINGLE] >= Q(25, 10000), all(acc[name] > acc[c] for c in SIMPLE)
    single, simple = beats(DEFAULT)
    graph = acc[DEFAULT] > acc[NOGRAPH]
    gates = dict(g_beat_single_g=single, g_beat_simple_controls=simple, g_beat_nograph=graph)
    if single and simple and graph:
        status = 'RELEASE_V4_FULL_TO_PHASE2'
    elif not graph and ((single and simple) or all(beats(NOGRAPH))):
        status = 'RELEASE_NOGRAPH_CANDIDATE_HOLD_FULL'
    else:
        status = 'HOLD_DEV_STOP'
    return dict(valid=True, status=status, predicates=gates)


def decide(results, *, phase, synthetic, counts, evidence):
    roster = DEV if phase == 1 else TU+OGB
    ok = (synthetic is False and set(results) == set(roster) and counts == BUDGET[phase]
          and all(type(v) is int for v in counts.values())
          and all(evidence.get(k) is True for k in REQUIRED) and complete_metrics(results, phase))
    if not ok:
        return dict(valid=False, status='INVALID_RUN_BLOCKED')
    if phase == 2:
        # R1 specifies the roster and metrics, but no second selection or release rule.
        return dict(valid=True, status='CONFIRM_REPORTED')
    return release({k: v['accuracy'] for k, v in group_means(results, 1)['development'].items()})
