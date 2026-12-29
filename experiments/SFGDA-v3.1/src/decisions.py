"""Scorer-only exact aggregation, selection and phase decisions."""
from fractions import Fraction as Q
from itertools import permutations

from .specrff_adapt import ALIASES, GRID, MAIN, MODELS, grid_name, variants

PAIRS = tuple(permutations(range(4), 2))
DEV = tuple(f'{d}_{s}' for d in ('Mutagenicity', 'NCI1', 'PROTEINS') for s in ('node', 'edge'))
SYNTHETIC = tuple(f'Synthetic{i}_{s}' for i in range(3) for s in ('node', 'edge'))
TU = ('FRANKENSTEIN_node', 'FRANKENSTEIN_edge', 'DD_node')
OGB = ('ogbg-molhiv_node', 'ogbg-molhiv_edge')
DEFAULT = 'V31_default'
FROZEN, SYM, FIXED = 'ctrl_frozen_specrff', 'ctrl_sym_laplacian', 'ctrl_fixed_gamma1'
LINEAR = ('ctrl_lin_sgc/raw', 'ctrl_lin_sgc/rw')
NARROW = 'ctrl_rff_narrow/rw'
METRICS = ('accuracy', 'roc_auc')
BUDGET = {1: dict(fits=360, grid=39240, logical_rows=40680),
          2: dict(fits=300, grid=0, logical_rows=2700)}


def mean(values):
    values = list(values)
    return None if None in values else sum(values, Q(0))/len(values)


def average(rows):
    return {metric: mean(row[metric] for row in rows) for metric in METRICS}


def aggregate(cells, phase, dev_best=None):
    keys = {(s, t, i) for s, t in PAIRS for i in range(5)}
    by_id = {tuple(row['cell']): row for row in cells}
    names = {name for model in MODELS for name in variants(model, phase, dev_best)}
    if (len(cells) != len(keys) or set(by_id) != keys
            or any(set(row['counts']) != names for row in cells)):
        raise ValueError('incomplete or repeated cells')
    tables = {}
    for name in sorted(names):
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
                        or (denom > 0 and (type(wins) is not int or not 0 <= wins <= denom))):
                    raise ValueError('bad integral counts')
                rows.append(dict(accuracy=Q(correct, n), roc_auc=Q(wins, denom) if denom else None))
            directions[f'{s}→{t}'] = average(rows)
        tables[name] = dict(directions=directions, overall=average(list(directions.values())))
    if phase == 1:
        for name, (model, key) in ALIASES.items():
            if model == MAIN:
                tables[name] = tables[grid_name(key)]
    return tables


def select_best(rows):
    if len(rows) != 6:
        raise ValueError('six development benchmarks required')

    def order(key):
        # All strings in the hash-pinned grid are ASCII. Preserve spelling and integer k.
        scores = [-mean(b[grid_name(key)][m] for b in rows) for m in METRICS]
        return (*scores, tuple(x.encode('ascii') if isinstance(x, str) else x for x in key))
    return min(GRID, key=order)


def predicates(rows):
    if len(rows) != 6:
        raise ValueError('incomplete development roster')

    def beat(other, acc, auc, *, all_acc=False, all_auc=False, strict_auc=False):
        a, u = ([b[DEFAULT][m]-b[other][m] for b in rows] for m in METRICS)
        return (mean(a) >= Q(acc, 1000) and (mean(u) > 0 if strict_auc else mean(u) >= Q(auc, 1000))
                and (not all_acc or min(a) > 0) and (not all_auc or min(u) > 0))

    return dict(g_beat_frozen_rff=beat(FROZEN, 5, 10, all_auc=True),
                g_beat_linear_ctrl=all(beat(c, 30, 30, all_acc=True, all_auc=True) for c in LINEAR),
                g_beat_sym_laplacian=beat(SYM, 0, 0, strict_auc=True),
                g_clear_v3_gnn_bar=(mean(b[DEFAULT]['accuracy'] for b in rows) >= Q(6783, 10000)
                                    and mean(b[DEFAULT]['roc_auc'] for b in rows) >= Q(7196, 10000)))


def confirmation(rows):
    def beats(group, metric, other):
        return mean(rows[b][DEFAULT][metric]-rows[b][other][metric] for b in group) > 0
    return dict(tu_group_mean_acc_strict_gt=all(beats(TU, 'accuracy', c)
                for c in (FROZEN, NARROW, LINEAR[1])),
                ogb_group_mean_auc_strict_gt=all(beats(OGB, 'roc_auc', c)
                for c in (FROZEN, LINEAR[1])))


def complete_metrics(results, phase, dev_best):
    expected = {k for m in MODELS for k in variants(m, phase, dev_best)}
    if phase == 1:
        expected.update(ALIASES)
    for table in results.values():
        if set(table) != expected:
            return False
        if phase == 1:
            if any(table[name] != table[grid_name(key)] for name, (model, key) in ALIASES.items()
                   if model == MAIN):
                return False
        else:
            if any(table[name] != table['V31_DevBest'] for name, (model, key) in ALIASES.items()
                   if name in table and model == MAIN and key == tuple(dev_best)):
                return False
        for item in table.values():
            dirs = item['directions']
            if (set(dirs) != {f'{s}→{t}' for s, t in PAIRS}
                    or any(type(r.get(m)) is not Q or not 0 <= r[m] <= 1
                           for r in dirs.values() for m in METRICS)
                    or item['overall'] != average(list(dirs.values()))):
                return False
    return True


def decide(results, *, phase, synthetic, counts, evidence, dev_best=None):
    roster = DEV if phase == 1 else TU+OGB
    ok = (synthetic is False and set(results) == set(roster)
          and all(type(counts.get(k)) is int and counts[k] == n for k, n in BUDGET[phase].items())
          and all(evidence.get(k) is True for k in (
              'approved', 'roster_verified', 'authenticated', 'numerically_clean', 'no_retries',
              'joint_complete', 'fresh_success', 'byte_identical', 'rescored'))
          and complete_metrics(results, phase, dev_best))
    if not ok:
        return dict(valid=False, status='INVALID_RUN_BLOCKED' if phase == 1 else 'HOLD_CONFIRM')
    rows = {b: {k: m['overall'] for k, m in results[b].items()} for b in roster}
    if phase == 2:
        gates = confirmation(rows)
        return dict(valid=True, predicates=gates, V31_DevBest=dev_best,
                    status='CONFIRMED' if all(gates.values()) else 'NOT_CONFIRMED')
    tables = list(rows.values())
    gates = predicates(tables)
    return dict(valid=True, predicates=gates, V31_DevBest=select_best(tables),
                status='RELEASE_TO_PHASE2' if all(gates.values()) else 'HOLD_DEV_STOP')


def hypothesis_tables(results):
    """Paired benchmark differences. The fixed-gamma attribution is descriptive."""
    output = {}
    for bench, table in results.items():
        def gap(a, b):
            left, right = table[a]['overall'], table[b]['overall']
            return {m: None if None in (left[m], right[m]) else left[m]-right[m] for m in METRICS}
        output[bench] = dict(
            H1=gap(DEFAULT, FROZEN),
            H2=dict(joint=gap(DEFAULT, SYM), operator=gap(FIXED, SYM), adaptation=gap(DEFAULT, FIXED)),
            H3={k: gap(DEFAULT, k) for k in LINEAR},
            H4={k: gap(DEFAULT, k) for k in (FROZEN, 'ctrl_rff_narrow/raw', NARROW, LINEAR[1])})
    return output


def group_means(results, phase):
    """Exact per-method means, retaining each protocol's own benchmark set."""
    groups = {'development': (tuple(results), METRICS)} if phase == 1 else {
        'TU': (TU, ('accuracy',)), 'OGB': (OGB, ('roc_auc',))}
    output = {}
    for label, (benches, metrics) in groups.items():
        output[label] = {
            name: {m: mean(results[b][name]['overall'][m] for b in benches) for m in metrics}
            for name in results[benches[0]]}
    return output
