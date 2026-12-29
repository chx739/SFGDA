"""Exact comparisons on the preregistered float64 menu. No fitted scale factors."""
from fractions import Fraction as Q
from itertools import permutations, product

import numpy as np
from scipy.special import expit
from sfgda.metrics import binary_metrics

UNIF = (1, 1, 1)
GRID = tuple((i, j, 20-i-j) for i in range(21) for j in range(21-i))
W = (UNIF, *GRID)
L1 = {w: sum(abs(Q(k, sum(w)) - Q(1, 3)) for k in w) for w in W}
PAIRS = tuple(permutations(range(4), 2))
CELLS = tuple((s, t, r) for (s, t), r in product(PAIRS, range(3)))
SUITES = ('acc', 'auc', 'safe')
LEVELS = ('unif', 'global', 'source_fixed', 'domain')
SINGLE = 'indeterminate_single_class_target'


def mean(values):
    values = list(values)
    return sum(values, Q(0)) / len(values)


def finite(m, ndim):
    if (type(m) is not np.ndarray or m.dtype != np.float64 or m.ndim != ndim
            or not m.size or not np.isfinite(m).all()):
        raise ValueError("require finite float64 margins")


def combine(m, w=UNIF):
    finite(m, 2)
    if m.shape[1] != 3 or w not in L1 or any(type(k) is not int for k in w):
        raise ValueError("invalid hop matrix or menu candidate")
    a, b, c = m.T
    with np.errstate(over='raise', invalid='raise'):
        if w == UNIF:
            return ((a + b) + c) / 3.0
        i, j, k = w
        return (((i * a) + (j * b)) + (k * c)) / 20.0


def labels(y, n):
    y = np.asarray(y)
    if y.shape != (n,) or y.dtype.kind not in 'biuf' or not np.all((y == 0) | (y == 1)):
        raise ValueError("unaligned binary labels")
    return y.astype(bool, copy=False)


def rates(y, m):
    finite(m, 1)
    y = labels(y, len(m))
    correct = Q(int(np.count_nonzero((m >= 0) == y)), len(y))
    pos, neg = m[y], np.sort(m[~y])
    if not len(pos) or not len(neg):
        return correct, None
    twice = np.searchsorted(neg, pos, 'left') + np.searchsorted(neg, pos, 'right')
    return correct, Q(int(twice.sum()), 2 * len(pos) * len(neg))


def metrics(y, m):
    acc, auc = rates(y, m)
    y = labels(y, len(m))
    pred = m >= 0
    rec = [Q(int((pred[y == c] == c).sum()), int((y == c).sum()))
           if (y == c).any() else None for c in (False, True)]
    cal = binary_metrics(y, expit(m), threshold=0.5, bins=15)
    return dict(accuracy=acc, roc_auc=auc, recall_0=rec[0], recall_1=rec[1],
                balanced_accuracy=mean(rec) if auc is not None else None,
                positive_rate=Q(int(pred.sum()), len(y)), nll=cal['nll'], ece=cal['ece'])


def menu(y, m):
    table = {w: rates(y, combine(m, w)) for w in W}
    if table[UNIF][1] is None:
        raise ValueError(SINGLE)
    return table


def utility(table, w):
    a, c = table[w]
    x, y = table[UNIF]
    return ((a-x) + (c-y)) / 2


def select(tables, suite, *, mean_safe=False):
    """One weight across a scope. Only dir_mean_safe tests feasibility after averaging."""
    if suite not in SUITES or not tables:
        raise ValueError("invalid scope")
    x, y = (mean(t[UNIF][i] for t in tables) for i in (0, 1))
    keys = {}
    for w in W:
        if suite == 'safe' and not mean_safe and any(
                t[w][0] < t[UNIF][0] or t[w][1] < t[UNIF][1] for t in tables):
            continue
        a, c = (mean(t[w][i] for t in tables) for i in (0, 1))
        if suite == 'safe':
            da, dc = a-x, c-y
            if min(da, dc) < 0:
                continue
            key = (-(da+dc)/2, -min(da, dc), -da)
        else:
            key = (-a, -c) if suite == 'acc' else (-c, -a)
        keys[w] = (*key, L1[w], w)
    return min(keys, key=keys.get)


def nested(tables):
    """Input keys are directions at one seed. Keep the selected weights for auditing."""
    if set(tables) != set(PAIRS):
        raise ValueError("incomplete seed")
    suites = {}
    for suite in SUITES:
        glob = select(list(tables.values()), suite)
        src = {s: select([v for (i, _), v in tables.items() if i == s], suite)
               for s in range(4)}
        weights = {d: (UNIF, glob, src[d[0]], select([v], suite)) for d, v in tables.items()}
        summary = {}
        for i, level in enumerate(LEVELS):
            a, c = (mean(tables[d][ws[i]][j] for d, ws in weights.items()) for j in (0, 1))
            u = mean(utility(tables[d], ws[i]) for d, ws in weights.items())
            summary[level] = dict(acc=a, auc=c, utility=u)
        name = 'utility' if suite == 'safe' else suite
        values = [summary[level][name] for level in LEVELS]
        if values != sorted(values) or (suite == 'safe' and values[0] != 0):
            raise ArithmeticError("nesting violation")
        suites[suite] = dict(summary=summary, weights=weights,
                             src_minus_global=values[2]-values[1], dom_minus_src=values[3]-values[2])
    return suites


def graph_oracle(y, m):
    baseline = combine(m)
    y = labels(y, len(m))
    correct = (m >= 0) == y[:, None]
    count = correct.sum(axis=1)
    n = len(y)
    sole = correct & (count == 1)[:, None]
    rescue = sole & ((baseline >= 0) != y)[:, None]
    disagree = int(((count > 0) & (count < 3)).sum())
    wrong, right = (Q(int((count == k).sum()), n) for k in (0, 3))
    if 1 - wrong != right + Q(disagree, n):
        raise ArithmeticError("graph oracle identity")
    return dict(graph_acc_oracle=1-wrong, all_wrong_rate=wrong, all_correct_rate=right,
                disagree_rate=Q(disagree, n), disagreements=disagree, n=n,
                sole_correct=sole.sum(0).tolist(), sole_correct_uniform_rescue=rescue.sum(0).tolist())


def pooled(rows, supported=True):
    n = sum(r['disagreements'] for r in rows)
    return {name: [Q(sum(r[name][i] for r in rows), n) if n and supported else None
                   for i in range(3)] for name in ('sole_correct', 'sole_correct_uniform_rescue')}


def direction(d):
    return f'{d[0]}->{d[1]}'


def benchmark(data, polarity):
    """data maps (source, target, seed) to (labels, ordered three-hop margins)."""
    if set(data) != set(CELLS):
        raise ValueError("incomplete family")
    if any(len(np.unique(y)) == 1 for y, m in data.values()):
        return dict(status=SINGLE)
    tables = {k: menu(*v) for k, v in data.items()}
    graphs = {k: graph_oracle(*v) for k, v in data.items()}
    seeds, contributions, screens = [], [], {}
    for r in range(3):
        suites = nested({d: tables[*d, r] for d in PAIRS})
        for d in PAIRS:
            key = (*d, r)
            table = tables[key]
            _, _, src, dom = suites['safe']['weights'][d]
            gain = utility(table, dom) - utility(table, src)
            contributions.append(gain)
            screens[key] = dict(u_adapt=gain, hop_disagree=graphs[key]['disagree_rate'],
                                dom_cellsafe=[Q(k, sum(dom)) for k in dom])
        for row in suites.values():
            row['weights'] = {direction(d): dict(zip(LEVELS, ws)) for d, ws in row['weights'].items()}
        seeds.append(suites)

    def avg(suite, level, key):
        return mean(seed[suite]['summary'][level][key] for seed in seeds)

    src, dom = (avg('safe', level, 'utility') for level in LEVELS[2:])
    acc = avg('safe', 'domain', 'acc')
    summary = dict(S=acc-avg('safe', 'unif', 'acc'), dom_cellsafe_acc=acc,
                   A=mean(seed['acc']['dom_minus_src'] for seed in seeds),
                   C=mean(seed['auc']['dom_minus_src'] for seed in seeds),
                   U_src=src, U_dom=dom, U_adapt=dom-src,
                   R_src_share=src/dom if dom else None,
                   G=mean(row['graph_acc_oracle'] for row in graphs.values())-avg('safe', 'unif', 'acc'))
    if mean(contributions) != dom-src or min(contributions) < 0 or not 0 <= src <= dom:
        raise ArithmeticError("invalid adaptation decomposition")
    dirs = {}
    for d in PAIRS:
        cells = [(*d, r) for r in range(3)]
        rows = [graphs[k] for k in cells]
        ts = [tables[k] for k in cells]
        selected = {}
        for suite in SUITES:
            w = select(ts, suite, mean_safe=True)
            selected['dir_mean_' + suite] = dict(weight=w, acc=mean(t[w][0] for t in ts),
                                                auc=mean(t[w][1] for t in ts))
        dirs[direction(d)] = dict(**selected, graph_oracle=rows, pooled=pooled(rows),
                                  cells=[screens[k] for k in cells],
                                  u_adapt=mean(screens[k]['u_adapt'] for k in cells))
    summary['ex_rate'] = {
        name: dirs[polarity[name]]['pooled']['sole_correct_uniform_rescue']
        if polarity[name] is not None else [None]*3
        for name in ('compression_extreme', 'expansion_extreme')}
    return dict(summary=summary, seeds=seeds, directions=dirs)
