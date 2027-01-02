"""R1 scoring on frozen arrays. Pure functions, no file access or model imports."""
import csv
from fractions import Fraction as Q
from io import StringIO
from itertools import permutations, product
from math import isfinite, sqrt

import numpy as np


BENCHMARKS = ('Mutagenicity_node', 'Mutagenicity_edge', 'NCI1_node', 'NCI1_edge',
              'PROTEINS_node', 'PROTEINS_edge', 'FRANKENSTEIN_node', 'FRANKENSTEIN_edge',
              'DD_node', 'ogbg-molhiv_node', 'ogbg-molhiv_edge')
PAIRS = tuple(permutations(range(4), 2))
DIRECTIONS = tuple(f'{s}→{t}' for s, t in PAIRS)
SEEDS = range(5)
CELLS = [(s, t, i) for s, t in PAIRS for i in SEEDS]
AXES = {'a': (0, .5, 1), 'm': (.25, .5), 'c': (.1, .35, 1)}
GRID = {f'G{i:02}': dict(zip(AXES, values, strict=True))
        for i, values in enumerate(product(*AXES.values()), 1)}
KEYS = (*GRID, 'B', 'FLOOR', 'TIE', 'R', 'R_K', 'P_RK', 'B_K', 'P_BK', 'SOFT', 'AUX',
        'SIZE', 'ZERO', 'NONE', 'HALF', 'FULL', 'F', 'H', 'PHI', 'NONE_A0', 'NONE_A1', 'NONE_PHI')
P = 'G08'
SHARED = (('G01', 'G02', 'G03'), ('G04', 'G05', 'G06'),
          ('G07', P, 'G09', 'P_RK', 'P_BK', 'SOFT', 'AUX', 'SIZE', 'ZERO'),
          ('G10', 'G11', 'G12'), ('G13', 'G14', 'G15'), ('G16', 'G17', 'G18'),
          ('B', 'B_K'), ('R', 'R_K'))
GROUPS = {'TU108': BENCHMARKS[:9], 'legacy72': BENCHMARKS[:6], 'OGB24': BENCHMARKS[9:],
          'MN48': BENCHMARKS[:4], 'PROTEINS24': BENCHMARKS[4:6]}
RANKING = {'TU108': ('accuracy', 'roc_auc'), 'legacy72': ('accuracy', 'roc_auc'),
           'OGB24': ('roc_auc',)}
FOCUS = (('PROTEINS_node', '1→3'), ('DD_node', '3→0'), ('DD_node', '2→0'),
         ('FRANKENSTEIN_edge', '1→3'), ('NCI1_edge', '0→3'), ('ogbg-molhiv_node', '0→3'))
MEASURES = ('accuracy', 'roc_auc', 'mae')
RATES = ('u', 'v', 'q', 'gate_mean', 'clip_rate', 'uv_agree', 'gate_zero', 'gate_one',
         'gate_q25', 'gate_q50', 'gate_q75')
FLAGS = ('saturated', 'at_radius', 'round_zero', 'same_side')
ANCHORS = ('B', 'R', P)


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _pair_wins2(y, x):
    """Each positive earns 2 per lower negative and 1 per tied negative."""
    neg = np.sort(x[~y])
    pos = x[y]
    left = np.searchsorted(neg, pos, side='left')
    right = np.searchsorted(neg, pos, side='right')
    return int(left.sum() + right.sum())


def _midrank_wins2(y, x):
    """Twice the Wilcoxon rank sum minus twice its minimum."""
    order = np.argsort(x, kind='stable')
    z = x[order]
    # For a tie block [lo, hi) its 1-based doubled midrank is lo+1+hi.
    edges = np.concatenate(([0], np.flatnonzero(z[1:] != z[:-1]) + 1, [len(x)]))
    rank2 = np.repeat(edges[:-1] + 1 + edges[1:], np.diff(edges))
    p = int(y.sum())
    return int(rank2[y[order]].sum()) - p * (p + 1)


def _diagnostics(d, counts, n):
    _check(all(type(d[k]) in (int, float) and isfinite(d[k]) and 0 <= d[k] <= 1 for k in RATES)
           and all(type(d[k]) in (int, float) and isfinite(d[k]) and d[k] >= 0
                   for k in ('u_rms', 'v_rms'))
           and all(type(d[k]) is bool for k in FLAGS)
           and d['gate_q25'] <= d['gate_q50'] <= d['gate_q75'], 'invalid main diagnostics')
    _check(type(d['moved']) is int and d['moved'] == counts[P] - counts['R']
           and d['q'] == counts['R'] / n and abs(d['moved']) <= 35 * n // 100
           and d['at_radius'] == (abs(d['moved']) == 35 * n // 100)
           and (not d['saturated'] or d['at_radius']), 'inconsistent main count')
    return {k: d[k] for k in (*RATES, *FLAGS, 'u_rms', 'v_rms', 'moved')}


def _shared(rows):
    for group in SHARED:
        _check(len({rows[k]['wins2'] for k in group}) == 1, 'shared AUC mismatch')
    for group in (('B', 'TIE', 'P_BK'), ('R', 'FLOOR', 'P_RK', 'F'),
                  (P, 'R_K', 'B_K', 'NONE', 'HALF', 'FULL', 'NONE_A0', 'NONE_A1', 'NONE_PHI')):
        _check(len({rows[k]['k'] for k in group}) == 1, 'shared count mismatch')


def score_cell(y, arrays, diag, s, t, seed):
    """The caller grants aligned labels only after freeze, identity checks and replay."""
    y = np.asarray(y)
    _check(all(type(i) is int for i in (s, t, seed)) and (s, t, seed) in CELLS,
           'unknown transfer')
    _check(y.ndim == 1 and y.dtype.kind in 'biu' and np.array_equal(np.unique(y), [0, 1]),
           'two mapped classes required')
    positive = y.astype(bool)
    n = len(y)
    scores, hard, ids = arrays['scores'], arrays['hard'], arrays['ids']
    _check(ids.dtype == np.int64 and ids.shape == (n,) and (ids[1:] > ids[:-1]).all()
           and np.array_equal(arrays['keys'], KEYS)
           and scores.shape == hard.shape == (len(KEYS), n)
           and scores.dtype == np.float64 and np.isfinite(scores).all()
           and hard.dtype == np.uint8 and (hard <= 1).all(), 'invalid prediction table')
    # Replay owns the additional unlabelled trace. It is never forwarded to aggregation.
    counts = dict(zip(KEYS, hard.sum(axis=1).tolist(), strict=True))
    _check(counts == diag['counts'] and all(type(v) is int for v in diag['counts'].values()),
           'hard count mismatch')
    by_key = dict(zip(KEYS, scores, strict=True))
    for group in SHARED:
        _check(all(by_key[k].tobytes() == by_key[group[0]].tobytes() for k in group[1:]),
               'changed continuous track')
    predictions = dict(zip(KEYS, hard, strict=True))
    rows = {}
    for key in KEYS:
        wins2 = _pair_wins2(positive, by_key[key])
        _check(wins2 == _midrank_wins2(positive, by_key[key]), 'AUC algorithms disagree')
        pred = predictions[key]
        rows[key] = dict(k=counts[key], wins2=wins2, tp=int(pred[positive].sum()),
                         correct=int((pred == y).sum()),
                         changed={a: int((pred != predictions[a]).sum()) for a in ANCHORS})
    _shared(rows)
    return dict(s=s, t=t, seed=seed, n=n, positive=int(positive.sum()), rows=rows,
                diagnostics=_diagnostics(diag, counts, n))


def _mean(values):
    values = list(values)
    return sum(values, Q(0)) / len(values)


def _average(records):
    records = list(records)
    return {m: _mean(r[m] for r in records) for m in records[0]}


def _rates(row, rows, n, p):
    k, tp, correct, wins2 = (row[f] for f in ('k', 'tp', 'correct', 'wins2'))
    den = 2 * p * (n - p)
    tn = n - p - k + tp
    _check(all(type(v) is int for v in (k, tp, correct, wins2))
           and 0 <= tp <= p and 0 <= tn <= n - p and correct == tp + tn
           and 0 <= wins2 <= den, 'impossible score counts')
    recall, specificity = Q(tp, p), Q(tn, n - p)
    minority = (recall if p < n - p else specificity if p > n - p else (recall + specificity) / 2)
    bias = Q(k - p, n)
    # Compute before averaging so opposite signed errors cannot cancel.
    ceiling = 1 - abs(bias)
    values = dict(accuracy=Q(correct, n), roc_auc=Q(wins2, den), mae=abs(bias), bias=bias,
                  k=k, rate=Q(k, n), prevalence=Q(p, n), ceiling=ceiling,
                  gap=ceiling - Q(correct, n), recall=recall, specificity=specificity,
                  minority_recall=minority, all_negative=int(k == 0), all_positive=int(k == n),
                  low=int(20 * k <= n), high=int(20 * k >= 19 * n))
    for a in ANCHORS:
        delta = correct - rows[a]['correct']
        changed = row['changed'][a]
        _check(type(changed) is int and abs(delta) <= changed <= n and (changed + delta) % 2 == 0,
               'impossible change counts')
        # A changed binary prediction either corrects an error or introduces one.
        values[f'changed_vs_{a}'] = changed
        values[f'fixed_vs_{a}'] = (changed + delta) // 2
        values[f'broken_vs_{a}'] = (changed - delta) // 2
        values[f'net_vs_{a}'] = delta
    return values


def _aggregate(results):
    _check(set(results) == set(BENCHMARKS), 'incomplete benchmark roster')
    seeds, directions, diagnostics = {}, {}, {}
    for b in BENCHMARKS:
        cells = results[b]
        _check([(c['s'], c['t'], c['seed']) for c in cells] == CELLS, 'unpaired transfers')
        sizes = {}
        for i, d in enumerate(DIRECTIONS):
            data = {k: [] for k in KEYS}
            diag = []
            for cell in cells[i * 5:i * 5 + 5]:
                n, p, t, rows = (cell[f] for f in ('n', 'positive', 't', 'rows'))
                _check(type(n) is int and type(p) is int and 0 < p < n
                       and sizes.setdefault(t, (n, p)) == (n, p)
                       and set(rows) == set(KEYS), 'changed target or incomplete score roster')
                _shared(rows)
                counts = {k: rows[k]['k'] for k in KEYS}
                m = _diagnostics(cell['diagnostics'], counts, n)
                diag.append(dict(**m, unchanged=m['moved'] == 0,
                                 exact_radius=m['at_radius'] and not m['saturated']))
                for k in KEYS:
                    data[k].append(_rates(rows[k], rows, n, p))
            seeds[b, d] = data
            diagnostics[b, d] = dict(n=n, positive=p, **_average(diag))
            directions[b, d] = {k: _average(data[k]) for k in KEYS}
    return seeds, directions, diagnostics


def _means(directions, names):
    return {k: _average(directions[b, d][k] for b in names for d in DIRECTIONS) for k in KEYS}


def _ranking(means, group):
    def criteria(k):
        return tuple(-means[group][k][m] for m in RANKING[group])

    ordered = sorted(GRID, key=lambda k: (*criteria(k), k))
    return ordered, [k for k in ordered if criteria(k) == criteria(ordered[0])]


def decide(means):
    """For complete verified runs only. Every gate uses P, never a selected ID."""
    tu, ogb = means['TU108'], means['OGB24']
    h1 = dict(accuracy=tu[P]['accuracy'] > tu['B']['accuracy'],
              mae=tu[P]['mae'] < tu['B']['mae'],
              ogb_margin=ogb[P]['roc_auc'] - ogb['B']['roc_auc'] >= -Q(1, 1000))
    h2 = dict(r_order=tu['R_K']['accuracy'] > tu['R']['accuracy'],
              main_order=tu[P]['accuracy'] > tu['P_RK']['accuracy'],
              mae=tu[P]['mae'] < tu['R']['mae'])
    h3 = {}
    for group in ('TU108', 'OGB24'):
        g = means[group]
        rank = g[P]['roc_auc'] > g['R']['roc_auc']
        vs_fixed = {k: g[P]['roc_auc'] > g[k]['roc_auc'] for k in ('NONE', 'HALF', 'FULL')}
        prop = all(vs_fixed.values())
        h3[group] = dict(ranking=rank, fixed=vs_fixed, propagation=prop, supported=rank and prop)
    ties = {g: _ranking(means, g)[1] for g in RANKING}
    return dict(valid=True, primary=P, comparator='B', H1=all(h1.values()), H1_checks=h1,
                H2=all(h2.values()), H2_checks=h2, H3=h3,
                status='SUPPORTED' if all(h1.values()) else 'NOT_SUPPORTED',
                ogb_strict_gain=ogb[P]['roc_auc'] > ogb['B']['roc_auc'],
                winners={g: ids[0] for g, ids in ties.items()}, ties=ties)


# Left minus right. The three interactions are differences of matched differences.
PAIRED = ([(P, k) for k in (*KEYS[18:], *GRID) if k != P]
          + [('R', 'B'), ('FLOOR', 'B'), ('TIE', 'B'), ('R', 'TIE'), ('R', 'FLOOR'),
             ('R_K', 'R'), ('P_RK', 'R'), ('B_K', 'B'), ('P_BK', 'B'),
             ('NONE', 'NONE_A0'), ('NONE', 'NONE_A1'), ('NONE', 'NONE_PHI'),
             ('G09', 'SOFT'), ('G09', 'AUX'), ('G09', 'SIZE')])
CONTRASTS = {f'{left}−{right}': (left, right) for left, right in PAIRED}
CONTRASTS.update({'R−FLOOR−TIE+B': ('R', 'FLOOR', 'TIE', 'B'),
                  'G08−R_K−P_RK+R': (P, 'R_K', 'P_RK', 'R'),
                  'G08−B_K−P_BK+B': (P, 'B_K', 'P_BK', 'B')})


def _diff(values):
    a, b, *other = values
    return a - b if not other else a - b - other[0] + other[1]


def _paired(seeds, directions, names):
    """Paired seed differences across directions and direction W/T/L across seeds."""
    subset = tuple(product(names, DIRECTIONS))
    output = {}
    for metric in MEASURES:
        by_seed = {k: [_mean(seeds[i][k][j][metric] for i in subset) for j in SEEDS] for k in KEYS}
        for label, terms in CONTRASTS.items():
            shifts = [_diff([directions[i][k][metric] for k in terms]) for i in subset]
            delta = _mean(shifts)
            vec = [_diff([by_seed[k][j] for k in terms]) for j in SEEDS]
            _check(_mean(vec) == delta, 'seed/direction imbalance')
            sd = sqrt(sum((v - delta) ** 2 for v in vec) / (len(SEEDS) - 1))
            better = [-x for x in shifts] if metric == 'mae' else shifts
            output.setdefault(label, {})[metric] = dict(
                delta=delta, by_seed=vec, sample_sd=sd, wins=sum(x > 0 for x in better),
                ties=shifts.count(0), losses=sum(x < 0 for x in better))
    return output


def _omit(splits, names):
    # Each retained split has exactly twelve directions. Omit both shifts together.
    out = {}
    for dataset in sorted({b.split('_')[0] for b in names}):
        keep = [b for b in names if b.split('_')[0] != dataset]
        if keep:
            out[dataset] = {label: {m: _mean(_diff([splits[b][k][m] for k in terms])
                                            for b in keep) for m in MEASURES}
                            for label, terms in CONTRASTS.items()}
    return out


def _marginal(means):
    out = {}
    for name, axis in AXES.items():
        for value in axis:
            keys = [k for k in GRID if GRID[k][name] == value]
            out[f'{name}={value}'] = {g: {m: _mean(means[g][k][m] for k in keys)
                                           for m in MEASURES} for g in RANKING}
    return out


def _serial(x):
    """Retain exact fractions for audit, including results with sub-display differences."""
    if isinstance(x, Q):
        return str(x)
    if isinstance(x, dict):
        return {k: _serial(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_serial(v) for v in x]
    return x


def _csv(records):
    stream = StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=tuple(records[0]), lineterminator='\n')
    writer.writeheader()
    for record in records:
        writer.writerow({k: format(float(v), '.15g') if isinstance(v, (float, Q)) else v
                         for k, v in record.items()})
    return stream.getvalue()


def _exports(means, splits, directions, diagnostics):
    """Rates as fractions of one. Integer units for counts, averaged within directions."""
    grid_rows, detail = [], []
    orders = {g: _ranking(means, g)[0] for g in RANKING}
    for k in KEYS:
        base = dict(id=k, eligible=int(k in GRID), primary=int(k == P),
                    **{a: GRID.get(k, {}).get(a, '') for a in AXES})
        row = dict(base)
        for g, order in orders.items():
            row[f'{g}_rank'] = order.index(k) + 1 if k in GRID else ''
        for g, table in {**means, **splits}.items():
            for m, v in table[k].items():
                if g in GROUPS or m in MEASURES:
                    row[f'{g}_{m}'] = v
        grid_rows.append(row)
        for b, d in product(BENCHMARKS, DIRECTIONS):
            data, diag = directions[b, d], diagnostics[b, d]
            record = dict(**base, benchmark=b, direction=d, seeds=5, n=diag['n'],
                          positive=diag['positive'], **data[k])
            for anchor in ANCHORS:
                for m in MEASURES:
                    record[f'delta_{m}_vs_{anchor}'] = data[k][m] - data[anchor][m]
            for field, value in diag.items():
                if field not in ('n', 'positive'):
                    record[f'G08_{field}'] = value if k == P else ''
            detail.append(record)
    return _csv(grid_rows), _csv(detail)


# R1 background only. Decimal tenths of one percentage point, transcribed from
# SFGDA-v7/configs/run.json, usbd_kdd and usbd_published. Never used in decide().
KDD = {b: tuple(Q(x, 1000) for x in line) for b, line in zip(BENCHMARKS[:4], (
    (751, 720, 651), (732, 719, 642), (621, 580, 676), (634, 577, 694)), strict=True)}
ARXIV = {b: tuple(Q(x, 1000) for x in line) for b, line in zip(BENCHMARKS[6:], (
    (684, 680, 619, 656, 644, 631, 657, 682, 621, 622, 679, 637),
    (677, 611, 623, 680, 641, 621, 632, 683, 617, 657, 609, 656),
    (526, 668, 728, 821, 801, 865, 808, 625, 837, 637, 809, 808),
    (646, 651, 652, 665, 648, 702, 636, 671, 693, 656, 654, 659),
    (647, 645, 643, 655, 657, 692, 627, 678, 704, 621, 659, 676)), strict=True)}


def _pct(v):
    hundredths = round(abs(v) * 10000)
    return ('-' if v < 0 else '') + f'{hundredths // 100}.{hundredths % 100:02d}'


def _pp(v):
    return ('+' if v >= 0 else '') + _pct(v)


def _strict(v, ref):
    return f'**{_pct(v)}**' if v > ref else _pct(v)


def _name(b):
    dataset, shift = b.split('_')
    return f'{dataset} {shift.title()}'


def _table(lines, headers, rows):
    lines.extend(['', '| ' + ' | '.join(headers) + ' |', '|---|' + '---:|' * (len(headers) - 1)])
    for row in rows:
        _check(len(row) == len(headers), 'report table width')
        lines.append('| ' + ' | '.join(map(str, row)) + ' |')
    lines.append('')


def _kdd(lines, directions, best):
    lines.extend(["## 与 USBD（KDD '26 原文 0→{1,2,3}）逐方向对比（Accuracy %）", '',
                  '原文 Tables 2、4、5 允许交付带标签合成图基和目标端训练。本轮交付冻结主包和辅助头，'
                  '整批无标签目标图上不反传。原文成绩仅作跨协议背景，沿用全表配置。'
                  '括号内为百分点差，粗体和胜数均按未舍入值严格高于原文判断，平局不计。'])
    configs = ((f'{P} 默认', P), ('B 同轮对照', 'B'), (f'{best} TU108 事后', best))
    rows = []
    for i, d in enumerate(DIRECTIONS[:3]):
        rows.append([f'USBD 原文 {d}', *(_pct(ref[i]) for ref in KDD.values()), '—', '—', '—'])
        for role, k in configs:
            cells = []
            for b, ref in KDD.items():
                v = directions[b, d][k]['accuracy']
                cells.append(f'{_strict(v, ref[i])} ({_pp(v - ref[i])})')
            rows.append([f'{role} {d}', *cells, '—', '—', '—'])
    paper = _mean(_mean(ref) for ref in KDD.values())
    rows.append(['USBD 原文三方向', *(_pct(_mean(r)) for r in KDD.values()), _pct(paper), '—', '—'])
    for role, k in configs:
        cells, means, wins = [], [], 0
        for b, ref in KDD.items():
            values = [directions[b, d][k]['accuracy'] for d in DIRECTIONS[:3]]
            n = sum(a > b0 for a, b0 in zip(values, ref, strict=True))
            v, anchor = _mean(values), _mean(ref)
            cells.append(f'{_strict(v, anchor)} ({_pp(v - anchor)}, {n}/3)')
            means.append(v)
            wins += n
        overall = _mean(means)
        rows.append([f'{role} 三方向', *cells, _pct(overall), _pp(overall - paper), f'{wins}/12'])
    _table(lines, ['配置 / 方向', *map(_name, KDD), '12 格均值', '相对 USBD（pp）', '胜出格数'], rows)


def _tables(lines, directions, splits, best):
    lines.extend(['## 十二方向结果', '',
                  '主表均按同一配置覆盖全部划分。前九列为 Accuracy，ogbg-molhiv 两列为 ROC-AUC。'
                  '尚无同划分 USBD 复现，其均值、点差、胜数均为 —。DD 无 Edge 划分。'])
    for role, key in [('预注册默认', P), ('TU108 统一最优（事后）', best)]:
        lines.append(f'### {role} {key}')
        for names, metric in ((BENCHMARKS[:6], 'accuracy'), (BENCHMARKS[6:9], 'accuracy'),
                              (BENCHMARKS[9:], 'roc_auc')):
            rows = [[d, *(_pct(directions[b, d][key][metric]) for b in names)] for d in DIRECTIONS]
            rows.append([f'v7.1 统一最优 {best}', *(_pct(splits[b][best][metric]) for b in names)])
            rows.append([f'v7.1 默认 {P}', *(_pct(splits[b][P][metric]) for b in names)])
            for label in ('USBD（同划分）', '相对 USBD（pp）', '胜出方向（x/12）'):
                rows.append([label, *['—'] * len(names)])
            _table(lines, ['方向', *map(_name, names)], rows)
    _kdd(lines, directions, best)
    lines.extend(['## USBD arXiv 十二方向背景', '',
                  '仅引用 v7 已登记的原文表 12、11、10、18、17，分别对应下列五行。'
                  '前三行为 Accuracy，后两行为 ROC-AUC。该表与 KDD 三方向及同划分实测各自统计。'])
    rows = []
    for b, ref in ARXIV.items():
        metric = 'roc_auc' if b in GROUPS['OGB24'] else 'accuracy'
        row = [_name(b), _pct(_mean(ref))]
        for k in (P, best):
            values = [directions[b, d][k][metric] for d in DIRECTIONS]
            wins = sum(v > x for v, x in zip(values, ref, strict=True))
            row.extend([_strict(_mean(values), _mean(ref)), _pp(_mean(values) - _mean(ref)), f'{wins}/12'])
        rows.append(row)
    _table(lines, ['划分', 'USBD 原文', f'默认 {P}', 'Δ pp', '胜数', f'事后 {best}', 'Δ pp', '胜数'], rows)


def _gates(lines, means, decision):
    def yes(ok):
        return '支持' if ok else '未支持'

    tu, ogb = means['TU108'], means['OGB24']

    def delta(data, a, b, m):
        return _pp(data[a][m] - data[b][m])

    lines.extend([
        '## 预注册检验', '',
        f"**H1 {yes(decision['H1'])}**。G08 相对 B 的 TU108 Accuracy "
        f"{delta(tu, P, 'B', 'accuracy')} pp，判正率 MAE {delta(tu, P, 'B', 'mae')} pp。"
        f"OGB24 AUC {delta(ogb, P, 'B', 'roc_auc')} pp，"
        f"严格提高{'是' if decision['ogb_strict_gain'] else '否'}。"
        '依次要求 >0、<0、≥−0.10 pp。最后一项为工程容差。', '',
        f"**H2 {yes(decision['H2'])}**。TU108 同排序换数量的 Accuracy 差为 "
        f"R_K−R {delta(tu, 'R_K', 'R', 'accuracy')} pp、"
        f"G08−P_RK {delta(tu, P, 'P_RK', 'accuracy')} pp。"
        f"G08−R 的 MAE 差为 {delta(tu, P, 'R', 'mae')} pp。依次要求 >0、>0、<0。", '',
        'H3 仅比较连续 AUC。排序需严格超过 R，传播需严格超过三个固定门，组内两项均通过才支持。'])
    rows = []
    for g, item in decision['H3'].items():
        rows.append([g, *(delta(means[g], P, k, 'roc_auc') for k in ('R', 'NONE', 'HALF', 'FULL')),
                     yes(item['ranking']), yes(item['propagation']), yes(item['supported'])])
    _table(lines, ['范围', 'G08−R', 'G08−NONE', 'G08−HALF', 'G08−FULL', '排序', '传播', 'H3'], rows)


def _search(lines, means, decision, marginal):
    lines.extend(['## 预注册与事后视图（%）', '',
                  'G08 固定 (a,m,c)=(0.5,0.25,0.35)。仅 G01–G18 参与事后选优。'
                  'TU108 与原 72 项各按本组 Accuracy、AUC 降序，OGB24 仅按连续 AUC 降序，'
                  '同分均取最小 ID。TU108 为首要探索视图。每行配置固定覆盖全部划分。'
                  '相同 a、m 下 c 只影响硬判，OGB 并列无法说明 c 优劣。', '',
                  '原 72 项包括 Mutagenicity、NCI1、PROTEINS 的 Node 和 Edge，分子 48 项为前两者。'
                  'TU108 再含 FRANKENSTEIN 两列及 DD Node，OGB24 为 ogbg-molhiv 两列。'])
    winners = decision['winners']
    roles = [('默认', P), ('原始对照', 'B'), ('稳健对照', 'R')]
    roles += [(f'{g} 事后', k) for g, k in winners.items()]
    metrics = [('TU108', 'accuracy'), ('TU108', 'roc_auc'), ('TU108', 'mae'),
               ('legacy72', 'accuracy'), ('legacy72', 'roc_auc'), ('MN48', 'accuracy'),
               ('PROTEINS24', 'accuracy'), ('OGB24', 'roc_auc')]
    cols = ['TU108 Acc', 'TU108 AUC', 'TU108 MAE', '原 72 Acc', '原 72 AUC',
            '分子 48 Acc', 'PROTEINS 24 Acc', 'OGB24 AUC']
    rows = []
    for role, k in roles:
        params = ', '.join(map(str, GRID[k].values())) if k in GRID else '—'
        rows.append([role, k, params, *(_pct(means[g][k][m]) for g, m in metrics)])
    _table(lines, ['视图', 'ID', 'a, m, c', *cols], rows)
    lines.append('同分首位（应用 ID 规则前）为 ' +
                 '，'.join(f"{g} {'、'.join(ids)}" for g, ids in decision['ties'].items()) + '。')
    lines.extend(['', '### 全部 39 项', '',
                  'B 和 TIE 用原始输入，FLOOR 和 R 替换低方差列。B 和 FLOOR 用精确余弦，'
                  'TIE 和 R 用稳定余弦。B 为本轮 CUDA 重算，父轮 V7-0374 仅作另行核验的历史背景。'])
    _table(lines, ['ID', *cols], [[k, *(_pct(means[g][k][m]) for g, m in metrics)] for k in KEYS])
    lines.append('### 均衡网格边际均值（其余两个轴等权，排除 21 个诊断）')
    _table(lines, ['轴', 'TU108 Acc', 'TU108 AUC', 'TU108 MAE', '原 72 Acc', 'OGB24 AUC'],
           [[a, *(_pct(values[g][m]) for g, m in (*metrics[:4], metrics[-1]))]
            for a, values in marginal.items()])


def _mechanisms(lines, means, paired, omit, groups_diag):
    lines.extend(['## 机制与配对差（pp）', '',
                  'R−B 用 FLOOR、TIE 分离输入与邻域，G08−R、G08−B 分别交叉替换排序和数量。'
                  '四格交互为同时改变两项的效果减去两项各自的效果。G09 与 SOFT、AUX、SIZE 均不限幅。'
                  '缩放仅比较 NONE 与 NONE_A0、NONE_A1、NONE_PHI，固定 m=0.25、t=0 和主数量。'
                  'PHI 改变整个流程。传播对照只检验固定门，不能排除残差量纲和平均强度的影响。'])
    _table(lines, ['配对差', 'TU108 Acc', 'TU108 AUC', 'TU108 MAE', '原 72 Acc', 'OGB24 AUC'],
           [[label, *(_pp(paired[g][label][m]['delta']) for g, m in
                       (('TU108', 'accuracy'), ('TU108', 'roc_auc'), ('TU108', 'mae'),
                        ('legacy72', 'accuracy'), ('OGB24', 'roc_auc')))] for label in CONTRASTS])
    lines.extend(['### G08−B 的五种子差与样本标准差', '',
                  '逐种子等权平均方向，标准差分母为 4。胜平负按五种子方向均值，MAE 越小越好。'
                  '模型、目标样本与部分划分重复使用，种子差及留一数据集仅作描述。'])
    rows = []
    for g in GROUPS:
        for m, r in paired[g]['G08−B'].items():
            if g == 'OGB24' and m != 'roc_auc':
                continue
            rows.append([f'{g} {m}', *map(_pp, r['by_seed']), _pp(r['delta']), _pct(r['sample_sd']),
                         f"{r['wins']}/{r['ties']}/{r['losses']}"])
    _table(lines, ['分组', '0', '1', '2', '3', '4', '均差', '样本 SD', '胜/平/负'], rows)
    lines.append('### 留一数据集（同时移除所属划分，不重选配置）')
    _table(lines, ['原分组', '移除', 'G08−B Acc', 'G08−B AUC', 'G08−B MAE', 'G08−R Acc', 'R_K−R Acc'],
           [[g, name, *(_pp(table['G08−B'][m]) for m in MEASURES),
             _pp(table['G08−R']['accuracy']), _pp(table['R_K−R']['accuracy'])]
            for g, drops in omit.items() for name, table in drops.items()])
    lines.extend(['### 数量退化（%）', '',
                  '全负、全正与极端率按任务计，极端率含全负或全正。少数类按目标真实样本数定义，'
                  '同数取两类召回均值。偏差为判正率减真实正例率，MAE 先逐任务取绝对值。'])
    _table(lines, ['分组 / ID', '判正率', '偏差', 'MAE', '少数召回', '全负', '全正', '≤5%', '≥95%'],
           [[f'{g} {k}', *(_pct(means[g][k][m]) for m in ('rate', 'bias', 'mae', 'minority_recall',
                                                          'all_negative', 'all_positive', 'low', 'high'))]
            for g in GROUPS for k in ANCHORS])
    lines.extend(['### 主点调整与传播', '',
                  '除 RMS 外均为百分比。恰达上限与实际截短分开统计。不动包含同侧取整为零。'
                  '辅助分数边界率含恰等于 0.01、0.99 的情况。门四分位数为逐任务统计后平均。'])
    _table(lines, ['分组', 'q', 'u', 'v', '同侧', '不动', '同侧取整零', '恰达上限', '截短', '辅助分数边界'],
           [[g, *(_pct(r[m]) for m in ('q', 'u', 'v', 'same_side', 'unchanged', 'round_zero',
                                        'exact_radius', 'saturated', 'clip_rate'))] for g, r in groups_diag.items()])
    _table(lines, ['分组', 'U RMS', 'V RMS', '残差同向', '门均值', '门零', '门一', 'Q25', 'Q50', 'Q75'],
           [[g, f"{float(r['u_rms']):.5f}", f"{float(r['v_rms']):.5f}",
             *(_pct(r[m]) for m in ('uv_agree', 'gate_mean', 'gate_zero', 'gate_one',
                                     'gate_q25', 'gate_q50', 'gate_q75'))] for g, r in groups_diag.items()])


def _focus(lines, directions, diag):
    lines.extend(['## 六个预注册方向', '',
                  '五种子均值。固定判正数 K 时 Accuracy 上限为 1−|K/N−π|，排序损失为上限减实际准确率。'
                  '这是评分后诊断，部署时不可见。改变、纠错、新错和净增均相对 B，单位为每次任务的平均图数。'
                  'ogbg-molhiv 仅以连续 AUC 作主评价。'])
    rows = []
    for b, d in FOCUS:
        r = diag[b, d]
        rows.append([f'{_name(b)} {d}', r['n'], r['positive'],
                     *(_pct(r[m]) for m in ('q', 'u', 'v', 'saturated', 'gate_mean'))])
    _table(lines, ['方向', '图数', '真实正数', 'q', 'u', 'v', '截短率', '门均值'], rows)
    for b, d in FOCUS:
        lines.append(f'### {_name(b)} {d}')
        rows = []
        for k in ('B', 'R', 'R_K', 'P_RK', P, 'G09', 'NONE', 'HALF', 'FULL',
                  'NONE_A0', 'NONE_A1', 'NONE_PHI'):
            r = directions[b, d][k]
            rows.append([k, f"{float(r['k']):.1f}",
                         *(_pct(r[m]) for m in ('rate', 'ceiling', 'accuracy', 'gap', 'roc_auc',
                                                 'minority_recall')),
                         *(f'{float(r[m]):.1f}' for m in ('changed_vs_B', 'fixed_vs_B',
                                                          'broken_vs_B', 'net_vs_B'))])
        _table(lines, ['ID', 'K', '判正率', '上限', 'Acc', '排序损失', 'AUC', '少数召回',
                       '改变', '纠错', '新错', '净增'], rows)


def finish(results, run_id):
    """Called by the verifier only after both fresh reports agree byte for byte."""
    seeds, directions, diag = _aggregate(results)
    means = {g: _means(directions, names) for g, names in GROUPS.items()}
    splits = {b: _means(directions, [b]) for b in BENCHMARKS}
    decision = decide(means)
    paired = {g: _paired(seeds, directions, names) for g, names in GROUPS.items()}
    omitted = {g: _omit(splits, names) for g, names in GROUPS.items()}
    marginal = _marginal(means)
    diagnostics = {g: _average(diag[i] for i in product(names, DIRECTIONS))
                   for g, names in GROUPS.items()}
    analysis = dict(run_id=run_id, decision=decision, keys=KEYS, exact_rates='numerator/denominator',
                    group_means=means, split_means=splits, paired=paired, leave_one_out=omitted,
                    marginal=marginal, diagnostics=diagnostics,
                    focus={f'{b} {d}': dict(diag=diag[b, d], scores=directions[b, d]) for b, d in FOCUS})
    lines = ['# SFGDA-v7.1 评分汇总', '',
             f'运行 {run_id}。全量开发探索，六个数据集均参与过开发，无独立确认。'
             '11 个划分各 12 方向，配对种子 0–4，660 次迁移，各 39 个条件，共 25,740 条评测。'
             '先平均方向内的五种子，再等权平均方向。准确率和 AUC 均用整数计数，'
             '连续 AUC 由正负配对和中秩两法核对，同分半胜。检验与排名使用未舍入分数。', '',
             '复用 220 份父主包，父轮曾拟合 220 个基础模型和 35,200 个残差模型。'
             '本轮登记新增 880 个岭头、220 个尺寸头。签批、封存、复算及实际资源以运行收据为准。', '']
    _gates(lines, means, decision)
    _search(lines, means, decision, marginal)
    _tables(lines, directions, splits, decision['winners']['TU108'])
    _mechanisms(lines, means, paired, omitted, diagnostics)
    _focus(lines, directions, diag)
    lines.extend(['## 附表', '',
                  '[GRID.csv](GRID.csv) 含各 ID、排名、分组及划分成绩。'
                  '[DIRECTIONS.csv](DIRECTIONS.csv) 为 39 × 132 条五种子方向均值。'
                  '两表比例字段为 0–1 单位，差值为原比例差，计数为图数。G08 专有诊断仅在主点行填写。'
                  'analysis.json 另存全部配对对照、五种子差与样本标准差、方向胜平负及留一结果。', ''])
    grid, detail = _exports(means, splits, directions, diag)
    return _serial(analysis), '\n'.join(lines), grid, detail
