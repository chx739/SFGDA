"""Scorer-only diagnostics and post-verification reporting."""
from collections import Counter
from fractions import Fraction as Q

import numpy as np
from scipy.special import expit

from .decisions import DEV, PAIRS, MAIN, mean
from .specshift_adapt import MODES, equalize, grid_name

# USBD, KDD '26 (10.1145/3770855.3817842), Tables 2, 5 (Node) and 4 (Edge).
# Accuracy fractions for context only, separate from same-split reproductions.
USBD_PUBLISHED = {
    'Mutagenicity_node': {'0→1': .751, '0→2': .720, '0→3': .651},
    'Mutagenicity_edge': {'0→1': .732, '0→2': .719, '0→3': .642},
    'NCI1_node': {'0→1': .621, '0→2': .580, '0→3': .676},
    'NCI1_edge': {'0→1': .634, '0→2': .577, '0→3': .694},
}


def wins2(y, scores):
    """Twice the number of positive-negative wins with half credit for exact ties."""
    if not y.any() or y.all():
        return None
    levels, group = np.unique(scores, return_inverse=True)
    pos = np.bincount(group[y], minlength=len(levels))
    neg = np.bincount(group[~y], minlength=len(levels))
    return int(pos @ (2*np.cumsum(neg)-neg))


def score_counts(y, transport):
    y = np.asarray(y, bool)
    wins = [wins2(y, s) for s in transport['ranks']]
    predicted = np.unpackbits(transport['bits'], axis=1, count=len(y))
    correct = (predicted == y).sum(1)
    positive = predicted.sum(1)
    return {name: [int(correct[i]), wins[transport['index'][i]],
                   int(transport['ties'][i]), int(positive[i])]
            for i, name in enumerate(transport['names'].tolist())}


def diagnostic_cell(y, raw, audit):
    y = np.asarray(y, bool)
    p = expit(raw)
    residual = p.copy()
    for c in (False, True):
        if (y == c).any():
            residual[y == c] -= p[y == c].mean(0)
    cov = residual.T @ residual/len(y)
    np.fill_diagonal(cov, 0.)
    priors = dict(pi_s=audit['pi_s'], em=audit['em_prior'], **audit['priors'])
    priors.pop('none')
    mae = {k: abs(v-float(y.mean())) for k, v in priors.items()}
    details = dict(weights=audit['weights'][MODES[0]], conditional_residual=cov.tolist(),
                   head_delta=(p[y].mean(0)-p[~y].mean(0)).tolist() if y.any() and not y.all() else None,
                   consensus=audit['consensus'], low_delta=audit['low_delta'],
                   saturation=float(((p <= 1e-6) | (p >= 1-1e-6)).mean()))
    if 'scaled_weights' in audit:
        s = equalize(raw) @ np.array(audit['scaled_weights'])
        pairs = int(y.sum())*int((~y).sum())
        details['source_scaled_vote'] = dict(accuracy=float(((s >= 0) == y).mean()),
                                              roc_auc=wins2(y, s)/(2*pairs) if pairs else None)
    return mae, details


def fallback_counts(cells):
    counts = Counter()
    for row in cells:
        diag = row['diagnostics']
        counts.update('delta/'+k for k, flag in diag['low_delta'].items() if flag)
        counts.update(k+'/'+v for k, v in diag['consensus'].items() if k != v)
    return dict(counts)


def comparison_table(results, best, *, metric='accuracy', published=None, reproduced=None):
    """USBD inputs are fractions keyed by benchmark and 's→t'. Context uses only 0→123."""
    reproduced = reproduced or {}
    roster = DEV if set(results) == set(DEV) else tuple(sorted(results))
    if len(roster) != 6:
        raise ValueError('six development benchmarks required')
    directions = [f'{s}→{t}' for s, t in PAIRS]
    if metric == 'accuracy' and roster == DEV:
        if published is None:
            published = USBD_PUBLISHED
        published = {b: {k: v for k, v in refs.items() if k in directions[:3]}
                     for b, refs in published.items() if b in DEV[:4]}
    else:
        published = {}
    lines = []

    def row(label, values):
        lines.append('| ' + ' | '.join([label, *values]) + ' |')

    def pct(v):
        return '—' if v is None else f'{100*float(v):.2f}'

    def values(b, method):
        return [results[b]['metrics'][method]['directions'][k][metric] for k in directions]

    def compare(b, method, mode, context=False):
        keys = directions[:3] if context else directions
        ref = (published if context else reproduced).get(b, {})
        if any(k not in ref for k in keys):
            return '—'
        base = [Q(str(ref[k])) for k in keys]
        if mode == 'baseline':
            return pct(mean(base))
        scores = values(b, method)[:len(keys)]
        if None in scores:
            return '—'
        diffs = [s-r for s, r in zip(scores, base)]
        if mode == 'delta':
            return f'{100*float(mean(diffs)):+.2f}'
        return f'{sum(v > 0 for v in diffs)}/{len(keys)}'

    row('方向', [n.rsplit('_', 1)[0]+' '+n.rsplit('_', 1)[1].title() for n in roster])
    lines.append('|---|'+'---:|'*6)
    for i, key in enumerate(directions):
        cells = []
        for b in roster:
            score = values(b, MAIN)[i]
            ref = reproduced.get(b, {}).get(key)
            cells.append(f'**{pct(score)}**' if ref is not None and score is not None and score > ref
                         else pct(score))
        row(key, cells)
    winner = grid_name(best)
    row('**V3 统一最优**', [pct(mean(values(b, winner))) for b in roster])
    row('V3 默认', [pct(mean(values(b, MAIN))) for b in roster])
    for title, mode in [('USBD', 'baseline'), ('**相对 USBD**', 'delta'), ('**胜出方向**', 'wins')]:
        row(title, [compare(b, MAIN, mode) for b in roster])
    lines.extend(['', '方向、相对 USBD 和胜出方向均归属 V3 默认。V3 统一最优为开发集事后探索。', ''])
    row('附表', [n.replace('_', ' ') for n in roster])
    lines.append('|---|'+'---:|'*6)
    for k, method in [('V3 默认', MAIN), ('V3 统一最优', winner)]:
        if method == winner:
            for title, mode in [('相对 USBD', 'delta'), ('胜出方向', 'wins')]:
                row(k+' '+title, [compare(b, method, mode) for b in roster])
        row(k+' 0→{1,2,3}', [pct(mean(values(b, method)[:3])) for b in roster])
        for title, mode in [('背景点差', 'delta'), ('背景胜出方向', 'wins')]:
            row(k+' '+title, [compare(b, method, mode, True) for b in roster])
    if published:
        for key in directions:
            row('USBD 原文背景 '+key, [pct(published.get(b, {}).get(key)) for b in roster])
    row('USBD 原文背景 0→{1,2,3}', [compare(b, MAIN, 'baseline', True) for b in roster])
    return '\n'.join(lines)+'\n'
