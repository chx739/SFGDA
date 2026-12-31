"""Joint scoring after freeze. Only integer sufficient statistics leave each scoring worker."""
from fractions import Fraction as Q
import json
from math import prod
from statistics import stdev

import numpy as np

from common import canonical, check, read, save
from joint_roster import (ANCHORS, EXP, GROUPS as FAMILIES, HIST, KEYS, RAW_TRACKS, ROW, ROWS,
                          SEARCH, TRACK, TRACKS, VERSIONS)
from src import diagnostics as parent
from src import roster as inherited
from src.decisions import (AUC_SOURCE, BEFORE, BENCHMARKS, CONTROL, FEATURE_CONTROLS,
                           FROZEN, GROUPS, MAIN_GROUPS, PAIRS, PRIMARY, PROFILES, SHARED,
                           SUPERVISION, mean)
import presentation


BUDGET = dict(sources=220, transfers=660, logical_rows=3385140)
CELLS = [[s, t, seed] for s, t in PAIRS for seed in range(5)]
MEASURES = {**GROUPS, 'TU36_accuracy': (slice(6, 9), 0, 12),
            'TU36_roc_auc': (slice(6, 9), 1, 12)}
DEFAULTS = {v: ANCHORS[v.upper().replace('.', '') + '_default'] for v in VERSIONS}
V61 = read(EXP.parent/'SFGDA-v6.1/configs/plan.json', SEARCH['v61']['plan_sha256'])['keys']
check(set(V61) == set(ANCHORS) - {'V6_rank22', 'V7_default'} and len(V61) == 17,
      'incomplete V6.1 fixed comparison')
RAW = frozenset(k for k in HIST if TRACK[k] in RAW_TRACKS)
TRACK_ROW = np.array([TRACK[k] for k in HIST])
check(KEYS == (*HIST, *inherited.V7_ROWS) and inherited.KEYS[:3] == tuple(inherited.ANCHORS)
      and len(KEYS) == 5129 and len(HIST) == 4647, 'invalid joint scoring order')


def _shared():
    # Recheck all decisions that must share one continuous track, including across versions.
    first = {}
    for name in HIST:
        source = first.setdefault(TRACK[name], name)
        if source != name:
            yield ROW[name], ROW[source]
    for name, source in AUC_SOURCE.items():
        if name != source:
            yield ROW[name], ROW[source]
    yield ROW['V31-0005'], ROW['V4-0003']
    yield ROW['V31-0021'], ROW['V4-0012']


SHARED_AUC = tuple(_shared())


def wins2(rank, positive):
    """Twice the U statistic by grade counts and independently by positive midrank sum."""
    p = rank[positive]
    widths = np.bincount(rank)
    check(widths.all(), 'gaps in dense ranks')
    neg = np.bincount(rank[~positive], minlength=len(widths))
    pos = np.bincount(p, minlength=len(widths))
    wins = int(pos @ (2 * np.cumsum(neg) - neg))
    mid2 = 2 * np.cumsum(widths) - widths + 1
    check(wins == int(mid2[p].sum()) - len(p)*(len(p)+1), 'AUC midrank disagreement')
    return wins


def score_counts(y, ranks, hard, raw, v7):
    """Inputs have already passed the coordinator's pinned transport and identity checks."""
    y = np.asarray(y)
    check(y.ndim == 1 and np.array_equal(np.unique(y), [0, 1]), 'both classes required')
    n = len(y)
    check(n < 2**31 and ranks.shape == (len(TRACKS), n)
          and ranks.dtype == (np.uint16 if n < 65535 else np.uint32)
          and ranks.max() < n and hard.shape == (len(HIST), n)
          and hard.dtype == np.uint8 and hard.max() <= 1 and set(raw) == RAW
          and np.array_equal(v7['keys'], inherited.KEYS), 'invalid prediction layout')
    positive = y.astype(bool)
    auc = np.array([wins2(r, positive) for r in ranks], dtype=np.int64)
    for name, score in raw.items():
        r = ranks[TRACK[name]]
        check(score.dtype == np.float64 and score.shape == (n,) and np.isfinite(score).all(),
              'invalid raw score')
        # Dense grades were checked above. Every entry of levels is assigned.
        levels = np.empty(int(r.max())+1)
        levels[r] = score
        check(np.all(levels[1:] > levels[:-1]) and np.array_equal(levels[r], score),
              'raw and transported order disagree')
    old = [np.count_nonzero(hard == positive, axis=1).tolist(), auc[TRACK_ROW].tolist()]
    fresh = parent.score_counts(y, v7)
    for i, name in enumerate(inherited.ANCHORS):
        check(np.array_equal(hard[ROW[name]], v7['hard'][i])
              and np.allclose(raw[name], v7['scores'][i], rtol=1e-10, atol=1e-10)
              and all(old[m][ROW[name]] == fresh[m][i] for m in (0, 1)),
              'joint and parent scores disagree for ' + name)
    return [old[m] + fresh[m][3:] for m in (0, 1)]


def validate(report):
    """Validate full coverage before any ranking. Keep exact denominators for both metrics."""
    check(set(report) == set(BENCHMARKS), 'missing or extra benchmark')
    counts, denominators = [], []
    for b in BENCHMARKS:
        cells = report[b]
        check([c['cell'] for c in cells] == CELLS, 'missing, duplicate or unordered task')
        sizes = {}
        for c in cells:
            n, p = c['n'], c['positive']
            t = c['cell'][1]
            check(all(type(i) is int for i in c['cell']) and type(n) is type(p) is int
                  and 0 < p < n and sizes.setdefault(t, (n, p)) == (n, p),
                  'missing class or changed target population')
            den = (n, 2*p*(n-p))
            # Bounds all integer array sums used in directions and factorial contrasts.
            check(max(den)*len(KEYS)*5 <= np.iinfo(np.int64).max, 'unsafe integer sum')
            correct, wins = c['counts']
            for values, limit in zip((correct, wins), den, strict=True):
                check(len(values) == len(KEYS) and all(type(x) is int and 0 <= x <= limit
                                                       for x in values), 'invalid counts')
            check(all(wins[i] == wins[j] for i, j in SHARED_AUC), 'shared AUC changed')
            counts.append((correct, wins))
            denominators.append(den)
    shape = (len(BENCHMARKS), len(PAIRS), 5, 2)
    return (np.array(counts, dtype=np.int64).reshape(*shape, len(KEYS)),
            np.array(denominators, dtype=np.int64).reshape(shape))


def aggregate(panel):
    counts, den = panel
    sums = counts.sum(axis=2)
    results, splits = {}, {}
    for b, name in enumerate(BENCHMARKS):
        rows = []
        for i in range(len(PAIRS)):
            # The same target population is guaranteed within every five-seed block.
            a, u = (int(v)*5 for v in den[b, i, 0])
            rows.append([(Q(x, a), Q(y, u)) for x, y in zip(*sums[b, i].tolist(), strict=True)])
        results[name] = rows
        splits[name] = [tuple(map(mean, zip(*col))) for col in zip(*rows, strict=True)]
    metrics = {k: {} for k in KEYS}
    for g, (subset, m, limit) in MEASURES.items():
        selected = BENCHMARKS[subset]
        for i, key in enumerate(KEYS):
            if limit == len(PAIRS):
                avg = mean(splits[b][i][m] for b in selected)
            else:
                avg = mean(row[i][m] for b in selected for row in results[b][:limit])
            metrics[key][g] = avg
    return results, splits, metrics


def select(metrics):
    """Tie-break using native types, preserving e.g. the V4 radius and ridge strings."""
    ranks = {p: {} for p in PROFILES}
    winners, ties, tied_at = {}, {}, {}
    for v, family in FAMILIES.items():
        eligible = [k for k in family if ROWS[k].eligible]
        winners[v] = {}
        for profile, columns in PROFILES.items():
            order = sorted(eligible, key=lambda k: (*(-metrics[k][c] for c in columns), ROWS[k].key))
            ranks[profile].update((k, i) for i, k in enumerate(order, 1))
            winners[v][profile] = order[0]
        groups = {}
        for key in sorted(eligible, key=lambda k: ROWS[k].key):
            groups.setdefault(metrics[key]['OGB24_roc_auc'], []).append(key)
        ties[v] = groups[max(groups)]
        for group in groups.values():
            tied_at.update((k, group[0]) for k in group)
    return winners, ranks, ties, tied_at


def decide(metrics, winners, ties):
    default = metrics[PRIMARY]
    diff = {g: default[g] - metrics[CONTROL][g] for g in MAIN_GROUPS[1:]}
    h1 = all(x > 0 for x in diff.values())
    h2 = all(default['legacy72_accuracy'] > metrics[k]['legacy72_accuracy']
             for k in (CONTROL, SHARED))
    h3 = {}
    for g in MAIN_GROUPS:
        post = default[g] - metrics[CONTROL][g]
        pre = metrics[BEFORE][g] - metrics[FROZEN][g]
        h3[g] = dict(structural=all(default[g] > metrics[k][g] for k in FEATURE_CONTROLS),
                     supervision=all(default[g] > metrics[k][g] for k in SUPERVISION),
                     before=pre, after=post, propagation_interaction=post-pre)
    return dict(valid=True, status='SUPPORTED' if h1 else 'NOT_SUPPORTED',
                primary=PRIMARY, comparator=CONTROL, primary_delta=diff, H1=h1, H2=h2, H3=h3,
                winners=winners, OGB24_exact_ties=ties,
                winner_keys={k: ROWS[k].key for row in winners.values() for k in row.values()})


def factorial():
    """Balanced products only. Compare each level with the same contexts at the default level."""
    def block(v, tag):
        return [k for k in FAMILIES[v] if tag in ROWS[k].block.split('|')]

    def eligible(v):
        return [k for k in FAMILIES[v] if ROWS[k].eligible]

    graph = [PRIMARY, *(k for k in block('v7', 'graph') if ROWS[k].key[-1] == 'g_fixed_k0')]
    products = [
        ('v3.1', [k for k in eligible('v3.1') if k != ANCHORS['V31_frozen']], 108,
         {'affinity': 1, 'neighbors': 2, 'power': 3, 'propagation': slice(4, 6)}),
        ('v4', eligible('v4'), 9, {'radius': 1, 'ridge': 2}),
        ('v5.source', block('v5', 'source504'), 504,
         {'model': 0, 'q': 1, 'alpha': 2, 'lambda': 3, 'evaluation': slice(4, 11)}),
        ('v5.target', block('v5', 'target1008'), 1008,
         {'affinity': slice(4, 7), 'neighbors': 7, 'power': 8, 'propagation': 9, 'decision': 10}),
        ('v6', block('v6', 'grid2916'), 2916,
         {'projection': slice(0, 2), 'delta': 2, 'lambda': 3, 'mode': 4, 'types': 5,
          'neighbors': 6, 'ray': 7, 'decision': 8}),
        ('v7', eligible('v7'), 144,
         {'bins': 1, 'tau': 2, 'rank_cap': 3, 'lambda_R': 4, 'direction': 5, 'fit': 6}),
        ('v7.graph', graph, 9, {'neighbors': 7, 'ray': 8}),
        ('v7.output', [k for k in FAMILIES['v7'] if k not in parent.CROSS], 480,
         {'correction': slice(0, 9), 'readout': 9}),
    ]
    for title, keys, size, axes in products:
        v = title.split('.')[0] if title != 'v3.1' else title
        base = ROWS[DEFAULTS[v]].key
        coords = {k: tuple(ROWS[k].key[j] for j in axes.values()) for k in keys}
        check(len(coords) == len(set(coords.values())) == size
              and prod(len(set(a)) for a in zip(*coords.values())) == size
              and DEFAULTS[v] in keys, 'incomplete factorial ' + title)
        for field, j in axes.items():
            if field == 'correction':
                # A matched block (all 160 source models), not one quantitative axis.
                continue
            levels = {}
            for k in keys:
                levels.setdefault(ROWS[k].key[j], []).append(k)
            for level, left in levels.items():
                if level != base[j]:
                    yield title + '.' + field, level, base[j], left, levels[base[j]]


def paired(panel, metrics, plus, minus, *, divisor=1, groups=MAIN_GROUPS):
    """Contrast paired seed counts in each cell. No pooling of graphs, metrics or datasets."""
    counts, den = panel

    def total(keys):
        return np.take(counts, [ROW[k] for k in keys], axis=-1).sum(axis=-1)

    change = total(plus) - total(minus)
    output = {}
    for g in groups:
        subset, metric, limit = MEASURES[g]
        part = subset, slice(limit), slice(None), metric
        values = [Q(int(x), int(d)*divisor) for x, d in
                  zip(change[part].flat, den[part].flat, strict=True)]
        seeds = [mean(values[i::5]) for i in range(5)]
        diffs = [mean(values[i:i+5]) for i in range(0, len(values), 5)]
        delta = (sum(metrics[k][g] for k in plus) - sum(metrics[k][g] for k in minus))/divisor
        check(delta == mean(seeds) == mean(diffs), 'paired aggregates disagree')
        names = BENCHMARKS[subset]
        split = {b: mean(diffs[i*limit:(i+1)*limit]) for i, b in enumerate(names)}
        datasets = {b.rsplit('_', 1)[0] for b in names}
        omit = {d: mean(v for b, v in split.items() if b.rsplit('_', 1)[0] != d)
                for d in sorted(datasets) if len(datasets) > 1}
        output[g] = dict(delta=delta, by_seed=seeds, seed_sd=stdev(seeds),
                         wins=sum(x > 0 for x in diffs), ties=diffs.count(0),
                         losses=sum(x < 0 for x in diffs), by_split=split, omit=omit)
    return output


def comparisons(panel, metrics, winners):
    groups = (*MAIN_GROUPS, 'TU36_accuracy', 'MN48_accuracy', 'PROTEINS24_accuracy',
              'USBD12_accuracy', 'legacy72_roc_auc', 'TU108_roc_auc')
    pairs = [(PRIMARY, other) for other in parent.PAIRED]
    pairs += [(BEFORE, FROZEN), (CONTROL, FROZEN), (PRIMARY, DEFAULTS['v6']),
              (parent.CROSS[0], CONTROL), (parent.CROSS[1], CONTROL)]
    # Original V6.1 paired comparisons, retaining the preselected historical keys.
    pairs += [(ANCHORS[a], ANCHORS[b]) for a, b in (
        ('V6_default', 'V6_overlap'), ('V6_devbest', 'V6_devbest_overlap'),
        ('V6_default', 'V5_default'), ('V6_default', 'V5_release'),
        ('V6_devbest', 'V5_devbest'), ('V5_release', 'V4_fixed_k0'),
        ('V4_default', 'V31_devbest'), ('V4_fixed_k0', 'V31_devbest'),
        ('V31_default', 'V31_frozen'), ('V5_release', 'V5_release_frozen'),
        ('V6_default', 'V6_frozen'), ('V5_default', 'V5_frozen'),
        ('V5_devbest', 'V5_devbest_frozen'), ('V6_devbest', 'V6_devbest_frozen'))]
    contrasts = {a + ' − ' + b: paired(panel, metrics, [a], [b], groups=groups)
                 for a, b in dict.fromkeys(pairs)}
    contrasts['传播交互'] = paired(panel, metrics, [PRIMARY, FROZEN], [CONTROL, BEFORE])
    contrasts['排序与数量交互'] = paired(panel, metrics, [PRIMARY, CONTROL], parent.CROSS)
    for v, row in winners.items():
        for k in dict.fromkeys(row.values()):
            default = DEFAULTS[v]
            if k != default:
                contrasts[f'事后 {k} − {default}'] = paired(panel, metrics, [k], [default], groups=groups)
    sensitivity = []
    for title, level, base, left, right in factorial():
        check(len(left) == len(right), 'unequal marginal group sizes')
        values = paired(panel, metrics, left, right, divisor=len(left))
        sensitivity.append(dict(axis=title, level=level, reference=base, pairs=len(left),
                                contrasts=values))
    return contrasts, sensitivity


def finish(report, joint, out):
    """Only seal.verify calls this, after two successful fresh processes and a byte comparison."""
    check(joint['status'] == 'BLIND FREEZE' and joint['synthetic'] is False
          and tuple(joint['keys']) == KEYS and joint['counts'] == BUDGET
          and joint['fits'] + joint['skipped'] == 132*220
          and joint['parent_fits'] + joint['parent_skipped'] == 161*220
          and sum(joint['heads'].values()) == 18*220, 'invalid joint freeze')
    panel = validate(report)
    results, splits, metrics = aggregate(panel)
    winners, ranks, ties, tied_at = select(metrics)
    decision = decide(metrics, winners, ties)
    contrasts, sensitivity = comparisons(panel, metrics, winners)
    controls = [k for k in FAMILIES['v3.1'] if not ROWS[k].eligible]
    graph = [k for k in FAMILIES['v7'] if ROWS[k].block == 'graph' and ROWS[k].key[-1] == 'g_fixed_k0']
    display = tuple(dict.fromkeys((*ANCHORS.values(), *decision['winner_keys'],
                                  *parent.PAIRED, *controls, *graph)))
    summary = dict(run_id=joint['run_id'], decision=decision, defaults=DEFAULTS, v61=V61,
                   anchors=ANCHORS, metrics={k: metrics[k] for k in display},
                   contrasts=contrasts, sensitivity=sensitivity,
                   references=presentation.references(results, display),
                   units='ratios, exact fractions except sample standard deviations',
                   directions=parent.DIRECTIONS,
                   primary_direction_means={
                       b: {k: [row[ROW[k]][int(b in BENCHMARKS[9:])] for row in results[b]]
                           for k in display} for b in BENCHMARKS})
    grid = presentation.grid_csv(metrics, ranks, tied_at, splits)
    markdown = presentation.markdown(summary, joint)
    save(out/'analysis.json', summary)
    for name, data in (('GRID.csv', grid), ('report.md', markdown)):
        with (out/name).open('xb') as f:
            f.write(data.encode('utf-8'))
    return json.loads(canonical(decision))
