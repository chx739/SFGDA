"""R3 exact paired means and release policy. No target-side imports of this module."""
from fractions import Fraction as Q
from itertools import permutations

from .model import DUAL, LAST, JK
from .specshift_adapt import GRID, grid_name, variants, RAW, EM, IM, TTBN

PAIRS = tuple(permutations(range(4), 2))
DEV = tuple(d+'_'+s for d in ('Mutagenicity', 'NCI1', 'PROTEINS') for s in ('node', 'edge'))
CONFIRM = ('FRANKENSTEIN_node', 'FRANKENSTEIN_edge', 'ogbg-molhiv_node', 'ogbg-molhiv_edge', 'DD_node')
SYNTHETIC = tuple(f'Synthetic{i}_{s}' for i in range(3) for s in ('node', 'edge'))
MAIN = 'V3_default'
FROZEN = 'ctrl_frozen_6unif'


def mean(values):
    values = list(values)
    return None if None in values else sum(values, Q(0))/len(values)


def average(rows):
    return {key: mean(row[key] for row in rows) for key in rows[0]}


def aggregate(cells, phase, dev_best=None):
    """Counts retain exact rational metrics through both means and all tie breaks."""
    keys = {(s, t, i) for s, t in PAIRS for i in range(5)}
    if len(cells) != len(keys) or {tuple(c['cell']) for c in cells} != keys:
        raise ValueError('missing or repeated transfer')
    kinds = ['specshift_shared', LAST, JK] + ([DUAL] if phase == 1 else [])
    expected = {k for kind in kinds for k in variants(kind, phase, dev_best)}
    by_id = {tuple(row['cell']): row for row in cells}
    if any(set(row['counts']) != expected for row in cells):
        raise ValueError('incomplete metrics')
    tables = {}
    for name in sorted(expected):
        directions = {}
        for s, t in PAIRS:
            rows = []
            for i in range(5):
                c = by_id[s, t, i]
                n, pos = c['n'], c['positive']
                correct, wins2, ties, pred = c['counts'][name]
                denom = 2*pos*(n-pos)
                rows.append(dict(accuracy=Q(correct, n), roc_auc=Q(wins2, denom) if denom else None,
                                 tie_rate=Q(ties, n), positive_rate=Q(pred, n)))
            directions[f'{s}→{t}'] = average(rows)
        tables[name] = dict(directions=directions, overall=average(list(directions.values())),
                            zero_to_123=average(list(directions.values())[:3]))
    priors = {k: mean(mean(Q(str(by_id[s, t, i]['prior_mae'][k])) for i in range(5))
                      for s, t in PAIRS) for k in cells[0]['prior_mae']}
    return dict(metrics=tables, prior_mae=priors)


def select_best(overall):
    return min(GRID, key=lambda key: (-mean(b[grid_name(key)]['accuracy'] for b in overall),
                                     -mean(b[grid_name(key)]['roc_auc'] for b in overall), key))


def predicates(overall, priors):
    if len(overall) != 6 or len(priors) != 4:
        raise ValueError('wrong benchmark count')

    def gains(other, metric='accuracy'):
        return [Q(str(b[MAIN][metric]))-Q(str(b[other][metric])) for b in overall]

    plain = gains(LAST)
    frozen = [gains(k) for k in (RAW, FROZEN)]
    return dict(
        g_beat_plain=(sum(d > 0 for d in plain) >= 5 and mean(plain) >= Q('.015')
                      and mean(gains(LAST, 'roc_auc')) >= Q('.010')),
        g_beat_frozen=all(sum(d > 0 for d in a) >= 5 and mean(a) >= Q('.008')
                          and min(a) >= Q('-.005') for a in frozen),
        g_beat_competitors=all(mean(gains(k)) > 0 for k in (EM, IM)),
        g_prior_recovery=mean(Q(str(p['pi_s']))-Q(str(p['ens6'])) for p in priors) >= Q('.030'))


def decide(results, *, phase, synthetic, joint_complete, rescored):
    if rescored is not True or joint_complete is not True:
        raise PermissionError('joint freeze and verified rescore required')
    roster = SYNTHETIC if synthetic else DEV if phase == 1 else CONFIRM
    if set(results) != set(roster):
        raise ValueError('incomplete joint results')
    rows = [{k: v['overall'] for k, v in results[name]['metrics'].items()} for name in roster]
    if any(v is None for b in rows for m in b.values() for v in m.values()):
        return dict(status='HOLD_DEV_STOP' if phase == 1 else 'HOLD_CONFIRM', reason='missing metric')
    if phase == 2:
        def gap(group, k, metric):
            return mean(rows[i][MAIN][metric]-rows[i][k][metric] for i in group)
        passed = (all(gap([0, 1, 4], k, 'accuracy') > 0 for k in (LAST, RAW))
                  and gap([2, 3], LAST, 'roc_auc') > 0 and gap([2, 3], RAW, 'roc_auc') >= 0)
        return dict(status='CONFIRMED' if passed else 'NOT_CONFIRMED')
    best = select_best(rows)
    gates = predicates(rows, [results[name]['prior_mae'] for name in roster[2:]])
    return dict(status='RELEASE_TO_PHASE2' if all(gates.values()) else 'HOLD_DEV_STOP',
                V3_DevBest=best, predicates=gates)


def hypothesis_tables(results):
    """Post-review diagnostics have no path back into the four predicates."""
    output = {}
    for name, bench in results.items():
        m = {k: row['overall'] for k, row in bench['metrics'].items()}

        def gap(other, metric='accuracy'):
            a, b = m[MAIN][metric], m[other][metric]
            return None if a is None or b is None else a-b

        output[name] = dict(
            H1=dict(auc_gain_over_plain=gap(LAST, 'roc_auc'),
                    auc_gain_over_uniform=gap(FROZEN, 'roc_auc')),
            H2=dict(prior_mae=bench['prior_mae'], auc_change=gap('ctrl_spec_only', 'roc_auc'),
                    accuracy_gain={k: gap(k) for k in (RAW, FROZEN, 'ctrl_spec_only')}),
            H3={k: gap(k) for k in (EM, IM, 'ctrl_prior_src_match', TTBN) if k in m},
            H4={k: {metric: gap(k, metric) for metric in ('accuracy', 'roc_auc')}
                for k in (DUAL, JK, LAST) if k in m})
    return output
