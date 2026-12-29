"""Independent post-freeze diagnostics. All residuals use realized labels."""
from collections import Counter
import math

import numpy as np
from scipy.special import expit

from sfgda.metrics import binary_metrics, aggregate, _auc, _ece
from .p3_gate import ARMS, finite, posterior, projections, paired_gains, select
from .source_trainer import cooperation


def metrics(y, m):
    m = finite(m)
    y = np.asarray(y)
    if not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError("undefined ROC-AUC blocks scoring")
    pred = m >= 0
    # Preserve hard decisions at margins so close to 0 that sigmoid rounds to .5.
    result = binary_metrics(y, pred.astype(float))
    prob = expit(m)
    result.update(roc_auc=_auc(y.astype(bool), m),
                  nll=float(np.logaddexp(0., np.where(y, -m, m)).mean()),
                  ece=_ece(y == pred, np.maximum(prob, 1-prob), 15))
    return result


def oracle_ceiling(y, m):
    """Best development accuracy at a single threshold, never split equal scores."""
    _, group = np.unique(finite(m), return_inverse=True)
    delta = np.bincount(group, weights=1-2*np.asarray(y))
    return float((np.sum(y) + max(0., delta.cumsum().max()))/len(y))


def prior_audit(y, profile):
    pi = float(np.mean(y))
    grid = profile.priors
    return dict(empirical=pi, mle=profile.mle, absolute_error=abs(profile.mle-pi),
                discrete=bool(np.any(grid == pi)), hull=bool(grid[0] <= pi <= grid[-1]),
                nearest=float(np.min(abs(grid-pi))), width=float(grid[-1]-grid[0]),
                low=float(grid[0]), high=float(grid[-1]), endpoint=profile.endpoint)


def residual_audit(y, m, h, profile, arm):
    """Eq. 19 analogue with y, not a certificate about conditional expectations."""
    post = posterior(h, [profile.mle, float(np.mean(y))])
    records, weights, owners = {}, [], []
    for k in ARMS:
        records[k] = {}
        for name, w in zip(('d', 'r'), projections(m['0'], m[k]), strict=True):
            norm = abs(w).sum()
            if not norm:
                records[k][name] = 'NA'
                continue
            w = w/norm
            owners.append(k)
            weights.append(w)
            row = {'n_eff': float(1/(w @ w))}
            for point, value in zip(('mle', 'empirical'), (y-post) @ w, strict=True):
                row[point] = dict(signed=float(value), absolute=float(abs(value)))
            records[k][name] = row
    selected = shared = 'NA'
    if weights and len(profile.priors) and not profile.endpoint:
        errors = abs((y-posterior(h, profile.priors)) @ np.asarray(weights).T)
        shared = float(errors.max(axis=1).min())
        if arm in owners:
            selected = float(errors[:, np.asarray(owners) == arm].max(axis=1).min())
    return dict(realized=records, epsilon_obs_selected=selected, epsilon_obs_all=shared)


def arm_audit(y, m, h, ids):
    choice = select(m, h, ids=ids)
    chosen = choice.arm
    base = metrics(y, m['0'])
    arms = {}
    for k in ARMS:
        d, r = projections(m['0'], m[k])
        acc, q = paired_gains(y, d, r)
        auc = metrics(y, m[k])['roc_auc']-base['roc_auc']
        arms[k] = dict(accuracy=acc, roc_auc=auc, Q=q, improves_both=acc > 0 and auc > 0,
                       reason=choice.reasons[k], bounds=choice.bounds.get(k))
    gain = {name: arms[chosen][name] if chosen != '0' else 0.
            for name in ('accuracy', 'roc_auc')}
    regret = {name: max(0., *(a[name] for a in arms.values())) - gain[name] for name in gain}
    return dict(arms=arms, selected=chosen, triggered=chosen != '0',
                available=any(a['improves_both'] for a in arms.values()),
                joint_nonnegative=min(gain.values()) >= 0, gain=gain, regret=regret,
                prior=prior_audit(y, choice.profile),
                residuals=residual_audit(y, m, h, choice.profile, chosen),
                inv_flip_rate=float(np.mean((m['inv'] >= 0) != (m['copy4'] >= 0))),
                inv_max_drift=float(abs(m['inv']-m['copy4']).max()),
                cooperation=cooperation(m['inv'], m['ext_only'], y))


def mean(values):
    values = list(values)
    return math.fsum(values)/len(values)


def diagnostic_summary(cells):
    rows = [c['diagnostics'] for c in cells]
    triggers = [d for d in rows if d['triggered']]
    def average(key, rows):
        return mean(d[key] for d in rows) if rows else 'NA'
    reasons = Counter(a['reason'] for d in rows for a in d['arms'].values())
    result = dict(triggers=len(triggers), trigger_rate=len(triggers)/len(rows),
                  selected=dict(Counter(d['selected'] for d in rows)),
                  arm_reasons=dict(reasons), available_cell_rate=average('available', rows),
                  available_arm_rate=mean(a['improves_both'] for d in rows for a in d['arms'].values()),
                  joint_nonnegative_rate=average('joint_nonnegative', triggers),
                  prior={k: mean(d['prior'][k] for d in rows) for k in
                         ('discrete', 'hull', 'nearest', 'width', 'endpoint', 'absolute_error')},
                  inv_flip_rate=average('inv_flip_rate', rows),
                  inv_max_drift=max(d['inv_max_drift'] for d in rows))
    for name in ('accuracy', 'roc_auc'):
        losses = [max(0., -d['gain'][name]) for d in triggers]
        result[name] = dict(mean_regret=mean(d['regret'][name] for d in rows),
                            mean_trigger_loss=mean(losses) if triggers else 'NA',
                            worst_trigger_loss=max(losses, default='NA'))
    return result


def summarize(cells, plan, variants, main):
    """The same source checkpoints contribute to several correlated directions."""
    tables, paired = {}, {}
    for key in variants:
        rows = [(c['source'], c['target'], c['seed'], c['metrics'][key]) for c in cells]
        full = aggregate(rows, directions=plan['pairs'], seeds=plan['seeds'])
        subset = [p for p in plan['pairs'] if p[0] == 0]
        tables[key] = dict(all=full, from_zero=aggregate(
            [row for row in rows if row[0] == 0], directions=subset, seeds=plan['seeds']))
        paired[key] = {}
        for metric in full['overall']:
            deltas = []
            for s, t in plan['pairs']:
                values = [100*(c['metrics'][main][metric]-c['metrics'][key][metric])
                          for c in cells if (c['source'], c['target']) == (s, t)]
                deltas.append(dict(direction=f'{s}->{t}', mean=mean(values),
                                   sd=float(np.std(values, ddof=1)) if len(values) > 1 else 'NA'))
            higher_better = metric not in ('ece', 'nll')
            worst = (min if higher_better else max)(deltas, key=lambda d: d['mean'])
            paired[key][metric] = dict(directions=deltas, mean=mean(d['mean'] for d in deltas),
                                       worst=worst, negative_transfer_fraction=mean(
                                           d['mean'] < 0 if higher_better else d['mean'] > 0
                                           for d in deltas))
    return dict(metrics=tables, main_minus_control_points=paired,
                dependence='Paired seeds and directions share source fits. Cells are correlated.',
                mechanisms=diagnostic_summary(cells), cells=cells)
