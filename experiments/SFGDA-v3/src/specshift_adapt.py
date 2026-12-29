"""Label-free R3 adaptation. A table of affine rules shares immutable float64 rankings."""
import itertools
from time import perf_counter

import numpy as np
from scipy.special import expit, logit

from .model import SHARED, DUAL, LAST, JK, margins, pack, recompute
from .preprocessing import encode

EPS = 1e-12
UNIFORM = np.full(6, 1/6)
MODES = ('offdiag_rowsum', 'rank1_offdiag', 'cross_scale')
RANKINGS = (('none', 0.), *itertools.product(MODES, (.5, 1.)))
PRIORS = (('none', 0.), *itertools.product(('ens6', 'sum3', 'rawprob_sum'), (.5, .75, 1.)))
THRESHOLDS = (('none', 0., 'identity'),
              *(p+(m,) for p in PRIORS for m in ('quantile', 'bayes_logit')))
GRID = tuple(r+t for r in RANKINGS for t in THRESHOLDS)
DEFAULT = ('offdiag_rowsum', 1., 'ens6', 1., 'quantile')
ALIASES = {
    'ctrl_frozen_6unif': GRID[0],
    'ctrl_spec_only': DEFAULT[:2]+THRESHOLDS[0],
    'ctrl_bbse_only': RANKINGS[0]+DEFAULT[2:],
    'ctrl_prior_src_match': DEFAULT[:2]+('none', 0., 'quantile'),
}
RAW = 'ctrl_frozen_raw_6unif'
EM = 'ctrl_mlls_em'
IM = 'ctrl_im_simplex'
TTBN = 'ctrl_ttbn_plain'


def grid_name(key):
    return 'grid/' + '/'.join(map(str, key))


def variants(kind, phase=1, dev_best=None):
    if kind == LAST:
        return (LAST, TTBN) if phase == 1 else (LAST,)
    if kind == JK:
        return (JK,)
    if phase == 1 and kind == DUAL:
        return (DUAL, DUAL+'/'+RAW)
    if kind != SHARED:
        raise ValueError('model outside roster')
    if phase == 1:
        return (*map(grid_name, GRID), 'V3_default', *ALIASES, RAW, EM, IM)
    if phase != 2 or tuple(dev_best) not in GRID:
        raise ValueError('missing locked key')
    return ('V3_default', 'V3_DevBest', 'ctrl_frozen_6unif', 'ctrl_spec_only', RAW, EM, IM)


def equalize(m):
    rms = np.sqrt(np.mean(m*m, axis=0))
    return np.divide(m, rms, out=np.zeros_like(m), where=rms > EPS)


def covariance(m):
    p = expit(m)
    centered = p - p.mean(0)
    cov = centered.T @ centered / len(p)
    np.fill_diagonal(cov, 0.)
    return cov


def eigenspace_start(a):
    vals, vecs = np.linalg.eigh(np.maximum(a, 0.))
    top = vals[-1]
    if top > EPS:
        v = vecs[:, vals >= top-1e-12*max(1., top)]
        u = np.maximum(v @ (v.T @ np.ones(6)), 0.)
        norm = np.linalg.norm(u)
        if norm > EPS:
            return np.clip(np.sqrt(top)*u/norm, 0., .5)
    return np.full(6, .25)


def rank1_offdiag(a):
    """a has zero diagonal. Use strict improvement to retain the first tied start."""
    starts = (np.minimum(.5, np.sqrt(np.maximum(a.sum(1), 0.))),
              eigenspace_start(a), np.full(6, .25))
    neighbors = [[j for j in range(6) if j != i] for i in range(6)]
    matrix = a.tolist()
    best = np.inf
    for start in starts:
        v = start.tolist()
        for _ in range(200):
            for i, js in enumerate(neighbors):
                denom = sum(v[j]*v[j] for j in js)
                if denom > EPS:
                    numer = sum(matrix[i][j]*v[j] for j in js)
                    v[i] = min(.5, max(0., numer/denom))
        error = a-np.outer(v, v)
        np.fill_diagonal(error, 0.)
        cost = np.sum(error**2)
        if cost < best:
            best, winner = cost, np.array(v)
    return winner


def consensus(cov, mode):
    a = np.array(cov, dtype=np.float64, copy=True)
    np.fill_diagonal(a, 0.)
    rows = np.maximum(a.sum(1), 0.)
    if mode == 'rank1_offdiag':
        c = rank1_offdiag(a)
        if c.sum() <= EPS:
            mode, c = 'offdiag_rowsum', rows
    elif mode == 'offdiag_rowsum':
        c = rows
    elif mode == 'cross_scale':
        c = np.maximum(np.r_[a[:3, 3:].sum(1), a[3:, :3].sum(1)], 0.)
    else:
        raise ValueError('unknown covariance mode')
    if c.sum() <= EPS:
        return UNIFORM.copy(), 'uniform'
    return c/c.sum(), mode


def fixed_probabilities(m, d, source):
    width = {'ens6': 6, 'sum3': 3}[source]
    scaled = m[:, :width] / np.maximum(d['oof_head_rms_6'][:width], EPS)
    beta, b, _, _ = d[source+'_4scalars']
    return expit(beta*scaled.mean(1) + b)


def soft_bbse(p, d, source):
    if source == 'rawprob_sum':
        return float(np.clip(p.mean(), .05, .95)), False
    _, _, mu0, mu1 = d[source+'_4scalars']
    if mu1-mu0 < .10:
        return d['pi_s'], True
    return float(np.clip((p.mean()-mu0)/(mu1-mu0), .05, .95)), False


def saerens(p, pi):
    logits = logit(np.clip(p, 1e-6, 1-1e-6))
    q = pi
    for step in range(1, 201):
        updated = float(np.clip(expit(logits + logit(q) - logit(pi)).mean(), .05, .95))
        if abs(updated-q) < 1e-7:
            return updated, step
        q = updated
    return q, step


def im_simplex(x):
    w = UNIFORM.copy()
    for _ in range(200):
        z = x @ w
        p = expit(z)
        # H'(p_i) = -z_i. A completely saturated constant has zero gradient.
        if 0 < p.mean() < 1:
            grad = x.T @ ((z-logit(p.mean()))*p*(1-p))/len(p)
            w *= np.exp(.5*(grad-grad.max()))
            w /= w.sum()
    return w


def quantile(sorted_scores, pi):
    idx = (len(sorted_scores)-1)*(1-pi)
    i = int(idx)
    frac = idx-i
    if frac == 0:
        return sorted_scores[i]
    return sorted_scores[i]+frac*(sorted_scores[i+1]-sorted_scores[i])


def affine(mode, ordered, q, d):
    if mode == 'identity':
        return 1., 0., 0.
    if mode == 'quantile':
        return 1., -quantile(ordered, q), 0.
    if mode != 'bayes_logit':
        raise ValueError('invalid calibration')
    pi = d['pi_s']
    beta, b, _, _ = d['ens6_4scalars']
    return beta, b, np.log(q*(1-pi)/(pi*(1-q)))


def decisions(ranks, index, slopes, offsets, shifts):
    # Preserve the specified left-to-right float64 Bayes formula at zero.
    final = slopes[:, None]*ranks[index] + offsets[:, None] + shifts[:, None]
    if not np.isfinite(final).all():
        raise ValueError('nonfinite calibrated score')
    return final >= 0., (final == 0.).sum(1)


def adapt(raw, kind, descriptor=None, *, phase=1, dev_best=None, ttbn=None, timings=None):
    """Store each ranking only once. Each variant references it by index for AUC."""
    names = variants(kind, phase, dev_best)
    m = np.asarray(raw, dtype=np.float64)
    if (m.ndim != 2 or not len(m) or m.shape[1] != (1 if kind in (LAST, JK) else 6)
            or not np.isfinite(m).all()):
        raise ValueError('invalid raw margin matrix')
    audit, ranks, rules = {}, {}, {}
    if kind in (LAST, JK):
        ranks[kind] = m[:, 0]
        rules[kind] = (kind, 1., 0., 0.)
        if TTBN in names:
            ranks[TTBN] = np.asarray(ttbn, np.float64).reshape(len(m))
            rules[TTBN] = (TTBN, 1., 0., 0.)
    else:
        d = descriptor
        pi = d['pi_s']
        raw_name = RAW if kind == SHARED else DUAL+'/'+RAW
        ranks[raw_name] = m.mean(1)
        rules[raw_name] = (raw_name, 1., 0., 0.)
        configs = {'V3_default' if kind == SHARED else DUAL: DEFAULT}
        if kind == SHARED:
            configs.update({k: v for k, v in ALIASES.items() if k in names})
            if phase == 1:
                configs.update({grid_name(key): key for key in GRID})
            else:
                configs['V3_DevBest'] = tuple(dev_best)
        x, cov = equalize(m), covariance(m)
        weights, fallback, ordered = {'none': UNIFORM}, {}, {}
        estimates, low_delta, probs = {'none': pi}, {}, {}
        for name, key in configs.items():
            mode, alpha, prior, lam, cal = key
            rk = key[:2]
            if mode not in weights:
                weights[mode], fallback[mode] = consensus(cov, mode)
            if rk not in ranks:
                w = (1-alpha)*UNIFORM + alpha*weights[mode]
                ranks[rk] = x @ w
                ordered[rk] = np.sort(ranks[rk])
            if prior not in estimates:
                src = 'sum3' if prior == 'rawprob_sum' else prior
                if src not in probs:
                    probs[src] = fixed_probabilities(m, d, src)
                estimates[prior], low_delta[prior] = soft_bbse(probs[src], d, prior)
            q = (1-lam)*pi+lam*estimates[prior]
            rules[name] = (rk, *affine(cal, ordered[rk], q, d))
        audit.update(pi_s=pi, priors=estimates, low_delta=low_delta, consensus=fallback,
                     weights={k: v.tolist() for k, v in weights.items()})
        if kind == SHARED:
            rk = DEFAULT[:2]
            q, steps = saerens(probs['ens6'], pi)
            rules[EM] = (rk, 1., -quantile(ordered[rk], q), 0.)
            start = perf_counter()
            w = im_simplex(x)
            if timings is not None:
                timings['im_seconds'] = perf_counter()-start
            ranks[IM] = x @ w
            rules[IM] = (IM, 1., 0., 0.)
            audit.update(em_prior=q, em_steps=steps, im_weights=w.tolist())
            if phase == 1:
                # Diagnostic only, never a candidate in the registered search.
                scaled = m/np.maximum(d['oof_head_rms_6'], EPS)
                audit['scaled_weights'] = consensus(covariance(scaled), MODES[0])[0].tolist()
    keys = list(ranks)
    scores = np.stack(list(ranks.values()))
    index = np.array([keys.index(rules[k][0]) for k in names], np.int64)
    slopes, offsets, shifts = np.array([rules[k][1:] for k in names], np.float64).T
    predicted, ties = decisions(scores, index, slopes, offsets, shifts)
    return dict(raw=m, names=np.array(names), ranks=scores, index=index, slopes=slopes,
                offsets=offsets, shifts=shifts, ties=ties, bits=np.packbits(predicted, axis=1)), audit


def infer(model, bundle, graphs, device, *, phase=1, dev_best=None):
    batch = pack([encode(g, bundle['input_spec'], device) for g in graphs])
    model = model.to(device)
    raw = margins(model, batch)
    timings, ttbn = {}, None
    if model.kind == LAST and phase == 1:
        # This worker owns exactly one task and discards its model on exit.
        start = perf_counter()
        recompute(model, batch, ttbn=True)
        ttbn = margins(model, batch)
        timings['ttbn_seconds'] = perf_counter()-start
    arrays, audit = adapt(raw, model.kind, bundle.get('calibration_descriptor'), phase=phase,
                          dev_best=dev_best, ttbn=ttbn, timings=timings)
    return arrays, audit, timings
