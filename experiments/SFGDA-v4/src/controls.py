"""Single-source simulations, control fits and label-free decisions for R1."""
from dataclasses import dataclass
import math

import numpy as np
from scipy import optimize
from scipy.special import expit

from . import base_specrff as base
from . import sfgda_v4_cut as cut

DEFAULT, FROZEN, SINGLE = 'V4_default', 'ctrl_frozen_f', 'ctrl_single_g'
STABLE, GROUPED = 'ctrl_fixed_k0_stable', 'ctrl_fixed_k0_grouped'
CONFIRM = (DEFAULT, FROZEN, SINGLE, STABLE, GROUPED, 'ctrl_oof_threshold', 'ctrl_platt',
           'ctrl_isotonic', 'ctrl_pointwise_lr', 'ctrl_nograph')
DEV = CONFIRM + base.THETA_KEYS[1:]
RADII = {'sens_alpha_0.10': .10, 'sens_alpha_0.40': .40}
RIDGES = {'sens_ridge_0.001': .001, 'sens_ridge_0.1': .1}


def variants(phase):
    return {1: DEV, 2: CONFIRM}[phase]


def folds(graphs, seed, phase=1):
    ids = np.array([g.gid for g in graphs])
    if len(ids) < 5:
        return
    nodes = [g.num_nodes for g in graphs]
    edges = [base.canonicalize(g).shape[1] // 2 for g in graphs]
    yield from cut.source_folds(ids, nodes, edges, seed)
    if phase == 1:
        canonical = np.argsort(ids)
        for offset in (4202, 4203):
            rng = np.random.Generator(np.random.PCG64(seed*10007+offset))
            for j, hold in enumerate(np.array_split(rng.permutation(canonical), 5)):
                mask = np.isin(canonical, hold)
                yield f'random_{offset}', j, canonical[~mask], canonical[mask]


def permute(W, seed):
    """Permute both endpoints within consecutive weighted-degree strata."""
    rng = np.random.Generator(np.random.PCG64(seed*10007+7701))
    order = np.argsort(np.asarray(W.sum(axis=1)).ravel(), kind='stable')
    p = np.arange(len(order))
    for start in range(0, len(order), 16):
        block = order[start:start+16]
        p[block] = rng.permutation(block)
    return W[p][:, p]


def point_features(f, g, W):
    W, inv, _, _, phi, a, _ = cut._prepare(f, g, W)
    u = np.column_stack((np.maximum(a, 0.), np.maximum(-a, 0.)))
    evidence = (W @ u)*inv[:, None]
    if len(a) > 1:
        evidence -= (inv > 0)[:, None]*(u.sum(0)-u)/(len(a)-1)
    return np.column_stack((phi, evidence))


def prefix(values, c):
    sums = np.concatenate((np.zeros((1, *values.shape[1:])), np.cumsum(values[c.order], axis=0)))
    return (sums[c.cuts]-sums[c.base])/len(c.order)


def internal_curve(c, points):
    h = prefix(points[:, -2:], c)
    shrinking = c.cuts < c.base
    h[shrinking] = -h[shrinking, ::-1]
    return cut.Curve(c.order, c.cuts, c.base, np.column_stack((c.x[:, :8], h)), c.offset)


def curves(f, g, W, seed, phase):
    c = cut.curve(f, g, W)
    points = point_features(f, g, W)
    result = {DEFAULT: c}
    if phase == 1:
        result.update(ctrl_with_internal=internal_curve(c, points),
                      ctrl_perm_graph=cut.curve(f, g, permute(W, seed)))
        result.update({key: cut.curve(f, g, W, a) for key, a in RADII.items()})
    return result, points


@dataclass(frozen=True)
class Episode:
    family: str
    f: np.ndarray
    g: np.ndarray
    curves: dict
    points: np.ndarray
    y: np.ndarray

    def pair(self, name=DEFAULT):
        c = self.curves[name]
        return c, prefix(2.*self.y-1., c)


def simulate(graphs, y, seed, kind, phase, split):
    """Do not index holdout labels until all label-free curves are fixed."""
    family, j, support, hold = split
    log = dict(family=family, fold=j, support=len(support), hold=len(hold))
    labels = y[support]
    if np.unique(labels).size < 2:
        return None, dict(**log, skipped='single_class_support')
    model, fit = base.base_fit([graphs[i] for i in support], labels, seed, kind)
    target = [graphs[i] for i in hold]
    f, g, W, ids, diag = base.base_forward(model, target)
    cut.require(np.array_equal(ids, [x.gid for x in target]), 'out-of-fold order')
    # Extra random splits contribute only the default curve.
    bank, points = curves(f, g, W, seed, 2 if family.startswith('random_') else phase)
    return Episode(family, f, g, bank, points, y[hold]), dict(
        **log, convergence=fit, diffusion=diag, candidates=len(bank[DEFAULT].cuts))


def _threshold_and_pava(g, y, mass):
    """Exact integer episode weights, including ties and the all-negative cut."""
    x, index = np.unique(g, return_inverse=True)
    total, yes = np.zeros((2, len(x)), dtype=np.int64)
    np.add.at(total, index, mass)
    np.add.at(yes, index, mass*y)
    # Increasing the threshold crosses whole tie blocks. Prefer zero on a tie.
    gains = np.r_[0, np.cumsum(total-2*yes)]
    thresholds = np.r_[x, np.nextafter(x[-1], np.inf)]
    options = thresholds[gains == gains.max()].tolist()
    if gains[np.searchsorted(x, 0.)] == gains.max():
        options.append(0.)
    threshold = min(options, key=lambda t: (abs(t), t))
    blocks = []
    for score, pos, size in zip(x, yes, total):
        block = (float(score), float(score), int(pos), int(size))
        while blocks and blocks[-1][2]*block[3] >= block[2]*blocks[-1][3]:
            lo, _, a, b = blocks.pop()
            block = lo, block[1], a+block[2], b+block[3]
        blocks.append(block)
    # Keep only endpoints needed for linear interpolation with constant tails.
    knots = []
    for i, (lo, hi, a, b) in enumerate(blocks):
        if i:
            knots.append((lo, a/b))
        if i+1 < len(blocks) and (not i or hi != lo):
            knots.append((hi, a/b))
    return float(threshold), np.array(knots or [(0., blocks[0][2]/blocks[0][3])])


def _bce(X, y, weights, *, platt=False):
    center = np.zeros(X.shape[1]+1)
    penalty = np.full_like(center, cut.RIDGE)
    # Ridge covers all 10+1 pointwise coefficients. This also gives a
    # finite optimum if skipped folds leave just one class in the OOF pool.
    bounds = None
    if platt:
        center[0] = 1.
        penalty[:] = 1e-4
        bounds = [(1e-6, None), (None, None)]

    def loss(w):
        z = X @ w[:-1]+w[-1]
        err = weights*(expit(z)-y)
        delta = w-center
        value = weights @ np.logaddexp(0., (1.-2.*y)*z) + penalty @ (delta**2)
        return value, np.r_[X.T @ err, err.sum()]+2.*penalty*delta

    ans = optimize.minimize(loss, center.copy(), jac=True, bounds=bounds, method='L-BFGS-B',
                            options=dict(ftol=1e-15, gtol=1e-11, maxiter=2000, maxls=60))
    if not ans.success or not np.isfinite(ans.x).all() or not np.isfinite(ans.fun):
        raise RuntimeError(f'calibration failed: {ans.message}')
    return ans.x.copy()


def calibrate(episodes):
    if not episodes:
        # Identity decisions on g when the source cannot simulate any fold.
        return dict(oof_threshold=0., platt=np.array([1., 0.]),
                    isotonic=np.array([[-1., 0.], [1., 1.]]), pointwise_lr=np.zeros(11))
    lcm = math.lcm(*(len(e.y) for e in episodes))
    mass = np.concatenate([np.full(len(e.y), lcm//len(e.y), np.int64) for e in episodes])
    weights = mass/(lcm*len(episodes))
    g, y, points = (np.concatenate([getattr(e, field) for e in episodes])
                    for field in ('g', 'y', 'points'))
    threshold, knots = _threshold_and_pava(g, y, mass)
    return dict(oof_threshold=threshold, isotonic=knots,
                platt=_bce(g[:, None], y, weights, platt=True),
                pointwise_lr=_bce(points, y, weights))


def mse_fit(pairs):
    lhs, rhs = cut.RIDGE*np.eye(cut.DIM), np.zeros(cut.DIM)
    for c, y in pairs:
        scale = 1./(len(pairs)*len(y)*cut.ALPHA**2)
        lhs += scale*(c.x.T @ c.x)
        rhs += scale*(c.x.T @ (y-c.offset))
    return np.linalg.solve(lhs, rhs)


def train(graphs, y, seed, kind, phase=1):
    graphs, y = list(graphs), np.asarray(y)
    cut.require(y.shape == (len(graphs),) and np.array_equal(np.unique(y), [0, 1]),
                'both classes required')
    y = y[np.argsort([g.gid for g in graphs])].astype(np.int64)
    graphs = base.ordered(graphs)
    episodes, logs = [], []
    for split in folds(graphs, seed, phase):
        e, log = simulate(graphs, y, seed, kind, phase, split)
        logs.append(log)
        if e is not None:
            episodes.append(e)
    main = [e for e in episodes if not e.family.startswith('random_')]
    pairs = [e.pair() for e in main]
    params = calibrate(main)
    degenerate = []

    def solve(key, data, **kw):
        if not any(len(c.cuts) > 1 for c, _ in data):
            degenerate.append(key)
            return np.zeros(cut.DIM)
        return cut.fit(data, **kw)

    theta = solve(DEFAULT, pairs)
    params['ctrl_nograph'] = solve('ctrl_nograph', pairs, graph=False)
    if phase == 1:
        params['ctrl_mse'] = mse_fit(pairs)
        random = [e.pair() for e in episodes if e.family.startswith('random')]
        params['ctrl_random_only'] = solve('ctrl_random_only', random)
        for key in ('ctrl_with_internal', 'ctrl_perm_graph', *RADII):
            params[key] = solve(key, [e.pair(key) for e in main], alpha=RADII.get(key, cut.ALPHA))
        for key, ridge in RIDGES.items():
            params[key] = solve(key, pairs, ridge=ridge)
    controls = dict(schema_version=base.CTRL_SCHEMA, **params)
    controls['sha256_manifest'] = base.manifest(controls)
    base.validate_controls(controls, phase)
    model, fit = base.base_fit(graphs, y, seed, kind, theta)
    rms = math.sqrt(float(np.mean([np.mean(e.f**2) for e in main]))) if main else None
    log = dict(folds=logs, fits=1+len(episodes), skipped=len(logs)-len(episodes),
               degenerate=degenerate, convergence=fit, oof_margin_rms=rms,
               margin_ratio=rms/fit['margin_rms'] if main and fit['margin_rms'] else None,
               isotonic_knots=len(params['isotonic']), isotonic_bytes=params['isotonic'].nbytes)
    return model, controls, log


def legal_cuts(g):
    ranked = np.sort(g)[::-1]
    return np.r_[0, np.flatnonzero(ranked[:-1] > ranked[1:])+1, len(g)]


def choose(c, gains):
    cut.require(gains.shape == c.cuts.shape and np.isfinite(gains).all(), 'invalid gain curve')
    candidates = np.flatnonzero(gains >= gains.max()-1e-12)
    idx = min(candidates, key=lambda j: (abs(c.cuts[j]-c.base), c.cuts[j]))
    return int(c.cuts[idx]), float(gains[idx])


def decisions(f, g, W, ids, theta, params, seed, phase):
    """One common ranking. Only the frozen baseline uses f as its AUC score."""
    bank, points = curves(f, g, W, seed, phase)
    c = bank[DEFAULT]
    k0 = int(np.sum(f >= 0))
    legal = legal_cuts(g)
    grouped = min(legal.tolist(), key=lambda j: (abs(j-k0), abs(j-c.base), j))
    a, b = params['platt']
    x, p = params['isotonic'].T
    fixed = {FROZEN: k0, SINGLE: c.base, STABLE: k0, GROUPED: grouped,
             'ctrl_oof_threshold': int(np.sum(g >= params['oof_threshold'])),
             'ctrl_platt': int(np.sum(a*g+b >= 0.)),
             'ctrl_isotonic': int(np.sum(np.interp(g, x, p) >= .5))}
    names = variants(phase)
    hard = np.zeros((len(names), len(g)), bool)
    scores = np.tile(g, (len(names), 1))
    sel, gains = [], []
    for i, name in enumerate(names):
        if name in fixed:
            k, gain = fixed[name], 0.
        elif name == 'ctrl_pointwise_lr':
            w = params['pointwise_lr']
            expected = np.tanh(.5*(points @ w[:-1]+w[-1]))
            k, gain = choose(c, prefix(expected, c))
        else:
            cc = bank.get(name, c)
            w = theta if name == DEFAULT else params[name]
            predicted = cc.offset+cc.x @ w
            k, gain = choose(cc, predicted)
            if name == DEFAULT:
                default_curve = predicted
        if name == FROZEN:
            scores[i], hard[i] = f, f >= 0
        else:
            hard[i, c.order[:k]] = True
        sel.append(k)
        gains.append(gain)
    arrays = dict(ids=ids, names=np.array(names), scores=scores, hard=hard,
                  k_base=np.array(c.base, np.int64), k_sel=np.array(sel, np.int64),
                  pred_gain=np.array(gains, np.float64))
    _, sizes = np.unique(g, return_counts=True)
    diag = dict(cuts=c.cuts.tolist(), gain_curve=default_curve.tolist(),
                feature_rms=np.sqrt(np.mean(c.x**2, axis=0)).tolist(),
                tie_blocks=int((sizes > 1).sum()), largest_block=int(sizes.max()),
                candidates=len(c.cuts))
    return arrays, diag


def infer(pkg, params, graphs, phase=1):
    base.validate_controls(params, phase)
    f, g, W, ids, info = base.base_forward(pkg, graphs)
    arrays, diag = decisions(f, g, W, ids, pkg['cut_theta'], params, pkg['config']['seed'], phase)
    return arrays, dict(**diag, diffusion=info)
