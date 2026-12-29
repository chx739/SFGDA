"""R3 equations 10–21. All computations use float64, including raw scores."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

from .preprocessing import canonicalize

MODES = {'full': 8, 'plain': 6, 'signed': 4, 'm0': 2}
GRID = np.arange(1001, dtype=np.float64)/1000
ARMS = ('inv', 'var', 'both')
SHUFFLES = tuple(range(100, 105))
EPS = .05
TOL = 1e-12


def finite(values):
    x = np.asarray(values, dtype=np.float64)
    if not x.size or not np.isfinite(x).all():
        raise ValueError("empty or nonfinite data")
    return x


def order_ids(ids, n):
    ids = np.asarray(ids)
    if (ids.shape != (n,) or ids.dtype.kind not in 'iu' or ids.min() < 0
            or len(np.unique(ids)) != n):
        raise ValueError("invalid canonical graph IDs")
    return np.argsort(ids)


def oof_splits(graphs):
    """Two independent 3-way partitions. Graph IDs break every size tie."""
    if len(graphs) < 3:
        raise ValueError("need three nonempty groups")
    ids = [g.gid for g in graphs]
    order_ids(ids, len(ids))
    for sizes in ([g.num_nodes for g in graphs], [len(canonicalize(g)[0]) for g in graphs]):
        for hold in np.array_split(np.lexsort((ids, sizes)), 3):
            yield np.setdiff1d(np.arange(len(ids)), hold), hold


def features(m, mode):
    b, v, t = (finite(m[k]) for k in ('0', 'var', 'both'))
    if mode == 'plain':
        columns = [b, v-b, t-v, abs(b), abs(v), abs(t)]
    elif mode == 'm0':
        columns = [b, abs(b)]
    else:
        i = finite(m['inv'])
        columns = [b, i-b, v-b, t-v, abs(b), abs(i), abs(v), abs(t)]
    return finite(np.column_stack(columns[:MODES[mode]]))


def fit_head(x, labels, mode):
    x, y = finite(x), np.asarray(labels)
    if (x.ndim != 2 or x.shape[1] != MODES[mode] or y.shape != (len(x),)
            or not np.array_equal(np.unique(y), [0, 1])):
        raise ValueError("invalid response matrix or missing source class")
    y = y.astype(np.int64)
    weights = .5 / np.bincount(y)[y]
    sign = 1 - 2*y

    def objective(params):
        slope = params[:-1]
        u = sign * (x @ slope + params[-1])
        cost = weights @ np.logaddexp(0., u) + .005 * (slope @ slope)
        delta = weights * sign * expit(u)
        grad = np.r_[x.T @ delta + .01*slope, delta.sum()]
        finite([cost, *grad])
        return cost, grad

    opt = minimize(objective, np.zeros(x.shape[1]+1), jac=True, method='L-BFGS-B',
                   tol=1e-10, options={'maxiter': 2000, 'maxls': 50})
    if not opt.success:
        raise RuntimeError(f"response fit failed: {opt.message}")
    finite([*opt.x, opt.fun, *opt.jac])
    return dict(feature_mode=mode, weights=opt.x[:-1].tolist(), intercept=float(opt.x[-1]))


def response(margins, head):
    x = features(margins, head['feature_mode'])
    return finite(x @ head['weights'] + head['intercept'])


@dataclass(frozen=True)
class Profile:
    mle: float
    priors: np.ndarray
    scores: np.ndarray

    @property
    def endpoint(self):
        return bool(self.priors[0] == 0 or self.priors[-1] == 1)


def profile(h, ids=None):
    h = finite(h)
    if h.ndim != 1:
        raise ValueError("require one score per graph")
    if ids is not None:
        h = h[order_ids(ids, len(h))]
    scores = np.zeros_like(GRID)
    if np.any(h):
        p = GRID[1:-1, None]
        scores[1:-1] = np.logaddexp(np.log1p(-p), np.log(p) + h).sum(axis=1)
        scores[-1] = h.sum()
    finite(scores)
    best = int(scores.argmax())
    return Profile(float(GRID[best]), GRID[scores[best] - scores <= 2.], scores)


def posterior(h, pi):
    """p(0) and p(1) are exact even at h=+/-1000."""
    h, pi = finite(h), finite(pi)
    if h.ndim != 1 or (pi < 0).any() or (pi > 1).any():
        raise ValueError("invalid posterior inputs")
    return expit(h + logit(pi)[..., None])


def midrank(margin):
    m = finite(margin)
    if m.ndim != 1:
        raise ValueError("invalid score shape")
    _, index, count = np.unique(m, return_inverse=True, return_counts=True)
    return ((count.cumsum() - .5*count) / len(m))[index]


def projections(baseline, candidate):
    b, c = finite(baseline), finite(candidate)
    if b.shape != c.shape:
        raise ValueError("misaligned arm")
    return (c >= 0).astype(float) - (b >= 0), midrank(c) - midrank(b)


def paired_gains(y, d, r):
    y = finite(y)
    return float((2*y-1) @ d / len(y)), float(y @ r / len(y)) if np.ptp(y) else 0.


def lower_bounds(p, d, r):
    n = len(d)
    p = finite(p)
    acc = (np.min((2*p-1) @ d) - 2*EPS*abs(d).sum()) / n
    pair = (np.min(p @ r) - EPS*abs(r).sum()) / n
    return float(acc), float(pair)


@dataclass(frozen=True)
class Choice:
    arm: str
    margin: np.ndarray
    bounds: dict
    reasons: dict
    profile: Profile


def choose(bounds, no_rank=False):
    # max returns the first exact tie in the registered arm order.
    eligible = [k for k in ARMS if k in bounds and bounds[k][0] > TOL
                and (no_rank or bounds[k][1] > TOL)]
    return max(eligible, key=lambda k: bounds[k][:1 if no_rank else 2], default='0')


def select(margins, h, variant='v2_full', *, ids=None, shuffle_seed=None):
    h = finite(h)
    if h.ndim != 1:
        raise ValueError("require one response per graph")
    order = order_ids(ids, len(h)) if ids is not None else np.arange(len(h))
    keys = ('0', 'var', 'both') if variant == 'ref_plain_p3' else ('0', *ARMS)
    m = {k: finite(margins[k]) for k in keys}
    if any(x.shape != h.shape for x in m.values()):
        raise ValueError("misaligned margins")
    m = {k: x[order] for k, x in m.items()}
    h = h[order]
    prof = profile(h)
    if variant == 'ctrl_p3_shuffled_h':
        if shuffle_seed not in SHUFFLES:
            raise ValueError("unregistered shuffle")
        # Hold the profile fixed bit-for-bit and permute only its graph alignment.
        h = np.random.default_rng(shuffle_seed).permutation(h)
    elif variant == 'ctrl_p3_fixed_prior':
        prof = Profile(prof.mle, np.array([.5]), prof.scores)
    elif variant not in ('v2_full', 'ref_plain_p3', 'v2_no_aux_p3', 'ctrl_jk_fixed_p3',
                         'ctrl_p3_signed_only', 'ctrl_p3_m0_only', 'ctrl_p3_direct_h',
                         'ctrl_p3_no_rank_guard', 'ctrl_p3_mle_point'):
        raise ValueError("unknown selector")
    if prof.endpoint:
        return Choice('0', m['0'][order.argsort()], {}, {k: 'endpoint' for k in keys[1:]}, prof)
    if variant == 'ctrl_p3_mle_point':
        # Narrow only after the full profile has passed the endpoint guard.
        prof = Profile(prof.mle, np.array([prof.mle]), prof.scores)
    if variant == 'ctrl_p3_direct_h':
        return Choice('direct', finite(h + logit(prof.mle))[order.argsort()], {}, {}, prof)
    no_rank = variant == 'ctrl_p3_no_rank_guard'
    p = posterior(h, prof.priors)
    bounds, reasons = {}, {}
    for k in keys[1:]:
        d, r = projections(m['0'], m[k])
        acc, pair = bounds[k] = lower_bounds(p, d, r)
        if not d.any() or (not no_rank and not r.any()):
            reasons[k] = 'zero_difference'
        elif acc <= TOL:
            reasons[k] = 'accuracy'
        elif not no_rank and pair <= TOL:
            reasons[k] = 'pair'
        else:
            reasons[k] = 'eligible'
    arm = choose(bounds, no_rank)
    return Choice(arm, m[arm][order.argsort()], bounds, reasons, prof)
