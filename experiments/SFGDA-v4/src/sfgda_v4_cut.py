"""SFGDA V4 decision layer. Python 3.10+, NumPy, SciPy.

Pass f (frozen margins), g (original single-graph margins), and W (symmetric
affinity in the same graph order) from the V3.1 k10c2 pipeline. Source episodes
must be generated out of fold; the caller owns the split and the base model.
No file I/O. Only fit() and source_episode() use source outcomes.
Run python sfgda_v4_cut.py for synthetic numerical checks.
"""
from dataclasses import dataclass
import numpy as np
from scipy import sparse, optimize, stats

ALPHA = 0.20
RIDGE = 0.01
DIM = 10


def require(valid, message):
    if not valid:
        raise ValueError(message)


@dataclass(frozen=True)
class Curve:
    order: np.ndarray
    cuts: np.ndarray
    base: int
    x: np.ndarray
    offset: np.ndarray



def source_folds(ids, n_nodes, n_edges, seed):
    """Return (family, fold, support_indices, heldout_indices) in graph ID order.

    n_edges counts undirected edges once, without loops. This function takes
    no labels. Check for a single-class support before fitting the base model.
    """
    ids, n_nodes, n_edges = map(np.asarray, (ids, n_nodes, n_edges))
    n = len(ids)
    require(n >= 5 and ids.shape == n_nodes.shape == n_edges.shape == (n,), "source shape")
    require(ids.dtype.kind in "iu" and len(np.unique(ids)) == n, "source IDs")
    require(np.isfinite(n_nodes).all() and np.isfinite(n_edges).all()
            and np.min(n_nodes) >= 1 and np.min(n_edges) >= 0, "graph sizes")
    canonical = np.argsort(ids, kind="stable")
    rng = np.random.Generator(np.random.PCG64(int(seed)*10007+4201))
    perm = canonical[rng.permutation(n)]
    tie = np.empty(n, dtype=int)
    tie[perm] = np.arange(n)
    family_orders = (("random", perm), ("nodes", np.lexsort((tie, n_nodes))),
                     ("mean_degree", np.lexsort((tie, 2.*n_edges/n_nodes))))
    for family, order in family_orders:
        for j, hold in enumerate(np.array_split(order, 5)):
            is_hold = np.zeros(n, dtype=bool)
            is_hold[hold] = True
            yield family, j, canonical[~is_hold[canonical]], canonical[is_hold[canonical]]


def _prepare(f, g, W):
    f, g = [np.asarray(v, dtype=np.float64) for v in (f, g)]
    require(f.ndim == 1 and f.size > 0 and g.shape == f.shape, "bad margins")
    require(np.isfinite(f).all() and np.isfinite(g).all(), "nonfinite margins")
    n = f.size
    W = sparse.csr_matrix(W, dtype=np.float64, copy=True)
    W.sum_duplicates()
    W.eliminate_zeros()
    require(W.shape == (n, n) and np.all(np.isfinite(W.data))
            and np.all(W.data >= 0) and not W.diagonal().any(), "invalid affinity")
    require((W != W.T).nnz == 0, "pass exact symmetric V3.1 W")
    degree = np.asarray(W.sum(axis=1)).ravel()
    require(np.isfinite(degree).all(), "nonfinite degrees")
    inv = np.divide(1., degree, out=np.zeros(n), where=degree > 0)
    require(np.isfinite(inv).all(), "degrees too small")
    order = np.argsort(-g, kind="stable")
    base = int(np.sum(g >= 0))
    # Midranks, descending, one-based. Ties are never broken by a label.
    drift = (stats.rankdata(-f) - stats.rankdata(-g)) / n
    x, z = np.tanh(f / 2), np.tanh(g / 2)
    pf = np.mean(f >= 0)
    phi = np.column_stack((np.ones(n), z, x, np.where(f >= 0, 1., -1.), drift,
                           np.full(n, z.mean()), np.full(n, 2*base/n-1),
                           np.full(n, pf-base/n)))
    a = np.where((f >= 0) == (g >= 0),
                 np.sign(g)*np.minimum(np.abs(x), np.abs(z)), 0.)
    return W, inv, order, base, phi, a, g


def curve(f, g, W, alpha=ALPHA):
    """Construct the entire candidate set from unlabeled values only."""
    require(0 < alpha <= 1, "bad alpha")
    W, inv, order, base, phi, a, g = _prepare(f, g, W)
    n = len(g)
    cap = int(np.floor(alpha*n))
    rows = [(base, np.zeros(DIM))]
    if n == 1 or not cap:
        return Curve(order, np.array([base]), base, np.zeros((1, DIM)), np.zeros(1))
    for direction in (1, -1):
        seq = order[base:] if direction == 1 else order[:base][::-1]
        u = np.column_stack((np.maximum(direction*a, 0.), np.maximum(-direction*a, 0.)))
        total = np.sum(u, axis=0)
        outgoing = (W @ u) * inv[:, None]
        inside = np.zeros(n, dtype=bool)
        active, raw, points = 0, np.zeros(2), np.zeros(8)
        for m, i in enumerate(seq[:cap], 1):
            left, right = W.indptr[i:i+2]
            js = W.indices[left:right]
            mask = inside[js]
            j = js[mask]
            w = W.data[left:right][mask]
            # Add row i to the band and remove both orientations of its
            # edges to the previous band. W is symmetric, T generally is not.
            raw += outgoing[i] - inv[i]*(w @ u[j]) - (w @ inv[j])*u[i]
            total -= u[i]
            active += int(inv[i] > 0)
            inside[i] = True
            points += phi[i]
            if m < len(seq) and g[seq[m]] == g[i]:
                continue
            centered = raw - (active/(n-1))*total
            rows.append((base+direction*m, np.r_[direction*points, centered]/n))
    rows.sort(key=lambda r: r[0])
    cuts = np.array([k for k, _ in rows])
    X = np.stack([r for _, r in rows])
    # Column 1 is the signed band sum of tanh(g/2) divided by n.
    return Curve(order, cuts, base, X, X[:, 1].copy())


def source_episode(f, g, W, y_source_holdout, alpha=ALPHA):
    """Call only on a labeled source holdout whose scores are out of fold."""
    c = curve(f, g, W, alpha)
    y = np.asarray(y_source_holdout)
    require(y.shape == c.order.shape and np.isin(y, (0, 1)).all(), "bad source labels")
    y = y.astype(np.float64, copy=False)
    prefix = np.r_[0., np.cumsum(2*y[c.order]-1)]
    gain = (prefix[c.cuts]-prefix[c.base])/y.size
    return c, gain


def _dual(M, lb, weights, dims):
    """Minimize .5*v'Gv - lb'v, G=M W^-1 M'. The multiplier of the
    unhalved primal objective z'Wz is nu=2*v. Certify in primal units.
    """
    B = M / np.sqrt(weights)
    # Recenter the SAME dual quadratic at the latest iterate to resolve small
    # improvements below the roundoff of the absolute objective. Increments
    # have lower bound -v. At the first solve v=0 and linear=-lb.
    v = np.zeros(len(lb))
    for _ in range(5):
        linear = B @ (B.T @ v) - lb

        def objective(delta):
            u = B.T @ delta
            return .5*(u @ u) + linear @ delta, B @ u + linear

        ans = optimize.minimize(objective, np.zeros_like(v), method="L-BFGS-B", jac=True,
                                bounds=optimize.Bounds(-v, np.inf),
                                options={"ftol": 0., "gtol": 1e-12, "maxiter": 20000,
                                         "maxls": 80, "maxcor": 40})
        v += ans.x
        if not np.isfinite(v).all() or np.any(v < 0):
            raise RuntimeError("invalid dual multipliers")
        nu = 2*v
        z = .5*(M.T @ nu)/weights
        z[dims:] = np.maximum(z[dims:], 0.)
        slack = M @ z - lb
        kkt = np.r_[np.minimum(slack, 0.), nu*slack, 2*weights*z-M.T@nu,
                    np.minimum(nu, slack)]
        if np.isfinite(z).all() and np.isfinite(kkt).all() and np.abs(kkt).max() <= 1e-8:
            return z
    raise RuntimeError("dual QP failed primal feasibility or KKT certificate")


def fit(episodes, ridge=RIDGE, alpha=ALPHA, graph=True):
    """Convex epigraph QP solved by constraint generation with SciPy SLSQP.

    episodes: list of source_episode outputs using the same alpha.
    A ten-vector is returned. graph=False sets the last two weights to zero.
    Raise on solver trouble. Do not silently reuse an incomplete fit.
    """
    require(np.isfinite(ridge) and ridge > 0 and 0 < alpha <= 1, "invalid fit constants")
    dims = DIM if graph else DIM-2
    E = len(episodes)
    require(E > 0, "no source episodes")
    design = []
    for c, y in episodes:
        require(c.x.shape == (len(c.cuts), DIM) and c.offset.shape == y.shape
                and c.offset.shape == (len(c.cuts),), "episode shape")
        require(np.max(np.abs(c.cuts-c.base)) <= int(np.floor(alpha*len(c.order))),
                "cut outside radius")
        A, b = c.x[:, :dims]/alpha, (c.offset-y)/alpha
        require(np.isfinite(A).all() and np.isfinite(b).all(), "nonfinite design")
        design.append((A, b))

    # Each t_e bounds r(k)-r(l) for every pair. A separation oracle needs
    # only the maximum and minimum residual in that episode.
    weights = np.r_[np.full(dims, ridge), np.full(E, 1./E)]
    def fg(z):
        return np.dot(z*weights, z), 2*weights*z
    z = np.zeros(dims+E)
    seen, M, lb = set(), [], []
    for step in range(256):
        added = 0
        for e, (A, b) in enumerate(design):
            residual = A @ z[:dims]+b
            i, j = np.argmax(residual), np.argmin(residual)
            span = residual[i]-residual[j]
            if not np.isfinite(span):
                raise RuntimeError("nonfinite separation residual")
            gap = span-z[dims+e]
            z[dims+e] = max(z[dims+e], span)
            if gap > 1e-8:
                key = (e, int(i), int(j))
                if key in seen:
                    raise RuntimeError("QP returned violated active constraint")
                seen.add(key)
                row = np.zeros(dims+E)
                row[:dims] = A[j]-A[i]
                row[dims+e] = 1
                M.append(row)
                lb.append(b[i]-b[j])
                added += 1
        if not added:
            result = np.zeros(DIM)
            result[:dims] = z[:dims]
            return result
        matrix, lower = np.asarray(M), np.asarray(lb)
        ans = optimize.minimize(fg, z, jac=True, method="SLSQP",
                                constraints=optimize.LinearConstraint(matrix, lower, np.inf),
                                bounds=[(None, None)]*dims + [(0., None)]*E,
                                options={"maxiter": 1000, "ftol": 1e-12})
        z = ans.x
        if (not ans.success or not np.isfinite(z).all() or z[dims:].min() < -1e-8
                or not np.all(matrix @ z >= lower-1e-8)):
            z = _dual(matrix, lower, weights, dims)
    raise RuntimeError("separation did not converge")


def predict(f, g, W, theta, alpha=ALPHA):
    """Return discrete predictions and keep g unchanged for ROC-AUC."""
    theta = np.asarray(theta, float)
    require(theta.shape == (DIM,) and np.isfinite(theta).all(), "bad weights")
    c = curve(f, g, W, alpha)
    gains = c.offset + c.x @ theta
    require(np.isfinite(gains).all(), "nonfinite gains")
    near = c.cuts[gains >= gains.max()-1e-12]
    k = min(near.tolist(), key=lambda j: (abs(j-c.base), j))
    hard = np.zeros(len(c.order), dtype=bool)
    hard[c.order[:k]] = True
    return dict(hard=hard, scores=np.asarray(g, np.float64).copy(), k=k, k1=c.base,
                predicted_gain=float(gains[c.cuts == k][0]))


def _test():
    rng = np.random.default_rng(19)
    ids = rng.permutation(53)
    splits = list(source_folds(ids, ids%9+1, ids%4, 0))
    require(len(splits) == 15, "source folds")
    for name in ("random", "nodes", "mean_degree"):
        holds = []
        for family, _, s, h in splits:
            if family == name:
                require(not set(s).intersection(h) and len(s)+len(h) == len(ids), "overlap")
                holds.extend(h)
        require(sorted(holds) == list(range(53)), "incomplete folds")
    episodes = []
    for trial in range(180):
        n = int(rng.integers(1, 65))
        f, g = rng.normal(size=(2, n))
        if trial % 3 == 0:
            g = np.round(g, 0)
        if trial % 11 == 0:
            g[:] = 0
        W = rng.random((n, n))
        W = np.triu(W*(W > .82), 1)
        W += W.T
        if trial % 7 == 0:
            W[:] = 0
        y = rng.integers(0, 2, n)
        c, gain = source_episode(f, g, W, y)
        if trial < 15:
            episodes.append((c, gain))
        require(np.array_equal(predict(f, g, W, np.zeros(DIM))["hard"], g >= 0),
                "anchor changed")
        _, inv, order, k1, phi, a, _ = _prepare(f, g, W)
        T = inv[:, None]*W
        T -= (inv > 0)[:, None]*(1-np.eye(n))/max(1, n-1)
        for i, k in enumerate(c.cuts):
            label = np.zeros(n, dtype=bool)
            label[order[:k]] = True
            band = (label != (g >= 0))
            direct = np.mean(label == y)-np.mean((g >= 0) == y)
            require(abs(gain[i]-direct) < 1e-12, "gain mismatch")
            side = np.sign(k-k1)
            u = np.column_stack((np.maximum(side*a, 0), np.maximum(-side*a, 0)))
            expected = np.r_[side*phi[band].sum(0), T[band][:, ~band].sum(0) @ u[~band]]/n
            np.testing.assert_allclose(c.x[i], expected, atol=1e-12, rtol=0)
            require(k in (0, n) or g[order[k-1]] > g[order[k]], "split tie")
    for graph in (True, False):
        theta = fit(episodes, graph=graph)
        for c, gain in episodes:
            score = c.offset+c.x@theta
            require(gain.max()-gain[score.argmax()] <= np.ptp(score-gain)+1e-10,
                    "regret inequality failed")
    print("Synthetic checks passed: prefix gains, tied scores, sparse scan, QP, regret bound.")


if __name__ == "__main__":
    _test()

