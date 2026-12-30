"""R1 single-graph SpecRFF and its two closed, parameter-only handoffs.

The numerical kernels are ported from SFGDA-v3.1 R3. All random streams
are local to a fit or forward. No source node arrays survive the call.
"""
import hashlib
from itertools import chain
import json
import math
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.linalg import cholesky, solve_triangular
from scipy.sparse import csr_matrix

from sfgda._arrays import checked_bytes, graph_ids

MAIN = 'specrff_main'
RANKING = ('rff_only', 10, 'cos2', 'rw', 'ray_2.0')
BANDS = ((0.15, 512), (0.50, 256), (1.50, 256))
TARGET = ((0.20, 256), (0.80, 256))
DIM, EPS, GAIN, BIAS = 128, 0.314159265, 1.5, 0.25
GRAPH_CAP, NODE_CAP = 2048, 32768


CATEGORICAL = 'categorical_vocab'
CONTINUOUS = 'continuous_zscore'
OFFICIAL = 'ascending_official_tu_label_codes_min_to_0_max_to_1_pinned_in_phase2_approval_before_open'


def class_codes(registration, official_codes=None):
    codes = registration['classes']
    if isinstance(codes, str):
        if codes != OFFICIAL or registration['dataset'] != 'FRANKENSTEIN':
            raise ValueError('unregistered polarity')
        codes = official_codes
    if (type(codes) not in (list, tuple) or len(codes) != 2
            or any(type(x) is not int for x in codes) or codes[0] == codes[1]):
        raise ValueError('two distinct predeclared integer codes required')
    return sorted(codes) if registration['classes'] == OFFICIAL else list(codes)


def ordered(graphs):
    graphs = list(graphs)
    graph_ids([g.gid for g in graphs])
    if any(g.num_nodes < 1 for g in graphs):
        raise ValueError('empty graph')
    return sorted(graphs, key=lambda g: g.gid)


def features(graph, kind):
    labels, attrs = graph.node_labels, graph.node_attributes
    x = labels if labels is not None else attrs
    if (x is None or (labels is not None and attrs is not None)
            or x.ndim != 2 or x.shape[0] != graph.num_nodes or min(x.shape) < 1
            or not np.isfinite(x).all()):
        raise ValueError('missing, mixed or nonfinite node inputs')
    if kind == CONTINUOUS and labels is None and x.dtype.kind == 'f':
        return np.asarray(x, dtype=np.float64)
    if kind == CATEGORICAL and x.dtype.kind in 'iu' and int(x.max()) < 2**63:
        return np.asarray(x, dtype=np.int64)
    raise ValueError('unregistered node modality')


def canonicalize(graph):
    """Sorted bidirected simple edges. Edge attributes have no downstream use."""
    i, j = graph.edge_index
    keep = i != j
    pairs = np.stack((i[keep], j[keep])).astype(np.int64)
    return np.unique(np.concatenate((pairs, pairs[::-1]), axis=1), axis=1)


def validate_spec(spec):
    base = {'kind', 'input_dim', 'degree_features_dim'}
    if (type(spec) is not dict or not base <= spec.keys() or type(spec['kind']) is not str
            or any(type(k) is not str for k in spec)
            or type(spec['degree_features_dim']) is not int or spec['degree_features_dim'] != 2
            or type(spec['input_dim']) is not int or spec['input_dim'] < 3):
        raise ValueError('invalid input specification')
    width = spec['input_dim'] - 2
    if spec['kind'] == CONTINUOUS:
        if (spec.keys() != base | {'raw_dim', 'mean', 'std'}
                or type(spec['raw_dim']) is not int or spec['raw_dim'] != width
                or any(type(spec[k]) is not list or len(spec[k]) != width
                       or any(type(x) is not float or not math.isfinite(x) for x in spec[k])
                       for k in ('mean', 'std')) or min(spec['std']) < 1e-6):
            raise ValueError('invalid source population statistics')
    else:
        vs = spec.get('vocab_tokens')
        if (spec['kind'] != CATEGORICAL or spec.keys() != base | {'num_columns', 'vocab_tokens'}
                or type(vs) is not list or not vs or type(spec['num_columns']) is not int
                or spec['num_columns'] != len(vs)
                or any(type(v) is not list or not v
                       or any(type(t) is not int or not -2**63 <= t < 2**63 for t in v)
                       or sorted(set(v)) != v for v in vs)
                or width != sum(len(v)+1 for v in vs)):
            raise ValueError('invalid source vocabularies')


def fit_spec(graphs, kind=CATEGORICAL):
    graphs = ordered(graphs)
    if len({g.node_labels is None for g in graphs}) != 1:
        raise ValueError('mixed input fields')
    rows = [features(g, kind) for g in graphs]
    columns = rows[0].shape[1]
    if any(r.shape[1] != columns for r in rows):
        raise ValueError('inconsistent feature widths')
    spec = dict(kind=kind, degree_features_dim=2)
    if kind == CONTINUOUS:
        # Two passes over source nodes only. Avoid a second domain-sized matrix.
        count = sum(len(x) for x in rows)
        mean = sum(x.sum(0) for x in rows) / count
        var = sum(((x - mean)**2).sum(0) for x in rows) / count
        spec.update(raw_dim=columns, input_dim=columns+2, mean=mean.tolist(),
                    std=np.maximum(np.sqrt(var), 1e-6).tolist())
    else:
        vs = [np.unique(np.concatenate([x[:, j] for x in rows])).tolist() for j in range(columns)]
        spec.update(num_columns=columns, vocab_tokens=vs, input_dim=2+sum(len(v)+1 for v in vs))
    validate_spec(spec)
    return spec


def encode_rows(rows, degree, spec):
    """Encode a bounded node tile with precomputed full-graph degrees."""
    x = np.zeros((len(rows), spec['input_dim']), dtype=np.float64)
    if rows.shape[1] != spec.get('raw_dim', spec.get('num_columns')):
        raise ValueError('feature width changed')
    if spec['kind'] == CONTINUOUS:
        x[:, :-2] = (rows - spec['mean']) / spec['std']
    else:
        offset = 0
        for col, tokens in zip(rows.T, spec['vocab_tokens'], strict=True):
            vocab = np.asarray(tokens, np.int64)
            pos = np.searchsorted(vocab, col)
            pos[vocab[np.minimum(pos, len(vocab)-1)] != col] = len(vocab)
            x[np.arange(len(col)), offset+pos] = 1.0
            offset += len(vocab)+1
    d = np.asarray(degree, np.float64)
    x[:, -2] = np.log1p(d)
    x[:, -1] = d / (1.0+d)
    if not np.isfinite(x).all():
        raise ValueError('nonfinite encoded nodes')
    return x


def encode(graph, spec):
    validate_spec(spec)
    edges = canonicalize(graph)
    degree = np.bincount(edges[0], minlength=graph.num_nodes)
    return encode_rows(features(graph, spec['kind']), degree, spec), edges


def encoder_draws(seed, width):
    rng = np.random.Generator(np.random.PCG64(seed*10007+101))
    layers = [(rng.standard_normal((d, DIM)), rng.standard_normal(DIM))
              for d in (width, DIM, DIM, DIM)]
    for _, bias in layers:
        bias *= BIAS
    return layers


def rff_draws(seed, hop, bands, median, *, target=False):
    rng = np.random.Generator(np.random.PCG64(seed*10007+(505 if target else 202)+37*hop))
    draws = []
    for eta, width in bands:
        z = rng.standard_normal((DIM, width))
        phi = rng.uniform(0.0, 2*np.pi, size=width)
        draws.append((z / max(eta*median, 1e-4), phi))
    return draws


def sample_indices(n):
    if n < 1:
        raise ValueError('empty domain')
    return np.arange(n) if n <= 512 else np.arange(512, dtype=np.int64)*(n-1)//511


def median_distance(sample):
    x = np.asarray(sample, np.float64)
    if x.ndim != 2 or not 1 <= len(x) <= 512 or not np.isfinite(x).all():
        raise ValueError('bad distance sample')
    # Explicit differences avoid subtracting nearly equal squared norms.
    dist = np.empty(len(x)*(len(x)-1)//2)
    start = 0
    for i in range(len(x)-1):
        diff = x[i+1:] - x[i]
        end = start + len(diff)
        dist[start:end] = np.einsum('ij,ij->i', diff, diff)
        start = end
    if not np.isfinite(dist).all():
        raise FloatingPointError('nonfinite pair distance')
    good = dist[dist > 1e-8]
    return max(math.sqrt(np.median(good)), 1e-4) if good.size else 1.0


def chunks(graphs, graph_cap, node_cap):
    """One oversized graph is processed alone, in multiple node and edge tiles."""
    if not 1 <= graph_cap <= GRAPH_CAP or not 1 <= node_cap <= NODE_CAP:
        raise ValueError('invalid tile caps')
    first = n = 0
    for i, g in enumerate(graphs):
        if i > first and (i-first == graph_cap or n+g.num_nodes > node_cap):
            yield first, graphs[first:i]
            first, n = i, 0
        n += g.num_nodes
    yield first, graphs[first:]


class _Chunk:
    """Sparse topology and one layer of activation tiles, in canonical graph order."""

    def __init__(self, start, graphs, spec, cap):
        self.start, self.cap = start, cap
        self.ptr = np.cumsum([0]+[g.num_nodes for g in graphs])
        self.n = int(self.ptr[-1])
        edges = np.concatenate([canonicalize(g)+self.ptr[i]
                                for i, g in enumerate(graphs)], axis=1)
        self.adj = csr_matrix((np.ones(edges.shape[1]), tuple(edges)), shape=(self.n, self.n))
        self.degree = np.diff(self.adj.indptr).astype(np.float64)
        raw = [features(g, spec['kind']) for g in graphs]
        rows = raw[0] if len(raw) == 1 else np.concatenate(raw)
        self.tiles = [encode_rows(rows[sl], self.degree[sl], spec) for sl in self.slices()]

    def slices(self):
        for i in range(0, self.n, self.cap):
            yield slice(i, min(i+self.cap, self.n))

    def neighbors(self, sl):
        if self.n <= self.cap:
            return self.adj @ self.tiles[0]
        # Giant graph. Stream CSR edges in row order and gather neighbors from
        # bounded tiles, including edges crossing the current node boundary.
        out = np.zeros((sl.stop-sl.start, self.tiles[0].shape[1]))
        ptr = self.adj.indptr
        end = int(ptr[sl.stop])
        for lo in range(int(ptr[sl.start]), end, self.cap):
            hi = min(lo+self.cap, end)
            dst = np.searchsorted(ptr[sl.start+1:sl.stop+1], np.arange(lo, hi), side='right')
            src = self.adj.indices[lo:hi]
            values = np.empty((hi-lo, out.shape[1]))
            tile_ids = src // self.cap
            for j in np.unique(tile_ids):
                mask = tile_ids == j
                values[mask] = self.tiles[j][src[mask] % self.cap]
            np.add.at(out, dst, values)
        return out

    def pool(self, block, dest):
        view = dest[self.start:self.start+len(self.ptr)-1]
        if self.n <= self.cap:
            view[:] = np.add.reduceat(block, self.ptr[:-1], axis=0)
        else:
            view[0] += block.sum(axis=0)

    def linear(self, dest):
        a, b = np.hsplit(dest, 2)
        for sl, x in zip(self.slices(), self.tiles):
            self.pool(x, a)
            self.pool((x+self.neighbors(sl))/(1+self.degree[sl, None]), b)

    def project(self, weight, hop):
        projected = []
        for sl, x in zip(self.slices(), self.tiles):
            z = (1+EPS)*x + self.neighbors(sl) if hop else x
            projected.append(z @ weight)
        self.tiles = projected

    def readout(self, draws, dest):
        scale = math.sqrt(2.0/dest.shape[1])
        start = 0
        for omega, phase in draws:
            for j in range(0, len(phase), 256):
                band = slice(j, min(j+256, len(phase)))
                width = band.stop-j
                for tile in self.tiles:
                    block = tile @ omega[:, band]
                    block += phase[band]
                    np.cos(block, out=block)
                    block *= scale
                    self.pool(block, dest[:, start:start+width])
                    del block
                start += width


def _tiles(parts):
    return (x for part in parts for x in part.tiles)


def _sample(parts, indices):
    out = np.empty((len(indices), DIM))
    offset = j = 0
    for tile in _tiles(parts):
        end = offset+len(tile)
        k = int(np.searchsorted(indices, end))
        out[j:k] = tile[indices[j:k]-offset]
        offset, j = end, k
    return out


def _domain(graphs, spec, graph_cap, node_cap, *, first_weight):
    validate_spec(spec)
    graphs = ordered(graphs)
    if len({g.node_labels is None for g in graphs}) != 1:
        raise ValueError('mixed input fields')
    sizes = np.array([g.num_nodes for g in graphs], dtype=np.int64)
    direct = np.zeros((len(graphs), 2*spec['input_dim']))
    parts = []
    for start, group in chunks(graphs, graph_cap, node_cap):
        part = _Chunk(start, group, spec, node_cap)
        part.linear(direct)
        # Release the F-wide encoding before taking the next graph chunk.
        part.project(first_weight, 0)
        parts.append(part)
    direct /= sizes[:, None]
    if not np.isfinite(direct).all():
        raise FloatingPointError('nonfinite linear means')
    return parts, sizes, direct


def _encode(graphs, spec, seed, encoder, graph_cap, node_cap):
    layers = encoder_draws(seed, spec['input_dim'])
    parts, sizes, direct = _domain(graphs, spec, graph_cap, node_cap, first_weight=layers[0][0])
    total = int(sizes.sum())
    indices = sample_indices(total)
    fitting = encoder is None
    scales, med_ds = [], []
    phi = np.zeros((len(sizes), 4096))
    blocks = []
    for k, (weight, bias) in enumerate(layers):
        if k:
            for part in parts:
                part.project(weight, k)
        if fitting:
            ss = math.fsum(float(np.einsum('ij,ij->', x, x)) for x in _tiles(parts))
            scale = max(math.sqrt(ss/(DIM*total)), 1e-6)
        else:
            scale = encoder['scales'][k]
        if not math.isfinite(scale):
            raise FloatingPointError('nonfinite RMS')
        scales.append(scale)
        for x in _tiles(parts):
            if not np.isfinite(x).all():
                raise FloatingPointError('nonfinite projection')
            x *= GAIN
            x /= scale
            x += bias
            np.tanh(x, out=x)
        del x
        median = median_distance(_sample(parts, indices))
        med_ds.append(median)
        ds = med_ds if fitting else encoder['med_ds']
        draws = rff_draws(seed, k, BANDS, ds[k])
        for part in parts:
            part.readout(draws, phi[:, k*1024:(k+1)*1024])
        if not fitting:
            draws = rff_draws(seed, k, TARGET, median, target=True)
            pooled = np.zeros((len(sizes), 512))
            for part in parts:
                part.readout(draws, pooled)
            blocks.extend([unit(pooled), unit(pooled/sizes[:, None])])
    params = dict(seed=seed, dim=DIM, eps_hop=EPS, tanh_gain=GAIN, bias_scale=BIAS, scales=scales)
    if fitting:
        params['med_ds'] = med_ds
    phi = np.hstack((phi, direct))
    if not np.isfinite(phi).all():
        raise FloatingPointError('nonfinite graph readout')
    return phi, params, blocks


def unit(v):
    x = np.asarray(v, np.float64)
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.isfinite(norm).all():
        raise FloatingPointError('nonfinite norm')
    return np.divide(x, norm, out=np.zeros_like(x), where=norm > 1e-12)


LAM = 1.0
TOL = 1e-10
MAX_UPDATES = 100


def finite(*xs):
    if not all(np.isfinite(x).all() for x in xs):
        raise FloatingPointError('nonfinite Newton quantity')


def sigma_pos(x):
    return np.exp(-np.logaddexp(0., -x))


def gradient(X, signs, w, b):
    z = X @ w + b
    u = signs*z
    r = signs*sigma_pos(u)
    gw, gb = X.T @ r + LAM*w, float(r.sum())
    finite(z, w, b, gw, gb)
    h = np.exp(-np.logaddexp(0., -z)-np.logaddexp(0., z))
    return u, r, np.sqrt(np.maximum(h, 1e-14)), gw, gb


def block_residual(B, a, dw, db, gw, gb):
    """Return g - H_mod step without forming another Gram matrix."""
    v = B @ dw + a*db
    rw = gw - (LAM*dw + B.T @ v)
    rb = gb - float(a @ v)
    finite(rw, rb)
    return rw, rb, float(max(np.max(np.abs(rw)), abs(rb)))


def _refine(B, a, gw, gb, dw, db, solve):
    """Keep the current step unless a finite correction strictly reduces its residual."""
    rw, rb, residual = block_residual(B, a, dw, db, gw, gb)
    for _ in range(2):
        if residual == 0.:
            break
        try:
            ddw, ddb = solve(rw, rb)
            cw, cb = dw+ddw, db+ddb
            finite(cw, cb)
            rw, rb, candidate = block_residual(B, a, cw, cb, gw, gb)
        except FloatingPointError:
            break
        if candidate >= residual:
            break
        dw, db, residual = cw, cb, candidate
    return dw, db


def primal(B, a, gw, gb):
    p = B.shape[1]
    H = np.zeros((p+1, p+1))
    for start in range(0, len(a), 2048):
        block = B[start:start+2048]
        H[:p, :p] += block.T @ block
    H[np.arange(p), np.arange(p)] += LAM
    H[:p, p] = H[p, :p] = B.T @ a
    H[p, p] = a @ a
    L = cholesky(H, lower=True)

    def solve(rw, rb):
        t = solve_triangular(L, np.append(rw, rb), lower=True)
        step = solve_triangular(L, t, lower=True, trans='T')
        return step[:-1], float(step[-1])

    dw, db = solve(gw, gb)
    return _refine(B, a, gw, gb, dw, db, solve)


def woodbury(B, a, r, w, gw, gb):
    M = B @ B.T
    M /= LAM
    M.flat[::len(a)+1] += 1.
    L = cholesky(M, lower=True)
    t = r/a - B @ w
    q = solve_triangular(L, a, lower=True)
    tt = solve_triangular(L, t, lower=True)
    qq = q @ q
    db = float(q @ tt / qq)
    dual = solve_triangular(L, tt - q*db, lower=True, trans='T')
    dw = w + B.T @ dual / LAM

    def correct(rw, rb):
        # The residual is a general right-hand side, independent of the current w.
        p_vec = (B @ rw) / LAM
        yv = solve_triangular(L, p_vec, lower=True)
        ddb = float((rb - q @ yv) / qq)
        d_dual = solve_triangular(L, yv + q*ddb, lower=True, trans='T')
        return (rw - B.T @ d_dual) / LAM, ddb

    return _refine(B, a, gw, gb, dw, db, correct)


def direction(X, w, r, a, gw, gb, grad_inf):
    B = a[:, None]*X
    if X.shape[1] <= X.shape[0]:
        dw, db = primal(B, a, gw, gb)
    else:
        dw, db = woodbury(B, a, r, w, gw, gb)
    slope = float(gw @ dw + gb*db)
    finite(dw, db, slope)
    _, _, residual = block_residual(B, a, dw, db, gw, gb)
    rel = residual/max(1., grad_inf)
    if slope <= 0 or rel > 1e-6:
        raise ArithmeticError(f'invalid Newton direction {slope=}, {rel=}')
    return dw, db, slope, rel


def neumaier(terms):
    value = correction = 0.
    for term in terms:
        x = float(term)
        new = value+x
        correction += (value-new)+x if abs(value) >= abs(x) else (x-new)+value
        value = new
    return value+correction


def loss_change(u, d, w, step):
    small = np.abs(d) < 0.5
    delta = np.empty_like(u)
    delta[small] = np.log1p(sigma_pos(u[small])*np.expm1(d[small]))
    large = u[~small]
    delta[~small] = np.logaddexp(0., large+d[~small])-np.logaddexp(0., large)
    penalty = LAM * np.dot(step, w+0.5*step)
    return neumaier(chain(delta, (penalty,)))


def logreg_fit(X, y):
    X = np.asarray(X, dtype=np.float64, order='C')
    y = np.asarray(y)
    if (X.ndim != 2 or min(X.shape) == 0 or y.shape != (len(X),)
            or not np.array_equal(np.unique(y), [0, 1])):
        raise ValueError('nonempty features and both source classes required')
    finite(X)
    signs = 1. - 2.*y
    w, b = np.zeros(X.shape[1]), 0.
    max_residual = 0.
    halvings = []
    with np.errstate(over='raise', invalid='raise', divide='raise', under='ignore'):
        for updates in range(MAX_UPDATES+1):
            u, r, a, gw, gb = gradient(X, signs, w, b)
            grad_inf = float(max(np.max(np.abs(gw)), abs(gb)))
            if grad_inf <= TOL:
                loss = float(np.logaddexp(0., u).sum() + 0.5*LAM*(w @ w))
                finite(loss)
                return w.copy(), float(b), dict(
                    updates=updates, grad_inf=grad_inf, max_block_residual=max_residual,
                    objective=loss, halvings=halvings,
                    branch='primal' if X.shape[1] <= len(X) else 'woodbury')
            if updates == MAX_UPDATES:
                break
            dw, db, slope, residual = direction(X, w, r, a, gw, gb, grad_inf)
            max_residual = max(max_residual, residual)
            for j in range(31):
                alpha = 2.**(-j)
                step = -alpha*dw
                d = signs*(X @ step-alpha*db)
                change = loss_change(u, d, w, step)
                if math.isfinite(change) and change <= -1e-4*alpha*slope:
                    w += step
                    b -= alpha*db
                    halvings.append(j)
                    break
            else:
                raise ArithmeticError(f'Armijo exhausted at {updates=}, {grad_inf=}')
    raise ArithmeticError(f'Newton did not converge after {updates} updates, {grad_inf=}')


def neighbors(z, gids, row_cap=2048):
    """Positive, pre-power neighbors. Resolve the entire tie at position 10."""
    ids = graph_ids(gids)
    n = len(ids)
    if (not 1 <= row_cap <= 2048 or z.ndim != 2 or z.shape[0] != n
            or z.dtype != np.float64 or not np.isfinite(z).all()):
        raise ValueError('invalid affinity inputs')
    k = min(10, n-1)
    indices = np.zeros((n, k), np.int64)
    values = np.zeros((n, k))
    if not k:
        return indices, values
    step = min(row_cap, n-1)
    for start in range(0, n, step):
        dots = z[start:start+step] @ z.T
        if not np.isfinite(dots).all():
            raise FloatingPointError('nonfinite cosine')
        for i, row in enumerate(dots, start):
            row[i] = 0.
            candidates = np.flatnonzero(row > 0)
            if len(candidates) > k:
                cutoff = np.partition(row, n-k)[n-k]
                candidates = candidates[row[candidates] >= cutoff]
            order = np.lexsort((ids[candidates], -row[candidates]))
            chosen = candidates[order[:k]]
            indices[i, :len(chosen)] = chosen
            values[i, :len(chosen)] = row[chosen]
        del row, dots
    return indices, values


def affinity(top):
    indices, values = top
    n = len(values)
    i, j = np.nonzero(values > 0)
    v = values[i, j]
    W = sparse.csr_matrix((v*v, (i, indices[i, j])), shape=(n, n))
    return ((W+W.T)*0.5).tocsr()


def energy(W, s):
    edges = W.tocoo(copy=False)
    return float(0.5*(edges.data @ ((s[edges.row]-s[edges.col])**2)))


def rayleigh(W, s, degree):
    total = degree.sum()
    if total <= 1e-12:
        return 0.
    centered = s - degree @ s / total
    den = degree @ (centered**2)
    if not np.isfinite(den):
        raise FloatingPointError('nonfinite D variance')
    if den <= 1e-18:
        return 0.
    value = energy(W, centered)/den
    if not np.isfinite(value):
        raise FloatingPointError('nonfinite Rayleigh quotient')
    return float(np.clip(value, 0., 2.))


def smooth(W, s0, *, max_iter=500):
    """Random-walk diffusion with zero rows at isolates."""
    s0 = np.asarray(s0, np.float64)
    if (s0.shape != (W.shape[0],) or not s0.size
            or W.shape[0] != W.shape[1] or not sparse.isspmatrix_csr(W)
            or not np.isfinite(s0).all() or not np.isfinite(W.data).all()
            or np.any(W.data < 0) or not 0 <= max_iter <= 500):
        raise ValueError('invalid smoothing problem')
    d = np.asarray(W.sum(axis=1)).ravel()
    active = d > 0
    rho = rayleigh(W, s0, d)
    gamma = float(np.clip(2.*rho/max(1-0.5*rho, 0.25), 0., 3.))
    if not np.isfinite(d).all() or not math.isfinite(gamma) or gamma < 0:
        raise FloatingPointError('invalid diffusion')
    info = dict(gamma=gamma, rho=rho, iterations=0, residual=0.)
    if gamma == 0 or not active.any():
        return s0.copy(), info
    factor = np.zeros_like(d)
    factor[active] = 1/d[active]

    def transfer(v):
        return factor * (W @ v)

    norm = max(1., np.abs(s0).max())
    tf = transfer(s0)
    for step in range(1, max_iter+1):
        f = (s0+gamma*tf)/(1+gamma)
        f[~active] = s0[~active]
        tf = transfer(f)
        residual = float(np.max(np.abs(f+gamma*(active*f-tf)-s0))/norm)
        if not math.isfinite(residual) or not np.isfinite(f).all():
            raise FloatingPointError('nonfinite PPR')
        if residual <= 1e-12:
            info.update(iterations=step, residual=residual)
            return f, info
    raise ArithmeticError(f'PPR residual above tolerance after {max_iter} updates')


def ascii_json(obj):
    return json.dumps(obj, ensure_ascii=True, sort_keys=True, allow_nan=False,
                      separators=(',', ':')).encode('ascii')


def parse(raw):
    def unique(items):
        d = dict(items)
        if len(d) != len(items):
            raise ValueError('duplicate JSON key')
        return d
    obj = json.loads(raw, object_pairs_hook=unique)
    ascii_json(obj)  # reject NaN, Infinity and overflowing literals
    return obj


def _keys(obj, keys):
    if type(obj) is not dict or set(obj) != set(keys) or any(type(k) is not str for k in obj):
        raise ValueError('unexpected package keys')


def _constants(data, expected):
    if type(data) is not type(expected):
        raise ValueError('wrong constant type')
    if type(expected) is dict:
        _keys(data, expected)
        for k, v in expected.items():
            _constants(data[k], v)
    elif type(expected) is list:
        for a, b in zip(data, expected, strict=True):
            _constants(a, b)
    elif data != expected:
        raise ValueError('unregistered constant')


SCHEMA = 'sfgda_v4_cut_v1'
CTRL_SCHEMA = 'sfgda_v4_ctrl_v1'
MODEL_KEYS = {'schema_version', 'model_id', 'input_spec', 'encoder_spec', 'rff_spec',
              'primal_w', 'primal_b', 'cut_theta', 'config', 'sha256_manifest'}
THETA_KEYS = ('ctrl_nograph', 'ctrl_with_internal', 'ctrl_mse', 'ctrl_random_only',
              'ctrl_perm_graph', 'sens_alpha_0.10', 'sens_alpha_0.40',
              'sens_ridge_0.001', 'sens_ridge_0.1')


def config(seed):
    return dict(version='SFGDA-v4', revision='R1', model_id=MAIN, seed=seed, dtype='float64',
                logreg_l2_reg=1.0, logreg_intercept_penalized=False, include_linear_sgc=True,
                ranking=list(RANKING), alpha=0.20, ridge=0.01, tie_tol=1e-12,
                tie_break='closest_to_k_base_then_smaller_k')


def rff_spec():
    return dict(bands=[list(b) for b in BANDS], target_bands=[list(b) for b in TARGET],
                include_linear_sgc=True)


def control_shapes(phase):
    if phase not in (1, 2):
        raise ValueError('bad phase')
    return {'platt': (2,), 'pointwise_lr': (11,), 'isotonic': (None, 2),
            **dict.fromkeys(THETA_KEYS if phase == 1 else THETA_KEYS[:1], (10,))}


def _array(a, shape):
    if (type(a) is not np.ndarray or a.dtype != np.float64 or a.dtype.metadata is not None
            or not a.flags.owndata
            or a.base is not None or not a.flags.c_contiguous or not a.size
            or a.ndim != len(shape) or any(d is not None and d != n for n, d in zip(a.shape, shape))
            or a.nbytes != a.size*8 or not np.isfinite(a).all()):
        raise ValueError('expected owned finite C-contiguous float64 parameters')


def _payload(pkg):
    """Canonical ASCII header, then sorted little-endian float64 arrays, no padding."""
    header, body = dict(pkg), []
    for key in sorted(pkg):
        value = pkg[key]
        if type(value) is np.ndarray:
            _array(value, value.shape)
            header[key] = dict(dtype='<f8', shape=list(value.shape))
            body.append(value.astype('<f8', copy=False).tobytes())
    return ascii_json(header)+b'\n'+b''.join(body)


def manifest(pkg):
    return hashlib.sha256(_payload({k: v for k, v in pkg.items() if k != 'sha256_manifest'})).hexdigest()


def validate_package(pkg):
    _keys(pkg, MODEL_KEYS)
    _constants(pkg['schema_version'], SCHEMA)
    _constants(pkg['model_id'], MAIN)
    validate_spec(pkg['input_spec'])
    cfg = pkg['config']
    if type(cfg) is not dict or type(cfg.get('seed')) is not int or cfg['seed'] not in range(5):
        raise ValueError('invalid seed')
    seed = cfg['seed']
    _constants(cfg, config(seed))
    _constants(pkg['rff_spec'], rff_spec())
    enc = pkg['encoder_spec']
    constants = dict(seed=seed, dim=DIM, eps_hop=EPS, tanh_gain=GAIN, bias_scale=BIAS)
    floors = {'scales': 1e-6, 'med_ds': 1e-4}
    _keys(enc, constants.keys() | floors.keys())
    for key, expected in constants.items():
        _constants(enc[key], expected)
    for key, floor in floors.items():
        if (type(enc[key]) is not list or len(enc[key]) != 4
                or any(type(v) is not float or not math.isfinite(v) or v < floor for v in enc[key])):
            raise ValueError('invalid encoder statistic')
    _array(pkg['primal_w'], (4096+2*pkg['input_spec']['input_dim'],))
    _array(pkg['cut_theta'], (10,))
    if type(pkg['primal_b']) is not float or not math.isfinite(pkg['primal_b']):
        raise ValueError('invalid intercept')
    _constants(pkg['sha256_manifest'], manifest(pkg))
    return pkg


def validate_controls(pkg, phase=1):
    shapes = control_shapes(phase)
    _keys(pkg, {'oof_threshold', 'schema_version', 'sha256_manifest', *shapes})
    _constants(pkg['schema_version'], CTRL_SCHEMA)
    for key, shape in shapes.items():
        _array(pkg[key], shape)
    x, p = pkg['isotonic'].T
    if (type(pkg['oof_threshold']) is not float or not math.isfinite(pkg['oof_threshold'])
            or pkg['platt'][0] < 1e-6 or np.any(pkg['ctrl_nograph'][-2:] != 0.)
            or np.any(x[1:] <= x[:-1]) or np.any(p[1:] < p[:-1]) or p[0] < 0 or p[-1] > 1
            or (len(p) == 1 and x[0] != 0.) or np.any(p[2:] == p[:-2])
            or (len(p) > 1 and (p[0] == p[1] or p[-2] == p[-1]))):
        raise ValueError('invalid calibration or ablation')
    _constants(pkg['sha256_manifest'], manifest(pkg))
    return pkg


def _save(path, pkg):
    raw = _payload(pkg)
    with Path(path).open('xb') as f:
        f.write(raw)
    return hashlib.sha256(raw).hexdigest()


def _load(path, pin, keys):
    header, sep, body = checked_bytes(path, pin).partition(b'\n')
    pkg = parse(header)
    if not sep or type(pkg) is not dict or header != ascii_json(pkg):
        raise ValueError('noncanonical package')
    offset = 0
    for key in sorted(keys):
        meta = pkg.get(key)
        _keys(meta, {'dtype', 'shape'})
        shape = meta['shape']
        if (meta['dtype'] != '<f8' or type(shape) is not list or len(shape) not in (1, 2)
                or any(type(n) is not int or n < 1 for n in shape)
                or offset+8*math.prod(shape) > len(body)):
            raise ValueError('invalid parameter frame')
        view = np.frombuffer(body, '<f8', count=math.prod(shape), offset=offset)
        pkg[key] = view.reshape(shape).astype(np.float64, order='C', copy=True)
        offset += view.nbytes
    if offset != len(body):
        raise ValueError('unexpected payload')
    return pkg


def save_package(path, pkg):
    return _save(path, validate_package(pkg))


def load_package(path, pin):
    return validate_package(_load(path, pin, ('primal_w', 'cut_theta')))


def save_controls(path, pkg, phase=1):
    return _save(path, validate_controls(pkg, phase))


def load_controls(path, pin, phase=1):
    return validate_controls(_load(path, pin, control_shapes(phase)), phase)


def base_fit(graphs, y, seed, kind=CATEGORICAL, theta=None):
    """Labels follow input order. Compute all statistics on the supplied support."""
    graphs = list(graphs)
    ids = graph_ids([g.gid for g in graphs])
    y = np.asarray(y)
    if y.shape != ids.shape:
        raise ValueError('misaligned support')
    spec = fit_spec(graphs, kind)
    X, enc, _ = _encode(graphs, spec, seed, None, GRAPH_CAP, NODE_CAP)
    w, b, diag = logreg_fit(X, y[np.argsort(ids)])
    diag['margin_rms'] = float(np.sqrt(np.mean((X @ w+b)**2)))
    pkg = dict(schema_version=SCHEMA, model_id=MAIN, input_spec=spec, encoder_spec=enc,
               rff_spec=rff_spec(), primal_w=w, primal_b=b, config=config(seed),
               cut_theta=np.zeros(10) if theta is None else theta)
    pkg['sha256_manifest'] = manifest(pkg)
    return validate_package(pkg), diag


def base_forward(pkg, graphs):
    """Frozen margins, smoothed margins and affinity, all in canonical gid order."""
    validate_package(pkg)
    graphs = ordered(graphs)
    ids = graph_ids([g.gid for g in graphs])
    X, _, blocks = _encode(graphs, pkg['input_spec'], pkg['config']['seed'],
                           pkg['encoder_spec'], GRAPH_CAP, NODE_CAP)
    f = X @ pkg['primal_w'] + pkg['primal_b']
    W = affinity(neighbors(unit(np.hstack(blocks)), ids))
    g, diag = smooth(W, f)
    return f, g, W, ids, diag
