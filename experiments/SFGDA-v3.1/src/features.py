"""SpecRFF graph readouts. Per-call random streams, no persistent node cache."""
import math

import numpy as np
from scipy.sparse import csr_matrix

from . import preprocessing as prep

MAIN, NARROW, LINEAR = 'specrff_main', 'ctrl_rff_narrow', 'ctrl_lin_sgc'
MODELS = (MAIN, NARROW, LINEAR)
BANDS = {MAIN: ((0.15, 512), (0.50, 256), (1.50, 256)), NARROW: ((0.15, 1024),)}
TARGET = ((0.20, 256), (0.80, 256))
DIM, EPS, GAIN, BIAS = 128, 0.314159265, 1.5, 0.25
GRAPH_CAP, NODE_CAP = 2048, 32768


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
        edges = np.concatenate([prep.canonicalize(g)+self.ptr[i]
                                for i, g in enumerate(graphs)], axis=1)
        self.adj = csr_matrix((np.ones(edges.shape[1]), tuple(edges)), shape=(self.n, self.n))
        self.degree = np.diff(self.adj.indptr).astype(np.float64)
        raw = [prep.features(g, spec['kind']) for g in graphs]
        rows = raw[0] if len(raw) == 1 else np.concatenate(raw)
        self.tiles = [prep.encode_rows(rows[sl], self.degree[sl], spec) for sl in self.slices()]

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


def _domain(graphs, spec, graph_cap, node_cap, *, first_weight=None):
    prep.validate_spec(spec)
    graphs = prep.ordered(graphs)
    if len({g.node_labels is None for g in graphs}) != 1:
        raise ValueError('mixed input fields')
    sizes = np.array([g.num_nodes for g in graphs], dtype=np.int64)
    direct = np.zeros((len(graphs), 2*spec['input_dim']))
    parts = []
    for start, group in chunks(graphs, graph_cap, node_cap):
        part = _Chunk(start, group, spec, node_cap)
        part.linear(direct)
        if first_weight is not None:
            # Release the F-wide encoding before taking the next graph chunk.
            part.project(first_weight, 0)
            parts.append(part)
        del part
    direct /= sizes[:, None]
    if not np.isfinite(direct).all():
        raise FloatingPointError('nonfinite linear means')
    return parts, sizes, direct


def linear_features(graphs, spec, *, graph_cap=GRAPH_CAP, node_cap=NODE_CAP):
    return _domain(graphs, spec, graph_cap, node_cap)[2]


def _encode(graphs, spec, model, seed, encoder, affinity, graph_cap, node_cap):
    layers = encoder_draws(seed, spec['input_dim'])
    parts, sizes, direct = _domain(graphs, spec, graph_cap, node_cap, first_weight=layers[0][0])
    total = int(sizes.sum())
    indices = sample_indices(total)
    fitting = encoder is None
    scales, med_ds = [], []
    phi = np.zeros((len(sizes), 4096)) if model != LINEAR else None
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
        if affinity or (fitting and model != LINEAR):
            median = median_distance(_sample(parts, indices))
            med_ds.append(median)
        if model != LINEAR:
            ds = med_ds if fitting else encoder['med_ds']
            draws = rff_draws(seed, k, BANDS[model], ds[k])
            for part in parts:
                part.readout(draws, phi[:, k*1024:(k+1)*1024])
        if affinity:
            draws = rff_draws(seed, k, TARGET, median, target=True)
            pooled = np.zeros((len(sizes), 512))
            for part in parts:
                part.readout(draws, pooled)
            blocks.extend([unit(pooled), unit(pooled/sizes[:, None])])
    params = dict(seed=seed, dim=DIM, eps_hop=EPS, tanh_gain=GAIN, bias_scale=BIAS, scales=scales)
    if fitting and model != LINEAR:
        params['med_ds'] = med_ds
    if model == MAIN:
        phi = np.hstack((phi, direct))
    elif model == LINEAR:
        phi = direct
    if not np.isfinite(phi).all():
        raise FloatingPointError('nonfinite graph readout')
    return phi, params, blocks, direct


def source_features(graphs, spec, model, seed, *, graph_cap=GRAPH_CAP, node_cap=NODE_CAP):
    """Linear fits compute the same label-free RMS, without any source RFF."""
    return _encode(graphs, spec, model, seed, None, False, graph_cap, node_cap)[:2]


def unit(v):
    x = np.asarray(v, np.float64)
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.isfinite(norm).all():
        raise FloatingPointError('nonfinite norm')
    return np.divide(x, norm, out=np.zeros_like(x), where=norm > 1e-12)


def center(m):
    ref = m[0]
    return m - (ref + (m-ref).mean(axis=0))


def target_features(graphs, spec, model, encoder, modes, *, graph_cap=GRAPH_CAP, node_cap=NODE_CAP):
    phi, _, blocks, direct = _encode(graphs, spec, model, encoder['seed'], encoder, True,
                                     graph_cap, node_cap)
    embeddings = {}
    if 'rff_only' in modes:
        embeddings['rff_only'] = unit(np.hstack(blocks))
    if 'rff_plus_lin' in modes:
        blocks.extend(unit(center(m)) for m in np.hsplit(direct, 2))
        embeddings['rff_plus_lin'] = unit(np.hstack(blocks))
    return phi, embeddings
