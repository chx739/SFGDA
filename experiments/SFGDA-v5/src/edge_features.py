"""SpecRFF graph readouts. Per-call random streams, no persistent node cache."""
import math
from functools import lru_cache

import numpy as np
from scipy.sparse import csr_matrix

from . import preprocessing as prep

BANDS = ((0.15, 512), (0.50, 256), (1.50, 256))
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

    def readout(self, draws, dest, signs=None):
        sketch = np.zeros((self.n, 24)) if signs is not None else None
        scale = math.sqrt(2.0/dest.shape[1])
        for sl, tile in zip(self.slices(), self.tiles):
            # Keep each complete row for a single unscaled 1024-by-24 product.
            p = np.empty((len(tile), dest.shape[1]))
            start = 0
            for omega, phase in draws:
                for j in range(0, len(phase), 256):
                    band = slice(j, min(j+256, len(phase)))
                    width = band.stop-j
                    block = tile @ omega[:, band]
                    block += phase[band]
                    np.cos(block, out=block)
                    block *= scale
                    p[:, start:start+width] = block
                    self.pool(block, dest[:, start:start+width])
                    start += width
            if signs is not None:
                sketch[sl] = p @ signs
            del p
        return sketch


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


def unit(v):
    x = np.asarray(v, np.float64)
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.isfinite(norm).all():
        raise FloatingPointError('nonfinite norm')
    return np.divide(x, norm, out=np.zeros_like(x), where=norm > 1e-12)




def rademacher(seed, hop):
    rng = np.random.Generator(np.random.PCG64(seed*10007+909+41*hop))
    bits = rng.integers(0, 2, size=(1024, 24), dtype=np.int64)
    return (2*bits-1).astype(np.float64)


def sketch(hops, q):
    return np.hstack([u[:, :q] for u in hops]) * (1.0/(2.0*math.sqrt(q)))


@lru_cache(None)
def triangle(d):
    i, j = np.triu_indices(d)
    return i, j, np.where(i == j, 1., math.sqrt(2))


def sym(x):
    return .5*(x+x.swapaxes(-1, -2))


def svec(x):
    i, j, factor = triangle(x.shape[-1])
    return sym(x)[..., i, j]*factor


def unpack(v):
    d = (math.isqrt(1+8*v.shape[-1])-1)//2
    i, j, factor = triangle(d)
    if len(i) != v.shape[-1]:
        raise ValueError('invalid triangle')
    x = np.empty((*v.shape[:-1], d, d))
    x[..., i, j] = x[..., j, i] = v/factor
    return x


def interaction(A, z, mode):
    if mode == 'none':
        return np.zeros((0, 0))
    if mode not in ('raw_sum', 'raw_deg', 'mod_sum', 'mod_deg', 'mod_sum_diag'):
        raise ValueError('unknown edge mode')
    d = np.asarray(A.sum(axis=1)).ravel()
    mass = d.sum()
    if mass == 0:
        return np.zeros((z.shape[1], z.shape[1]))
    az = A @ z
    if mode.startswith('mod'):
        mu = z.T @ d / mass
        z, az = z-mu, az-d[:, None]*mu
    c = .5*(z.T @ az)
    if mode.endswith('deg'):
        c *= np.count_nonzero(d)/mass
    if mode.endswith('diag'):
        h = np.repeat(np.arange(4), len(c)//4)
        c[h[:, None] != h] = 0.
    return sym(c)


def variance(a):
    diff = a-a.mean(axis=0)
    return float(np.einsum('ij,ij->', diff, diff)/len(a))


def alpha(phi, c, mult):
    return float(mult)*math.sqrt((1+variance(phi[:, :4096])/4)/(1+variance(c)))


def activate(tile, scale, bias):
    tile *= GAIN
    tile /= scale
    tile += bias
    np.tanh(tile, out=tile)


def encode(graphs, spec, seed, pairs, encoder=None, graph_cap=GRAPH_CAP, node_cap=NODE_CAP):
    """Fix statistics first. No domain-wide node sketches or RFF tensors."""
    graphs = prep.ordered(graphs)
    layers = encoder_draws(seed, spec['input_dim'])
    parts, sizes, direct = _domain(graphs, spec, graph_cap, node_cap, first_weight=layers[0][0])
    total = int(sizes.sum())
    indices = sample_indices(total)
    scales, med = [], []
    target = encoder is not None
    for h, (weight, bias) in enumerate(layers):
        if h:
            for part in parts:
                part.project(weight, h)
        if target:
            scale = encoder['scales'][h]
        else:
            ss = math.fsum(float(np.einsum('ij,ij->', x, x)) for x in _tiles(parts))
            scale = max(math.sqrt(ss/(DIM*total)), 1e-6)
        scales.append(scale)
        for x in _tiles(parts):
            activate(x, scale, bias)
        med.append(median_distance(_sample(parts, indices)))
    del parts, part, x
    if not target:
        encoder = dict(seed=seed, dim=DIM, eps_hop=EPS, tanh_gain=GAIN, bias_scale=BIAS,
                       scales=scales, med_ds=med)
    draws = [rff_draws(seed, h, BANDS, encoder['med_ds'][h]) for h in range(4)]
    signs = [rademacher(seed, h) for h in range(4)]
    if target:
        affinity = [rff_draws(seed, h, TARGET, med[h], target=True) for h in range(4)]
    n = len(graphs)
    phi = np.zeros((n, 4096))
    t = np.zeros((n, 4, 512))
    edges = {(mode, q): np.empty((n, 2*q*(4*q+1))) for mode, q in pairs}
    degrees = []
    for start, group in chunks(graphs, graph_cap, node_cap):
        part = _Chunk(start, group, spec, node_cap)
        hops = []
        for h, (weight, bias) in enumerate(layers):
            part.project(weight, h)
            for tile in part.tiles:
                activate(tile, scales[h], bias)
            hops.append(part.readout(draws[h], phi[:, h*1024:(h+1)*1024], signs[h]))
            if target:
                part.readout(affinity[h], t[:, h])
        for i, (lo, hi) in enumerate(zip(part.ptr, part.ptr[1:])):
            adj = part.adj[lo:hi, lo:hi]
            degrees.append(adj.nnz/max(1, np.count_nonzero(part.degree[lo:hi])))
            for q in sorted({q for _, q in edges if q}):
                z = sketch([u[lo:hi] for u in hops], q)
                for mode, width in edges:
                    if width == q:
                        edges[mode, q][start+i] = svec(interaction(adj, z, mode))
        del hops, part
    norms = np.linalg.norm(t, axis=2)
    diag = dict(active_degree=degrees, floor_hits=int(np.sum(norms <= 1e-12)),
                near_floor=int(np.sum((norms > 1e-12) & (norms <= sizes[:, None]*1e-12))))
    if not all(np.isfinite(x).all() for x in (phi, *edges.values())):
        raise FloatingPointError('invalid features')
    return np.hstack((phi, direct)), edges, encoder, unit(t).reshape(n, -1), diag
