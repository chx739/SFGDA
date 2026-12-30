"""Grouped modularity readouts and signed responses on canonical undirected edges."""
from collections import defaultdict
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
    return math.sqrt(np.median(good)) if good.size else 1.0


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
        sketch = np.empty((self.n, signs.shape[1])) if signs is not None else None
        scale = math.sqrt(2.0/dest.shape[1])
        for sl, tile in zip(self.slices(), self.tiles):
            # Keep each complete row for a shared projection.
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


def rademacher(seed, hop, group=0):
    """Group zero is the original V5 stream, including its full draw width."""
    rng = np.random.Generator(np.random.PCG64(seed*10007+909+41*hop+200000*group))
    bits = rng.integers(0, 2, size=(1024, 24), dtype=np.int64)
    return (2*bits-1).astype(np.float64)


def endpoint_draws(seed, hop):
    rng = np.random.Generator(np.random.PCG64(seed*10007+707+41*hop))
    bits = rng.integers(0, 2, size=(512, 8), dtype=np.int64)
    return (2*bits-1).astype(np.float64) / math.sqrt(8)


def projections(seed, pairs):
    # A column used by several widths is computed only once per node.
    widths = [max(p for groups, p in pairs if group < groups)
              for group in range(max(groups for groups, _ in pairs))]
    signs = [np.hstack([rademacher(seed, hop, group)[:, :width]
                        for group, width in enumerate(widths)]) for hop in range(4)]
    return signs, np.cumsum([0, *widths[:-1]])


def sketch(hops, offsets, groups, p):
    blocks = [np.hstack([h[:, start:start+p] for h in hops]) for start in offsets[:groups]]
    return np.stack(blocks) * (1.0/(2.0*math.sqrt(p)))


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


@lru_cache(None)
def correction(p, delta):
    """Coordinate multiplier T_delta, identical for readouts and dual weights."""
    hop = np.arange(4*p)//p
    scale = np.where(hop[:, None] == hop, math.sqrt((p-delta**2)/(p-1)), 1.)
    np.fill_diagonal(scale, delta)
    scale.flags.writeable = False
    return scale


def interaction(adj, z, degree):
    """Return C and centered sketches for all groups without a dense adjacency."""
    mass = adj.nnz
    if not mass:
        return np.zeros((len(z), z.shape[2], z.shape[2])), z
    mu = (z.swapaxes(1, 2) @ degree)/mass
    centered = z-mu[:, None, :]
    az = np.stack([adj @ block for block in z])
    az -= degree[:, None]*mu[:, None, :]
    c = .5*(centered.swapaxes(1, 2) @ az)
    c *= np.count_nonzero(degree)/mass
    return sym(c), centered


def responses(centered, matrices, endpoints, active):
    """Evaluate each undirected edge once, sharing centered sketches across fits."""
    left, right = endpoints
    out = np.zeros((len(matrices), len(left)))
    if not len(left):
        return out
    # Bound gathers on high-degree graphs. No vector of edge labels enters here.
    for group, block in enumerate(centered):
        weighted = block @ matrices[:, group]
        for start in range(0, len(left), 2048):
            sl = slice(start, start+2048)
            out[:, sl] += np.einsum('mij,ij->mi', weighted[:, left[sl]], block[right[sl]])
    out *= active/(2*math.sqrt(len(centered)))
    return out


def variance(a):
    diff = a-a.mean(axis=0)
    return float(np.einsum('ij,ij->', diff, diff)/len(a))


def alpha(phi, c):
    return math.sqrt((1+variance(phi[:, :4096])/4)/(1+variance(c)))


def activate(tile, scale, bias):
    tile *= GAIN
    tile /= scale
    tile += bias
    np.tanh(tile, out=tile)


def encode(graphs, spec, seed, sketches, encoder=None, matrices=None,
           graph_cap=GRAPH_CAP, node_cap=NODE_CAP):
    """Share a single domain pass across the requested (L,p,delta) readouts.

    At deployment, matrices maps each full model key to its stack of B_l. The
    target-only outputs describe local endpoints and scores, never source nodes.
    """
    graphs = prep.ordered(graphs)
    if (encoder is None) != (matrices is None):
        raise ValueError('target requires both frozen encoder and edge weights')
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
    n = len(graphs)
    phi = np.zeros((n, 4096))
    edges = {}
    pairs = defaultdict(list)
    for groups, p, delta in sorted(set(sketches)):
        edges[groups, p, delta] = np.empty((n, groups*2*p*(4*p+1)))
        pairs[groups, p].append(delta)
    signs, offsets = projections(seed, pairs)
    if target:
        affinity = [rff_draws(seed, h, TARGET, med[h], target=True) for h in range(4)]
        endpoint_signs = [endpoint_draws(seed, h) for h in range(4)]
        t = np.zeros((n, 4, 512))
        descriptors = np.empty((total, 4, 8))
        node_ptr = np.cumsum([0, *sizes])
        endpoints = []
        local = {key: [] for key in matrices}
        by_pair = defaultdict(list)
        for key in sorted(matrices):
            by_pair[key[:2]].append(key)
        weights = {pair: np.stack([matrices[key]*correction(key[1], key[2]) for key in keys])
                   for pair, keys in by_pair.items()}

    for start, group in chunks(graphs, graph_cap, node_cap):
        part = _Chunk(start, group, spec, node_cap)
        hops = []
        for h, (weight, bias) in enumerate(layers):
            part.project(weight, h)
            for tile in part.tiles:
                activate(tile, scales[h], bias)
            hops.append(part.readout(draws[h], phi[:, h*1024:(h+1)*1024], signs[h]))
            if target:
                desc = part.readout(affinity[h], t[:, h], endpoint_signs[h])
                descriptors[node_ptr[start]:node_ptr[start]+part.n, h] = desc
        for i, (lo, hi) in enumerate(zip(part.ptr, part.ptr[1:])):
            idx = start+i
            adj = part.adj[lo:hi, lo:hi]
            degree = part.degree[lo:hi]
            if target:
                row, col = adj.nonzero()
                keep = row < col
                ends = np.array([row[keep], col[keep]], dtype=np.int64)
                endpoints.append(ends+node_ptr[idx])
            for (groups, p), deltas in pairs.items():
                z = sketch([u[lo:hi] for u in hops], offsets, groups, p)
                c, centered = interaction(adj, z, degree)
                for delta in deltas:
                    vector = svec(c*correction(p, delta)).ravel()/math.sqrt(groups)
                    edges[groups, p, delta][idx] = vector
                if target:
                    values = responses(centered, weights[groups, p], ends, np.count_nonzero(degree))
                    for key, value in zip(by_pair[groups, p], values, strict=True):
                        local[key].append(value)
        del hops, part
    if not all(np.isfinite(x).all() for x in (phi, *edges.values())):
        raise FloatingPointError('invalid features')
    context = None
    if target:
        context = dict(t=unit(t).reshape(n, -1), descriptors=unit(descriptors.reshape(total, 32)),
                       endpoints=np.hstack(endpoints),
                       graph_index=np.repeat(np.arange(n), [e.shape[1] for e in endpoints]),
                       responses={key: np.concatenate(values) for key, values in local.items()})
    return np.hstack((phi, direct)), edges, encoder, context
