"""Fixed V7 encoder and paired cosine graphs. CUDA handles dense projections in FP64."""
from contextlib import contextmanager
from dataclasses import replace
import math

import numpy as np

from src import encoding, propagation, solver
from src.legacy import adapt, ft, prep
from src.roles import EDGE_DIM, GROUPS, RoleFeatures


class Engine:
    """One task and one device. The runner loads torch before confinement and sets CUDA up after it."""

    def __init__(self, source, device):
        import torch
        self.torch = torch
        self.device = torch.device(device)
        self.cuda = self.device.type == 'cuda'
        if self.cuda:
            if (not torch.cuda.is_initialized() or self.device.index != torch.cuda.current_device()
                    or torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32
                    or not torch.are_deterministic_algorithms_enabled()):
                raise RuntimeError('expected the designated, initialized deterministic GPU without TF32')
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
        elif device != 'cpu' or not source.startswith('synthetic/'):
            raise ValueError('the CPU reference is for synthetic fixtures only')
        self.products = {}
        self.events = []

    def tensor(self, x):
        array = np.asarray(x, dtype=np.float64, order='C')
        if not array.flags.writeable:
            array = array.copy()
        return self.torch.from_numpy(array).to(self.device)

    def product(self, name, a, b):
        out = a @ b
        if out.device != self.device or out.dtype != self.torch.float64:
            raise RuntimeError('unexpected arithmetic device or dtype')
        self.products[name] = self.products.get(name, 0) + 1
        return out

    @contextmanager
    def timed(self):
        if self.cuda:
            begin, end = [self.torch.cuda.Event(enable_timing=True) for _ in range(2)]
            begin.record()
        yield
        if self.cuda:
            end.record()
            self.events.append((begin, end))

    def receipt(self):
        allocated = reserved = 0
        elapsed = 0.
        if self.cuda:
            cuda = self.torch.cuda
            cuda.synchronize(self.device)
            allocated = cuda.max_memory_allocated(self.device)
            reserved = cuda.max_memory_reserved(self.device)
            elapsed = math.fsum(start.elapsed_time(end) for start, end in self.events)
            if not (0 < elapsed < math.inf and 0 < allocated <= reserved and self.products):
                raise RuntimeError('missing CUDA execution evidence')
        return dict(cuda=self.cuda, device=str(self.device), matmul_count=sum(self.products.values()),
                    products=dict(self.products), peak_allocated_bytes=allocated,
                    peak_reserved_bytes=reserved, cuda_ms=elapsed)


def robust_graphs(graphs, spec):
    """Return the original list by identity iff all encoder inputs can be reused."""
    if spec['kind'] != prep.CONTINUOUS:
        return graphs
    mask = np.asarray(spec['std']) == 1e-6
    if not mask.any():
        return graphs
    means = np.asarray(spec['mean'])[mask]
    result = graphs
    for i, g in enumerate(graphs):
        rows = prep.features(g, prep.CONTINUOUS)
        if np.any(rows[:, mask] != means):
            if result is graphs:
                result = list(graphs)
            data = rows.copy()
            data[:, mask] = means
            result[i] = replace(g, node_attributes=data)
    return result


def _project(engine, part, weight, hop, scale, bias):
    """Match _Chunk.project. Keep all previous tiles until neighbors have been gathered."""
    projected = []
    for sl, x in zip(part.slices(), part.tiles, strict=True):
        z = (1 + ft.EPS) * x + part.neighbors(sl) if hop else x
        values = engine.tensor(z)
        with engine.timed():
            out = engine.product('hop', values, weight)
        tile = out.cpu().numpy()
        if not np.isfinite(tile).all():
            raise FloatingPointError('nonfinite node projection')
        ft.activate(tile, scale, bias)
        projected.append(tile)
    part.tiles = projected


def _local_bandwidths(engine, graphs, spec, layers, scales, node_cap):
    """First target pass only. Sample the same global node offsets as V7, bounded by 512."""
    ids = ft.sample_indices(sum(g.num_nodes for g in graphs))
    samples = np.empty((4, len(ids), ft.DIM))
    offset = 0
    for start, group in ft.chunks(graphs, ft.GRAPH_CAP, node_cap):
        part = ft._Chunk(start, group, spec, node_cap)
        for hop, (weight, bias) in enumerate(layers):
            _project(engine, part, weight, hop, scales[hop], bias)
            for sl, tile in zip(part.slices(), part.tiles, strict=True):
                a, b = offset + sl.start, offset + sl.stop
                i, j = np.searchsorted(ids, (a, b))
                samples[hop, i:j] = tile[ids[i:j] - a]
        offset += part.n
    return [ft.median_distance(sample) for sample in samples]


def _bank(engine, draws):
    return [(engine.tensor(omega), engine.tensor(phase)) for omega, phase in draws]


def _readout(engine, part, draws, dest, signs=None):
    """The archived 256-column RFF tiles, with deterministic CPU graph reductions."""
    sketch = None if signs is None else np.empty((part.n, signs.shape[1]))
    scale = math.sqrt(2. / dest.shape[1])
    for sl, tile in zip(part.slices(), part.tiles, strict=True):
        x = engine.tensor(tile)
        p = engine.torch.empty((len(tile), dest.shape[1]), dtype=x.dtype, device=x.device)
        col = 0
        with engine.timed():
            for omega, phase in draws:
                for j in range(0, len(phase), 256):
                    block = engine.product('rff', x, omega[:, j:j+256])
                    block.add_(phase[j:j+256]).cos_().mul_(scale)
                    p[:, col:col+block.shape[1]].copy_(block)
                    col += block.shape[1]
            if signs is not None:
                projected = engine.product('sketch', p, signs)
        if signs is not None:
            sketch[sl] = projected.cpu().numpy()
        pooled = p.cpu().numpy()
        for j in range(0, col, 256):
            part.pool(pooled[:, j:j+256], dest[:, j:j+256])
        del p, pooled
    return sketch


def _edges(part, hops, offsets, dest, model, residual):
    """Only current-chunk roles are needed. Process batches of 128 to bound CPU memory."""
    for first in range(0, len(part.ptr)-1, 128):
        count = min(128, len(part.ptr)-1-first)
        if residual is not None:
            roles = RoleFeatures.allocate(count, False)
        for i in range(count):
            lo, hi = part.ptr[first+i:first+i+2]
            adj = part.adj[lo:hi, lo:hi]
            z = ft.sketch([h[lo:hi] for h in hops], offsets, GROUPS, 8)
            dest[part.start+first+i] = encoding._global_vector(adj, z, part.degree[lo:hi])
            if residual is not None:
                roles.record(i, adj, z)
        if residual is not None:
            cfg = model.config
            J, C = roles.variant(cfg.feature, cfg.bins, cfg.tau)
            if not np.isfinite(C).all():
                raise FloatingPointError('nonfinite role moments')
            pos = part.start + first
            residual[pos:pos+count] = solver.correction(J, C, model.Q, model.U_scaled)


def encode(engine, graphs, model, *, target, node_cap=ft.NODE_CAP):
    """Common source/target stream. Source needs no role correction or affinity graph."""
    spec, encoder = model.base['input_spec'], model.base['encoder_spec']
    n, seed = len(graphs), encoder['seed']
    scales = encoder['scales']
    layers = [(engine.tensor(w), b) for w, b in ft.encoder_draws(seed, spec['input_dim'])]
    draws = [_bank(engine, ft.rff_draws(seed, h, ft.BANDS, encoder['med_ds'][h]))
             for h in range(4)]
    signs, offsets = ft.projections(seed, ((1, 24), (4, 12), (9, 8)))
    signs = [engine.tensor(s) for s in signs]
    phi = np.zeros((n, 4096))
    c = np.empty((n, EDGE_DIM))
    d = np.zeros((n, 2 * spec['input_dim']))
    residual = None
    if target:
        local = _local_bandwidths(engine, graphs, spec, layers, scales, node_cap)
        affinity = [_bank(engine, ft.rff_draws(seed, h, ft.TARGET, local[h], target=True))
                    for h in range(4)]
        residual, t = np.empty(n), np.zeros((n, 4, 512))
    for start, group in ft.chunks(graphs, ft.GRAPH_CAP, node_cap):
        part = ft._Chunk(start, group, spec, node_cap)
        part.linear(d)
        hops = []
        for h, (weight, bias) in enumerate(layers):
            _project(engine, part, weight, h, scales[h], bias)
            hops.append(_readout(engine, part, draws[h], phi[:, h*1024:(h+1)*1024], signs[h]))
            if target:
                _readout(engine, part, affinity[h], t[:, h])
        _edges(part, hops, offsets, c, model, residual)
        del part, hops
    d /= np.array([g.num_nodes for g in graphs])[:, None]
    blocks = phi, c, d
    if not all(np.isfinite(block).all() for block in blocks):
        raise FloatingPointError('invalid feature blocks')
    if not target:
        return blocks, None
    base = model.base
    f0 = (np.hstack((phi, d)) @ base['primal_w'] + base['primal_b']
          + c @ base['edge_svec_B'])
    f = f0 + residual
    if not np.isfinite(f).all() or not np.isfinite(f0).all():
        raise FloatingPointError('nonfinite frozen scores')
    return blocks, (f0, f, ft.unit(t).reshape(n, -1))


def _top(scores, ids):
    """Keep the entire cutoff tie before resolving by ID. Expects a zero self entry."""
    choices = np.flatnonzero(scores > 0.)
    if len(choices) > 10:
        threshold = np.partition(scores, -10)[-10]
        choices = choices[scores[choices] >= threshold]
    order = np.lexsort((ids[choices], -scores[choices]))
    return choices[order[:10]]


def paired_neighbors(engine, z, ids, row_cap=2048):
    """Exact and quantized weights share the very same unrounded FP64 dot products."""
    n = len(ids)
    if not 1 <= row_cap <= 2048 or len(z) != n or not np.isfinite(z).all():
        raise ValueError('invalid cosine input')
    exact, stable = [(np.zeros((n, 10), np.int64), np.zeros((n, 10))) for _ in range(2)]
    device_z = engine.tensor(z)
    for start in range(0, n, row_cap):
        with engine.timed():
            dots = engine.product('cosine', device_z[start:start+row_cap], device_z.T)
        values = dots.cpu().numpy()
        if not np.isfinite(values).all():
            raise FloatingPointError('nonfinite cosine block')
        np.maximum(values, 0., out=values)
        for i, row in enumerate(values, start):
            row[i] = 0.
            for track, scores in ((exact, row), (stable, np.rint(row / 1e-10) * 1e-10)):
                chosen = _top(scores, ids)
                track[0][i, :len(chosen)] = chosen
                track[1][i, :len(chosen)] = scores[chosen]
        del dots, values
    return exact, stable


def operators(engine, model, ids, c, f0, t):
    """Spectral bridge and Rayleigh rule from V7, applied to each graph independently."""
    B = ft.unpack(model.base['edge_svec_B'].reshape(GROUPS, -1))
    relation, _ = adapt.bridge(c, B)
    relation /= np.sqrt(1. + np.sum(relation ** 2, axis=1, keepdims=True))
    z = ft.unit(np.hstack((t, relation)))
    ops = []
    for top in paired_neighbors(engine, z, ids):
        W = adapt.affinity(top, 10)
        degree = np.asarray(W.sum(axis=1)).ravel()
        rho = adapt.rayleigh(W, f0, degree)
        gamma = np.clip(2. * rho / max(1. - .5 * rho, .25), 0., 3.)
        ops.append(propagation.Operator(W, gamma, rho))
    return ops
