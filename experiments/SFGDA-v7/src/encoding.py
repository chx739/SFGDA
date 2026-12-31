"""The V6 rank-22 encoder with a per-graph role readout and local affinity bandwidth."""
import math

import numpy as np

from .legacy import ft, prep
from .roles import EDGE_DIM, GROUPS, RoleFeatures


def _domain_statistics(graphs, spec, seed, layers, encoder, graph_cap, node_cap):
    """Match the V6 reduction order. On target only the local affinity scale is fitted."""
    parts, sizes, direct = ft._domain(graphs, spec, graph_cap, node_cap, first_weight=layers[0][0])
    total = int(sizes.sum())
    indices = ft.sample_indices(total)
    scales, medians = [], []
    for hop, (weight, bias) in enumerate(layers):
        if hop:
            for part in parts:
                part.project(weight, hop)
        if encoder is None:
            ss = math.fsum(float(np.einsum('ij,ij->', x, x)) for x in ft._tiles(parts))
            scale = max(math.sqrt(ss / (ft.DIM * total)), 1e-6)
        else:
            scale = encoder['scales'][hop]
        scales.append(scale)
        for tile in ft._tiles(parts):
            ft.activate(tile, scale, bias)
        medians.append(ft.median_distance(ft._sample(parts, indices)))
    if encoder is None:
        encoder = dict(seed=seed, dim=ft.DIM, eps_hop=ft.EPS, tanh_gain=ft.GAIN,
                       bias_scale=ft.BIAS, scales=scales, med_ds=medians)
    return direct, medians, encoder


def _global_vector(adj, z, degree):
    matrix, _ = ft.interaction(adj, z, degree)
    return ft.svec(matrix).ravel() / math.sqrt(GROUPS)


def encode(graphs, spec, seed, encoder=None, *, extra=False,
           graph_cap=ft.GRAPH_CAP, node_cap=ft.NODE_CAP):
    """Compute the base design, c, t, encoder metadata and role statistics in gid order."""
    graphs = prep.ordered(graphs)
    if encoder is not None and encoder['seed'] != seed:
        raise ValueError('mismatched source and deployment random streams')
    layers = ft.encoder_draws(seed, spec['input_dim'])
    direct, local, encoder = _domain_statistics(graphs, spec, seed, layers, encoder,
                                                 graph_cap, node_cap)
    draws = [ft.rff_draws(seed, h, ft.BANDS, encoder['med_ds'][h]) for h in range(4)]
    affinity = [ft.rff_draws(seed, h, ft.TARGET, local[h], target=True) for h in range(4)]
    # Shape the batched matrix multiply exactly as in the historical V6 grid.
    signs, offsets = ft.projections(seed, ((1, 24), (4, 12), (9, 8)))
    if extra:
        other_signs = [np.hstack([ft.rademacher(seed, h, g)[:, :8]
                                  for g in range(9, 27)]) for h in range(4)]
    n = len(graphs)
    phi = np.zeros((n, 4096))
    t = np.zeros((n, 4, 512))
    c = np.empty((n, EDGE_DIM))
    roles = RoleFeatures.allocate(n, extra)
    for start, group in ft.chunks(graphs, graph_cap, node_cap):
        chunk = ft._Chunk(start, group, spec, node_cap)
        hops, other = [], []
        for h, (weight, bias) in enumerate(layers):
            chunk.project(weight, h)
            for tile in chunk.tiles:
                ft.activate(tile, encoder['scales'][h], bias)
            dest = phi[:, h*1024:(h+1)*1024]
            if extra:
                # Keep the extra bank out of the base matrix multiply, even on tiled graphs.
                other.append(chunk.readout(draws[h], dest, other_signs[h]))
                dest[start:start+len(group)] = 0.
            hops.append(chunk.readout(draws[h], dest, signs[h]))
            chunk.readout(affinity[h], t[:, h])
        for i, (lo, hi) in enumerate(zip(chunk.ptr, chunk.ptr[1:])):
            index = start + i
            adj = chunk.adj[lo:hi, lo:hi]
            degree = chunk.degree[lo:hi]
            z = ft.sketch([block[lo:hi] for block in hops], offsets, GROUPS, 8)
            c[index] = _global_vector(adj, z, degree)
            roles.record(index, adj, z)
            if extra:
                values = [block[lo:hi] for block in other]
                for bank in range(2):
                    indices = 8 * (bank * GROUPS + np.arange(GROUPS))
                    more = ft.sketch(values, indices, GROUPS, 8)
                    roles.extra[index, bank*EDGE_DIM:(bank+1)*EDGE_DIM] = _global_vector(
                        adj, more, degree)
    for values in (phi, c, t, roles.means, roles.moments, roles.extra):
        if values is not None:
            for start in range(0, n, 128):
                if not np.isfinite(values[start:start+128]).all():
                    raise FloatingPointError('nonfinite structural features')
    return np.hstack((phi, direct)), c, ft.unit(t).reshape(n, -1), encoder, roles
