"""V6 label-blind shared edge context diffusion, with matched propagation controls."""
from collections import defaultdict

import numpy as np
from scipy import sparse
from sfgda._arrays import graph_ids

from . import contexts, edge_features as ft
from .grid import DEFAULT, MAIN, layout
from .models import load_models, target_inputs, train


def embedding_key(track):
    return track[:4]


def bridge(c, B):
    """Apply the spectral root to each group. The input already includes 1/sqrt(L)."""
    eigenvalues, basis = np.linalg.eigh(ft.sym(B))
    roots = ft.sym((basis * np.sqrt(np.abs(eigenvalues))[:, None, :]) @ basis.swapaxes(-1, -2))
    grouped = c.reshape(len(c), len(B), -1)
    out = np.empty_like(grouped)
    for start in range(0, len(c), 128):
        batch = slice(start, start + 128)
        out[batch] = ft.svec(roots @ ft.unpack(grouped[batch]) @ roots)
    return out.reshape(c.shape), dict(frobenius=float(np.linalg.norm(eigenvalues)),
                                      nuclear=float(np.abs(eigenvalues).sum()))


def neighbors(z, gids, row_cap=2048):
    """Positive cosine neighbors with complete boundary ties sorted by graph ID."""
    ids = graph_ids(gids)
    n = len(ids)
    if (not 1 <= row_cap <= 2048 or z.ndim != 2 or z.shape[0] != n
            or z.dtype != np.float64 or not np.isfinite(z).all()):
        raise ValueError('invalid affinity inputs')
    # One extra slot for reporting ties at k=15.
    limit = min(16, n - 1)
    indices = np.zeros((n, limit), np.int64)
    values = np.zeros((n, limit))
    if not limit:
        return indices, values
    step = min(row_cap, n - 1)
    for start in range(0, n, step):
        dots = z[start:start + step] @ z.T
        if not np.isfinite(dots).all():
            raise FloatingPointError('nonfinite cosine')
        for i, row in enumerate(dots, start):
            row[i] = 0.
            candidates = np.flatnonzero(row > 0.)
            if len(candidates) > limit:
                cutoff = np.partition(row, n - limit)[n - limit]
                candidates = candidates[row[candidates] >= cutoff]
            order = np.lexsort((ids[candidates], -row[candidates]))
            chosen = candidates[order[:limit]]
            indices[i, :len(chosen)] = chosen
            values[i, :len(chosen)] = row[chosen]
    return indices, values


def affinity(top, k):
    indices, values = top
    n = len(values)
    i, j = np.nonzero(values[:, :k] > 0.)
    W = sparse.csr_matrix((values[i, j] ** 2, (i, indices[i, j])), shape=(n, n))
    return ((W + W.T) * .5).tocsr()


def rayleigh(W, f, degree):
    total = degree.sum()
    if total <= 1e-12:
        return 0.
    centered = f - degree @ f / total
    den = degree @ (centered ** 2)
    if not np.isfinite(den):
        raise FloatingPointError('nonfinite D variance')
    if den <= 1e-18:
        return 0.
    edges = W.tocoo(copy=False)
    value = .5 * (edges.data @ ((centered[edges.row] - centered[edges.col]) ** 2)) / den
    if not np.isfinite(value):
        raise FloatingPointError('nonfinite Rayleigh quotient')
    return float(np.clip(value, 0., 2.))


def solve(V, degree, f, correction, gamma, *, max_iter=500):
    """Jacobi for multiple RHS sharing V. Stop each column at its own first tolerance."""
    dv = np.asarray(V.sum(axis=1)).ravel()
    if (not 0 <= max_iter <= 500 or correction.shape != (len(f), len(gamma))
            or len(degree) != len(f) or V.shape != (len(f), len(f))
            or not all(np.isfinite(a).all() for a in (V.data, degree, f, correction, gamma))
            or np.any(V.data < 0.) or np.any(dv > degree * (1. + 1e-12))
            or np.any(gamma < 0.) or np.any(gamma > 3.)):
        raise ValueError('invalid propagation system')
    diagonal = degree[:, None] + dv[:, None] * gamma
    active = (dv[:, None] > 0.) & (gamma > 0.)
    # Use the original D, even when overlap vanishes. Isolates return f exactly.
    diagonal[~active] = 1.
    rhs = (degree * f)[:, None] + correction * gamma
    current = np.broadcast_to(f[:, None], correction.shape).copy()
    norm = max(1., np.abs(f).max())
    result = np.empty_like(current)
    steps = np.full(len(gamma), -1)
    residuals = np.empty(len(gamma))
    for step in range(max_iter + 1):
        updated = (rhs + (V @ current) * gamma) / diagonal
        np.copyto(updated, f[:, None], where=~active)
        residual = np.max(np.abs(updated - current), axis=0) / norm
        if not np.isfinite(residual).all():
            raise FloatingPointError('nonfinite diffusion')
        done = (steps < 0) & (residual <= 1e-12)
        if done.any():
            result[:, done] = current[:, done]
            residuals[done] = residual[done]
            steps[done] = step
            if np.all(steps >= 0):
                return result, steps, residuals
        current = updated
    raise ArithmeticError('Jacobi residual above tolerance')


def decision(f, g, ids, policy):
    if policy == 'zero_thresh':
        return g >= 0., False
    if policy != 'fixed_k0':
        raise ValueError('unknown policy')
    k = int(np.count_nonzero(f >= 0.))
    order = np.lexsort((ids, -g))
    hard = np.zeros(len(g), dtype=bool)
    hard[order[:k]] = True
    return hard, bool(0 < k < len(g) and g[order[k - 1]] == g[order[k]])


def propagate(rows, V, degree, f, ray, corrections, scores, diffusion):
    """Rows share the same model, composition and neighborhood."""
    denominator = max(1. - .5 * ray, .25)
    gamma = np.clip([track[7] * ray / denominator for _, track in rows], 0., 3.)
    correction = np.column_stack([corrections[track[4]] for _, track in rows])
    values, steps, residuals = solve(V, degree, f, correction, gamma)
    for col, (index, _) in enumerate(rows):
        scores[index] = values[:, col]
        diffusion[index] = dict(gamma=float(gamma[col]), rho=ray, iterations=int(steps[col]),
                                residual=float(residuals[col]))


def model_scores(data, ids, t, compositions, tracks, scores, diag, model):
    by_neighborhood = defaultdict(lambda: defaultdict(list))
    f = data['f']
    for index, track in tracks:
        if track[4] == 'none':
            scores[index] = f
        else:
            by_neighborhood[track[6]][track[5]].append((index, track))
    relation, spectrum = bridge(data['c'], data['B'])
    diag['spectra'].append(dict(model=model, **spectrum))
    relation /= np.sqrt(1. + np.sum(relation ** 2, axis=1, keepdims=True))
    top = neighbors(ft.unit(np.hstack((t, relation))), ids)
    values = top[1]
    ties = {str(k): int(np.sum((values[:, k-1] == values[:, k]) & (values[:, k] > 0.)))
            if values.shape[1] > k else 0 for k in by_neighborhood}
    diag['geometries'].append(dict(key=model, boundary_ties=ties))

    conditionals = {}
    for k, blocks in by_neighborhood.items():
        W = affinity(top, k)
        degree = np.asarray(W.sum(axis=1)).ravel()
        ray = rayleigh(W, f, degree)
        for count, rows in blocks.items():
            if count == 0:
                propagate(rows, W, degree, f, ray, {'ordinary': np.zeros_like(f)},
                          scores, diag['diffusion'])
                continue
            context = compositions[count]
            if count not in conditionals:
                conditionals[count] = context.conditional(data['x'], data['E'])
            x, error = conditionals[count]
            modes = {track[4] for _, track in rows}
            primary = next((i for i, track in rows if track == DEFAULT[:-1]), None)
            V, corrections, stats = contexts.comparisons(
                W, context.p, x, data['E'], modes, diagnostics=primary is not None)
            propagate(rows, V, degree, f, ray, corrections, scores, diag['diffusion'])
            if primary is not None:
                change = scores[primary] - f
                drift = abs(degree @ change) / degree.sum() if degree.sum() else 0.
                diag['main'] = dict(**stats, max_reconstruction_error=error,
                                    mean_shift=float(np.abs(change).mean()),
                                    max_shift=float(np.abs(change).max()),
                                    weighted_mean_drift=float(drift),
                                    k0=int(np.count_nonzero(f >= 0.)),
                                    gamma=diag['diffusion'][primary]['gamma'])


def infer(packages, graphs, keys):
    models, tracks, index = layout(keys)
    if set(packages) != set(models) or DEFAULT not in keys:
        raise ValueError('unmatched model or primary roster')
    batch = target_inputs(packages, graphs)
    ids = graph_ids(batch['ids'])
    if np.any(np.diff(ids) <= 0):
        raise ValueError('target IDs must be in canonical order')
    by_model = defaultdict(list)
    for i, track in enumerate(tracks):
        by_model[embedding_key(track)].append((i, track))
    compositions = {
        count: contexts.composition(batch['descriptors'], batch['endpoints'],
                                    batch['graph_index'], len(ids), count)
        for count in sorted({track[5] for track in tracks if track[5]})
    }
    scores = np.empty((len(tracks), len(ids)))
    diag = dict(geometries=[], spectra=[], diffusion=[None] * len(tracks))
    for model in models:
        model_scores(batch['model_data'][model], ids, batch['t'], compositions,
                     by_model[model], scores, diag, model)
    if not np.isfinite(scores).all():
        raise FloatingPointError('invalid target scores')
    hard = np.empty((len(keys), len(ids)), bool)
    for i, key in enumerate(keys):
        f = batch['model_data'][key[:4]]['f']
        hard[i], tied = decision(f, scores[index[i]], ids, key[-1])
        if key == DEFAULT:
            diag['main']['k0_tie'] = tied
    arrays = dict(ids=ids, scores=scores, hard=np.packbits(hard, axis=1, bitorder='little'),
                  shape=np.array(hard.shape), bitorder='little', track_index=index)
    return arrays, diag
