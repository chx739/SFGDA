"""Execution adapter for the fixed V7 search and its same-batch V6 comparisons."""
import math
import struct

import numpy as np
from sfgda._arrays import checked_bytes, graph_ids

from . import encoding, propagation
from .config import BASE_KEY
from .legacy import adapt, ft, models, prep
from .model import _predict, iter_source_fits
from .package import pack, unpack
from .roles import EDGE_DIM, GROUPS, RoleFeatures
from .roster import (ANCHORS, BASE, CONFIGS, DEFAULT, ELIGIBLE, FROZEN_FOR, KEYS, MAIN,
                     ORDINARY, READOUT, ROW, SHARED, V7_ROWS, ZERO_KEYS)


MODEL_FILES = ('main.bin', 'controls.bin')
CONTROL_CONFIGS = tuple(cfg for cfg in CONFIGS if cfg != MAIN)
LENGTH = struct.Struct('<I')


def train(graphs, y, seed, kind, source, out):
    """Fit in the registered order. Each canonical control references the identical base."""
    logs = {}
    skipped = 0
    common = None
    # Adjacent configurations reuse the same role statistics and base propagation.
    fits = iter_source_fits(graphs, y, CONFIGS, seed, kind=kind, source=source)
    with (out/MODEL_FILES[1]).open('xb') as controls:
        for cfg, (model, info) in zip(CONFIGS, fits, strict=True):
            raw = pack(model)
            base = models.pack(model.base)
            if common is None:
                common = base
                base_log = info['base']
            if cfg != model.config or base != common or info['base'] != base_log:
                raise ValueError('unexpected model or base fit')
            if cfg == MAIN:
                with (out/MODEL_FILES[0]).open('xb') as main:
                    main.write(raw)
            else:
                # Keep the outer digest over the full frame. Drop only the duplicated
                # base bytes; unpack() checks the reconstructed frame on every load.
                header, body = raw.split(b'\n', 1)
                tail = header + b'\n' + body[len(base):]
                controls.write(LENGTH.pack(len(tail)))
                controls.write(tail)
            residual = info['residual']
            skipped += int(residual['q_eff'] == 0)
            logs[READOUT[cfg, 'g_fixed_k0']] = dict(residual=residual,
                                                    propagation=info['propagation'])
    return dict(base=base_log, residuals=logs, fits=1+len(CONFIGS)-skipped, skipped=skipped)


def load_models(folder, pins, source, seed):
    if len(pins) != 2:
        raise ValueError('incomplete model roster')
    raw = checked_bytes(folder/MODEL_FILES[0], pins[0])
    main = unpack(raw, source=source, seed=seed, config=MAIN)
    common = models.pack(main.base)
    bank = {MAIN: main}
    data = checked_bytes(folder/MODEL_FILES[1], pins[1])
    pos = 0
    for cfg in CONTROL_CONFIGS:
        if len(data) - pos < LENGTH.size:
            raise ValueError('missing control')
        size, = LENGTH.unpack_from(data, pos)
        pos += LENGTH.size
        if size > len(data) - pos:
            raise ValueError('truncated control')
        header, tail = data[pos:pos+size].split(b'\n', 1)
        pos += size
        bank[cfg] = unpack(header + b'\n' + common + tail, source=source, seed=seed, config=cfg)
    if pos != len(data):
        raise ValueError('extra control bytes')
    return bank


def _operator_evidence(info):
    if (not 0 <= info['gamma'] <= 3 or not 0 <= info['rho'] <= 2
            or not 0 <= info['iterations'] <= 500 or not 0 <= info['residual'] <= 1e-12
            or not 0 <= info['transpose_iterations'] <= 500
            or not 0 <= info['transpose_residual'] <= 1e-12):
        raise ValueError('invalid propagation evidence')


def validate_logs(logs, packages, kind, n):
    base = packages[MAIN].base
    fit = logs['base']
    if (n < 2 or base['input_spec']['kind'] != kind
            or fit['alpha'] != base['edge_spec']['alpha_effective']
            or not 0 <= fit['updates'] <= 100 or fit['updates'] != len(fit['halvings'])
            or not 0 <= fit['grad_inf'] <= 1e-10 or not 0 <= fit['max_block_residual'] <= 1e-6
            or not math.isfinite(fit['objective']) or fit['branch'] not in ('woodbury', 'primal')):
        raise ValueError('invalid frozen source fit')
    if set(packages) != set(CONFIGS) or len(logs['residuals']) != len(CONFIGS):
        raise ValueError('incomplete residual cohort')
    skipped = 0
    for cfg, model in packages.items():
        entry = logs['residuals'][READOUT[cfg, 'g_fixed_k0']]
        _operator_evidence(entry['propagation'])
        log = entry['residual']
        rank = model.Q.shape[1]
        initial = log['objective_initial']
        if (log['q_eff'] != rank or (log['method'] == 'rank_zero') != (rank == 0)
                or log['method'] not in ('rank_zero', 'stationary', 'lbfgs', 'lbfgs+newton_cg')
                or not 0 < log['beta'] < math.inf or not 0 <= initial < math.inf
                or not 0 <= log['objective'] <= initial + 1e-12*max(1., initial)
                or not 0 <= log['grad_inf'] <= log['grad_tol'] < math.inf
                or not 0 <= log['lbfgs_iterations'] <= 400 or not 0 <= log['newton_iterations'] <= 30):
            raise ValueError('invalid residual fit evidence')
        skipped += int(rank == 0)
    if skipped != logs['skipped'] or logs['fits'] != 1 + len(CONFIGS) - skipped:
        raise ValueError('incorrect fit accounting')


def _target_readouts(graphs, base):
    """One encoding pass for both V7 role features and V6 conditional responses.

    V7's ordinary encode() intentionally releases the centered node sketches.
    Collect the V6 per-edge responses and 32-D descriptors before that release,
    using exactly the same projection widths, float operations and graph order.
    """
    spec, encoder = base['input_spec'], base['encoder_spec']
    seed = encoder['seed']
    layers = ft.encoder_draws(seed, spec['input_dim'])
    direct, local, _ = encoding._domain_statistics(
        graphs, spec, seed, layers, encoder, ft.GRAPH_CAP, ft.NODE_CAP)
    draws = [ft.rff_draws(seed, h, ft.BANDS, encoder['med_ds'][h]) for h in range(4)]
    affinity = [ft.rff_draws(seed, h, ft.TARGET, local[h], target=True) for h in range(4)]
    signs, offsets = ft.projections(seed, ((1, 24), (4, 12), (9, 8)))
    extra = [np.hstack([ft.rademacher(seed, h, g)[:, :8] for g in range(9, 27)])
             for h in range(4)]
    endpoints = [ft.endpoint_draws(seed, h) for h in range(4)]
    B = ft.unpack(base['edge_svec_B'].reshape(GROUPS, -1))
    n = len(graphs)
    ptr = np.cumsum([0] + [g.num_nodes for g in graphs])
    phi = np.zeros((n, 4096))
    t = np.zeros((n, 4, 512))
    c = np.empty((n, EDGE_DIM))
    descriptors = np.empty((ptr[-1], 4, 8))
    roles = RoleFeatures.allocate(n, extra=True)
    edge_pairs, responses = [], []
    for start, group in ft.chunks(graphs, ft.GRAPH_CAP, ft.NODE_CAP):
        chunk = ft._Chunk(start, group, spec, ft.NODE_CAP)
        hops, other = [], []
        for h, (weight, bias) in enumerate(layers):
            chunk.project(weight, h)
            for tile in chunk.tiles:
                ft.activate(tile, encoder['scales'][h], bias)
            dest = phi[:, h*1024:(h+1)*1024]
            other.append(chunk.readout(draws[h], dest, extra[h]))
            dest[start:start+len(group)] = 0.
            hops.append(chunk.readout(draws[h], dest, signs[h]))
            desc = chunk.readout(affinity[h], t[:, h], endpoints[h])
            descriptors[ptr[start]:ptr[start]+chunk.n, h] = desc
        for i, (lo, hi) in enumerate(zip(chunk.ptr, chunk.ptr[1:])):
            index = start+i
            adj = chunk.adj[lo:hi, lo:hi]
            degree = chunk.degree[lo:hi]
            z = ft.sketch([block[lo:hi] for block in hops], offsets, GROUPS, 8)
            matrix, centered = ft.interaction(adj, z, degree)
            c[index] = ft.svec(matrix).ravel() / math.sqrt(GROUPS)
            roles.record(index, adj, z)
            values = [block[lo:hi] for block in other]
            for bank in range(2):
                indices = 8 * (bank * GROUPS + np.arange(GROUPS))
                more = ft.sketch(values, indices, GROUPS, 8)
                roles.extra[index, bank*EDGE_DIM:(bank+1)*EDGE_DIM] = encoding._global_vector(
                    adj, more, degree)
            row, col = adj.nonzero()
            keep = row < col
            ends = np.array([row[keep], col[keep]], dtype=np.int64)
            edge_pairs.append(ends + ptr[index])
            responses.append(ft.responses(centered, B[None], ends, roles.active[index])[0])
    x = np.hstack((phi, direct))
    edge_score = c @ base['edge_svec_B']
    f0 = x @ base['primal_w'] + base['primal_b'] + edge_score
    if not np.isfinite(f0).all():
        raise FloatingPointError('nonfinite base scores')
    # Use the V6 GDA composition and classification contribution contract.
    counts = np.array([len(r) for r in responses])
    graph_index = np.repeat(np.arange(n), counts)
    local_x = np.concatenate(responses)
    restored = np.bincount(graph_index, weights=local_x, minlength=n) / np.maximum(counts, 1)
    if not np.all(np.abs(restored-edge_score) <= 1e-9*np.maximum(1., np.abs(edge_score))):
        raise ArithmeticError('invalid V6 response decomposition')
    composition = adapt.contexts.composition(
        ft.unit(descriptors.reshape(-1, 32)), np.hstack(edge_pairs), graph_index, n, 4)
    conditional, error = composition.conditional(local_x, edge_score)
    return f0, ft.unit(t).reshape(n, -1), c, B, roles, composition.p, conditional, edge_score, error


def _operators(ids, f0, t, c, B):
    """Only the prefix length and Rayleigh multiplier vary in the graph controls."""
    relation, _ = adapt.bridge(c, B)
    relation /= np.sqrt(1. + np.sum(relation ** 2, axis=1, keepdims=True))
    top = adapt.neighbors(ft.unit(np.hstack((t, relation))), ids)
    operators = {}
    for k in sorted({cfg.neighbors for cfg in CONFIGS}):
        W = adapt.affinity(top, k)
        degree = np.asarray(W.sum(axis=1)).ravel()
        rho = adapt.rayleigh(W, f0, degree)
        for scale in sorted({cfg.ray_scale for cfg in CONFIGS if cfg.neighbors == k}):
            gamma = np.clip(scale * rho / max(1. - .5 * rho, .25), 0., 3.)
            operators[k, scale] = propagation.Operator(W, gamma, rho)
    return operators


def _shared_reference(op, f0, p, conditional, edge_score):
    V, corrections, _ = adapt.contexts.comparisons(op.W, p, conditional, edge_score, {'shared'})
    scores = np.empty((1, len(f0)))
    evidence = [None]
    adapt.propagate([(0, ANCHORS[SHARED][:-1])], V, op.degree, f0, op.rho,
                    corrections, scores, evidence)
    return scores[0], evidence[0]


def infer(packages, graphs):
    """Use one target-only affinity and one full base model for all 485 outputs."""
    if set(packages) != set(CONFIGS):
        raise ValueError('incomplete delivery')
    graphs = prep.ordered(graphs)
    ids = graph_ids([g.gid for g in graphs])
    main = packages[MAIN]
    f0, t, c, B, roles, p, conditional, edge, error = _target_readouts(graphs, main.base)
    ops = _operators(ids, f0, t, c, B)
    del t, c, B
    ref = ops[MAIN.neighbors, MAIN.ray_scale]
    shared, evidence = _shared_reference(ref, f0, p, conditional, edge)
    diag = dict(shared=evidence, reconstruction_error=error, diffusion={})
    scores = np.full((len(KEYS), len(ids)), np.nan)
    hard = np.full(scores.shape, 2, np.uint8)
    scores[ROW[BASE]], hard[ROW[BASE]] = f0, f0 >= 0.
    scores[ROW[SHARED]] = shared
    hard[ROW[SHARED]] = adapt.decision(f0, shared, ids, 'fixed_k0')[0]

    # Reuse graph operators with independent solver diagnostics for each model.
    view = None
    for cfg in CONFIGS:
        key = cfg.feature, cfg.bins, cfg.tau
        if key != view:
            if view is not None:
                del J, C
            J, C = roles.variant(*key)
            view = key
        op = ops[cfg.neighbors, cfg.ray_scale]
        pred, evidence = _predict(packages[cfg], ids, f0, J, C,
                                  propagation.Operator(op.W, op.gamma, op.rho), cfg == MAIN)
        diag['diffusion'][READOUT[cfg, 'g_fixed_k0']] = evidence
        for policy, field, continuous in [('f_zero', 'f_zero', 'f'),
                                          ('g_fixed_k0', 'fixed_count', 'g'),
                                          ('g_zero', 'zero_thresh', 'g')]:
            row = ROW[READOUT[cfg, policy]]
            scores[row], hard[row] = pred[continuous], pred[field]
        if cfg == MAIN:
            scores[ROW[ORDINARY]], hard[ROW[ORDINARY]] = pred['g0'], pred['base_fixed_count']
            for policy, continuous in [('rank_g0_count_f', 'g0'), ('rank_g_count_f0', 'g')]:
                row = ROW[READOUT[cfg, policy]]
                scores[row], hard[row] = pred[continuous], pred[policy]
            change = pred['f'] - f0
            support = np.count_nonzero(roles.counts, axis=1)
            diag['main'] = dict(
                k0=int(hard[ROW[DEFAULT]].sum()), base_k0=evidence['base_k0'],
                k0_tie=evidence['k0_tie'], gamma=op.gamma, q_eff=main.Q.shape[1],
                mean_abs_delta=float(np.mean(np.abs(change))),
                mean_abs_delta_g=float(np.mean(np.abs(pred['g'] - pred['g0']))),
                correction_rms=float(np.sqrt(np.mean(change ** 2))),
                positive_delta_fraction=float(np.mean(change > 0)),
                negative_delta_fraction=float(np.mean(change < 0)),
                mean_supported_roles=float(support.mean()),
                zero_supported_fraction=float(np.mean(support < 2)))
    if not np.isfinite(scores).all() or np.any(hard > 1):
        raise FloatingPointError('nonfinite or incomplete predictions')
    return dict(ids=ids, scores=scores, hard=hard), diag


def replay_decisions(ids, scores, hard, diag):
    """Recompute each threshold and lexicographic cutoff from the sealed score tracks."""
    if (scores.shape != (len(KEYS), len(ids)) or scores.shape != hard.shape
            or not np.isfinite(scores).all() or np.any(np.diff(ids) <= 0)
            or hard.dtype != np.uint8 or np.any(hard > 1)):
        raise ValueError('invalid score matrix')
    for key in ZERO_KEYS:
        i = ROW[key]
        if not np.array_equal(hard[i], scores[i] >= 0.):
            raise ValueError('incorrect zero threshold')
    for key, frozen in FROZEN_FOR.items():
        i = ROW[key]
        k0 = np.count_nonzero(scores[ROW[frozen]] >= 0.)
        order = np.lexsort((ids, -scores[i]))
        if hard[i].sum() != k0 or not hard[i, order[:k0]].all():
            raise ValueError('incorrect fixed count or ordering')
    for cfg in CONFIGS:
        fixed = READOUT[cfg, 'g_fixed_k0']
        if not np.array_equal(scores[ROW[fixed]], scores[ROW[READOUT[cfg, 'g_zero']]]):
            raise ValueError('changed ranking between decisions')
        _operator_evidence(diag['diffusion'][fixed])
    for policy, reference in [('rank_g0_count_f', ORDINARY), ('rank_g_count_f0', DEFAULT)]:
        if not np.array_equal(scores[ROW[READOUT[MAIN, policy]]], scores[ROW[reference]]):
            raise ValueError('changed crossed score track')
    shared = diag['shared']
    if (not 0 <= shared['iterations'] <= 500 or not 0 <= shared['residual'] <= 1e-12
            or not 0 <= shared['gamma'] <= 3 or not 0 <= shared['rho'] <= 2):
        raise ValueError('invalid shared propagation')
    main = diag['main']
    if (len(diag['diffusion']) != len(CONFIGS) or main['k0'] != hard[ROW[DEFAULT]].sum()
            or main['base_k0'] != hard[ROW[BASE]].sum() or not 0 <= main['q_eff'] <= 2
            or main['gamma'] != diag['diffusion'][DEFAULT]['gamma']
            or main['k0_tie'] != diag['diffusion'][DEFAULT]['k0_tie']
            or not 0 <= main['zero_supported_fraction'] <= 1
            or not 0 <= main['mean_supported_roles'] <= 6):
        raise ValueError('invalid main diagnostics')
