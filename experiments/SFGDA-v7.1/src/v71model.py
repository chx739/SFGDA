"""SFGDA-v7.1 R1. The model adapters have no path to sample files or target labels."""
from hashlib import sha256
from itertools import product
import math
from pathlib import Path

import numpy as np
from scipy.special import expit

from sfgda._arrays import graph_ids
from src.legacy import grid
from v71geometry import Engine, encode, operators, robust_graphs
from v71heads import decode, fit, load_base, predict_heads, validate_aux


PLAN = grid.parse((Path(__file__).resolve().parents[1]/'configs/plan.json').read_bytes())
KEYS = tuple(PLAN['keys'])
ROW = {key: i for i, key in enumerate(KEYS)}
PATHS = ('B', 'TIE', 'FLOOR', 'R')
# Radius is an exact integer percentage. Only the first three heads enter the grid.
GRID = tuple(product(range(3), (.25, .5), (10, 35, 100)))
if (len(ROW) != len(KEYS) or len(KEYS) != 39 or PLAN['primary'] != 'G08'
        or tuple(PLAN['controls']) != KEYS[18:]
        or any(row != dict(id=f'G{i+1:02d}', a=h/2, m=m, c=c/100)
               or row['id'] != KEYS[i]
               for i, (row, (h, m, c)) in enumerate(zip(PLAN['candidates'], GRID, strict=True)))):
    raise ValueError('unexpected registered grid')


def _inputs(graphs):
    graphs = list(graphs)
    ids = graph_ids([g.gid for g in graphs])
    if (np.any(np.diff(ids) <= 0) or len({g.node_labels is None for g in graphs}) != 1
            or any(g.num_nodes < 1 for g in graphs)):
        raise ValueError('expected a nonempty single-modality domain in canonical ID order')
    return graphs, ids, np.array([g.num_nodes for g in graphs], dtype=np.float64)


def fit_aux(graphs, y, base_raw, source, seed, device):
    """Provider only. A canonical parent and four independent designs, one size model."""
    model = load_base(base_raw, source, seed)
    graphs, ids, sizes = _inputs(graphs)
    labels = np.asarray(y)
    if (np.ma.is_masked(y) or labels.shape != ids.shape or labels.dtype.kind not in 'biuf'
            or not np.array_equal(np.unique(labels), [0, 1])):
        raise ValueError('aligned binary source labels with both classes required')
    engine = Engine(source, device)
    clean = robust_graphs(graphs, model.base['input_spec'])
    with np.errstate(over='raise', invalid='raise', divide='raise'):
        blocks, _ = encode(engine, clean, model, target=False)
        raw, diag = fit(engine, model, base_raw, blocks, sizes, labels.astype(np.float64))
    diag['compute'] = engine.receipt()
    return raw, diag


def _logit(p):
    return np.log(p / (1. - p))


def _mean(a):
    return math.fsum(a) / len(a)


def _amount(n, k7, u, v, percent):
    q = k7 / n
    delta = sorted((q, u, v))[1] - q
    sign = 1 if delta > 0. else -1 if delta < 0. else 0
    rounded = math.floor(n*abs(delta) + .5)
    radius = percent*n // 100
    moved = sign * min(rounded, radius)
    return k7 + moved, dict(moved=moved, saturated=rounded > radius,
                            at_radius=abs(moved) == radius, same_side=sign != 0,
                            round_zero=sign != 0 and rounded == 0)


def _gate(U, V):
    # Same open half-line, including neither signed zero. No product overflow/underflow.
    agree = ((U > 0.) & (V > 0.)) | ((U < 0.) & (V < 0.))
    a, b = np.abs(U), np.abs(V)
    return np.divide(2.*np.minimum(a, b), a+b, out=np.zeros_like(V), where=agree)


def _decide(ids, scores, k):
    if type(k) is not int or not 0 <= k <= len(ids):
        raise ValueError('invalid requested positive count')
    order = np.lexsort((ids, -scores))
    hard = np.zeros(len(ids), np.uint8)
    hard[order[:k]] = 1
    tie = bool(0 < k < len(ids) and scores[order[k-1]] == scores[order[k]])
    return hard, tie


def _readouts(ids, f, paths, trace):
    """Deterministic decision layer, used before sealing and again by the coordinator.

    trace = f_raw, p[0:4], size probability, Sh[0:4]. Robust f and the four
    propagated paths already have their own continuous rows in the score matrix.
    """
    n = len(ids)
    f_raw, p, size_p, sh = trace[0], trace[1:5], trace[5], trace[6:]
    if (not np.isfinite(trace).all() or np.any((p < .01) | (p > .99))
            or np.any((size_p < 0.) | (size_p > 1.))):
        raise ValueError('invalid replay quantities')
    h = _logit(p)
    U, V = paths['R'] - f, sh - h
    gates = _gate(U, V)
    u = [_mean(row) for row in p]
    v = _mean(size_p)
    k_raw, k7 = int((f_raw >= 0.).sum()), int((f >= 0.).sum())
    main, diag = _amount(n, k7, u[1], v, 35)
    tracks, counts = dict(paths), dict(B=k_raw, TIE=k_raw, FLOOR=k7, R=k7)
    ranks, shifts = {}, {}
    for j in range(4):
        for m in ((.25, .5) if j < 3 else (.25,)):
            ranks[j, m] = (1.-m)*f + m*h[j]
            shifts[j, m] = (1.-m)*U + m*V[j]
    for i, (j, m, percent) in enumerate(GRID):
        key = KEYS[i]
        tracks[key] = ranks[j, m] + gates[j]*shifts[j, m]
        counts[key] = _amount(n, k7, u[j], v, percent)[0]

    primary = tracks['G08']
    tracks.update(R_K=paths['R'], B_K=paths['B'], P_RK=primary, P_BK=primary,
                  SOFT=primary, AUX=primary, SIZE=primary, ZERO=primary, F=f, H=h[1],
                  NONE=ranks[1, .25], HALF=ranks[1, .25]+.5*shifts[1, .25],
                  FULL=ranks[1, .25]+shifts[1, .25],
                  PHI=ranks[3, .25]+gates[3]*shifts[3, .25],
                  NONE_A0=ranks[0, .25], NONE_A1=ranks[2, .25], NONE_PHI=ranks[3, .25])
    counts.update(R_K=main, B_K=main, P_RK=k7, P_BK=k_raw,
                  SOFT=math.floor(n*_mean(expit(f))+.5), AUX=math.floor(n*u[1]+.5),
                  SIZE=math.floor(n*v+.5), PHI=_amount(n, k7, u[3], v, 35)[0],
                  NONE=main, HALF=main, FULL=main, NONE_A0=main, NONE_A1=main, NONE_PHI=main)
    for key in ('ZERO', 'F', 'H'):
        counts[key] = int((tracks[key] >= 0.).sum())
    if set(tracks) != set(KEYS) or set(counts) != set(KEYS):
        raise ValueError('incomplete readout roster')
    scores = np.stack([tracks[key] for key in KEYS])
    if not np.isfinite(scores).all():
        raise FloatingPointError('nonfinite scores')
    hard, ties = np.empty(scores.shape, np.uint8), {}
    for key, i in ROW.items():
        hard[i], ties[key] = _decide(ids, scores[i], counts[key])
        if key in ('ZERO', 'F', 'H') and not np.array_equal(hard[i], scores[i] >= 0.):
            raise ValueError('threshold and ordered decision disagree')

    gate = gates[1]
    quartiles = np.quantile(gate, [.25, .5, .75]).tolist()
    diag.update(counts=counts, boundary_ties=ties, u=u[1], v=v, q=k7/n,
                clip_rate=_mean((p[1] == .01) | (p[1] == .99)),
                u_rms=math.sqrt(_mean(U**2)), v_rms=math.sqrt(_mean(V[1]**2)),
                uv_agree=_mean(gate > 0.), gate_mean=_mean(gate),
                gate_zero=_mean(gate == 0.), gate_one=_mean(gate == 1.),
                gate_q25=quartiles[0], gate_q50=quartiles[1], gate_q75=quartiles[2],
                trace_sha256=sha256(trace.tobytes()).hexdigest())
    return scores, hard, diag


def _path(engine, model, graphs, ids, sizes, heads):
    blocks, (f0, f, t) = encode(engine, graphs, model, target=True)
    exact, stable = operators(engine, model, ids, blocks[1], f0, t)
    sx, ss = exact.forward(f), stable.forward(f)
    extras = None
    if heads is not None:
        p, size_p = predict_heads(engine, heads, blocks, sizes)
        # Independent calls retain the first accepted Jacobi iterate per RHS.
        sh = np.stack([stable.forward(h) for h in _logit(p)])
        extras = p, size_p, sh
    return f, sx, ss, exact.diagnostics(), stable.diagnostics(), extras


def predict(graphs, base_raw, aux_raw, source, seed, device):
    """K=0. Only the frozen pair and the current unsupervised domain enter this call."""
    model = load_base(base_raw, source, seed)
    heads = decode(aux_raw, model, base_raw)
    graphs, ids, sizes = _inputs(graphs)
    engine = Engine(source, device)
    clean = robust_graphs(graphs, model.base['input_spec'])
    with np.errstate(over='raise', invalid='raise', divide='raise'):
        robust = _path(engine, model, clean, ids, sizes, heads)
        f, floor, r, floor_log, r_log, (p, size_p, sh) = robust
        original = robust if clean is graphs else _path(engine, model, graphs, ids, sizes, None)
        raw, b, tie, b_log, tie_log, _ = original
        trace = np.vstack((raw, p, size_p, sh))
        scores, hard, diag = _readouts(ids, f, dict(B=b, TIE=tie, FLOOR=floor, R=r), trace)
    diag.update(compute=engine.receipt(), reused=clean is graphs,
                propagation=dict(B=b_log, TIE=tie_log, FLOOR=floor_log, R=r_log))
    return dict(ids=ids, keys=np.array(KEYS), scores=scores, hard=hard, trace=trace), diag


def replay(arrays, diag):
    """Reconstruct all scores implied by the sealed trajectories and every hard decision."""
    if set(arrays) != {'ids', 'scores', 'hard', 'keys', 'trace'}:
        raise ValueError('unexpected blind output fields')
    ids = graph_ids(arrays['ids'])
    n = len(ids)
    schema = dict(ids=((n,), np.int64), scores=((39, n), np.float64),
                  hard=((39, n), np.uint8), keys=((39,), np.array(KEYS).dtype),
                  trace=((10, n), np.float64))
    for name, (shape, dtype) in schema.items():
        value = arrays[name]
        if (type(value) is not np.ndarray or value.shape != shape or value.dtype != dtype
                or value.dtype.metadata):
            raise ValueError('noncanonical replay tensor')
    scores, hard, trace = arrays['scores'], arrays['hard'], arrays['trace']
    if (np.any(np.diff(ids) <= 0) or not np.array_equal(arrays['keys'], np.array(KEYS))
            or not np.isfinite(scores).all() or np.any(hard > 1)):
        raise ValueError('invalid keys, IDs, scores or decisions')
    paths = {key: scores[ROW[key]] for key in PATHS}
    with np.errstate(over='raise', invalid='raise', divide='raise'):
        rebuilt, decisions, expected = _readouts(ids, scores[ROW['F']], paths, trace)
    if (rebuilt.tobytes() != scores.tobytes() or not np.array_equal(decisions, hard)
            or grid.ascii_json(expected) != grid.ascii_json({key: diag[key] for key in expected})):
        raise ValueError('replay failed for a score, gate, count, cutoff, tie or decision')
    if type(diag['reused']) is not bool or set(diag['propagation']) != set(PATHS):
        raise ValueError('unexpected path metadata')
    if diag['reused']:
        for left, right in ((trace[0], scores[ROW['F']]), (paths['B'], paths['FLOOR']),
                            (paths['TIE'], paths['R'])):
            if left.tobytes() != right.tobytes():
                raise ValueError('inconsistent shared inputs')
    for log in diag['propagation'].values():
        if (not 0 <= log['gamma'] <= 3 or not 0 <= log['rho'] <= 2
                or type(log['iterations']) is not int or not 0 <= log['iterations'] <= 500
                or not 0 <= log['residual'] <= 1e-12):
            raise ValueError('invalid propagation evidence')
