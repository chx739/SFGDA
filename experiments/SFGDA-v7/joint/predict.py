"""One blind transfer on one target batch, using the archived full inference kernels."""
import numpy as np

from sfgda._arrays import graph_ids
from historical import v31, v4, v5, v6, v6_grid
from joint_roster import BY_KEY, GROUPS, HIST, ROW, ROWS, TRACK, TRACKS
import transport


def _evidence(info):
    if info is None:
        return -1., -1., 0., 0.
    return (info['gamma'], -1. if info['rho'] is None else info['rho'],
            info['iterations'], info['residual'])


def _node(graphs, ids, three, scores, hard, diffusion):
    if set(three) != set(v31.MODELS):
        raise ValueError('unexpected V3.1 model roster')
    for model in v31.MODELS:
        result, diag = v31.infer(three[model], graphs, phase=1)
        native = v31.variants(model, phase=1)
        if (not np.array_equal(result['ids'], ids)
                or not np.array_equal(result['names'], tuple(native))):
            raise ValueError('misaligned V3.1 predictions')
        for key, score in zip(native.values(), result['scores'], strict=True):
            name = BY_KEY['v3.1', (model, *key)]
            info = None if key == v31.FROZEN else diag[v31.grid_name(key)]
            scores[TRACK[name]] = score
            diffusion[TRACK[name]] = _evidence(info)
            hard[ROW[name]] = score >= 0.


def _cut(graphs, ids, base, params, corners, scores, hard, diffusion):
    # Retain both version identities. A common source model is never sufficient
    # evidence by itself that the two frozen and propagated tracks agree.
    f, g, W, order, info = v4.base.base_forward(base, graphs)
    if (not np.array_equal(order, ids) or not np.array_equal(f, scores[TRACK['V31-0005']])
            or not np.array_equal(g, scores[TRACK['V31-0021']])):
        raise ValueError('V3.1 and V4 ranking mismatch')
    scores[TRACK['V4-0003']] = f
    scores[TRACK['V4-0012']] = g
    diffusion[TRACK['V4-0003']] = _evidence(None)
    diffusion[TRACK['V4-0012']] = _evidence(info)
    decisions, gains = transport.v4_rows(ids, f, g, W, base, params, corners)
    hard[[ROW[k] for k in GROUPS['v4']]] = decisions
    return W, gains


def _edge(graphs, ids, version, packages, module, layout, scores, hard, diffusion):
    names = GROUPS[version]
    keys = tuple(ROWS[k].key for k in names)
    models, tracks, index = layout(keys)
    offset = TRACK[names[0]]
    if (set(packages) != set(models)
            or not np.array_equal(index + offset, [TRACK[k] for k in names])
            or TRACKS[offset:offset+len(tracks)] != tuple((version, tr) for tr in tracks)):
        raise ValueError('inconsistent edge configuration')
    out, diag = module.infer(packages, graphs, keys)
    if (not np.array_equal(out['ids'], ids) or not np.array_equal(out['track_index'], index)
            or out['scores'].shape != (len(tracks), len(ids)) or out['scores'].dtype != np.float64
            or not np.array_equal(out['shape'], (len(keys), len(ids)))
            or out['hard'].shape != (len(keys), (len(ids)+7)//8) or out['bitorder'] != 'little'
            or len(diag['diffusion']) != len(tracks)):
        raise ValueError('misaligned edge predictions')
    scores[offset:offset+len(tracks)] = out['scores']
    diffusion[offset:offset+len(tracks)] = [_evidence(info) for info in diag['diffusion']]
    hard[ROW[names[0]]:ROW[names[-1]]+1] = np.unpackbits(
        out['hard'], axis=1, count=len(ids), bitorder='little')


def infer(graphs, models):
    """Materialize only one version's feature bank at a time, never the parent predictions."""
    graphs = v4.base.ordered(graphs)
    ids = graph_ids([g.gid for g in graphs])
    three, base, controls, corners, five, six = models
    scores = np.full((len(TRACKS), len(ids)), np.nan)
    hard = np.full((len(HIST), len(ids)), 2, dtype=np.uint8)
    diffusion = np.full((len(TRACKS), 4), np.nan)
    _node(graphs, ids, three, scores, hard, diffusion)
    W, gain = _cut(graphs, ids, base, controls, corners, scores, hard, diffusion)
    _edge(graphs, ids, 'v5', five, v5, v5.layout, scores, hard, diffusion)
    _edge(graphs, ids, 'v6', six, v6, v6_grid.layout, scores, hard, diffusion)
    return ids, scores, hard, diffusion, W, gain


def predict(graphs, models, out):
    """The caller supplies only a checked delivery, current graphs and an exclusive output."""
    return transport.save(out, *infer(graphs, models))
