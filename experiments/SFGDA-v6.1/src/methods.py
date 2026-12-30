"""Frozen cross-version comparison. Only train() receives source labels."""
from importlib import import_module
import math
from pathlib import Path
import sys
from types import ModuleType

import numpy as np


def _kernel(version, module):
    """Bind relative imports inside each historical src tree before confinement."""
    folder = Path(__file__).resolve().parents[2] / ('SFGDA-v' + version) / 'src'
    namespace = '_sfgda61_v' + version.replace('.', '_')
    package = ModuleType(namespace)
    package.__path__ = [str(folder)]
    current = sys.modules.setdefault(namespace, package)
    if current.__path__ != package.__path__:
        raise ImportError('historical namespace collision')
    return import_module('.' + module, namespace)


v31 = _kernel('3.1', 'specrff_adapt')
v4 = _kernel('4', 'controls')
v5 = _kernel('5', 'edge_adapt')
v6 = _kernel('6', 'edge_adapt')
v6_models = _kernel('6', 'models')
v6_grid = _kernel('6', 'grid')

MODEL_FILES = ('base.bin', 'v5-model.bin', 'v5-controls.bin', 'v6-model.bin', 'v6-controls.bin')
V5_BEST = ('mod_deg', 24, '1.0', '2.0', 'rff4_edge_M', '1.0', 'bounded_1',
           10, 'cos2', 'rw_ray_2.0', 'fixed_k0')
V6_BEST = (9, 8, 1.0, 4.0, 'shared', 4, 10, 4.0, 'fixed_k0')


def _frozen5(key):
    return (*key[:4], 'none', '0.0', 'none', 0, 'none', 'none_0.0', 'zero_thresh')


V5_RELEASE = v5.ALIASES['ctrl_mod_deg_k0']
V5_ROWS = {
    'V5_frozen': _frozen5(v5.DEFAULT),
    'V5_default': v5.DEFAULT,
    'V5_release_frozen': _frozen5(V5_RELEASE),
    'V5_release': V5_RELEASE,
    'V5_devbest_frozen': _frozen5(V5_BEST),
    'V5_devbest': V5_BEST,
}
V6_ROWS = {
    'V6_frozen': v6_grid.ALIASES['ctrl_frozen'],
    'V6_default': v6_grid.DEFAULT,
    'V6_overlap': v6_grid.ALIASES['ctrl_overlap'],
    'V6_devbest_frozen': (*V6_BEST[:4], 'none', 0, 0, 0., 'zero_thresh'),
    'V6_devbest': V6_BEST,
    'V6_devbest_overlap': (*V6_BEST[:4], 'overlap', *V6_BEST[5:]),
}
KEYS = ('V31_frozen', 'V31_default', 'V31_devbest', 'V4_default', 'V4_fixed_k0',
        *V5_ROWS, *V6_ROWS)
FROZEN_FOR = {
    'V4_fixed_k0': 'V31_frozen',
    'V5_default': 'V5_frozen',
    'V5_release': 'V5_release_frozen',
    'V5_devbest': 'V5_devbest_frozen',
    'V6_default': 'V6_frozen',
    'V6_overlap': 'V6_frozen',
    'V6_devbest': 'V6_devbest_frozen',
    'V6_devbest_overlap': 'V6_devbest_frozen',
}
ZERO_KEYS = tuple(k for k in KEYS if k not in FROZEN_FOR and k != 'V4_default')
FROZEN = ('V31_frozen', 'V5_frozen', 'V5_release_frozen', 'V5_devbest_frozen',
          'V6_frozen', 'V6_devbest_frozen')
V5_KEYS = tuple(V5_ROWS.values())
V6_KEYS = tuple(V6_ROWS.values())
if (not set(V5_KEYS).issubset(v5.ALL_KEYS) or not set(V6_KEYS).issubset(v6_grid.ALL_KEYS)
        or v4.base.RANKING not in v31.GRID):
    raise RuntimeError('unregistered historical key')


def verify_plan(plan):
    settings = {
        'V31_default': v31.DEFAULT,
        'V31_devbest': v4.base.RANKING,
        'V4_default': ('V31_devbest', 'cut_theta', v4.cut.ALPHA, v4.cut.RIDGE),
        'V4_fixed_k0': ('V31_devbest', 'fixed_k0'),
        'V5_default': v5.DEFAULT,
        'V5_release': V5_RELEASE,
        'V5_devbest': V5_BEST,
        'V6_default': v6_grid.DEFAULT,
        'V6_devbest': V6_BEST,
    }
    if (tuple(plan['keys']) != KEYS
            or v31.ascii_json(settings) != v31.ascii_json(plan['fixed_configurations'])):
        raise ValueError('comparison differs from the registered historical settings')
    for shared, control in [('V6_default', 'V6_overlap'), ('V6_devbest', 'V6_devbest_overlap')]:
        key = V6_ROWS[shared]
        if V6_ROWS[control] != (*key[:4], 'overlap', *key[5:]):
            raise ValueError('unmatched overlap comparison')


verify_plan(v31.parse((Path(__file__).resolve().parents[1] / 'configs/plan.json').read_bytes()))


def _fit_base(graphs, y, seed, kind):
    """Use the V4 main 3×5 source-only episodes. No auxiliary calibration heads."""
    pairs, folds = [], []
    for split in v4.folds(graphs, seed, phase=2):
        episode, log = v4.simulate(graphs, y, seed, kind, 2, split)
        folds.append(log)
        if episode is not None:
            pairs.append(episode.pair())
    degenerate = not any(len(curve.cuts) > 1 for curve, gain in pairs)
    theta = np.zeros(v4.cut.DIM) if degenerate else v4.cut.fit(pairs)
    base, fit = v4.base.base_fit(graphs, y, seed, kind, theta)
    return base, dict(folds=folds, skipped=len(folds)-len(pairs), degenerate=degenerate,
                      fits=6+len(pairs), full=[dict(key='base', **fit)])


def train(graphs, y, seed, kind, source, out):
    graphs = list(graphs)
    y = np.asarray(y)
    if (len(graphs) < 5 or y.shape != (len(graphs),) or not np.array_equal(np.unique(y), [0, 1])
            or any(a.gid >= b.gid for a, b in zip(graphs, graphs[1:]))):
        raise ValueError('canonical aligned source with two classes required')
    base, logs = _fit_base(graphs, y, seed, kind)
    v4.base.save_package(out / MODEL_FILES[0], base)
    for module, keys, paths in [(v5, V5_KEYS, MODEL_FILES[1:3]),
                                (v6_models, V6_KEYS, MODEL_FILES[3:])]:
        main, controls, fits = module.train(graphs, y, seed, kind, keys, source)
        logs['full'].extend(fits)
        for filename, blob in zip(paths, (main, controls), strict=True):
            with (out / filename).open('xb') as f:
                f.write(blob)
    return logs


class _Delivery:
    """Resolve the two original model filenames against a version-specific pair."""
    def __init__(self, folder, names):
        self.paths = {'model.bin': folder / names[0], 'controls.bin': folder / names[1]}

    def __truediv__(self, name):
        return self.paths[name]


def load_models(folder, pins, source, seed):
    if len(pins) != len(MODEL_FILES):
        raise ValueError('unexpected delivery roster')
    base = v4.base.load_package(folder / MODEL_FILES[0], pins[0])
    five = v5.load_models(_Delivery(folder, MODEL_FILES[1:3]), pins[1:3], V5_KEYS, source, seed)
    six = v6_models.load_models(_Delivery(folder, MODEL_FILES[3:]), pins[3:], V6_KEYS, source, seed)
    if (base['config']['seed'] != seed
            or any(v31.ascii_json(pkg[k]) != v31.ascii_json(base[k])
                   for pkg in (five[v5.MAIN], six[v6_grid.MAIN])
                   for k in ('input_spec', 'encoder_spec'))):
        raise ValueError('inconsistent source configurations')
    return base, five, six


def model_theta(packages):
    return packages[0]['cut_theta']


def _check_fit(fit):
    if (type(fit['updates']) is not int or not 0 <= fit['updates'] <= 100
            or len(fit['halvings']) != fit['updates']
            or any(type(i) is not int or not 0 <= i <= 30 for i in fit['halvings'])
            or not 0 <= fit['grad_inf'] <= 1e-10 or not 0 <= fit['max_block_residual'] <= 1e-6
            or not math.isfinite(fit['objective']) or fit['branch'] not in ('primal', 'woodbury')):
        raise ValueError('invalid logistic convergence evidence')


def _check_diffusion(info):
    if (type(info['iterations']) is not int or not 0 <= info['iterations'] <= 500
            or not 0 <= info['residual'] <= 1e-12 or not 0 <= info['gamma'] <= 3
            or not 0 <= info['rho'] <= 2):
        raise ValueError('invalid propagation evidence')


def validate_logs(logs, packages, kind, n):
    base, five, six = packages
    if n < 5 or len(logs['full']) != 6 or base['input_spec']['kind'] != kind:
        raise ValueError('invalid source roster')
    for fit in logs['full']:
        _check_fit(fit)
    if logs['full'][0]['key'] != 'base':
        raise ValueError('missing base fit')
    models = [(key, bank[key]) for bank in (five, six) for key in sorted(bank)]
    for fit, (key, pkg) in zip(logs['full'][1:], models, strict=True):
        if tuple(fit['key']) != key or fit['alpha'] != pkg['edge_spec']['alpha_effective']:
            raise ValueError('unbound edge fit')
    skipped, degenerate = 0, True
    expected = [(family, j) for family in ('random', 'nodes', 'mean_degree') for j in range(5)]
    for fold, (family, j) in zip(logs['folds'], expected, strict=True):
        hold = n // 5 + int(j < n % 5)
        if (fold['family'], fold['fold'], fold['support'], fold['hold']) != (family, j, n-hold, hold):
            raise ValueError('invalid out-of-fold split')
        if 'skipped' in fold:
            if fold['skipped'] != 'single_class_support' or 'convergence' in fold:
                raise ValueError('invalid skipped fold')
            skipped += 1
        else:
            _check_fit(fold['convergence'])
            _check_diffusion(fold['diffusion'])
            if not 1 <= fold['candidates'] <= hold+1:
                raise ValueError('invalid cut count')
            degenerate &= fold['candidates'] == 1
    if (logs['fits'] != 21-skipped or logs['skipped'] != skipped
            or logs['degenerate'] != degenerate or (degenerate and np.any(model_theta(packages)))):
        raise ValueError('invalid fit or degeneracy count')


def _ranking(f, embedding, ids, key):
    _, k, power, lap, rule = key
    top = v31.neighbors(embedding, ids)
    W = v31.affinity(top, k, power)
    g, info = v31.smooth(W, f, lap, rule)
    return g, info, W


def _base_predictions(base, graphs, ids, scores, hard, diag):
    """One V3.1 feature pass; V4 changes only the cut on the k10, cos² ranking."""
    phi, embeddings = v31.ft.target_features(
        graphs, base['input_spec'], v31.MAIN, base['encoder_spec'], {'rff_plus_lin', 'rff_only'})
    f = phi @ base['primal_w'] + base['primal_b']
    del phi
    scores['V31_frozen'], hard['V31_frozen'] = f, f >= 0
    g_default, default_info, _ = _ranking(f, embeddings.pop('rff_plus_lin'), ids, v31.DEFAULT)
    g, info, W = _ranking(f, embeddings.pop('rff_only'), ids, v4.base.RANKING)
    scores.update(V31_default=g_default, V31_devbest=g)
    hard.update(V31_default=g_default >= 0, V31_devbest=g >= 0)
    diag['diffusion'].update(V31_default=default_info, V31_devbest=info)

    # W and g now correspond to the V4 ranking. Keep the full legal-cut curve
    # so the independent coordinator can replay the chosen k before scoring.
    curve = v4.cut.curve(f, g, W)
    gains = curve.offset + curve.x @ base['cut_theta']
    k, gain = v4.choose(curve, gains)
    fixed, _ = v5.decision(f, g, ids, 'fixed_k0')
    selected = np.zeros(len(g), bool)
    selected[curve.order[:k]] = True
    hard.update(V4_default=selected, V4_fixed_k0=fixed)
    scores.update(V4_default=g, V4_fixed_k0=g)
    diag['diffusion'].update(V4_default=info, V4_fixed_k0=info)
    diag.update(v4_k=k, v4_k0=int(fixed.sum()), v4_k1=int(curve.base), v4_gain=gain,
                v4_curve=dict(cuts=curve.cuts.tolist(), x=curve.x.tolist(),
                              offset=curve.offset.tolist(), base=int(curve.base)))


def _edge_predictions(module, layout, models, graphs, rows, ids, scores, hard, diag):
    keys = tuple(rows.values())
    out, info = module.infer(models, graphs, keys)
    index = layout(keys)[2]
    if not np.array_equal(ids, out['ids']) or not np.array_equal(index, out['track_index']):
        raise ValueError('misaligned native prediction')
    bits = np.unpackbits(out['hard'], axis=1, count=len(ids), bitorder='little')
    for name, track, row in zip(rows, index, bits, strict=True):
        scores[name] = out['scores'][track]
        hard[name] = row
        if name not in FROZEN:
            diag['diffusion'][name] = info['diffusion'][track]
    return info


def infer(packages, graphs):
    base, five, six = packages
    graphs = v4.base.ordered(graphs)
    ids = np.array([g.gid for g in graphs], dtype=np.int64)
    scores, hard, diag = {}, {}, {'diffusion': {}}
    _base_predictions(base, graphs, ids, scores, hard, diag)
    _edge_predictions(v5, v5.layout, five, graphs, V5_ROWS, ids, scores, hard, diag)
    info = _edge_predictions(v6, v6_grid.layout, six, graphs, V6_ROWS, ids, scores, hard, diag)
    diag['v6_main'] = info['main']
    validate_diag(diag, len(ids))
    arrays = dict(ids=ids, scores=np.stack([scores[k] for k in KEYS]),
                  hard=np.stack([hard[k] for k in KEYS]).astype(np.uint8))
    if not np.isfinite(arrays['scores']).all():
        raise ValueError('nonfinite margins')
    return arrays, diag


def validate_diag(diag, n):
    if set(diag['diffusion']) != set(KEYS).difference(FROZEN):
        raise ValueError('incomplete propagation evidence')
    for info in diag['diffusion'].values():
        _check_diffusion(info)
    if (any(type(diag[key]) is not int or not 0 <= diag[key] <= n
            for key in ('v4_k', 'v4_k0', 'v4_k1')) or not math.isfinite(diag['v4_gain'])
            or abs(diag['v4_k'] - diag['v4_k1']) > math.floor(.2*n)):
        raise ValueError('invalid V4 cut receipt')
    main = diag['v6_main']
    if (main['gamma'] != diag['diffusion']['V6_default']['gamma']
            or not 0 <= main['mean_overlap'] <= 1+1e-12
            or not 0 <= main['zero_overlap_fraction'] <= 1
            or not 0 <= main['k0'] <= n):
        raise ValueError('invalid V6 diagnosis')
