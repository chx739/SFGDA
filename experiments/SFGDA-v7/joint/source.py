"""Joint historical source provider. Only train() and its helpers use labels."""
from itertools import groupby, product
import math
import struct

import numpy as np

from sfgda._arrays import checked_bytes, graph_ids
from historical import v31, v31_solver, v4, v5, v6_grid, v6_models
import linear

# V4 supplies the full-support V3.1 main weights. The other two V3.1
# models and the original V4 controls keep their native framing.
MODEL_FILES = ('v4-base.bin', 'v4-controls.bin', 'v31-narrow.bin', 'v31-linear.bin',
               'v4-corners.bin', 'v5-model.bin', 'v5-controls.bin',
               'v6-model.bin', 'v6-controls.bin')
CORNERS = tuple(product(('cut',), ('0.10', '0.40'), ('0.001', '0.1')))
V5_KEYS, V6_KEYS = tuple(v5.ALL_KEYS), tuple(v6_grid.ALL_KEYS)
FIVE = tuple(v5.layout(V5_KEYS)[0])
SIX = tuple(v6_grid.layout(V6_KEYS)[0])
# Preserve native reductions for all named V6.1 sources, V5's node-only
# ablation and the V6 rank-22 base independently fitted in the V7 run.
NATIVE5 = {v5.BASE, v5.MAIN, v5.ALIASES['ctrl_mod_deg_k0'][:4], ('mod_deg', 24, '1.0', '2.0')}
NATIVE6 = {v6_grid.MAIN, (9, 8, 1., 4.)}
if (len(FIVE) != 76 or len(SIX) != 28 or not NATIVE5.issubset(FIVE)
        or not NATIVE6.issubset(SIX) or v4.base.RANKING not in v31.GRID
        or v4.base.BANDS != v31.ft.BANDS[v31.MAIN] or v4.base.TARGET != v31.ft.TARGET
        or v4.base.LAM != v31_solver.LAM):
    raise RuntimeError('inconsistent historical specifications')


def _corner_header(source, seed, pins):
    return v31.ascii_json(dict(schema='v4-corners-1', source=source, seed=seed,
                               parents=pins, keys=CORNERS, dtype='<f8',
                               shape=[len(CORNERS), v4.cut.DIM]))


def _write(path, data):
    with path.open('xb') as stream:
        stream.write(data)


def _load_corners(folder, pins, source, seed):
    raw = checked_bytes(folder / MODEL_FILES[4], pins[4])
    header, sep, body = raw.partition(b'\n')
    if (not sep or header != _corner_header(source, seed, pins[:4])
            or len(body) != 8*len(CORNERS)*v4.cut.DIM):
        raise ValueError('invalid corner frame')
    rows = np.frombuffer(body, dtype='<f8').reshape(len(CORNERS), v4.cut.DIM)
    if not np.isfinite(rows).all():
        raise ValueError('invalid corner parameters')
    return {key: row.copy() for key, row in zip(CORNERS, rows, strict=True)}


# A QP consumes the indicated existing curve. The four new heads have
# distinct (radius, ridge) identities. For a given radius, only ridge changes.
QPS = {
    v4.DEFAULT: (v4.DEFAULT, v4.cut.RIDGE),
    'ctrl_nograph': (v4.DEFAULT, v4.cut.RIDGE),
    'ctrl_random_only': (v4.DEFAULT, v4.cut.RIDGE),
    **{name: (name, v4.cut.RIDGE) for name in ('ctrl_with_internal', 'ctrl_perm_graph', *v4.RADII)},
    **{name: (v4.DEFAULT, ridge) for name, ridge in v4.RIDGES.items()},
    **{'/'.join(key): ('sens_alpha_'+key[1], float(key[2])) for key in CORNERS},
}
CALIBRATION = ('oof_threshold', 'platt', 'isotonic', 'pointwise_lr')
FAMILIES = ('random', 'nodes', 'mean_degree', 'random_4202', 'random_4203')


def _uses(name, family):
    if name == 'ctrl_random_only':
        return family.startswith('random')
    return not family.startswith('random_')


def _cut_models(graphs, y, seed, kind):
    episodes, folds = [], []
    for split in v4.folds(graphs, seed, phase=1):
        episode, record = v4.simulate(graphs, y, seed, kind, 1, split)
        if episode is not None:
            record['curve_counts'] = {k: len(c.cuts) for k, c in episode.curves.items()}
            episodes.append(episode)
        folds.append(record)
    main = [e for e in episodes if _uses(v4.DEFAULT, e.family)]
    params = v4.calibrate(main)
    params['ctrl_mse'] = v4.mse_fit([e.pair() for e in main])
    heads = {name: 'solved' if main else 'identity_no_oof' for name in CALIBRATION}
    heads['ctrl_mse'] = 'solved'
    results, degenerate = {}, []
    for name, (curve, ridge) in QPS.items():
        pairs = [e.pair(curve) for e in episodes if _uses(name, e.family)]
        alpha = v4.RADII.get(curve, v4.cut.ALPHA)
        if any(len(c.cuts) > 1 for c, _ in pairs):
            results[name] = v4.cut.fit(pairs, alpha=alpha, ridge=ridge, graph=name != 'ctrl_nograph')
            heads[name] = 'solved'
        else:
            results[name] = np.zeros(v4.cut.DIM)
            heads[name] = 'zero_no_cut'
            degenerate.append(name)
    theta = results.pop(v4.DEFAULT)
    corners = np.stack([results.pop('/'.join(k)) for k in CORNERS])
    controls = dict(schema_version=v4.base.CTRL_SCHEMA, **params, **results)
    controls['sha256_manifest'] = v4.base.manifest(controls)
    v4.base.validate_controls(controls, phase=1)
    base, fit = v4.base.base_fit(graphs, y, seed, kind, theta)
    logs = dict(folds=folds, skipped=len(folds)-len(episodes), heads=heads, degenerate=degenerate,
                full=[dict(key=v31.MAIN, **fit)], isotonic_knots=len(controls['isotonic']))
    return base, controls, corners, logs


def _train_nodes(graphs, y, seed, kind, source, out):
    base, controls, corners, logs = _cut_models(graphs, y, seed, kind)
    pins = [v4.base.save_package(out / MODEL_FILES[0], base),
            v4.base.save_controls(out / MODEL_FILES[1], controls, phase=1)]
    spec = v31.ft.prep.fit(graphs, kind)
    if v31.ascii_json(spec) != v31.ascii_json(base['input_spec']):
        raise ValueError('V3.1/V4 support mismatch')
    for name, path in zip((v31.NARROW, v31.LINEAR), MODEL_FILES[2:4], strict=True):
        X, encoder = v31.ft.source_features(graphs, spec, name, seed)
        w, b, fit = v31_solver.fit(X, y)
        del X
        model = v31.package(name, seed, spec, encoder, w, b)
        pins.append(v31.save_package(out / path, model))
        logs['full'].append(dict(key=name, **fit))
    _write(out / MODEL_FILES[4], _corner_header(source, seed, pins) + b'\n'
           + corners.astype('<f8', copy=False).tobytes())
    return logs


def _edge_blob(module, key, a, spec, encoder, source, seed, width, w, b):
    edge = dict(zip(module.SPEC['edge_spec_fields'], (*key, a), strict=True))
    pkg = dict(schema_version=module.SPEC['schema_version'], model_key=key, input_spec=spec,
               encoder_spec=encoder, rff_spec=module.RFF, edge_spec=edge, primal_w=w[:width],
               primal_b=b, edge_svec_B=a*w[width:], config=dict(source=source, seed=seed),
               sha256_manifest=None)
    return module.pack(pkg)


def _train_edges(module, graphs, y, seed, kind, source, out, paths):
    five = module is v5
    models, native = (FIVE, NATIVE5) if five else (SIX, NATIVE6)
    spec = module.prep.fit(graphs, kind)
    # V6 must see every projection pair, even for the standalone rank-22 comparison.
    prefixes = {key[:2] if five else key[:3] for key in models}
    x, edges, encoder = module.ft.encode(graphs, spec, seed, prefixes)[:3]
    logs = []
    with (out / paths[1]).open('xb') as controls:
        for prefix, group in groupby(models, key=lambda k: k[:3]):
            keys = tuple(group)
            c = edges[prefix[:2] if five else prefix]
            a = module.ft.alpha(x, c, prefix[2]) if five else module.ft.alpha(x, c)
            X = np.hstack((x, a*c))
            for key, w, b, fit in linear.fit_group(module.logreg_solver, X, y, keys, native):
                blob = _edge_blob(module, key, a, spec, encoder, source, seed, x.shape[1], w, b)
                if key == module.MAIN:
                    _write(out / paths[0], blob)
                else:
                    controls.write(struct.pack('<Q', len(blob)))
                    controls.write(blob)
                logs.append(dict(key=key, alpha=a, **fit))
            del X, c
            if not five:
                del edges[prefix]
    return logs


def train(graphs, y, seed, kind, source, out):
    graphs = list(graphs)
    ids = graph_ids([g.gid for g in graphs])
    if (len(ids) < 5 or np.any(ids[1:] <= ids[:-1]) or type(seed) is not int
            or seed not in range(5) or type(source) is not str or not source or np.ma.is_masked(y)):
        raise ValueError('invalid source identity or order')
    y = np.asarray(y)
    if y.dtype.kind not in 'biuf' or y.shape != ids.shape or not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError('canonical binary labels and both source classes required')
    y = y.astype(np.int64, copy=False)
    logs = _train_nodes(graphs, y, seed, kind, source, out)
    for module, paths in ((v5, MODEL_FILES[5:7]), (v6_models, MODEL_FILES[7:])):
        logs['full'].extend(_train_edges(module, graphs, y, seed, kind, source, out, paths))
    logs['fits'] = len(logs['full']) + len(logs['folds']) - logs['skipped']
    return logs


class _Delivery:
    """Map each pair of native filenames into the flat handoff directory."""
    def __init__(self, folder, names):
        self.paths = {'model.bin': folder / names[0], 'controls.bin': folder / names[1]}

    def __truediv__(self, name):
        return self.paths[name]


def load_models(folder, pins, source, seed):
    if (len(pins) != len(MODEL_FILES) or type(seed) is not int or seed not in range(5)
            or type(source) is not str or not source):
        raise ValueError('invalid delivery identity')
    base = v4.base.load_package(folder / MODEL_FILES[0], pins[0])
    controls = v4.base.load_controls(folder / MODEL_FILES[1], pins[1], phase=1)
    spec, enc = base['input_spec'], base['encoder_spec']
    three = {
        v31.MAIN: v31.package(v31.MAIN, seed, spec, enc, base['primal_w'], base['primal_b']),
        v31.NARROW: v31.load_package(folder / MODEL_FILES[2], pins[2]),
        v31.LINEAR: v31.load_package(folder / MODEL_FILES[3], pins[3]),
    }
    corners = _load_corners(folder, pins, source, seed)
    five = v5.load_models(_Delivery(folder, MODEL_FILES[5:7]), pins[5:7], V5_KEYS, source, seed)
    six = v6_models.load_models(_Delivery(folder, MODEL_FILES[7:]), pins[7:], V6_KEYS, source, seed)
    if (base['config']['seed'] != seed or any(pkg['model_id'] != key for key, pkg in three.items())
            or any(v31.ascii_json(pkg['input_spec']) != v31.ascii_json(spec)
                   for pkg in (*three.values(), five[v5.MAIN], six[v6_grid.MAIN]))
            or any(v31.ascii_json(pkg['encoder_spec']) != v31.ascii_json(enc)
                   for pkg in (three[v31.NARROW], five[v5.MAIN], six[v6_grid.MAIN]))
            or v31.ascii_json(three[v31.LINEAR]['target_encoder_spec'])
               != v31.ascii_json({k: v for k, v in enc.items() if k != 'med_ds'})):
        raise ValueError('inconsistent source encoders')
    return three, base, controls, corners, five, six


def _check_fit(fit):
    if (type(fit['updates']) is not int or not 0 <= fit['updates'] <= 100
            or fit['updates'] != len(fit['halvings'])
            or any(type(i) is not int or not 0 <= i <= 30 for i in fit['halvings'])
            or not 0 <= fit['grad_inf'] <= 1e-10 or not 0 <= fit['max_block_residual'] <= 1e-6
            or not 0 <= fit['objective'] < math.inf or fit['branch'] not in ('primal', 'woodbury')):
        raise ValueError('invalid logistic convergence evidence')


def _check_folds(folds, n):
    skipped = 0
    expected = product(FAMILIES, range(5))
    for item, (family, j) in zip(folds, expected, strict=True):
        hold = n//5 + int(j < n % 5)
        if (item['family'], item['fold'], item['support'], item['hold']) != (family, j, n-hold, hold):
            raise ValueError('invalid source fold')
        if 'skipped' in item:
            if (item['skipped'] != 'single_class_support'
                    or set(item) != {'family', 'fold', 'support', 'hold', 'skipped'}):
                raise ValueError('invalid skipped source fold')
            skipped += 1
            continue
        _check_fit(item['convergence'])
        diag = item['diffusion']
        if (not 0 <= item['convergence']['margin_rms'] < math.inf
                or type(diag['iterations']) is not int or not 0 <= diag['iterations'] <= 500
                or not 0 <= diag['residual'] <= 1e-12 or not 0 <= diag['rho'] <= 2
                or not 0 <= diag['gamma'] <= 3):
            raise ValueError('invalid source fold propagation')
        keys = {v4.DEFAULT}
        if not family.startswith('random_'):
            keys.update(('ctrl_with_internal', 'ctrl_perm_graph', *v4.RADII))
        counts = item['curve_counts']
        if set(counts) != keys or counts[v4.DEFAULT] != item['candidates']:
            raise ValueError('invalid source curve roster')
        for key, count in counts.items():
            cap = math.floor(hold*v4.RADII.get(key, v4.cut.ALPHA))
            if type(count) is not int or not 1 <= count <= min(hold+1, 2*cap+1):
                raise ValueError('invalid cut count')
    return skipped


def _check_heads(logs, base, controls, corners):
    active = [f for f in logs['folds'] if 'skipped' not in f]
    main = any(_uses(v4.DEFAULT, f['family']) for f in active)
    heads = {name: 'solved' if main else 'identity_no_oof' for name in CALIBRATION}
    heads['ctrl_mse'] = 'solved'
    weights = {v4.DEFAULT: base['cut_theta'], **controls,
               **{'/'.join(k): v for k, v in corners.items()}}
    degenerate = []
    for name, (curve, _) in QPS.items():
        live = any(f['curve_counts'][curve] > 1 for f in active if _uses(name, f['family']))
        heads[name] = 'solved' if live else 'zero_no_cut'
        if not live:
            degenerate.append(name)
            if np.any(weights[name]):
                raise ValueError('nonzero degenerate head')
    if (logs['heads'] != heads or logs['degenerate'] != degenerate
            or logs['isotonic_knots'] != len(controls['isotonic'])):
        raise ValueError('invalid cut or calibration receipt')


def _check_edge_fit(fit, key, pkg, native, n):
    _check_fit(fit)
    p = len(pkg['primal_w']) + len(pkg['edge_svec_B'])
    cached = key not in native and linear.prefer_gram(n, p)
    fallback = fit['fallback']
    if fallback is not None:
        if (not cached or set(fallback) != {'error', 'updates', 'reason'}
                or fallback['reason'] not in ('factorization', 'arithmetic', *linear.FAILURES.values())
                or fallback['error'] not in ('ArithmeticError', 'FloatingPointError', 'LinAlgError',
                                              'OverflowError', 'ZeroDivisionError')
                or type(fallback['updates']) is not int or not 0 <= fallback['updates'] <= 100):
            raise ValueError('invalid native fallback')
        cached = False
    if (v31.ascii_json(fit['key']) != v31.ascii_json(key)
            or fit['alpha'] != pkg['edge_spec']['alpha_effective']
            or fit['backend'] != ('gram' if cached else 'native')
            or fit['branch'] != ('woodbury' if cached or p > n else 'primal')):
        raise ValueError('unbound edge fit')


def validate_logs(logs, packages, kind, n):
    three, base, controls, corners, five, six = packages
    if (n < 5 or base['input_spec']['kind'] != kind or set(three) != set(v31.MODELS)
            or set(corners) != set(CORNERS) or set(five) != set(FIVE) or set(six) != set(SIX)
            or len(logs['full']) != 107 or len(logs['folds']) != 25):
        raise ValueError('invalid historical source roster')
    for key, fit in zip(v31.MODELS, logs['full'][:3], strict=True):
        _check_fit(fit)
        if (fit['key'] != key or fit['branch'] !=
                ('primal' if len(three[key]['primal_w']) <= n else 'woodbury')):
            raise ValueError('unbound node fit')
    expected = [(key, bank[key], native) for keys, bank, native in
                ((FIVE, five, NATIVE5), (SIX, six, NATIVE6)) for key in keys]
    for fit, (key, pkg, native) in zip(logs['full'][3:], expected, strict=True):
        _check_edge_fit(fit, key, pkg, native, n)
    skipped = _check_folds(logs['folds'], n)
    if (logs['fits'] != 132-skipped or logs['skipped'] != skipped
            or not 0 <= logs['full'][0]['margin_rms'] < math.inf):
        raise ValueError('invalid source fit count or full-support margin')
    _check_heads(logs, base, controls, corners)
