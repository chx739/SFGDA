"""Closed parameter handoff and label-free sparse SpecRFF adaptation."""
from collections import defaultdict
import hashlib
from itertools import product
import json
import math
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from sfgda._arrays import checked_bytes, graph_ids
from . import features as ft
from .features import MAIN, LINEAR, NARROW, MODELS
from .preprocessing import validate_spec

SCHEMA = 'sfgda_v31_pkg_v1'
FROZEN = ('none', 0, 'none', 'none', '0.0')
DEFAULT = ('rff_plus_lin', 15, 'cos1', 'rw', 'ray_2.0')
RULES = [('rw', g) for g in ('0.25', '0.5', '1.0', '2.0', '4.0', 'ray_1.0',
                              'ray_2.0', 'ray_3.0')] + [('sym', '1.0')]
GRID = tuple(sorted([FROZEN]+[(mode, k, power, lap, gamma)
                             for mode, k, power, (lap, gamma) in product(
                                 ('rff_only', 'rff_plus_lin'), (10, 15, 25), ('cos1', 'cos2'), RULES)]))
ALIASES = {
    'V31_default': (MAIN, DEFAULT),
    'ctrl_frozen_specrff': (MAIN, FROZEN),
    'ctrl_sym_laplacian': (MAIN, (*DEFAULT[:3], 'sym', '1.0')),
    'ctrl_fixed_gamma1': (MAIN, (*DEFAULT[:3], 'rw', '1.0')),
    'ctrl_rff_only_aff': (MAIN, ('rff_only', *DEFAULT[1:])),
    'ctrl_rff_narrow/raw': (NARROW, FROZEN),
    'ctrl_rff_narrow/rw': (NARROW, DEFAULT),
    'ctrl_lin_sgc/raw': (LINEAR, FROZEN),
    'ctrl_lin_sgc/rw': (LINEAR, DEFAULT),
}


def ascii_json(obj):
    return json.dumps(obj, ensure_ascii=True, sort_keys=True, allow_nan=False,
                      separators=(',', ':')).encode('ascii')


def parse(raw):
    def unique(items):
        d = dict(items)
        if len(d) != len(items):
            raise ValueError('duplicate JSON key')
        return d
    obj = json.loads(raw, object_pairs_hook=unique)
    ascii_json(obj)  # reject NaN, Infinity and overflowing literals
    return obj


GRID_SHA = hashlib.sha256(ascii_json(GRID)).hexdigest()
if len(set(GRID)) != 109 or GRID_SHA != '3d818aab1fdf09c621b9d9bef4d99fddec9321fa3768fefc4e549a62536573b1':
    raise RuntimeError('R2 grid mismatch')


def grid_name(key):
    return 'grid/'+'/'.join(map(str, key))


def variants(model, phase, dev_best=None):
    if model not in MODELS or phase not in (1, 2):
        raise ValueError('unregistered roster')
    if phase == 1 and model == MAIN:
        return {grid_name(k): k for k in GRID}
    names = {n: k for n, (m, k) in ALIASES.items() if model == m and n != 'ctrl_rff_only_aff'}
    if phase == 2 and model == MAIN:
        if (type(dev_best) not in (tuple, list) or tuple(dev_best) not in GRID
                or type(dev_best[1]) is not int):
            raise ValueError('missing locked development key')
        names['V31_DevBest'] = tuple(dev_best)
    return names


def config(model, seed):
    return dict(version='SFGDA-v3.1', revision='R2', model_id=model, seed=seed, dtype='float64',
                logreg_l2_reg=1.0, logreg_intercept_penalized=False, include_linear_sgc=model != NARROW)


def rff_spec(model):
    return dict(bands=[list(band) for band in ft.BANDS[model]], include_linear_sgc=model == MAIN)


def _keys(obj, keys):
    if type(obj) is not dict or set(obj) != set(keys) or any(type(k) is not str for k in obj):
        raise ValueError('unexpected package keys')


def _constants(data, expected):
    if type(data) is not type(expected):
        raise ValueError('wrong constant type')
    if type(expected) is dict:
        _keys(data, expected)
        for k, v in expected.items():
            _constants(data[k], v)
    elif type(expected) is list:
        for a, b in zip(data, expected, strict=True):
            _constants(a, b)
    elif data != expected:
        raise ValueError('unregistered constant')


def _payload(pkg):
    """One canonical metadata line and exactly one little-endian weight vector."""
    meta = dict(pkg)
    w = meta['primal_w']
    meta['primal_w'] = dict(dtype='<f8', shape=list(w.shape))
    return ascii_json(meta)+b'\n'+w.astype('<f8', copy=False).tobytes(order='C')


def manifest(pkg):
    return hashlib.sha256(_payload({k: v for k, v in pkg.items() if k != 'sha256_manifest'})).hexdigest()


def validate_package(pkg):
    if type(pkg) is not dict or type(pkg.get('model_id')) is not str or pkg['model_id'] not in MODELS:
        raise ValueError('unregistered source model')
    model = pkg['model_id']
    linear = model == LINEAR
    fields = {'schema_version', 'model_id', 'input_spec', 'config', 'primal_w', 'primal_b',
              'sha256_manifest'}
    _keys(pkg, fields | ({'target_encoder_spec'} if linear else {'encoder_spec', 'rff_spec'}))
    _constants(pkg['schema_version'], SCHEMA)
    validate_spec(pkg['input_spec'])
    cfg = pkg['config']
    if type(cfg) is not dict or type(cfg.get('seed')) is not int or cfg['seed'] not in range(5):
        raise ValueError('invalid seed')
    seed = cfg['seed']
    _constants(cfg, config(model, seed))
    enc = pkg['target_encoder_spec' if linear else 'encoder_spec']
    constants = dict(seed=seed, dim=ft.DIM, eps_hop=ft.EPS, tanh_gain=ft.GAIN, bias_scale=ft.BIAS)
    floors = {'scales': 1e-6}
    if not linear:
        floors['med_ds'] = 1e-4
        _constants(pkg['rff_spec'], rff_spec(model))
    _keys(enc, constants.keys() | floors.keys())
    for key, expected in constants.items():
        _constants(enc[key], expected)
    for key, floor in floors.items():
        if (type(enc[key]) is not list or len(enc[key]) != 4
                or any(type(v) is not float or not math.isfinite(v) or v < floor for v in enc[key])):
            raise ValueError('invalid encoder statistic')
    width = (0 if linear else 4096)+(0 if model == NARROW else 2*pkg['input_spec']['input_dim'])
    w, b = pkg['primal_w'], pkg['primal_b']
    if (type(w) is not np.ndarray or w.dtype != np.float64 or w.shape != (width,)
            or not w.flags.owndata or w.base is not None or not w.flags.c_contiguous
            or w.nbytes != 8*width or not np.isfinite(w).all()
            or type(b) is not float or not math.isfinite(b)):
        raise ValueError('invalid primal weights')
    _constants(pkg['sha256_manifest'], manifest(pkg))
    return pkg


def package(model, seed, spec, encoder, w, b):
    data = dict(schema_version=SCHEMA, model_id=model, input_spec=spec, config=config(model, seed),
                primal_w=w.copy(order='C'), primal_b=float(b))
    if model == LINEAR:
        data['target_encoder_spec'] = encoder
    else:
        data.update(encoder_spec=encoder, rff_spec=rff_spec(model))
    data['sha256_manifest'] = manifest(data)
    return validate_package(data)


def save_package(path, pkg):
    raw = _payload(validate_package(pkg))
    with Path(path).open('xb') as f:
        f.write(raw)
    return hashlib.sha256(raw).hexdigest()


def load_package(path, pin):
    header, separator, body = checked_bytes(path, pin).partition(b'\n')
    if not separator:
        raise ValueError('missing package framing')
    pkg = parse(header)
    if type(pkg) is not dict or header != ascii_json(pkg):
        raise ValueError('noncanonical package')
    w = np.frombuffer(body, dtype='<f8').copy()
    _constants(pkg.get('primal_w'), dict(dtype='<f8', shape=list(w.shape)))
    pkg['primal_w'] = w
    return validate_package(pkg)


def linear_raw_view(pkg):
    if validate_package(pkg)['model_id'] != LINEAR:
        raise ValueError('linear package required')
    return {k: pkg[k] for k in ('input_spec', 'primal_w', 'primal_b')}


def linear_raw(view, graphs):
    _keys(view, ('input_spec', 'primal_w', 'primal_b'))
    return ft.linear_features(graphs, view['input_spec']) @ view['primal_w'] + view['primal_b']


def neighbors(z, gids, row_cap=2048):
    """Positive, pre-power neighbors. Resolve the entire tie at position 25."""
    ids = graph_ids(gids)
    n = len(ids)
    if (not 1 <= row_cap <= 2048 or z.ndim != 2 or z.shape[0] != n
            or z.dtype != np.float64 or not np.isfinite(z).all()):
        raise ValueError('invalid affinity inputs')
    k = min(25, n-1)
    indices = np.zeros((n, k), np.int64)
    values = np.zeros((n, k))
    if not k:
        return indices, values
    step = min(row_cap, n-1)
    for start in range(0, n, step):
        dots = z[start:start+step] @ z.T
        if not np.isfinite(dots).all():
            raise FloatingPointError('nonfinite cosine')
        for i, row in enumerate(dots, start):
            row[i] = 0.
            candidates = np.flatnonzero(row > 0)
            if len(candidates) > k:
                cutoff = np.partition(row, n-k)[n-k]
                candidates = candidates[row[candidates] >= cutoff]
            order = np.lexsort((ids[candidates], -row[candidates]))
            chosen = candidates[order[:k]]
            indices[i, :len(chosen)] = chosen
            values[i, :len(chosen)] = row[chosen]
        del row, dots
    return indices, values


def affinity(top, k, power):
    indices, values = top
    n = len(values)
    i, j = np.nonzero(values[:, :k] > 0)
    v = values[i, j]
    if power not in ('cos1', 'cos2'):
        raise ValueError('unknown exponent')
    W = sparse.csr_matrix((v if power == 'cos1' else v*v, (i, indices[i, j])), shape=(n, n))
    return ((W+W.T)*0.5).tocsr()


def energy(W, s):
    edges = W.tocoo(copy=False)
    return float(0.5*(edges.data @ ((s[edges.row]-s[edges.col])**2)))


def rayleigh(W, s, degree):
    total = degree.sum()
    if total <= 1e-12:
        return 0.
    centered = s - degree @ s / total
    den = degree @ (centered**2)
    if not np.isfinite(den):
        raise FloatingPointError('nonfinite D variance')
    if den <= 1e-18:
        return 0.
    value = energy(W, centered)/den
    if not np.isfinite(value):
        raise FloatingPointError('nonfinite Rayleigh quotient')
    return float(np.clip(value, 0., 2.))


def smooth(W, s0, lap, rule, *, max_iter=500):
    """Both operators use J on the diagonal. Always iterate fixed positive gamma."""
    s0 = np.asarray(s0, np.float64)
    if (lap not in ('sym', 'rw') or s0.shape != (W.shape[0],) or not s0.size
            or W.shape[0] != W.shape[1] or not sparse.isspmatrix_csr(W)
            or not np.isfinite(s0).all() or not np.isfinite(W.data).all()
            or np.any(W.data < 0) or not 0 <= max_iter <= 500):
        raise ValueError('invalid smoothing problem')
    d = np.asarray(W.sum(axis=1)).ravel()
    active = d > 0
    rho = None
    if rule.startswith('ray_'):
        rho = rayleigh(W, s0, d)
        gamma = float(np.clip(float(rule[4:])*rho/max(1-0.5*rho, 0.25), 0., 3.))
    else:
        gamma = float(rule)
    if not np.isfinite(d).all() or not math.isfinite(gamma) or gamma < 0:
        raise FloatingPointError('invalid diffusion')
    info = dict(gamma=gamma, rho=rho, iterations=0, residual=0.)
    if gamma == 0 or not active.any():
        return s0.copy(), info
    factor = np.zeros_like(d)
    factor[active] = 1/(d[active] if lap == 'rw' else np.sqrt(d[active]))

    def transfer(v):
        return factor * (W @ (v if lap == 'rw' else factor*v))

    norm = max(1., np.abs(s0).max())
    tf = transfer(s0)
    for step in range(1, max_iter+1):
        f = (s0+gamma*tf)/(1+gamma)
        f[~active] = s0[~active]
        tf = transfer(f)
        residual = float(np.max(np.abs(f+gamma*(active*f-tf)-s0))/norm)
        if not math.isfinite(residual) or not np.isfinite(f).all():
            raise FloatingPointError('nonfinite PPR')
        if residual <= 1e-12:
            info.update(iterations=step, residual=residual)
            return f, info
    raise ArithmeticError(f'PPR residual above tolerance after {max_iter} updates')


def mechanism(W, s, f, info):
    d = np.asarray(W.sum(axis=1)).ravel()
    active = d > 0
    _, labels = connected_components(W, directed=False)
    masses = np.bincount(labels, weights=d)
    live = masses > 0
    share = None
    if live.any():
        x = s - d @ s / d.sum()
        variance = d @ (x*x)
        if variance > 0:
            sums = np.bincount(labels, weights=d*x)[live]
            share = float(np.sum(sums**2/masses[live])/variance)
    ones = np.ones_like(s)
    distortion, _ = smooth(W, ones, 'sym', '1.0')
    initial = energy(W, s)
    return dict(isolate_fraction=float((~active).mean()), active_connected_components=int(live.sum()),
                positive_degree_min_max=[float(d[active].min()), float(d.max())] if live.any() else None,
                gamma_zero_and_saturation_flags=[info['gamma'] == 0, info['gamma'] == 3],
                component_contrast_energy_share=share,
                sym_gamma1_const_distortion_inf_norm=float(np.abs(distortion-ones).max()),
                laplacian_energy_ratio=energy(W, f)/initial if initial else None)


def infer(pkg, graphs, phase, dev_best=None):
    validate_package(pkg)
    model = pkg['model_id']
    names = variants(model, phase, dev_best)
    groups = defaultdict(set)
    for mode, k, power, lap, rule in names.values():
        if mode != 'none':
            groups[mode, k, power].add((lap, rule))
    modes = {mode for mode, _, _ in groups}
    ids = graph_ids(sorted(g.gid for g in graphs))
    if model == LINEAR:
        s = linear_raw(linear_raw_view(pkg), graphs)
        _, embeddings = ft.target_features(graphs, pkg['input_spec'], model,
                                            pkg['target_encoder_spec'], modes)
    else:
        phi, embeddings = ft.target_features(graphs, pkg['input_spec'], model,
                                              pkg['encoder_spec'], modes)
        s = phi @ pkg['primal_w'] + pkg['primal_b']
    if not np.isfinite(s).all():
        raise FloatingPointError('invalid frozen margins')
    scores, diagnostics = {FROZEN: s}, {}
    for mode in sorted(modes):
        top = neighbors(embeddings.pop(mode), ids)
        for (m, k, power), rules in sorted(groups.items()):
            if m != mode:
                continue
            W = affinity(top, k, power)
            for lap, rule in sorted(rules):
                key = m, k, power, lap, rule
                f, info = smooth(W, s, lap, rule)
                scores[key] = f
                diagnostics[grid_name(key)] = info
                if key == DEFAULT:
                    diagnostics['mechanism'] = mechanism(W, s, f, info)
            del W
    rows = np.stack([scores[key] for key in names.values()])
    return dict(ids=ids, names=np.array(list(names)), scores=rows), diagnostics
