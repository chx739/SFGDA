"""One joint classifier per source key, with closed, canonical model packages."""
import hashlib
import math
import struct

import numpy as np
from sfgda._arrays import checked_bytes, graph_ids
from . import edge_features as ft, preprocessing as prep, logreg_solver
from .grid import PLAN, MAIN, ALL_KEYS, layout, ascii_json, parse

SPEC = PLAN['source_model_package']
RFF = dict(bands=ft.BANDS, include_linear_sgc=True)
MODEL_KEYS = {ascii_json(key) for key in layout(tuple(ALL_KEYS))[0]}


def validate(pkg):
    spec, enc, cfg, edge = (pkg[k] for k in ('input_spec','encoder_spec','config','edge_spec'))
    prep.validate_spec(spec)
    if type(pkg['model_key']) not in (list,tuple):
        raise ValueError('invalid model key')
    key = tuple(pkg['model_key'])
    if (set(pkg) != set(SPEC['allowed_top_level_fields']) or pkg['schema_version'] != SPEC['schema_version']
            or ascii_json(key) not in MODEL_KEYS
            or ascii_json(pkg['rff_spec']) != ascii_json(RFF)
            or set(cfg) != {'source','seed'} or type(cfg['source']) is not str or not cfg['source']
            or type(cfg['seed']) is not int or cfg['seed'] not in range(5)):
        raise ValueError('invalid package identity')
    fixed = dict(seed=cfg['seed'], dim=ft.DIM, eps_hop=ft.EPS, tanh_gain=ft.GAIN, bias_scale=ft.BIAS)
    if (set(enc) != set(fixed) | {'med_ds','scales'}
            or ascii_json({k: enc[k] for k in fixed}) != ascii_json(fixed)
            or any(type(enc[k]) is not list or len(enc[k]) != 4 or
                   any(type(v) is not float or not math.isfinite(v) or v < floor for v in enc[k])
                   for k, floor in [('med_ds',1e-4), ('scales',1e-6)])):
        raise ValueError('invalid encoder')
    a = edge['alpha_effective']
    if (set(edge) != set(SPEC['edge_spec_fields'])
            or ascii_json([edge[k] for k in SPEC['edge_spec_fields'][:4]]) != ascii_json(key)
            or type(a) is not float or not math.isfinite(a) or a <= 0
            or type(pkg['primal_b']) is not float or not math.isfinite(pkg['primal_b'])):
        raise ValueError('invalid model')
    for v, n in [(pkg['primal_w'],4096+2*spec['input_dim']), (pkg['edge_svec_B'],key[0]*2*key[1]*(4*key[1]+1))]:
        if v.dtype != np.float64 or v.shape != (n,) or not v.flags.c_contiguous or not np.isfinite(v).all():
            raise ValueError('invalid vector')


def pack(pkg):
    validate(pkg)
    meta = dict(pkg)
    body = b''.join(meta.pop(k).astype('<f8', copy=False).tobytes(order='C')
                    for k in ('primal_w','edge_svec_B'))
    old = meta.pop('sha256_manifest')
    pin = hashlib.sha256(ascii_json(meta)+b'\n'+body).hexdigest()
    if old is not None and old != pin:
        raise ValueError('manifest mismatch')
    return ascii_json(dict(meta, sha256_manifest=pin))+b'\n'+body


def unpack(raw):
    header, body = raw.split(b'\n', 1)
    meta = parse(header)
    if set(meta) != set(SPEC['allowed_top_level_fields'])-{'primal_w','edge_svec_B'}:
        raise ValueError('unexpected metadata')
    prep.validate_spec(meta['input_spec'])
    n = 4096+2*meta['input_spec']['input_dim']
    v = np.frombuffer(body, dtype='<f8')
    pkg = dict(meta, primal_w=v[:n], edge_svec_B=v[n:])
    if pack(pkg) != raw:
        raise ValueError('noncanonical package')
    return pkg


def train(graphs, y, seed, kind, keys, source):
    graphs = list(graphs)
    if any(a.gid >= b.gid for a, b in zip(graphs, graphs[1:])):
        raise ValueError('provider requires source graphs and labels in canonical order')
    models = layout(keys)[0]
    spec = prep.fit(graphs, kind)
    x, edges, enc, _ = ft.encode(graphs, spec, seed, {m[:3] for m in models})
    blobs, logs = {}, []
    for key in models:
        c = edges[key[:3]]
        a = ft.alpha(x, c)
        w, b, log = logreg_solver.fit(np.hstack((x, a*c)), y, float(key[3]))
        edge = dict(zip(SPEC['edge_spec_fields'], (*key, a), strict=True))
        pkg = dict(schema_version=SPEC['schema_version'], model_key=key, input_spec=spec,
                   encoder_spec=enc, rff_spec=RFF, edge_spec=edge, primal_w=w[:x.shape[1]],
                   primal_b=b, edge_svec_B=a*w[x.shape[1]:], config=dict(source=source, seed=seed),
                   sha256_manifest=None)
        blobs[key] = pack(pkg)
        logs.append(dict(key=key, alpha=a, **log))
    main = blobs.pop(MAIN)
    return main, b''.join(struct.pack('<Q', len(v))+v for v in blobs.values()), logs


def load_models(folder, pins, keys, source, seed):
    main = unpack(checked_bytes(folder/'model.bin', pins[0]))
    raw = checked_bytes(folder/'controls.bin', pins[1])
    packages = {MAIN: main}
    pos = 0
    for key in layout(keys)[0]:
        if key != MAIN:
            if pos+8 > len(raw):
                raise ValueError('missing control model')
            n, = struct.unpack_from('<Q', raw, pos)
            pos += 8
            if n > len(raw)-pos:
                raise ValueError('truncated control model')
            packages[key] = unpack(raw[pos:pos+n])
            pos += n
    if pos != len(raw):
        raise ValueError('trailing bytes')
    check_models(packages, source, seed)
    return packages


def check_models(packages, source, seed):
    main = packages[MAIN]
    for key, pkg in packages.items():
        validate(pkg)
        if (tuple(pkg['model_key']) != key or pkg['config'] != dict(source=source, seed=seed)
                or any(ascii_json(pkg[k]) != ascii_json(main[k]) for k in ('input_spec','encoder_spec'))):
            raise ValueError('incompatible model dependency')


def target_inputs(packages, graphs):
    """Recover local target responses and check their exact score decomposition."""
    graphs = prep.ordered(graphs)
    ids = graph_ids([g.gid for g in graphs])
    main = packages[MAIN]
    seed = main['config']['seed']
    check_models(packages, main['config']['source'], seed)
    matrices = {key: ft.unpack(pkg['edge_svec_B'].reshape(key[0], -1))
                for key, pkg in packages.items()}
    x, edges, _, context = ft.encode(graphs, main['input_spec'], seed,
                                     {key[:3] for key in packages},
                                     main['encoder_spec'], matrices)
    responses = context.pop('responses')
    index = context['graph_index']
    counts = np.bincount(index, minlength=len(ids))
    model_data = {}
    for key, pkg in packages.items():
        c = edges[key[:3]]
        edge = c @ pkg['edge_svec_B']
        score = x @ pkg['primal_w'] + pkg['primal_b'] + edge
        local = responses[key]
        restored = np.bincount(index, weights=local, minlength=len(ids))/np.maximum(counts, 1)
        error = np.abs(edge-restored)
        if (not np.isfinite(score).all() or not np.isfinite(local).all()
                or not np.all(error <= 1e-9*np.maximum(1., np.abs(edge)))):
            raise ArithmeticError('edge score decomposition failed')
        model_data[key] = dict(f=score, E=edge, x=local, c=c, B=matrices[key])
    return dict(ids=ids, model_data=model_data, **context)
