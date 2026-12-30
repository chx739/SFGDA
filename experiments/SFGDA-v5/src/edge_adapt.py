"""Pinned grids, closed source packages and label-free inference."""
from collections import defaultdict
from functools import lru_cache
import hashlib
from itertools import product
import json
import math
from pathlib import Path
import struct

import numpy as np
from scipy import sparse
from sfgda._arrays import checked_bytes, graph_ids
from . import edge_features as ft, preprocessing as prep, logreg_solver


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


PLAN = parse((Path(__file__).resolve().parents[1]/'configs/plan.json').read_bytes())
ALIASES = {name: tuple(key) for name, key in PLAN['registered_aliases'].items()}
DEFAULT = ALIASES['V5_default']
MAIN = DEFAULT[:4]
BASE = ALIASES['ctrl_v31_frozen_f'][:4]
rules = PLAN['grid_expansion_rules']
src, tgt = rules['src_grid_product'], rules['tgt_grid_product']
SRC_GRID = sorted((*model, *ev) for model in product(*(src[k] for k in PLAN['canonical_key_schema'][:4]))
                  for ev in src['per_model_evals'])
TGT_GRID = sorted((*MAIN, *aff, *tail) for aff in tgt['aff_specs']
                  for tail in product(*(tgt[k] for k in PLAN['canonical_key_schema'][-4:])))
ALL_KEYS = sorted(set(ALIASES.values()).union(SRC_GRID, TGT_GRID))
ELIGIBLE_KEYS = [k for k in ALL_KEYS if k[4] != 'rff4_edge_M_from_main']
CONFIRM_KEYS = sorted(ALIASES[k] for k in PLAN['phase2_confirm_compact_aliases'])
for name in ('aliases', 'src_grid', 'tgt_grid', 'all_keys', 'eligible_keys', 'confirm_keys'):
    phase = 'phase2_confirm' if name == 'confirm_keys' else 'phase1_dev'
    if hashlib.sha256(ascii_json(globals()[name.upper()])).hexdigest() != PLAN['phase_scopes'][phase][name+'_sha256']:
        raise RuntimeError('grid mismatch '+name)


def roster(phase, candidate=None):
    if phase == 1 and candidate is None:
        return tuple(ALL_KEYS)
    if phase != 2 or (candidate is not None and (type(candidate) not in (tuple,list)
            or tuple(candidate) not in ELIGIBLE_KEYS or type(candidate[1]) is not int
            or type(candidate[7]) is not int)):
        raise ValueError('unregistered roster')
    return tuple(sorted(set(CONFIRM_KEYS).union([tuple(candidate)] if candidate else [])))


@lru_cache(None)
def layout(keys):
    tracks = sorted({k[:-1] for k in keys})
    index = {k: i for i, k in enumerate(tracks)}
    models = sorted({k[:4] for k in keys})
    return models, tracks, np.array([index[k[:-1]] for k in keys], np.int64)


SPEC = PLAN['source_model_package']
RFF = dict(bands=PLAN['encoder_and_base_spec']['rff_bands_main'], include_linear_sgc=True)


def validate(pkg):
    spec, enc, cfg, edge = (pkg[k] for k in ('input_spec','encoder_spec','config','edge_spec'))
    prep.validate_spec(spec)
    if type(pkg['model_key']) not in (list,tuple):
        raise ValueError('invalid model key')
    key = tuple(pkg['model_key'])
    if (set(pkg) != set(SPEC['allowed_top_level_fields']) or pkg['schema_version'] != SPEC['schema_version']
            or key not in layout(tuple(ALL_KEYS))[0] or type(key[1]) is not int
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
            or type(a) is not float or not math.isfinite(a) or (a != 0 if key == BASE else a <= 0)
            or type(pkg['primal_b']) is not float or not math.isfinite(pkg['primal_b'])):
        raise ValueError('invalid model')
    for v, n in [(pkg['primal_w'],4096+2*spec['input_dim']), (pkg['edge_svec_B'],2*key[1]*(4*key[1]+1))]:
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
    models = layout(keys)[0]
    spec = prep.fit(graphs, kind)
    x, edges, enc, _, _ = ft.encode(graphs, spec, seed, {m[:2] for m in models})
    blobs, logs = {}, []
    for key in models:
        c = edges[key[:2]]
        a = ft.alpha(x, c, key[2])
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
            n, = struct.unpack_from('<Q', raw, pos)
            pos += 8
            packages[key] = unpack(raw[pos:pos+n])
            pos += n
    if pos != len(raw):
        raise ValueError('trailing bytes')
    check_models(packages, source, seed)
    return packages


def check_models(packages, source, seed):
    main = packages[MAIN]
    for key, pkg in packages.items():
        if (tuple(pkg['model_key']) != key or pkg['config'] != dict(source=source, seed=seed)
                or any(ascii_json(pkg[k]) != ascii_json(main[k]) for k in ('input_spec','encoder_spec'))):
            raise ValueError('incompatible model dependency')


def neighbors(z, gids, row_cap=2048, *, ties=None):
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
            # Observe ties before truncation without changing the v3.1 ordering.
            if ties is not None and len(candidates) > k:
                ties[0] += 1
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



def operators(B, seed):
    lam, u = np.linalg.eigh(ft.sym(B))
    mass = float(np.abs(lam).sum())
    energy2 = float(lam @ lam)
    d = len(lam)
    M = ft.sym((u*np.sqrt(abs(lam))) @ u.T)
    rng = np.random.Generator(np.random.PCG64(seed*10007+7331+13*d))
    Q, R = np.linalg.qr(rng.standard_normal((d, d), dtype=np.float64))
    Q *= np.where(np.diag(R) >= 0., 1., -1.)[None, :]
    pos, neg = (float(np.sum(lam[mask]**2)) for mask in (lam > 0, lam < 0))
    return dict(M=M, iso=math.sqrt(mass/d)*np.eye(d), rot=ft.sym(Q @ M @ Q.T)), dict(
        frobenius=math.sqrt(energy2), nuclear=mass, effective_rank=mass**2/energy2 if energy2 else None,
        positive_negative_ratio=pos/neg if neg else None,
        positive_fraction=pos/energy2 if energy2 else None)


def bridge(c, M):
    out = np.empty_like(c)
    for i in range(0, len(c), 128):
        sl = slice(i, i+128)
        out[sl] = ft.svec(M @ ft.unpack(c[sl]) @ M)
    return out


def decision(f, g, ids, policy):
    ids = graph_ids(ids)
    if f.shape != ids.shape or g.shape != ids.shape or not np.isfinite([f,g]).all():
        raise ValueError('invalid scores')
    if policy == 'zero_thresh':
        return g >= 0., False
    if policy != 'fixed_k0':
        raise ValueError('unknown policy')
    k = int(np.count_nonzero(f >= 0.))
    order = np.lexsort((ids, -g))
    hard = np.zeros(len(g), dtype=bool)
    hard[order[:k]] = True
    return hard, bool(0 < k < len(g) and g[order[k-1]] == g[order[k]])


def embedding_key(track):
    if track[4] == 'rff4':
        return ('rff4',)
    if track[4] == 'rff4_edge_M_from_main':
        return DEFAULT[:7]
    return track[:7]


def jaccard(left, right):
    ratios = []
    for i in range(len(left[0])):
        a, b = (set(idx[i,:10][val[i,:10] > 0]) for idx, val in (left,right))
        ratios.append(len(a & b)/len(a | b) if a and b else None)
    return ratios


def infer(packages, graphs, keys):
    graphs = prep.ordered(graphs)
    ids = graph_ids([g.gid for g in graphs])
    main = packages[MAIN]
    seed = main['config']['seed']
    check_models(packages, main['config']['source'], seed)
    models, tracks, index = layout(keys)
    x, edges, _, rff, diag = ft.encode(graphs, main['input_spec'], seed,
        {m[:2] for m in models}, main['encoder_spec'])
    scores = np.empty((len(tracks), len(ids)))
    f, ops, spectra = {}, {}, []
    for m in models:
        pkg = packages[m]
        b = pkg['edge_svec_B']
        f[m] = x @ pkg['primal_w'] + pkg['primal_b'] + edges[m[:2]] @ b
        if len(b):
            ops[m], info = operators(ft.unpack(b), seed)
            spectra.append(dict(model=m, alpha=pkg['edge_spec']['alpha_effective'], **info))
    groups = defaultdict(list)
    diffusion = [None]*len(tracks)
    for i, tr in enumerate(tracks):
        if tr[4] == 'none':
            scores[i] = f[tr[:4]]
        else:
            groups[embedding_key(tr)].append((i,tr))
    base_ties = [0]
    base = neighbors(ft.unit(rff), ids, ties=base_ties)
    geometries = []
    live = np.count_nonzero(np.linalg.norm(rff.reshape(len(ids),4,512), axis=2), axis=1)
    for emb, rows in groups.items():
        info = dict(key=emb)
        if emb == ('rff4',):
            top, ties25 = base, base_ties
        else:
            m = emb[:4]
            op = emb[4].split('_')[-1]
            c = edges[m[:2]]
            r = ((c @ packages[m]['edge_svec_B'])[:,None] if op == 'scalar'
                 else bridge(c, ops[m][op]))
            norm = np.linalg.norm(r, axis=1)
            info['norm_quantiles'] = np.quantile(norm,[.05,.5,.95]).tolist()
            r = ft.unit(r) if emb[6] == 'unit' else r/np.sqrt(1+norm[:,None]**2)
            r *= math.sqrt(float(emb[5]))
            mass = np.einsum('ij,ij->i', r, r)
            ok = live+mass > 0
            info['share'] = float(np.mean(mass[ok]/(live+mass)[ok])) if ok.any() else None
            ties25 = [0]
            top = neighbors(ft.unit(np.hstack((rff,r))), ids, ties=ties25)
        values = top[1]
        info['boundary_ties'] = {str(k): int(np.sum((values[:,k-1] == values[:,k]) &
                                  (values[:,k] > 0))) if values.shape[1] > k else 0
                                 for k in (5,10,15)}
        info['boundary_ties']['25'] = ties25[0]
        if emb == DEFAULT[:7]:
            info['jaccard'] = jaccard(top, base)
        geometries.append(info)
        weights = {}
        for i, tr in rows:
            k, power, rule = tr[7:]
            if (k,power) not in weights:
                weights[k,power] = affinity(top,k,power)
            scores[i], diffusion[i] = smooth(weights[k,power], f[tr[:4]], *rule.split('_',1))
    hard = np.empty((len(keys),len(ids)), bool)
    ties = []
    for i, key in enumerate(keys):
        hard[i], tie = decision(f[key[:4]], scores[index[i]], ids, key[-1])
        if tie:
            ties.append(i)
    diag.update(default_track=int(index[keys.index(DEFAULT)]), default_tie=keys.index(DEFAULT) in ties,
                spectra=spectra, geometries=geometries, diffusion=diffusion, k0_ties=ties)
    return dict(ids=ids, scores=scores, hard=np.packbits(hard,axis=1,bitorder='little'),
                shape=np.array(hard.shape), bitorder='little', track_index=index), diag
