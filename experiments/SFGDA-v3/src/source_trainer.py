"""Nested source-only selection, OOF calibration and a closed delivery format."""
import copy
import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np
from scipy.special import expit, logit
import torch
import torch.utils.serialization.config  # Resolve before Landlock.
from torch.nn import functional as F

from .model import (GIN, DUAL, SHARED, TRAINED_MODELS, deterministic, streams, margins,
                    pack, recompute)
from .preprocessing import LABELS, fit, encode, validate_spec


def batches(ids, shuf_s, fold, epoch):
    generator = torch.Generator(device='cpu').manual_seed(shuf_s + 1000*fold + epoch)
    order = torch.randperm(len(ids), generator=generator).tolist()
    for i in range(0, len(order), 32):
        rows = [int(ids[j]) for j in order[i:i+32]]
        if len(rows) > 1:
            yield rows


def outer_folds(y, split_s):
    if y.ndim != 1 or y.dtype.kind not in 'iu' or not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError('binary labels required')
    k = min(5, *np.bincount(y).tolist())
    if k < 2:
        raise ValueError('fewer than two examples per class')
    rng = np.random.default_rng(split_s)
    groups = [rng.permutation(np.flatnonzero(y == c)) for c in (0, 1)]
    return [np.sort(np.concatenate([group[i::k] for group in groups])) for i in range(k)]


def inner_split(ids, y, seed, *, tiny_fallback=True):
    rng = np.random.default_rng(seed)
    groups = [ids[y[ids] == c] for c in (0, 1)]
    if tiny_fallback and min(map(len, groups)) < 3:
        return ids, None  # R3 §3.2 tiny fixtures train the fixed epoch budget.
    val = np.sort(np.concatenate([rng.permutation(g)[:max(1, len(g)//10)] for g in groups]))
    return np.setdiff1d(ids, val), val


def median_epoch(epochs):
    a = sorted(epochs)
    return (a[(len(a)-1)//2] + a[len(a)//2]) // 2


def fit_bcts(scores, labels):
    """Profile out the intercept. The derivative is strictly increasing by the ridge."""
    x, y = np.asarray(scores, np.float64), np.asarray(labels, np.float64)
    if (x.ndim != 1 or x.shape != y.shape or not np.isfinite(x).all()
            or not np.array_equal(np.unique(y), [0, 1])):
        raise ValueError('invalid OOF observations')
    pi = y.mean()

    def profile(beta):
        z = beta*x
        left, right = logit(pi)-z.max(), logit(pi)-z.min()
        for _ in range(100):
            b = (left+right)/2
            p = expit(z+b)
            residual = p.mean()-pi
            if abs(residual) <= 2e-15:
                break
            if residual < 0:
                left = b
            else:
                right = b
        if abs(residual) > 1e-12:
            raise ArithmeticError('BCTS intercept did not converge')
        # Derivative of mean(softplus(z+b)-y*(z+b)) + eta/2*(beta-1)^2.
        return np.mean((p-y)*x) + 1e-4*(beta-1), b, p

    lo, hi = 0.05, 20.
    if x.min() == x.max():
        beta = 1.
    elif profile(lo)[0] >= 0:
        beta = lo
    elif profile(hi)[0] <= 0:
        beta = hi
    else:
        for _ in range(60):
            beta = (lo+hi)/2
            if profile(beta)[0] < 0:
                lo = beta
            else:
                hi = beta
    _, b, p = profile(beta)
    return [beta, float(b), float(p[y == 0].mean()), float(p[y == 1].mean())]


def calibrate(oof, y, include_sum3):
    if oof.shape != (len(y), 6) or not np.isfinite(oof).all():
        raise ValueError('incomplete OOF matrix')
    scales = np.sqrt(np.mean(oof**2, axis=0))
    z = oof / np.maximum(scales, 1e-12)
    d = dict(pi_s=float(y.mean()), oof_head_rms_6=scales.tolist(),
             ens6_4scalars=fit_bcts(z.mean(1), y))
    if include_sum3:
        d['sum3_4scalars'] = fit_bcts(z[:, :3].mean(1), y)
    return d


def objective(z, truth):
    loss = F.cross_entropy(z.mean(1), truth)
    if z.shape[1] > 1:
        loss = loss + F.cross_entropy(z.flatten(0, 1), truth.repeat_interleave(z.shape[1]))
    if not torch.isfinite(loss):
        raise ValueError('nonfinite training loss')
    return loss


def trajectory(graphs, y, train, val, kind, seed, device, epochs, fold, modality):
    spec = fit([graphs[i] for i in train], modality)
    model = GIN(spec['input_dim'], kind, seed).to(device)
    data = {int(i): encode(graphs[i], spec, device) for i in train}
    truth = {int(i): int(y[i]) for i in train}
    if val is not None:
        validation = pack([encode(graphs[i], spec, device) for i in val])
        observed = torch.tensor(y[val], dtype=torch.long, device=device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-12,
                                 betas=(0.9, 0.999), eps=1e-8)
    best = None
    chosen = dict(epoch=epochs)
    for epoch in range(1, epochs+1):
        model.train()
        for rows in batches(train, streams(seed)[3], fold, epoch):
            optimizer.zero_grad()
            z = model(pack([data[i] for i in rows]))
            loss = objective(z, torch.tensor([truth[i] for i in rows], device=device))
            loss.backward()
            optimizer.step()
        if val is not None:
            with torch.no_grad():
                logits = model.eval()(validation).double()
                ce = float(F.cross_entropy(logits.mean(1), observed))
                if not math.isfinite(ce):
                    raise ValueError('nonfinite validation CE')
                m = (logits[..., 1] - logits[..., 0]).cpu().numpy().mean(1)
                correct = int(np.count_nonzero((m >= 0) == y[val]))
                key = (-correct, ce, epoch)
                if best is None or key < best:
                    best = key
                    chosen = dict(epoch=epoch, val_correct=correct, val_ce=ce)
                    weights = copy.deepcopy(model.state_dict())
    if best is not None:
        model.load_state_dict(weights)
    recompute(model, pack(list(data.values())))
    return model, spec, chosen


def train_branch(graphs, y, folds, kind, seed, device, epochs, modality):
    ids, split_s = np.arange(len(y)), streams(seed)[2]
    plain = kind.startswith('plain_')
    oof = None if plain else np.full((len(y), 6 if kind == SHARED else 3), np.nan)
    selected = []
    for k, test in enumerate([np.array([], dtype=int)] if plain else folds):
        outer_train = np.setdiff1d(ids, test)
        train, val = inner_split(outer_train, y, split_s if plain else split_s+1000*(k+1),
                                 tiny_fallback=not plain)
        net, spec, choice = trajectory(graphs, y, train, val, kind, seed, device, epochs, k, modality)
        selected.append(dict(**choice, train_n=len(train), val_n=0 if val is None else len(val),
                             oof_n=len(test), input_dim=spec['input_dim']))
        if not plain:
            oof[test] = margins(net, pack([encode(graphs[i], spec, device) for i in test]))
        del net
    refit = median_epoch(row['epoch'] for row in selected)
    net, spec, _ = trajectory(graphs, y, ids, None, kind, seed, device, refit, 5, modality)
    return net, spec, oof, dict(selected=selected, refit_epochs=refit)


def requires_sum3(kind, phase, dev_best):
    if phase not in (1, 2) or type(phase) is not int or phase == 2 and kind == DUAL:
        raise ValueError('invalid model phase')
    if phase == 2:
        from .specshift_adapt import GRID
        if dev_best is None or tuple(dev_best) not in GRID:
            raise ValueError('missing locked DevBest')
    return kind == SHARED and (phase == 1 or dev_best[2] in ('sum3', 'rawprob_sum'))


def provider(graphs, labels, kind, seed, device='cpu', epochs=100, *, modality=LABELS,
             phase=1, dev_best=None):
    deterministic()
    if (type(epochs) is not int or not 1 <= epochs <= 100 or kind not in TRAINED_MODELS
            or len({g.gid for g in graphs}) != len(graphs) or np.shape(labels) != (len(graphs),)):
        raise ValueError('invalid roster or epoch budget')
    include_sum3 = requires_sum3(kind, phase, dev_best)
    order = sorted(range(len(graphs)), key=lambda i: graphs[i].gid)
    graphs, y = [graphs[i] for i in order], np.asarray(labels)[order]
    folds = outer_folds(y, streams(seed)[2])
    parts = [train_branch(graphs, y, folds, k, seed, device, epochs, modality)
             for k in (('hop3_sum', 'hop3_mean') if kind == DUAL else (kind,))]
    model, spec, oof, _ = parts[0]
    if kind == DUAL:
        if spec != parts[1][1]:
            raise ValueError('unpaired refit')
        model = GIN(spec['input_dim'], DUAL, seed)
        model.branches = torch.nn.ModuleList([r[0] for r in parts])
        oof = np.column_stack([r[2] for r in parts])
    bundle = dict(model_state_dict=dict(model.cpu().eval().state_dict()), input_spec=spec,
                  config=dict(kind=kind, seed=seed))
    if oof is not None:
        bundle['calibration_descriptor'] = calibrate(oof, y, include_sum3)
    bundle['sha256_manifest'] = manifest(bundle)
    audit = dict(selection_epochs=epochs, branches=[r[3] for r in parts],
                 fits=sum(len(r[3]['selected'])+1 for r in parts),
                 active_parameters=sum(p.numel() for p in model.parameters()))
    return bundle, audit


def validate_descriptor(d, include_sum3):
    sizes = {'oof_head_rms_6': 6, 'ens6_4scalars': 4}
    if include_sum3:
        sizes['sum3_4scalars'] = 4
    if (type(d) is not dict or any(type(k) is not str for k in d)
            or set(d) != {'pi_s', *sizes} or type(d['pi_s']) is not float or not 0 < d['pi_s'] < 1):
        raise ValueError('descriptor allowlist')
    for key, size in sizes.items():
        a = d[key]
        if (type(a) is not list or len(a) != size
                or any(type(x) is not float or not math.isfinite(x) for x in a)):
            raise ValueError('expected finite scalars')
        if size == 6:
            if min(a) < 0:
                raise ValueError('negative RMS')
        elif not (0.05 <= a[0] <= 20 and 0 <= a[2] <= 1 and 0 <= a[3] <= 1
                  and abs((1-d['pi_s'])*a[2] + d['pi_s']*a[3] - d['pi_s']) <= 1e-12):
            raise ValueError('invalid BCTS fit')


def manifest(bundle):
    metadata = {k: v for k, v in bundle.items() if k not in ('sha256_manifest', 'model_state_dict')}
    digest = hashlib.sha256(json.dumps(metadata, sort_keys=True, allow_nan=False).encode())
    for name, t in sorted(bundle['model_state_dict'].items()):
        digest.update(str((name, tuple(t.shape), str(t.dtype))).encode())
        digest.update(t.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def validate_state(state, model):
    expected = model.state_dict()
    if (type(state) is not dict or any(type(k) is not str for k in state)
            or set(state) != set(expected)):
        raise ValueError("unexpected state fields")
    for name, ref in expected.items():
        value = state[name]
        if (type(value) is not torch.Tensor or value.shape != ref.shape
                or value.dtype != ref.dtype or value.layout != torch.strided
                or value.device.type != 'cpu' or value.requires_grad or value.is_neg()
                or value.stride() != ref.stride() or not value.is_contiguous()
                or value.storage_offset() != 0 or vars(value)
                or value.untyped_storage().nbytes() != value.numel()*value.element_size()
                or not torch.isfinite(value).all()
                or (name.endswith(('running_var', 'num_batches_tracked')) and (value < 0).any())):
            raise ValueError(f"invalid tensor {name}")


def validate_bundle(bundle, *, phase=1, dev_best=None):
    if type(bundle) is not dict or any(type(k) is not str for k in bundle):
        raise ValueError('unexpected delivery')
    cfg = bundle.get('config')
    if (type(cfg) is not dict or set(cfg) != {'kind', 'seed'} or any(type(k) is not str for k in cfg)
            or type(cfg['kind']) is not str or cfg['kind'] not in TRAINED_MODELS):
        raise ValueError('invalid config')
    kind = cfg['kind']
    include_sum3 = requires_sum3(kind, phase, dev_best)
    fields = {'model_state_dict', 'input_spec', 'config', 'sha256_manifest'}
    if kind in (DUAL, SHARED):
        fields.add('calibration_descriptor')
        validate_descriptor(bundle.get('calibration_descriptor'), include_sum3)
    if set(bundle) != fields:
        raise ValueError('unexpected delivery fields')
    validate_spec(bundle['input_spec'])
    model = GIN(bundle['input_spec']['input_dim'], kind, cfg['seed'])
    for bn in model.graph_bns():
        bn.running_mean = bn.running_mean.double()
        bn.running_var = bn.running_var.double()
    validate_state(bundle['model_state_dict'], model)
    if type(bundle['sha256_manifest']) is not str or bundle['sha256_manifest'] != manifest(bundle):
        raise ValueError('internal manifest mismatch')
    return model


def save_bundle(path, bundle, **roster):
    validate_bundle(bundle, **roster)
    with Path(path).open('xb') as stream:
        torch.save(bundle, stream)
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_bundle(path, pin, **roster):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError('external delivery digest mismatch')

    def cpu_only(storage, location):
        if location != 'cpu':
            raise ValueError('non-CPU delivery')
        return storage

    bundle = torch.load(io.BytesIO(raw), weights_only=True, map_location=cpu_only)
    model = validate_bundle(bundle, **roster)
    model.load_state_dict(bundle['model_state_dict'], strict=True)
    return model.eval().requires_grad_(False), bundle
