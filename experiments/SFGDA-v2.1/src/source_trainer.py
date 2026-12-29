"""Two independent source fits and a closed, externally pinned handoff."""
import copy
import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.utils.serialization.config  # Pin serialization imports before Landlock.
from torch.nn import functional as F

from .model import (GIN, TRAINED_MODELS, deterministic, streams, margins, pack,
                    primary, recompute_graph_bn_moments)
from .oracles import rates
from .preprocessing import fit, encode, validate_spec

FIELDS = {'model_state_dict', 'input_spec', 'config', 'sha256_manifest'}


def batches(ids, seed_train, epoch):
    g = torch.Generator(device='cpu').manual_seed(seed_train + epoch)
    order = torch.randperm(len(ids), generator=g).tolist()
    for i in range(0, len(order), 32):
        rows = [int(ids[j]) for j in order[i:i+32]]
        if len(rows) > 1:
            yield rows


def split(y, seed_train):
    n = len(y)
    if n < 3 or y.shape != (n,) or y.dtype.kind not in 'biuf' or not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError("invalid source")
    perm = np.random.default_rng(seed_train).permutation(n)
    cut = max(1, round(0.1 * n))
    train, val = perm[cut:], perm[:cut]
    if (len(val) < 1 or len(train) < 2 or len(np.unique(y[train])) != 2
            or next(batches(train, seed_train, 1), None) is None):
        raise ValueError("insufficient training examples or missing class")
    return train, val


def objective(kind, z, y):
    loss = F.cross_entropy(primary(z), y)
    if 'unif' in z:
        loss = loss + sum(F.cross_entropy(z[f'head_{i}'], y) for i in (1, 2, 3)) / 3
    elif kind in ('dual_last_aux', 'dual_jk_aux'):
        loss = loss + 0.5 * (F.cross_entropy(z['ext'], y) + F.cross_entropy(z['inv'], y))
    if not torch.isfinite(loss):
        raise ValueError("nonfinite training loss")
    return loss


def scale_ratio(values):
    if not all(math.isfinite(x) and x >= 0 for x in values):
        raise ValueError("invalid RMS")
    if not min(values):
        return dict(scale_ratio=None, null_reason='zero_margin_rms')
    return dict(scale_ratio=max(values)/min(values))


def diagnostics(ms, truth=None):
    heads = {}
    for name, m in ms.items():
        rms = float(m.square().mean().sqrt())
        if not math.isfinite(rms):
            raise ValueError("invalid RMS")
        row = dict(margin_rms=rms)
        if truth is not None:
            acc, auc = rates(truth.cpu().numpy(), m.cpu().numpy())
            row.update(accuracy=float(acc), roc_auc=None if auc is None else float(auc))
            if auc is None:
                row['null_reason'] = 'single_class_validation'
        heads[name] = row
    result = dict(heads=heads)
    if 'unif' in heads:
        result.update(scale_ratio([heads[f'head_{i}']['margin_rms'] for i in (1, 2, 3)]))
    return result


def trajectory(graphs, labels, ids, val, kind, seed, device, epochs):
    spec = fit([graphs[i] for i in ids])
    model = GIN(spec['input_dim'], kind, seed).to(device)
    seed_train = streams(seed)[2]
    torch.manual_seed(seed_train)
    data = [encode(g, spec, device) for g in graphs]
    y = torch.as_tensor(labels, dtype=torch.long, device=device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-12)
    best, selected = None, None
    if val is not None:
        validation, truth = pack([data[i] for i in val]), y[val.tolist()]
    for epoch in range(1, epochs+1):
        model.train()
        for rows in batches(ids, seed_train, epoch):
            optimizer.zero_grad()
            z = model.outputs(pack([data[i] for i in rows]))
            loss = objective(kind, z, y[rows])
            loss.backward()
            optimizer.step()
        if val is not None:
            with torch.no_grad():
                z = model.eval().outputs(validation)
                ce = float(F.cross_entropy(primary(z), truth))
                if not math.isfinite(ce):
                    raise ValueError("nonfinite validation CE")
                ms = margins(z)
                correct = int(((primary(ms) >= 0) == truth).sum())
                key = (correct, -ce, -epoch)
                if best is None or key > best:
                    best = key
                    selected = dict(epoch=epoch, val_ce=ce, val_correct=correct,
                                    **diagnostics(ms, truth))
    if val is not None:
        return spec, selected
    return model.eval(), spec, pack(data)


def provider(graphs, labels, kind, seed, device='cpu', epochs=100):
    deterministic()
    order = sorted(range(len(graphs)), key=lambda i: graphs[i].gid)
    y = np.asarray(labels)
    if (y.shape != (len(graphs),) or len({g.gid for g in graphs}) != len(graphs)
            or type(epochs) is not int or not 1 <= epochs <= 100):
        raise ValueError("invalid roster or epoch budget")
    graphs, y = [graphs[i] for i in order], y[order]
    train, val = split(y, streams(seed)[2])
    train_spec, selection = trajectory(graphs, y, train, val, kind, seed, device, epochs)
    best = selection['epoch']
    model, spec, full = trajectory(graphs, y, range(len(y)), None, kind, seed, device, best)
    bridge = copy.deepcopy(model) if kind == 'plain_last_sum' else None
    recompute_graph_bn_moments(model, full)
    with torch.no_grad():
        refit = diagnostics(margins(model.outputs(full)))
    audit = dict(selection_epochs=epochs, refit_epochs=best, val_selected=selection,
                 refit_full_source=refit, train_input_dim=train_spec['input_dim'],
                 full_input_dim=spec['input_dim'], val_n=len(val), train_n=len(train),
                 active_parameters=sum(p.numel() for p in model.parameters()))
    packages = {}
    for name, net, role in (('frozen', model, 'trained'), ('bridge_running_bn', bridge, 'bridge_running_bn')):
        if net is None:
            continue
        bundle = dict(model_state_dict=dict(net.cpu().state_dict()), input_spec=spec,
                      config=dict(kind=kind, seed=seed, variant_role=role))
        bundle['sha256_manifest'] = manifest(bundle)
        packages[name] = bundle
    return packages, audit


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


def validate_bundle(bundle):
    if (type(bundle) is not dict or any(type(k) is not str for k in bundle)
            or set(bundle) != FIELDS):
        raise ValueError("unexpected delivery fields")
    cfg, spec = bundle['config'], bundle['input_spec']
    validate_spec(spec)
    if (type(cfg) is not dict or any(type(k) is not str for k in cfg)
            or set(cfg) != {'kind', 'seed', 'variant_role'}
            or type(cfg['kind']) is not str or cfg['kind'] not in TRAINED_MODELS
            or type(cfg['seed']) is not int or cfg['seed'] not in range(3)
            or type(cfg['variant_role']) is not str
            or cfg['variant_role'] not in ('trained', 'bridge_running_bn')
            or cfg['variant_role'] != 'trained' and cfg['kind'] != 'plain_last_sum'):
        raise ValueError("invalid config")
    model = GIN(spec['input_dim'], cfg['kind'], cfg['seed'])
    if cfg['variant_role'] == 'trained':
        for bn in model.graph_bns():
            bn.running_mean = bn.running_mean.double()
            bn.running_var = bn.running_var.double()
    validate_state(bundle['model_state_dict'], model)
    if type(bundle['sha256_manifest']) is not str or bundle['sha256_manifest'] != manifest(bundle):
        raise ValueError("internal manifest mismatch")
    return model


def save_bundle(path, bundle):
    validate_bundle(bundle)
    with Path(path).open('xb') as stream:
        torch.save(bundle, stream)
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_bundle(path, pin):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError("external delivery digest mismatch")
    def cpu_only(storage, location):
        if location != 'cpu':
            raise ValueError("non-CPU delivery")
        return storage

    bundle = torch.load(io.BytesIO(raw), weights_only=True, map_location=cpu_only)
    model = validate_bundle(bundle)
    model.load_state_dict(bundle['model_state_dict'], strict=True)
    return model.eval().requires_grad_(False), bundle
