"""Isolated source provider. Only validated final checkpoints cross the boundary."""
import copy
import hashlib
import io
import json
import math
from pathlib import Path
import random

import numpy as np
import torch
from torch.nn import functional as F

from .model import (ScaleDecoupledGIN, MatchedSum2GIN, PlainGIN, JointGINRef,
                    pack, recompute_graph_bn_moments)
from .preprocessing import fit, encode, validate_spec
from .p3_gate import features, fit_head, oof_splits, MODES

HEADS = {'plain': ('plain',), 'joint': (), 'sum2_bn': (), 'sum2_ln': (), 'inv_bn': (),
         'jk': ('full',), 'no_aux': ('full',), 'v2': ('full', 'signed', 'm0')}
HISTORICAL = ('plain', 'joint')
FIELDS = {'model_state_dict', 'input_spec', 'config', 'sha256_manifest'}


def network(inputs, kind):
    if kind == 'joint':
        return JointGINRef(inputs)
    if kind == 'plain':
        return PlainGIN(inputs)
    if kind in ('sum2_bn', 'sum2_ln'):
        return MatchedSum2GIN(inputs, ln=kind == 'sum2_ln')
    if kind not in HEADS:
        raise ValueError("unknown source family")
    return ScaleDecoupledGIN(inputs, jk_fixed=kind == 'jk', inv_bn=kind == 'inv_bn')


def joint_penalty(items, z, rng):
    """v1.1 observed-first 2-edge swap objective with eight attempts per graph."""
    offset, trials, valid = 0, [], []
    for x, edges in items:
        existing = set(edges)
        for _ in range(8):
            trial = None
            if len(edges) >= 2:
                (i, j), (k, l) = rng.sample(edges, 2)
                if rng.randrange(2):
                    k, l = l, k
                if (len({i, j, k, l}) == 4 and tuple(sorted((i, l))) not in existing
                        and tuple(sorted((k, j))) not in existing):
                    trial = i, j, k, l
            trials.append([offset+t for t in (trial or (0, 0, 0, 0))])
            valid.append(trial is not None)
        offset += len(x)
    i, j, k, l = torch.tensor(trials, device=z.device).T
    b = (z[i]-z[k])[:, :, None] * (z[j]-z[l])[:, None, :]
    b = ((b + b.transpose(1, 2))/2).reshape(len(items), 8, 4, 4)
    return .2 * (z.new_tensor(valid).view(-1, 8)
                 * F.softplus(-b.diagonal(dim1=-2, dim2=-1).sum(-1))).mean()


def objective(model, kind, items, truth, rng):
    batch = pack(items)
    if kind == 'joint':
        logits, z = model(batch, with_z=True)
        return F.cross_entropy(logits, truth) + joint_penalty(items, z, rng)
    ext, inv = model.branches(batch)
    if inv is None:
        return F.cross_entropy(ext, truth)
    loss = F.cross_entropy(ext + inv, truth)
    if kind != 'no_aux':
        loss = loss + .5*F.cross_entropy(inv, truth) + .5*F.cross_entropy(ext, truth)
    return loss


def check_labels(labels, size):
    y = np.asarray(labels)
    if y.shape != (size,) or not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError("missing source class or invalid label vector")
    return y.astype(np.int64)


def batches(ids, historical=False):
    order = torch.randperm(len(ids)).tolist()
    for i in range(0, len(ids), 32):
        selection = ids[order[i:i+32]].tolist()
        if historical or len(selection) > 1:
            yield selection


def fit_once(graphs, labels, kind, seed, device, epochs, validate):
    """One optimization trajectory. A validation fit returns its best state."""
    y = check_labels(labels, len(graphs))
    ids = np.arange(len(graphs))
    if validate:
        perm = np.random.default_rng(seed).permutation(ids)
        cut = max(1, round(.1*len(perm)))
        val, ids = perm[:cut], perm[cut:]
    check_labels(y[ids], len(ids))
    torch.manual_seed(seed)
    rng = random.Random(seed)
    spec = fit([graphs[i] for i in ids])
    model = network(spec['input_dim'], kind).to(device)
    data = [encode(g, spec, device) for g in graphs]
    truth = torch.as_tensor(y, device=device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-12)
    best, selected = None, epochs
    if validate:
        validation = pack([data[i] for i in val])
        target = truth[val.tolist()]
    for epoch in range(1, epochs+1):
        model.train()
        for ix in batches(ids, kind in HISTORICAL):
            if len(ix) == 1:  # Original v1.1 historical anchors only.
                model.eval()
            opt.zero_grad()
            loss = objective(model, kind, [data[i] for i in ix], truth[ix], rng)
            if not torch.isfinite(loss):
                raise ValueError("nonfinite source loss")
            loss.backward()
            opt.step()
        if validate:
            with torch.no_grad():
                logits = model.eval()(validation)
                ce = float(F.cross_entropy(logits, target))
                if not math.isfinite(ce):
                    raise ValueError("nonfinite validation loss")
                score = (int(((logits[:, 1] >= logits[:, 0]) == target).sum()), -ce, -epoch)
                if best is None or score > best:
                    best, selected = score, epoch
                    checkpoint = copy.deepcopy(model.state_dict())
    if validate:
        model.load_state_dict(checkpoint)
    return model.eval(), spec, selected


def encoded_batch(graphs, spec, device):
    return pack([encode(g, spec, device) for g in sorted(graphs, key=lambda g: g.gid)])


def cooperation(inv, ext, y):
    x, z = np.asarray(inv), np.asarray(ext)
    a, b = (x >= 0) == y, (z >= 0) == y
    corr = float(np.corrcoef(x, z)[0, 1]) if np.ptp(x) and np.ptp(z) else None
    return dict(inv_accuracy=float(a.mean()), ext_accuracy=float(b.mean()), correlation=corr,
                inv_exclusive=float((a & ~b).mean()), ext_exclusive=float((b & ~a).mean()))


def provider(graphs, labels, kind, seed, device='cpu', epochs=100):
    """Share the six OOF fits across all head sizes for a given backbone."""
    y = check_labels(labels, len(graphs))
    if type(epochs) is not int or epochs < 1:
        raise ValueError("invalid epoch budget")
    torch.use_deterministic_algorithms(True)
    log, targets, branches = [], [], []
    designs = {mode: [] for mode in HEADS[kind]}
    if designs:
        for fold, (rest, held) in enumerate(oof_splits(graphs)):
            train = [graphs[i] for i in rest]
            model, spec, best = fit_once(train, y[rest], kind, seed, device, epochs, True)
            recompute_graph_bn_moments(model, encoded_batch(train, spec, device))
            held = sorted(held, key=lambda i: graphs[i].gid)
            batch = encoded_batch([graphs[i] for i in held], spec, device)
            m = {k: v.cpu().numpy() for k, v in model.margins(batch).items()}
            for mode in designs:
                designs[mode].append(features(m, mode))
            targets.append(y[held])
            if 'inv' in m:
                branches.append((m['inv'], m['ext_only']))
            log.append(dict(stage='oof', axis='num_nodes' if fold < 3 else 'num_edges',
                            fold=fold % 3, epochs=epochs, best=best, reused_validation=True))
            del model
    heads = {mode: fit_head(np.vstack(x), np.concatenate(targets), mode)
             for mode, x in designs.items()}
    validation_model, _, best = fit_once(graphs, y, kind, seed, device, epochs, True)
    del validation_model
    log.append(dict(stage='selection', epochs=epochs, best=best))
    model, spec, _ = fit_once(graphs, y, kind, seed, device, best, False)
    log.append(dict(stage='refit', epochs=best))
    if kind not in HISTORICAL:
        recompute_graph_bn_moments(model, encoded_batch(graphs, spec, device))
    state = dict(model.cpu().state_dict())
    packages = {}
    for mode in ('frozen', *heads):
        bundle = dict(input_spec=spec, model_state_dict=state,
                      config=dict(kind=kind, seed=seed, mode=mode))
        if mode != 'frozen':
            bundle['p3_head'] = heads[mode]
        bundle['sha256_manifest'] = manifest(bundle)
        validate_bundle(bundle)
        packages[mode] = bundle
    audit = dict(fits=len(log), trajectories=log, oof_rows=sum(map(len, targets)),
                 active_parameters=sum(p.numel() for p in model.parameters()))
    if branches:
        inv, ext = (np.concatenate(values) for values in zip(*branches))
        audit['oof_cooperation'] = cooperation(inv, ext, np.concatenate(targets))
    return packages, audit


def manifest(bundle):
    metadata = {k: v for k, v in bundle.items() if k not in ('sha256_manifest', 'model_state_dict')}
    digest = hashlib.sha256(json.dumps(metadata, sort_keys=True, allow_nan=False).encode())
    for name, t in sorted(bundle['model_state_dict'].items()):
        digest.update(str((name, tuple(t.shape), t.dtype)).encode())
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
    if type(bundle) is not dict or type(bundle.get('config')) is not dict:
        raise ValueError("unexpected delivery")
    for obj in (bundle, bundle['config'], bundle.get('input_spec'), bundle.get('p3_head', {})):
        if type(obj) is not dict or any(type(k) is not str for k in obj):
            raise ValueError("invalid delivery mapping")
    cfg = bundle['config']
    if (set(cfg) != {'kind', 'seed', 'mode'} or type(cfg['kind']) is not str
            or cfg['kind'] not in HEADS or type(cfg['seed']) is not int
            or cfg['seed'] not in range(5) or type(cfg['mode']) is not str
            or cfg['mode'] not in ('frozen', *HEADS[cfg['kind']])):
        raise ValueError("invalid config")
    mode = cfg['mode']
    if set(bundle) != (FIELDS if mode == 'frozen' else FIELDS | {'p3_head'}):
        raise ValueError("unexpected delivery fields")
    spec = bundle['input_spec']
    validate_spec(spec)
    if mode != 'frozen':
        head = bundle['p3_head']
        if (type(head) is not dict or set(head) != {'feature_mode', 'weights', 'intercept'}
                or type(head['feature_mode']) is not str or head['feature_mode'] != mode
                or type(head['weights']) is not list or len(head['weights']) != MODES[mode]
                or any(type(x) is not float or not math.isfinite(x)
                       for x in [head['intercept'], *head['weights']])):
            raise ValueError("invalid head")
    model = network(spec['input_dim'], cfg['kind'])
    if cfg['kind'] not in HISTORICAL:
        for head in (model.ext, model.inv):
            if isinstance(head.norm, torch.nn.BatchNorm1d):
                head.norm.running_mean = head.norm.running_mean.double()
                head.norm.running_var = head.norm.running_var.double()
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
    bundle = torch.load(io.BytesIO(raw), weights_only=True, map_location='cpu')
    model = validate_bundle(bundle)
    model.load_state_dict(bundle['model_state_dict'], strict=True)
    return model.eval().requires_grad_(False), bundle
