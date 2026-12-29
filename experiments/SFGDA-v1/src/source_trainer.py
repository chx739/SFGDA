"""Source fitting, frozen inference and delivery validation."""
import hashlib
import io
import json
import random
from pathlib import Path

import numpy as np
from scipy.special import expit
import torch
from torch.nn import functional as F

from .model import GIN
from .preprocessing import fit, encode, validate_spec
from .gain import gain_curve
from .metric_solver import rotate, svec
from .swaps import design, training_batch

FIELDS = {'model_state_dict','input_spec','config','rho_hat','rho_ce','sha256_manifest'}
KINDS = ('joint','plain_source_gin','ig_no_base_branch','ig_shortcut_eq5')


def network(spec, config):
    kind = config['kind']
    return GIN(spec['input_dim'], d=config['d'], edge_dim=spec['edge_dim'], plain=kind=='plain_source_gin',
               shortcut=kind=='ig_shortcut_eq5', use_base_branch=kind!='ig_no_base_branch')


def select_rho(base, change, labels):
    m = base[:,1]-base[:,0]
    d = change[:,1]-change[:,0]
    crossings = -m[d!=0]/d[d!=0]
    points = np.unique(np.r_[0., crossings[(crossings>0)&(crossings<1)], 1.])
    candidates = np.r_[0., (points[:-1]+points[1:])/2, 1.]
    scores = [np.count_nonzero(((m+r*d)>=0)==labels) for r in candidates]
    best = float(candidates[np.argmax(scores)])
    def derivative(r):
        return d@(expit(m+r*d)-labels)
    if derivative(0) >= 0:
        return best, 0.
    if derivative(1) <= 0:
        return best, 1.
    lo, hi = 0., 1.
    for _ in range(60):
        mid = (lo+hi)/2
        if derivative(mid) > 0:
            hi = mid
        else:
            lo = mid
    return best, (lo+hi)/2


@torch.no_grad()
def observe(model, graphs, spec, seed, control='full', counts=None):
    model.eval()
    rng = random.Random(seed)
    rows = []
    for g in graphs:
        x, edges = encode(g, spec, model.W.device)
        logits, response, z, phi = model(x, edges)
        B, valid = design(model, x, edges, z, phi, 32, rng, control, counts)
        rows.append((logits, response, B, valid))
    base, R, B, valid = [torch.stack(t).double().cpu().numpy() for t in zip(*rows)]
    return base, svec(B), valid, svec(R)


def train(graphs, labels, config, device, epochs=100):
    seed = config['seed']
    rng = random.Random(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    spec = fit(graphs)
    model = network(spec, config).to(device)
    data = [encode(g, spec, device) for g in graphs]
    y = torch.as_tensor(labels, device=device, dtype=torch.long)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=1e-12)
    for _ in range(epochs):
        order = torch.randperm(len(data)).tolist()
        for start in range(0, len(order), 32):
            batch = order[start:start+32]
            optimizer.zero_grad()
            logits, structural = training_batch(model, [data[i] for i in batch], rng)
            loss = F.cross_entropy(logits, y[batch]) + .2*structural
            loss.backward()
            optimizer.step()
    return model.eval(), spec


def provider(graphs, labels, config, device='cpu', epochs=100):
    labels = np.asarray(labels)
    rho = ce = 0.
    # Plain GIN has no metric response, so its gain vanishes for every r.
    base = np.zeros((len(graphs), 2))
    delta = np.zeros_like(base)
    if config['kind'] != 'plain_source_gin':
        if len(graphs) < 3:
            raise ValueError("need three source clusters")
        order = np.argsort([g.num_nodes for g in graphs], kind='stable')
        for held in np.array_split(order, 3):
            rest = np.setdiff1d(order, held)
            temp, spec = train([graphs[i] for i in rest], labels[rest], config, device, epochs)
            b,D,v,R = observe(temp, [graphs[i] for i in held], spec, config['seed'])
            base[held] = b
            delta[held], _ = rotate(D,v,R,config['seed'])
            del temp
        rho, ce = select_rho(base, delta, labels)
    final, spec = train(graphs, labels, config, device, epochs)
    bundle = dict(model_state_dict=final.cpu().state_dict(), input_spec=spec,
                  config=config, rho_hat=rho, rho_ce=ce)
    bundle['sha256_manifest'] = manifest(bundle)
    curve = gain_curve(base[:,1]-base[:,0], delta[:,1]-delta[:,0], labels, rho, ce)
    return bundle, curve


def manifest(bundle):
    metadata = {k:bundle[k] for k in FIELDS-{'model_state_dict','sha256_manifest'}}
    digest = hashlib.sha256(json.dumps(metadata, sort_keys=True, allow_nan=False).encode())
    for name,t in sorted(bundle['model_state_dict'].items()):
        digest.update(str((name, tuple(t.shape), t.dtype)).encode())
        digest.update(t.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def load_bundle(path, pin):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError("delivery SHA-256 mismatch")
    b = torch.load(io.BytesIO(raw), weights_only=True, map_location='cpu')
    if (type(b) is not dict or set(b)!=FIELDS or type(b['config']) is not dict
            or not isinstance(b['model_state_dict'],dict)
            or any(type(k) is not str or type(t) is not torch.Tensor
                   for k,t in b['model_state_dict'].items())):
        raise ValueError("unexpected delivery fields")
    if manifest(b)!=b['sha256_manifest']:
        raise ValueError("delivery fields or manifest mismatch")
    spec, cfg = b['input_spec'], b['config']
    if (set(cfg)!={'kind','seed','d'} or cfg['kind'] not in KINDS or cfg['d'] not in (4,8)
            or type(cfg['seed']) is not int or type(cfg['d']) is not int
            or any(type(b[k]) is not float or not 0<=b[k]<=1 for k in ('rho_hat','rho_ce'))):
        raise ValueError("unexpected delivery metadata")
    validate_spec(spec)
    model = network(spec,cfg)
    state = b['model_state_dict']
    if state.keys()!=model.state_dict().keys() or any(
            state[k].shape!=t.shape or state[k].dtype!=t.dtype or not torch.isfinite(state[k]).all()
            for k,t in model.state_dict().items()):
        raise ValueError("invalid state")
    model.load_state_dict(state, strict=True)
    return model.eval().requires_grad_(False), b
