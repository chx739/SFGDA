"""Source fitting, frozen inference and delivery validation."""
import hashlib
import io
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .model import GIN
from .preprocessing import fit, encode, validate_spec
from .model import pack, pooled_ttbn
from .metric_solver import rotate, svec
from .swaps import design

FIELDS = {'model_state_dict','input_spec','config','rho_hat','sha256_manifest'}
KINDS = ('joint','plain_source_gin','ig_v11_no_base')


def network(spec,cfg):
    return GIN(spec['input_dim'],cfg['d'],cfg['kind']!='ig_v11_no_base',
               cfg['kind']=='plain_source_gin')


def select_rho(base,change,labels):
    base, change = np.asarray(base, dtype=float), np.asarray(change, dtype=float)
    m = base[:,1]-base[:,0]
    d = change[:,1]-change[:,0]
    crossings = -m[d!=0]/d[d!=0]
    points = np.unique(np.r_[0.,crossings[(crossings>0)&(crossings<1)],1.])
    candidates = np.unique(np.r_[0.,(points[:-1]+points[1:])/2,1.])

    def correct(r):
        logits = base + r*change
        return np.count_nonzero((logits[:,1]>=logits[:,0])==labels)

    baseline = correct(0.)
    gains = np.array([correct(r)-baseline for r in candidates])
    best = float(candidates[gains.argmax()])
    rho = best if correct(best)>baseline else 0.
    return rho,dict(grid=candidates.tolist(),net_correction=(gains/len(m)).tolist(),
                    rho_hat=rho)


@torch.no_grad()
def observe(model,graphs,spec,seed,rho):
    data = [encode(g,spec,model.W.device) for g in graphs]
    batch = pack(data)
    logits,R,z = pooled_ttbn(model,batch)
    B,valid = design(data,z,random.Random(seed))
    base,R,B,v = [t.double().cpu().numpy() for t in (logits,R,B,valid)]
    R = svec(R)
    return batch,base,R,v,rotate(svec(B),v,R,seed,rho)


def train(graphs,labels,config,device,epochs=100):
    seed = config['seed']
    torch.use_deterministic_algorithms(True)
    order = np.random.default_rng(seed).permutation(len(graphs))
    n = max(1,round(.1*len(order)))
    val,training = order[:n],order[n:]
    y = torch.as_tensor(labels,device=device,dtype=torch.long)

    def fit_epochs(ids,count,validate):
        torch.manual_seed(seed)
        rng = random.Random(seed)
        spec = fit([graphs[i] for i in ids])
        model = network(spec,config).to(device)
        data = [encode(g,spec,device) for g in graphs]
        opt = torch.optim.Adam(model.parameters(),lr=.001,weight_decay=1e-12)
        best = (-1,-np.inf)
        selected = count
        for epoch in range(count):
            model.train()
            perm = torch.randperm(len(ids)).tolist()
            for start in range(0,len(ids),32):
                indices = ids[perm[start:start+32]].tolist()
                items = [data[i] for i in indices]
                if len(items)==1:
                    model.eval()
                opt.zero_grad()
                logits,_,z = model(pack(items))
                loss = F.cross_entropy(logits,y[indices])
                if not model.plain:
                    B,mask = design(items,z,rng,8)
                    loss = loss+.2*(mask*F.softplus(-B.diagonal(dim1=-2,dim2=-1).sum(-1))).mean()
                loss.backward()
                opt.step()
            if validate:
                with torch.no_grad():
                    logits = model.eval()(pack([data[i] for i in val]))[0]
                    truth = y[val.tolist()]
                    score = (int(((logits[:,1]>=logits[:,0])==truth).sum()),
                             -float(F.cross_entropy(logits,truth)))
                    if score>best:
                        best,selected = score,epoch+1
        return model.eval(),spec,selected

    _,_,selected = fit_epochs(training,epochs,True)
    return fit_epochs(np.arange(len(graphs)),selected,False)


def provider(graphs,labels,config,device='cpu',epochs=100):
    labels = np.asarray(labels)
    if len(graphs)<3:
        raise ValueError("need three source clusters")
    base = np.zeros((len(graphs),2))
    delta = np.zeros_like(base)
    selected = []
    if config['kind']!='plain_source_gin':
        order = np.argsort([g.num_nodes for g in graphs],kind='stable')
        for held in np.array_split(order,3):
            rest = np.setdiff1d(order,held)
            temp,spec,num = train([graphs[i] for i in rest],labels[rest],config,device,epochs)
            selected.append(num)
            _,b,R,_,geometry = observe(temp,[graphs[i] for i in held],spec,config['seed'],1.)
            base[held] = b
            bar = geometry[0]
            delta[held] = (R@svec(bar-np.eye(config['d']))[:,:,None]).squeeze(-1)
    rho,curve = select_rho(base,delta,labels)
    final,spec,num = train(graphs,labels,config,device,epochs)
    curve['selected_epochs'] = selected+[num]
    bundle = dict(model_state_dict=dict(final.cpu().state_dict()),input_spec=spec,
                  config=config,rho_hat=rho)
    validate_state(bundle['model_state_dict'], network(spec,config))
    bundle['sha256_manifest'] = manifest(bundle)
    return bundle,curve


def validate_state(state, model):
    """Check the exact architecture and forbid oversized backing storage."""
    expected = model.state_dict()
    if type(state) is not dict or set(state.keys()) != set(expected.keys()):
        raise ValueError("unexpected model state keys")
    for name, ref in expected.items():
        value = state[name]
        if (type(value) is not torch.Tensor or value.shape != ref.shape
                or value.dtype != ref.dtype or value.layout != torch.strided
                or not value.is_contiguous() or value.storage_offset() != 0
                or value.untyped_storage().nbytes() != value.numel()*value.element_size()
                or vars(value) or not torch.isfinite(value).all()):
            raise ValueError(f"invalid tensor for {name}")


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
            or type(b['model_state_dict']) is not dict
            or any(type(k) is not str or type(t) is not torch.Tensor
                   for k,t in b['model_state_dict'].items())):
        raise ValueError("unexpected delivery fields")
    spec, cfg = b['input_spec'], b['config']
    if (set(cfg)!={'kind','seed','d'} or cfg['kind'] not in KINDS or cfg['d'] not in (4,8)
            or type(cfg['seed']) is not int or type(cfg['d']) is not int
            or any(type(b[k]) is not float or not 0<=b[k]<=1 for k in ('rho_hat',))):
        raise ValueError("unexpected delivery metadata")
    validate_spec(spec)
    model = network(spec,cfg)
    state = b['model_state_dict']
    validate_state(state, model)
    if manifest(b)!=b['sha256_manifest']:
        raise ValueError("delivery fields or manifest mismatch")
    model.load_state_dict(state, strict=True)
    return model.eval().requires_grad_(False), b
