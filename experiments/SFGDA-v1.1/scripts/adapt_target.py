"""Each invocation uses one delivery and one label-free domain."""
import argparse
from pathlib import Path
import time
import encodings.utf_32_le
from common import VARIANTS, kind, unit, save
import numpy as np
import torch
from scipy.special import expit
from src.source_trainer import load_bundle, observe
from src.ig_st import adapt, weights
from src.model import pack
from src.preprocessing import encode
from src.metric_solver import svec
from copy import deepcopy
from sfgda.domain import load_domain
from sfgda._arrays import write_npz
from sfgda.isolation import restrict
from sfgda.predictions import save_predictions


def main():
    p = argparse.ArgumentParser()
    p.add_argument('bundle',type=Path)
    p.add_argument('model_pin')
    p.add_argument('shard',type=Path)
    p.add_argument('shard_pin')
    p.add_argument('out',type=Path)
    p.add_argument('run_id')
    p.add_argument('source',type=int)
    p.add_argument('target',type=int)
    p.add_argument('--variants',nargs='+',choices=VARIANTS,required=True)
    p.add_argument('--use-landlock',action='store_true',required=True)
    p.add_argument('--deny',type=Path,nargs='+',required=True)
    a = p.parse_args()
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    # Resolve PyTorch lazy serialization imports without opening any data.
    import io
    dummy = io.BytesIO()
    torch.save(torch.zeros(1), dummy)
    dummy.seek(0)
    torch.load(dummy, weights_only=True)
    # Resolve lazy optimizer imports before closing filesystem access.
    torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))])
    from torch.distributed.nn.jit import instantiator
    instantiator._TEMP_DIR.cleanup()
    audit = restrict(read_files=[a.bundle,a.shard],write_dirs=[a.out],
                     denied_files=a.deny)
    model,b = load_bundle(a.bundle,a.model_pin)
    graphs = load_domain(a.shard,sha256=a.shard_pin)
    cfg = b['config']
    seed = cfg['seed']
    ids = [g.gid for g in graphs]
    graphs = sorted(graphs,key=lambda g:g.gid)
    restore = np.argsort(np.argsort(ids))
    spec = b['input_spec']
    with torch.no_grad():
        frozen = model(pack([encode(g,spec) for g in graphs]))[0].double().numpy()
    rho = b['rho_hat']
    batch,base,R,v,(bar,pred,raw,residual,weak,folds) = observe(model,graphs,spec,seed,rho)
    def margin(logits):
        return logits[:,1]-logits[:,0]
    m0 = margin(base)
    q = R[:,1]-R[:,0]
    def change(metric):
        return np.sum(q*svec(metric-np.eye(cfg['d'])),axis=1)
    geo = m0+change(pred)
    results = {}
    for variant in a.variants:
        if kind(variant)!=cfg['kind']:
            raise ValueError('mismatched model')
        gate = weights(variant,residual,m0,geo,seed)
        if variant=='plain_source_gin':
            final = margin(frozen)
        elif variant=='ttbn_source_gin':
            final = m0
        elif variant=='ig_v11_geom_only':
            final = geo
        elif variant=='ig_v11_geom_raw_M':
            final = m0+change(raw)
        else:
            final = margin(adapt(deepcopy(model),batch,pred,gate))
        key = unit(a.run_id,a.source,a.target,seed,cfg['d'],variant)
        pin = save_predictions(a.out/(variant+'.npz'),ids,expit(final[restore]),unit=key)
        diagnostic_pin = write_npz(a.out/(variant+'.diagnostics.npz'),
            ids=ids,unit=np.asarray(key),f0_margin=m0[restore],delta_margin=(final-m0)[restore],
            coverage_residual=residual[restore],weak_dir_factor=weak[restore],
            zero_q=np.all(q==0,axis=1)[restore])
        results[variant] = dict(rho_hat=rho,diagnostic_sha256=diagnostic_pin,
                                unit=key,pin=pin,gate_mean=float(gate.mean()))
    save(a.out/'diagnostics.json',dict(audit=audit,model=a.model_pin,shard=a.shard_pin,
          folds=folds,valid_rate=float(v.mean()),results=results,seconds=time.monotonic()-start))


if __name__=='__main__':
    main()
