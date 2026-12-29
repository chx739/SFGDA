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
from src.metric_solver import rotate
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
    p.add_argument('--use-landlock',action='store_true')
    p.add_argument('--deny',type=Path,nargs='+')
    a = p.parse_args()
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    # Resolve PyTorch lazy serialization imports without opening any data.
    import io
    dummy = io.BytesIO()
    torch.save(torch.zeros(1), dummy)
    dummy.seek(0)
    torch.load(dummy, weights_only=True)
    audit = restrict(read_files=[a.bundle,a.shard],write_dirs=[a.out],
                     denied_files=a.deny or []) if a.use_landlock else None
    model,b = load_bundle(a.bundle,a.model_pin)
    graphs = load_domain(a.shard,sha256=a.shard_pin)
    cfg = b['config']
    seed = cfg['seed']
    cache = {}
    results = {}
    forward_counts = {}
    ids = [g.gid for g in graphs]
    for variant in a.variants:
        if kind(variant)!=cfg['kind']:
            raise ValueError('mismatched model')
        control = variant if variant in ('ctrl_random_nonedge','ctrl_masked_edge') else 'full'
        if control not in cache:
            counts = []
            cache[control] = observe(model,graphs,b['input_spec'],seed,control,counts)
            forward_counts[control] = dict(per_graph=counts,
                total=sum(c['total'] for c in counts),
                counterfactual=sum(c['counterfactual'] for c in counts))
        base,D,v,R = cache[control]
        mode = variant if variant in ('unit','scalar','diagonal','ctrl_random_rot_metric') else 'full'
        rho = b['rho_hat']
        if variant in ('joint_frozen_id','plain_source_gin','unit'):
            mode,rho = 'unit',0.
        elif variant=='ig_direct_rho1':
            rho = 1.
        elif variant=='ig_source_ce_rho':
            rho = b['rho_ce']
        delta,diag = rotate(D,v,R,seed,mode)
        margin = base[:,1]-base[:,0]
        raw_delta = delta[:,1]-delta[:,0]
        diff = rho*raw_delta
        prob = expit(margin+diff)
        key = unit(a.run_id,a.source,a.target,seed,cfg['d'],variant)
        pin = save_predictions(a.out/(variant+'.npz'),ids,prob,unit=key)
        diagnostic_pin = write_npz(a.out/(variant+'.diagnostics.npz'),
            ids=ids, unit=np.asarray(key), f0_margin=margin, delta_margin=raw_delta,
            coverage_residual=[r['residual'] for r in diag['graphs']],
            weak_dir_factor=[r['weak'] for r in diag['graphs']],
            zero_q=np.all(R[:,1]==R[:,0], axis=1))
        diag.update(rho=rho, rho_hat=b['rho_hat'], rho_ce=b['rho_ce'],
                    diagnostic_sha256=diagnostic_pin, forward_group=control,
                    forward_passes=forward_counts[control]['total'],
                    margin=margin.tolist(),change=diff.tolist(),
                    flip_rate=float(np.mean((prob>=.5)!=(margin>=0))),
                    valid_rate=float(v.mean()), valid_graph_rate=float(v.any(1).mean()),
                    unit=key,pin=pin)
        results[variant] = diag
    save(a.out/'diagnostics.json',dict(audit=audit,model=a.model_pin,shard=a.shard_pin,
          forward_counts=forward_counts, results=results,seconds=time.monotonic()-start,peak_gpu_bytes=0))


if __name__=='__main__':
    main()
