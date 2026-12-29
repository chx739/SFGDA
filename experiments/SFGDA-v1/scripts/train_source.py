import argparse
import time
from pathlib import Path
from common import read, save, sha, source_curve_path
import torch
from src.source_trainer import provider, KINDS
from sfgda.domain import load_domain
from sfgda.evaluation import read_binary_labels


def main():
    p = argparse.ArgumentParser()
    p.add_argument('inputs', type=Path)
    p.add_argument('source', type=int)
    p.add_argument('seed', type=int)
    p.add_argument('out', type=Path)
    p.add_argument('--kind', choices=KINDS, default='joint')
    p.add_argument('--gpu-index',type=int)
    p.add_argument('--d', type=int, choices=(4,8), default=4)
    p.add_argument('--source-pin', required=True)
    p.add_argument('--fixture', action='store_true')
    a = p.parse_args()
    start = time.monotonic()
    device = 'cpu'
    hardware = 'cpu'
    if a.gpu_index is not None:
        device = f'cuda:{a.gpu_index}'
        hardware = str(torch.cuda.get_device_properties(device).uuid)
    source_meta = a.inputs/f'{a.source}.json'
    if sha(source_meta) != a.source_pin:
        raise ValueError('untrusted source roster')
    meta = read(source_meta)
    dom = meta['domain']
    graphs = load_domain(a.inputs/f'{a.source}.npz',sha256=dom['pin'])
    path = a.inputs/f'{a.source}.txt'
    if sha(path)!=dom['labels'] or [g.gid for g in graphs]!=dom['ids']:
        raise ValueError('source identity')
    labels = read_binary_labels(path,dom['ids'],n_graphs=meta['n'],classes=meta['classes'])
    cfg = dict(kind=a.kind, seed=a.seed, d=a.d)
    bundle, curve = provider(graphs,labels,cfg,device,epochs=1 if a.fixture else 100)
    curve_path = source_curve_path(a.out)
    curve_path.parent.mkdir(parents=True, mode=0o700)
    save(curve_path, curve)
    with a.out.open('xb') as f:
        torch.save(bundle,f)
    save(a.out.with_suffix('.json'),dict(pin=sha(a.out),config=cfg,source=a.source,
         source_pin=a.source_pin, source_labels_sha256=dom['labels'], classes=meta['classes'],
         curve_sha256=sha(curve_path), rho_hat=bundle['rho_hat'], rho_ce=bundle['rho_ce'],
         shard=dom['pin'],device=device,hardware=hardware,
         seconds=time.monotonic()-start,peak_bytes=torch.cuda.max_memory_allocated(device)
         if device!='cpu' else 0, epochs=1 if a.fixture else 100,
         fits=1 if a.kind=='plain_source_gin' else 4, triggered=bundle['rho_hat']>0))


if __name__=='__main__':
    main()
