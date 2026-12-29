"""One source, family and seed per fresh GPU process."""
import argparse
from pathlib import Path
import time

from common import read, save, sha
import torch
from src.source_trainer import provider, save_bundle, HEADS
from sfgda.domain import load_domain
from sfgda.evaluation import read_binary_labels


def main():
    p = argparse.ArgumentParser()
    p.add_argument('inputs', type=Path)
    p.add_argument('source', type=int)
    p.add_argument('seed', type=int)
    p.add_argument('kind', choices=HEADS)
    p.add_argument('out', type=Path)
    p.add_argument('--gpu-index', type=int)
    p.add_argument('--source-pin', required=True)
    p.add_argument('--fixture', action='store_true')
    a = p.parse_args()
    start = time.monotonic()
    device, hardware = 'cpu', None
    if a.gpu_index is not None:
        torch.cuda.set_device(a.gpu_index)
        device = f'cuda:{a.gpu_index}'
        props = torch.cuda.get_device_properties(device)
        hardware = dict(uuid=str(props.uuid), name=props.name, memory=props.total_memory)
    elif not a.fixture:
        p.error("GPU index required")
    source = a.inputs/f'{a.source}.json'
    if sha(source) != a.source_pin:
        raise ValueError('source metadata changed')
    meta = read(source)
    dom = meta['domain']
    graphs = load_domain(a.inputs/f'{a.source}.npz', sha256=dom['pin'])
    path = a.inputs/f'{a.source}.txt'
    if sha(path) != dom['labels'] or [g.gid for g in graphs] != dom['ids']:
        raise ValueError('source identity mismatch')
    y = read_binary_labels(path, dom['ids'], n_graphs=meta['n'], classes=meta['classes'])
    epochs = 1 if a.fixture else 100
    packages, audit = provider(graphs, y, a.kind, a.seed, device, epochs)
    a.out.mkdir(mode=0o700)
    save(a.out/'audit.json', audit)
    pins = {mode: save_bundle(a.out/f'{mode}.pt', bundle) for mode, bundle in packages.items()}
    if hardware:
        torch.cuda.synchronize()
    save(a.out/'receipt.json', dict(pins=pins, kind=a.kind, source=a.source, seed=a.seed,
         source_pin=a.source_pin, source_labels=dom['labels'], classes=meta['classes'],
         audit=sha(a.out/'audit.json'), shard=dom['pin'], device=device, hardware=hardware,
         seconds=time.monotonic()-start, peak_bytes=torch.cuda.max_memory_allocated() if hardware else 0,
         epochs=epochs, fits=audit['fits'], sizes={m: (a.out/f'{m}.pt').stat().st_size for m in pins}))


if __name__ == '__main__':
    main()
