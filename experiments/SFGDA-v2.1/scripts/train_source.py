"""One source, architecture and seed per fresh Landlock process."""
import os
import numpy as np
import torch
import torch._dynamo  # Preload Adam dependencies before confinement, without initializing CUDA.

from common import check, confine, denies, save, source
from sfgda._arrays import checked_bytes
from sfgda.domain import load_domain
from src.source_trainer import provider, save_bundle

# Cache absence before forking CPU-only synthetic workers.
if os.environ.get("CUDA_VISIBLE_DEVICES") == "":
    torch.cuda.is_available()


def train(root, raw_dirs, s, seed, kind, shard_pin, label_pin, classes, gpu, epochs):
    out = root/source(s, seed, kind)
    shard, labels = (root/'inputs'/f'{s}.{ext}' for ext in ('npz', 'txt'))
    denied = [*raw_dirs, *denies(root, s, seed, kind)]
    audit = confine('train_source', [shard, labels], out, denied, gpu=gpu is not None)
    device = 'cpu'
    if gpu is not None:
        torch.cuda.set_device(gpu)
        device = f'cuda:{gpu}'
    graphs = load_domain(shard, sha256=shard_pin)
    mapping = {str(c).encode(): i for i, c in enumerate(classes)}
    y = np.array([mapping[v] for v in checked_bytes(labels, label_pin).splitlines()])
    check(len(graphs) == len(y), "source length mismatch")
    packages, diagnostics = provider(graphs, y, kind, seed, device, epochs)
    pins = {key+'.pt': save_bundle(out/(key+'.pt'), bundle) for key, bundle in packages.items()}
    diag = save(out/'source_diagnostics.json', diagnostics)
    if gpu is not None:
        torch.cuda.synchronize(gpu)
    save(out/'receipt.json', dict(source=s, seed=seed, kind=kind, gpu=gpu, shard=shard_pin,
                                  labels=label_pin, pins=pins, diagnostics=diag, audit=audit))
