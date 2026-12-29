"""One source domain, model and seed in a fresh provider process."""
import os
from time import perf_counter

from common import activate, check, confine, denies, save, source
import numpy as np
import torch
import torch._dynamo  # Load Adam dependencies before confinement.

from sfgda._arrays import checked_bytes
from sfgda.domain import load_domain
from src.source_trainer import provider, save_bundle

if os.environ.get('CUDA_VISIBLE_DEVICES') == '':
    torch.cuda.is_available()


def train(root, blocked, s, seed, kind, shard_pin, label_pin, classes, modality, gpu, epochs, roster):
    out = root/source(s, seed, kind)
    shard, labels = (root/'inputs'/f'{s}.{ext}' for ext in ('npz', 'txt'))
    audit = confine('train_source', [shard, labels], out, [*blocked, *denies(root, s, seed, kind)],
                    gpu=gpu is not None)
    start = perf_counter()
    device, physical = activate(gpu)
    graphs = load_domain(shard, sha256=shard_pin)
    mapping = {str(c).encode(): i for i, c in enumerate(classes)}
    y = np.array([mapping[v] for v in checked_bytes(labels, label_pin).splitlines()])
    check(len(graphs) == len(y), 'source length mismatch')
    bundle, diagnostics = provider(graphs, y, kind, seed, device, epochs, modality=modality, **roster)
    pin = save_bundle(out/'frozen.pt', bundle, **roster)
    diag = save(out/'source_diagnostics.json', diagnostics)
    save(out/'receipt.json', dict(source=s, seed=seed, kind=kind, gpu=physical, shard=shard_pin,
                                  labels=label_pin, model=pin, diagnostics=diag, audit=audit,
                                  seconds=perf_counter()-start))
