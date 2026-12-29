"""One frozen package and exactly one unlabeled target shard per isolated process."""
from time import perf_counter

from common import activate, blind, check, confine, denies, save, source, unit
import numpy as np
import torch

from sfgda._arrays import write_npz
from sfgda.domain import load_domain
from src.model import deterministic
from src.specshift_adapt import infer
from src.source_trainer import load_bundle


def predict(root, blocked, run_id, s, t, seed, kind, package_pin, shard_pin, gpu, roster):
    check(s != t, 'self-transfer')
    torch.backends.cpu.get_cpu_capability()
    path = root/source(s, seed, kind)/'frozen.pt'
    target = root/'inputs'/f'{t}.npz'
    out = root/blind(s, t, seed, kind)
    audit = confine('adapt_target', [path, target], out,
                    [*blocked, *denies(root, s, seed, kind, t)], gpu=gpu is not None)
    start = perf_counter()
    deterministic()
    device, physical = activate(gpu)
    model, bundle = load_bundle(path, package_pin, **roster)
    check(bundle['config'] == dict(kind=kind, seed=seed), 'model role mismatch')
    graphs = load_domain(target, sha256=shard_pin)
    arrays, diag, timings = infer(model, bundle, graphs, device, **roster)
    key = unit(run_id, root.name, s, t, seed, kind)
    pin = write_npz(out/'pred.npz', ids=np.array([g.gid for g in graphs], np.int64), unit=key,
                    checkpoint=bundle['sha256_manifest'], **arrays)
    diagnostic = save(out/'diagnostics.json', diag)
    save(out/'receipt.json', dict(unit=key, model=package_pin, shard=shard_pin, gpu=physical,
                                  prediction=pin, diagnostics=diagnostic, audit=audit,
                                  timings=timings, seconds=perf_counter()-start))
