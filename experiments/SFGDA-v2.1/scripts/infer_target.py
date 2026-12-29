"""Single-checkpoint, single-shard frozen inference. No roster or label reads."""
import numpy as np
import torch
from scipy.special import expit

from common import (blind, check, config, confine, denies, package, save, source, unit)
from sfgda._arrays import write_npz
from sfgda.domain import load_domain
from sfgda.predictions import save_predictions
from src.diagnostics import infer
from src.model import deterministic
from src.oracles import combine
from src.source_trainer import load_bundle


def predict(root, raw_dirs, run_id, s, t, seed, kind, package_pin, shard_pin):
    check(s != t, "self-transfer")
    # Resolve the CPU kernel dispatch before Landlock denies /proc/cpuinfo.
    torch.backends.cpu.get_cpu_capability()
    path = root/source(s, seed, kind)/package(kind)
    target = root/'inputs'/f'{t}.npz'
    out = root/blind(s, t, seed, kind)
    audit = confine('infer_target', [path, target], out,
                    [*raw_dirs, *denies(root, s, seed, kind, t)])
    deterministic()
    model, bundle = load_bundle(path, package_pin)
    check(bundle['config'] == config(kind, seed), "model role mismatch")
    graphs = load_domain(target, sha256=shard_pin)
    raw, diag, probe = infer(model, bundle['input_spec'], graphs, kind)
    ids = np.array([g.gid for g in graphs], dtype=np.int64)
    key = unit(run_id, root.name, s, t, seed, kind)
    checkpoint = bundle['sha256_manifest']
    meta = dict(ids=ids, unit=key, kind=kind, checkpoint=checkpoint)
    order = (1, 2, 3) if kind.startswith('hop3_') else (0,)
    m = combine(raw) if len(order) == 3 else raw
    pins = {
        'pred.npz': save_predictions(out/'pred.npz', ids, expit(m), unit=key),
        'margins.npz': write_npz(out/'margins.npz', **meta, hop_order=order, margins=raw),
        'diagnostics.json': save(out/'diagnostics.json', diag)}
    if probe is not None:
        pins['copy_probe.npz'] = write_npz(out/'copy_probe.npz', **meta, **probe)
    save(out/'receipt.json', dict(unit=key, model=package_pin, shard=shard_pin,
                                  checkpoint=checkpoint, pins=pins, audit=audit))
