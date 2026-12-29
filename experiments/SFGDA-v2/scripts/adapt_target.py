"""One restricted CPU invocation per delivery. No labels, gradients or cache reuse."""
import argparse
import encodings.utf_32_le
import io
from pathlib import Path
import time

from common import FAMILIES, outputs, save, unit
import numpy as np
from scipy.special import expit
import torch
from sfgda.domain import load_domain
from sfgda.isolation import restrict
from sfgda._arrays import read_npz, write_npz, graph_ids
from sfgda.predictions import save_predictions
from src.model import pack, margin
from src.preprocessing import encode, replicate
from src.p3_gate import response, select
from src.source_trainer import load_bundle, manifest


@torch.inference_mode()
def infer(model, spec, graphs, kind):
    """Canonicalize reduction order. Keep the original shard order on disk."""
    graphs = sorted(graphs, key=lambda g: g.gid)
    data = [encode(g, spec) for g in graphs]
    batch = pack(data)
    if len(FAMILIES[kind]) == 1:
        result = {'0': margin(model(batch))}
    else:
        result = model.margins(batch, mean_only=kind == 'v2')
    if kind == 'v2':
        # A second blind probe, never a gate input. Four copies share ONE owner.
        _, inv = model.branches(pack([replicate(item, 4) for item in data]))
        result['copy4'] = margin(inv)
    return {key: value.numpy() for key, value in result.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('bundle', type=Path)
    p.add_argument('model_pin')
    p.add_argument('shard', type=Path)
    p.add_argument('shard_pin')
    p.add_argument('out', type=Path)
    p.add_argument('run_id')
    p.add_argument('source', type=int)
    p.add_argument('target', type=int)
    p.add_argument('seed', type=int)
    p.add_argument('kind', choices=FAMILIES)
    p.add_argument('mode')
    p.add_argument('--use-landlock', action='store_true', required=True)
    p.add_argument('--deny', type=Path, nargs='+', required=True)
    a = p.parse_args()
    if a.source == a.target or a.mode not in FAMILIES[a.kind]:
        p.error("invalid transfer or mode")
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(a.seed)
    # Warm codecs and lazy serialization imports before giving up filesystem access.
    dummy = io.BytesIO()
    torch.save(torch.zeros(1), dummy)
    dummy.seek(0)
    torch.load(dummy, weights_only=True)
    audit = restrict(read_files=[a.bundle, a.shard], write_dirs=[a.out], denied_files=a.deny)
    model, bundle = load_bundle(a.bundle, a.model_pin)
    cfg = dict(kind=a.kind, mode=a.mode, seed=a.seed)
    if bundle['config'] != cfg:
        raise ValueError("wrong delivery")
    key = unit(a.run_id, a.source, a.target, a.seed, a.kind)
    base = dict(bundle, config=dict(cfg, mode='frozen'))
    base.pop('p3_head', None)
    checkpoint = manifest(base)
    fixed = FAMILIES[a.kind]['frozen']
    vectors = {}
    if a.mode == 'frozen':
        graphs = load_domain(a.shard, sha256=a.shard_pin)
        ids = graph_ids([g.gid for g in graphs])
        start = time.monotonic()
        m = infer(model, bundle['input_spec'], graphs, a.kind)
        restore = np.argsort(np.argsort(ids))
        m = {k: v[restore] for k, v in m.items()}
        vectors.update(m)
    else:
        # This is an intermediate of the same blind task. No other head, source
        # audit, prior, ground truth or previous task is accessible.
        arms = ('0', 'var', 'both') if a.kind == 'plain' else ('0', 'inv', 'var', 'both')
        table = read_npz(a.shard, a.shard_pin, ('ids', 'unit', 'checkpoint', *arms),
                         ('copy4', 'mean_only', 'ext_only'))
        if table['unit'].item() != key or table['checkpoint'].item() != checkpoint:
            raise ValueError("response input does not match checkpoint or task")
        ids = graph_ids(table['ids'])
        m = {k: table[k] for k in arms}
        start = time.monotonic()
        vectors['h'] = response(m, bundle['p3_head'])
    results = {}
    for variant, shuffle, name in outputs(a.kind, a.mode):
        tag = unit(a.run_id, a.source, a.target, a.seed, name)
        if a.mode == 'frozen':
            arm = fixed[variant]
            final = m[arm]
            decision = dict(arm=arm)
        else:
            selected = select(m, vectors['h'], variant, ids=ids, shuffle_seed=shuffle)
            final = vectors[name] = selected.margin
            decision = dict(arm=selected.arm, bounds=selected.bounds, reasons=selected.reasons)
        if not np.isfinite(final).all():
            raise ValueError("nonfinite blind output")
        pin = save_predictions(a.out/f'{name}.npz', ids, expit(final), unit=tag)
        results[name] = dict(pin=pin, unit=tag, **decision)
    seconds = time.monotonic()-start
    table_pin = write_npz(a.out/'table.npz', ids=ids, unit=np.asarray(key),
                          checkpoint=np.asarray(checkpoint), **vectors)
    save(a.out/'receipt.json', dict(audit=audit, config=cfg, model=a.model_pin,
         shard=a.shard_pin, checkpoint=checkpoint, table=table_pin, results=results,
         seconds=seconds, device='cpu', peak_gpu_bytes=0))


if __name__ == '__main__':
    main()
