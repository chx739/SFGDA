"""Only the two validated parameter files and one unlabelled shard may be read."""
from time import perf_counter

from common import blind, check, confine, denials, resource_receipt, save, shard_file, source
from sfgda._arrays import write_npz
from sfgda.domain import load_domain
from src.edge_adapt import infer
from src.models import load_models


def predict(folder, s, t, seed, pins, shard_pin, keys, gpu):
    check(s != t, 'self-transfer')
    src = folder/source(s, seed)
    model, ctrl, target = src/'model.bin', src/'controls.bin', shard_file(folder, t)
    out = folder/blind(s, t, seed)
    audit = confine('blind_adapter', [model, ctrl, target], out, *denials(folder, s, seed, t))
    start = perf_counter()
    models = load_models(src, pins, keys, f'{folder.name}/{s}', seed)
    arrays, diag = infer(models, load_domain(target, sha256=shard_pin), keys)
    pin = write_npz(out/'pred.npz', **arrays, task=out.name, benchmark=folder.name)
    diag_pin = save(out/'diagnostics.json', diag)
    save(out/'receipt.json', dict(task=out.name, model=pins[0], controls=pins[1], shard=shard_pin,
         prediction=pin, diagnostics=diag_pin, rows=len(keys), retries=0, audit=audit))
    resource_receipt(out, start, gpu)
