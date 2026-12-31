"""Read only one target shard and the same source/seed's frozen parameter packages."""
from time import perf_counter

from common import blind, check, confine, denials, resource_receipt, save, shard_file, source
from sfgda._arrays import write_npz
from sfgda.domain import load_domain
from src.methods import KEYS, MODEL_FILES, load_models, infer


def predict(folder, s, t, seed, pins, shard_pin, gpu):
    check(s != t, 'self-transfer')
    src = folder/source(s, seed)
    target = shard_file(folder, t)
    out = folder/blind(s, t, seed)
    files = [src/name for name in MODEL_FILES]
    audit = confine('blind_adapter', [*files, target], out, *denials(folder, s, seed, t))
    start = perf_counter()
    models = load_models(src, tuple(pins), f'{folder.name}/{s}', seed)
    arrays, diag = infer(models, load_domain(target, sha256=shard_pin))
    pin = write_npz(out/'pred.npz', **arrays, keys=KEYS, task=out.name, benchmark=folder.name)
    diag_pin = save(out/'diagnostics.json', diag)
    save(out/'receipt.json', dict(task=out.name, models=pins, shard=shard_pin, prediction=pin,
                                  diagnostics=diag_pin, rows=len(KEYS), retries=0, audit=audit))
    resource_receipt(out, start, gpu)
