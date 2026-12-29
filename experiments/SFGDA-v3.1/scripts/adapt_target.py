"""One package and one unlabeled target per blind Linux worker."""
from time import perf_counter

from common import blind, check, confine, denials, resource_receipt, save, shard_file, source
from sfgda._arrays import write_npz
from sfgda.domain import load_domain
from src.specrff_adapt import infer, load_package


def predict(folder, s, t, seed, model, package_pin, shard_pin, phase, dev_best, gpu):
    check(s != t, 'self-transfer')
    path = folder/source(s, seed, model)/'model.bin'
    target = shard_file(folder, t)
    out = folder/blind(s, t, seed, model)
    audit = confine('blind_adapter', [path, target], out, *denials(folder, s, seed, model, t))
    start = perf_counter()
    pkg = load_package(path, package_pin)
    check(pkg['model_id'] == model and pkg['config']['seed'] == seed, 'wrong provider')
    graphs = load_domain(target, sha256=shard_pin)
    arrays, diag = infer(pkg, graphs, phase, dev_best)
    pin = write_npz(out/'pred.npz', **arrays, checkpoint=pkg['sha256_manifest'], task=out.name,
                    benchmark=folder.name)
    diag_pin = save(out/'diagnostics.json', diag)
    save(out/'receipt.json', dict(task=out.name, model=package_pin, shard=shard_pin,
         prediction=pin, diagnostics=diag_pin, rows=len(arrays['names']), retries=0, audit=audit))
    resource_receipt(out, start, gpu)
