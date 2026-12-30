"""One fresh single-domain source provider per source and seed."""
from time import perf_counter

from common import confine, denials, label_file, load_labels, resource_receipt, save, shard_file, source
from sfgda.domain import load_domain
from src import base_specrff as base
from src import controls


def train(folder, s, seed, phase, shard_pin, label_pin, kind, gpu):
    out = folder/source(s, seed)
    shard, labels = shard_file(folder, s), label_file(folder, s)
    audit = confine('source_provider', [shard, labels], out, *denials(folder, s, seed))
    start = perf_counter()
    graphs = base.ordered(load_domain(shard, sha256=shard_pin))
    y = load_labels(labels, label_pin, [g.gid for g in graphs])
    model, params, log = controls.train(graphs, y, seed, kind, phase)
    pin = base.save_package(out/'model.bin', model)
    ctrl = base.save_controls(out/'controls.bin', params, phase)
    save(out/'receipt.json', dict(task=out.name, shard=shard_pin, labels=label_pin,
         model=pin, controls=ctrl, audit=audit, retries=0, n=len(y),
         active_parameters=len(model['primal_w'])+11, **log))
    resource_receipt(out, start, gpu)
