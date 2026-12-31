"""Single-domain, paired-seed source training from the authorized split only."""
from time import perf_counter

from common import confine, denials, label_file, load_labels, resource_receipt, save, sha, shard_file, source
from sfgda.domain import load_domain
from src import methods


def train(folder, s, seed, shard_pin, label_pin, kind, gpu):
    out = folder/source(s, seed)
    shard, labels = shard_file(folder, s), label_file(folder, s)
    audit = confine('source_provider', [shard, labels], out, *denials(folder, s, seed))
    start = perf_counter()
    graphs = load_domain(shard, sha256=shard_pin)
    y = load_labels(labels, label_pin, [g.gid for g in graphs])
    logs = methods.train(graphs, y, seed, kind, f'{folder.name}/{s}', out)
    pins = [sha(out/name) for name in methods.MODEL_FILES]
    save(out/'receipt.json', dict(task=out.name, shard=shard_pin, labels=label_pin,
                                  models=pins, audit=audit, retries=0, n=len(y), logs=logs))
    resource_receipt(out, start, gpu)
