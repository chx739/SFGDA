"""One fresh single-domain source provider per source and seed."""
from time import perf_counter

from common import confine, denials, digest, label_file, load_labels, resource_receipt, save, shard_file, source
from sfgda.domain import load_domain
from src import preprocessing as base
from src import edge_adapt


def train(folder, s, seed, keys, shard_pin, label_pin, kind, gpu):
    out = folder/source(s, seed)
    shard, labels = shard_file(folder, s), label_file(folder, s)
    audit = confine('source_provider', [shard, labels], out, *denials(folder, s, seed))
    start = perf_counter()
    graphs = base.ordered(load_domain(shard, sha256=shard_pin))
    y = load_labels(labels, label_pin, [g.gid for g in graphs])
    main, controls, logs = edge_adapt.train(graphs, y, seed, kind, keys, f'{folder.name}/{s}')
    for name, blob in [('model', main), ('controls', controls)]:
        with (out/(name+'.bin')).open('xb') as stream:
            stream.write(blob)
    save(out/'receipt.json', dict(task=out.name, shard=shard_pin, labels=label_pin,
         model=digest(main), controls=digest(controls), audit=audit, retries=0, n=len(y), logs=logs))
    resource_receipt(out, start, gpu)
