"""Fresh single-domain provider. No labels or optimizer state in the handoff."""
from time import perf_counter

from common import (check, confine, denials, label_file, load_labels, resource_receipt,
                    save, shard_file, source)
import numpy as np

from sfgda.domain import load_domain
from src import features, logreg_solver, preprocessing
from src.specrff_adapt import package, save_package


def train(folder, s, seed, model, shard_pin, label_pin, kind, gpu):
    out = folder/source(s, seed, model)
    shard, labels = shard_file(folder, s), label_file(folder, s)
    audit = confine('source_provider', [shard, labels], out, *denials(folder, s, seed, model))
    start = perf_counter()
    graphs = preprocessing.ordered(load_domain(shard, sha256=shard_pin))
    y = load_labels(labels, label_pin, [g.gid for g in graphs])
    check(np.unique(y).size == 2, 'single-class source')
    spec = preprocessing.fit(graphs, kind)
    X, encoder = features.source_features(graphs, spec, model, seed)
    w, b, convergence = logreg_solver.fit(X, y)
    bundle = package(model, seed, spec, encoder, w, b)
    pin = save_package(out/'model.bin', bundle)
    save(out/'receipt.json', dict(task=out.name, shard=shard_pin, labels=label_pin,
         model=pin, audit=audit, convergence=convergence, fits=1, retries=0, n=len(y),
         active_parameters=len(w)+1))
    resource_receipt(out, start, gpu)
