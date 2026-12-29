"""Trusted preparation. Emit only geometry and ordered identities outside each domain."""
import io
from pathlib import Path

import numpy as np

from common import (INDEX, RAW, ROOT, check, confine, digest, indices, raw_paths, read,
                    registrations, save, sha)
from sfgda.domain import write_domain
from sfgda.evaluation import read_binary_labels
from sfgda.graphs import load_tu
from sfgda.splits import load_partition, read_partition
from src.diagnostics import structure
from src.preprocessing import tokens


def synthetic_inputs(raw):
    """Fixed tiny TU files. The synthetic branch accepts only these exact bytes."""
    files = {raw/'sealed'/'forbidden': b'forbidden\n'}
    for bench, (name, shift, classes) in registrations(True).items():
        fields = dict(A=[], graph_indicator=[], node_labels=[], graph_labels=[])
        for gid in range(16):
            start = len(fields['graph_indicator']) + 1
            count = 1 + gid//4 + (gid % 3) + int(name[-1])
            fields['graph_indicator'].extend([gid+1]*count)
            fields['node_labels'].extend((gid+j) % 5 for j in range(count))
            fields['A'].extend(f'{i},{i+1}' for i in range(start, start+count-1))
            fields['graph_labels'].append(classes[gid % 2])
        for k, p in raw_paths(raw, name).items():
            files[p] = ''.join(f'{x}\n' for x in fields[k]).encode()
        for i, p in enumerate(indices(raw, name, shift, True)):
            buf = io.BytesIO()
            ids = (np.arange(4*i, 4*i+4) + (2 if shift == 'edge' else 0)) % 16
            np.save(buf, ids[::-1], allow_pickle=False)
            files[p] = buf.getvalue()
    return files


def preparation_denials(raw, synthetic):
    if synthetic:
        return [raw/'sealed', raw/'sealed'/'forbidden', ROOT/'sfgda/graphs.py']
    return [raw/name for name in ('FRANKENSTEIN', 'ogbg-molhiv', 'DD') if (raw/name).is_dir()] + [
        raw, ROOT/'sfgda/graphs.py']


def prepare(root, raw, synthetic, pins):
    name, shift, classes = registrations(synthetic)[root.name]
    check(synthetic or raw == RAW, "invalid raw root")
    out = root/'inputs'
    paths = raw_paths(raw, name)
    parts = indices(raw, name, shift, synthetic)
    audit = confine('prepare_shards', [*paths.values(), *parts, *([] if synthetic else [INDEX])],
                    out, preparation_denials(raw, synthetic))
    raw_pins = {k: sha(p) for k, p in paths.items()}
    check(raw_pins == pins, "raw TU hash mismatch")
    graphs = load_tu(raw/name, name, fields=['node_labels'])
    for graph in graphs:
        tokens(graph)
    n = len(graphs)
    if synthetic:
        fixture = synthetic_inputs(raw)
        digests = [digest(fixture[p]) for p in parts]
        domains = read_partition(parts, sha256=digests, n_graphs=n)
    else:
        domains = load_partition(name, shift, n_graphs=n)
        digests = [read(INDEX)[p.name] for p in parts]
    y = read_binary_labels(paths['graph_labels'], np.arange(n), n_graphs=n, classes=classes)
    check(raw_pins == {k: sha(p) for k, p in paths.items()}, "raw input changed")
    roster = []
    for i, ids in enumerate(domains):
        labels = out/f'{i}.txt'
        with labels.open('xb') as f:
            f.write(''.join(f'{classes[y[j]]}\n' for j in ids).encode())
        roster.append(dict(ids=ids.tolist(), shard=write_domain(out/f'{i}.npz', graphs, ids),
                           labels=sha(labels), index=digests[i],
                           structure=structure([graphs[j] for j in ids])))
    pin = save(out/'roster.json', dict(dataset=name, shift=shift, n=n, classes=classes,
                                      raw_tu_pins=raw_pins, domains=roster))
    save(out/'receipt.json', dict(roster=pin, audit=audit))
