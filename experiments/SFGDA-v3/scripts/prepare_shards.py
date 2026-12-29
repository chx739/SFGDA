"""Trusted preparation with pinned class polarity, raw files and partition order."""
from dataclasses import replace
import io

import numpy as np

from common import (INDEX, RAW, ROOT, check, confine, digest, indices, raw_paths, read,
                    registrations, save, sha)
from sfgda.domain import write_domain
from sfgda.evaluation import read_binary_labels
from sfgda.graphs import load_tu, load_ogb
from sfgda.splits import load_partition, read_partition
from src.preprocessing import features, LABELS, INTEGER


def synthetic_inputs(raw):
    """Fixed, byte-pinned fixtures with five examples of each class per domain."""
    files = {raw/'sealed'/'forbidden': b'forbidden\n'}
    for name, shift, classes, _ in registrations(True).values():
        fields = dict(A=[], graph_indicator=[], node_labels=[], graph_labels=[])
        for gid in range(40):
            start = len(fields['graph_indicator'])+1
            count = 1 + gid//10 + (gid % 3) + int(name[-1])
            fields['graph_indicator'].extend([gid+1]*count)
            fields['node_labels'].extend((gid+j) % 5 for j in range(count))
            fields['A'].extend(f'{i},{i+1}' for i in range(start, start+count-1))
            fields['graph_labels'].append(classes[gid % 2])
        for k, p in raw_paths(raw, name).items():
            files[p] = ''.join(f'{x}\n' for x in fields[k]).encode()
        for i, p in enumerate(indices(raw, name, shift, True)):
            buf = io.BytesIO()
            ids = (np.arange(10*i, 10*i+10) + (2 if shift == 'edge' else 0)) % 40
            np.save(buf, ids[::-1], allow_pickle=False)
            files[p] = buf.getvalue()
    return files


def fixture_pins(raw, files):
    return {name: {k: digest(files[p]) for k, p in raw_paths(raw, name).items()}
            for name, *_ in registrations(True).values()}


def preparation_denials(raw, synthetic):
    return ([raw/'sealed', raw/'sealed'/'forbidden'] if synthetic else [raw]) + [ROOT/'sfgda/graphs.py']


def prepare(root, raw, synthetic, reg, pins):
    name, shift, classes, modality = reg
    check((synthetic and registrations(True)[root.name] == reg) or
          (not synthetic and raw == RAW), 'invalid preparation roster')
    out = root/'inputs'
    paths = raw_paths(raw, name, modality)
    parts = indices(raw, name, shift, synthetic)
    audit = confine('prepare_shards', [*paths.values(), *parts, *([] if synthetic else [INDEX])],
                    out, preparation_denials(raw, synthetic))
    if synthetic:
        fixture = synthetic_inputs(raw)
        check(pins == fixture_pins(raw, fixture)[name], 'unregistered fixture')
    check({k: sha(p) for k, p in paths.items()} == pins, 'raw file hash mismatch')
    if modality == INTEGER:
        graphs = [replace(g, edge_attributes=None) for g in load_ogb(raw/name)]
        labels = paths['graph-label.csv.gz']
    else:
        field = 'node_labels' if modality == LABELS else 'node_attributes'
        graphs = load_tu(raw/name, name, fields=[field])
        labels = paths['graph_labels']
    for graph in graphs:
        features(graph, modality)
    n = len(graphs)
    if synthetic:
        digests = [digest(fixture[p]) for p in parts]
        domains = read_partition(parts, sha256=digests, n_graphs=n)
    else:
        domains = load_partition(name, shift, n_graphs=n)
        digests = [read(INDEX)[p.name] for p in parts]
    y = read_binary_labels(labels, np.arange(n), n_graphs=n, classes=classes)
    check(pins == {k: sha(p) for k, p in paths.items()}, 'raw input changed')
    roster = []
    for i, ids in enumerate(domains):
        label = out/f'{i}.txt'
        with label.open('xb') as f:
            f.write(''.join(f'{classes[y[j]]}\n' for j in ids).encode())
        roster.append(dict(ids=ids.tolist(), shard=write_domain(out/f'{i}.npz', graphs, ids),
                           labels=sha(label), index=digests[i]))
    pin = save(out/'roster.json', dict(reg=reg, n=n, raw=pins, domains=roster))
    save(out/'receipt.json', dict(roster=pin, audit=audit))
