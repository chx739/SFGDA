"""Trusted loader. Only this role reads raw tables and pinned partitions."""
from dataclasses import replace
import io
from time import perf_counter

from common import (INDEX, INDEX_SHA, RAW, ROOT, check, confine, digest, indices, label_file,
                    raw_paths, read, registrations, resource_receipt, save, sha, shard_file)
import numpy as np

from sfgda._arrays import write_npz
from sfgda.domain import write_domain
from sfgda.evaluation import read_binary_labels
from sfgda.graphs import load_ogb, load_tu
from sfgda.splits import read_partition
from src.base_specrff import features


def synthetic_inputs(raw):
    """Small full-roster TU fixtures. The two partitions deliberately overlap."""
    files = {raw/'sealed': b'denied\n'}
    for reg in registrations(True).values():
        name = reg['name']
        fields = dict(A=[], graph_indicator=[], node_labels=[], graph_labels=[])
        for gid in range(200):
            start = 1+len(fields['graph_indicator'])
            count = 1+(gid*7+gid//9+int(name[-1])) % 4
            fields['graph_indicator'].extend([gid+1]*count)
            fields['node_labels'].extend((gid+j+gid//11) % 6 for j in range(count))
            fields['A'].extend(f'{i},{i+1}' for i in range(start, start+count-1))
            fields['graph_labels'].append(reg['classes'][(gid+gid//7+gid//13) % 2])
        for k, path in raw_paths(raw, reg).items():
            files[path] = ''.join(f'{v}\n' for v in fields[k]).encode()
        for i, path in enumerate(indices(raw, reg, True)):
            ids = (np.arange(50*i, 50*i+50) + int(reg['shift'] == 'edge')) % 200
            buf = io.BytesIO()
            np.save(buf, ids[::-1], allow_pickle=False)
            files[path] = buf.getvalue()
    return files


def fixture_pins(raw, regs):
    files = synthetic_inputs(raw)
    pins = {r['name']: {k: digest(files[p]) for k, p in raw_paths(raw, r).items()}
            for r in regs.values()}
    return pins, {p.name: digest(v) for p, v in files.items() if p.suffix == '.npy'}


def overlap(left, right):
    return [[int(np.intersect1d(a, b, assume_unique=True).size) for b in right] for a in left]


def prep_denied(raw, synthetic):
    return [raw/'sealed'] if synthetic else [ROOT/'sfgda/graphs.py']


def prepare(folder, raw, reg, synthetic, pins, both, gpu):
    start = perf_counter()
    out = folder/'inputs'
    check((synthetic and registrations(True).get(folder.name) == reg and raw == folder.parent/'fixture')
          or (not synthetic and raw == RAW), 'wrong preparation roster')
    paths = raw_paths(raw, reg)
    parts = {reg['shift']: indices(raw, reg, synthetic)}
    if both:
        other = 'node' if reg['shift'] == 'edge' else 'edge'
        parts[other] = indices(raw, dict(reg, shift=other), synthetic)
    reads = [*paths.values(), *(p for group in parts.values() for p in group)]
    if not synthetic:
        reads.append(INDEX)
    audit = confine('preparer', reads, out, prep_denied(raw, synthetic),
                    (folder.parent/'score', folder.parent/'rescore'))
    if synthetic:
        fixture, index = fixture_pins(raw, registrations(True))
        check(fixture[reg['name']] == pins, 'unregistered synthetic inputs')
    else:
        index = read(INDEX, INDEX_SHA)
    check({k: sha(p) for k, p in paths.items()} == pins, 'raw digest mismatch')
    if reg['loader'] == 'load_ogb':
        graphs = [replace(g, edge_attributes=None) for g in load_ogb(raw/reg['name'])]
        labels = paths['graph-label.csv.gz']
    else:
        graphs = load_tu(raw/reg['name'], reg['name'], fields=[reg['field']])
        labels = paths['graph_labels']
    n = len(graphs)
    for g in graphs:
        features(g, reg['kind'])
    views = {k: read_partition(ps, sha256=[index[p.name] for p in ps], n_graphs=n)
             for k, ps in parts.items()}
    counts = overlap(views['node'], views['edge']) if both else None
    y = read_binary_labels(labels, np.arange(n), n_graphs=n, classes=reg['classes'])
    check({k: sha(p) for k, p in paths.items()} == pins, 'raw input changed during preparation')
    (out/'shards').mkdir()
    (out/'labels').mkdir()
    roster = []
    for dom, original in enumerate(views[reg['shift']]):
        ids = np.sort(original)
        index_pin = index[parts[reg['shift']][dom].name]
        roster.append(dict(ids=ids.tolist(), index=index_pin,
                      shard=write_domain(shard_file(folder, dom), graphs, ids),
                      labels=write_npz(label_file(folder, dom), ids=ids, y=y[ids])))
    pin = save(out/'roster.json', dict(reg=reg, n=n, raw=pins, domains=roster, overlap=counts))
    save(out/'receipt.json', dict(roster=pin, audit=audit))
    resource_receipt(out, start, gpu)
