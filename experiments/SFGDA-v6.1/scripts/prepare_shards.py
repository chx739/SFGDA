"""Trusted loader. Only this role reads raw tables and pinned partitions."""
from dataclasses import replace
import gzip
import io
from pathlib import Path
import re
from time import perf_counter
from zipfile import ZipFile

from common import (INDEX, INDEX_SHA, PLAN, RAW, ROOT, check, confine, digest, indices, label_file,
                    raw_paths, read, registrations, resource_receipt, save, sha, shard_file)
import numpy as np

from sfgda._arrays import write_npz
from sfgda.domain import write_domain
from sfgda.evaluation import read_binary_labels
from sfgda.graphs import load_ogb, load_tu
from sfgda.splits import read_partition


def official_pair(path):
    """Trusted enrolment only. Release exactly the ascending FRANKENSTEIN code pair."""
    archive = Path(path)
    check(sha(archive) == PLAN['archives_sha256']['FRANKENSTEIN.zip'], 'unregistered TU archive')
    with ZipFile(archive) as source:
        candidates = [p for p in source.namelist()
                      if Path(p).name == 'FRANKENSTEIN_graph_labels.txt']
        check(len(candidates) == 1, 'ambiguous TU archive')
        codes = set()
        with source.open(candidates[0]) as stream:
            for line in stream:
                check(re.fullmatch(rb'[+-]?[0-9]+', line.strip()), 'invalid TU class')
                codes.add(int(line))
    check(len(codes) == 2, 'expected two distinct TU class codes')
    return sorted(codes)


def ogb_labels(path, n):
    """Read the two allowed exact binary encodings, without truncating fractional values."""
    codes = {b'0': 0, b'1': 1, b'0.0': 0, b'1.0': 1}
    with gzip.open(path, 'rb') as stream:
        y = np.fromiter((codes.get(line.strip(), -1) for line in stream), dtype=np.int64)
    check(y.shape == (n,) and (y >= 0).all(), 'invalid OGB label rows')
    return y


def synthetic_inputs(raw):
    """Small legal TU and OGB file sets. Each domain has both classes."""
    files = {raw/'sealed': b'denied\n'}
    for reg in registrations(True).values():
        name = reg['name']
        ogb = reg['loader'] == 'load_ogb'
        fields = {field: [] for field in raw_paths(raw, reg)}
        for gid in range(24):
            count = 2 + (gid + gid//5) % 4
            label = reg['classes'][gid % 2]
            if ogb:
                fields['num-node-list.csv.gz'].append(count)
                fields['num-edge-list.csv.gz'].append(count-1)
                fields['graph-label.csv.gz'].append(float(label) if gid % 4 < 2 else label)
                for i in range(count):
                    fields['node-feat.csv.gz'].append(f'{gid % 3},{i % 2}')
                for i in range(count-1):
                    fields['edge.csv.gz'].append(f'{i},{i+1}')
                    fields['edge-feat.csv.gz'].append('0,1')
            else:
                start = 1 + len(fields['graph_indicator'])
                fields['graph_indicator'].extend([gid+1]*count)
                fields['A'].extend(f'{i},{i+1}' for i in range(start, start+count-1))
                fields['graph_labels'].append(label)
                for i in range(count):
                    if reg['field'] == 'node_attributes':
                        fields['node_attributes'].append(f'{gid/5.},{i/4.},1.0')
                    else:
                        fields['node_labels'].append((gid+i) % 5)
        for key, path in raw_paths(raw, reg).items():
            rows = ''.join(f'{v}\n' for v in fields[key]).encode('ascii')
            files[path] = gzip.compress(rows, mtime=0) if ogb else rows
        for i, path in enumerate(indices(raw, reg, True)):
            ids = (np.arange(6*i, 6*i+6) + int(reg['shift'] == 'edge')) % 24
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
        check(reg['classes'] == [0, 1], 'unregistered OGB polarity')
        y = ogb_labels(paths['graph-label.csv.gz'], len(graphs))
    else:
        graphs = load_tu(raw/reg['name'], reg['name'], fields=[reg['field']])
        y = read_binary_labels(paths['graph_labels'], np.arange(len(graphs)),
                               n_graphs=len(graphs), classes=reg['classes'])
    n = len(graphs)
    for g in graphs:
        feature = getattr(g, reg['field'])
        check(feature is not None and g.edge_attributes is None and g.edge_labels is None,
              'unexpected input fields')
        if reg['kind'] == 'continuous_zscore':
            check(feature.dtype.kind == 'f', 'expected continuous features')
        else:
            check(reg['kind'] == 'categorical_vocab' and feature.dtype.kind in 'iu',
                  'expected categorical features')
    views = {k: read_partition(ps, sha256=[index[p.name] for p in ps], n_graphs=n)
             for k, ps in parts.items()}
    counts = overlap(views['node'], views['edge']) if both else None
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
