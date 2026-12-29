"""Trusted splitter. Never give the adapter the raw directory or roster."""
import argparse
from pathlib import Path

from common import ROOT, external_record, registrations, save, sha, verify_approval
from sfgda.graphs import load_tu
from sfgda.splits import load_partition, read_partition
from sfgda.domain import write_domain


def main():
    p = argparse.ArgumentParser()
    p.add_argument('raw', type=Path)
    p.add_argument('dataset')
    p.add_argument('shift', choices=('node', 'edge'))
    p.add_argument('out', type=Path)
    p.add_argument('--synthetic-parts', nargs=2, type=Path)
    p.add_argument('--approval-file', type=Path)
    p.add_argument('--pin')
    a = p.parse_args()
    if a.out.resolve().is_relative_to(ROOT):
        p.error('external output required')
    if a.synthetic_parts:
        if a.dataset != 'Synthetic' or a.raw.resolve().is_relative_to(ROOT):
            p.error('external fixture only')
        reg = registrations('synthetic')[0]
    else:
        if not a.approval_file or sha(a.approval_file) != a.pin:
            raise PermissionError('approval mismatch')
        record = external_record(a.approval_file)
        verify_approval(record, record['id'], record['phase'], a.out.resolve().parents[1],
                        record.get('gpu_indices', [record.get('gpu_index')]), record['workers'])
        reg = next(r for r in registrations(record['phase']) if r['dataset'] == a.dataset)
        if (record.get('review') != 'PASS' or record.get('user_authorized') is not True
                or record.get('controller_approved') is not True
                or 'prepare_shards' not in record['actions']
                or a.out.resolve() != Path(record['output'])/f'{a.dataset}_{a.shift}'/'inputs'):
            raise PermissionError('unauthorized preparation')
        names = ('graph_indicator', 'A', 'graph_labels', *reg['tu_fields'])
        if record['raw'][a.dataset] != {k: sha(a.raw/f'{a.dataset}_{k}.txt') for k in names}:
            raise PermissionError('raw file identity')
    graphs = load_tu(a.raw, a.dataset, fields=reg['tu_fields'])
    n = len(graphs)
    parts = (read_partition(a.synthetic_parts, sha256=list(map(sha, a.synthetic_parts)), n_graphs=n)
             if a.synthetic_parts else load_partition(a.dataset, a.shift, n_graphs=n))
    labels = (a.raw/f'{a.dataset}_graph_labels.txt').read_bytes().splitlines()
    if len(labels) != n:
        raise ValueError('wrong label count')
    a.out.mkdir()
    domains = []
    for i, ids in enumerate(parts):
        path = a.out/f'{i}.txt'
        rows = [b'']*n
        for gid in ids:
            rows[gid] = labels[gid]
        with path.open('xb') as f:
            f.write(b'\n'.join(rows)+b'\n')
        domains.append(dict(ids=ids.tolist(), pin=write_domain(a.out/f'{i}.npz', graphs, ids),
                            labels=sha(path)))
        save(a.out/f'{i}.json', dict(classes=reg['classes'], n=n, domain=domains[-1]))
    save(a.out/'roster.json', dict(classes=reg['classes'], n=n, domains=domains))


if __name__ == '__main__':
    main()
