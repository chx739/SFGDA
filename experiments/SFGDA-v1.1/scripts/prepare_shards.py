"""Trusted TU service. Preserve global IDs with blank rows outside each domain."""
import argparse
from pathlib import Path

from common import PLAN, read, save, sha
from sfgda.graphs import load_tu
from sfgda.splits import load_partition, read_partition
from sfgda.domain import write_domain


def main():
    p = argparse.ArgumentParser()
    p.add_argument('raw', type=Path)
    p.add_argument('dataset')
    p.add_argument('shift', choices=('node','edge'))
    p.add_argument('out', type=Path)
    p.add_argument('--synthetic-parts', nargs='+', type=Path)
    p.add_argument('--approval-file',type=Path)
    p.add_argument('--pin')
    a = p.parse_args()
    if a.synthetic_parts:
        if a.dataset!='Synthetic':
            p.error('fixture only')
        fields, classes = ['node_labels'], [0,1]
    else:
        reg = next(r for r in PLAN['dataset_registrations'] if r['dataset']==a.dataset)
        fields, classes = reg['tu_fields'], reg['classes']
        if not a.approval_file or sha(a.approval_file)!=a.pin:
            raise PermissionError('approval mismatch')
        raw = read(a.approval_file)['raw'][a.dataset]
        names = ('graph_indicator','A','graph_labels',*fields)
        if raw!={name:sha(a.raw/f'{a.dataset}_{name}.txt') for name in names}:
            raise PermissionError('raw identity')
    graphs = load_tu(a.raw, a.dataset, fields=fields)
    n = len(graphs)
    parts = (read_partition(a.synthetic_parts,sha256=list(map(sha,a.synthetic_parts)),n_graphs=n)
             if a.synthetic_parts else load_partition(a.dataset,a.shift,n_graphs=n))
    labels = (a.raw/f'{a.dataset}_graph_labels.txt').read_bytes().splitlines()
    if len(labels)!=n:
        raise ValueError('wrong label count')
    a.out.mkdir()
    domains = []
    for i,ids in enumerate(parts):
        shard = a.out/f'{i}.npz'
        path = a.out/f'{i}.txt'
        rows = [b'']*n
        for gid in ids:
            rows[gid] = labels[gid]
        with path.open('xb') as f:
            f.write(b'\n'.join(rows)+b'\n')
        domains.append(dict(ids=ids.tolist(), pin=write_domain(shard,graphs,ids),
                            labels=sha(path)))
        save(a.out/f'{i}.json', dict(classes=classes,n=n,domain=domains[-1]))
    save(a.out/'roster.json', dict(classes=classes,n=n,domains=domains))


if __name__=='__main__':
    main()
