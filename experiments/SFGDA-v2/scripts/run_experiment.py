"""Run one registered phase. Each GPU has an independent queue of shifts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import itertools
import os
from pathlib import Path
import re
import subprocess

from common import (ROOT, FAMILIES, authorize, denials, grid, read, registrations, run,
                    save, sha, validate_devices)


def execute(a, root, reg, shift, approval, gpu_index):
    fixture = a.phase == 'synthetic'
    dataset = reg['dataset']
    root.mkdir()
    inputs = root/'inputs'
    options = (['--synthetic-parts', *a.synthetic_parts] if fixture else
               ['--approval-file', a.approval_file, '--pin', approval])
    run('prepare_shards', a.raw if fixture else a.raw/dataset, dataset, shift, inputs, *options)
    meta = read(inputs/'roster.json')
    if meta['classes'] != reg['classes']:
        raise ValueError("unregistered class order")
    plan = grid(a.run_id, a.phase, dataset, shift, approval, sha(inputs/'roster.json'), gpu_index)
    save(root/'grid.json', plan)
    sources = sorted({s for s, _ in plan['pairs']})
    source_pins = {}
    for s in sources:
        path = inputs/f'{s}.json'
        if read(path) != dict(domain=meta['domains'][s], n=meta['n'], classes=reg['classes']):
            raise ValueError("source metadata mismatch")
        source_pins[s] = sha(path)
    gpu = [] if gpu_index is None else ['--gpu-index', gpu_index]

    def process(item):
        s, seed, kind = item
        source = root/f'source_{s}_{seed}_{kind}'
        run('train_source', inputs, s, seed, kind, source, '--source-pin', source_pins[s],
            *gpu, *(['--fixture'] if fixture else []))
        pins = read(source/'receipt.json')['pins']
        receipts = {source.name: sha(source/'receipt.json')}
        for src, t in plan['pairs']:
            if s != src:
                continue
            task = root/f'blind_{s}_{t}_{seed}_{kind}'
            task.mkdir()
            shard = inputs/f'{t}.npz'
            shard_pin = meta['domains'][t]['pin']
            for mode in FAMILIES[kind]:
                out = task/mode
                out.mkdir()
                run('adapt_target', source/f'{mode}.pt', pins[mode], shard, shard_pin,
                    out, plan['id'], s, t, seed, kind, mode, '--use-landlock', '--deny',
                    *denials(root, s, t, seed, kind, mode), cwd=out)
                receipts[f'{task.name}/{mode}'] = sha(out/'receipt.json')
                if mode == 'frozen':
                    shard = out/'table.npz'
                    shard_pin = read(out/'receipt.json')['table']
        return receipts

    units = itertools.product(sources, plan['seeds'], FAMILIES)
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        receipts = {k: v for group in pool.map(process, units) for k, v in group.items()}
    if read(root/'grid.json') != plan:
        raise PermissionError("grid changed")
    return dict(grid=sha(root/'grid.json'), receipts=receipts)


def freeze_shifts(a, regs, approval):
    queues = [[] for _ in a.gpu_indices]
    for reg in regs:
        for i, shift in enumerate(reg['shifts']):
            queues[i % len(queues)].append((reg, shift))

    def device_queue(index, jobs):
        pins = {}
        for reg, shift in jobs:
            if a.phase != 'synthetic' and authorize(a) != approval:
                raise PermissionError("approval changed")
            name = reg['dataset']+'_'+shift
            pins[name] = execute(a, a.out/name, reg, shift, approval, index)
        return pins

    with ThreadPoolExecutor(max_workers=len(queues)) as pool:
        groups = pool.map(device_queue, a.gpu_indices, queues)
        return {name: value for group in groups for name, value in group.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('raw', type=Path)
    p.add_argument('phase', choices=['phase1', 'phase2', 'synthetic'])
    p.add_argument('run_id')
    p.add_argument('out', type=Path)
    devices = p.add_mutually_exclusive_group()
    devices.add_argument('--gpu-index', type=int)
    devices.add_argument('--gpu-indices', type=int, nargs='+')
    p.add_argument('--approval-file', type=Path)
    p.add_argument('--workers', type=int, default=12, help='source workers per GPU')
    p.add_argument('--synthetic-parts', type=Path, nargs=2)
    a = p.parse_args()
    a.gpu_indices = a.gpu_indices or [a.gpu_index]
    fixture = a.phase == 'synthetic'
    if not fixture or a.gpu_indices != [None]:
        validate_devices(a.gpu_indices)
    a.out, a.raw = a.out.resolve(), a.raw.resolve()
    if (a.workers < 1 or a.out.is_relative_to(ROOT)
            or not re.fullmatch(r'[A-Za-z0-9_-]+', a.run_id)):
        p.error("require positive workers, a simple run ID and external output")
    if fixture:
        if (not a.synthetic_parts or a.approval_file or a.raw.is_relative_to(ROOT)
                or any(x.resolve().is_relative_to(ROOT) for x in a.synthetic_parts)):
            p.error("external synthetic fixture and two partitions required")
        approval = None
    else:
        if not a.approval_file or a.synthetic_parts:
            p.error("external approval required")
        a.approval_file = a.approval_file.resolve(strict=True)
        approval = authorize(a)
    os.umask(0o077)
    a.out.mkdir()
    try:
        hardware = []
        if a.gpu_indices != [None]:
            hardware = subprocess.check_output(['nvidia-smi',
                '--query-gpu=index,uuid,pci.bus_id,name,memory.total,memory.used,utilization.gpu',
                '--format=csv,noheader'], text=True).splitlines()
        pins = freeze_shifts(a, registrations(a.phase), approval)
        save(a.out/'run.json', dict(run_id=a.run_id, phase=a.phase, workers=a.workers,
             gpu_indices=a.gpu_indices, hardware=hardware, approval=approval, shifts=pins))
        context = ['--run-pin', sha(a.out/'run.json')]
        if not fixture:
            context.extend(['--approval-file', a.approval_file])
        run('freeze_and_score', a.out, 'freeze', *context)
        joint = sha(a.out/'BLIND FREEZE.json')
        for role in ('score', 'rescore', 'verify'):
            run('freeze_and_score', a.out, role, *context, '--joint-pin', joint)
    except Exception as exc:
        save(a.out/'HOLD.json', dict(decision='HOLD', error=str(exc), rescored=False))
        raise


if __name__ == '__main__':
    main()
