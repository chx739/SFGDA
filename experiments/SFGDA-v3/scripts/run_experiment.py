"""Formal runs stop at the complete joint blind freeze until independently released."""
import argparse
from collections import deque
from multiprocessing import get_context, set_forkserver_preload
from multiprocessing.connection import wait
import os
from pathlib import Path
import re
import tempfile

from common import (EXP, FREEZE, HERE, ID, RAW, ROOT, blind, check, device_args, devices,
                    evals, external_record, raw_dirs, read, registrations, run, save, sha,
                    snapshot, source, sources, verify_approval)
from prepare_shards import prepare, synthetic_inputs, fixture_pins
from train_source import train
from adapt_target import predict


def schedule(queues, workers):
    """Fork only from a clean, single-threaded server with no data or CUDA context."""
    context = get_context('forkserver')
    live = {}
    try:
        while live or any(queues.values()):
            for gpu, queue in queues.items():
                while queue and sum(g == gpu for g, _ in live.values()) < workers:
                    function, args = queue.popleft()
                    task = context.Process(target=function, args=args)
                    task.start()
                    live[task.sentinel] = gpu, task
            for fd in wait(list(live)):
                gpu, task = live.pop(fd)
                task.join()
                code = task.exitcode
                task.close()
                check(code == 0, f"isolated task failed on device {gpu} (exit {code})")
    finally:
        for _, task in live.values():
            task.terminate()
            task.join()
            task.close()


def blind_run(a, gpu, record, roster):
    root, raw = a.out, a.raw
    synthetic = record is None
    regs = registrations(synthetic, a.phase, None if synthetic else record.get('official_codes'))
    if synthetic:
        files = synthetic_inputs(raw)
        raw.mkdir()
        for path, data in files.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('xb') as f:
                f.write(data)
        pins = fixture_pins(raw, files)
    else:
        pins = record['raw']
    jobs = {g: deque() for g in gpu}
    assignments = {b: gpu[i % len(gpu)] for i, b in enumerate(regs)}
    for b, reg in regs.items():
        folder = root/b
        (folder/'inputs').mkdir(parents=True)
        jobs[assignments[b]].append((prepare, (folder, raw, synthetic, reg, pins[reg[0]])))
    schedule(jobs, a.workers)
    receipts, domains = {}, {}
    denied = raw_dirs(raw, regs)
    for b, (_, _, classes, modality) in regs.items():
        folder = root/b
        inputs = folder/'inputs'
        receipts[b] = {'inputs': sha(inputs/'receipt.json')}
        meta = read(inputs/'roster.json', read(inputs/'receipt.json', receipts[b]['inputs'])['roster'])
        domains[b] = meta['domains']
        for s, seed, kind in sources(a.phase):
            (folder/source(s, seed, kind)).mkdir()
            src = domains[b][s]
            g = assignments[b]
            jobs[g].append((train, (folder, denied, s, seed, kind, src['shard'], src['labels'],
                                    classes, modality, g, a.epochs, roster)))
    print('Training', {g: len(q) for g, q in jobs.items()}, flush=True)
    schedule(jobs, a.workers)
    physical = {}
    for b in regs:
        folder = root/b
        bundles = {}
        g = assignments[b]
        for args in sources(a.phase):
            key = source(*args)
            path = folder/key/'receipt.json'
            receipts[b][key] = sha(path)
            receipt = read(path, receipts[b][key])
            bundles[key] = receipt['model']
            check(physical.setdefault(str(g), receipt['gpu']) == receipt['gpu'], 'device changed')
        for s, t, seed, kind in evals(a.phase):
            (folder/blind(s, t, seed, kind)).mkdir()
            pin = bundles[source(s, seed, kind)]
            jobs[g].append((predict, (folder, denied, a.run_id, s, t, seed, kind,
                                     pin, domains[b][t]['shard'], g, roster)))
    print('Adapting', {g: len(q) for g, q in jobs.items()}, physical, flush=True)
    schedule(jobs, a.workers)
    for b in regs:
        for args in evals(a.phase):
            key = blind(*args)
            receipts[b][key] = sha(root/b/key/'receipt.json')
    return dict(receipts=receipts, raw=pins, assignments=assignments, physical=physical)


def release(root, run_pin, joint, context):
    exit_pins = []
    for role in ('score', 'rescore'):
        run('freeze_and_score', root, role, '--run-pin', run_pin, '--joint-pin', joint, *context)
        exit_pins.append(sha(root/role/'receipt.json'))
    run('freeze_and_score', root, 'verify', '--run-pin', run_pin, '--joint-pin', joint,
        '--successful-receipts', *exit_pins, *context)
    stage = root/'.verified'
    for file in ('analysis.json', 'summary.json'):
        os.link(stage/file, root/file)
        (stage/file).unlink()
    stage.rmdir()


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument('action', choices=('synthetic', 'blind', 'release'))
    p.add_argument('run_id')
    p.add_argument('out', type=Path)
    p.add_argument('--phase', type=int, choices=(1, 2), default=1)
    p.add_argument('--approval-file', type=Path)
    p.add_argument('--scoring-approval', type=Path)
    p.add_argument('--fixture-epochs', type=int)
    device_args(p)
    a = p.parse_args()
    synthetic = a.action == 'synthetic'
    gpu = devices(a, synthetic)
    if gpu == [None]:
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
    a.out = a.out.absolute()
    if (not re.fullmatch('[A-Za-z0-9_-]+', a.run_id) or a.out.resolve() != a.out
            or a.out.is_relative_to(ROOT) or a.out.is_relative_to(RAW)):
        p.error('canonical external output and simple run ID required')
    a.epochs = 100 if a.fixture_epochs is None else a.fixture_epochs
    a.raw = a.out.parent/(a.out.name+'_synthetic') if synthetic else RAW
    context = ['--phase', a.phase, '--workers', a.workers,
               *(['--cpu-fixture'] if gpu == [None] else ['--gpu-indices', *gpu])]
    record = approval = best = None
    if synthetic:
        if (a.approval_file or a.scoring_approval or a.phase != 1 or not 1 <= a.epochs <= 100
                or not a.out.is_relative_to(Path(tempfile.gettempdir()).resolve())):
            p.error('synthetic fixtures require an external temporary directory')
        context.append('--synthetic')
    else:
        if not a.approval_file or a.fixture_epochs is not None:
            p.error('formal runs require controller authorization and the full epoch budget')
        approval = sha(a.approval_file)
        record = external_record(a.approval_file, approval)
        best = verify_approval(record, a.run_id, a.out, gpu, a.workers, phase=a.phase)
        context += ['--approval-file', a.approval_file]
    os.umask(0o077)
    if a.action == 'release':
        if not a.scoring_approval or a.scoring_approval.resolve() == a.approval_file.resolve():
            p.error('separate scoring release required')
        run_pin, joint = sha(a.out/'run.json'), sha(a.out/FREEZE)
        verify_approval(external_record(a.scoring_approval, sha(a.scoring_approval)),
                        a.run_id, a.out, gpu, a.workers, phase=a.phase, joint_pin=joint, run_pin=run_pin)
        try:
            release(a.out, run_pin, joint, context+['--scoring-approval', a.scoring_approval])
        except Exception as exc:
            save(a.out/'HOLD.json', dict(error=str(exc), rescored=False))
            raise
        return
    if a.scoring_approval:
        p.error('scoring approval is issued only after freeze')
    os.environ['PYTHONPATH'] = os.pathsep.join(map(str, (HERE, EXP, ROOT)))
    set_forkserver_preload(['common', 'prepare_shards', 'train_source', 'adapt_target'])
    code = snapshot()
    roster = dict(phase=a.phase, dev_best=best)
    a.out.mkdir()
    try:
        data = blind_run(a, gpu, record, roster)
        run_pin = save(a.out/'run.json', dict(**ID, **data, **roster, run_id=a.run_id,
                       synthetic=synthetic, gpu_indices=gpu, workers=a.workers, approval=approval,
                       snapshot=code, epochs=a.epochs))
        run('freeze_and_score', a.out, 'freeze', '--run-pin', run_pin, *context)
        stage = a.out/'.seal'
        os.link(stage/FREEZE, a.out/FREEZE)
        (stage/FREEZE).unlink()
        stage.rmdir()
        joint = sha(a.out/FREEZE)
        print(f'BLIND FREEZE {joint}', flush=True)
        if synthetic:
            release(a.out, run_pin, joint, context)
    except Exception as exc:
        save(a.out/'HOLD.json', dict(error=str(exc), rescored=False))
        raise


if __name__ == '__main__':
    main()
