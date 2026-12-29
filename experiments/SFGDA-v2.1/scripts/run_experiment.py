"""Joint R3 schedule. Formal runs stop at freeze for a separate controller release."""
import argparse
from collections import deque
from multiprocessing import get_context, set_forkserver_preload
from multiprocessing.connection import wait
import os
from pathlib import Path
import re
import tempfile

from common import (EVALS, EXP, FREEZE, HERE, ID, RAW, ROOT, SOURCES, blind, check,
                    device_args, devices, digest, external_record, package, raw_dirs, raw_paths,
                    read, registrations, run, save, sha, snapshot, source, verify_approval)
from prepare_shards import prepare, synthetic_inputs
from train_source import train
from infer_target import predict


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


def blind_run(a, synthetic, gpu, approval):
    root, raw = a.out, a.raw
    regs = registrations(synthetic)
    files = synthetic_inputs(raw) if synthetic else {}
    if synthetic:
        raw.mkdir()
        for path, data in files.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('xb') as f:
                f.write(data)
        pins = {name: {k: digest(files[p]) for k, p in raw_paths(raw, name).items()}
                for name, _, _ in regs.values()}
    else:
        pins = external_record(a.approval_file, approval)['raw']
    jobs = {g: deque() for g in gpu}
    assignments = {b: gpu[i % len(gpu)] for i, b in enumerate(regs)}
    for b, (name, _, _) in regs.items():
        folder = root/b
        (folder/'inputs').mkdir(parents=True)
        jobs[assignments[b]].append((prepare, (folder, raw, synthetic, pins[name])))
    schedule(jobs, a.workers)
    receipts, domains = {}, {}
    denied = raw_dirs(raw, synthetic)
    for b, (_, _, classes) in regs.items():
        folder = root/b
        inputs = folder/'inputs'
        receipts[b] = {'inputs': sha(inputs/'receipt.json')}
        meta = read(inputs/'roster.json', read(inputs/'receipt.json')['roster'])
        domains[b] = meta['domains']
        for s, seed, kind in SOURCES:
            out = folder/source(s, seed, kind)
            out.mkdir()
            src = domains[b][s]
            g = assignments[b]
            jobs[g].append((train, (folder, denied, s, seed, kind, src['shard'], src['labels'],
                                    classes, g, a.epochs)))
    schedule(jobs, a.workers)
    for b in regs:
        folder = root/b
        bundles = {}
        for args in SOURCES:
            key = source(*args)
            path = folder/key/'receipt.json'
            receipts[b][key] = sha(path)
            bundles[key] = read(path, receipts[b][key])['pins']
        for s, t, seed, kind in EVALS:
            (folder/blind(s, t, seed, kind)).mkdir()
            pin = bundles[source(s, seed, kind)][package(kind)]
            jobs[assignments[b]].append((predict, (folder, denied, a.run_id, s, t, seed, kind,
                                                  pin, domains[b][t]['shard'])))
    schedule(jobs, a.workers)
    for b in regs:
        for args in EVALS:
            key = blind(*args)
            receipts[b][key] = sha(root/b/key/'receipt.json')
    return dict(receipts=receipts, raw_tu_pins=pins, assignments=assignments)


def release(root, run_pin, joint, context):
    exit_pins = []
    for role in ('score', 'rescore'):
        run('freeze_and_score', root, role, '--run-pin', run_pin, '--joint-pin', joint, *context)
        exit_pins.append(sha(root/role/'receipt.json'))
    run('freeze_and_score', root, 'verify', '--run-pin', run_pin, '--joint-pin', joint,
        '--successful-receipts', *exit_pins, *context)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase', choices=('synthetic', 'blind', 'release'))
    p.add_argument('run_id')
    p.add_argument('out', type=Path)
    p.add_argument('--approval-file', type=Path)
    p.add_argument('--scoring-approval', type=Path)
    p.add_argument('--fixture-epochs', type=int)
    device_args(p)
    a = p.parse_args()
    synthetic = a.phase == 'synthetic'
    gpu = devices(a, synthetic)
    if gpu == [None]:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    a.out = a.out.absolute()
    if (not re.fullmatch('[A-Za-z0-9_-]+', a.run_id) or a.out.resolve() != a.out
            or a.out.is_relative_to(ROOT) or a.out.is_relative_to(RAW)):
        p.error("canonical external output and simple run ID required")
    a.epochs = 100 if a.fixture_epochs is None else a.fixture_epochs
    a.raw = a.out.parent/(a.out.name+'_synthetic') if synthetic else RAW
    context = ['--workers', a.workers, *(['--cpu-fixture'] if gpu == [None] else ['--gpu-indices', *gpu])]
    if synthetic:
        context.append('--synthetic')
    if synthetic:
        if (a.approval_file or a.scoring_approval or not 1 <= a.epochs <= 100
                or not a.out.is_relative_to(Path(tempfile.gettempdir()).resolve())):
            p.error("synthetic fixtures require an external temporary directory")
        approval = None
    else:
        if not a.approval_file or a.fixture_epochs is not None:
            p.error("formal runs require controller authorization and the full epoch budget")
        approval = sha(a.approval_file)
        verify_approval(external_record(a.approval_file, approval), a.run_id, a.out, gpu, a.workers)
        context += ['--approval-file', a.approval_file]
    os.umask(0o077)
    if a.phase == 'release':
        if not a.scoring_approval or a.scoring_approval.resolve() == a.approval_file.resolve():
            p.error("separate scoring release required")
        run_pin, joint = sha(a.out/'run.json'), sha(a.out/FREEZE)
        verify_approval(external_record(a.scoring_approval, sha(a.scoring_approval)),
                        a.run_id, a.out, gpu, a.workers, joint_pin=joint, run_pin=run_pin)
        release(a.out, run_pin, joint, context+['--scoring-approval', a.scoring_approval])
        return
    if a.scoring_approval:
        p.error("scoring approval is issued only after freeze")
    os.environ['PYTHONPATH'] = os.pathsep.join(map(str, (HERE, EXP, ROOT)))
    set_forkserver_preload(['common', 'prepare_shards', 'train_source', 'infer_target'])
    code = snapshot()
    a.out.mkdir()
    try:
        data = blind_run(a, synthetic, gpu, approval)
        run_pin = save(a.out/'run.json', dict(**ID, **data, run_id=a.run_id, synthetic=synthetic,
                       gpu_indices=gpu, workers=a.workers, approval=approval, snapshot=code, epochs=a.epochs))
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
