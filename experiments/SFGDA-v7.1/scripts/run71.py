"""SFGDA-v7.1. Manifest and smoke do not create production output directories."""
import argparse
import fcntl
import multiprocessing as mp
import os
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
ROOT = EXP.parents[1]
V7 = EXP.parent/'SFGDA-v7'
SEARCH = [EXP/'src', HERE, V7, V7/'scripts', ROOT]
sys.path[:0] = list(map(str, SEARCH))
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS',
            'PYTHONDONTWRITEBYTECODE'):
    os.environ[key] = '1'
os.environ.update(CUBLAS_WORKSPACE_CONFIG=':4096:8', CUDA_CACHE_DISABLE='1')

from common import FREEZE, canonical, check, gpu_metadata, read, save, sha
from gpu71 import smoke


def child(function, *args):
    context = mp.get_context('forkserver')
    process = context.Process(target=function, args=args)
    process.start()
    process.join()
    code = process.exitcode
    process.close()
    check(code == 0, f'{function.__name__} failed with exit {code}')


def options():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--stage', choices=('smoke', 'manifest', 'blind', 'score'), required=True)
    parser.add_argument('--model-smoke', action='store_true')
    parser.add_argument('--capacity', type=int)
    parser.add_argument('--gpu-indices', nargs='+', type=int, required=True)
    parser.add_argument('--workers-per-gpu', type=int, default=12)
    parser.add_argument('--heavy-per-gpu', type=int, default=2)
    parser.add_argument('--heavy-cost', type=int, default=5)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--parent', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--run-id')
    for key in ('approval', 'score-approval'):
        parser.add_argument('--'+key, type=Path)
        parser.add_argument('--'+key+'-sha256')
    a = parser.parse_args()
    ids = a.gpu_indices
    check(os.geteuid() != 0 and 1 <= len(set(ids)) == len(ids) <= 2 and min(ids) >= 0,
          'expected non-root worker with one or two physical GPU indices')
    a.physical = gpu_metadata(ids)
    check(all(gpu.get('uuid') for gpu in a.physical.values()) and
          len(set(gpu['uuid'] for gpu in a.physical.values())) == len(ids), 'GPU query failed')
    check((not a.model_smoke or a.stage == 'smoke') and (not a.resume or a.stage == 'blind')
          and (a.stage == 'score' or not (a.score_approval or a.score_approval_sha256)),
          'invalid stage options')
    return a


def main():
    os.umask(0o077)
    a = options()
    if a.capacity is not None:
        check(a.stage == 'smoke' and 2 <= a.capacity <= 10284, 'invalid capacity probe')
    if a.model_smoke or a.capacity:
        SEARCH.append(EXP/'tests')
        sys.path.append(str(EXP/'tests'))
    os.environ['PYTHONPATH'] = os.pathsep.join(map(str, SEARCH))
    if a.stage == 'smoke':
        mp.set_forkserver_preload(['gpu71'])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root/'allowed').write_bytes(b'public')
            (root/'forbidden').write_bytes(b'held out')
            for index, gpu in a.physical.items():
                (root/index).mkdir()
                child(smoke, gpu, root, a.model_smoke, a.capacity)
                print(canonical(read(root/index/'smoke.json')).decode(), end='', flush=True)
        return

    from protocol71 import authorize, manifest
    if a.stage == 'manifest':
        print(canonical(manifest(a)).decode(), end='')
        return
    from workflow71 import blind_stage, score_stage
    mp.set_forkserver_preload(['gpu71', 'protocol71', 'workflow71', 'v71model', 'metrics71'])
    authorize(a)
    root = a.out
    if a.stage == 'blind' and not a.resume:
        root.mkdir()
    # A process-scoped lock prevents concurrent resume or scoring. Never replace old outputs.
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        check(not (root/'HOLD.json').exists() and not (root/'summary.json').exists(), 'closed run')
        check((root/FREEZE).exists() == (a.stage == 'score'), 'wrong blind/score boundary')
        try:
            if a.stage == 'blind':
                blind_stage(a, child)
                print('BLIND FREEZE', sha(root/FREEZE), flush=True)
            else:
                score_stage(a, child)
                print('INDEPENDENT VERIFY rescored=True', sha(root/'summary.json'), flush=True)
        except Exception as exc:
            save(root/'HOLD.json', dict(stage=a.stage, error=str(exc), rescored=False))
            raise
    finally:
        os.close(fd)


if __name__ == '__main__':
    main()
