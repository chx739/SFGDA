"""Remote-only runner invariants. Set SFGDA71_GPU to run the isolated GPU integration test."""
from argparse import Namespace
from contextlib import ExitStack, contextmanager
from dataclasses import replace
import multiprocessing as mp
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

TESTS = Path(__file__).resolve().parent
sys.path[:0] = [str(TESTS.parent/'scripts'), str(TESTS)]
import run71
import protocol71 as p
import schedule71 as schedule
import workflow71 as w
import numpy as np
from common import (FREEZE, blind, canonical, digest, gpu_metadata, label_file, read, save,
                    sha, shard_file, source)
from sfgda._arrays import read_npz, write_npz
from sfgda.domain import write_domain
from test_model71 import fixture

B = 'synthetic'
TRAIN, EVAL = source(0, 2), blind(0, 1, 2)
BUDGET = dict(sources=1, transfers=1, conditions=39, rows=39, inherited_models=1, new_fits=5)


def job(root, t=None):
    return p.Job(root/'v7', root/'v71', B, 0, 2, t, 'a'*64, 'b'*64, 'c'*64, 18,
                 'd'*64 if t is None else None,
                 None if t is None else root/'v71'/B/TRAIN/'attempt_0000/aux.bin',
                 None if t is None else 'e'*64)


class TestRunner(unittest.TestCase):
    def test_budget(self):
        self.assertEqual(len(p.SOURCES)*len(p.BENCHMARKS), 220)
        self.assertEqual(len(p.CELLS)*len(p.BENCHMARKS)*len(p.KEYS), 25740)
        self.assertTrue(all(x != y for x, y, _ in p.CELLS))
        self.assertEqual(len(p.snapshot()), len(set(p.snapshot())))

    def test_approval(self):
        policy = dict(actions=['freeze'], main_key='G08', run_id='trial', snapshot={'a': 'pin'})
        record = dict(**policy, test_evidence='test', author='A', runner='B', controller='C',
                      reviewer='D', user_authorized=True, controller_approved=True, review='PASS')
        p.check_record(record, policy)
        for changes in [dict(review='HOLD'), dict(reviewer='A'), dict(reviewer='B'),
                        dict(controller_approved=1), dict(main_key='B'), dict(snapshot={}),
                        dict(run_id='other'), dict(test_evidence=''), dict(scoring_authorized=True)]:
            with self.assertRaises(PermissionError):
                p.check_record(dict(record, **changes), policy)
        release = dict(policy, actions=['score', 'rescore', 'verify'], scoring_authorized=True,
                       freeze_sha256='pin', run_sha256='pin')
        with self.assertRaises(PermissionError):
            p.check_record(record, release)
        p.check_record(dict(record, **release), release)
        with self.assertRaises(PermissionError):
            p.check_record(dict(record, **release), dict(release, freeze_sha256='new'))

    def test_task_permissions(self):
        root = Path('/example')
        provider = job(root)
        adapter = job(root, 1)
        for j in (provider, adapter):
            allowed, denied = j.paths()
            self.assertEqual(len(allowed), 3)
            self.assertFalse(set(allowed) & set(denied))
            self.assertIn(j.main, allowed)
            self.assertIn(j.main.with_name('controls.bin'), denied)
            self.assertIn(j.parent/'score/report.json', denied)
            self.assertIn(j.parent/B/EVAL/'pred.npz', denied)
            for i in range(4):
                self.assertEqual(label_file(j.parent/B, i) in allowed, j == provider and i == 0)
        self.assertIsNone(adapter.label_pin)
        self.assertIn(shard_file(adapter.parent/B, 0), adapter.paths()[1])
        self.assertIn(adapter.auxiliary, adapter.paths()[0])
        self.assertIn(adapter.auxiliary.with_name('receipt.json'), adapter.paths()[1])
        self.assertIn(root/'score/report.json', w.denied_scoring(Namespace(out=root, parent=root), 'rescore'))

    def test_limits(self):
        a = Namespace(heavy_cost=5, heavy_per_gpu=2, workers_per_gpu=12)
        gpu = dict(index=0, memory_mib=32000)
        peak = [[1200, 1600], [8000, 3000]]
        def can(live, heavy):
            return schedule.fits(a, gpu, live, heavy, peak, 80000)
        self.assertTrue(can([(0, False)]*11, False))
        self.assertFalse(can([(0, False)]*12, False))
        self.assertTrue(can([(1, True)]*2 + [(0, True)]*2, False))
        self.assertFalse(can([(0, True)]*2, True))
        self.assertFalse(can([(0, True)]*2 + [(0, False)]*2, False))
        a.heavy_cost = 1
        self.assertFalse(can([(0, True)]*2, True))
        peak[1][0] = 16000
        self.assertFalse(can([(0, True)], True))
        peak[0][1] = 50000
        self.assertFalse(can([(1, False)], False))

    def test_failed_attempt(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)
            (path/'attempt_0000').mkdir()
            self.assertEqual(schedule.previous(path), 1)
            (path/'attempt_0000/failure.json').touch()
            with self.assertRaises(ValueError):
                schedule.previous(path)
            schedule.commit(path/'launch.json', {'a': 1})
            with self.assertRaises(ValueError):
                schedule.commit(path/'launch.json', {'a': 2})
            self.assertEqual(read(path/'launch.json'), {'a': 1})

    def test_model_pin_and_seed(self):
        with tempfile.TemporaryDirectory() as td:
            j = job(Path(td))
            raw = fixture()[-1]
            j.main.parent.mkdir(parents=True)
            j.main.write_bytes(raw)
            j = replace(j, main_pin=digest(raw))
            self.assertEqual(p.main_model(j), raw)
            j.main.write_bytes(raw[:-1]+bytes([raw[-1] ^ 1]))
            with self.assertRaises(ValueError):
                p.main_model(j)
            other = replace(j, seed=1)
            other.main.parent.mkdir()
            other.main.write_bytes(raw)
            with self.assertRaises(ValueError):
                p.main_model(other)

    def test_incomplete_task_roster(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root/p.BENCHMARKS[0]).mkdir()
            with self.assertRaises(ValueError):
                w.task_paths(Namespace(out=root), {}, True)

    def test_gpu_evidence(self):
        c = dict(cuda=True, device='cuda:0', cuda_ms=1., matmul_count=4,
                 peak_reserved_bytes=100, peak_allocated_bytes=80)
        self.assertEqual(p.computation(dict(compute=c)), c)
        for k, v in [('cuda', False), ('device', 'cpu'), ('cuda_ms', 0), ('matmul_count', 0),
                     ('peak_reserved_bytes', 0), ('peak_allocated_bytes', 0)]:
            with self.assertRaises(ValueError):
                p.computation(dict(compute={**c, k: v}))

    def test_double_scoring(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            a = Namespace(out=root, parent=root/'old', score_approval_sha256='pass', freeze_pin='pin')
            pins = {}
            for role in p.ROLES:
                folder = root/role
                folder.mkdir()
                value = save(folder/'report.json', dict(freeze='pin', results={}))
                proof = dict(role=role, abi=1, denied=[os.path.relpath(x, folder)
                                                     for x in w.denied_scoring(a, role)])
                pins[role] = save(folder/'receipt.json', dict(audit=proof, role=role, approval='pass',
                                                              freeze='pin', report=value))
            self.assertEqual(w.compare(a, pins), (value, {}))
            # Even with a freshly computed matching receipt, unequal report bytes must fail.
            path = root/'rescore'
            altered = save(path/'changed', dict(freeze='pin', results={'unexpected': []}))
            (path/'changed').replace(path/'report.json')
            altered_row = dict(read(path/'receipt.json'), report=altered)
            pins['rescore'] = save(path/'altered', altered_row)
            (path/'altered').replace(path/'receipt.json')
            with self.assertRaisesRegex(ValueError, 'reports differ'):
                w.compare(a, pins)


@contextmanager
def tiny_fixture(a):
    """Shrink the roster only in test processes. No production approval or output."""
    assert a.parent.parent == a.out.parent and a.run_id == 'synthetic-test'
    with ExitStack() as stack:
        for module in (p, w):
            stack.enter_context(patch.multiple(module, BENCHMARKS=(B,), SOURCES=((0, 2),),
                                                CELLS=((0, 1, 2),)))
        stack.enter_context(patch.dict(w.PLAN, budget=BUDGET))
        stack.enter_context(patch.dict(w.PARENT, freeze_sha256=a.old_freeze))
        stack.enter_context(patch.object(w, 'external_record', side_effect=read))
        yield


def isolate_stage(a, func, *args):
    with tiny_fixture(a):
        func(a, *args)


def setup_fixture(root, gpu):
    parent, out = root/'v7', root/'v71'
    j = job(root)
    folder = parent/B
    train, y, target, base = fixture()
    train_ids = np.arange(len(train))
    targets = [replace(g, gid=len(train)+i) for i, g in enumerate(target)]
    inputs = train + targets
    for key in ('shards', 'labels'):
        (folder/'inputs'/key).mkdir(parents=True)
    doms = []
    for i, ids in enumerate([train_ids, np.arange(len(train), len(inputs)), train_ids[:2], train_ids[:4]]):
        doms.append(dict(ids=ids.tolist(), shard=write_domain(shard_file(folder, i), inputs, ids),
                         labels=write_npz(label_file(folder, i), ids=ids, y=y[:len(ids)])))
    j.main.parent.mkdir()
    j.main.write_bytes(base)
    for path in j.paths()[1] + job(root, 1).paths()[1] + [folder/source(0, 0)/'main.bin']:
        if path.is_relative_to(parent) and not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b'forbidden')
    shifts = {B: dict(providers={TRAIN: dict(models=[digest(base)])}, roster=dict(domains=doms))}
    old = save(parent/FREEZE, dict(shifts=shifts))
    identity = dict(synthetic=True, versions=dict(cuda=p.torch.version.cuda))
    out.mkdir()
    for role in p.ROLES:
        (out/role).mkdir()
    a = Namespace(out=out, parent=parent, old_freeze=old, run_id='synthetic-test', identity=identity,
                  launch=schedule.commit(out/'launch.json', identity), resume=False,
                  heavy_cost=5, heavy_per_gpu=1, workers_per_gpu=1, physical=gpu_metadata([gpu]),
                  approval=root/'fixture.json', score_approval=root/'fixture-score.json')
    a.approval_sha256 = save(a.approval, dict(synthetic=True))
    a.score_approval_sha256 = save(a.score_approval, dict(synthetic=True, role='scoring'))
    return a, shifts


@unittest.skipUnless(os.environ.get('SFGDA71_GPU'), 'remote GPU opt-in')
class TestGpuIntegration(unittest.TestCase):
    def test_transfer(self):
        mp.set_forkserver_preload(['gpu71', 'protocol71', 'workflow71'])
        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve()
            a, shifts = setup_fixture(root, int(os.environ['SFGDA71_GPU']))
            with tiny_fixture(a):
                records = {}
                for stage in (True, False):
                    schedule.phase(a, shifts, records, stage)
                self.assertEqual(len(records), 2)
                # Changing inaccessible labels and source inputs must not affect a fresh adapter.
                adapter, = p.jobs(a, shifts, records, False)
                repeat = root/'repeat'
                repeat.mkdir()
                hidden = [label_file(a.parent/B, 1), shard_file(a.parent/B, 0),
                          a.parent/B/EVAL/'pred.npz', a.parent/'score/report.json']
                saved = {f: f.read_bytes() for f in hidden}
                for f in hidden:
                    f.write_bytes(b'corrupted synthetic held-out data')
                run71.child(p.worker, adapter, repeat, next(iter(a.physical.values())))
                for f, raw in saved.items():
                    f.write_bytes(raw)
                self.assertEqual(sha(repeat/'pred.npz'), records[adapter.key]['output'])
                a.resume = True
                resumed = {}
                for stage in (True, False):
                    self.assertEqual(schedule.phase(a, shifts, resumed, stage)['reused'], 1)
                self.assertEqual(resumed, records)
                a.run_pin = schedule.commit(a.out/'run.json', dict(launch=a.launch, records=records,
                                                                  timing={}))
                staging = a.out/'.seal'
                staging.mkdir()
                run71.child(isolate_stage, a, w.coordinator, records, staging)
                w.publish(staging, FREEZE)
                a.freeze_pin = sha(a.out/FREEZE)
                run71.child(isolate_stage, a, w.coordinator, records, None)
                pins = {}
                for role in p.ROLES:
                    run71.child(isolate_stage, a, w.scorer, records, role)
                    pins[role] = sha(a.out/role/'receipt.json')
                _, report = w.compare(a, pins)
                self.assertEqual(len(report[B][0]['rows']), 39)
                self.assertFalse((a.out/'summary.json').exists())
                rec = records[B+'/'+EVAL]
                path = p.unit(a.out, B+'/'+EVAL, rec)
                z = read_npz(path/'pred.npz', rec['output'], p.FIELDS)
                z['hard'][0, 0] ^= 1
                pin = write_npz(root/'pred.npz', **z)
                with self.assertRaises(ValueError):
                    p.predictions(root, pin, read(path/'receipt.json')['diag'], z['ids'])


if __name__ == '__main__':
    unittest.main()
