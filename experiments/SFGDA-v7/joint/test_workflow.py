"""Remote Linux only. Generated fixtures, all 5,129 conditions, no real data or devices."""
import argparse
from copy import deepcopy
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import control as c
from common import FREEZE, blind, label_file, read, save, sha, shard_file, source
from inherit_v7 import inherited, parent_pins
import run_joint as runner


class Contracts(unittest.TestCase):
    def test_approval_scope(self):
        rule = dict(actions=['train_source', 'adapt_target', 'resume_interrupted', 'freeze'],
                    snapshot={'a.py': '8'*64}, run_id='qa', parent={'rescored': True},
                    budget=c.BUDGET, workers=8, main_key='V7-0374')
        good = dict(**rule, test_evidence='qa', author='one', reviewer='two', controller='three',
                    runner='four', review='PASS', controller_approved=True, user_authorized=True)
        c.verify_approval(good, rule)
        for diff in (dict(test_evidence=None), dict(reviewer='one'), dict(runner='two'),
                     dict(review='HOLD'), dict(user_authorized=False), dict(controller_approved=False),
                     dict(workers=9), dict(snapshot={}), dict(scoring_authorized=True),
                     dict(parent={'rescored': 1}), dict(main_key='V7-0001')):
            self.assertRaises(PermissionError, c.verify_approval, {**good, **diff}, rule)
        release = dict(rule, actions=['score', 'rescore', 'verify'], scoring_authorized=True,
                       run_sha256='a'*64, freeze_sha256='b'*64)
        self.assertRaises(PermissionError, c.verify_approval, good, release)
        granted = {**good, **release}
        c.verify_approval(granted, release)
        self.assertRaises(PermissionError, c.verify_approval, dict(granted, run_sha256='c'*64), release)
        self.assertRaises(PermissionError, c.external_record, None, None)
        self.assertEqual(len(c.KEYS), 5129)
        self.assertEqual(c.BUDGET, dict(sources=220, transfers=660, logical_rows=3385140))
        self.assertEqual((c.MAX_LARGE, c.WORKERS_PER_GPU, c.MAX_WORKERS), (8, 12, 24))

    def test_worker_limits_by_gpu_count(self):
        parser = argparse.ArgumentParser(allow_abbrev=False)
        c.arguments(parser)
        with TemporaryDirectory() as temp:
            base = ['--out', str(Path(temp).resolve()/'qa'), '--run-id', 'qa']
            for gpus, limit in [(['1'], 12), (['0', '1'], 24)]:
                with self.subTest(gpus=gpus):
                    args = [*base, '--gpu-indices', *gpus, '--workers']
                    c.validate_args(parser.parse_args([*args, str(limit)]))
                    self.assertRaises(ValueError, c.validate_args, parser.parse_args([*args, str(limit+1)]))

    def test_commit_and_rejection(self):
        with TemporaryDirectory() as temp:
            task = Path(temp)/'b'/blind(0, 1, 0)
            out = task/'attempt_0000'
            out.mkdir(parents=True)
            launch = 'e'*64
            pin = save(out/'pred.npz', {})
            save(out/'receipt.json', dict(task=task.name, benchmark='b', launch=launch,
                                          stats=dict(prediction=pin)))
            save(out/'resource.json', dict(peak_rss_kib=1, seconds=0.5))
            done = runner.finished(out, launch)
            self.assertEqual(done, read(task/c.SUCCESS))
            self.assertRaises(ValueError, runner.commit, task/c.SUCCESS, done)
            self.assertRaises(ValueError, runner.validate_unit, task, 'f'*64, done)
            tampered = dict(done, receipt='b'*64)
            self.assertRaises(ValueError, runner.validate_unit, task, launch, tampered)
            self.assertRaises(ValueError, runner.validate_unit, task, launch, dict(done, task='bad'))
            save(out/'failure.json', {})
            self.assertRaises(ValueError, c.attempts, task)


INTERRUPT = """
import run_joint as runner
original = runner.schedule

def pause(a, jobs, records, slots):
    original(a, jobs, records, slots)
    if jobs[0][2].name.startswith('blind_'):
        raise KeyboardInterrupt

runner.schedule = pause
try:
    runner.main()
except KeyboardInterrupt:
    print('simulated stop')
else:
    raise RuntimeError('did not interrupt')
"""


REPEAT = """
import sys
from pathlib import Path
from run_joint import read, worker
parent, src, out = map(Path, sys.argv[1:4])
row = read(src/'receipt.json')
worker(parent, out, row['launch'], 0, 0, sys.argv[4], None, t=1, src=src, pins=row['models'])
"""


class Workflow(unittest.TestCase):
    def test_full(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)/'qa'
            cmd = [sys.executable, '-B', str(c.HERE/'run_joint.py')]
            args = ['--out', str(root), '--run-id', 'qa', '--workers', '8', '--synthetic']
            subprocess.run([*cmd[:2], '-c', INTERRUPT, *args, '--stage', 'blind'],
                           cwd=c.HERE, check=True)
            self.assertFalse((root/FREEZE).exists())
            self.assertFalse((root/'HOLD.json').exists())
            b = c.SYNTHETIC[0]
            jobs = [root/name/source(0, 0) for name in c.SYNTHETIC] + [root/b/blind(0, 1, 0)]
            before = {task: sha(task/c.SUCCESS) for task in jobs}
            partial = root/c.SYNTHETIC[1]/blind(0, 1, 0)/'attempt_0000'
            partial.mkdir(parents=True)
            data = save(partial/'partial.json', {})
            subprocess.run([*cmd, *args, '--stage', 'resume'], check=True)
            self.assertEqual(data, sha(partial/'partial.json'))
            self.assertEqual(before, {task: sha(task/c.SUCCESS) for task in jobs})
            self.assertFalse(any((root/'score').iterdir()))
            self.assertFalse((root/'summary.json').exists())
            joint = read(root/FREEZE)
            self.assertEqual(joint['interrupted'], 1)
            self.assertEqual((root/FREEZE).stat().st_mode & 0o777, 0o444)
            self.assertEqual(joint['counts'], c.SYNTHETIC_BUDGET)
            self.assertEqual(tuple(joint['keys']), c.KEYS)
            self.assertEqual(joint['fits'] + joint['skipped'], 132*len(c.SYNTHETIC))
            self.assertEqual(joint['audit']['role'], 'coordinator')
            parent = root/'fixture'
            pin = parent_pins(parent, True)
            self.assertEqual(pin, joint['parent'])
            self.assertRaises(ValueError, inherited, dict(pin, run_id='wrong-run'), True)
            forged = deepcopy(pin)
            forged['files'][FREEZE] = '1'*64
            self.assertRaises(ValueError, inherited, forged, True)
            self.check_evidence(root, joint)
            self.perturb_denied(Path(temp), root, b)
            subprocess.run([*cmd, *args, '--stage', 'score'], check=True)
            summary = read(root/'summary.json')
            self.assertTrue(summary['rescored'] and summary['synthetic'])
            self.assertEqual(summary['decision'], dict(valid=False, status='INVALID'))
            self.assertEqual(summary['freeze'], sha(root/FREEZE))
            self.assertFalse((root/'GRID.csv').exists())
            for role in ('score', 'rescore'):
                self.assertEqual(summary['report'], sha(root/role/'report.json'))
                receipt = read(root/role/'receipt.json')
                self.assertEqual(receipt['audit']['role'], 'independent_scorer')
                if role == 'rescore':
                    self.assertIn('../score/report.json', receipt['audit']['denied'])
            report = read(root/'score/report.json')['results']
            for name in c.SYNTHETIC:
                [cell] = report[name]
                self.assertEqual(cell['cell'], [0, 1, 0])
                self.assertEqual(list(map(len, cell['counts'])), [5129, 5129])
            replay = subprocess.run([*cmd, *args, '--stage', 'resume'], capture_output=True)
            self.assertNotEqual(replay.returncode, 0)
            self.assertEqual(summary['freeze'], sha(root/FREEZE))

    def check_evidence(self, root, joint):
        for name in c.SYNTHETIC:
            member = joint['shifts'][name]
            for key, role in [(source(0, 0), 'source_provider'), (blind(0, 1, 0), 'blind_adapter')]:
                task = root/name/key
                out = c.payload(task, read(task/c.SUCCESS))
                row = read(out/'receipt.json')
                audit = row['audit']
                self.assertEqual(audit['role'], role)
                denied = {(out/p).resolve() for p in audit['denied']}
                self.assertIn(root/'fixture'/name/blind(0, 1, 0)/'pred.npz', denied)
                self.assertIn(root/'fixture/score/report.json', denied)
                self.assertIn(label_file(root/'fixture'/name, 1), denied)
                if role == 'blind_adapter':
                    self.assertIn(label_file(root/'fixture'/name, 0), denied)
                    self.assertIn(shard_file(root/'fixture'/name, 0), denied)
                    self.assertEqual(row['stats']['rows'], 4647)
                    entry = member['evaluations'][key]
                    self.assertEqual(entry['prediction'], sha(out/'pred.npz'))
                    self.assertEqual(entry['parent']['prediction'], sha(root/'fixture'/name/key/'pred.npz'))

    def perturb_denied(self, temp, root, b):
        # A second workspace has the identical allowed shard but arbitrary contents for every denial.
        parent, other = temp/'perturbed', temp/'other'
        src_task = root/b/source(0, 0)
        src = c.payload(src_task, read(src_task/c.SUCCESS))
        target = root/b/blind(0, 1, 0)
        original = c.payload(target, read(target/c.SUCCESS))/'pred.npz'
        out = other/b/target.name/'attempt_0000'
        out.mkdir(parents=True)
        files, dirs = c.denials(parent, other, b, 0, 0, 1)
        for directory in dirs:
            directory.mkdir(parents=True, exist_ok=True)
        for path in files:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b'different forbidden bytes')
        allowed = shard_file(parent/b, 1)
        allowed.write_bytes(shard_file(root/'fixture'/b, 1).read_bytes())
        subprocess.run([sys.executable, '-B', '-c', REPEAT, str(parent), str(src), str(out),
                        sha(allowed)], cwd=c.HERE, check=True)
        self.assertEqual(sha(original), sha(out/'pred.npz'))


if __name__ == '__main__':
    unittest.main(verbosity=2)
