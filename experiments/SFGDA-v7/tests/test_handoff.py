"""Remote Linux synthetic-only tests of the R2 source handoff and unchanged replay."""
import argparse
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPTS = Path(__file__).resolve().parents[1]/'scripts'
sys.path.insert(0, str(SCRIPTS))

import common as c
import handoff as h
import run_experiment as run


def args(out, name, workers):
    return ['--synthetic', '--cpu-fixture', '--phase', '1', '--workers', str(workers),
            '--out', str(out), '--run-id', name]


def build_fixture(root):
    parser = argparse.ArgumentParser()
    c.arguments(parser)
    a = parser.parse_args(args(root, h.PARENT, 20))
    c.authorize(a)
    root.mkdir()
    prep = c.read(root/'prepared.json', run.prepare_run(a))
    jobs = []
    for b, reg in a.regs.items():
        folder = root/b
        receipt = c.read(folder/'inputs/receipt.json', prep['receipts'][b])
        domains = c.read(folder/'inputs/roster.json', receipt['roster'])['domains']
        for s, seed in a.sources:
            out = folder/c.source(s, seed)
            out.mkdir()
            dom = domains[s]
            jobs.append((run.train, (folder, s, seed, dom['shard'], dom['labels'],
                                     reg['kind'], None), out))
    run.schedule(jobs, 4)


class Handoff(unittest.TestCase):
    def test_delta_is_exact(self):
        current = c.snapshot(True)
        before = h.old_snapshot(current)
        self.assertEqual(set(current) - set(before), set(h.ADDED))
        self.assertEqual({**before, **{k: current[k] for k in h.ADDED}}, current)
        self.assertRaises(KeyError, h.old_snapshot, before)
        modified = dict(current)
        modified['experiments/SFGDA-v7/scripts/adapt_target.py'] = '0'*64
        self.assertNotEqual(h.old_snapshot(modified), before)
        self.assertRaises(PermissionError, h.parent_policy, None, None, None)
        self.assertRaises(ValueError, h.parent_policy, None, None, Path('/'))

    def test_handoff(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent, child = Path(tmp)/h.PARENT, Path(tmp)/h.CHILD
            py = [sys.executable, '-B']
            subprocess.run([*py, __file__, '--build-fixture', str(parent)], check=True)
            b = c.SYNTHETIC_SHIFTS[0]
            task = parent/b/'source_0_0'
            inspect = [*py, str(SCRIPTS/'handoff.py'), 'inspect', '--fixture-parent', str(parent)]
            block = c.parse(subprocess.check_output(inspect))
            self.assertEqual(block['sources'], 16)
            self.assertEqual(block['prepared_sha256'], c.sha(parent/'prepared.json'))
            self.assertEqual(block['audit']['role'], 'source_handoff')
            self.assertEqual(len(block['audit']['denied']), 18)
            self.assertEqual(set(block['rosters']), set(c.SYNTHETIC_SHIFTS))

            for extra in (parent/'HOLD.json', task/'failure.json', parent/'score/report.json'):
                extra.write_bytes(b'{}')
                self.assertNotEqual(subprocess.run(inspect, capture_output=True).returncode, 0)
                extra.unlink()
            prepared = parent/'prepared.json'
            original = prepared.read_bytes()
            data = c.parse(original)
            data['identity']['workers'] = 24
            prepared.write_bytes(c.canonical(data))
            self.assertIn(b'stale parent preparation', subprocess.run(inspect, capture_output=True).stderr)
            prepared.write_bytes(original)

            model = task/'main.bin'
            original = model.read_bytes()
            model.write_bytes(original + b'x')
            self.assertIn(b'SHA-256 mismatch', subprocess.run(inspect, capture_output=True).stderr)
            model.write_bytes(original)
            receipt = task/'receipt.json'
            original = receipt.read_bytes()
            receipt.write_bytes(c.canonical(dict(c.parse(original), task='source_1_0')))
            self.assertIn(b'source binding', subprocess.run(inspect, capture_output=True).stderr)
            receipt.write_bytes(original)
            # A new valid resource measurement cannot replace the already approved one.
            resource = task/'resource.json'
            original = resource.read_bytes()
            resource.write_bytes(c.canonical(dict(c.parse(original), seconds=42.5)))
            stage = Path(tmp)/'stage'
            stage.mkdir()
            code = """
from pathlib import Path
import sys, common, handoff
handoff.parent_block(None, None, Path(sys.argv[1]), stage=Path(sys.argv[2]),
                     expected=common.parse(sys.stdin.buffer.read()))
"""
            result = subprocess.run([*py, '-c', code, str(parent), str(stage)], cwd=SCRIPTS,
                                    input=c.canonical(block), capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(b'parent differs from signed handoff', result.stderr)
            self.assertEqual(list(stage.iterdir()), [])
            resource.write_bytes(original)

            # Neither old private material nor any partial adapter output is an input.
            c.label_file(parent/b, 1).write_bytes(b'invisible synthetic labels')
            prior = parent/b/c.blind(0, 1, 0)
            prior.mkdir()
            (prior/'pred.npz').write_bytes(b'interrupted synthetic pilot')
            self.assertEqual(c.parse(subprocess.check_output(inspect)), block)
            context = args(child, h.CHILD, 24)
            command = [*py, str(SCRIPTS/'handoff.py'), 'blind', '--fixture-parent', str(parent), *context]
            done = subprocess.run(command, check=True, stdout=subprocess.PIPE)
            self.assertNotIn(b'Training', done.stdout)
            self.assertIn(b'Adapting 48', done.stdout)
            self.assertFalse((child/'summary.json').exists())
            self.assertEqual(c.read(child/c.FREEZE)['counts'], c.SYNTHETIC_BUDGET)
            self.assertEqual(c.read(child/'run.json')['workers'], 24)
            self.assertEqual(c.read(parent/'prepared.json')['identity']['workers'], 20)
            for name, rows in block['receipts'].items():
                for key, pin in rows.items():
                    self.assertEqual(c.sha(child/name/key/'receipt.json'), pin)
                    self.assertEqual(c.sha(child/name/key/'resource.json'), block['resources'][name][key])
                    for file in h.FILES:
                        src, dst = parent/name/key/file, child/name/key/file
                        self.assertEqual(c.sha(src), c.sha(dst))
                        self.assertFalse(src.samefile(dst))
            self.assertEqual((prior/'pred.npz').read_bytes(), b'interrupted synthetic pilot')
            self.assertNotEqual(subprocess.run(command, capture_output=True).returncode, 0)
            subprocess.run([*py, str(SCRIPTS/'run_experiment.py'), '--stage', 'score', *context],
                           check=True)
            self.assertTrue(c.read(child/'summary.json')['rescored'])
            self.assertEqual(c.sha(child/'score/report.json'), c.sha(child/'rescore/report.json'))


if __name__ == '__main__':
    if sys.argv[1:2] == ['--build-fixture']:
        build_fixture(Path(sys.argv[2]))
    else:
        unittest.main(verbosity=2)
