"""Run only on the remote Linux host, with generated files and a temporary directory."""
import gzip
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP / 'scripts'))

import common
import numpy as np
from freeze_and_score import replay_cut, replay_decisions
from prepare_shards import official_pair, ogb_labels
from src.decisions import BUDGET, SYNTHETIC
from src.methods import KEYS, MODEL_FILES


class Contracts(unittest.TestCase):
    def test_registrations_and_approval(self):
        self.assertEqual(tuple(common.registrations(True)), SYNTHETIC)
        self.assertRaises(ValueError, common.registrations, True, 1)
        self.assertRaises(ValueError, common.registrations, False, 2, [1, -1])
        self.assertRaises(ValueError, common.registrations, False, 2, [0, 0])
        self.assertRaises(ValueError, common.registrations, False, 2, None)
        self.assertRaises(PermissionError, common.external_record, None, None)
        self.assertRaises(PermissionError, common.verify_approval, {}, 'qa', Path('/tmp/qa'),
                          [0], 1, joint_pin='1'*64, run_pin='2'*64)
        self.assertRaises(ValueError, common.parse, b'{"a":1,"a":2}')
        with patch.dict(common.PLAN['dataset_registrations'],
                        phase2_confirm=common.PLAN['dataset_registrations']['phase2_confirm'] * 2):
            self.assertRaisesRegex(ValueError, 'duplicate registration', common.registrations, True)

    def test_binary_encodings(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'toy.csv.gz'
            path.write_bytes(gzip.compress(b'0\n0.0\n1.0\n1\n'))
            np.testing.assert_array_equal(ogb_labels(path, 4), [0, 0, 1, 1])
            self.assertRaises(ValueError, ogb_labels, path, 3)
            path.write_bytes(gzip.compress(b'0.8\n'))
            self.assertRaises(ValueError, ogb_labels, path, 1)
            archive = Path(tmp)/'toy.zip'
            with ZipFile(archive, 'w') as f:
                f.writestr('mock/FRANKENSTEIN_graph_labels.txt', b'19\n-7\n-7\n19\n')
            self.assertRaises(ValueError, official_pair, archive)
            with patch.dict(common.PLAN['archives_sha256'], {'FRANKENSTEIN.zip': common.sha(archive)}):
                self.assertEqual(official_pair(archive), [-7, 19])

    def test_all_decisions_and_v4_ties(self):
        ids = np.arange(5)
        g = np.array([2., 1., -1., -2., -3.])
        scores = np.tile(g, (len(KEYS), 1))
        bits = (scores >= 0.).astype(np.uint8)
        x = np.zeros((3, 10))
        x[0, 0] = x[2, 0] = 1.
        curve = dict(cuts=[1, 2, 3], x=x.tolist(), offset=x[:, 1].tolist(), base=2)
        diag = dict(v4_k=2, v4_curve=curve)
        theta = np.zeros(10)
        replay_decisions(ids, scores, bits, diag, theta)
        theta[0] = 1.
        self.assertEqual(replay_cut(curve, theta, g), 1)
        self.assertRaisesRegex(ValueError, 'V4 cutoff', replay_decisions, ids, scores, bits, diag, theta)
        theta[0] = 0.
        for row, key in enumerate(KEYS):
            with self.subTest(key=key):
                changed = bits.copy()
                changed[row, [1, 3]] = [0, 1]
                self.assertRaises(ValueError, replay_decisions, ids, scores, changed, diag, theta)
        self.assertRaises(ValueError, replay_cut, curve, theta, np.array([2., 1., -1., -1., -3.]))


class Pipeline(unittest.TestCase):
    def test_full(self):
        with tempfile.TemporaryDirectory() as tmp:
            hashes = []
            for i in range(2):
                root = Path(tmp)/str(i)
                args = ['--out', str(root), '--synthetic', '--cpu-fixture', '--workers', '8',
                        '--run-id', 'qa', '--phase', '2']
                command = [sys.executable, '-B', str(EXP/'scripts/run_experiment.py'), '--stage', 'all', *args]
                subprocess.run(command, check=True)
                frozen = root/common.FREEZE
                self.assertEqual(frozen.stat().st_mode & 0o777, 0o444)
                joint = common.read(frozen)
                self.assertEqual(joint['counts'], BUDGET)
                self.assertEqual(tuple(joint['keys']), KEYS)
                self.assertEqual(set(joint['shifts']), set(SYNTHETIC))
                self.assertEqual(joint['fits'] + joint['skipped'], 2100)
                summary = common.read(root/'summary.json')
                self.assertTrue(summary['rescored'])
                self.assertEqual(summary['decision']['status'], 'INVALID')
                report = (root/'report.md').read_text(encoding='utf-8')
                for token in ('V6_default', 'V6_overlap', 'V31_default', 'V4_default', 'V5_release',
                              'TU', 'ROC-AUC', 'USBD'):
                    self.assertIn(token, report)
                folder = root/'SyntheticFRANKENSTEIN_node'
                roles = [('preparer', folder/'inputs'), ('blind_adapter', folder/'blind_0_1_0'),
                         ('source_provider', folder/'source_0_0'), ('independent_scorer', root/'score'),
                         ('independent_scorer', root/'rescore'), ('coordinator', None)]
                for role, path in roles:
                    audit = (common.read(path/'receipt.json') if path else joint)['audit']
                    self.assertEqual(audit['role'], role)
                    self.assertTrue(audit['denied'])
                receipt = common.read(folder/'source_0_0/receipt.json')
                self.assertEqual(len(receipt['models']), len(MODEL_FILES))
                self.assertEqual(len(receipt['logs']['folds']), 15)
                pins = tuple(common.sha(p) for p in (frozen, root/'score/report.json', root/'rescore/report.json'))
                print('Run', i, pins, flush=True)
                hashes.append(pins)
                self.assertEqual(pins[1], pins[2])
                duplicate = subprocess.run(command, capture_output=True)
                self.assertNotEqual(duplicate.returncode, 0)
                self.assertIn(b'run closed', duplicate.stderr)
                self.assertEqual(common.sha(frozen), pins[0])
                self.check_invisible_and_tamper(folder, root, args, pins[0], joint['run_pin'])
            self.assertEqual(*hashes)

    def check_invisible_and_tamper(self, folder, root, args, freeze_pin, run_pin):
        pred = folder/'blind_0_1_0/pred.npz'
        label = folder/'inputs/labels/1.npz'
        with np.load(label) as data:
            ids, y = data['ids'], data['y']
        before = common.sha(pred)
        original = label.read_bytes()
        np.savez(label, ids=ids, y=1-y)
        task = pred.parent
        saved = root/'original_blind'
        task.rename(saved)
        task.mkdir()
        row = common.read(saved/'receipt.json')
        code = """
from adapt_target import predict
from pathlib import Path
import sys
predict(Path(sys.argv[1]),0,1,0,sys.argv[2:-1],sys.argv[-1],None)
"""
        subprocess.run([sys.executable, '-B', '-c', code, str(folder), *row['models'], row['shard']],
                       cwd=EXP/'scripts', check=True)
        self.assertEqual(before, common.sha(pred))
        self.assertEqual(common.sha(saved/'diagnostics.json'), common.sha(task/'diagnostics.json'))
        task.rename(root/'perturbed_blind')
        saved.rename(task)
        label.write_bytes(original)
        with pred.open('r+b') as f:
            byte = f.read(1)
            f.seek(0)
            f.write(bytes([byte[0]^1]))
        replay = subprocess.run([sys.executable, '-B', str(EXP/'scripts/freeze_and_score.py'),
                                 'freeze', *args, '--joint-pin', freeze_pin, '--run-pin', run_pin],
                                capture_output=True)
        self.assertNotEqual(replay.returncode, 0)
        self.assertIn(b'SHA-256 mismatch for pred.npz', replay.stderr)


if __name__ == '__main__':
    unittest.main(verbosity=2)
