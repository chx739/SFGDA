"""Run only in a remote temporary workspace with synthetic data."""
from fractions import Fraction as Q
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP / 'scripts'))

import common
import numpy as np
from freeze_and_score import replay_decisions
from src import diagnostics, decisions, grid


class Scoring(unittest.TestCase):
    def test_every_key_has_frozen_reference(self):
        keys = grid.roster(1)
        models, tracks, index = grid.layout(keys)
        self.assertEqual(len(grid.FULL_GRID), 2916)
        self.assertEqual((len(models), len(keys), len(tracks)), (28, 2984, 1526))
        self.assertEqual({t[:4] for t in tracks if t[4] == 'none'}, set(models))
        self.assertEqual(tuple(tracks[i] for i in index), tuple(k[:-1] for k in keys))
        self.assertEqual(set(grid.ALIASES.values()).difference(keys), set())
        self.assertRaises(ValueError, grid.roster, 2)
        self.assertRaises(ValueError, common.registrations, True, 2)
        self.assertRaises(PermissionError, common.external_record, None, None)

    def test_fixed_count_replay(self):
        keys = grid.ALIASES['ctrl_frozen'], grid.DEFAULT
        ids = np.array([1, 3, 5, 7])
        scores = np.array([[-1., 0., 1., -2.], [1., 3., 1., 0.]])
        bits = np.array([[0, 1, 1, 0], [1, 1, 0, 0]], dtype=np.uint8)
        replay_decisions(ids, keys, scores, bits)
        bits[1] = [0, 1, 1, 0]  # Same count, wrong side of a tie.
        self.assertRaisesRegex(ValueError, 'K0 ordering', replay_decisions, ids, keys, scores, bits)
        self.assertRaisesRegex(ValueError, 'missing frozen', replay_decisions,
                               ids, keys[1:], scores[1:], bits[1:])

    def test_auc_ties_and_independent_check(self):
        labels = np.array([1, 0, 1, 0])
        hard = np.array([[1, 0, 1, 0], [0, 0, 1, 0]])
        arrays = dict(scores=np.array([[1., 1., 2., 0.], [1., 1., 1., 1.]]),
                      hard=np.packbits(hard, axis=1, bitorder='little'))
        self.assertEqual(diagnostics.score_counts(labels, arrays), [[4, 3], [7, 4]])
        self.assertRaisesRegex(ValueError, 'single class', diagnostics.score_counts, labels*0, arrays)
        with patch.object(diagnostics, 'wins2', return_value=0):
            self.assertRaisesRegex(ValueError, 'AUC count mismatch', diagnostics.score_counts, labels, arrays)

    def test_exact_aggregation_and_sort(self):
        keys = grid.DEFAULT, grid.ALIASES['ctrl_zero']
        cells = [dict(cell=[s, t, i], n=6, positive=2, counts=[[i, 6-i], [7]])
                 for s, t in decisions.PAIRS for i in range(5)]
        rows = decisions.aggregate(cells, 1, keys)
        self.assertEqual(rows, [[(Q(1, 3), Q(7, 16)), (Q(2, 3), Q(7, 16))]] * 12)
        self.assertRaises(ValueError, decisions.aggregate, cells[:-1], 1, keys)
        self.assertRaises(ValueError, decisions.aggregate, cells[::-1], 1, keys)
        self.assertEqual(decisions.best_key({keys[0]: (1, 0), keys[1]: (0, 1)}), keys[0])
        self.assertEqual(decisions.best_key({keys[0]: (1, 0), keys[1]: (1, 1)}), keys[1])
        self.assertEqual(decisions.best_key(dict.fromkeys(reversed(keys), (1, 1))), min(keys))

    def test_gate_boundaries(self):
        half = Q(1, 2)
        metrics = dict.fromkeys(grid.ALIASES, (half, half))
        self.assertEqual(decisions.gate(metrics, True), 'HOLD_DEV_STOP')
        metrics['V6_default'] = (half + Q(1, 100000), half)
        self.assertEqual(decisions.gate(metrics, True), 'SUPPORTED_DEV')
        self.assertEqual(decisions.gate(metrics, False), 'INVALID')
        for name in decisions.ACC_CONTROLS:
            tied = dict(metrics, **{name: metrics['V6_default']})
            self.assertEqual(decisions.gate(tied, True), 'HOLD_DEV_STOP')
        for name in decisions.AUC_CONTROLS:
            losing = dict(metrics, **{name: (half, half + Q(1, 100000))})
            self.assertEqual(decisions.gate(losing, True), 'HOLD_DEV_STOP')

    def test_published_means_and_strict_wins(self):
        means = [Q(sum(v), 3000) for v in diagnostics.PUBLISHED.values()]
        self.assertEqual(diagnostics.pct(decisions.mean(means)), '66.64')
        self.assertEqual(sum(map(len, diagnostics.ENVELOPE.values())), 48)
        self.assertNotIn('**', diagnostics.comparison(Q(1, 2), Q(1, 2)))
        self.assertIn('**', diagnostics.comparison(Q(500001, 1000000), Q(1, 2)))


class Pipeline(unittest.TestCase):
    def test_full(self):
        with tempfile.TemporaryDirectory() as tmp:
            hashes = []
            for i in range(2):
                root = Path(tmp)/str(i)
                args = ['--out',str(root),'--synthetic','--cpu-fixture','--workers','8',
                        '--run-id','qa','--phase','1']
                subprocess.run([sys.executable,'-B',str(EXP/'scripts/run_experiment.py'),
                                '--stage','all',*args],check=True)
                frozen = root/common.FREEZE
                self.assertEqual(frozen.stat().st_mode & 0o777,0o444)
                joint = common.read(frozen)
                self.assertEqual(joint['counts'],decisions.BUDGET)
                self.assertEqual((len(joint['keys']),len(joint['tracks'])),(2984,1526))
                summary = common.read(root/'summary.json')
                self.assertTrue(summary['rescored'])
                self.assertEqual(summary['decision']['status'],'INVALID')
                self.assertIn(tuple(summary['decision']['V6_DevBest']), grid.ALL_KEYS)
                report = (root/'report.md').read_text(encoding='utf-8')
                for token in ('V6_default', 'ctrl_overlap', 'ctrl_v5_shared', 'USBD', 'γ'):
                    self.assertIn(token,report)
                folder = root/'Synthetic0_node'
                for role,path in [('preparer',folder/'inputs'),('blind_adapter',folder/'blind_0_1_0'),
                                  ('source_provider',folder/'source_0_0'),('independent_scorer',root/'score'),
                                  ('coordinator',None)]:
                    audit = (common.read(path/'receipt.json') if path else joint)['audit']
                    self.assertEqual(audit['role'],role)
                    self.assertTrue(audit['denied'])
                self.assertEqual(len(common.read(folder/'source_0_0/receipt.json')['logs']),28)
                self.assertEqual(len(common.read(folder/'blind_0_1_0/diagnostics.json')['geometries']),28)
                pins = tuple(common.sha(p) for p in (frozen,root/'score/report.json',root/'rescore/report.json'))
                print('Run',i,pins,flush=True)
                hashes.append(pins)
                self.assertEqual(pins[1],pins[2])
                pred = folder/'blind_0_1_0/pred.npz'
                label = folder/'inputs/labels/1.npz'
                with np.load(label) as data:
                    ids,y = data['ids'],data['y']
                before = common.sha(pred)
                original = label.read_bytes()
                np.savez(label,ids=ids,y=1-y)
                # Re-run a fresh confined adapter with the perturbed target labels on disk.
                task = pred.parent
                saved = root/'original_blind'
                task.rename(saved)
                task.mkdir()
                row = common.read(saved/'receipt.json')
                code = """
from adapt_target import predict
from pathlib import Path
import sys
predict(Path(sys.argv[1]),0,1,0,sys.argv[2:4],sys.argv[4],__import__('common').roster(1),None)
"""
                subprocess.run([sys.executable,'-B','-c',code,str(folder),row['model'],
                                row['controls'],row['shard']],cwd=EXP/'scripts',check=True)
                self.assertEqual(before,common.sha(pred))
                self.assertEqual(common.sha(saved/'diagnostics.json'),common.sha(task/'diagnostics.json'))
                task.rename(root/'perturbed_blind')
                saved.rename(task)
                label.write_bytes(original)
                with pred.open('r+b') as f:
                    byte = f.read(1)
                    f.seek(0)
                    f.write(bytes([byte[0]^1]))
                replay = subprocess.run([sys.executable,'-B',str(EXP/'scripts/freeze_and_score.py'),
                    'freeze',*args,'--joint-pin',pins[0],'--run-pin',joint['run_pin']],capture_output=True)
                self.assertNotEqual(replay.returncode,0)
                self.assertIn(b'SHA-256 mismatch for pred.npz',replay.stderr)
            self.assertEqual(*hashes)


if __name__ == '__main__':
    unittest.main(verbosity=2)
