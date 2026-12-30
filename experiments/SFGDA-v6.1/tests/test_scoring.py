"""Synthetic scoring checks. Execute only in the remote test workspace."""
from copy import deepcopy
from fractions import Fraction as Q
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP))
sys.path.insert(0, str(EXP.parents[1]))

from src import decisions as d, diagnostics as diag
from src.methods import KEYS


def fixture():
    cells = []
    for s, t in d.PAIRS:
        for seed in range(5):
            correct = [3] * len(KEYS)
            wins = [8] * len(KEYS)
            correct[KEYS.index(d.PRIMARY)] = seed + 2
            wins[KEYS.index(d.PRIMARY)] = 8 + seed
            cells.append(dict(cell=[s, t, seed], n=6, positive=2,
                              counts=[correct, wins], mechanism={}))
    return cells


def decision(results, synthetic=False):
    return d.decide(results, 2, synthetic, d.BUDGET, dict.fromkeys(d.REQUIRED, True))


class ScoreTests(unittest.TestCase):
    def test_ties_and_independent_auc(self):
        y = np.array([1, 0, 1, 0])
        scores = np.tile(np.array([1., 1., 2., 0.]), (len(KEYS), 1))
        scores[0] = 1.
        hard = np.tile(y.astype(np.uint8), (len(KEYS), 1))
        hard[0, 0] = 0
        arrays = dict(hard=hard, scores=scores)
        acc, auc = diag.score_counts(y, arrays)
        self.assertEqual(acc, [3] + [4] * (len(KEYS) - 1))
        self.assertEqual(auc, [4] + [7] * (len(KEYS) - 1))
        self.assertRaises(ValueError, diag.score_counts, y * 0, arrays)
        with patch.object(diag, 'wins2', return_value=0):
            self.assertRaisesRegex(ValueError, 'AUC count mismatch', diag.score_counts, y, arrays)
        scores[KEYS.index('V4_default')] *= 2
        self.assertRaisesRegex(ValueError, 'ranking mismatch', diag.score_counts, y, arrays)
        scores[0, 0] = np.nan
        self.assertRaisesRegex(ValueError, 'invalid score', diag.score_counts, y, arrays)

    def test_order_and_population_lock(self):
        cells = fixture()
        table = d.aggregate(cells, 2, KEYS)
        self.assertEqual(len(table), 12)
        self.assertEqual(table[0][KEYS.index(d.PRIMARY)], (Q(2, 3), Q(5, 8)))
        self.assertRaises(ValueError, d.aggregate, cells[:-1], 2)
        self.assertRaises(ValueError, d.aggregate, cells[::-1], 2)
        self.assertRaises(ValueError, d.aggregate, cells, 2, KEYS[::-1])
        self.assertRaises(ValueError, d.aggregate, cells, 1)
        cells[0]['n'] = 7
        self.assertRaisesRegex(ValueError, 'population changed', d.aggregate, cells, 2)
        cells[0]['n'] = 6
        cells[0]['counts'][1][KEYS.index('V4_fixed_k0')] -= 1
        self.assertRaisesRegex(ValueError, 'changed AUC', d.aggregate, cells, 2)

    def test_gate_and_metric_separation(self):
        results = {b: d.aggregate(fixture(), 2) for b in d.BENCHMARKS}
        out = decision(results)
        self.assertEqual(out['status'], 'SUPPORTED')
        self.assertEqual(out['primary_delta'], dict(TU36_accuracy=Q(1, 6), OGB24_roc_auc=Q(1, 8)))
        self.assertEqual(d.decide(results, 2, False, d.BUDGET, {})['status'], 'INVALID')
        self.assertEqual(decision(results, synthetic=True)['status'], 'INVALID')
        self.assertRaises(ValueError, d.group_means, {d.BENCHMARKS[0]: results[d.BENCHMARKS[0]]})
        # Unused companion metrics cannot improve a tie on either primary metric.
        for subset, metric in d.GROUPS.values():
            tied = deepcopy(results)
            for b in d.BENCHMARKS[subset]:
                for row in tied[b]:
                    pair = [Q(1), Q(1)]
                    pair[metric] = row[KEYS.index(d.CONTROL)][metric]
                    row[KEYS.index(d.PRIMARY)] = tuple(pair)
            self.assertEqual(decision(tied)['status'], 'NOT_SUPPORTED')

    def test_direction_weighting_and_seed_pairing(self):
        cells = fixture()
        # Source 0 -> target 1 has a different denominator from target 2.
        for cell in cells:
            if cell['cell'][1] == 1:
                cell['n'] = 12
        table = d.aggregate(cells, 2)
        results = dict.fromkeys(d.BENCHMARKS, table)
        metrics = d.group_means(results)
        self.assertEqual(metrics[d.PRIMARY]['TU36_accuracy'], Q(7, 12))
        report = dict.fromkeys(d.BENCHMARKS, cells)
        details = diag.summarize(report, results, KEYS, decision(results))
        pair = details['contrasts']['TU36_accuracy']['V6_default − V6_overlap']
        self.assertEqual(pair['wins'], 36)
        self.assertEqual(pair['by_seed'], [Q(7 * (i - 1), 48) for i in range(5)])

    def test_reference_and_report(self):
        self.assertEqual(diag.with_reference(Q(1, 2), Q(1, 2)), '50.00')
        self.assertEqual(diag.with_reference(Q(500001, 1000000), Q(1, 2)), '**50.00**')
        report = {b: fixture() for b in d.BENCHMARKS}
        results = {b: d.aggregate(rows, 2) for b, rows in report.items()}
        outcome = decision(results)
        details = diag.summarize(report, results, KEYS, outcome)
        joint = dict(keys=KEYS, run_id='qa', fits=2100, skipped=0, synthetic=False)
        profile = dict(peak_worker_rss_kib=1, cpu_seconds=0.)
        text = diag.markdown(results, outcome, joint, details, d.group_means(results), profile)
        for name in diag.DISPLAY:
            self.assertIn('### ' + name, text)
        for token in ('3→2', 'USBD 0→1', 'DD Node', 'ogbg-molhiv Edge', '/9)', '/6)', '±'):
            self.assertIn(token, text)
        self.assertNotIn('DD Edge', text)


if __name__ == '__main__':
    unittest.main()
