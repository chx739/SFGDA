"""Remote tests of sealed scores and complete 11-shift reporting using mock counts."""
import csv
from fractions import Fraction as Q
from io import StringIO
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

EXP = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(EXP.parents[1]), str(EXP)]
from src import decisions as d, diagnostics as diag
from src.roster import ELIGIBLE, KEYS, ROW


def cells():
    out = []
    for s, t in d.PAIRS:
        for seed in range(5):
            correct = [3] * len(KEYS)
            correct[ROW[d.PRIMARY]] = 2 + seed
            wins = [8 + (seed if d.AUC_SOURCE[key] == d.PRIMARY else 0) for key in KEYS]
            info = dict(k0=3, base_k0=2, k0_tie=False, gamma=1.2,
                        zero_supported_fraction=0., mean_abs_delta=.2, mean_abs_delta_g=.1)
            out.append(dict(cell=[s, t, seed], n=8, positive=2, counts=[correct, wins],
                            mechanism=diag.mechanism(dict(main=info))))
    return out


def decision(results, synthetic=False):
    return d.decide(results, 1, synthetic, d.BUDGET, dict.fromkeys(d.REQUIRED, True))


class ScoreTests(unittest.TestCase):
    def test_score_track_assignment_and_ties(self):
        y = np.array([1, 0, 1, 0])
        scores = np.tile(np.array([1., 1., 2., 0.]), (len(KEYS), 1))
        hard = np.tile(y.astype(np.uint8), (len(KEYS), 1))
        for key in KEYS:
            if d.AUC_SOURCE[key] == d.CONTROL:
                scores[ROW[key]] = 1.
        hard[ROW[diag.ZERO]] = 1 - hard[ROW[d.PRIMARY]]
        correct, wins = diag.score_counts(y, dict(scores=scores, hard=hard))
        self.assertEqual(len(set(d.AUC_SOURCE.values())), 323)
        self.assertEqual(correct[ROW[d.PRIMARY]], 4)
        self.assertEqual(correct[ROW[diag.ZERO]], 0)
        self.assertEqual(wins[ROW[d.PRIMARY]], 7)
        self.assertEqual(wins[ROW[diag.ZERO]], 7)
        self.assertEqual(wins[ROW[diag.CROSS[0]]], 4)
        self.assertEqual(wins[ROW[diag.CROSS[1]]], 7)
        with patch.object(diag, 'wins2', return_value=-1):
            self.assertRaisesRegex(ValueError, 'AUC count mismatch', diag.score_counts,
                                   y, dict(scores=scores, hard=hard))
        self.assertRaises(ValueError, diag.score_counts, y * 0, dict(scores=scores, hard=hard))
        scores[ROW[diag.CROSS[0]]] = scores[ROW[d.PRIMARY]]
        self.assertRaisesRegex(ValueError, 'continuous track', diag.score_counts,
                               y, dict(scores=scores, hard=hard))
        scores[0, 0] = np.nan
        self.assertRaisesRegex(ValueError, 'invalid score', diag.score_counts,
                               y, dict(scores=scores, hard=hard))

    def test_population_order_and_pairing(self):
        source = cells()
        table = d.aggregate(source, 1, KEYS)
        self.assertEqual(len(table), 12)
        self.assertEqual(table[0][ROW[d.PRIMARY]], (Q(1, 2), Q(5, 12)))
        self.assertRaises(ValueError, d.aggregate, source[::-1], 1)
        self.assertRaises(ValueError, d.aggregate, source[:-1], 1)
        self.assertRaises(ValueError, d.aggregate, source, 1, KEYS[::-1])
        source[1]['positive'] = 1
        self.assertRaisesRegex(ValueError, 'population', d.aggregate, source, 1)
        source[1]['positive'] = 2
        source[0]['counts'][1][ROW[diag.ZERO]] = 2
        self.assertRaisesRegex(ValueError, 'shared AUC', d.aggregate, source, 1)

    def test_selectors_use_exact_values_and_no_controls(self):
        means = {k: dict.fromkeys(d.GROUPS, Q(1, 2)) for k in KEYS}
        first = min(ELIGIBLE, key=d.typed_key)
        other = max(ELIGIBLE, key=d.typed_key)
        means[d.CONTROL] = dict.fromkeys(d.GROUPS, Q(1))
        for profile in d.PROFILES:
            self.assertEqual(d.ranking(means, profile)[0], first)
        means[other]['legacy72_roc_auc'] += Q(1, 10**20)
        means[other]['TU108_accuracy'] += Q(1, 10**20)
        means[first]['TU108_roc_auc'] = Q(1)
        self.assertEqual(d.ranking(means, 'legacy72')[0], other)
        self.assertEqual(d.ranking(means, 'TU108')[0], other)
        self.assertEqual(d.ranking(means, 'OGB24')[0], first)

    def test_full_report_and_decision(self):
        mock = cells()
        report = {b: mock for b in d.BENCHMARKS}
        results = {b: d.aggregate(mock, 1) for b in report}
        out = decision(results)
        self.assertEqual(out['status'], 'SUPPORTED')
        self.assertTrue(out['H2'])
        self.assertTrue(out['H3']['OGB24_roc_auc']['structural'])
        self.assertTrue(out['H3']['TU108_accuracy']['supervision'])
        self.assertEqual(out['primary_delta'], dict(TU108_accuracy=Q(1, 8), OGB24_roc_auc=Q(1, 12)))
        self.assertEqual(set(out['winners'].values()), {d.PRIMARY})
        self.assertEqual(decision(results, True)['status'], 'INVALID')
        self.assertRaises(ValueError, d.group_means, {d.BENCHMARKS[0]: results[d.BENCHMARKS[0]]})
        summary = diag.summarize(report, results, KEYS, out)
        self.assertEqual(summary['contrasts']['TU108_accuracy'][d.CONTROL]['wins'], 108)
        self.assertEqual(summary['contrasts']['OGB24_roc_auc'][d.CONTROL]['wins'], 24)
        self.assertEqual(summary['contrasts']['legacy72_accuracy'][d.CONTROL]['wins'], 72)
        joint = dict(keys=KEYS, run_id='fixture', synthetic=False)
        md = diag.markdown(results, out, joint, summary, out['metrics'], dict(peak_worker_rss_kib=1))
        for token in ('V7-0374', 'V6-2941', 'OGB24', '3→2', 'USBD 0→1', 'DD Node',
                      'ogbg-molhiv Edge', '66.64', '48 格', 'H2', 'H3'):
            self.assertIn(token, md)
        records = list(csv.DictReader(StringIO(diag.grid_csv(out['metrics'], out))))
        self.assertEqual(len(records), len(KEYS))
        self.assertEqual(sum(r['eligible'] == '1' for r in records), 144)
        self.assertEqual(records[ROW[d.PRIMARY]]['OGB24_rank'], '1')
        self.assertEqual(records[ROW[d.CONTROL]]['legacy72_rank'], '')

    def test_frozen_gates_independent_of_search(self):
        table = d.aggregate(cells(), 1)
        results = {b: [row.copy() for row in table] for b in d.BENCHMARKS}
        for b in d.BENCHMARKS:
            for row in results[b]:
                row[ROW[d.SHARED]] = row[ROW[d.PRIMARY]]
                if b.startswith('ogbg-'):
                    row[ROW[d.PRIMARY]] = (Q(1), row[ROW[d.CONTROL]][1])
        out = decision(results)
        self.assertEqual(out['status'], 'NOT_SUPPORTED')
        self.assertFalse(out['H2'])
        self.assertEqual(out['primary_delta']['TU108_accuracy'], Q(1, 8))
        self.assertEqual(out['primary_delta']['OGB24_roc_auc'], Q(0))
        self.assertEqual(len(out['OGB24_exact_ties']), 144)
        self.assertEqual(diag.marked(Q(1, 2), Q(1, 2)), '50.00')
        self.assertEqual(diag.marked(Q(500001, 1000000), Q(1, 2)), '**50.00**')


if __name__ == '__main__':
    unittest.main(verbosity=2)
