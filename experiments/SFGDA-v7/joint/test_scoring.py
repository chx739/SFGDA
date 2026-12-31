"""Synthetic counts only. Exercise all 660 cells, 5,129 identities and three global views."""
import csv
from fractions import Fraction as Q
import json
from pathlib import Path
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(p) for p in (HERE, HERE.parent/'scripts', HERE.parent, HERE.parents[2])]

import numpy as np

import scoring as s
from joint_roster import GROUPS, HIST, KEYS, ROW, ROWS, TRACK, TRACKS
from src import roster as parent
from src.decisions import (AUC_SOURCE, BENCHMARKS, CONTROL, MAIN_GROUPS, PRIMARY, PROFILES,
                           SHARED, SUPERVISION)
from src.diagnostics import KDD, marked


def toy():
    y = np.array([0, 1, 1, 0, 0, 1, 0], np.int64)
    score = np.array([0., -0., 1., -1., 2., 0., 1.])
    rank = np.array([1, 1, 2, 0, 3, 1, 2], np.uint16)
    ranks = np.tile(rank, (len(TRACKS), 1))
    raw = {k: score.copy() for k in s.RAW}
    hard = np.tile((score >= 0).astype(np.uint8), (len(HIST), 1))
    v7 = dict(keys=np.array(parent.KEYS), scores=np.tile(score, (len(parent.KEYS), 1)),
              hard=np.tile(hard[0], (len(parent.KEYS), 1)))
    return y, ranks, hard, raw, v7


class Score(unittest.TestCase):
    def test_ties_and_readouts(self):
        y, ranks, hard, raw, v7 = toy()
        hard[ROW['V4-0018']] = y
        v7['hard'][parent.ROW[PRIMARY]] = 1-y
        correct, wins = s.score_counts(y, ranks, hard, raw, v7)
        score = raw[CONTROL].tolist()
        u = sum((a > b)*2 + (a == b) for i, a in enumerate(score) if y[i]
                for j, b in enumerate(score) if not y[j])
        self.assertEqual(len(correct), len(KEYS))
        self.assertEqual(wins, [u]*len(KEYS))
        self.assertEqual(correct[ROW[PRIMARY]], 0)
        self.assertEqual(correct[ROW['V4-0018']], len(y))
        self.assertEqual(correct[ROW[CONTROL]], int((hard[0] == y).sum()))
        json.dumps([correct, wins], allow_nan=False)

    def test_all_historical_tracks_and_parent_order(self):
        y, ranks, hard, raw, v7 = toy()
        # A different ordering for each historical track, including same-ranking crossovers.
        rng = np.random.default_rng(193)
        for rank in ranks:
            rng.shuffle(rank)
        for k, other in [('V4-0003', 'V31-0005'), ('V4-0012', 'V31-0021')]:
            ranks[TRACK[k]] = ranks[TRACK[other]]
        raw = {k: ranks[TRACK[k]].astype(float) for k in s.RAW}
        for i, name in enumerate(parent.ANCHORS):
            v7['scores'][i] = raw[name]
        for name, source in AUC_SOURCE.items():
            v7['scores'][parent.ROW[name]] = v7['scores'][parent.ROW[source]]
        v7['scores'][parent.ROW[s.BEFORE]] = y
        correct, wins = s.score_counts(y, ranks, hard, raw, v7)
        expected = []
        for rank in ranks.tolist():
            expected.append(sum(2*(a > b) + (a == b) for i, a in enumerate(rank) if y[i]
                                for j, b in enumerate(rank) if not y[j]))
        self.assertEqual(wins[:len(HIST)], [expected[TRACK[k]] for k in HIST])
        self.assertEqual(wins[ROW[s.BEFORE]], 24)
        self.assertEqual(wins[ROW[s.parent.CROSS[0]]], wins[ROW[CONTROL]])
        self.assertEqual(len(correct), 5129)

    def test_invalid_inputs(self):
        y, ranks, hard, raw, v7 = toy()
        for labels in (y*0, y+1, y[:, None]):
            self.assertRaises(ValueError, s.score_counts, labels, ranks, hard, raw, v7)
        for key in parent.ANCHORS:
            i = parent.ROW[key]
            v7['hard'][i, 0] ^= 1
            self.assertRaises(ValueError, s.score_counts, y, ranks, hard, raw, v7)
            v7['hard'][i, 0] ^= 1
        v7['scores'][0, 0] = 1e-12  # Near-zero perturbation breaks a tie and changes U.
        self.assertRaises(ValueError, s.score_counts, y, ranks, hard, raw, v7)
        v7['scores'][0, 0] = 0.
        self.assertRaises(ValueError, s.score_counts, y, ranks, hard, {}, v7)
        raw[CONTROL][0] = np.nan
        self.assertRaises(ValueError, s.score_counts, y, ranks, hard, raw, v7)
        raw[CONTROL][0] = 0.
        ranks[0, 4] = 4
        self.assertRaises(ValueError, s.score_counts, y, ranks, hard, raw, v7)

    def test_large_rank_and_single_tie(self):
        n = 10282
        r = np.arange(n, dtype=np.uint16)
        p = r > 9999
        self.assertEqual(s.wins2(r, p), 2*282*10000)
        self.assertEqual(s.wins2(r*0, p), 282*10000)
        self.assertEqual(s.wins2(r, ~p), 0)


def freeze():
    resource = dict(seconds=2., cpu_seconds=1., peak_rss_kib=10)
    return dict(status='BLIND FREEZE', run_id='mock-only', synthetic=False,
                counts=dict(s.BUDGET), keys=list(KEYS), fits=132*220-1, skipped=1,
                heads=dict(solved=18*220), interrupted=1, fallback=2,
                parent_fits=161*220-1, parent_skipped=1, resources=dict(train=resource, adapt=resource))


def mock_report():
    """Different winners by profile, an ineligible perfect row, and unequal denominators."""
    report = {}
    for index, b in enumerate(BENCHMARKS):
        rows = []
        for cell in s.CELLS:
            _, target, seed = cell
            p = 10 + target
            n = 2*p
            correct = [p]*len(KEYS)
            wins = [p*p]*len(KEYS)
            correct[ROW['V31-0001']] = n
            wins[ROW['V31-0001']] = 2*p*p
            if index < 6:
                for k in ('V31-0008', 'V31-0009'):
                    correct[ROW[k]] += 2
                wins[ROW['V31-0009']] += 2
            elif index < 9:
                correct[ROW['V31-0006']] = n
            else:
                wins[ROW['V31-0007']] += 6
            correct[ROW[PRIMARY]] += seed-1
            for key, source in AUC_SOURCE.items():
                if source == PRIMARY:
                    wins[ROW[key]] += 2
            rows.append(dict(cell=cell.copy(), n=n, positive=p, counts=[correct, wins]))
        report[b] = rows
    return report


class Summaries(unittest.TestCase):
    def test_missing_duplicate_inconsistent_and_alias(self):
        report = mock_report()
        self.assertRaises(ValueError, s.validate, {BENCHMARKS[0]: []})
        first = report[BENCHMARKS[0]][0]
        first['cell'][2] = 1
        self.assertRaises(ValueError, s.validate, report)
        first['cell'][2] = 0
        first['positive'] += 1
        self.assertRaises(ValueError, s.validate, report)
        first['positive'] -= 1
        first['counts'][0][0] = True
        self.assertRaises(ValueError, s.validate, report)
        first['counts'][0][0] = 1
        first['counts'][1][ROW['V4-0018']] += 1
        self.assertRaises(ValueError, s.validate, report)

    def test_invalid_freeze(self):
        for update in ({'synthetic': True}, {'counts': {}}, {'keys': []}, {'fits': 0},
                       {'parent_skipped': 2}, {'status': 'pending'}):
            self.assertRaises(ValueError, s.finish, {}, {**freeze(), **update}, None)

    def test_strict_gates(self):
        base = {k: {g: Q(1, 2) for g in MAIN_GROUPS} for k in KEYS}
        self.assertFalse(s.decide(base, {}, {})['H1'])
        for g in MAIN_GROUPS:
            base[PRIMARY][g] += Q(1, 10**30)
        base[SHARED]['legacy72_accuracy'] = base[PRIMARY]['legacy72_accuracy']
        base[SUPERVISION[0]] = base[PRIMARY].copy()
        outcome = s.decide(base, {}, {})
        self.assertTrue(outcome['H1'])
        self.assertFalse(outcome['H2'])
        self.assertTrue(all(row['structural'] and not row['supervision']
                            for row in outcome['H3'].values()))
        base[CONTROL]['OGB24_roc_auc'] = base[PRIMARY]['OGB24_roc_auc']
        self.assertEqual(s.decide(base, {}, {})['status'], 'NOT_SUPPORTED')
        ref = KDD[BENCHMARKS[0]][0]
        self.assertNotIn('**', marked(ref, ref))
        self.assertIn('**', marked(ref+Q(1, 10**30), ref))

    def test_full_grid(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            decision = s.finish(mock_report(), freeze(), out)
            self.assertEqual(decision['status'], 'SUPPORTED')
            self.assertTrue(decision['H2'])
            self.assertEqual(decision['winners']['v3.1'], dict(
                legacy72='V31-0009', TU108='V31-0006', OGB24='V31-0007'))
            self.assertEqual(decision['winners']['v7'], dict.fromkeys(PROFILES, PRIMARY))
            for version in ('v4', 'v5', 'v6'):
                eligible = [k for k in GROUPS[version] if ROWS[k].eligible]
                typed = sorted(eligible, key=lambda k: ROWS[k].key)
                self.assertEqual(decision['winners'][version], dict.fromkeys(PROFILES, typed[0]))
                self.assertEqual(decision['OGB24_exact_ties'][version], typed)
            self.assertEqual(decision['winner_keys']['V4-0014'], ['cut', '0.10', '0.001'])
            with (out/'GRID.csv').open(encoding='utf-8', newline='') as f:
                grid = list(csv.DictReader(f))
            self.assertEqual([r['condition_id'] for r in grid], list(KEYS))
            self.assertEqual(sum(bool(r['TU108_rank']) for r in grid), 4772)
            self.assertEqual(grid[0]['OGB24_rank'], '')
            self.assertEqual(grid[ROW['V4-0018']]['OGB24_tie_group'], 'V4-0014')
            self.assertNotIn('ogbg-molhiv_node_accuracy', grid[0])
            summary = json.loads((out/'analysis.json').read_bytes())
            self.assertEqual(summary['decision'], decision)
            expected = sum(Q(1, 2*p) for p in range(10, 14))/4
            self.assertEqual(Q(decision['primary_delta']['TU108_accuracy']), expected)
            expected_auc = sum(Q(1, p*p) for p in range(10, 14))/4
            self.assertEqual(Q(decision['primary_delta']['OGB24_roc_auc']), expected_auc)
            row = summary['contrasts'][PRIMARY+' − '+CONTROL]['TU108_accuracy']
            self.assertEqual([Q(x) for x in row['by_seed']], [expected*(i-1) for i in range(5)])
            self.assertEqual((row['wins'], row['ties'], row['losses']), (108, 0, 0))
            self.assertEqual(len(row['omit']), 5)
            self.assertGreater(row['seed_sd'], 0)
            self.assertEqual(len(summary['v61']), 17)
            self.assertEqual(summary['references']['envelope48'][PRIMARY]['total'], 48)
            self.assertEqual(summary['references']['KDD12'][PRIMARY]['total'], 12)
            self.assertTrue(any(x['axis'] == 'v7.output.readout' and x['pairs'] == 160
                                for x in summary['sensitivity']))
            report = (out/'report.md').read_text(encoding='utf-8')
            for item in ('3→2', 'ogbg-molhiv Edge', 'FRANKENSTEIN Node', 'USBD', 'V7-0374',
                         'V6-2876', 'V6-2941', 'V31-0009', 'V31-0006', 'V31-0007'):
                self.assertIn(item, report)
            for path in out.iterdir():
                self.assertNotIn(b'\r', path.read_bytes())


if __name__ == '__main__':
    unittest.main()
