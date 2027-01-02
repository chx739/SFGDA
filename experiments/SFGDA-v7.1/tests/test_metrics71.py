"""Synthetic fixtures only. No production inputs, gates or artifacts are released."""
import csv
import json
from fractions import Fraction as Q
from io import StringIO
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

import metrics71 as m


def fixture(k=1):
    # Two positives (first and third), a mixed-class tie and canonical ascending IDs.
    y = np.array([1, 0, 1, 0], dtype=np.int64)
    x = np.array([2., 1., 1., -2.])
    scores = np.tile(x, (39, 1))
    counts = dict.fromkeys(m.KEYS, 2)
    for key in ('G08', 'B_K', 'R_K', 'NONE', 'HALF', 'FULL', 'NONE_A0', 'NONE_A1', 'NONE_PHI'):
        counts[key] = k
    counts.update(ZERO=3, H=3)
    scores[m.KEYS.index('F')] = [2., 1., -1., -2.]
    hard = np.array([[int(i < counts[key]) for i in range(4)] for key in m.KEYS], dtype=np.uint8)
    arrays = dict(ids=np.arange(4, dtype=np.int64), keys=np.array(m.KEYS), hard=hard,
                  scores=scores, trace=np.zeros((10, 4)))
    diag = dict(counts=counts, u=k/4, v=k/4, q=.5, gate_mean=.5, clip_rate=0., uv_agree=.5,
                gate_zero=.5, gate_one=.5, gate_q25=0., gate_q50=.5, gate_q75=1.,
                u_rms=1., v_rms=1., saturated=False, at_radius=k != 2, moved=k-2,
                round_zero=False, same_side=k != 2)
    return y, arrays, diag


def full_results():
    cells = [m.score_cell(*fixture(k), 0, 1, j) for j, k in enumerate((1, 3, 1, 3, 2))]
    return {b: [dict(cells[j], s=s, t=t) for s, t, j in m.CELLS] for b in m.BENCHMARKS}


class MetricsTest(unittest.TestCase):
    def test_registered_roster(self):
        folder = Path(__file__).resolve().parents[1]
        plan = json.loads((folder / 'configs/plan.json').read_bytes())
        self.assertEqual(plan['keys'], list(m.KEYS))
        self.assertEqual(plan['primary'], m.P)
        self.assertEqual(plan['candidates'], [dict(id=k, **v) for k, v in m.GRID.items()])
        self.assertEqual(plan['directions'], list(m.DIRECTIONS))
        self.assertEqual(plan['seeds'], list(m.SEEDS))
        self.assertEqual(plan['ranking'], {g: [*ms, 'id'] for g, ms in m.RANKING.items()})
        self.assertEqual(m.BENCHMARKS, tuple(reg['dataset'] + '_' + shift
                         for reg in plan['dataset_registrations'] for shift in reg['shifts']))
        refs = json.loads((folder.parent / 'SFGDA-v7/configs/run.json').read_bytes())
        for name, expected in (('usbd_kdd', m.KDD), ('usbd_published', m.ARXIV)):
            self.assertEqual(expected, {b: tuple(Q(v)/100 for v in col)
                                        for b, col in refs[name].items()})

    def test_half_wins_and_hard_counts(self):
        result = m.score_cell(*fixture(), 0, 1, 0)
        self.assertEqual(result['rows']['G08']['wins2'], 7)
        self.assertEqual(result['rows']['B']['correct'], 2)
        self.assertEqual(result['rows']['G08']['correct'], 3)
        self.assertEqual(result['rows']['G08']['changed']['B'], 1)
        for key in ('trace', 'scores', 'ids', 'hard'):
            self.assertNotIn(key, result)
        json.dumps(result, allow_nan=False)
        y = np.array([False, True, True, False])
        for values in ((1., 1., 1., 1.), (0., 1., 1., -0.), (2., 1., 1., 2.), (2., 2., 1., 2.)):
            x = np.array(values)
            exact = sum(2 if a > b else int(a == b) for a in x[y] for b in x[~y])
            self.assertEqual(m._pair_wins2(y, x), exact)
            self.assertEqual(m._midrank_wins2(y, x), exact)

    def test_invalid_input_or_auc_disagreement_stops(self):
        with patch.object(m, '_midrank_wins2', return_value=6):
            with self.assertRaisesRegex(ValueError, 'algorithms'):
                m.score_cell(*fixture(), 0, 1, 0)
        for flaw in ('oneclass', 'nan', 'count', 'track', 'keys', 'gid', 'class', 'diagnostics'):
            y, z, d = fixture()
            if flaw == 'oneclass':
                y[:] = 1
            if flaw == 'class':
                y[0] = 2
            if flaw == 'gid':
                z['ids'][0] = 1
            if flaw == 'nan':
                z['scores'][0, 0] = np.nan
            if flaw == 'diagnostics':
                d['u'] = np.inf
            if flaw == 'count':
                z['hard'][0, 0] ^= 1
            if flaw == 'track':
                z['scores'][1, 0] += 1.e-12  # unchanged AUC, changed score bytes
            if flaw == 'keys':
                z['keys'][0] = 'G02'
            with self.subTest(flaw=flaw), self.assertRaises(ValueError):
                m.score_cell(y, z, d, 0, 1, 0)

    def test_extreme_rates_and_minority(self):
        for k in (0, 1, 19, 20):
            row = dict(k=k, tp=min(1, k), correct=19-k+2*min(1, k), wins2=19,
                       changed=dict.fromkeys(m.ANCHORS, 0))
            values = m._rates(row, dict.fromkeys(m.ANCHORS, row), 20, 1)
            self.assertEqual(values['minority_recall'], int(k > 0))
            self.assertEqual(values['high'], int(k >= 19))
            self.assertEqual(values['low'], int(k <= 1))
            self.assertEqual(values['all_negative'], int(k == 0))
            self.assertEqual(values['all_positive'], int(k == 20))
            self.assertEqual(values['gap'], 0)

    def test_decision_boundaries_and_rank_ties(self):
        groups = full_constant_groups()
        tu, ogb = groups['TU108'], groups['OGB24']
        tu['G08'].update(accuracy=Q(3, 4), roc_auc=Q(3, 4), mae=Q(1, 8))
        tu['R_K']['accuracy'] = Q(5, 8)
        tu['G01']['accuracy'] = tu['G08']['accuracy']
        tu['PHI'].update(accuracy=1, roc_auc=1)  # excluded control
        ogb['B']['roc_auc'] += Q(1, 1000)
        for key in ('R', 'NONE', 'HALF'):
            ogb[key]['roc_auc'] -= Q(1, 10)
        decision = m.decide(groups)
        self.assertTrue(decision['H1'] and decision['H2'])
        self.assertTrue(decision['H3']['TU108']['supported'])
        self.assertTrue(decision['H3']['OGB24']['ranking'])
        self.assertFalse(decision['H3']['OGB24']['propagation'])  # FULL tied
        self.assertEqual(decision['ties']['OGB24'], list(m.GRID))
        self.assertEqual(decision['winners'], dict(TU108='G08', legacy72='G01', OGB24='G01'))
        ogb['B']['roc_auc'] += Q(1, 10**20)
        tu['R_K']['accuracy'] = tu['R']['accuracy']
        decision = m.decide(groups)
        self.assertFalse(decision['H1'] or decision['H2'])
        self.assertFalse(m.decide(full_constant_groups())['H1'])

    def test_coverage_failure(self):
        for error in ('missing', 'swap', 'shape', 'auc', 'id'):
            data = full_results()
            cells = data[m.BENCHMARKS[0]]
            if error == 'missing':
                cells.pop()
            if error == 'swap':
                cells[0], cells[1] = cells[1], cells[0]
            if error == 'shape':
                cells[1]['positive'] = 1
            if error == 'auc':
                cells[0]['rows']['G09']['wins2'] -= 1
            if error == 'id':
                del cells[0]['rows']['H']
            with self.subTest(error=error), self.assertRaises(ValueError):
                m.finish(data, 'fixture')

    def test_paired_full_report(self):
        data = full_results()
        analysis, md, grid, detail = m.finish(data, 'fixture')
        json.dumps(analysis, allow_nan=False)
        self.assertEqual(analysis['group_means']['TU108']['G08']['mae'], '1/5')
        self.assertEqual(analysis['group_means']['TU108']['G08']['bias'], '0')
        self.assertEqual(analysis['group_means']['OGB24']['G08']['roc_auc'], '7/8')
        self.assertFalse(analysis['decision']['H1'])
        contrast = analysis['paired']['TU108']['G08−B']
        self.assertEqual(contrast['accuracy']['by_seed'], ['1/4'] * 4 + ['0'])
        self.assertAlmostEqual(contrast['accuracy']['sample_sd'], (1 / 80) ** .5)
        self.assertEqual(contrast['accuracy']['wins'], 108)
        self.assertEqual(contrast['mae']['losses'], 108)
        self.assertEqual(len(analysis['leave_one_out']['TU108']), 5)
        self.assertEqual(len(analysis['focus']), 6)
        self.assertEqual(len(list(csv.DictReader(StringIO(grid)))), 39)
        self.assertEqual(len(list(csv.DictReader(StringIO(detail)))), 39 * 132)
        self.assertIn('USBD 原文三方向', md)
        self.assertIn('66.64', md)
        self.assertNotIn('\r', md + grid + detail)

    def test_published_tie_and_unrounded_win(self):
        ref = m.KDD['Mutagenicity_node'][0]
        self.assertEqual(m._strict(ref, ref), '75.10')
        self.assertEqual(m._strict(ref + Q(1, 10**20), ref), '**75.10**')
        self.assertEqual(m._pp(-Q(1, 1000)), '-0.10')


def full_constant_groups():
    return {g: {k: dict(accuracy=Q(1, 2), roc_auc=Q(1, 2), mae=Q(1, 4))
                for k in m.KEYS} for g in m.GROUPS}
