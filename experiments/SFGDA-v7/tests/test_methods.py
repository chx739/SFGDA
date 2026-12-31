"""Generated-graph regression checks for the production adapter. Run on remote Linux."""
from copy import deepcopy
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest

EXP = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(EXP.parents[1]), str(EXP)]

import numpy as np
from sfgda.graphs import Graph
from src import methods as m
from src.config import BASE_KEY, CONTROLS, Config
from src.legacy import adapt, ft, prep
from src.model import fit_source, predict_target
from src.package import pack
from src.roster import CONFIGS, MAIN, READOUT, ROW


def examples(seed, n):
    rng = np.random.default_rng(seed)
    graphs = []
    for i in range(n):
        size = 5 + i % 3
        pairs = [(j, j+1) for j in range(size-1)] + [(0, 2 + i % 3)]
        edges = np.asarray(pairs, np.int64).T if i else np.empty((2, 0), np.int64)
        x = rng.integers(0, 5, (size, 2))
        graphs.append(Graph(11 + 3*i, size, edges, node_attributes=x))
    return graphs


class Production(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.out = Path(cls.tmp.name)
        cls.source = examples(88, 12)
        cls.target = examples(31, 18)
        cls.y = np.arange(len(cls.source)) % 2
        cls.logs = m.train(cls.source, cls.y, 3, prep.CATEGORICAL, 'unit', cls.out)
        cls.pins = cls.digests()
        cls.bank = m.load_models(cls.out, cls.pins, 'unit', 3)
        cls.arrays, cls.diag = m.infer(cls.bank, cls.target[::-1])

    @classmethod
    def digests(cls):
        return tuple(hashlib.sha256((cls.out/name).read_bytes()).hexdigest() for name in m.MODEL_FILES)

    def test_roster_and_delivery(self):
        self.assertEqual((len(m.KEYS), len(m.ELIGIBLE), len(self.bank)), (485, 144, 160))
        self.assertEqual(len(set(m.KEYS)), len(m.KEYS))
        self.assertEqual(READOUT[MAIN, 'g_fixed_k0'], m.DEFAULT)
        self.assertEqual(self.logs['fits'] + self.logs['skipped'], 161)
        m.validate_logs(self.logs, self.bank, prep.CATEGORICAL, len(self.source))
        native = fit_source(self.source, self.y, 3, source='unit')
        self.assertEqual(pack(native), pack(self.bank[MAIN]))
        self.assertRaises(ValueError, m.load_models, self.out, self.pins, 'wrong', 3)
        self.assertRaises(ValueError, m.load_models, self.out, self.pins, 'unit', 4)
        tampered = deepcopy(self.logs)
        tampered['residuals'][m.DEFAULT]['residual']['grad_inf'] = 1e12
        self.assertRaises(ValueError, m.validate_logs, tampered, self.bank, prep.CATEGORICAL, 12)
        path = self.out / m.MODEL_FILES[1]
        raw = path.read_bytes()
        try:
            for corrupt in (raw[:-1], raw + b'x', raw[:-1] + bytes([raw[-1] ^ 1])):
                path.write_bytes(corrupt)
                self.assertRaises(ValueError, m.load_models, self.out, self.digests(), 'unit', 3)
        finally:
            path.write_bytes(raw)

    def test_native_v7(self):
        # Every role-control implementation and each graph-axis extreme is exercised.
        graphs = self.target
        for cfg in (MAIN, *(Config(feature=k) for k in CONTROLS),
                    Config(neighbors=15, ray_scale=4), Config(neighbors=5, ray_scale=1),
                    Config(bins='coarse4', tau=16, direction_prop_weight=0)):
            pred = predict_target(self.bank[cfg], graphs, controls=True)
            np.testing.assert_array_equal(pred['ids'], self.arrays['ids'])
            for policy, hard_name, continuous in [
                    ('f_zero', 'f_zero', 'f'), ('g_fixed_k0', 'fixed_count', 'g'),
                    ('g_zero', 'zero_thresh', 'g')]:
                row = ROW[READOUT[cfg, policy]]
                np.testing.assert_array_equal(pred[continuous], self.arrays['scores'][row])
                np.testing.assert_array_equal(pred[hard_name], self.arrays['hard'][row])
            if cfg == MAIN:
                for policy in ('rank_g0_count_f', 'rank_g_count_f0'):
                    row = ROW[READOUT[MAIN, policy]]
                    np.testing.assert_array_equal(pred[policy], self.arrays['hard'][row])
                np.testing.assert_array_equal(pred['g0'], self.arrays['scores'][ROW[m.ORDINARY]])

    def test_native_v6_anchors(self):
        # Retain the historical projection layout, independently using the V6 encoder.
        base = self.bank[MAIN].base
        sketches = {(1, 24, 1.), (4, 12, .5), BASE_KEY[:3]}
        B = ft.unpack(base['edge_svec_B'].reshape(9, 528))
        weights = {(*k, 4.): np.zeros((k[0], 4*k[1], 4*k[1])) for k in sketches}
        weights[BASE_KEY] = B
        x, edges, _, target = ft.encode(self.target, base['input_spec'], 3, sketches,
                                        base['encoder_spec'], weights)
        c = edges[BASE_KEY[:3]]
        edge = c @ base['edge_svec_B']
        frozen = x @ base['primal_w'] + base['primal_b'] + edge
        ids = self.arrays['ids']
        composition = adapt.contexts.composition(target['descriptors'], target['endpoints'],
                                                 target['graph_index'], len(ids), 4)
        data = dict(f=frozen, E=edge, x=target['responses'][BASE_KEY], c=c, B=B)
        expected = np.empty((3, len(ids)))
        diagnostics = dict(geometries=[], spectra=[], diffusion=[None]*3)
        tracks = [(i, k[:-1]) for i, k in enumerate(m.ANCHORS.values())]
        adapt.model_scores(data, ids, target['t'], {4: composition}, tracks,
                           expected, diagnostics, BASE_KEY)
        np.testing.assert_array_equal(expected, self.arrays['scores'][:3])
        for i, key in enumerate(m.ANCHORS.values()):
            hard, _ = adapt.decision(frozen, expected[i], ids, key[-1])
            np.testing.assert_array_equal(hard, self.arrays['hard'][i])

    def test_decision_ties_corruption_and_isolates(self):
        ids, scores, hard = (self.arrays[k] for k in ('ids', 'scores', 'hard'))
        m.replay_decisions(ids, scores, hard, self.diag)
        for i in range(len(m.KEYS)):
            changed = hard.copy()
            changed[i, 0] ^= 1
            self.assertRaises(ValueError, m.replay_decisions, ids, scores, changed, self.diag)
        forged = scores.copy()
        forged[ROW[READOUT[MAIN, 'rank_g0_count_f']], 0] += 1.
        self.assertRaises(ValueError, m.replay_decisions, ids, forged, hard, self.diag)
        alone, details = m.infer(self.bank, self.target[:1])
        self.assertEqual(details['main']['zero_supported_fraction'], 1.)
        self.assertEqual(details['main']['mean_abs_delta'], 0.)
        np.testing.assert_array_equal(alone['scores'][ROW[m.DEFAULT]], alone['scores'][ROW[m.BASE]])
        # A strictly tied positive block at the cutoff must use ascending graph IDs.
        frozen = np.where(ids < ids[4], 1., -1.)
        mask, tied = adapt.decision(frozen, np.zeros(len(ids)), ids, 'fixed_k0')
        self.assertTrue(tied)
        np.testing.assert_array_equal(np.flatnonzero(mask), np.arange(4))


if __name__ == '__main__':
    unittest.main(verbosity=2)
