"""Only generated graphs. Run on the approved remote Linux environment."""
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


def fixture(n, *, mode='tu', offset=0):
    rng = np.random.default_rng(805 + offset)
    graphs = []
    for gid in range(offset, offset+n):
        count = 2 + gid % 5
        edge = np.array([np.arange(count-1), np.arange(1, count)], dtype=np.int64)
        if gid % 7 == 0:
            edge = np.empty((2, 0), dtype=np.int64)
        if mode == 'continuous':
            x = rng.standard_normal((count, 780))
            x[:, -1] = 1.
            graphs.append(Graph(gid, count, edge, node_attributes=x))
        elif mode == 'multi':
            x = rng.integers(0, 4, size=(count, 9))
            graphs.append(Graph(gid, count, edge, node_attributes=x))
        else:
            graphs.append(Graph(gid, count, edge, node_labels=rng.integers(0, 4, (count, 1))))
    return graphs


def manifest(folder):
    return tuple(hashlib.sha256((folder / name).read_bytes()).hexdigest() for name in m.MODEL_FILES)


class Comparison(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.site = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.site.cleanup)
        cls.folder = Path(cls.site.name)
        cls.train = fixture(25)
        cls.labels = np.arange(25) % 2
        cls.target = fixture(17, offset=40)
        cls.seed, cls.kind = 1, 'categorical_vocab'
        cls.logs = m.train(cls.train, cls.labels, cls.seed, cls.kind, 'unit', cls.folder)
        cls.pins = manifest(cls.folder)
        cls.packages = m.load_models(cls.folder, cls.pins, 'unit', cls.seed)
        cls.arrays, cls.diag = m.infer(cls.packages, cls.target)

    def test_v31_v4_direct_parity(self):
        # Refit directly using the V3.1 implementation, independent of the V4 package.
        v31 = m.v31
        spec = v31.ft.prep.fit(self.train, self.kind)
        phi, enc = v31.ft.source_features(self.train, spec, v31.MAIN, self.seed)
        solver = m._kernel('3.1', 'logreg_solver')
        w, b, _ = solver.fit(phi, self.labels)
        pkg = v31.package(v31.MAIN, self.seed, spec, enc, w, b)
        native, _ = v31.infer(pkg, self.target, 2, m.v4.base.RANKING)
        for name, original in [('V31_frozen', 'ctrl_frozen_specrff'),
                               ('V31_default', 'V31_default'), ('V31_devbest', 'V31_DevBest')]:
            row = native['names'].tolist().index(original)
            np.testing.assert_array_equal(self.arrays['scores'][m.KEYS.index(name)], native['scores'][row])
        base = self.packages[0]
        f, g, W, ids, _ = m.v4.base.base_forward(base, self.target)
        np.testing.assert_array_equal(ids, self.arrays['ids'])
        for name in ('V31_devbest', 'V4_default', 'V4_fixed_k0'):
            np.testing.assert_array_equal(g, self.arrays['scores'][m.KEYS.index(name)])
        original = m.v4.cut.predict(f, g, W, base['cut_theta'])
        np.testing.assert_array_equal(original['hard'], self.arrays['hard'][m.KEYS.index('V4_default')])
        self.assertEqual(original['k'], self.diag['v4_k'])

    def test_source_only_oof(self):
        m.validate_logs(self.logs, self.packages, self.kind, len(self.train))
        self.assertEqual(self.logs['fits'], 21)
        pairs = []
        for split in m.v4.folds(self.train, self.seed, phase=2):
            _, _, support, held = split
            self.assertFalse(set(support) & set(held))
            episode, _ = m.v4.simulate(self.train, self.labels, self.seed, self.kind, 2, split)
            pairs.append(episode.pair())
        reference = m.v4.cut.fit(pairs)
        np.testing.assert_array_equal(m.model_theta(self.packages), reference)
        altered = deepcopy(self.logs)
        altered['folds'][0]['convergence']['grad_inf'] = 1.e-4
        self.assertRaises(ValueError, m.validate_logs, altered, self.packages, self.kind, len(self.train))
        with tempfile.TemporaryDirectory() as tmp:
            graphs = fixture(5)
            small = m.train(graphs, np.array([1, 0, 0, 0, 0]), 0, self.kind, 'small', Path(tmp))
            self.assertEqual(small['skipped'], 3)
            self.assertEqual(small['fits'], 18)
            self.assertTrue(small['degenerate'])

    def test_selected_edges_only(self):
        self.assertEqual(len(self.packages[1]), 3)
        self.assertEqual(len(self.packages[2]), 2)
        self.assertEqual(len(m.KEYS), 17)
        self.assertEqual(set(m.KEYS), set(m.FROZEN_FOR) | set(m.ZERO_KEYS) | {'V4_default'})
        self.assertEqual(self.arrays['hard'].dtype, np.uint8)
        self.assertEqual(self.arrays['scores'].dtype, np.float64)
        self.assertEqual(self.arrays['scores'].shape, (17, len(self.target)))
        self.assertEqual(self.arrays['hard'].shape, self.arrays['scores'].shape)
        for name, ref in m.FROZEN_FOR.items():
            i = m.KEYS.index(name)
            f = self.arrays['scores'][m.KEYS.index(ref)]
            order = np.lexsort((self.arrays['ids'], -self.arrays['scores'][i]))
            expected = np.zeros(len(order), dtype=np.uint8)
            expected[order[:np.count_nonzero(f >= 0.)]] = 1
            np.testing.assert_array_equal(expected, self.arrays['hard'][i])
        for name in m.ZERO_KEYS:
            i = m.KEYS.index(name)
            np.testing.assert_array_equal(self.arrays['scores'][i] >= 0., self.arrays['hard'][i])
        for ref, native in [('V5_default', m.v5.DEFAULT), ('V6_default', m.v6_grid.DEFAULT)]:
            module, models, rows = ((m.v5, self.packages[1], m.V5_ROWS) if ref == 'V5_default'
                                    else (m.v6, self.packages[2], m.V6_ROWS))
            native_rows = (native,)
            frozen = {native[:4]: models[native[:4]]}
            result, _ = module.infer(frozen, self.target, native_rows)
            self.assertEqual(rows[ref], native)
            np.testing.assert_allclose(result['scores'][0], self.arrays['scores'][m.KEYS.index(ref)],
                                       rtol=0., atol=5e-11)

    def test_input_isolation_and_order(self):
        original = m.v31.ascii_json(self.diag)
        before = [g.node_labels.copy() for g in self.train]
        try:
            for graph in self.train:
                graph.node_labels[:] = 1111
            self.labels[:] = 1 - self.labels
            changed, diag = m.infer(self.packages, self.target[::-1])
        finally:
            for graph, values in zip(self.train, before, strict=True):
                graph.node_labels[:] = values
            self.labels[:] = np.arange(len(self.train)) % 2
        self.assertEqual(original, m.v31.ascii_json(diag))
        for k, value in self.arrays.items():
            np.testing.assert_array_equal(changed[k], value)
        self.assertRaises(ValueError, m.train, self.train[::-1], self.labels, self.seed,
                          self.kind, 'unit', self.folder)

    def test_access_and_closed_fields(self):
        self.assertEqual(set(p.name for p in self.folder.iterdir()), set(m.MODEL_FILES))
        self.assertRaises(ValueError, m.load_models, self.folder, self.pins, 'other', self.seed)
        self.assertRaises(ValueError, m.load_models, self.folder, self.pins, 'unit', 3)
        self.assertRaises(ValueError, m.load_models, self.folder, self.pins[::-1], 'unit', self.seed)
        for pkg, validate in ((self.packages[0], m.v4.base.validate_package),
                              (self.packages[1][m.v5.MAIN], m.v5.validate),
                              (self.packages[2][m.v6_grid.MAIN], m.v6_models.validate)):
            self.assertRaises(ValueError, validate, dict(pkg, y=self.labels.tolist()))
        plan = m.v31.parse((EXP/'configs/plan.json').read_bytes())
        plan['fixed_configurations']['V31_default'][1] += 1
        self.assertRaises(ValueError, m.verify_plan, plan)
        altered = deepcopy(self.diag)
        altered['diffusion']['V6_devbest']['residual'] = 1.e-4
        self.assertRaises(ValueError, m.validate_diag, altered, len(self.target))

    def test_native_modalities(self):
        for mode, kind in [('continuous', 'continuous_zscore'), ('multi', 'categorical_vocab')]:
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                src = fixture(6, mode=mode)
                target = fixture(4, mode=mode, offset=20)
                logs = m.train(src, np.arange(6) % 2, 0, kind, 'src', folder)
                models = m.load_models(folder, manifest(folder), 'src', 0)
                m.validate_logs(logs, models, kind, len(src))
                spec = models[0]['input_spec']
                self.assertEqual(spec['kind'], kind)
                if mode == 'multi':
                    target[0].node_attributes[0, :] = 123456
                    self.assertEqual(len(spec['vocab_tokens']), 9)
                    self.assertTrue(all(123456 not in v for v in spec['vocab_tokens']))
                else:
                    self.assertEqual(spec['input_dim'], 782)
                    self.assertEqual(spec['std'][-1], 1.e-6)
                result, _ = m.infer(models, target)
                self.assertTrue(np.isfinite(result['scores']).all())


if __name__ == '__main__':
    unittest.main(verbosity=2)
