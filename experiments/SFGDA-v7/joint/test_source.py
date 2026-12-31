"""Synthetic source and delivery checks for remote Linux execution only."""
from copy import deepcopy
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parents[2])]

from sfgda.graphs import Graph
from src import encoding, model as v7_model
from historical import v31, v31_solver, v4, v5, v6_grid, v6_models
import linear
import source


def fixture(n, mode='categorical'):
    rng = np.random.default_rng(731)
    graphs = []
    for gid in range(n):
        size = 3 + gid % 5
        edges = np.array([np.arange(size-1), np.arange(1, size)])
        if gid % 7 == 0:
            edges = np.empty((2, 0), np.int64)
        if mode == 'continuous':
            features = dict(node_attributes=rng.normal(size=(size, 6)))
        elif mode == 'multi':
            features = dict(node_attributes=rng.integers(0, 5, size=(size, 9)))
        else:
            features = dict(node_labels=rng.integers(0, 7, size=(size, 1)))
        graphs.append(Graph(gid, size, edges, **features))
    return graphs


def digest(data):
    return hashlib.sha256(data).hexdigest()


class Solver(unittest.TestCase):
    def test_cached_and_native_paths(self):
        solver = v6_models.logreg_solver
        rng = np.random.default_rng(901)
        keys = tuple((9, 8, 1., penalty) for penalty in (.5, 1., 2., 4.))
        for n, p, use_gram in ((24, 46, True), (45, 40, True), (40, 8, False)):
            X = rng.normal(size=(n, p))
            X[:, -1] = X[:, -2]  # Singular unregularized Gram.
            X[:, 0] *= 50.
            y = (np.arange(n) == 0).astype(int)
            for key, w, b, info in linear.fit_group(solver, X, y, keys, set()):
                self.assertEqual(info['backend'], 'gram' if use_gram else 'native')
                self.assertIsNone(info['fallback'])
                ref_w, ref_b, ref = solver.fit(X, y, key[-1])
                np.testing.assert_allclose(w, ref_w, rtol=1e-8, atol=1e-9)
                self.assertAlmostEqual(b, ref_b, places=8)
                self.assertAlmostEqual(info['objective'], ref['objective'], places=10)
                z = X @ w + b
                r = 1./(1. + np.exp(-z)) - y
                gradient = np.r_[X.T @ r + key[-1]*w, r.sum()]
                self.assertLessEqual(np.linalg.norm(gradient, np.inf), 1.01e-10)
                self.assertLessEqual(info['max_block_residual'], 1e-6)

    def test_gram_overflow_then_native_stationary_solution(self):
        # The constant matrix has entries whose 16-term inner product overflows.
        # Alternating balanced labels give an exact zero gradient at the origin.
        X = np.full((8, 16), 2.**510)
        y = np.arange(8) % 2
        keys = ((9, 8, 1., 4.),)
        row, = linear.fit_group(v6_models.logreg_solver, X, y, keys, set())
        _, w, b, info = row
        self.assertEqual(info['backend'], 'native')
        self.assertEqual(info['fallback'], dict(error='FloatingPointError', updates=0,
                                                reason='arithmetic'))
        self.assertEqual(info['grad_inf'], 0.)
        self.assertFalse(np.any(w))
        self.assertEqual(b, 0.)


class Provider(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.folder = Path(tmp.name)
        cls.graphs = fixture(55)
        cls.y = np.arange(55) % 2
        cls.seed, cls.kind = 2, 'categorical_vocab'
        logs = source.train(cls.graphs, cls.y, cls.seed, cls.kind, 'joint', cls.folder)
        cls.logs = v31.parse(v31.ascii_json(logs))
        cls.pins = tuple(digest((cls.folder/name).read_bytes()) for name in source.MODEL_FILES)
        cls.models = source.load_models(cls.folder, cls.pins, 'joint', cls.seed)

    def test_full_cohort_and_receipts(self):
        source.validate_logs(self.logs, self.models, self.kind, len(self.y))
        self.assertEqual(set(p.name for p in self.folder.iterdir()), set(source.MODEL_FILES))
        self.assertEqual((self.logs['fits'], self.logs['skipped']), (132, 0))
        self.assertEqual(len(self.logs['heads']), 18)
        self.assertEqual(len(self.logs['full']), 107)
        self.assertEqual((len(self.models[4]), len(self.models[5])), (76, 28))
        for key, value in [('fits', 131), ('skipped', 1), ('heads', {})]:
            logs = dict(self.logs, **{key: value})
            self.assertRaises(ValueError, source.validate_logs, logs, self.models, self.kind, 55)
        for field, index, key, bad in [('full', 3, 'grad_inf', 1e-8), ('full', 4, 'alpha', -1.),
                                       ('full', -1, 'key', []), ('folds', 22, 'curve_counts', {})]:
            logs = deepcopy(self.logs)
            logs[field][index][key] = bad
            self.assertRaises(ValueError, source.validate_logs, logs, self.models, self.kind, 55)

    def test_v31_direct_fits_and_native_v4_controls(self):
        three, base, controls = self.models[:3]
        spec = v31.ft.prep.fit(self.graphs, self.kind)
        for key in v31.MODELS:
            X, enc = v31.ft.source_features(self.graphs, spec, key, self.seed)
            w, b, _ = v31_solver.fit(X, self.y)
            native = v31.package(key, self.seed, spec, enc, w, b)
            self.assertEqual(three[key]['sha256_manifest'], native['sha256_manifest'])
        native, ctrl, _ = v4.train(self.graphs, self.y, self.seed, self.kind, phase=1)
        self.assertEqual(base['sha256_manifest'], native['sha256_manifest'])
        self.assertEqual(controls['sha256_manifest'], ctrl['sha256_manifest'])

    def test_corner_heads_against_independent_holdout_curves(self):
        bank = {.1: [], .4: []}
        for _, _, support, hold in v4.folds(self.graphs, self.seed, phase=2):
            self.assertFalse(set(support) & set(hold))
            model, _ = v4.base.base_fit([self.graphs[i] for i in support], self.y[support],
                                        self.seed, self.kind)
            f, g, W, ids, _ = v4.base.base_forward(model, [self.graphs[i] for i in hold])
            np.testing.assert_array_equal(ids, hold)
            for radius in bank:
                bank[radius].append(v4.cut.source_episode(f, g, W, self.y[hold], radius))
        self.assertEqual(len(self.models[3]), 4)
        for (_, radius, ridge), theta in self.models[3].items():
            pairs = bank[float(radius)]
            self.assertTrue(any(len(c.cuts) > 1 for c, _ in pairs))
            ref = v4.cut.fit(pairs, ridge=float(ridge), alpha=float(radius))
            np.testing.assert_array_equal(theta, ref)

    def test_all_edges_against_original_models(self):
        for module, keys, bank, native in ((v5, source.V5_KEYS, self.models[4], source.NATIVE5),
                                           (v6_models, source.V6_KEYS, self.models[5], source.NATIVE6)):
            main, controls, _ = module.train(self.graphs, self.y, self.seed, self.kind, keys, 'joint')
            with tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                (folder/'model.bin').write_bytes(main)
                (folder/'controls.bin').write_bytes(controls)
                pins = (digest(main), digest(controls))
                reference = module.load_models(folder, pins, keys, 'joint', self.seed)
            self.assertEqual(set(bank), set(reference))
            for key, expected in reference.items():
                actual = bank[key]
                if key in native:
                    self.assertEqual(actual['sha256_manifest'], expected['sha256_manifest'])
                self.assertEqual(actual['edge_spec'], expected['edge_spec'])
                for field in ('primal_w', 'primal_b', 'edge_svec_B'):
                    np.testing.assert_allclose(actual[field], expected[field], rtol=1e-8, atol=1e-9)

    def test_v7_base_bytes(self):
        spec = v6_models.prep.fit(self.graphs, self.kind)
        X, c, _, enc, _ = encoding.encode(self.graphs, spec, self.seed, extra=True)
        raw, _ = v7_model._fit_base(X, c, self.y, spec, enc, 'joint', self.seed)
        self.assertEqual(raw, v6_models.pack(self.models[5][(9, 8, 1., 4.)]))

    def test_reject_foreign_delivery_and_unregistered_fields(self):
        for origin, seed in [('wrong-source', self.seed), ('joint', 0)]:
            self.assertRaises(ValueError, source.load_models, self.folder, self.pins, origin, seed)
        self.assertRaises(ValueError, source.load_models, self.folder, self.pins[:-1], 'joint', self.seed)
        three, base, controls, _, five, six = self.models
        for validate, data in ((v31.validate_package, three[v31.MAIN]), (v4.base.validate_package, base),
                               (v4.base.validate_controls, controls), (v5.validate, five[v5.MAIN]),
                               (v6_models.validate, six[v6_grid.MAIN])):
            self.assertRaises(ValueError, validate, dict(data, labels=self.y.tolist()))
        path = source.MODEL_FILES[4]
        raw = (self.folder / path).read_bytes()
        header, body = raw.split(b'\n', 1)
        extra = v31.ascii_json(dict(v31.parse(header), labels=[])) + b'\n' + body
        with tempfile.TemporaryDirectory() as tmp:
            for bad in (extra, raw[:-1], raw+b'X', raw[:-8]+np.array([np.nan], '<f8').tobytes()):
                pins = list(self.pins)
                pins[4] = digest(bad)
                (Path(tmp)/path).write_bytes(bad)
                self.assertRaises(ValueError, source._load_corners, Path(tmp), pins, 'joint', self.seed)

    def test_invalid_support_and_single_class_skips(self):
        for graphs, labels in ((self.graphs[::-1], self.y), (self.graphs, self.y[:-1]),
                               (self.graphs, np.zeros_like(self.y)),
                               (self.graphs, np.ma.masked_equal(self.y, 0))):
            self.assertRaises(ValueError, source.train, graphs, labels, self.seed, self.kind,
                              'joint', self.folder)
        for mode, kind in [('multi', 'categorical_vocab'), ('continuous', 'continuous_zscore')]:
            graphs = fixture(5, mode)
            y = np.array([1, 0, 0, 0, 0])
            base, controls, heads, logs = source._cut_models(graphs, y, 0, kind)
            self.assertEqual(logs['skipped'], 5)
            self.assertEqual(source._check_folds(logs['folds'], 5), 5)
            self.assertEqual(len(logs['degenerate']), 13)
            self.assertFalse(np.any(heads))
            self.assertFalse(np.any(base['cut_theta']))
            self.assertEqual(base['input_spec'], v31.ft.prep.fit(graphs, kind))
            v4.base.validate_controls(controls, 1)


if __name__ == '__main__':
    unittest.main()
