"""V7 synthetic integration checks, for a fresh Linux worker on the remote host."""
from dataclasses import replace
import hashlib
from itertools import combinations
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

EXP = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(EXP.parents[1]), str(EXP)]

import numpy as np

from sfgda._arrays import checked_bytes
from sfgda.domain import load_domain, write_domain
from sfgda.graphs import Graph
from sfgda.isolation import restrict
from src.config import BASE_KEY, CONTROLS, Config, source_configs
from src.legacy import adapt, ft, grid, logreg_solver, models, prep
from src.model import (fit_source, fit_source_with_diagnostics, iter_source_fits,
                       iter_target_predictions, predict_target)
from src.package import pack, unpack


def colored_product(gid, length, vertical):
    """K4 square C_length, with the two regular colorings of draft section 2.2."""
    edges, colors = [], []
    for b in range(length):
        offset = 4 * b
        edges.extend(combinations(range(offset, offset + 4), 2))
        for a in range(4):
            edges.append((offset + a, 4 * ((b + 1) % length) + a))
            colors.append(int(b % 2 == 0 if vertical else a < 2))
    return Graph(gid, len(colors), np.array(edges, np.int64).T, np.array(colors)[:, None])


def fixture(n, seed):
    rng = np.random.default_rng(seed)
    graphs = []
    for i in range(n):
        count = 5 + i % 4
        edges = [(v, v+1) for v in range(count-1)] + [(0, 2 + i % 3)]
        inputs = rng.integers(0, 4, size=(count, 2))
        graphs.append(Graph(i, count, np.asarray(edges, np.int64).T, inputs))
    return graphs


def fingerprint(result):
    return hashlib.sha256(b''.join(result[k].tobytes() for k in
                                  ('ids', 'f0', 'f', 'scores', 'fixed_count'))).hexdigest()


def confined_predict(folder, model_pin, shard_pin):
    # Import all dependencies first. No training or target data has been opened.
    allowed = [folder/'model.bin', folder/'target.npz']
    denied = [folder/'source.npz', folder/'source_labels', folder/'target_labels', folder/'score']
    evidence = restrict(read_files=allowed, write_dirs=[], denied_files=denied)
    if len(evidence['denied']) != len(denied):
        raise RuntimeError('incomplete denial evidence')
    model = unpack(checked_bytes(allowed[0], model_pin), source='unit', seed=0, config=Config())
    graphs = load_domain(allowed[1], sha256=shard_pin)
    print(fingerprint(predict_target(model, graphs)))


class Integration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train = fixture(12, 91)
        cls.labels = np.arange(len(cls.train)) % 2
        cls.test_graphs = fixture(9, 42)
        cls.model, cls.diagnostics = fit_source_with_diagnostics(
            cls.train, cls.labels, source='unit')

    def test_configs_and_controls(self):
        configs = list(source_configs())
        self.assertEqual(len(configs), 160)
        self.assertEqual(len(set(configs)), 160)
        self.assertEqual(configs.count(Config()), 1)
        self.assertRaises(ValueError, Config, feature='gradient', bins='undeclared')
        self.assertRaises(ValueError, Config, feature='random_Q', rank_cap=1)
        self.assertRaises(ValueError, Config, neighbors=15, tau=16)
        self.assertRaises(ValueError, Config, direction_prop_weight=True)
        self.assertRaises(ValueError, Config, ray_scale=0)
        options = [Config(), *(Config(feature=k) for k in CONTROLS),
                   Config(bins='coarse4', tau=0, rank_cap=1, lambda_R=1,
                          fit_prop_weight=0, direction_prop_weight=0),
                   Config(neighbors=5, ray_scale=4)]
        fitted = []
        for model, log in iter_source_fits(self.train, self.labels, options, source='unit'):
            self.assertLessEqual(log['residual']['grad_inf'], log['residual']['grad_tol'])
            self.assertEqual(models.pack(model.base), models.pack(self.model.base))
            fitted.append(unpack(pack(model), source='unit', seed=0, config=model.config))
        self.assertEqual(pack(fitted[0]), pack(self.model))
        outputs = iter_target_predictions(fitted, self.test_graphs)
        for result, model in zip(outputs, fitted, strict=True):
            self.assertTrue(np.isfinite(result['scores']).all())
            self.assertEqual(result['k0'], (result['f'] >= 0.).sum())
            self.assertEqual(fingerprint(result), fingerprint(predict_target(model, self.test_graphs)))

    def test_collision_and_size_transfer(self):
        source = [colored_product(i, 4, bool(i)) for i in range(2)]
        target = [colored_product(2*i+j, length, bool(j)) for i, length in enumerate((6, 8, 12, 16))
                  for j in range(2)]
        for seed in range(5):
            model = fit_source(source, [0, 1], seed)
            self.assertEqual(model.Q.shape, (15, 1))
            for graphs in (source, target):
                result = predict_target(model, graphs, controls=True)
                self.assertEqual(result['diagnostics']['gamma'], 0.)
                np.testing.assert_array_equal(result['f0'], 0.)
                np.testing.assert_array_equal(result['f'], result['g'])
                np.testing.assert_array_equal(result['fixed_count'], np.arange(len(graphs)) % 2)
                np.testing.assert_array_equal(result['rank_g_count_f0'], True)

    def test_rank22_native_equivalence(self):
        base = self.model.base
        self.assertEqual(tuple(base['model_key']), BASE_KEY)
        sketches = {(1, 24, 1.), (4, 12, .5), BASE_KEY[:3]}
        spec = prep.fit(self.train)
        x, edges, enc, _ = ft.encode(self.train, spec, 0, sketches)
        c = edges[BASE_KEY[:3]]
        alpha = ft.alpha(x, c)
        w, b, _ = logreg_solver.fit(np.hstack((x, alpha*c)), self.labels, 4.)
        np.testing.assert_array_equal(w[:x.shape[1]], base['primal_w'])
        self.assertEqual(b, base['primal_b'])
        np.testing.assert_array_equal(alpha*w[x.shape[1]:], base['edge_svec_B'])
        local_B = ft.unpack(base['edge_svec_B'].reshape(9, 528))
        matrices = {(*key, 4.): np.zeros((key[0], 4*key[1], 4*key[1])) for key in sketches}
        matrices[BASE_KEY] = local_B
        x, edges, _, target = ft.encode(self.test_graphs, spec, 0, sketches, enc, matrices)
        c = edges[BASE_KEY[:3]]
        f0 = x @ base['primal_w'] + b + c @ base['edge_svec_B']
        expected = np.empty((1, len(x)))
        diag = dict(spectra=[], geometries=[], diffusion=[None])
        track = (*BASE_KEY, 'ordinary', 0, 10, 2.)
        ids = np.arange(len(x))
        adapt.model_scores(dict(f=f0, c=c, B=local_B), ids, target['t'], {},
                           [(0, track)], expected, diag, BASE_KEY)
        actual = predict_target(self.model, self.test_graphs, controls=True)
        np.testing.assert_array_equal(f0, actual['f0'])
        np.testing.assert_array_equal(expected[0], actual['g0'])
        self.assertEqual(diag['diffusion'][0]['gamma'], actual['diagnostics']['gamma'])
        for key, f, g in [('base_fixed_count', 'f0', 'g0'), ('fixed_count', 'f', 'g'),
                          ('rank_g0_count_f', 'f', 'g0'), ('rank_g_count_f0', 'f0', 'g')]:
            ranking = np.lexsort((ids, -actual[g]))
            cutoff = np.count_nonzero(actual[f] >= 0.)
            np.testing.assert_array_equal(np.flatnonzero(actual[key]), np.sort(ranking[:cutoff]))

    def test_sorting_labels_and_held_out_inputs(self):
        order = np.random.default_rng(1).permutation(len(self.train))
        graphs = [self.train[i] for i in order]
        refit = fit_source(graphs, self.labels[order], source='unit')
        raw = pack(refit)
        self.assertEqual(raw, pack(self.model))
        ordered = predict_target(refit, self.test_graphs)
        shuffled = predict_target(refit, self.test_graphs[::-1])
        for field in ('ids', 'f0', 'f', 'scores', 'fixed_count', 'zero_thresh', 'f_zero'):
            np.testing.assert_array_equal(ordered[field], shuffled[field][::-1])
        self.assertEqual(raw, pack(refit))
        self.assertRaises(ValueError, fit_source, graphs, np.zeros(len(graphs)))
        self.assertRaises(ValueError, fit_source, graphs, self.labels[:-1])
        self.assertRaises(ValueError, fit_source, graphs, self.labels, seed=5)
        self.assertRaises(ValueError, predict_target, refit, [graphs[0], graphs[0]])

    def test_degenerate_zero_rank(self):
        graphs = [Graph(i, 2, np.empty((2, 0), np.int64),
                        node_attributes=np.array([[float(i), 1.], [float(i) + .25, 1.]]))
                  for i in range(6)]
        model = fit_source(graphs, np.arange(6) % 2, kind='continuous_zscore')
        self.assertEqual(model.Q.shape, (15, 0))
        self.assertEqual(model.U_scaled.shape, (0, 4752))
        copy = unpack(pack(model), source='source', seed=0, config=Config())
        for batch in (graphs, graphs[:1]):
            output = predict_target(copy, batch, controls=True)
            np.testing.assert_array_equal(output['f0'], output['f'])
            np.testing.assert_array_equal(output['g0'], output['g'])
            np.testing.assert_array_equal(output['scores'], output['g'])
            if len(batch) == 1:
                np.testing.assert_array_equal(output['f'], output['g'])

    def test_closed_delivery(self):
        raw = pack(self.model)
        expected = dict(source='unit', seed=0, config=Config())
        recovered = unpack(raw, **expected)
        self.assertEqual(pack(recovered), raw)
        self.assertFalse(hasattr(recovered, '__dict__'))
        for key, wrong in [('source', 'other'), ('seed', 1), ('config', Config(rank_cap=1))]:
            self.assertRaises(ValueError, unpack, raw, **{**expected, key: wrong})
        header, body = raw.split(b'\n', 1)
        extra = grid.ascii_json(dict(grid.parse(header), training_cache=[])) + b'\n' + body
        for corrupt in (extra, raw[:-1], raw+b'x', b'{"config":0,'+raw[1:],
                        raw[:-1]+bytes([raw[-1] ^ 1])):
            self.assertRaises(ValueError, unpack, corrupt, **expected)
        self.assertRaises(ValueError, pack, replace(self.model, base=dict(self.model.base, y=[])))
        self.assertRaises(ValueError, pack, replace(self.model, Q=self.model.Q * 2.))
        self.assertRaises(ValueError, pack, replace(self.model, U_scaled=self.model.U_scaled[:, :-1]))
        self.assertRaises(ValueError, pack, replace(self.model, U_scaled=self.model.U_scaled * np.nan))

    def test_restricted_deployment(self):
        env = dict(os.environ, OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', OMP_NUM_THREADS='1',
                   NUMEXPR_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp).resolve()
            raw = pack(self.model)
            (folder/'model.bin').write_bytes(raw)
            model_pin = hashlib.sha256(raw).hexdigest()
            target_pin = write_domain(folder/'target.npz', self.test_graphs, np.arange(len(self.test_graphs)))
            expected = fingerprint(predict_target(self.model, self.test_graphs))
            for sample in (b'before', b'after'):
                for name in ('source.npz', 'source_labels', 'target_labels', 'score'):
                    (folder/name).write_bytes(sample)
                result = subprocess.run([sys.executable, '-B', __file__, '--deploy', str(folder),
                                         model_pin, target_pin], check=True, text=True,
                                        stdout=subprocess.PIPE, env=env)
                self.assertEqual(result.stdout.strip(), expected)


if __name__ == '__main__':
    if sys.argv[1:2] == ['--deploy']:
        confined_predict(Path(sys.argv[2]), sys.argv[3], sys.argv[4])
    else:
        unittest.main()
