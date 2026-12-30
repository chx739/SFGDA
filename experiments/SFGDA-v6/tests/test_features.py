"""Synthetic invariants for the source model, delivery and local decomposition."""
from copy import deepcopy
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest

EXP = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(EXP.parents[1]), str(EXP)]

import numpy as np
from scipy.sparse import csr_matrix
from sfgda.graphs import Graph
from src import edge_features as ft, grid, models, preprocessing as prep, logreg_solver


def fixture(n=8):
    edge = np.array([[0, 1, 1, 0, 2, 2], [1, 2, 0, 0, 0, 3]])
    return [Graph(i, 5, edge, np.array([[i % 2], [1], [2], [i % 3], [1]])) for i in range(n)]


def reference_features(graph, spec, enc):
    """Dense per-graph V5 mod_deg, independently evaluating the hop and edge sums."""
    x, edges = prep.encode(graph, spec)
    adj = np.zeros((len(x), len(x)))
    adj[tuple(edges)] = 1.
    degree = adj.sum(axis=1)
    mass = degree.sum()
    sketches, blocks = [], []
    for hop, (weight, bias) in enumerate(ft.encoder_draws(enc['seed'], x.shape[1])):
        y = x @ weight if hop == 0 else ((1+ft.EPS)*state+adj @ state) @ weight
        state = np.tanh(ft.GAIN*y/enc['scales'][hop]+bias)
        draws = ft.rff_draws(enc['seed'], hop, ft.BANDS, enc['med_ds'][hop])
        rff = np.hstack([np.cos(state @ omega+phase) for omega, phase in draws])*np.sqrt(2/1024)
        blocks.append(rff.sum(axis=0))
        sketches.append(rff @ ft.rademacher(enc['seed'], hop))
    z = np.hstack(sketches)/(2*np.sqrt(24))
    c = z.T @ (adj-np.outer(degree, degree)/mass) @ z
    c *= np.count_nonzero(degree)/(2*mass)
    neighborhood = (x+adj @ x)/(1+degree[:, None])
    return np.concatenate([*blocks, x.mean(0), neighborhood.mean(0)]), ft.svec(c)


class Features(unittest.TestCase):
    def test_v5_streams_and_group_independence(self):
        bits = ((ft.rademacher(0, 0)+1)/2).astype(np.int64)
        self.assertEqual(hashlib.sha256(bits.tobytes()).hexdigest(),
                         '85af6d3f53420cccc4e932265aab333bcbb7323367452e73bb8267871ab31d8e')
        pairs = [(1, 24), (4, 12), (9, 8)]
        projections, offsets = ft.projections(1, pairs)
        for hop, signs in enumerate(projections):
            for groups, p in pairs:
                for group in range(groups):
                    start = offsets[group]
                    np.testing.assert_equal(signs[:, start:start+p], ft.rademacher(1, hop, group)[:, :p])
        self.assertFalse(np.array_equal(ft.rademacher(0, 0, 0), ft.rademacher(0, 0, 1)))
        self.assertFalse(np.array_equal(ft.endpoint_draws(1, 0), ft.endpoint_draws(1, 1)))

    def test_v5_compatible_joint_fit(self):
        graphs = fixture()
        y = np.arange(len(graphs)) % 2
        spec = prep.fit(graphs)
        anchor = (1, 24, 1.)
        x, edges, enc, _ = ft.encode(graphs, spec, 0, [anchor, grid.MAIN[:3], (9, 8, 0.)])
        reference = [reference_features(graph, spec, enc) for graph in graphs]
        x_ref = np.stack([a for a, _ in reference])
        c_ref = np.stack([b for _, b in reference])
        np.testing.assert_allclose(x, x_ref, atol=1e-11)
        np.testing.assert_allclose(edges[anchor], c_ref, atol=1e-11)
        self.assertEqual(edges[grid.MAIN[:3]].shape, (len(graphs), 4704))
        self.assertEqual(edges[anchor].shape, (len(graphs), 4656))
        alpha = np.sqrt((1+np.var(x_ref[:, :4096], axis=0).sum()/4)/(1+np.var(c_ref, axis=0).sum()))
        w, b, _ = logreg_solver.fit(np.hstack([x_ref, alpha*c_ref]), y, 2.)
        other = next(key for key in grid.ALL_KEYS if key[:4] == (*anchor, 2.))
        packages = self.deliver(graphs, y, (grid.DEFAULT, other))
        pkg = packages[other[:4]]
        np.testing.assert_allclose(pkg['primal_w'], w[:x.shape[1]], atol=1e-9)
        np.testing.assert_allclose(pkg['edge_svec_B'], alpha*w[x.shape[1]:], atol=1e-9)
        self.assertAlmostEqual(pkg['primal_b'], b, places=9)

    def test_local_response_and_self_adjointness(self):
        rng = np.random.default_rng(4)
        adj = np.zeros((5, 5))
        adj[0, 1:4] = adj[1:4, 0] = 1
        ends = np.array(np.nonzero(np.triu(adj)))
        d = adj.sum(1)
        for groups, p in [(1, 24), (4, 12), (9, 8)]:
            z = rng.normal(size=(groups, 5, 4*p))
            c, centered = ft.interaction(csr_matrix(adj), z, d)
            truth = z.swapaxes(1, 2) @ (adj-np.outer(d, d)/6) @ z/3
            np.testing.assert_allclose(c, truth, atol=1e-13)
            b = ft.sym(rng.normal(size=c.shape))
            for delta in (0., .5, 1.):
                mask = ft.correction(p, delta)
                self.assertEqual(mask[0, p], 1.)
                self.assertEqual(mask[0, 0], delta)
                self.assertAlmostEqual((p-1)*mask[0, 1]**2+delta**2, p)
                expected = np.sum(ft.svec(c*mask)*ft.svec(b))/np.sqrt(groups)
                x = ft.responses(centered, (b*mask)[None], ends, 4)
                self.assertAlmostEqual(x.mean(), expected, places=11)
                np.testing.assert_allclose(x, ft.responses(centered, (b*mask)[None], ends[::-1], 4),
                                           atol=1e-11)

    def deliver(self, graphs, y, keys, kind=prep.CATEGORICAL):
        main, other, logs = models.train(graphs, y, 0, kind, keys, 'fixture')
        self.assertEqual([log['key'] for log in logs], grid.layout(keys)[0])
        self.assertTrue(all(log['grad_inf'] <= 1e-10 for log in logs))
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder/'model.bin').write_bytes(main)
            (folder/'controls.bin').write_bytes(other)
            pins = [hashlib.sha256(blob).hexdigest() for blob in (main, other)]
            packages = models.load_models(folder, pins, keys, 'fixture', 0)
            self.assertRaises(ValueError, models.load_models, folder, pins, keys, 'fixture', 1)
            return packages

    def test_source_delivery_and_unseen_inputs(self):
        source = fixture()
        y = np.arange(len(source)) % 2
        keys = (grid.DEFAULT,)
        packages = self.deliver(source, y, keys)
        main = packages[grid.MAIN]
        self.assertEqual(main['input_spec']['vocab_tokens'], [[0, 1, 2]])
        target = fixture(3)
        target[0].node_labels[0, 0] = 99
        rows, _ = prep.encode(target[0], main['input_spec'])
        self.assertEqual(rows[0, 3], 1.)
        first = models.target_inputs(packages, target)
        source[0].node_labels[:] = 877
        y[:] = 0
        second = models.target_inputs(packages, target[::-1])
        np.testing.assert_array_equal(first['ids'], second['ids'])
        np.testing.assert_array_equal(first['descriptors'], second['descriptors'])
        self.assertEqual(first['descriptors'].shape, (15, 32))
        np.testing.assert_allclose(np.linalg.norm(first['descriptors'], axis=1), 1.)
        self.assertEqual(first['endpoints'].shape, (2, 12))
        self.assertTrue(np.all(first['endpoints'][0] < first['endpoints'][1]))
        for field in ('f', 'E', 'x', 'B', 'c'):
            np.testing.assert_array_equal(first['model_data'][grid.MAIN][field],
                                          second['model_data'][grid.MAIN][field])
        data = first['model_data'][grid.MAIN]
        np.testing.assert_allclose(data['x'].reshape(3, 4).mean(1), data['E'], atol=1e-12)

    def test_empty_edges_continuous(self):
        no_edges = np.empty((2, 0), dtype=np.int64)
        graphs = [Graph(i, 2, no_edges, node_attributes=np.array([[i, 1.], [i+1, 1.]]))
                  for i in range(4)]
        packages = self.deliver(graphs, np.arange(4) % 2, (grid.DEFAULT,), prep.CONTINUOUS)
        ctx = models.target_inputs(packages, [graphs[0]])
        self.assertEqual(ctx['endpoints'].shape, (2, 0))
        self.assertEqual(ctx['model_data'][grid.MAIN]['E'][0], 0.)
        self.assertEqual(packages[grid.MAIN]['input_spec']['std'][1], 1e-6)

    def test_closed_package(self):
        graphs = fixture()
        y = np.arange(len(graphs)) % 2
        main, _, _ = models.train(graphs, y, 0, prep.CATEGORICAL, (grid.DEFAULT,), 'fixture')
        pkg = models.unpack(main)
        self.assertEqual(models.pack(pkg), main)
        for field in ('edge_spec', 'encoder_spec', 'config', 'input_spec', 'rff_spec', None):
            altered = deepcopy(pkg)
            (altered[field] if field else altered)['extra'] = 1
            self.assertRaises(ValueError, models.pack, altered)
        for corrupt in (main+b'0', main[:-8], main+b'0'*8, b'{"config":0,'+main[1:],
                        main[:-1]+bytes([main[-1]^1])):
            self.assertRaises(ValueError, models.unpack, corrupt)
        self.assertRaises(ValueError, models.train, graphs[::-1], y, 0,
                          prep.CATEGORICAL, (grid.DEFAULT,), 'fixture')

    def test_permutation_and_tiling(self):
        graphs = fixture()
        spec = prep.fit(graphs)
        sketches = {grid.MAIN[:3], (9, 8, 0.)}
        x, c, enc, _ = ft.encode(graphs, spec, 1, sketches)
        order = np.array([4, 1, 0, 2, 3])
        moved = [Graph(g.gid, 5, order[g.edge_index], g.node_labels[np.argsort(order)]) for g in graphs]
        weights = {(*k, 2.): np.zeros((k[0], 4*k[1], 4*k[1])) for k in sketches}
        y, other, _, _ = ft.encode(moved, spec, 1, sketches, enc, weights, graph_cap=1, node_cap=3)
        np.testing.assert_allclose(y, x, atol=1e-11)
        for key in sketches:
            np.testing.assert_allclose(other[key], c[key], atol=1e-11)


if __name__ == '__main__':
    unittest.main()
