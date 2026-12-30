"""Synthetic witnesses for §§3.5–3.10 and Phase 1 grid invariants."""
from pathlib import Path
import sys
import unittest

EXP = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(EXP.parents[1]), str(EXP)]

import numpy as np
from scipy import sparse

from src import contexts, edge_adapt as adapt, edge_features as ft, grid


class SharedContexts(unittest.TestCase):
    def test_grid(self):
        keys = grid.roster(1)
        self.assertEqual((len(grid.FULL_GRID), len(keys)), (2916, 2984))
        self.assertEqual(tuple(sorted(set(keys))), keys)
        self.assertEqual(grid.DEFAULT, (4, 12, .5, 2., 'shared', 8, 10, 2., 'fixed_k0'))
        self.assertEqual(len(grid.ALIASES), 23)
        self.assertTrue(set(grid.ALIASES.values()).issubset(keys))
        models, tracks, index = grid.layout(keys)
        self.assertEqual((len(models), len(tracks)), (28, 1526))
        self.assertEqual(index.dtype, np.int64)
        self.assertEqual([tracks[i] for i in index], [key[:-1] for key in keys])
        for model in models:
            self.assertIn((*model, 'none', 0, 0, 0., 'zero_thresh'), keys)
            self.assertIn((*model, 'ordinary', 0, 10, 2., 'fixed_k0'), keys)
        for key in grid.FULL_GRID:
            self.assertEqual(key[0] * key[1] ** 2, 576)
            if key[4] == 'shared':
                self.assertIn((*key[:4], 'overlap', *key[5:]), keys)
        self.assertRaises(ValueError, grid.roster, 2)
        self.assertRaises(ValueError, grid.roster, 1, grid.DEFAULT)
        self.assertRaises(ValueError, grid.parse, b'{"a":1,"a":2}')
        self.assertRaises(ValueError, grid.parse, b'{"a":1e999}')

    def test_endpoint_assignment(self):
        points = np.array([[0.], [1.], [2.]])
        centers = contexts.endpoint_centers(points, np.array([1., 1., 2.]), 1)
        np.testing.assert_allclose(centers, [[1.25]])
        centers = contexts.endpoint_centers(np.zeros((4, 3)), np.ones(4), 8)
        self.assertEqual(centers.shape, (1, 3))
        types, weight = contexts.memberships(points, np.array([[0.], [2.], [4.]]))
        np.testing.assert_array_equal(types, [[0, 1], [0, 1], [1, 0]])
        np.testing.assert_allclose(weight, [[1., 0.], [.5, .5], [1., 0.]])
        _, weight = contexts.memberships(points[:1], np.zeros((2, 1)))
        np.testing.assert_array_equal(weight, [[1., 0.]])

    def test_compositions(self):
        # Two types with exact centers and one isolate that cannot move them.
        points = np.array([[0.], [0.], [1.], [1.], [0.], [1.], [20.]])
        endpoints = np.array([[0, 0, 2, 4], [1, 2, 3, 5]])
        graph = np.array([0, 0, 0, 1])
        ctx = contexts.composition(points, endpoints, graph, 3, 2)
        np.testing.assert_allclose(ctx.p, [[1/3, 1/3, 1/3, 0.], [0., 1., 0., 0.], [0., 0., 0., 1.]])
        reverse = contexts.composition(points, endpoints[::-1], graph, 3, 2)
        np.testing.assert_allclose(ctx.p, reverse.p)
        response = np.array([1., 2., 3., -2.])
        edge = np.array([2., -2., 0.])
        x, error = ctx.conditional(response, edge)
        np.testing.assert_allclose(np.sum(ctx.p * x, axis=1), edge)
        self.assertLess(error, 1e-14)
        self.assertRaises(FloatingPointError, ctx.conditional, response, edge + 1.)
        W = sparse.csr_matrix(np.ones((3, 3)) - np.eye(3))
        V, c, _ = contexts.comparisons(W, ctx.p, x, edge, {'shared'})
        self.assertEqual(V[2].nnz, 0)
        self.assertEqual(c['shared'][2], 0.)
        self.assertAlmostEqual(V[0, 1], 1/3)
        empty = contexts.composition(points, endpoints[:, :0], graph[:0], 2, 8)
        np.testing.assert_array_equal(empty.p[:, -1], np.ones(2))
        self.assertEqual(empty.p.shape, (2, 37))
        self.assertEqual(empty.conditional(np.empty(0), np.zeros(2))[1], 0.)

    def test_equal_compositions_and_one_type(self):
        points = np.arange(8.)[:, None]
        endpoints = np.array([[0, 1, 2, 4], [1, 2, 3, 5]])
        ctx = contexts.composition(points, endpoints, np.array([0, 0, 0, 1]), 3, 1)
        W = sparse.csr_matrix(np.ones((3, 3)) - np.eye(3))
        edge = np.array([.3, .7, 0.])
        x, _ = ctx.conditional(np.array([.1, .4, .4, .7]), edge)
        V, c, _ = contexts.comparisons(W, ctx.p, x, edge, {'shared'})
        self.assertEqual(V[0, 1], W[0, 1])
        self.assertEqual(V[2].nnz, 0)  # Empty graphs retain a separate context at K=1.
        np.testing.assert_array_equal(c['shared'], 0.)

    def test_grouped_spectral_bridge(self):
        rng = np.random.default_rng(12)
        B = ft.sym(rng.normal(size=(4, 8, 8)))
        C = ft.sym(rng.normal(size=(5, 4, 8, 8)))
        compressed = ft.svec(C).reshape(5, -1) / np.sqrt(len(B))
        relation, _ = adapt.bridge(compressed, B)
        blocks = []
        for i in range(len(B)):
            w, u = np.linalg.eigh(B[i])
            root = u @ np.diag(np.sqrt(np.abs(w))) @ u.T
            blocks.append(ft.svec(root @ C[:, i] @ root))
        np.testing.assert_allclose(relation, np.hstack(blocks) / 2., atol=1e-12)
        np.testing.assert_allclose(adapt.bridge(compressed, -B)[0], relation, atol=1e-12)

    def test_signed_example_and_controls(self):
        W = sparse.csr_matrix(np.ones((3, 3)) - np.eye(3))
        f = np.array([.1, -.1, -.5])
        p = np.array([[.5, .5], [.8, .2], [.2, .8]])
        x = np.tile([.7, -.7], (3, 1))
        edge = np.sum(p * x, axis=1)
        degree = np.full(3, 2.)
        ray = adapt.rayleigh(W, f, degree)
        self.assertAlmostEqual(ray, 1.5)
        modes = ['shared', 'overlap', 'reverse', 'half', 'edge', 'global']
        V, c, stats = contexts.comparisons(W, p, x, edge, modes, diagnostics=True)
        np.testing.assert_allclose(V.toarray(), [[0., .7, .7], [.7, 0., .4], [.7, .4, 0.]])
        self.assertAlmostEqual(stats['mean_overlap'], .6)
        np.testing.assert_allclose(c['edge'], c['shared'], atol=1e-14)
        np.testing.assert_allclose(c['global'], c['shared'], atol=1e-14)
        np.testing.assert_allclose(c['half'] * 2, c['shared'])
        np.testing.assert_allclose(c['reverse'], -c['shared'])
        values, _, residual = adapt.solve(V, degree, f, np.column_stack([c[m] for m in modes]),
                                          np.full(len(modes), 3.))
        np.testing.assert_allclose(values[:, 0], [-.102, .154, -.551], atol=.001)
        np.testing.assert_allclose(values[:, 1], [-.102, -.137, -.260], atol=.001)
        self.assertLessEqual(np.max(residual), 1e-12)
        for column, winner in enumerate([1, 0]):
            hard, _ = adapt.decision(f, values[:, column], np.arange(3), 'fixed_k0')
            np.testing.assert_array_equal(np.flatnonzero(hard), [winner])
        shifted = np.array([1., -.3, -.7])
        _, other, _ = contexts.comparisons(W, p, x + shifted[:, None], edge + shifted, modes)
        np.testing.assert_allclose(other['shared'], c['shared'], atol=1e-14)
        self.assertRaises(ArithmeticError, adapt.solve, V, degree, f,
                          c['shared'][:, None], np.array([3.]), max_iter=0)

    def test_dense_equivalence(self):
        rng = np.random.default_rng(11)
        for _ in range(100):
            n = 8
            raw = np.triu(rng.uniform(size=(n, n)), 1)
            raw[raw < .45] = 0.
            raw[:, -1] = 0.
            W = raw + raw.T
            degree = W.sum(axis=1)
            f = rng.normal(size=n)
            p = rng.uniform(size=(n, 5))
            p[p < .2] = 0.
            p[:, 0] = .01
            p /= p.sum(axis=1, keepdims=True)
            x = rng.normal(size=p.shape)
            edge = np.sum(x * p, axis=1)
            V, c, _ = contexts.comparisons(sparse.csr_matrix(W), p, x, edge, {'shared'})
            overlap = np.minimum(p[:, None], p[None, :])
            common = overlap.sum(axis=2)
            pi = overlap / common[:, :, None]
            b = edge[:, None] - edge[None, :] - np.sum(pi * (x[:, None] - x[None, :]), axis=2)
            weights = W * common
            correction = np.sum(weights * b, axis=1)
            np.testing.assert_allclose(V.toarray(), weights, atol=1e-13)
            np.testing.assert_allclose(c['shared'], correction, atol=1e-13)
            gamma = np.array([0., .25, 1., 3.])
            rhs = np.tile(c['shared'][:, None], (1, len(gamma)))
            g, _, residual = adapt.solve(V, degree, f, rhs, gamma)
            self.assertLessEqual(np.max(residual), 1e-12)
            for j, strength in enumerate(gamma):
                fidelity = np.diag(np.where(degree > 0., degree, 1.))
                system = fidelity + strength * (np.diag(weights.sum(axis=1)) - weights)
                expected = np.linalg.solve(system, fidelity @ f + strength * correction)
                np.testing.assert_allclose(g[:, j], expected, rtol=0, atol=2e-11)
                self.assertAlmostEqual(degree @ (g[:, j] - f), 0., places=9)
                self.assertEqual(g[-1, j], f[-1])

    def test_cutoff_and_neighbor_ties(self):
        ids = np.arange(30)[::-1]
        top = adapt.neighbors(np.ones((30, 1)), ids, row_cap=3)
        np.testing.assert_array_equal(ids[top[0][-1]], np.arange(1, 17))
        W = adapt.affinity(top, 10)
        self.assertEqual((W - W.T).nnz, 0)
        self.assertEqual(adapt.rayleigh(W, np.ones(30), np.asarray(W.sum(axis=1)).ravel()), 0.)
        f = np.where(ids < 5, 1., -1.)
        hard, tied = adapt.decision(f, np.zeros(30), ids, 'fixed_k0')
        np.testing.assert_array_equal(hard, ids < 5)
        self.assertTrue(tied)
        for sign in [-1., 1.]:
            hard, tied = adapt.decision(np.full(30, sign), np.zeros(30), ids, 'fixed_k0')
            np.testing.assert_array_equal(hard, sign > 0.)
            self.assertFalse(tied)


if __name__ == '__main__':
    unittest.main(verbosity=2)
