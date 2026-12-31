"""Remote synthetic checks for §2.2 and §§3.1–3.5 of the structural design."""
from collections import deque
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.sparse import csr_matrix

EXP = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(EXP.parents[1]), str(EXP)]

from sfgda.graphs import Graph
from src.config import Config
from src.encoding import encode
from src.legacy import ft, prep
from src.roles import (RoleFeatures, conditional_moments, edge_roles, pair_weights)


def graph(n, edges, *, gid=0, labels=None):
    if labels is None:
        labels = np.arange(n) % 3
    return Graph(gid, n, np.array(edges, dtype=np.int64).reshape(-1, 2).T,
                 node_labels=np.array(labels, dtype=np.int64)[:, None])


def adjacency(g):
    edges = prep.canonicalize(g)
    return csr_matrix((np.ones(edges.shape[1]), tuple(edges)), shape=(g.num_nodes, g.num_nodes))


def product_graph(coloring):
    edges = []
    for a in range(4):
        for b in range(4):
            edges.append((4*a+b, 4*a+(b+1) % 4))
            edges.extend((4*a+b, 4*c+b) for c in range(a+1, 4))
    return graph(16, edges, gid=coloring, labels=[1 if (a < 2 if coloring == 0 else b % 2 == 0)
                                                  else -1 for a in range(4) for b in range(4)])


def reference_role(matrix, start, end):
    matrix = matrix.copy()
    matrix[start, end] = matrix[end, start] = 0.
    queue = deque([(start, 0)])
    seen = {start}
    while queue:
        u, distance = queue.popleft()
        if u == end:
            return min(distance - 2, 4)
        for v in np.flatnonzero(matrix[u]):
            if v not in seen:
                seen.add(v)
                queue.append((v, distance+1))
    return 5


def cycle_graph():
    edges = []
    offset = 0
    for length in (3, 4, 5, 6, 7):
        edges.extend((offset+i, offset+(i+1) % length) for i in range(length))
        offset += length
    return graph(offset+2, [*edges, (0, 3), (offset, 3), (0, 0), (0, 3), (3, 0)])


class StructuralRoles(unittest.TestCase):
    def test_shortest_cycles_bridges_and_isolates(self):
        ends, bins = edge_roles(adjacency(cycle_graph()))
        self.assertTrue(np.all(ends[0] < ends[1]))
        np.testing.assert_array_equal(np.bincount(bins), [3, 4, 5, 6, 7, 2])
        # Longer than the default recursion limit; every edge is a bridge.
        _, bins = edge_roles(adjacency(graph(3000, [(i, i+1) for i in range(2999)])))
        np.testing.assert_array_equal(bins, np.full(2999, 5))
        self.assertEqual(edge_roles(adjacency(graph(4, [])))[0].shape, (2, 0))

    def test_independent_bfs_reference(self):
        rng = np.random.default_rng(8)
        for n in range(2, 20):
            dense = np.triu(rng.random((n, n)) < .25, 1)
            matrix = dense | dense.T
            ends, bins = edge_roles(csr_matrix(matrix))
            expected = [reference_role(matrix, a, b) for a, b in zip(*ends)]
            np.testing.assert_array_equal(bins, expected)

    def test_same_topology_collision(self):
        graphs = [product_graph(i) for i in range(2)]
        for g, truth in zip(graphs, (-16/17, 24/17), strict=True):
            ends, bins = edge_roles(adjacency(g))
            counts = np.bincount(bins, minlength=6)
            np.testing.assert_array_equal(counts, [24, 16, 0, 0, 0, 0])
            z = g.node_labels.astype(float)[None]
            values = [conditional_moments(z, ends[:, bins == role])[1].item() for role in (0, 1)]
            J = pair_weights(counts[None], 4.)[0]
            self.assertAlmostEqual(J[0, 0], 12/17)
            self.assertAlmostEqual(J[0, :2] @ values, truth)
            np.testing.assert_array_equal(J[1:], 0.)
            self.assertAlmostEqual(conditional_moments(z, ends)[1].item(), 1/5)
        x, c, _, _, roles = encode(graphs, prep.fit(graphs), 2)
        np.testing.assert_allclose(x[0], x[1], atol=1e-12)
        np.testing.assert_allclose(c[0], c[1], atol=1e-12)
        J, C = roles.variant()
        H = J @ C
        self.assertGreater(np.linalg.norm(H[0]), 1e-6)
        np.testing.assert_allclose(H[1], -1.5*H[0], atol=1e-12)

    def test_conditioning_pooling_and_controls(self):
        rng = np.random.default_rng(2026)
        g = cycle_graph()
        adj = adjacency(g)
        z = rng.normal(size=(9, g.num_nodes, 32))
        roles = RoleFeatures.allocate(1, extra=False)
        roles.record(0, adj, z)
        self.assertEqual(roles.active[0], 26)
        ends, bins = edge_roles(adj)
        global_mean = (z.swapaxes(1, 2) @ np.diff(adj.indptr)) / adj.nnz

        def dense_moment(mask, global_center=False):
            matrix = np.zeros(adj.shape)
            matrix[tuple(ends[:, mask])] = 1.
            matrix += matrix.T
            mu = global_mean if global_center else (z.swapaxes(1, 2) @ matrix.sum(0)) / matrix.sum()
            centered = z - mu[:, None]
            return ft.svec((centered.swapaxes(1, 2) @ matrix @ centered) / matrix.sum()).ravel() / 3.

        for name, groups in [('fine6', ((0,), (1,), (2,), (3,), (4,), (5,))),
                             ('coarse4', ((0, 1), (2, 3), (4,), (5,)))]:
            J, C = roles.variant(bins=name, tau=0)
            for i, group in enumerate(groups):
                np.testing.assert_allclose(C[0, i], dense_moment(np.isin(bins, group)), atol=1e-13)
            np.testing.assert_allclose((J @ C)[0, 0], C[0, 0]-C[0, 1], atol=1e-13)
        J, C = roles.variant('weighted_moments')
        np.testing.assert_allclose(J @ C, roles.moments * (roles.counts / len(bins))[:, :, None])
        _, C = roles.variant('global_center')
        for i in range(6):
            np.testing.assert_allclose(C[0, i], dense_moment(bins == i, True), atol=1e-13)
        j0, c0 = roles.variant('counts_shares')
        j1, c1 = roles.variant('counts_shares_means')
        self.assertEqual(c1.shape, (1, 1, 1740))
        np.testing.assert_array_equal(j0 @ c0, (j1 @ c1)[:, :, :12])
        np.testing.assert_array_equal(c0[0, 0, :6], roles.counts[0])
        self.assertRaises(ValueError, roles.variant, 'extra_global_18_groups')

    def test_fixed_coordinate_permutation_and_missing_pairs(self):
        rng = np.random.default_rng(71)
        g = cycle_graph()
        z = rng.standard_normal((9, g.num_nodes, 32))
        order = rng.permutation(g.num_nodes)
        roles = RoleFeatures.allocate(4, extra=False)
        roles.record(0, adjacency(g), z)
        moved = graph(g.num_nodes, order[g.edge_index].T)
        roles.record(1, adjacency(moved), z[:, np.argsort(order)])
        roles.record(2, adjacency(graph(2, [(0, 1)])), z[:, :2])
        roles.record(3, adjacency(graph(1, [])), z[:, :1])
        J, C = roles.variant(tau=0.)
        np.testing.assert_allclose(C[0], C[1], atol=1e-13)
        np.testing.assert_array_equal(J[2:], 0.)
        np.testing.assert_array_equal(C[3], 0.)
        v = z[:, 0] - z[:, 1]
        expected = ft.svec(-v[:, :, None]*v[:, None, :]/4).ravel()/3
        np.testing.assert_allclose(C[2, 5], expected, atol=1e-13)
        self.assertRaises(ValueError, roles.variant, 'unknown')
        self.assertRaises(ValueError, roles.variant, tau=-1)

    def test_base_parity_and_extra_capacity(self):
        graphs = [cycle_graph(), product_graph(1), graph(1, [], gid=2)]
        spec, seed = prep.fit(graphs), 0
        sketches = {(1, 24, 1.), (4, 12, 1.), (9, 8, 1.)}
        base, edges, source, _ = ft.encode(graphs, spec, seed, sketches)
        matrices = {(*k, 4.): np.zeros((k[0], k[1]*4, k[1]*4)) for k in sketches}
        _, _, _, reference = ft.encode(graphs, spec, seed, sketches, source, matrices)
        x, c, t, enc, roles = encode(graphs[::-1], spec, seed, extra=True)
        np.testing.assert_array_equal(x, base)
        np.testing.assert_array_equal(c, edges[9, 8, 1.])
        np.testing.assert_array_equal(t, reference['t'])
        self.assertEqual(enc, source)
        _, extra, _, _ = ft.encode(graphs, spec, seed, {(27, 8, 1.)})
        J, C = roles.variant('extra_global_18_groups')
        np.testing.assert_allclose((J @ C)[:, 0], extra[27, 8, 1.][:, 4752:] * np.sqrt(3), atol=1e-12)
        for feature in ('gradient', 'random_Q', 'variance_Q', 'full_I15', 'weighted_moments',
                        'counts_shares_means', 'counts_shares', 'global_center', 'extra_global_18_groups'):
            J, C = roles.variant(feature)
            self.assertEqual((J @ C).shape[1:], Config(feature=feature).dimensions())
        target = [graph(5, [(0, 1), (1, 2)], labels=[17, 8, 7, 0, 3])]
        native, edge, _, truth = ft.encode(target, spec, seed, sketches, enc, matrices)
        x, c, t, _, _ = encode(target, spec, seed, enc)
        np.testing.assert_array_equal(x, native)
        np.testing.assert_array_equal(c, edge[9, 8, 1.])
        np.testing.assert_array_equal(t, truth['t'])
        tiled = encode(graphs, spec, seed, enc, extra=True, graph_cap=1, node_cap=4)
        for left, right in zip(tiled[:3], (base, edges[9, 8, 1.], reference['t']), strict=True):
            np.testing.assert_allclose(left, right, atol=1e-12)


if __name__ == '__main__':
    unittest.main(verbosity=2)
