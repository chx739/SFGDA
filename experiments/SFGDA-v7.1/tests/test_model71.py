"""Remote synthetic tests only. No benchmark data or scoring calls."""
from dataclasses import replace
import math
import unittest

import numpy as np
from scipy.special import expit
import torch

from sfgda.graphs import Graph
from src import encoding, propagation, solver
from src.config import BASE_KEY
from src.legacy import adapt, ft, grid, models, prep
from src.package import Model, pack

import v71geometry as geo
import v71heads as heads
import v71model as m


SOURCE = 'synthetic/0'
SEED = 2


def fixture(continuous=False, *, source=SOURCE, seed=SEED):
    """Canonical nontrivial parent with synthetic coefficients and no training provenance."""
    rng = np.random.default_rng(913)

    def graphs(start, n):
        items = []
        for j in range(n):
            size = 6 + (7*j + start) % 13
            edges = [(k, k+1) for k in range(size-1)] + [(0, 2), (2, 5)]
            if j % 3 == 1:
                edges.append((1, size-1))
            e = np.array(edges, np.int64).T
            if continuous:
                attrs = rng.normal(size=(size, 3))
                attrs[:, 1] = 3. + (1e-5 if start else 1e-8)*attrs[:, 1]
                item = Graph(start+j, size, e, node_attributes=attrs)
            else:
                tokens = rng.integers(0, 5, size=(size, 2))
                if start and j % 3 == 0:
                    tokens[0, 0] = 99  # target-only token
                item = Graph(start+j, size, e, node_labels=tokens)
            items.append(item)
        return items

    train, target = graphs(0, 18), graphs(50, 15)
    y = np.array([0, 1, 0, 0, 0, 1, 1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0, 0], dtype=np.int64)
    spec = prep.fit(train, prep.CONTINUOUS if continuous else prep.CATEGORICAL)
    enc = dict(seed=seed, dim=ft.DIM, eps_hop=ft.EPS, tanh_gain=ft.GAIN, bias_scale=ft.BIAS,
               med_ds=[8., 9., 10., 11.], scales=[2., 12., 15., 14.])
    edge = dict(zip(models.SPEC['edge_spec_fields'], (*BASE_KEY, 1.), strict=True))
    base = dict(schema_version=models.SPEC['schema_version'], model_key=BASE_KEY,
                input_spec=spec, encoder_spec=enc, rff_spec=models.RFF, edge_spec=edge,
                primal_w=rng.normal(0., .025, size=4096+2*spec['input_dim']),
                primal_b=.08, edge_svec_B=rng.normal(0., .004, size=4752),
                config=dict(source=source, seed=seed), sha256_manifest=None)
    model = Model(base, heads.MAIN, np.eye(15, 2), rng.normal(0., .01, size=(2, 4752)))
    return train, y, target, pack(model)


def run_fixture(device, data):
    train, y, target, base = data
    aux, fit = m.fit_aux(train, y, base, SOURCE, SEED, device)
    m.validate_aux(aux, base, SOURCE, SEED)
    arrays, diag = m.predict(target, base, aux, SOURCE, SEED, device)
    m.replay(arrays, grid.parse(grid.ascii_json(diag)))
    return aux, fit, arrays, diag


def gpu_smoke(device):
    """Called inside the runner's restricted, initialized synthetic worker."""
    if not device.startswith('cuda:'):
        raise ValueError('GPU smoke requires an explicit CUDA device')
    _, fit, _, diag = run_fixture(device, fixture(continuous=True))
    if (fit['compute']['products']['gram'] != 4
            or diag['compute']['products']['cosine'] != 2 or diag['reused']):
        raise RuntimeError('unexpected work in two-path GPU fixture')
    return dict(source=fit['compute'], target=diag['compute'])


def gpu_capacity(device, n=10284):
    """Opt-in synthetic peak test of the full dense paths, independent of graph loading."""
    if not device.startswith('cuda:') or not 2 <= n <= 10284:
        raise ValueError('expected a CUDA device and a valid probe size')
    rng = np.random.default_rng(351)
    blocks = tuple(rng.standard_normal((n, width)) for width in (4096, 4752, 190))
    sizes = 3. + np.arange(n) % 127
    source = geo.Engine(SOURCE, device)
    z, scales = heads.design(source, blocks, sizes, heads.HEADS[1])
    w, b, _ = heads.ridge(source, z, np.arange(n) % 2)
    del z
    first = source.receipt()
    torch.cuda.empty_cache()
    target = geo.Engine(SOURCE, device)
    embedding = ft.unit(rng.standard_normal((n, 6800)))
    geo.paired_neighbors(target, embedding, np.arange(n, dtype=np.int64))
    row = np.concatenate((w, [b], scales))
    # Exercise all four transfers using synthetic parameters, no candidate scores.
    records = np.tile(row, (4, 1)), np.array([1., 1., .1, .2])
    heads.predict_heads(target, records, blocks, sizes)
    return dict(source=first, target=target.receipt())


class Model71(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = fixture()
        cls.train, cls.labels, cls.target, cls.raw = data
        cls.aux, cls.fit, cls.arrays, cls.diag = run_fixture('cpu', data)
        cls.model = heads.load_base(cls.raw, SOURCE, SEED)
        cls.cpu = geo.Engine(SOURCE, 'cpu')

    def test_roster_and_shared_tracks(self):
        arr = self.arrays
        self.assertEqual(len(m.KEYS), 39)
        self.assertEqual(tuple(arr['keys']), tuple(m.PLAN['keys']))
        self.assertEqual(self.fit['fits'], 5)
        self.assertFalse(self.fit['compute']['cuda'])
        self.assertTrue(self.diag['reused'])
        self.assertEqual(self.diag['compute']['products']['auxiliary'], 4)
        for start in range(0, 18, 3):
            self.assertEqual(len({s.tobytes() for s in arr['scores'][start:start+3]}), 1)
        for group in (('B', 'B_K', 'FLOOR'), ('TIE', 'R', 'R_K'),
                      ('G08', 'P_RK', 'P_BK', 'SOFT', 'AUX', 'SIZE', 'ZERO')):
            self.assertEqual(len({arr['scores'][m.ROW[k]].tobytes() for k in group}), 1)
        for group in (('G08', 'R_K', 'B_K', 'NONE', 'HALF', 'FULL',
                       'NONE_A0', 'NONE_A1', 'NONE_PHI'),
                      ('B', 'TIE', 'P_BK'), ('R', 'FLOOR', 'F', 'P_RK')):
            self.assertEqual(len({self.diag['counts'][k] for k in group}), 1)

    def test_frozen_cpu_encoder_and_operator(self):
        b = self.model.base
        x, c, t, _, roles = encoding.encode(self.target, b['input_spec'], SEED, b['encoder_spec'])
        f0 = x @ b['primal_w'] + b['primal_b'] + c @ b['edge_svec_B']
        J, C = roles.variant()
        f = f0 + solver.correction(J, C, self.model.Q, self.model.U_scaled)
        B = ft.unpack(b['edge_svec_B'].reshape(9, -1))
        op = propagation.build(self.arrays['ids'], t, c, B, f0)
        np.testing.assert_allclose(self.arrays['scores'][m.ROW['B']], op.forward(f),
                                   rtol=1e-8, atol=1e-8)
        for cap in (ft.NODE_CAP, 4):
            (phi, actual_c, d), (base, actual_f, actual_t) = geo.encode(
                self.cpu, self.target, self.model, target=True, node_cap=cap)
            for actual, expected in ((np.hstack((phi, d)), x), (actual_c, c),
                                     (base, f0), (actual_f, f), (actual_t, t)):
                np.testing.assert_allclose(actual, expected, atol=1e-8, rtol=1e-8)

    def test_source_equations_and_scale_rules(self):
        records, size = heads.decode(self.aux, self.model, self.raw)
        blocks, _ = geo.encode(self.cpu, self.train, self.model, target=False)
        n = np.array([g.num_nodes for g in self.train], float)
        y = self.labels
        for row, (a, c) in zip(records, heads.HEADS, strict=True):
            values = (blocks[0]/n[:, None]**a, blocks[1]/n[:, None]**c, blocks[2])
            scales = [max(1e-6, np.sqrt(np.mean(np.square(x).sum(1)))) for x in values]
            np.testing.assert_allclose(row[-3:], scales, rtol=1e-12)
            z = np.hstack([x / s for x, s in zip(values, scales, strict=True)])
            zc = z - z.mean(0)
            dual = np.linalg.solve(zc @ zc.T + .1*np.eye(len(n)), y-y.mean())
            w = zc.T @ dual
            np.testing.assert_allclose(row[:-4], w, atol=1e-10, rtol=1e-9)
            self.assertAlmostEqual(row[-4], y.mean() - z.mean(0) @ w)
        mu, sigma, beta, intercept = size
        self.assertAlmostEqual(mu, np.log(n).mean())
        self.assertAlmostEqual(sigma, max(.25, np.log(n).std()))
        x = np.clip((np.log(n)-mu)/sigma, -4., 4.)
        residual = expit(intercept + beta*x) - y
        self.assertLessEqual(max(abs(residual.mean()), abs((x*residual).mean()+.02*beta)), 1e-7)
        constant, grad, steps = heads.size_fit(self.cpu, np.ones(len(n)), y)
        self.assertEqual(tuple(constant[:3]), (0., .25, 0.))
        self.assertLessEqual(grad, 1e-7)
        self.assertEqual(steps, 0)

    def test_scale_under_disjoint_copy(self):
        g = self.target[0]
        n = g.num_nodes
        duplicate = Graph(g.gid+100, 2*n, np.hstack((g.edge_index, g.edge_index+n)),
                          np.vstack((g.node_labels, g.node_labels)))
        blocks, _ = geo.encode(self.cpu, [g, duplicate], self.model, target=False)
        for exponents in heads.HEADS:
            z, _ = heads.design(self.cpu, blocks, np.array([n, 2*n]), exponents, np.ones(3))
            for block, a in zip(np.split(z.numpy(), [4096, 8848], axis=1),
                                (*exponents, 1.), strict=True):
                np.testing.assert_allclose(block[1], block[0] * 2**(1.-a), atol=1e-11)

    def test_continuous_floor_and_separate_paths(self):
        data = fixture(continuous=True)
        train, _, target, raw = data
        spec = heads.load_base(raw, SOURCE, SEED).base['input_spec']
        self.assertEqual(spec['std'][1], 1e-6)
        for graphs in (train, target):
            clean = geo.robust_graphs(graphs, spec)
            self.assertIsNot(clean, graphs)
            self.assertIs(geo.robust_graphs(clean, spec), clean)
            for a, b in zip(clean, graphs, strict=True):
                np.testing.assert_array_equal(a.node_attributes[:, 1], spec['mean'][1])
                np.testing.assert_array_equal(a.node_attributes[:, ::2], b.node_attributes[:, ::2])
        _, _, arr, diag = run_fixture('cpu', data)
        self.assertFalse(diag['reused'])
        self.assertFalse(np.array_equal(arr['scores'][m.ROW['F']], arr['trace'][0]))

    def test_unseen_tokens_and_no_source_state(self):
        train, y, target, _ = fixture()
        for g in train:
            g.node_labels.fill(-111)
        y.fill(0)
        # Relabel only the unknown token. No new vocabulary may be fitted.
        for g in target:
            g.node_labels[g.node_labels == 99] = 99999
        arr, _ = m.predict(target, self.raw, self.aux, SOURCE, SEED, 'cpu')
        for key in arr:
            np.testing.assert_array_equal(arr[key], self.arrays[key])

    def test_node_permutation_and_ignored_edge_attributes(self):
        def permute(g):
            rev = np.arange(g.num_nodes)[::-1]
            return replace(g, edge_index=rev[g.edge_index], node_labels=g.node_labels[rev],
                           edge_labels=np.full((g.edge_index.shape[1], 1), 21473, np.int64))
        original = geo.encode(self.cpu, self.target, self.model, target=True)
        permuted = geo.encode(self.cpu, [permute(g) for g in self.target], self.model, target=True)
        for group, changed in zip(original, permuted, strict=True):
            for a, b in zip(group, changed, strict=True):
                np.testing.assert_allclose(a, b, atol=1e-8, rtol=1e-8)

    def test_empty_edges_single_graph_and_isolates(self):
        single = Graph(1, 1, np.empty((2, 0), np.int64), np.zeros((1, 2), np.int64))
        arrays, diag = m.predict([single], self.raw, self.aux, SOURCE, SEED, 'cpu')
        m.replay(arrays, diag)
        self.assertEqual(diag['gate_mean'], 0.)
        self.assertEqual(diag['propagation']['B']['rho'], 0.)
        np.testing.assert_array_equal(arrays['scores'][m.ROW['F']], arrays['scores'][m.ROW['R']])
        blocks, _ = geo.encode(self.cpu, [single], self.model, target=False)
        _, scales = heads.design(self.cpu, blocks, np.array([1.]), (.5, .5))
        self.assertEqual(scales[1], 1e-6)

    def test_strict_handoff(self):
        expected, d = heads._format(self.model, self.raw)
        _, body = self.aux.split(b'\n', 1)
        self.assertEqual(len(body), 8 * (4 * (d+4) + 4))
        failures = [self.aux + b'!', self.aux[:-1], self.aux[:-1] + bytes([self.aux[-1] ^ 1]),
                    heads._frame(dict(expected, labels=[]), body),
                    heads._frame(dict(expected, exponents=list(reversed(heads.HEADS))), body),
                    heads._frame(expected, body + b'\x00'*8)]
        for slot, value in ((0, np.nan), (d+1, 0.), (-3, .249), (-1, np.inf)):
            corrupt = np.frombuffer(body, '<f8').copy()
            corrupt[slot] = value
            failures.append(heads._frame(expected, corrupt.tobytes()))
        for raw in failures:
            with self.assertRaises(ValueError):
                m.validate_aux(raw, self.raw, SOURCE, SEED)
        for source, seed in ((SOURCE, 3), ('synthetic/1', SEED)):
            self.assertRaises(ValueError, m.validate_aux, self.aux, self.raw, source, seed)
        other = replace(self.model, U_scaled=self.model.U_scaled+.01)
        self.assertRaises(ValueError, m.validate_aux, self.aux, pack(other), SOURCE, SEED)

    def test_reject_invalid_inputs_and_cpu_production(self):
        args = self.raw, SOURCE, SEED, 'cpu'
        self.assertRaises(ValueError, m.fit_aux, self.train, self.labels*0, *args)
        self.assertRaises(ValueError, m.fit_aux, self.train, self.labels[:-1], *args)
        self.assertRaises(ValueError, m.fit_aux, self.train[::-1], self.labels, *args)
        self.assertRaises(ValueError, geo.Engine, 'real/0', 'cpu')
        for bad in ([], self.target[::-1], [self.target[0]]*2):
            self.assertRaises(ValueError, m.predict, bad, self.raw, self.aux, SOURCE, SEED, 'cpu')

    def test_tampering(self):
        for field, index, value in (('trace', (0, 0), 193.), ('trace', (9, 0), np.nan),
                                    ('keys', 1, 'WRONG'), ('scores', (0, 0), .001),
                                    ('hard', (0, 0), 1-int(self.arrays['hard'][0, 0]))):
            arrays = {k: v.copy() for k, v in self.arrays.items()}
            arrays[field][index] = value
            self.assertRaises(ValueError, m.replay, arrays, self.diag)
        self.assertRaises(ValueError, m.replay, dict(self.arrays, extra=np.zeros(1)), self.diag)
        self.assertRaises(ValueError, m.replay, dict(self.arrays, scores=self.arrays['scores'][:-1]),
                          self.diag)
        for key, value in (('u', -1.), ('moved', -100), ('counts', {})):
            self.assertRaises(ValueError, m.replay, self.arrays, dict(self.diag, **{key: value}))


class Boundaries71(unittest.TestCase):
    def test_counts_limits_rounding_agreement(self):
        self.assertEqual(m._amount(8, 4, .25, .75, 35)[0], 4)
        self.assertEqual(m._amount(8, 4, .4375, .1, 35)[0], 3)
        self.assertEqual(m._amount(8, 4, .5625, .9, 35)[0], 5)
        self.assertEqual(m._amount(8, 4, .5, .9, 35)[0], 4)
        self.assertEqual(m._amount(8, 6, 0., 0., 100)[0], 0)
        self.assertEqual(m._amount(8, 0, 1., 1., 100)[0], 8)
        self.assertTrue(m._amount(8, 4, .51, .52, 35)[1]['round_zero'])
        self.assertEqual(m._amount(180, 0, 1., 1., 35)[0], 63)
        for u, capped in ((.25, False), (.9, True)):
            count, d = m._amount(8, 0, u, 1., 35)
            self.assertEqual(count, 2)
            self.assertTrue(d['at_radius'])
            self.assertEqual(d['saturated'], capped)

    def test_gate_hard_threshold_and_ties(self):
        U = np.array([1., 0., -2., -8., .1, .1])
        V = np.array([2., 1., 2., -8., 0., .3])
        np.testing.assert_allclose(m._gate(U, V), [2/3, 0., 0., 1., 0., .5])
        ids = np.array([30, 10, 20])
        scores = np.array([0., -0., 0.])
        hard, tied = m._decide(ids, scores, 2)
        self.assertTrue(tied)
        np.testing.assert_array_equal(hard, [0, 1, 1])
        for k in (0, 3):
            hard, tied = m._decide(ids, scores, k)
            self.assertFalse(tied)
            self.assertEqual(hard.sum(), k)

    def test_neighborhood_ties_across_blocks_and_near_zero(self):
        e = geo.Engine(SOURCE, 'cpu')
        ids = np.arange(23)[::-1]
        x = np.array([1.] * 13 + [0., .5e-10, 1.5e-10, 2.5e-10, -1., -.2, .9, .2, .4, .3])
        z = np.column_stack((x, np.sqrt(1. - x*x)))
        exact, stable = geo.paired_neighbors(e, z, ids, row_cap=3)
        dots = z @ z.T
        for quantized, (ix, val) in enumerate((exact, stable)):
            for i, row in enumerate(dots):
                scores = np.rint(row/1e-10)*1e-10 if quantized else row
                chosen = sorted((j for j in range(len(row)) if j != i and scores[j] > 0.),
                                key=lambda j: (-scores[j], ids[j]))[:10]
                np.testing.assert_array_equal(ix[i, :len(chosen)], chosen)
                np.testing.assert_allclose(val[i, :len(chosen)], scores[chosen], atol=1e-15)
        # Half-even and fewer than ten positive candidates, including quantized zero.
        z = z[[0, 13, 14, 15, 16, 17]]
        a, b = geo.paired_neighbors(e, z, ids[:len(z)], row_cap=2)
        self.assertEqual(np.count_nonzero(a[1][0]), 3)
        np.testing.assert_array_equal(b[1][0, :3], [2e-10, 2e-10, 0.])
        np.testing.assert_array_equal(b[0][0, :2], [4, 3])
        isolated = geo.paired_neighbors(e, np.eye(4), ids[:4])
        for top in isolated:
            self.assertEqual(adapt.affinity(top, 10).nnz, 0)

    def test_independent_control_values_and_decisions(self):
        # Distinct original and robust cutoffs. Every head has a different soft count.
        ids = np.arange(12)
        f = np.linspace(-2., 1., len(ids))
        paths = dict(B=-f, TIE=.25*f, FLOOR=-.5*f, R=f[::-1])
        p = np.stack([np.linspace(v-.08, v+.08, len(ids)) for v in (.21, .82, .63, .47)])
        h = np.log(p/(1.-p))
        sh = .7*h + .3*h[:, ::-1]
        trace = np.vstack((-f, p, np.full(len(ids), .9), sh))
        scores, hard, diag = m._readouts(ids, f, paths, trace)
        self.assertEqual(diag['counts']['B'], 8)
        self.assertEqual(diag['counts']['R'], 4)
        self.assertEqual(diag['counts']['G08'], 8)
        self.assertEqual(diag['counts']['PHI'], 6)
        self.assertTrue(diag['saturated'])
        self.assertEqual(diag['counts']['AUX'], 10)
        self.assertEqual(diag['counts']['SIZE'], 11)
        self.assertEqual(diag['counts']['SOFT'], math.floor(expit(f).sum()+.5))
        for j, key in enumerate(('NONE_A0', 'NONE', 'NONE_A1', 'NONE_PHI')):
            r = .75*f + .25*h[j]
            np.testing.assert_array_equal(scores[m.ROW[key]], r)
            self.assertEqual(diag['counts'][key], 8)
            if j == 1:
                for weight, name in ((.5, 'HALF'), (1., 'FULL')):
                    expected = (1.-weight)*r + weight*(.75*paths['R']+.25*sh[j])
                    np.testing.assert_allclose(scores[m.ROW[name]], expected, atol=1e-15)
        for i, (j, mix, percent) in enumerate(m.GRID):
            u = paths['R'] - f
            v = sh[j] - h[j]
            gate = np.array([0. if a*b <= 0 else 2.*min(abs(a), abs(b))/(abs(a)+abs(b))
                             for a, b in zip(u, v)])
            expected = (1.-mix)*(f + gate*u) + mix*(h[j] + gate*v)
            np.testing.assert_allclose(scores[i], expected, atol=1e-15)
            median = np.median([4./12, p[j].mean(), .9])
            move = min(math.floor(abs(12*median - 4.) + .5), 12*percent//100)
            self.assertEqual(hard[i].sum(), 4 + int(np.sign(median-4./12))*move)
        for key, i in m.ROW.items():
            order = sorted(ids, key=lambda j: (-scores[i, j], j))
            k = diag['counts'][key]
            np.testing.assert_array_equal(hard[i], np.isin(ids, order[:k]))
