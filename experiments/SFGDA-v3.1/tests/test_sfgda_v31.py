"""R2 verification. Only in-memory graphs and freshly created temporary files."""
from copy import deepcopy
from fractions import Fraction as Q
import io
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import tracemalloc
from types import SimpleNamespace
import unittest
from unittest.mock import patch

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP/'scripts'))
import common as c
import freeze_and_score as scoring
import run_experiment as runner
from prepare_shards import overlap
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse
from sfgda._arrays import write_npz
from sfgda.domain import write_domain
from sfgda.graphs import Graph
from src import decisions as dec, diagnostics as diag, features as ft, logreg_solver as lr
from src import preprocessing as prep, specrff_adapt as ad


def graph(i, n, *, attr=None):
    edges = np.array([np.arange(n-1), np.arange(1, n)], np.int64)
    return Graph(i, n, edges, node_labels=(np.arange(n)[:, None]+i) % 3 if attr is None else None,
                 node_attributes=attr)


def toy():
    return [graph(i, n) for i, n in enumerate((1, 3, 5, 9))]


def trained(model, seed=2):
    gs = toy()
    spec = prep.fit(gs)
    X, enc = ft.source_features(gs, spec, model, seed)
    w, b, _ = lr.fit(X, [0, 1, 0, 1])
    return ad.package(model, seed, spec, enc, w, b)


class Preprocessing(unittest.TestCase):
    def test_bidirection_degree_oov_and_edge_attributes(self):
        g = Graph(0, 3, np.array([[0, 2, 0, 2, 1], [2, 0, 2, 2, 2]]),
                  node_labels=np.array([[7], [5], [9]]), edge_labels=np.full((5, 1), 99),
                  edge_attributes=np.zeros((5, 2)))
        spec = prep.fit([g])
        self.assertEqual(spec, dict(kind='categorical_vocab', input_dim=6,
                         degree_features_dim=2, num_columns=1, vocab_tokens=[[5, 7, 9]]))
        x, edges = prep.encode(g, spec)
        self.assertEqual(x.dtype, np.float64)
        assert_array_equal(edges, [[0, 1, 2, 2], [2, 2, 0, 1]])
        assert_array_equal(x[:, :4], np.eye(4)[[1, 0, 2]])
        assert_array_equal(x[:, -2], np.log1p([1., 1., 2.]))
        assert_array_equal(x[:, -1], [.5, .5, 2/3])
        g.edge_attributes[:] = -777.
        assert_array_equal(prep.encode(g, spec)[0], x)
        assert_array_equal(prep.encode(graph(1, 1), spec)[0], [[0, 0, 0, 1, 0, 0]])

    def test_multicolumn_and_population_zscore(self):
        x = np.array([[7, 1], [5, -4]], dtype=np.int64)
        spec = prep.fit([graph(0, 2, attr=x)])
        self.assertEqual(spec['vocab_tokens'], [[5, 7], [-4, 1]])
        y = graph(1, 1, attr=np.array([[8, -4]]))
        assert_array_equal(prep.encode(y, spec)[0][0, :-2], [0, 0, 1, 1, 0, 0])
        rows = np.array([[1., 0.], [1., 1.], [1., 8.]])
        gs = [graph(0, 2, attr=rows[:2]), graph(1, 1, attr=rows[2:])]
        stats = prep.fit(gs, prep.CONTINUOUS)
        self.assertEqual(stats['raw_dim'], 2)
        assert_array_equal(stats['mean'], rows.mean(0))
        assert_allclose(stats['std'], np.maximum(rows.std(0, ddof=0), 1e-6))
        z = prep.encode(gs[1], stats)[0]
        self.assertEqual(z.dtype, np.float64)
        self.assertEqual(z[0, 0], 0.)
        self.assertAlmostEqual(z[0, 1], 5/rows.std(0)[1])

    def test_renaming_and_polarity(self):
        reg = c.PLAN['dataset_registrations']['phase1_dev'][0]
        for name, codes in [('Alias', [27, -9]), ('Other', [0, 1])]:
            mapping = prep.class_codes(dict(reg, dataset=name, classes=codes))
            labels = [mapping.index(codes[i]) for i in (0, 1, 0, 1)]
            self.assertEqual(labels, [0, 1, 0, 1])
        official = c.PLAN['dataset_registrations']['phase2_confirm_sealed'][0]
        self.assertEqual(prep.class_codes(official, [8, -4]), [-4, 8])
        for invalid in (None, [1, 1], [False, 1]):
            with self.assertRaises(ValueError):
                prep.class_codes(official, invalid)
        y = np.array([0, 1, 1, 0])
        X = ft.linear_features(toy(), prep.fit(toy()))
        w, b, _ = lr.fit(X, y)
        v, d, _ = lr.fit(X, 1-y)
        assert_allclose(w, -v, atol=1e-14)
        self.assertAlmostEqual(b, -d)

    def test_invalid_domains_fields_and_nonfinite(self):
        g = graph(1, 1)
        for gs in ([], [g, g], [g, graph(2, 1, attr=np.ones((1, 1), np.int64))]):
            with self.assertRaises(ValueError):
                prep.fit(gs)
        with self.assertRaises(ValueError):
            Graph(0, 0, np.empty((2, 0), np.int64))
        with self.assertRaises(ValueError):
            prep.fit([g], prep.CONTINUOUS)
        with self.assertRaises(ValueError):
            prep.encode(graph(2, 1, attr=np.ones((1, 2), np.int64)), prep.fit([g]))
        h = graph(1, 1, attr=np.ones((1, 2)))
        h.node_attributes[0, 0] = np.nan
        with self.assertRaises(ValueError):
            prep.fit([h], prep.CONTINUOUS)
        with self.assertRaises(ValueError):
            prep.fit([graph(0, 1, attr=np.array([[2**63]], np.uint64))])


def dense_reference(gs, spec, seed, model):
    """Tiny independent dense graph computation, for comparison only."""
    xs, adj = [], []
    for g in gs:
        x, edges = prep.encode(g, spec)
        A = np.zeros((len(x), len(x)))
        A[tuple(edges)] = 1.
        xs.append(x)
        adj.append(A)
    direct = np.vstack([np.r_[x.mean(0), ((x+A@x)/(1+A.sum(1)[:, None])).mean(0)]
                        for x, A in zip(xs, adj)])
    blocks, scales, distances = [], [], []
    for k, (w, bias) in enumerate(ft.encoder_draws(seed, spec['input_dim'])):
        projected = [((1+ft.EPS)*x+A@x if k else x) @ w for x, A in zip(xs, adj)]
        scale = max(np.sqrt(np.mean(np.vstack(projected)**2)), 1e-6)
        scales.append(scale)
        xs = [np.tanh(1.5*z/scale+bias) for z in projected]
        stacked = np.vstack(xs)
        sq = [np.sum((b-a)**2) for j, a in enumerate(stacked) for b in stacked[j+1:]]
        med = math.sqrt(np.median([v for v in sq if v > 1e-8]))
        distances.append(med)
        draws = ft.rff_draws(seed, k, ft.BANDS[model], med)
        blocks.append(np.vstack([np.hstack([np.cos(x@omega+phi) for omega, phi in draws]).sum(0)
                                 for x in xs])*math.sqrt(2/1024))
    if model == ft.MAIN:
        blocks.append(direct)
    return np.hstack(blocks), scales, distances


class FeatureTests(unittest.TestCase):
    def test_golden_streams_and_reset(self):
        for _ in range(2):
            for draws, expected in [
                (ft.encoder_draws(3, 6), 'a2a45723e7af8e4e486ffe8d10a07448663a49774cddf2dba5ae0cf4dfd28388'),
                (ft.rff_draws(3, 2, ft.BANDS[ft.MAIN], 1.25),
                 '3c927d6ae74af73d3b53e0636461b35730cb465c7dd9675ee7790dc26c84af07'),
                (ft.rff_draws(3, 2, ft.TARGET, 1.25, target=True),
                 '31c06e2b06a1c058030a7794dfba68bfe411901f9cf987d3c8346300b6f5d9db')]:
                self.assertEqual(c.digest(b''.join(a.tobytes() for pair in draws for a in pair)), expected)
            ft.encoder_draws(4, 782)

    def test_strided_global_indices_and_midpoint(self):
        for n in (1, 511, 512, 513, 10282, 1000000):
            expected = list(range(n)) if n <= 512 else [i*(n-1)//511 for i in range(512)]
            assert_array_equal(ft.sample_indices(n), expected)
        self.assertEqual(ft.median_distance(np.array([[0], [0], [1], [4], [4]])), math.sqrt(12.5))
        for rows in ([[2.]], [[0.], [1e-5]], [[1.], [1.]]):
            self.assertEqual(ft.median_distance(rows), 1.0)
        gs = [graph(0, 200), graph(1, 509)]
        parts, sizes, _ = ft._domain(gs, prep.fit(gs), 1, 64, first_weight=ft.encoder_draws(1, 6)[0][0])
        order = np.arange(sizes.sum(), dtype=np.float64)
        stacked = np.tile(order[:, None], (1, 128))
        for part, block in zip(parts, np.split(stacked, [200])):
            part.tiles = [block[sl] for sl in part.slices()]
        idx = ft.sample_indices(len(order))
        assert_array_equal(ft._sample(parts, idx), stacked[idx])

    def test_tiled_giant_graph_and_global_rms(self):
        gs = toy()
        spec = prep.fit(gs)
        for model in (ft.MAIN, ft.NARROW):
            ref, scales, distances = dense_reference(gs, spec, 2, model)
            for gc, nc in ((2048, 32768), (1, 3), (2, 5)):
                phi, enc = ft.source_features(gs[::-1], spec, model, 2, graph_cap=gc, node_cap=nc)
                assert_allclose(phi, ref, atol=1e-12, rtol=1e-12)
                assert_allclose(enc['scales'], scales, atol=1e-13)
                assert_allclose(enc['med_ds'], distances, atol=1e-13)
        w = ft.encoder_draws(2, spec['input_dim'])[0][0]
        wrong = np.mean([np.sqrt(np.mean((prep.encode(g, spec)[0]@w)**2)) for g in gs])
        self.assertGreater(abs(scales[0]-wrong), 1e-3)

    def test_label_free_identical_scales_and_target_geometry(self):
        gs = toy()
        spec = prep.fit(gs)
        encs = []
        for model in ft.MODELS:
            phi, enc = ft.source_features(gs, spec, model, 2)
            test, embeddings = ft.target_features(gs, spec, model, enc, ['rff_plus_lin','rff_only'])
            assert_array_equal(phi, test)
            encs.append(enc['scales'])
            if model == ft.MAIN:
                ref = embeddings
            for name, width in [('rff_only', 4096), ('rff_plus_lin', 4096+2*spec['input_dim'])]:
                self.assertEqual(embeddings[name].shape, (len(gs), width))
                assert_array_equal(embeddings[name], ref[name])
                assert_allclose(np.linalg.norm(embeddings[name], axis=1), 1.)
        self.assertEqual(encs[0], encs[1])
        self.assertEqual(encs[1], encs[2])
        self.assertNotIn('med_ds', enc)

    def test_continuous_780_and_true_giant_graph(self):
        rng = np.random.default_rng(13)
        graphs = [graph(i, 2, attr=rng.normal(size=(2, 780))) for i in range(4)]
        spec = prep.fit(graphs, prep.CONTINUOUS)
        phi, enc = ft.source_features(graphs, spec, ft.MAIN, 3, node_cap=3)
        self.assertEqual(phi.shape, (4, 5660))
        self.assertEqual(phi.dtype, np.float64)
        w, b, _ = lr.fit(phi, np.arange(4) % 2)
        ad.validate_package(ad.package(ft.MAIN, 3, spec, enc, w, b))
        giant = [graph(0, ft.NODE_CAP+1)]
        spec = prep.fit(giant)
        a = ft.linear_features(giant, spec)
        b = ft.linear_features(giant, spec, node_cap=8192)
        assert_allclose(a, b, atol=1e-12, rtol=1e-12)

    def test_unit_and_two_pass_centering(self):
        assert_array_equal(ft.unit([[0., 0.], [0., 1e-12], [0., 1.1e-12]]), [[0,0],[0,0],[0,1]])
        m = np.array([[1., 3.], [7., -3.], [4., 0.]])
        assert_array_equal(ft.center(m), ft.center(m+[2**34, -2**34]))
        assert_array_equal(ft.center(m).mean(0), np.zeros(2))
        assert_array_equal(ft.center(np.full((29, 2), 0.1)), np.zeros((29, 2)))


class Solver(unittest.TestCase):
    @staticmethod
    def correlated_design(n, p, scale, seed):
        """Sum-like rows share a size-scaled direction plus weak independent noise."""
        rng = np.random.default_rng(seed)
        base = rng.standard_normal((1, p))
        sizes = rng.uniform(.5, 1.5, (n, 1))
        X = scale*sizes*base + .06*rng.standard_normal((n, p))
        return X, rng.integers(2, size=n)

    def test_wide_cancellation_near_convergence(self):
        X, y = self.correlated_design(384, 1024, 1.15, 8)
        refine = lr._refine
        failures = []

        def original_step(B, a, gw, gb, dw, db, solve):
            # Replay the original t-formula without changing any Newton or Armijo checks.
            if gw @ dw + gb*db <= 0:
                before = lr.block_residual(B, a, dw, db, gw, gb)[2]
                cw, cb = refine(B, a, gw, gb, dw, db, solve)
                after = lr.block_residual(B, a, cw, cb, gw, gb)[2]
                self.assertGreater(gw @ cw + gb*cb, 0.)
                self.assertLess(after, 1e-20)
                self.assertTrue(lr.TOL < max(abs(gb), np.max(abs(gw))) < 1e-8)
                failures.append(before)
            return dw, db

        with patch.object(lr, '_refine', original_step), self.assertRaisesRegex(
                ArithmeticError, 'invalid Newton direction'):
            lr.fit(X, y)
        self.assertEqual(len(failures), 1)
        self.assertTrue(1e-10 < failures[0] < 1e-8)
        for scale, seed in ((1.15, 8), (8., 0)):
            X, y = self.correlated_design(384, 1024, scale, seed)
            with patch.object(lr, 'cholesky', wraps=lr.cholesky) as chol:
                w, b, info = lr.fit(X, y)
            self.assertEqual(chol.call_count, info['updates'])
            self.assertEqual(info['branch'], 'woodbury')
            self.assertTrue(9. < np.linalg.norm(w) < 11.)
            self.assertLessEqual(info['grad_inf'], 1e-10)
            self.assertLess(info['max_block_residual'], 1e-10)
            if scale == 8.:
                M = chol.call_args.args[0]
                self.assertEqual(M.shape, (384, 384))
                self.assertTrue(1e6 < np.linalg.cond(M) < 1e7)

    def test_tall_primal_refinement(self):
        X, y = self.correlated_design(384, 48, 20., 3)
        refine = lr._refine
        residuals = []

        def compare(B, a, gw, gb, dw, db, solve):
            before = lr.block_residual(B, a, dw, db, gw, gb)[2]
            cw, cb = refine(B, a, gw, gb, dw, db, solve)
            after = lr.block_residual(B, a, cw, cb, gw, gb)[2]
            self.assertLessEqual(after, before)
            residuals.append((before, after))
            return cw, cb

        with patch.object(lr, '_refine', compare), patch.object(lr, 'cholesky', wraps=lr.cholesky) as chol:
            _, _, info = lr.fit(X, y)
        self.assertEqual(info['branch'], 'primal')
        self.assertEqual(chol.call_count, info['updates'])
        self.assertGreater(np.linalg.cond(chol.call_args_list[0].args[0]), 1e6)
        self.assertEqual(len(residuals), info['updates'])
        self.assertLess(residuals[0][1], residuals[0][0])
        self.assertLessEqual(info['grad_inf'], 1e-10)

    def test_refinement_safeguards_and_two_correction_limit(self):
        # H_mod is the identity. Refuse ties, increases and nonfinite candidates.
        system = (np.zeros((1, 1)), np.ones(1), np.ones(1), 1.)
        for value in (0., 3., np.inf, np.nan):
            calls = []

            def bad_step(rw, rb):
                calls.append(rb)
                return np.array([value]), value

            dw, db = lr._refine(*system, np.zeros(1), 0., bad_step)
            self.assertEqual(calls, [1.])
            assert_array_equal(dw, [0.])
            self.assertEqual(db, 0.)
        dw, db = lr._refine(*system, np.zeros(1), 0., lambda rw, rb: (rw/2, rb/2))
        assert_array_equal(dw, [.75])
        self.assertEqual(db, .75)
        lr._refine(*system, np.ones(1), 1., lambda *_: self.fail('zero residual'))

    def test_t_formula_primal_equivalence(self):
        for n, p in ((20, 5), (9, 9), (7, 13)):
            rng = np.random.default_rng(n)
            X, w = rng.normal(size=(n, p)), rng.normal(size=p)*.2
            signs = 1.-2*(np.arange(n) % 2)
            _, r, a, gw, gb = lr.gradient(X, signs, w, .3)
            B = X*a[:, None]
            primal, pb = lr.primal(B, a, gw, gb)
            dual, db = lr.woodbury(B, a, r, w, gw, gb)
            assert_allclose(np.r_[dual, db], np.r_[primal, pb], rtol=0., atol=1e-13)

    def test_r1_stress_cases(self):
        for seed, n, p, scale in ((3, 15, 31, 1e5), (14, 15, 31, 1.), (8, 32, 9, 1e4)):
            g = np.random.default_rng(seed)
            X, y = g.standard_normal((n, p))*scale, g.integers(2, size=n)
            w, b, receipt = lr.fit(X, y)
            self.assertEqual(receipt['branch'], 'woodbury' if p > n else 'primal')
            self.assertLessEqual(receipt['grad_inf'], 1e-10)
            self.assertLessEqual(receipt['max_block_residual'], 1e-6)
            self.assertLessEqual(receipt['updates'], 100)
            signs = 1.-2*y
            r = signs*np.exp(-np.logaddexp(0., -signs*(X @ w+b)))
            self.assertLessEqual(max(abs(r.sum()), np.max(np.abs(X.T @ r+w))), 1e-10)

    def test_minorities_and_unfloored_tail(self):
        X = np.arange(12.).reshape(6, 2)
        with self.assertRaises(ValueError):
            lr.fit(X, np.ones(6))
        self.assertLessEqual(lr.fit(X, [0]*5+[1])[2]['grad_inf'], 1e-10)
        _, r, a, _, _ = lr.gradient(np.array([[1.]]), np.array([-1.]), np.array([60.]), 0.)
        self.assertLess(r[0], 0)
        self.assertAlmostEqual(a[0], 1e-7)
        self.assertEqual(lr.neumaier([1e19, 1., -1e19]), 1.)

    def test_fail_closed_and_post_update_check(self):
        X = np.array([[0.], [1.], [2.]])
        y = [0, 0, 1]
        full = lr.fit(X, y)[2]['updates']
        with patch.object(lr, 'MAX_UPDATES', full):
            self.assertEqual(lr.fit(X, y)[2]['updates'], full)
        with patch.object(lr, 'MAX_UPDATES', full-1), self.assertRaises(ArithmeticError):
            lr.fit(X, y)
        with patch.object(lr, 'cholesky', side_effect=np.linalg.LinAlgError), self.assertRaises(np.linalg.LinAlgError):
            lr.fit(X, y)
        for value in (0., -1000., np.nan):
            with patch.object(lr, 'primal', return_value=(np.array([value]), 0.)), self.assertRaises(ArithmeticError):
                lr.fit(X, y)
        with patch.object(lr, 'loss_change', return_value=1.) as loss:
            with self.assertRaises(ArithmeticError):
                lr.fit(X, y)
            self.assertEqual(loss.call_count, 31)
        with self.assertRaises(FloatingPointError):
            lr.fit(X*np.nan, y)


class Package(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.packages = {m: trained(m) for m in ft.MODELS}

    def test_roundtrip_and_raw_capability(self):
        with tempfile.TemporaryDirectory() as tmp:
            for m, pkg in self.packages.items():
                path = Path(tmp)/m
                pin = ad.save_package(path, pkg)
                loaded = ad.load_package(path, pin)
                self.assertEqual(loaded['sha256_manifest'], ad.manifest(pkg))
                self.assertTrue(loaded['primal_w'].flags.owndata)
                self.assertEqual(loaded['primal_w'].nbytes, 8*len(loaded['primal_w']))
                assert_array_equal(loaded['primal_w'], pkg['primal_w'])
                with self.assertRaises(ValueError):
                    ad.load_package(path, '0'*64)
        linear = self.packages[ft.LINEAR]
        view = ad.linear_raw_view(linear)
        self.assertEqual(set(view), {'input_spec', 'primal_w', 'primal_b'})
        with self.assertRaises(KeyError):
            _ = view['target_encoder_spec']
        with self.assertRaises(ValueError):
            ad.linear_raw(linear, toy())
        with patch.object(ft, 'encoder_draws', side_effect=AssertionError):
            self.assertEqual(len(ad.linear_raw(view, toy())), 4)

    def test_recursive_rejection_even_after_rehash(self):
        for m, pkg in self.packages.items():
            for key in [None, *[k for k in pkg if isinstance(pkg[k], dict)]]:
                bad = deepcopy(pkg)
                (bad if key is None else bad[key])['source_rows'] = []
                bad['sha256_manifest'] = ad.manifest(bad)
                with self.assertRaises(ValueError):
                    ad.validate_package(bad)
            w = pkg['primal_w']
            for invalid in (w.view(), np.r_[w, w][::2], w[:-1].copy(), np.r_[w, 0.],
                            w.astype(object), np.full_like(w, np.nan)):
                with self.assertRaises(ValueError):
                    ad.validate_package(dict(pkg, primal_w=invalid))
            for invalid in (True, float('inf'), float('nan')):
                with self.assertRaises(ValueError):
                    ad.validate_package(dict(pkg, primal_b=invalid))
            bad = deepcopy(pkg)
            bad['config']['seed'] = True
            with self.assertRaises(ValueError):
                ad.validate_package(bad)
        for k in ('med_ds', 'rff_spec'):
            bad = deepcopy(self.packages[ft.LINEAR])
            bad['target_encoder_spec'][k] = [1.]*4
            with self.assertRaises(ValueError):
                ad.validate_package(bad)
            with self.assertRaises(ValueError):
                ad.validate_package(dict(self.packages[ft.LINEAR], **{k: []}))

    def test_reject_duplicate_pickle_trailing_bytes_and_manifest_tamper(self):
        pkg = self.packages[ft.MAIN]
        raw = ad._payload(pkg)
        buf = io.BytesIO()
        np.save(buf, np.array([{}], dtype=object), allow_pickle=True)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'data'
            for data in (buf.getvalue(), b'\x80\x04N.', raw+b'\0', raw[:-8], raw+b'\0'*8,
                         raw.replace(b'"seed":2', b'"seed":2,"seed":2'),
                         raw[:-1]+bytes([raw[-1]^1])):
                path.write_bytes(data)
                with self.assertRaises(ValueError):
                    ad.load_package(path, c.sha(path))
        for raw in (b'{"x":{"k":1,"k":1}}', b'{"x":1e9999}', b'{"x":NaN}'):
            with self.assertRaises(ValueError):
                c.parse(raw)


def undirected(n, edges):
    i, j = zip(*edges)
    W = sparse.csr_matrix((np.ones(len(edges)), (i, j)), shape=(n, n))
    return W+W.T


class Smoothing(unittest.TestCase):
    def test_positive_tied_top_prefix_and_power(self):
        ids = np.array([9, 5, 1, 7])
        z = np.array([[1., 0.]]*4)
        top = ad.neighbors(z, ids, 2)
        assert_array_equal(ids[top[0][0]], [1, 5, 7])
        ids = np.arange(35)[::-1]
        z = np.ones((35, 1))
        z[1] = -1
        z[2] = 0
        top = ad.neighbors(z, ids, 3)
        assert_array_equal(ids[top[0][0]], np.arange(25))
        self.assertFalse(top[1][1:3].any())
        W = ad.affinity(top, 10, 'cos2')
        self.assertEqual(W[0, -1], .5)
        self.assertEqual(W[-1, -2], 1.)
        self.assertEqual(W[1].nnz, 0)
        self.assertEqual(W.diagonal().sum(), 0.)
        with self.assertRaises(ValueError):
            ad.neighbors(z, np.zeros(len(z), np.int64))
        z = np.array([[1., 0.], [1e-180, 1.], [2e-180, 1.], [0., -1.]])
        i, v = ad.neighbors(z, [9, 5, 7, 1])
        assert_array_equal(i[0, :2], [2, 1])  # both squares underflow
        assert_array_equal(v[0], [2e-180, 1e-180, 0.])

    def test_star_isolate_and_dense_equations(self):
        W = undirected(6, [(0, i) for i in range(1, 5)])
        d = np.asarray(W.sum(axis=1)).ravel()
        inv = np.diag(np.divide(1., d, out=np.zeros_like(d), where=d > 0))
        for mode in ('rw', 'sym'):
            T = inv @ W.toarray() if mode == 'rw' else np.sqrt(inv) @ W.toarray() @ np.sqrt(inv)
            L = np.diag((d > 0).astype(float))-T
            for s in (np.ones(6), np.arange(6.)-2):
                f, receipt = ad.smooth(W, s, mode, '1.0')
                self.assertGreater(receipt['iterations'], 0)
                self.assertLessEqual(receipt['residual'], 1e-12)
                self.assertEqual(f[-1], s[-1])
                assert_allclose(f, np.linalg.solve(np.eye(6)+L, s), rtol=0., atol=4e-12)
                if s[0] == 1:
                    expected = [4/3, 5/6, 5/6, 5/6, 5/6, 1] if mode == 'sym' else s
                    assert_allclose(f, expected, rtol=0., atol=1e-12)

    def test_guard_only_ray_empty_zero_and_nonconvergence(self):
        W = undirected(4, [(0, 1), (0, 2)])
        s = np.ones(4)
        for graph, rule in ((W, '0.0'), (W, 'ray_2.0'), (W*1e-16, 'ray_1.0'),
                            (sparse.csr_matrix(W.shape), '1.0')):
            f, audit = ad.smooth(graph, s, 'sym', rule)
            assert_array_equal(f, s)
            self.assertEqual(audit['iterations'], 0)
            if rule.startswith('ray_'):
                self.assertEqual((audit['rho'], audit['gamma']), (0., 0.))
        f, audit = ad.smooth(W*1e-16, s, 'sym', '1.0')
        self.assertGreater(audit['iterations'], 0)
        self.assertNotEqual(f[0], 1.)
        with self.assertRaises(ArithmeticError):
            ad.smooth(W, s, 'sym', '1.0', max_iter=1)
        with self.assertRaises(ValueError):
            ad.smooth(W, s*np.inf, 'rw', '1.0')

    def test_disconnected_component_contrast(self):
        W = undirected(5, [(0, 1), (2, 3), (3, 4)])
        s = np.array([-1., -1., 1., 1., 1.])
        f, info = ad.smooth(W, s, 'rw', 'ray_2.0')
        self.assertEqual(info['rho'], 0.)
        diagnostics = ad.mechanism(W, s, f, info)
        self.assertEqual(diagnostics['active_connected_components'], 2)
        self.assertAlmostEqual(diagnostics['component_contrast_energy_share'], 1.)
        self.assertIsNone(diagnostics['laplacian_energy_ratio'])
        self.assertGreater(diagnostics['sym_gamma1_const_distortion_inf_norm'], 0.)
        s = np.arange(5.)
        f, info = ad.smooth(W, s, 'rw', 'ray_2.0')
        d = np.array([1., 1., 1., 2., 1.])
        rho = 3 / (d @ ((s-d@s/d.sum())**2))
        self.assertAlmostEqual(info['rho'], rho)
        self.assertAlmostEqual(info['gamma'], 2*rho/(1-.5*rho))
        self.assertAlmostEqual(d[:2] @ f[:2], d[:2] @ s[:2])
        self.assertLess(ad.mechanism(W, s, f, info)['laplacian_energy_ratio'], 1.)

    def test_synthetic_memory_shape(self):
        # Locked worst row count, reduced feature width for routine CPU QA.
        n, cap = 10282, 64
        rng = np.random.default_rng(4)
        z = ft.unit(rng.standard_normal((n, 8)))
        start = time.perf_counter()
        tracemalloc.start()
        try:
            top = ad.neighbors(z, np.arange(n), row_cap=cap)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertLess(peak, 32*1024**2)
        self.assertLessEqual(ad.affinity(top, 25, 'cos1').nnz, n*50)
        B = rng.standard_normal((n, 96))
        a = np.ones(n)
        with patch.object(lr, 'cholesky', wraps=lr.cholesky) as chol:
            lr.primal(B, a, np.ones(96), 0.)
            H = chol.call_args.args[0]
            self.assertEqual(H.shape, (97, 97))
            assert_allclose(H[:-1, :-1], np.eye(96)+B.T@B, rtol=1e-12, atol=1e-10)
        print(f'Profile n={n}, kNN peak={peak} bytes, kNN and Gram {time.perf_counter()-start:.3f}s',
              flush=True)


def phase1_rows():
    target = dict(accuracy=Q(6783, 10000), roc_auc=Q(7196, 10000))
    row = {dec.DEFAULT: target}
    for name, acc, auc in ((dec.FROZEN, 5, 10), (dec.SYM, 0, 1),
                           (dec.LINEAR[0], 30, 30), (dec.LINEAR[1], 30, 30)):
        row[name] = dict(accuracy=target['accuracy']-Q(acc, 1000),
                         roc_auc=target['roc_auc']-Q(auc, 1000))
    return [deepcopy(row) for _ in range(6)]


def tables(phase, best=None):
    tables = {}
    keys = {k for m in ft.MODELS for k in ad.variants(m, phase, best)}
    if phase == 1:
        keys.update(ad.ALIASES)
    for b in dec.DEV if phase == 1 else dec.TU+dec.OGB:
        table = {}
        for name in keys:
            value = Q(7, 10) if name in (dec.DEFAULT, ad.grid_name(ad.DEFAULT)) else Q(6, 10)
            metric = dict(accuracy=value, roc_auc=value)
            table[name] = dict(overall=metric, directions=dict.fromkeys(diag.DIRECTIONS, metric))
        if phase == 1:
            for name, (model, key) in ad.ALIASES.items():
                if model == ft.MAIN:
                    table[name] = table[ad.grid_name(key)]
        else:
            for name, key in ad.variants(ft.MAIN, 2, best).items():
                if name != 'V31_DevBest' and key == best:
                    table['V31_DevBest'] = table[name]
        tables[b] = table
    return tables


class Decisions(unittest.TestCase):
    def test_exact_grid_and_typed_aliases(self):
        self.assertEqual(len(set(ad.GRID)), 109)
        self.assertEqual(c.digest(ad.ascii_json(ad.GRID)), c.PLAN['search']['canonical_sorted_109_grid_sha256'])
        mapped = {**c.PLAN['target_controls'], 'V31_default': c.PLAN['primary_method_default']}
        self.assertEqual(ad.ALIASES, {k: (v['model'], tuple(v['key'])) for k, v in mapped.items()})
        self.assertTrue(all(type(k[1]) is int for k in ad.GRID))
        self.assertEqual({k for m in ft.MODELS for k in ad.variants(m, 2, ad.FROZEN)},
                         set(c.PLAN['phase2_confirm_protocol']['evaluated_variants']))
        arrays, _ = ad.infer(trained(ft.MAIN), toy(), 2, ad.DEFAULT)
        result = dict(zip(arrays['names'], arrays['scores']))
        self.assertEqual(result['V31_DevBest'].tobytes(), result['V31_default'].tobytes())
        with self.assertRaises(ValueError):
            ad.variants(ft.MAIN, 2, ['none', False, 'none', 'none', '0.0'])

    def test_counts_ties_single_class_hierarchy(self):
        scores = np.array([[-0., 0., -1., 2.]])
        names = np.array(['x'])
        y = np.array([0, 1, 0, 1])
        self.assertEqual(diag.score_counts(y, dict(scores=scores, names=names))['x'], [3, 7, 2, 3])
        self.assertIsNone(diag.wins2(np.zeros(4), scores[0]))
        keys = {k for m in ft.MODELS for k in ad.variants(m, 2, ad.DEFAULT)}
        cells = [dict(cell=x, n=4, positive=2, counts=dict.fromkeys(keys,[x[2], 7, 2, 3]))
                 for x in c.CELLS]
        table = dec.aggregate(cells, 2, ad.DEFAULT)
        self.assertEqual(table[dec.DEFAULT]['overall'], dict(accuracy=Q(1,2), roc_auc=Q(7,8)))
        cells[0].update(positive=0, counts=dict.fromkeys(keys, [4, None, 0, 0]))
        self.assertIsNone(dec.aggregate(cells, 2, ad.DEFAULT)[dec.DEFAULT]['overall']['roc_auc'])
        with self.assertRaises(ValueError):
            dec.aggregate(cells[:-1], 2, ad.DEFAULT)

    def test_all_ties_and_exact_lexicographic_selection(self):
        rows = [{ad.grid_name(k): dict(accuracy=Q(1,2), roc_auc=Q(1,2)) for k in ad.GRID}
                for _ in range(6)]
        self.assertEqual(dec.select_best(rows), ad.FROZEN)
        rows[0][ad.grid_name(ad.DEFAULT)]['roc_auc'] += Q(1, 10**20)
        self.assertEqual(dec.select_best(rows), ad.DEFAULT)
        rows[1][ad.grid_name(ad.FROZEN)]['accuracy'] += Q(1, 10**30)
        self.assertEqual(dec.select_best(rows), ad.FROZEN)

    def test_phase1_inclusive_and_strict_predicates(self):
        self.assertTrue(all(dec.predicates(phase1_rows()).values()))
        for k, metric, gate in [
                (dec.FROZEN, 'accuracy', 'g_beat_frozen_rff'), (dec.FROZEN, 'roc_auc', 'g_beat_frozen_rff'),
                (dec.LINEAR[0], 'accuracy', 'g_beat_linear_ctrl'),
                (dec.LINEAR[1], 'roc_auc', 'g_beat_linear_ctrl'),
                (dec.SYM, 'accuracy', 'g_beat_sym_laplacian'),
                (dec.DEFAULT, 'accuracy', 'g_clear_v3_gnn_bar'),
                (dec.DEFAULT, 'roc_auc', 'g_clear_v3_gnn_bar')]:
            rows = phase1_rows()
            rows[0][k][metric] += Q(-1 if k == dec.DEFAULT else 1, 10**30)
            self.assertFalse(dec.predicates(rows)[gate])
        for other, metric in ((dec.FROZEN, 'roc_auc'), (dec.LINEAR[0], 'accuracy'),
                              (dec.LINEAR[1], 'roc_auc')):
            rows = phase1_rows()
            rows[0][other][metric] = rows[0][dec.DEFAULT][metric]
            rows[1][other][metric] -= Q(1, 10)
            self.assertFalse(all(dec.predicates(rows).values()))
        rows = phase1_rows()
        for row in rows:
            row[dec.SYM]['roc_auc'] = row[dec.DEFAULT]['roc_auc']
        self.assertFalse(dec.predicates(rows)['g_beat_sym_laplacian'])

    def test_strict_group_means(self):
        rows = {b: {k: r['overall'].copy() for k, r in table.items()}
                for b, table in tables(2, ad.DEFAULT).items()}
        self.assertTrue(all(dec.confirmation(rows).values()))
        for group, metric, others in ((dec.TU, 'accuracy', [dec.FROZEN, dec.NARROW, dec.LINEAR[1]]),
                                       (dec.OGB, 'roc_auc', [dec.FROZEN, dec.LINEAR[1]])):
            for k in others:
                changed = deepcopy(rows)
                changed[group[0]][k][metric] += Q(len(group), 10)
                self.assertFalse(all(dec.confirmation(changed).values()))
                changed[group[0]][k][metric] -= Q(1, 10**25)
                self.assertTrue(all(dec.confirmation(changed).values()))

    def test_validity_all_fields_and_decisions(self):
        evidence = dict.fromkeys(('approved', 'roster_verified', 'authenticated', 'numerically_clean',
                                  'no_retries', 'joint_complete', 'fresh_success', 'byte_identical',
                                  'rescored'), True)
        results = tables(1)
        args = dict(phase=1, counts=dec.BUDGET[1], synthetic=False, evidence=evidence)
        self.assertEqual(dec.decide(results, **args)['status'], 'HOLD_DEV_STOP')
        for table in results.values():
            table[dec.DEFAULT]['overall']['roc_auc'] = Q(73, 100)
        self.assertEqual(dec.decide(results, **args)['status'], 'RELEASE_TO_PHASE2')
        for key in evidence:
            with self.subTest(key=key):
                proof = {**evidence, key: 1}
                self.assertFalse(dec.decide(results, **{**args, 'evidence': proof})['valid'])
        self.assertFalse(dec.decide(results, **{**args, 'synthetic': True})['valid'])
        self.assertFalse(dec.decide(results, **{**args, 'counts': {}})['valid'])
        results[dec.DEV[0]][dec.DEFAULT]['overall']['roc_auc'] = None
        self.assertEqual(dec.decide(results, **args)['status'], 'INVALID_RUN_BLOCKED')
        args.update(phase=2, counts=dec.BUDGET[2], dev_best=ad.DEFAULT)
        results = tables(2, ad.DEFAULT)
        self.assertEqual(dec.decide(results, **args)['status'], 'CONFIRMED')
        for b in dec.OGB:
            results[b][dec.FROZEN] = results[b][dec.DEFAULT]
        self.assertEqual(dec.decide(results, **args)['status'], 'NOT_CONFIRMED')
        del results[dec.OGB[0]]
        self.assertEqual(dec.decide(results, **args)['status'], 'HOLD_CONFIRM')

    def test_report_directions_and_published_scope(self):
        text = diag.comparison_table(tables(1), dec.DEV, ad.grid_name(ad.FROZEN), 'accuracy')
        self.assertIn('USBD 0→{1,2,3}', text)
        self.assertIn('/3', text)
        self.assertIn('| 0→1 | 75.10 | 73.20 | 62.10 | 63.40 | — | — |', text)
        self.assertEqual(text.count('| 3→2 |'), 1)
        positions = [text.index('| '+label+' |') for label in [
            *diag.DIRECTIONS, 'V31 统一最优', 'V31 默认', 'USBD', '相对 USBD', '胜出方向']]
        self.assertEqual(positions, sorted(positions))
        self.assertNotIn('75.10', diag.comparison_table(tables(1), dec.DEV, None, 'roc_auc'))


def fixture_args(root):
    return ['--phase', '1', '--synthetic', '--cpu-fixture', '--workers', '12',
            '--out', str(root), '--run-id', 'synthetic-qa']


def command(root, stage):
    return [sys.executable, '-B', str(c.HERE/'run_experiment.py'), '--stage', stage, *fixture_args(root)]


def isolated_program(code, *args):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, (c.HERE, EXP, c.ROOT))))
    return subprocess.run([sys.executable, '-B', '-c', code, *map(str, args)], env=env,
                          capture_output=True, text=True, timeout=60)


class IsolationAndAuthorization(unittest.TestCase):
    def test_five_linux_boundaries_and_low_abi_truncate(self):
        program = """
from common import *
root = Path(sys.argv[1])
role = sys.argv[2]
out = root/role
forbidden = root/'hidden'
audit = confine(role, [root/'allowed'], out, [forbidden], (root/'forbidden_dir',))
check((root/'allowed').read_bytes() == b'yes', 'missing capability')
for action in (lambda: forbidden.read_bytes(), lambda: os.truncate(forbidden, 0),
               lambda: (root/'other').open('wb'), lambda: (root/'forbidden_dir'/'secret').read_bytes()):
    try:
        action()
    except PermissionError:
        continue
    raise AssertionError('forbidden access succeeded')
save(out/'evidence.json', audit)
"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'allowed').write_bytes(b'yes')
            (root/'hidden').write_bytes(b'no')
            (root/'forbidden_dir').mkdir()
            (root/'forbidden_dir/secret').write_bytes(b'no')
            for role in c.PLAN['target_access']['roles']:
                (root/role).mkdir()
                p = isolated_program(program, root, role)
                self.assertEqual(p.returncode, 0, p.stderr)
                audit = c.read(root/role/'evidence.json')
                self.assertEqual(audit['role'], role)
                self.assertTrue(audit['truncate_protected'])
                self.assertEqual(audit['seccomp'], audit['abi'] < 3)
                self.assertEqual((root/'hidden').read_bytes(), b'no')

    def test_invisible_label_perturbation(self):
        code = """
from adapt_target import predict
from pathlib import Path
import sys
predict(Path(sys.argv[1]), 0, 1, 2, 'ctrl_lin_sgc', sys.argv[2], sys.argv[3], 1, None, None)
"""
        with tempfile.TemporaryDirectory() as tmp:
            original = None
            for flip in (False, True):
                root = Path(tmp)/str(flip)
                folder = root/'Synthetic0_node'
                model = ft.LINEAR
                src = folder/c.source(0, 2, model)
                out = folder/c.blind(0, 1, 2, model)
                out.mkdir(parents=True)
                files, dirs = c.denials(folder, 0, 2, model, 1)
                for path in dirs:
                    path.mkdir(parents=True, exist_ok=True)
                for path in files:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    if path != c.label_file(folder, 1):
                        path.write_bytes(b'blocked')
                ids = np.arange(4)
                write_npz(c.label_file(folder, 1), ids=ids, y=(ids+int(flip))%2)
                shard = write_domain(c.shard_file(folder, 1), toy(), ids)
                pin = ad.save_package(src/'model.bin', trained(model))
                p = isolated_program(code, folder, pin, shard)
                self.assertEqual(p.returncode, 0, p.stderr)
                blinded = [(out/name).read_bytes() for name in ('pred.npz','diagnostics.json','receipt.json')]
                if original:
                    self.assertEqual(blinded, original)
                original = blinded

    def test_denied_unlock_and_invalid_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root/'summary.json'
            args = dict(phase1_summary=str(path), dev_best=ad.DEFAULT, official_codes=[-1, 1])
            gates = dict.fromkeys(c.PLAN['phase1_release_gate']['predicates_all_true_for_release'], True)
            release = dict(valid=True, status='RELEASE_TO_PHASE2', predicates=gates, V31_DevBest=ad.DEFAULT)
            base = dict(**c.ID, synthetic=False, phase=1, decision=release, counts=dec.BUDGET[1],
                        freeze='0'*64, report='1'*64, analysis='2'*64, rescored=True)
            for changes in [dict(synthetic=True), dict(phase=True), dict(revision='R1'), dict(rescored=1),
                            dict(decision=dict(release, status='HOLD_DEV_STOP')),
                            dict(decision=dict(release, predicates=dict.fromkeys(gates, 1))),
                            dict(counts=dict(dec.BUDGET[1], grid=39239)),
                            dict(decision=dict(release, V31_DevBest=['none', False, 'none', 'none', '0.0']))]:
                path.write_bytes(c.canonical(dict(base, **changes)))
                with self.assertRaises(PermissionError):
                    c.confirm_lock(dict(args, phase1_summary_sha256=c.sha(path)))
            with self.assertRaises(PermissionError):
                c.confirm_lock(args)
            path.write_bytes(c.canonical(base))
            pin = c.sha(path)
            with self.assertRaises(PermissionError):
                c.confirm_lock(dict(args, phase1_summary_sha256=pin, official_codes=None))
            path.write_bytes(path.read_bytes()+b' ')
            with self.assertRaises(ValueError):
                c.confirm_lock(dict(args, phase1_summary_sha256=pin))
            with self.assertRaises(PermissionError):
                c.external_record(path, pin)
            for extra in (['--phase', '2'], ['--workers', '0'], ['--workers', '25']):
                proc = subprocess.run(command(root/'invalid', 'prepare')+extra, capture_output=True)
                self.assertNotEqual(proc.returncode, 0)
                self.assertFalse((root/'invalid').exists())

    def test_snapshot_and_physical_query(self):
        snap = c.snapshot()
        for path, pin in c.LOCK.items():
            self.assertEqual(snap[str((EXP/path).relative_to(c.ROOT))], pin)
        self.assertEqual(snap['sfgda/index_sha256.json'], c.INDEX_SHA)
        self.assertEqual(len([p for p in snap if p.startswith('experiments/SFGDA-v3.1/')
                              and p.endswith('.py')]), 13)
        with patch.object(c.subprocess, 'check_output', return_value='3, Example, pci, uuid, 1000'):
            self.assertEqual(c.gpu_metadata([3])['3']['uuid'], 'uuid')
        self.assertEqual(c.gpu_metadata([None]), {})
        self.assertEqual(overlap([[0, 1], [2]], [[1], [0, 2]]), [[1, 1], [0, 1]])


class RunnerIntegrity(unittest.TestCase):
    def test_verifier_requires_second_exit_and_outputs(self):
        real_run = subprocess.run
        for mode, error in [('missing', FileNotFoundError), ('empty', ValueError),
                            ('failed', subprocess.CalledProcessError)]:
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                for role in ('score', 'rescore'):
                    (root/role).mkdir()
                calls = []

                def launch(cmd, *, check):
                    role = cmd[3]
                    calls.append(role)
                    self.assertIs(check, True)
                    # A failed rescore can leave both files behind. An empty
                    # successful process has no receipt and must fail too.
                    if role == 'rescore' and mode == 'missing':
                        raise FileNotFoundError('rescore unavailable')
                    if role == 'score' or mode == 'failed':
                        for name in ('report.json', 'receipt.json'):
                            c.save(root/role/name, {})
                    code = 23 if mode == 'failed' and role == 'rescore' else 0
                    return real_run([sys.executable, '-B', '-c', f'raise SystemExit({code})'], check=check)

                with patch.object(scoring.subprocess, 'run', side_effect=launch), self.assertRaises(error):
                    scoring.verify(SimpleNamespace(out=root), [])
                self.assertEqual(calls, ['score', 'rescore'])
                self.assertFalse((root/'.verified/summary.json').exists())
                self.assertFalse((root/'summary.json').exists())

    def test_no_preparation_resume_or_substitution(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/'prepare-only'
            subprocess.run(command(root, 'prepare'), check=True, capture_output=True, timeout=60)
            path = root/'prepared.json'
            original = c.sha(path)
            prepared = c.read(path, original)
            a = SimpleNamespace(out=root, identity=prepared['identity'], regs=c.registrations(True),
                                gpus=[None], workers=1)
            proc = subprocess.run(command(root, 'blind'), text=True, capture_output=True, timeout=60)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn('preparation cannot be resumed', proc.stderr)
            self.assertFalse((root/c.FREEZE).exists())
            bench = next(iter(a.regs))
            folder = root/bench
            shard = c.shard_file(folder, 0)
            with np.load(shard, allow_pickle=False) as z:
                arrays = dict(z)
            arrays['node_labels'][0, 0] += 1
            np.savez(shard, **arrays)
            with patch.object(runner, 'schedule') as schedule:
                with self.assertRaisesRegex(ValueError, 'original preparation digest'):
                    runner.blind_run(a, None)
                with self.assertRaisesRegex(ValueError, 'prepared shard changed'):
                    runner.blind_run(a, original)
                # Rehash every adjacent file, as in the independent R1 probe.
                roster = folder/'inputs/roster.json'
                meta = c.read(roster)
                meta['domains'][0]['shard'] = c.sha(shard)
                roster.write_bytes(c.canonical(meta))
                receipt = folder/'inputs/receipt.json'
                receipt.write_bytes(c.canonical(dict(c.read(receipt), roster=c.sha(roster))))
                prepared['receipts'][bench] = c.sha(receipt)
                path.write_bytes(c.canonical(prepared))
                with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
                    runner.blind_run(a, original)
                schedule.assert_not_called()
            self.assertFalse(any(folder.glob('source_*')))
            a.joint_pin, a.prepared_sha256 = None, original
            a.run_pin = c.save(root/'run.json', dict(prepared_sha256=c.sha(path)))
            with self.assertRaisesRegex(ValueError, 'preparation digest mismatch'):
                scoring.freeze(a, {}, {})

    def test_confirmation_requires_pinned_consistent_coverage(self):
        # Synthetic metadata only. No approval files or real inputs.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for role in ('score', 'rescore'):
                (root/role).mkdir()
            pin = 'a'*64
            identity = dict(**c.ID, phase=1, run_id='mock', synthetic=False)
            prep_pin = c.save(root/'prepared.json', {})
            evaluations = {c.blind(*x): dict(prediction=pin, diagnostics=pin) for x in c.EVALS}
            workers = dict.fromkeys([*evaluations, *(c.source(*x) for x in c.SOURCES)], pin)
            run = dict(**identity, prepared_sha256=prep_pin, approval=pin, snapshot=c.snapshot(),
                       receipts=dict.fromkeys(dec.DEV, workers))
            frozen = dict(**identity, prepared_sha256=prep_pin, status='BLIND FREEZE',
                          v3_parity=True, counts=dec.BUDGET[1],
                          shifts={b: dict(evaluations=evaluations) for b in dec.DEV})
            evidence = dict.fromkeys(('approved', 'roster_verified', 'authenticated', 'numerically_clean',
                                      'no_retries', 'joint_complete', 'fresh_success', 'byte_identical',
                                      'rescored'), True)
            gates = dict.fromkeys(c.PLAN['phase1_release_gate']['predicates_all_true_for_release'], True)
            decision = dict(valid=True, status='RELEASE_TO_PHASE2', predicates=gates, V31_DevBest=ad.DEFAULT)
            summary = dict(**identity, counts=dec.BUDGET[1], evidence=evidence, decision=decision,
                           rescored=True, scoring_approval='b'*64, analysis=c.save(root/'analysis.json', {}))
            counts = {k: [2, 4, 0, 2] for model in ft.MODELS for k in ad.variants(model, 1)}
            counts[ad.grid_name(ad.DEFAULT)] = [4, 8, 0, 2]
            rows = [dict(cell=x, n=4, positive=2, counts=counts) for x in c.CELLS]
            results = dict.fromkeys(dec.DEV, rows)

            def write(name, data):
                raw = c.canonical(data)
                (root/name).write_bytes(raw)
                return c.digest(raw)

            def lock(**changes):
                run_pin = write('run.json', run)
                freeze_pin = write(c.FREEZE, dict(frozen, run_pin=changes.get('run_pin', run_pin)))
                report = dict(**c.ID, freeze=freeze_pin, results=changes.get('results', results))
                report_pin = write('score/report.json', report)
                write('rescore/report.json', report)
                record = dict(summary, freeze=freeze_pin, report=report_pin,
                              evidence=changes.get('evidence', evidence))
                return c.confirm_lock(dict(phase1_summary=str(root/'summary.json'),
                    phase1_summary_sha256=write('summary.json', record),
                    dev_best=ad.DEFAULT, official_codes=[-1, 1]))

            self.assertEqual(tuple(lock()), ad.DEFAULT)
            for invalid in (None, '', 'A'*64, '0'*63, 'z'*64):
                with self.assertRaisesRegex(PermissionError, 'inner Phase 1 digest'):
                    lock(run_pin=invalid)
            with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
                lock(run_pin='0'*64)
            for bad in ({}, dict(evidence, fresh_success=False), dict(evidence, rescored=1)):
                with self.assertRaises(PermissionError):
                    lock(evidence=bad)
            for bad in ({}, dict.fromkeys(dec.DEV, []), {**results, dec.DEV[0]: rows[:-1]}):
                with self.assertRaises(PermissionError):
                    lock(results=bad)
            counts[ad.grid_name(ad.DEFAULT)] = [2, 4, 0, 2]
            with self.assertRaisesRegex(PermissionError, 'contradicts'):
                lock()
            del workers[c.source(0, 0, ft.MAIN)]
            with self.assertRaisesRegex(PermissionError, 'roster'):
                lock()


class FullPipeline(unittest.TestCase):
    def test_phase1_repeat_rescore_tamper_and_seal(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs = []
            for i, stages in enumerate([['all'], ['blind', 'score']]):
                root = Path(tmp)/f'repeat-{i}'
                start = time.perf_counter()
                for stage in stages:
                    proc = subprocess.run(command(root, stage), text=True, capture_output=True, timeout=300)
                    self.assertEqual(proc.returncode, 0, proc.stdout+proc.stderr)
                    if stage == 'blind':
                        self.assertFalse((root/'score/report.json').exists())
                        # A copied prior report cannot count as a fresh second process.
                        prior = Path(tmp)/'repeat-0/rescore'
                        for file in ('report.json', 'receipt.json'):
                            (root/'rescore'/file).write_bytes((prior/file).read_bytes())
                        verify = [sys.executable, '-B', str(c.HERE/'freeze_and_score.py'), 'verify',
                                  '--run-pin', c.sha(root/'run.json'), '--joint-pin', c.sha(root/c.FREEZE),
                                  *fixture_args(root)]
                        prior_pin = c.sha(prior/'receipt.json')
                        legacy = subprocess.run(verify+['--successful-receipts', prior_pin, prior_pin],
                                                text=True, capture_output=True, timeout=60)
                        self.assertNotEqual(legacy.returncode, 0)
                        self.assertIn('unrecognized arguments', legacy.stderr)
                        bad = subprocess.run(verify, text=True, capture_output=True, timeout=60)
                        self.assertNotEqual(bad.returncode, 0)
                        self.assertIn('missing or extra files', bad.stderr)
                        self.assertFalse(any((root/'score').iterdir()))
                        self.assertFalse((root/'.verified').exists())
                        for file in ('report.json', 'receipt.json'):
                            (root/'rescore'/file).unlink()
                summary = c.read(root/'summary.json')
                self.assertIs(summary['rescored'], True)
                self.assertIs(summary['evidence']['fresh_success'], True)
                for name in ('run.json', c.FREEZE):
                    self.assertEqual(c.read(root/name)['prepared_sha256'], c.sha(root/'prepared.json'))
                self.assertFalse(summary['decision']['valid'])
                self.assertEqual(summary['decision']['status'], 'INVALID_RUN_BLOCKED')
                self.assertEqual(summary['counts'], dec.BUDGET[1])
                self.assertEqual((root/c.FREEZE).stat().st_mode & 0o777, 0o444)
                self.assertEqual(c.sha(root/c.FREEZE), summary['freeze'])
                self.assertEqual(c.sha(root/'score/report.json'), summary['report'])
                self.assertEqual(c.sha(root/'analysis.json'), summary['analysis'])
                self.assertEqual((root/'score/report.json').read_bytes(), (root/'rescore/report.json').read_bytes())
                self.assertIn('V31 统一最优', (root/'report.md').read_text())
                with self.assertRaises(PermissionError):
                    c.confirm_lock(dict(phase1_summary=str(root/'summary.json'),
                                   phase1_summary_sha256=c.sha(root/'summary.json')))
                runs.append([(root/f).read_bytes() for f in (c.FREEZE, 'score/report.json', 'analysis.json', 'report.md')])
                print(f"Phase 1 repeat {i+1} {time.perf_counter()-start:.3f}s "
                      f"freeze={summary['freeze']} score={summary['report']}", flush=True)
            self.assertEqual(runs[0], runs[1])
            folder = root/'Synthetic0_node'
            command_line = [sys.executable, '-B', str(c.HERE/'freeze_and_score.py'), 'freeze',
                            '--run-pin', c.sha(root/'run.json'), '--joint-pin', summary['freeze'],
                            *fixture_args(root)]
            for path in (root/'prepared.json', c.shard_file(folder, 0),
                         folder/c.blind(0, 1, 0, ft.MAIN)/'pred.npz',
                         folder/c.source(0, 0, ft.MAIN)/'model.bin',
                         folder/c.source(0, 0, ft.MAIN)/'receipt.json'):
                old = path.read_bytes()
                path.write_bytes(old[:-1]+bytes([old[-1]^1]))
                p = subprocess.run(command_line, text=True, capture_output=True, timeout=60)
                self.assertNotEqual(p.returncode, 0)
                self.assertIn('SHA-256 mismatch', p.stderr)
                path.write_bytes(old)


if __name__ == '__main__':
    unittest.main(verbosity=2)
