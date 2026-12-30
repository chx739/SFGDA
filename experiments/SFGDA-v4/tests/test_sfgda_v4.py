"""R1 synthetic verification. No repository indices, raw tables or prior runs."""
from copy import deepcopy
from dataclasses import replace
from fractions import Fraction as Q
import json
from pathlib import Path
import pickle
import stat
import subprocess
import sys
import tempfile
from time import perf_counter
import unittest
from unittest import mock

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP/'scripts'))
import common
import numpy as np
from scipy import optimize, sparse
from sfgda.graphs import Graph
from sfgda._arrays import read_npz, write_npz
from src import base_specrff as base
from src import controls as ctrl
from src import decisions as gate
from src import diagnostics as dg
from src import sfgda_v4_cut as cut


def graphs(n, continuous=False):
    result = []
    for gid in range(n):
        m = 2+gid%4
        e = np.arange(m-1)
        edges = np.array([e, e+1])
        edges = np.column_stack((edges, edges[::-1], edges, [0, 0]))
        rows = np.array([np.arange(m)+gid%5]).T
        kwargs = dict(node_attributes=rows*.1) if continuous else dict(node_labels=rows)
        result.append(Graph(gid, m, edges, **kwargs))
    return result


def random_episode(rng, n=13):
    f, g = rng.normal(size=(2, n))
    W = np.triu(rng.random((n, n)), 1)
    return cut.source_episode(f, g, W+W.T, rng.integers(0, 2, n))


def explicit(pairs, ridge=.01):
    """Independent dense epigraph with every ordered pair of cuts."""
    d = cut.DIM
    w = np.r_[np.full(d, ridge), np.full(len(pairs), 1/len(pairs))]
    rows, lb = [], []
    z = np.zeros_like(w)
    for e, (c, y) in enumerate(pairs):
        X, b = c.x/cut.ALPHA, (c.offset-y)/cut.ALPHA
        z[d+e] = np.ptp(b)
        for i in range(len(y)):
            for j in range(len(y)):
                row = np.zeros_like(w)
                row[:d] = X[j]-X[i]
                row[d+e] = 1.
                rows.append(row)
                lb.append(b[i]-b[j])
    sol = optimize.minimize(lambda v: (w @ v**2, 2*w*v), z, jac=True, method='SLSQP',
                            constraints=optimize.LinearConstraint(rows, lb, np.inf),
                            options={'ftol': 1e-13, 'maxiter': 2000})
    if not sol.success:
        raise ArithmeticError(sol.message)
    return sol.fun


def objective(pairs, w, ridge=.01):
    return ridge*(w @ w)+np.mean([(np.ptp(c.offset+c.x @ w-y)/cut.ALPHA)**2 for c, y in pairs])


class NumericalTests(unittest.TestCase):
    def test_cut_seed(self):
        cut._test()

    def test_appendix_a(self):
        g = np.array([2., 1., -.2, -1., -2.])
        f = np.array([9.65, 4.9, -.8, -4.6, -9.35])
        H = np.array([[0, -6, 55, -81, 32], [-6, 0, -60, 132, -66], [55, -60, 0, -40, 45],
                      [-81, 132, -40, 0, -11], [32, -66, 45, -11, 0]])/132
        np.testing.assert_allclose(H @ g, 0., atol=1e-15)
        for a, expected in [(0., [0., 0.]), (.04, [.002146, .002392])]:
            W = .1*(1-np.eye(5))+a*H
            np.testing.assert_allclose(W.sum(1), .4)
            smooth, info = base.smooth(sparse.csr_matrix(W), f)
            np.testing.assert_allclose(smooth, g, atol=1e-11, rtol=0.)
            self.assertAlmostEqual(info['rho'], 1.25)
            self.assertEqual(info['gamma'], 3.)
            c = cut.curve(f, g, W)
            np.testing.assert_allclose(c.x[c.cuts == 3][0, -2:], expected, atol=6e-7)

    def test_all_pairs_and_warm_start(self):
        rng = np.random.default_rng(707)
        minimize = optimize.minimize
        def inspect(fun, start, **kw):
            if kw['method'] == 'SLSQP':
                con = kw['constraints']
                self.assertGreaterEqual((con.A @ start-con.lb).min(), -1e-12)
            return minimize(fun, start, **kw)
        for _ in range(25):
            pairs = [random_episode(rng) for _ in range(4)]
            with mock.patch.object(optimize, 'minimize', inspect):
                w = cut.fit(pairs)
            self.assertLess(abs(objective(pairs, w)-explicit(pairs)), 1e-8)

    def test_ill_conditioned_dual_and_failure(self):
        rng = np.random.default_rng(8)
        pairs = [random_episode(rng, 21) for _ in range(5)]
        for c, _ in pairs:
            c.x[:, 2] = c.x[:, 3]+c.x[:, 2]*1e-11
        ref = explicit(pairs, .001)
        minimize = optimize.minimize
        for success in (True, False):
            methods = set()
            def force(fun, start, **kw):
                methods.add(kw['method'])
                if kw['method'] == 'SLSQP':
                    return optimize.OptimizeResult(success=success, x=np.zeros_like(start))
                return minimize(fun, start, **kw)
            with mock.patch.object(optimize, 'minimize', force):
                w = cut.fit(pairs, ridge=.001)
            self.assertEqual(methods, {'L-BFGS-B', 'SLSQP'})
            self.assertLess(abs(objective(pairs, w, .001)-ref), 1e-8)
        def invalid(fun, start, **kw):
            return optimize.OptimizeResult(success=False, x=np.full_like(start, np.nan))
        with mock.patch.object(optimize, 'minimize', invalid), self.assertRaises(RuntimeError):
            cut.fit(pairs)

    def test_graph_order_and_ties(self):
        rng = np.random.default_rng(101)
        for _ in range(50):
            f, g = rng.normal(size=(2, 23))
            g = g.round(1)
            W = rng.random((23, 23))
            W += W.T
            np.fill_diagonal(W, 0.)
            w = rng.normal(size=10)
            p = rng.permutation(len(f))
            a = cut.predict(f, g, W, w)
            b = cut.predict(f[p], g[p], W[p][:, p], w)
            np.testing.assert_array_equal(a['hard'][p], b['hard'])
            np.testing.assert_array_equal(a['scores'], g)

    def test_newton_both_branches(self):
        rng = np.random.default_rng(453)
        for shape, branch in [((30, 8), 'primal'), ((8, 30), 'woodbury')]:
            X = rng.normal(size=shape)
            X[:, 1] = X[:, 0]
            y = np.arange(len(X)) % 2
            w, b, diag = base.logreg_fit(X, y)
            self.assertEqual(diag['branch'], branch)
            err = 1./(1.+np.exp(-X @ w-b))-y
            self.assertLessEqual(np.abs(np.r_[X.T @ err+w, err.sum()]).max(), 1.01e-10)

    def test_sparse_controls(self):
        rng = np.random.default_rng(42)
        f, g = rng.normal(size=(2, 51))
        W = rng.random((51, 51))
        W = np.triu(W*(W > .78), 1)
        W[0] = 0.
        W = sparse.csr_matrix(W+W.T)
        curves, pt = ctrl.curves(f, g, W, 1, 1)
        _, inv, _, _, phi, a, _ = cut._prepare(f, g, W)
        C = inv[:, None]*W.toarray()-(inv > 0)[:, None]*(1.-np.eye(51))/50
        u = np.column_stack((np.maximum(a, 0.), np.maximum(-a, 0.)))
        np.testing.assert_allclose(pt, np.column_stack((phi, C @ u)), atol=1e-14)
        c = curves['ctrl_with_internal']
        for k, row in zip(c.cuts, c.x):
            band = c.order[min(k, c.base):max(k, c.base)]
            table = u if k >= c.base else u[:, ::-1]
            np.testing.assert_allclose(row[-2:], C[band].sum(0) @ table/51, atol=1e-14)
        perm = ctrl.permute(W, 1)
        self.assertTrue((perm != W).nnz)
        np.testing.assert_allclose(np.sort(perm.data), np.sort(W.data))


class SourceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gs = graphs(29)
        cls.y = np.arange(len(cls.gs)) % 2
        cls.model, cls.params, cls.log = ctrl.train(cls.gs, cls.y, 1, base.CATEGORICAL)

    def test_schema_and_framing(self):
        with tempfile.TemporaryDirectory() as tmp:
            for pkg, save, load in ((self.model, base.save_package, base.load_package),
                                    (self.params, base.save_controls, base.load_controls)):
                path = Path(tmp)/pkg['schema_version']
                pin = save(path, pkg)
                raw = path.read_bytes()
                imported = load(path, pin)
                self.assertEqual(base._payload(imported), raw)
                self.assertNotIn('ids', imported)
                header, body = raw.split(b'\n', 1)
                extra = json.loads(header)
                extra['labels'] = [1, 0]
                dup = b'{"schema_version":"bypass",'+header[1:]
                for bad in [base.ascii_json(extra)+b'\n'+body, dup+b'\n'+body, pickle.dumps(pkg),
                            header+b'\n'+body+pickle.dumps([1, 2]), header+b'\n'+body[:-1],
                            header+b'\n'+body[:-8]+np.float64(np.nan).tobytes(),
                            b' '+raw, header.replace(b'"<f8"', b'"|O"')+b'\n'+body]:
                    path.write_bytes(bad)
                    with self.assertRaises(ValueError):
                        load(path, common.digest(bad))
                path.write_bytes(raw[:-1]+bytes([raw[-1]^1]))
                for digest in (pin, common.sha(path)):
                    with self.assertRaises(ValueError):
                        load(path, digest)
                with self.assertRaises(ValueError):
                    save(path.with_suffix('.bad'), dict(pkg, oof=[]))

    def test_recursive_whitelist(self):
        self.assertEqual(set(self.model), set(common.PLAN['source_model']['allowed_main_top_level_fields']))
        self.assertEqual(self.model['cut_theta'].nbytes, 80)
        for k in ('input_spec', 'encoder_spec', 'rff_spec', 'config'):
            altered = deepcopy(self.model)
            altered[k]['gid'] = [0]
            altered['sha256_manifest'] = base.manifest(altered)
            with self.assertRaises(ValueError):
                base.validate_package(altered)
        for pkg, key, validate in ((self.model, 'cut_theta', base.validate_package),
                                   (self.model, 'primal_w', base.validate_package),
                                   (self.params, 'ctrl_mse', base.validate_controls)):
            n = len(pkg[key])
            for v in (np.zeros(2*n)[::2], np.zeros(n+1)[:n], np.zeros(n+1), np.zeros(n, np.float32),
                      np.full(n, np.nan), np.full(n, np.inf), np.zeros(n, object)):
                with self.assertRaises(ValueError):
                    validate(dict(pkg, **{key: v}))
        for k, v in [('platt', np.array([0., .1])), ('pointwise_lr', np.zeros(12)),
                     ('isotonic', np.array([[0., 1.], [1., 0.]])), ('ctrl_nograph', np.ones(10))]:
            with self.assertRaises(ValueError):
                base.validate_controls(dict(self.params, **{k: v}))

    def test_folds_and_random_budget(self):
        splits = list(ctrl.folds(self.gs, 1))
        self.assertEqual(len(splits), 25)
        self.assertEqual((self.log['fits'], self.log['skipped']), (26, 0))
        for idx, off in [(0, 4201), (15, 4202), (20, 4203)]:
            rng = np.random.Generator(np.random.PCG64(10007+off))
            for (_, _, support, hold), ref in zip(splits[idx:idx+5], np.array_split(rng.permutation(29), 5)):
                np.testing.assert_array_equal(hold, np.sort(ref))
                self.assertFalse(set(support) & set(hold))
        self.assertTrue(all(base.canonicalize(g).shape[1] == 2*(g.num_nodes-1) for g in self.gs))
        expected = list(cut.source_folds(np.arange(29), [g.num_nodes for g in self.gs],
                                         [g.num_nodes-1 for g in self.gs], 1))
        for a, b in zip(expected, splits):
            np.testing.assert_array_equal(a[3], b[3])

    def test_support_exclusive_statistics_and_masked_labels(self):
        split = list(ctrl.folds(self.gs, 1))[0]
        _, _, support, hold = split
        for kind in (base.CATEGORICAL, base.CONTINUOUS):
            gs = graphs(29, kind == base.CONTINUOUS)
            changed = list(gs)
            for i in hold:
                g = gs[i]
                changed[i] = (replace(g, node_labels=g.node_labels+10000) if kind == base.CATEGORICAL
                              else replace(g, node_attributes=g.node_attributes+10000))
            fingerprints = []
            original = base.base_fit
            def spy(items, labels, *args):
                self.assertEqual([g.gid for g in items], support.tolist())
                np.testing.assert_array_equal(labels, self.y[support])
                pkg, diag = original(items, labels, *args)
                fingerprints.append(base._payload(pkg))
                return pkg, diag
            other = self.y.copy()
            other[hold] = 1-other[hold]
            with mock.patch.object(base, 'base_fit', spy):
                a, _ = ctrl.simulate(gs, self.y, 1, kind, 1, split)
                b, _ = ctrl.simulate(gs, other, 1, kind, 1, split)
                ctrl.simulate(changed, self.y, 1, kind, 1, split)
            self.assertEqual(len(set(fingerprints)), 1)
            self.assertFalse(np.array_equal(a.y, b.y))
            for field in ('f', 'g', 'points'):
                np.testing.assert_array_equal(getattr(a, field), getattr(b, field))
            for name in a.curves:
                np.testing.assert_array_equal(a.curves[name].x, b.curves[name].x)

    def test_skips_degenerate_and_single_class(self):
        y = np.zeros(len(self.gs), int)
        with self.assertRaises(ValueError):
            ctrl.train(self.gs, y, 1, base.CATEGORICAL)
        y[0] = 1
        split = next(s for s in ctrl.folds(self.gs, 1) if 0 in s[3])
        e, log = ctrl.simulate(self.gs, y, 1, base.CATEGORICAL, 1, split)
        self.assertIsNone(e)
        self.assertEqual(log['skipped'], 'single_class_support')
        model, params, log = ctrl.train(self.gs[:4], y[:4], 1, base.CATEGORICAL)
        self.assertEqual(log['fits'], 1)
        self.assertIn(ctrl.DEFAULT, log['degenerate'])
        np.testing.assert_array_equal(model['cut_theta'], np.zeros(10))

    def test_weighted_threshold_pava_and_mse(self):
        g = np.array([0., 0., 1., 2., 3., 4., 5.])
        y = np.array([0, 1, 1, 0, 0, 1, 1])
        weights = np.array([5, 5, 2, 2, 2, 2, 2])
        tau, knots = ctrl._threshold_and_pava(g, y, weights)
        options = np.r_[g, np.nextafter(g.max(), np.inf)]
        self.assertEqual(weights @ ((g >= tau) == y), max(weights @ ((g >= t) == y) for t in options))
        np.testing.assert_allclose(np.interp(g, *knots.T), [7/16]*5+[1., 1.])
        self.assertEqual(knots.shape, (2, 2))
        pairs = [random_episode(np.random.default_rng(i), 10+i) for i in range(4)]
        w = ctrl.mse_fit(pairs)
        grad = sum(c.x.T @ (c.x @ w+c.offset-v)/len(v) for c, v in pairs)/len(pairs)/.2**2
        np.testing.assert_allclose(grad+.01*w, 0., atol=1e-12)

    def test_inference_and_control_rosters(self):
        data, diag = ctrl.infer(self.model, self.params, self.gs[::-1])
        self.assertEqual(data['names'].tolist(), list(ctrl.variants(1)))
        self.assertEqual(len(data['names']), 18)
        np.testing.assert_array_equal(data['ids'], np.arange(len(self.gs)))
        f, g, W, ids, _ = base.base_forward(self.model, self.gs)
        primary = cut.predict(f, g, W, self.model['cut_theta'])
        np.testing.assert_array_equal(data['hard'][0], primary['hard'])
        self.assertEqual(data['pred_gain'][0], primary['predicted_gain'])
        for i, name in enumerate(data['names']):
            np.testing.assert_array_equal(data['scores'][i], f if name == ctrl.FROZEN else g)
        # Exercise the ten-method schema on synthetic graphs only.
        params = {k: self.params[k] for k in ('schema_version', 'oof_threshold', *base.control_shapes(2))}
        params['sha256_manifest'] = base.manifest(params)
        with self.assertRaises(ValueError):
            base.validate_controls(self.params, 2)
        restricted, _ = ctrl.infer(self.model, params, self.gs, 2)
        self.assertEqual(len(restricted['names']), 10)
        np.testing.assert_array_equal(restricted['hard'], data['hard'][:10])


class ScoreTests(unittest.TestCase):
    def test_accuracy_uses_hard_auc_uses_scores(self):
        names = np.array([ctrl.DEFAULT, ctrl.SINGLE])
        y = np.array([0, 1, 0, 1])
        scores = np.tile(np.array([-.3, .1, .1, .3]), (2, 1))
        hard = np.array([y, scores[1] >= 0], bool)
        data = dict(names=names, scores=scores, hard=hard)
        counts = dg.score_counts(y, data)
        self.assertEqual(counts[ctrl.DEFAULT][:2], [4, 7])
        self.assertEqual(counts[ctrl.SINGLE][:2], [3, 7])
        with self.assertRaises(ValueError):
            dg.score_counts(y, dict(data, hard=hard.astype(int)))
        scores[0] *= -1.
        with self.assertRaises(ValueError):
            dg.score_counts(y, data)

    def test_release_boundary(self):
        a = {k: Q(1, 2) for k in ctrl.DEV}
        a[ctrl.DEFAULT] += Q(25, 10000)
        self.assertEqual(gate.release(a)['status'], 'RELEASE_V4_FULL_TO_PHASE2')
        a[gate.NOGRAPH] = a[ctrl.DEFAULT]
        self.assertEqual(gate.release(a)['status'], 'RELEASE_NOGRAPH_CANDIDATE_HOLD_FULL')
        a[ctrl.DEFAULT] -= Q(1, 10**12)
        self.assertEqual(gate.release(a)['status'], 'RELEASE_NOGRAPH_CANDIDATE_HOLD_FULL')
        a[gate.NOGRAPH] = a[ctrl.SINGLE]
        self.assertEqual(gate.release(a)['status'], 'HOLD_DEV_STOP')
        a[ctrl.DEFAULT] = a[ctrl.STABLE] = Q(3, 4)
        self.assertEqual(gate.release(a)['status'], 'HOLD_DEV_STOP')
        self.assertFalse(gate.decide({}, phase=1, synthetic=True, counts={}, evidence={})['valid'])

    def test_oracles_and_regret(self):
        rng = np.random.default_rng(55)
        n = 20
        f, g = rng.normal(size=(2, n)).round(1)
        y = rng.integers(0, 2, n)
        p = ctrl.calibrate([])
        p.update(dict.fromkeys(base.THETA_KEYS, np.zeros(10)))
        data, diag = ctrl.decisions(f, g, sparse.csr_matrix((n, n)), np.arange(n), np.ones(10), p, 0, 1)
        row = dg.mechanism(y, data, diag)
        self.assertEqual(row['A11']-row['A00'], row['d_rank']+row['d_count'])
        for alpha in (.1, .2, .4, 1.):
            correct = [((g >= threshold) == y).sum() for threshold in np.r_[g, np.inf]
                       if abs((g >= threshold).sum()-row['K1']) <= int(alpha*n)]
            self.assertEqual(row[f'ceiling_{alpha:.2f}'], Q(int(max(correct)), n))
        self.assertGreaterEqual(row['R_T']+1.01e-12, float(row['regret']))

    def test_missing_approvals(self):
        with self.assertRaises(PermissionError):
            common.confirm_lock({})
        with self.assertRaises(PermissionError):
            common.external_record(None, None)
        with self.assertRaises(PermissionError):
            common.registrations(True, 2)
        self.assertEqual(len(common.LOCK), 5)
        self.assertNotIn('sfgda/index_sha256.json', common.snapshot(synthetic=True))


class PipelineTests(unittest.TestCase):
    args = ['--phase', '1', '--synthetic', '--cpu-fixture', '--workers', '4', '--run-id', 'r1-test']

    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory(prefix='cutgain-r1-')
        cls.addClassCleanup(tmp.cleanup)
        cls.roots = [Path(tmp.name)/name for name in ('first', 'second')]
        for out in cls.roots:
            start = perf_counter()
            subprocess.run([sys.executable, '-B', str(EXP/'scripts/run_experiment.py'),
                            '--stage', 'all', '--out', str(out), *cls.args], check=True)
            summary = common.read(out/'summary.json')
            print(f"{out.name} {perf_counter()-start:.3f}s freeze={summary['freeze']} "
                  f"report={summary['report']} rescored={summary['rescored']}", flush=True)

    def test_two_full_fresh_runs(self):
        for root in self.roots:
            summary = common.read(root/'summary.json')
            joint = common.read(root/common.FREEZE, summary['freeze'])
            self.assertEqual(stat.S_IMODE((root/common.FREEZE).stat().st_mode), 0o444)
            self.assertEqual(summary['counts'], gate.BUDGET[1])
            self.assertEqual(joint['prepared_sha256'], common.sha(root/'prepared.json'))
            self.assertIs(summary['rescored'], True)
            self.assertIs(summary['evidence']['auc_parity'], True)
            self.assertEqual(summary['decision']['status'], 'INVALID_RUN_BLOCKED')
            self.assertFalse(summary['evidence']['approved'])
            self.assertEqual((root/'score/report.json').read_bytes(), (root/'rescore/report.json').read_bytes())
            report = common.read(root/'score/report.json', summary['report'])
            self.assertEqual(sum(map(len, report['results'].values())), 360)
            for cells in report['results'].values():
                for cell in cells:
                    counts = cell['counts']
                    self.assertEqual(len(counts), 18)
                    self.assertEqual(counts[ctrl.DEFAULT][1], counts[ctrl.SINGLE][1])
            stats = common.read(root/'analysis.json', summary['analysis'])['mechanisms']['overall']
            self.assertEqual(stats['fits'], 3120)
            self.assertEqual(stats['skipped'], 0)
            self.assertEqual(len(stats['feature_rms']), 10)
            self.assertEqual(Q(stats['recovery']), Q(stats['D'])/Q(stats['D_star']))
            self.assertEqual(stats['isotonic_bytes'], 16*stats['isotonic_knots'])
            self.assertTrue(0 < Q(stats['move_rate']) < 1)
            self.assertIn('48 项外部包络线', (root/'report.md').read_text())
            with self.assertRaises(PermissionError):
                common.confirm_lock(dict(phase1_summary=str(root/'summary.json'),
                                         phase1_summary_sha256=common.sha(root/'summary.json')))
        a, b = self.roots
        for name in (common.FREEZE, 'score/report.json', 'rescore/report.json', 'analysis.json', 'report.md'):
            self.assertEqual((a/name).read_bytes(), (b/name).read_bytes(), name)
            print(name, common.sha(a/name), flush=True)

    def test_five_role_denials(self):
        root = self.roots[0]
        bench = root/'Synthetic0_node'
        receipts = [bench/'inputs', bench/common.source(0, 0), bench/common.blind(0, 1, 0), root/'rescore']
        audits = [common.read(p/'receipt.json')['audit'] for p in receipts]
        audits.append(common.read(root/common.FREEZE)['audit'])
        self.assertEqual({a['role'] for a in audits}, {'preparer', 'source_provider', 'blind_adapter',
                                                       'coordinator', 'independent_scorer'})
        for a in audits:
            self.assertGreaterEqual(a['abi'], 1)
            self.assertTrue(a['truncate_protected'] and a['denied'])
        for dom in range(4):
            self.assertIn(f'../inputs/labels/{dom}.npz', audits[2]['denied'])
            if dom != 1:
                self.assertIn(f'../inputs/shards/{dom}.npz', audits[2]['denied'])
        self.assertIn('../source_0_0/receipt.json', audits[2]['denied'])
        self.assertIn('../../score', audits[2]['denied'])
        self.assertIn('../score/report.json', audits[3]['denied'])
        self.assertEqual(len(audits[4]['denied']), 26)

    def test_label_permutation_blind_invariance(self):
        # Re-run the actual confined adapter in a separate synthetic tree.
        import shutil
        src = self.roots[0]/'Synthetic0_node'
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)/src.name
            shutil.copytree(src, folder)
            for name in ('score', 'rescore'):
                (folder.parent/name).mkdir()
            task = folder/common.blind(0, 1, 0)
            before = {k: (task/k).read_bytes() for k in ('pred.npz', 'diagnostics.json', 'receipt.json')}
            receipt = common.read(task/'receipt.json')
            shutil.rmtree(task)
            task.mkdir()
            path = common.label_file(folder, 1)
            z = read_npz(path, common.sha(path), ('ids', 'y'))
            path.unlink()
            permuted = np.roll(z['y'], 1)
            self.assertFalse(np.array_equal(z['y'], permuted))
            write_npz(path, ids=z['ids'], y=permuted)
            program = ('from pathlib import Path\nimport sys\nfrom adapt_target import predict\n'
                       'predict(Path(sys.argv[1]), 0, 1, 0, sys.argv[2:4], sys.argv[4], 1, None)')
            subprocess.run([sys.executable, '-B', '-c', program, str(folder), receipt['model'],
                            receipt['controls'], receipt['shard']], cwd=EXP/'scripts', check=True)
            for name, raw in before.items():
                self.assertEqual((task/name).read_bytes(), raw)

    def test_replay_rejects_one_byte(self):
        root = self.roots[1]
        command = [sys.executable, '-B', str(EXP/'scripts/freeze_and_score.py'), 'freeze',
                   '--run-pin', common.sha(root/'run.json'), '--joint-pin', common.sha(root/common.FREEZE),
                   '--out', str(root), *self.args]
        for name in ('prepared.json', 'Synthetic0_node/blind_0_1_0/pred.npz'):
            path = root/name
            original = path.read_bytes()
            try:
                path.write_bytes(original[:-1]+bytes([original[-1]^1]))
                result = subprocess.run(command, capture_output=True, text=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('SHA-256 mismatch for '+path.name, result.stderr)
            finally:
                path.write_bytes(original)


if __name__ == '__main__':
    unittest.main(verbosity=2)
