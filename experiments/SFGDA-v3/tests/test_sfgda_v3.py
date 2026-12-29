"""Synthetic R3 tests. Run with python -B, SFGDA_TEST_DUAL_GPU=1 enables the GPU schedule."""
import copy
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from fractions import Fraction as Q

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP/'scripts'))
import common as c
import numpy as np
from scipy.special import expit
import torch

from sfgda.graphs import Graph
from src import model, preprocessing as pp, source_trainer as st, specshift_adapt as ad
from src import decisions as dec, diagnostics as diag
from src.model import SHARED, DUAL, LAST, JK


def graph(i):
    return Graph(i, 3, np.array([[0, 1, 1, 0], [1, 0, 1, 1]]),
                 node_labels=np.array([[i % 3], [i], [i % 2]]))


def attr(i, values):
    return Graph(i, len(values), np.empty((2, 0), dtype=int), node_attributes=np.array(values))


def data():
    return [graph(i) for i in range(20)], np.arange(20) % 2


def fixture():
    g, y = data()
    return st.provider(g, y, SHARED, 0, epochs=1)[0]


class Models(unittest.TestCase):
    def test_capacity_and_streams(self):
        for width in (4, 29):
            for k, a, b in [(SHARED, 128, 284684), (LAST, 128, 116994),
                            (JK, 128, 116994), (DUAL, 256, 368140)]:
                net = model.GIN(width, k, 4)
                self.assertEqual(sum(p.numel() for p in net.parameters()), a*width+b)
                self.assertFalse(any(isinstance(m, torch.nn.Dropout) for m in net.modules()))
                if k == SHARED:
                    self.assertEqual(tuple(net.heads), model.HEADS)
                if k == DUAL:
                    self.assertNotEqual(net.branches[0].encoder.layers[0][0].weight.data_ptr(),
                                        net.branches[1].encoder.layers[0][0].weight.data_ptr())
        self.assertEqual(model.streams(2), (20115, 20216, 20317, 20418))
        for k in range(6):
            ids = np.arange(65)
            expected = torch.randperm(65, generator=torch.Generator().manual_seed(
                20418+1000*k+7)).tolist()
            batches = list(st.batches(ids, 20418, k, 7))
            self.assertEqual(batches, [expected[:32], expected[32:64]])

    def test_source_vocab_and_simple_graph(self):
        spec = pp.fit([graph(0), graph(1)])
        self.assertEqual(spec['vocab_tokens'], [[0, 1]])
        x, edges = pp.encode(graph(21), spec)
        self.assertEqual(edges, ((0, 1),))
        self.assertEqual(x[1, :3].tolist(), [0., 0., 1.])
        np.testing.assert_allclose(x[:, -2:], [[np.log(2), .5], [np.log(2), .5], [0, 0]])
        self.assertRaises(ValueError, pp.validate_spec, dict(spec, labels=[1]))

    def test_attribute_modalities(self):
        spec = pp.fit([attr(0, [[1., 4.], [3., 4.]])], pp.CONTINUOUS)
        self.assertEqual(spec['mean'], [2., 4.])
        self.assertEqual(spec['std'], [1., 1e-6])
        self.assertEqual(pp.encode(attr(7, [[6., 4.]]), spec)[0][0, 0], 4)
        spec = pp.fit([attr(0, [[1, 2], [3, 2]])], pp.INTEGER)
        self.assertEqual(spec['vocab_tokens'], [[1, 3], [2]])
        x = pp.encode(attr(9, [[2, 1], [1, 2]]), spec)[0]
        self.assertEqual(x[:, :-2].tolist(), [[0, 0, 1, 0, 1], [1, 0, 0, 1, 0]])
        self.assertRaises(ValueError, pp.encode, attr(9, [[2., 1.]]), spec)
        self.assertRaises(ValueError, pp.encode, attr(9, [[2]]), spec)

    def test_predeclared_classes(self):
        self.assertEqual(c.registrations(False)['PROTEINS_node'][2], [1, 2])
        self.assertRaises(ValueError, c.registrations, False, 2)
        regs = c.registrations(False, 2, [8, -2])
        self.assertEqual(regs['FRANKENSTEIN_node'][2], [-2, 8])
        self.assertEqual(regs['ogbg-molhiv_edge'][3], pp.INTEGER)
        self.assertNotIn('DD_edge', regs)
        self.assertRaises(ValueError, c.registrations, False, 2, [True, 2])

    def test_export_and_load(self):
        graphs, y = data()
        with tempfile.TemporaryDirectory() as tmp:
            for kind, count, fits in [(SHARED, 15, 6), (DUAL, 11, 12), (LAST, 0, 2), (JK, 0, 2)]:
                bundle, audit = st.provider(graphs, y, kind, 1, epochs=1)
                self.assertEqual(audit['fits'], fits)
                descriptor = bundle.get('calibration_descriptor')
                if count:
                    self.assertEqual(1+sum(len(v) for k, v in descriptor.items() if k != 'pi_s'), count)
                else:
                    self.assertNotIn('calibration_descriptor', bundle)
                path = Path(tmp)/kind
                pin = st.save_bundle(path, bundle)
                net, _ = st.load_bundle(path, pin)
                self.assertTrue(all(bn.running_var.dtype == torch.float64 for bn in net.graph_bns()))
                self.assertFalse(any(p.requires_grad for p in net.parameters()))
                self.assertRaises(ValueError, st.load_bundle, path, '0'*64)
                for attack in ('outer', 'config', 'state', 'descriptor', 'input', 'storage'):
                    bad = copy.deepcopy(bundle)
                    if attack == 'outer':
                        bad['examples'] = torch.zeros(2)
                    elif attack == 'state':
                        bad['model_state_dict']['embedding'] = torch.ones(3)
                    elif attack == 'storage':
                        state = bad['model_state_dict']
                        name = next(iter(state))
                        state[name] = torch.cat([state[name], state[name]])[:len(state[name])]
                    elif attack == 'descriptor':
                        bad.setdefault('calibration_descriptor', {})['extra'] = 1.
                    elif attack == 'input':
                        bad['input_spec']['frequency'] = [1]
                    else:
                        bad['config']['labels'] = [1]
                    if attack != 'outer':
                        bad['sha256_manifest'] = st.manifest(bad)
                    self.assertRaises(ValueError, st.save_bundle, Path(tmp)/'rejected', bad)
                    stream = io.BytesIO()
                    torch.save(bad, stream)
                    path.write_bytes(stream.getvalue())
                    self.assertRaises(ValueError, st.load_bundle, path, c.sha(path))

    def test_phase2_minimal_roster(self):
        g, y = data()
        for prior, size in [('ens6', 11), ('sum3', 15), ('rawprob_sum', 15), ('none', 11)]:
            best = next(key for key in ad.GRID if key[2] == prior)
            options = dict(phase=2, dev_best=best)
            b, _ = st.provider(g, y, SHARED, 3, epochs=1, **options)
            st.validate_bundle(b, **options)
            d = b['calibration_descriptor']
            self.assertEqual(sum(len(v) if type(v) is list else 1 for v in d.values()), size)
            if size == 11:
                self.assertRaises(ValueError, st.validate_bundle, b)
            names = set()
            for k in (SHARED, LAST, JK):
                names.update(ad.variants(k, **options))
            self.assertEqual(names, set(c.PLAN['phase2_confirm_protocol']['evaluated_variants']))
            arrays, _ = ad.adapt(np.ones((7, 6)), SHARED, d, **options)
            self.assertEqual(len(arrays['names']), 7)

    def test_nested_isolation_and_refit(self):
        g, y = data()
        folds = st.outer_folds(y, 303)
        self.assertEqual(len(folds), 5)
        self.assertEqual(sorted(np.concatenate(folds)), list(range(20)))
        seen = []
        orig = st.trajectory

        def trace(graphs, truth, train, val, kind, seed, device, epochs, fold, modality):
            with patch.object(st, 'fit', wraps=pp.fit) as fit, patch.object(st, 'encode', wraps=pp.encode) as encode:
                result = orig(graphs, truth, train, val, kind, seed, device, epochs, fold, modality)
            actual = [g.gid for g in fit.call_args.args[0]]
            self.assertEqual(actual, train.tolist())
            if fold < 5:
                self.assertEqual(np.bincount(y[val]).tolist(), [1, 1])
                self.assertEqual({a.args[0].gid for a in encode.call_args_list},
                                 set(range(20))-set(folds[fold]))
                self.assertFalse(set(actual) & set(val))
                expected = st.inner_split(np.setdiff1d(np.arange(20), folds[fold]), y, 303+1000*(fold+1))
                np.testing.assert_array_equal(expected[1], val)
            else:
                self.assertEqual(actual, list(range(20)))
            seen.append((fold, actual))
            return result

        with patch.object(st, 'trajectory', trace):
            _, audit = st.provider(g[::-1], y[::-1], DUAL, 0, epochs=2)
        self.assertEqual(seen[:6], seen[6:])
        for branch in audit['branches']:
            self.assertEqual(branch['refit_epochs'], sorted(x['epoch'] for x in branch['selected'])[2])
        self.assertEqual(st.median_epoch([10, 2, 5, 4]), 4)
        self.assertRaises(ValueError, st.outer_folds, np.array([0, 0, 1]), 303)
        self.assertEqual(len(st.outer_folds(np.array([0, 0, 1, 1]), 303)), 2)
        tr, val = st.inner_split(np.arange(41), np.array([0]*20+[1]*21), 1303)
        self.assertEqual((len(tr), len(val)), (37, 4))

    def test_full_epoch_budget_and_ties(self):
        g, y = data()
        _, audit = st.provider(g, y, LAST, 0)
        self.assertEqual(audit['selection_epochs'], 100)
        self.assertTrue(1 <= audit['branches'][0]['refit_epochs'] <= 100)
        # With frozen optimization each epoch ties exactly, so epoch one must win.
        with patch.object(torch.optim.Adam, 'step', return_value=None):
            identical = [Graph(i, 2, np.array([[0], [1]]), np.array([[0], [1]])) for i in range(10)]
            # Keep validation logits unchanged even as running BN moments evolve.
            original = model.GIN.forward

            def frozen_eval(net, batch):
                if net.training:
                    return original(net, batch)
                return torch.zeros((batch[-1], 1, 2))

            with patch.object(model.GIN, 'forward', frozen_eval):
                _, audit = st.provider(identical, y[:10], LAST, 0, epochs=3)
            self.assertEqual(audit['branches'][0]['refit_epochs'], 1)

    def test_bcts_profile(self):
        y = np.array([0, 0, 0, 1, 1])
        for x in ([0.]*5, [2, 3, 4, 0, 1], [-.01]*3+[.01]*2, [-2, 1, -1, .3, 1]):
            beta, b, mu0, mu1 = st.fit_bcts(x, y)
            p = expit(beta*np.array(x)+b)
            self.assertLessEqual(abs(p.mean()-y.mean()), 1e-12)
            self.assertAlmostEqual(.6*mu0+.4*mu1, .4, places=12)
            derivative = np.mean((p-y)*x)+1e-4*(beta-1)
            if beta == .05:
                self.assertGreaterEqual(derivative, 0.)
            elif beta == 20.:
                self.assertLessEqual(derivative, 0.)
            else:
                self.assertAlmostEqual(derivative, 0., places=12)
        self.assertEqual(st.fit_bcts(np.ones(5), y)[0], 1.)


class Adaptation(unittest.TestCase):
    def test_rank1_invariance(self):
        a = np.kron(np.eye(3), [[0., .125], [.125, 0.]])
        vals, vecs = np.linalg.eigh(a)
        self.assertEqual(sum(vals == vals[-1]), 3)
        rotation = np.linalg.qr(np.random.default_rng(7).normal(size=(3, 3)))[0]
        rotated = vecs.copy()
        rotated[:, 3:] = vecs[:, 3:] @ rotation
        start = ad.eigenspace_start(a)
        np.testing.assert_allclose(start, np.full(6, np.sqrt(.125/6)), atol=1e-15, rtol=0)
        ref = ad.consensus(a, 'rank1_offdiag')[0]
        with patch.object(np.linalg, 'eigh', return_value=(vals, rotated)):
            np.testing.assert_allclose(ad.eigenspace_start(a), start, atol=1e-15, rtol=0)
            diff = np.max(abs(ref-ad.consensus(a, 'rank1_offdiag')[0]))
        self.assertEqual(diff, 0.)
        print('Tied leading eigenspace MAX_DIFF =', diff, flush=True)

    def test_rank1_box_and_fallback(self):
        x = np.arange(1., 7.)/15
        a = np.outer(x, x)
        np.fill_diagonal(a, 0.)
        np.testing.assert_allclose(ad.rank1_offdiag(a), x, atol=1e-14)
        np.testing.assert_allclose(ad.consensus(a, 'offdiag_rowsum')[0], a.sum(1)/a.sum())
        self.assertAlmostEqual(ad.consensus(a, 'cross_scale')[0][:3].sum(), .5)
        with patch.object(ad, 'rank1_offdiag', return_value=np.zeros(6)):
            w, mode = ad.consensus(a, 'rank1_offdiag')
            self.assertEqual(mode, 'offdiag_rowsum')
            np.testing.assert_allclose(w, a.sum(1)/a.sum())
        for mode in ad.MODES:
            w, fallback = ad.consensus(np.zeros((6, 6)), mode)
            self.assertEqual(fallback, 'uniform')
            np.testing.assert_array_equal(w, ad.UNIFORM)
        x = np.array([[0., 1e-15, 0., 0., 1., 1.]]*3)
        self.assertFalse(ad.equalize(x)[:, :4].any())

    def test_pure_shift_and_low_delta(self):
        y = np.array([0]*2+[1]*8)
        m = np.repeat(np.where(y, 3., -1.)[:, None], 6, axis=1)
        d = dict(pi_s=.5, oof_head_rms_6=[2.]*6,
                 ens6_4scalars=[1., -.5, float(expit(-1)), float(expit(1))])
        p = ad.fixed_probabilities(m, d, 'ens6')
        q, fallback = ad.soft_bbse(p, d, 'ens6')
        self.assertFalse(fallback)
        self.assertAlmostEqual(q, .8, places=14)
        print(f'Pure shift recovered {q:.6f}', flush=True)
        np.testing.assert_array_equal(p[:2], ad.fixed_probabilities(m[:2], d, 'ens6'))
        self.assertEqual(ad.soft_bbse(np.ones(10), d, 'ens6')[0], .95)
        self.assertEqual(ad.soft_bbse(np.zeros(10), d, 'rawprob_sum')[0], .05)
        d['ens6_4scalars'][2:] = [.48, .52]
        self.assertEqual(ad.soft_bbse(p, d, 'ens6'), (.5, True))

    def test_canonical_grid_and_theorem3(self):
        self.assertEqual((len(ad.RANKINGS), len(ad.THRESHOLDS), len(set(ad.GRID))), (7, 21, 147))
        d = fixture()['calibration_descriptor']
        raw = np.random.default_rng(0).normal(size=(20, 6))
        arr, _ = ad.adapt(raw, SHARED, d)
        counts = diag.score_counts(np.arange(20) % 2, arr)
        for rk in ad.RANKINGS:
            keys = [ad.grid_name(rk+t) for t in ad.THRESHOLDS]
            self.assertEqual(len({counts[k][1] for k in keys}), 1)
            self.assertEqual(len({arr['index'][arr['names'].tolist().index(k)] for k in keys}), 1)
        self.assertEqual(diag.wins2(np.array([False, True]), np.array([0., 1e-17])), 2)
        self.assertIsNone(diag.wins2(np.ones(5, bool), np.arange(5)))
        self.assertEqual(ad.quantile(np.array([-3., 1., 2., 10.]), .25), 4.)
        tied, _ = ad.adapt(np.zeros_like(raw), SHARED, d)
        self.assertEqual(diag.score_counts(np.arange(20) % 2, tied)['V3_default'][2:], [20, 20])

    def test_controls_and_single_forward(self):
        g, y = data()
        seen = set()
        for kind in (SHARED, LAST, JK, DUAL):
            bundle, _ = st.provider(g, y, kind, 0, epochs=1)
            net = st.validate_bundle(bundle)
            net.load_state_dict(bundle['model_state_dict'])
            before = [p.detach().clone() for p in net.parameters()]
            with patch.object(net, 'forward', wraps=net.forward) as call:
                arr, audit, times = ad.infer(net, bundle, g, 'cpu')
            self.assertEqual(call.call_count, 3 if kind == LAST else 1)
            seen.update(k for k in arr['names'] if k.startswith('ctrl_'))
            if kind == SHARED:
                names = arr['names'].tolist()
                score = lambda k: arr['ranks'][arr['index'][names.index(k)]]
                np.testing.assert_array_equal(score(ad.RAW), arr['raw'].mean(1))
                np.testing.assert_array_equal(score(ad.EM), score('V3_default'))
                self.assertTrue(1 <= audit['em_steps'] <= 200)
                self.assertTrue(.05 <= audit['em_prior'] <= .95)
                self.assertAlmostEqual(sum(audit['im_weights']), 1.)
                self.assertIn('im_seconds', times)
                for k, key in ad.ALIASES.items():
                    np.testing.assert_array_equal(arr['bits'][names.index(k)],
                                                  arr['bits'][names.index(ad.grid_name(key))])
            if kind == LAST:
                self.assertIn('ttbn_seconds', times)
                self.assertTrue(all(torch.equal(a, b) for a, b in zip(before, net.parameters())))
                norms = [m for m in net.modules() if isinstance(m, model.PopulationBN)]
                self.assertEqual(len(norms), 4)
                batch = model.pack([pp.encode(x, bundle['input_spec']) for x in g])
                inputs = {}
                handles = [m.register_forward_pre_hook(
                    lambda layer, args: inputs.update({layer: args[0].detach()})) for m in norms]
                model.margins(net, batch)
                for h in handles:
                    h.remove()
                for bn in norms:
                    var, mu = torch.var_mean(inputs[bn].double(), dim=0, correction=0)
                    self.assertTrue(torch.equal(mu, bn.running_mean))
                    self.assertTrue(torch.equal(var, bn.running_var))
        self.assertEqual(seen, set(c.PLAN['target_controls']))

    def test_em_and_im_reference(self):
        p = np.array([0., .2, .8, 1.])
        self.assertAlmostEqual(ad.saerens(p, .5)[0], .5)
        x = ad.equalize(np.random.default_rng(77).normal(size=(8, 6)))
        tensor = torch.tensor(x)
        w = torch.full((6,), 1/6, dtype=torch.double, requires_grad=True)
        for _ in range(200):
            pred = torch.sigmoid(tensor@w)
            entropy = lambda p: -(p*p.log()+(1-p)*(1-p).log())
            (entropy(pred.mean())-entropy(pred).mean()).backward()
            with torch.no_grad():
                w *= (.5*w.grad).exp()
                w /= w.sum()
                w.grad.zero_()
        np.testing.assert_allclose(w.detach().numpy(), ad.im_simplex(x), atol=1e-14)


def approval(out, phase=1, codes=None):
    pins = {n: dict.fromkeys(c.raw_paths(c.RAW, n, modality), 'a'*64)
            for n, _, _, modality in c.registrations(False, phase, codes).values()}
    return dict(**c.ID, run_id='run', output=str(out), snapshot=c.snapshot(), phase=phase,
                main_key=c.PLAN['primary_method_default'], raw=pins, official_codes=codes,
                gpu_indices=[0, 1], workers=4,
                actions=['prepare_shards', 'train_source', 'adapt_target', 'freeze'],
                review='PASS', user_authorized=True, controller_approved=True,
                author='author', reviewer='reviewer', controller='controller', runner='runner',
                test_evidence='synthetic only')


class Phase2Approval(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.path = root/'summary.json'
        self.out = root/'run'
        for role in ('score', 'rescore'):
            (root/role).mkdir()
            c.save(root/role/'report.json', {})
        gates = dict.fromkeys(c.PLAN['phase1_release_gate']['predicates_all_true_for_release'], True)
        self.summary = dict(**c.ID, phase=1, synthetic=False, rescored=True,
                            counts=dict(grid=52920, fits=2640), freeze=c.save(root/c.FREEZE, {}),
                            report=c.sha(root/'score/report.json'),
                            decision=dict(status='RELEASE_TO_PHASE2', predicates=gates, V3_DevBest=ad.DEFAULT))
        self.record = dict(approval(self.out, 2, [-2, 8]), dev_best=ad.DEFAULT,
                           phase1_summary=str(self.path), phase1_summary_sha256=c.save(self.path, self.summary))

    def verify(self, record, scoring):
        pins = {}
        if scoring:
            pins = dict(joint_pin='b'*64, run_pin='c'*64)
            record = dict(record, actions=['score', 'rescore', 'verify'], scoring_authorized=True,
                          freeze_sha256=pins['joint_pin'], run_sha256=pins['run_pin'])
        return c.verify_approval(record, 'run', self.out, [0, 1], 4, phase=2, **pins)

    def test_requires_valid_summary_pin(self):
        missing = self.record.copy()
        del missing['phase1_summary_sha256']
        for scoring in (False, True):
            with self.assertRaisesRegex(PermissionError, 'phase1_summary_sha256'):
                self.verify(missing, scoring)
            for pin in (None, 123, [], '', 'a'*63, 'a'*65, 'A'*64, 'g'*64, 'a'*64+'\n'):
                with self.subTest(scoring=scoring, pin=pin), self.assertRaisesRegex(
                        PermissionError, 'phase1_summary_sha256'):
                    self.verify(dict(self.record, phase1_summary_sha256=pin), scoring)

    def test_hold_changed_to_release_under_same_approval(self):
        released = self.path.read_bytes()
        self.summary['decision']['status'] = 'HOLD_DEV_STOP'
        self.summary['decision']['predicates']['g_beat_plain'] = False
        self.path.write_bytes(c.canonical(self.summary))
        record = dict(self.record, phase1_summary_sha256=c.sha(self.path))
        for scoring in (False, True):
            with self.assertRaisesRegex(PermissionError, 'Phase 2 sealed'):
                self.verify(record, scoring)
        self.path.write_bytes(released)
        for scoring in (False, True):
            with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch for summary.json'):
                self.verify(record, scoring)

    def test_pinned_release(self):
        for scoring in (False, True):
            self.assertEqual(self.verify(self.record, scoring), ad.DEFAULT)


class Policy(unittest.TestCase):
    def test_approval_and_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/'run'
            record = approval(out)
            args = ('run', out, [0, 1], 4)
            c.verify_approval(record, *args)
            for val in ([False, True], [0., 1], [0, 0], [None], [], [1, 0], ['0', 1]):
                self.assertRaises(PermissionError, c.verify_approval, dict(record, gpu_indices=val), *args)
            for field in record['snapshot']:
                if 'SFGDA-v3' in field:
                    bad = dict(record, snapshot={**record['snapshot'], field: '0'*64})
                    self.assertRaises(PermissionError, c.verify_approval, bad, *args)
            self.assertRaises(PermissionError, c.external_record, c.EXP/'README.md', c.LOCK['README.md'])
            self.assertRaises(PermissionError, c.verify_approval, record, *args,
                              joint_pin='a'*64, run_pin='b'*64)
            self.assertRaises(PermissionError, c.require_rescored, {'rescored': 'True'})
            self.assertRaises(PermissionError, c.require_rescored, {'rescored': 1})
            c.require_rescored({'rescored': True})

    def test_cli_no_implicit_cpu(self):
        with tempfile.TemporaryDirectory() as tmp:
            cmd = [sys.executable, '-B', str(EXP/'scripts/run_experiment.py'), 'blind', 'test', tmp]
            result = subprocess.run(cmd, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(b'--gpu-indices', result.stderr)
            self.assertNotEqual(subprocess.run(cmd+['--cpu-fixture'], capture_output=True).returncode, 0)

    def test_four_independent_gates(self):
        rows = [{k: dict(accuracy=Q('.70'), roc_auc=Q('.70')) for k in
                 (LAST, JK, DUAL, ad.RAW, dec.FROZEN, ad.EM, ad.IM, dec.MAIN)} for _ in range(6)]
        for r in rows:
            r[dec.MAIN] = dict(accuracy=Q('.715'), roc_auc=Q('.710'))
            r[DUAL]['accuracy'] = r[JK]['accuracy'] = 1
        priors = [dict(pi_s=.1, ens6=.07)]*4
        self.assertTrue(all(dec.predicates(rows, priors).values()))
        for k, gate in [(LAST, 'g_beat_plain'), (ad.RAW, 'g_beat_frozen'),
                        (dec.FROZEN, 'g_beat_frozen'), (ad.EM, 'g_beat_competitors'),
                        (ad.IM, 'g_beat_competitors'), (None, 'g_prior_recovery')]:
            trial = copy.deepcopy(rows)
            p = copy.deepcopy(priors)
            if k:
                trial[0][k]['accuracy'] = 1
            else:
                p[0]['ens6'] = .071
            flags = dec.predicates(trial, p)
            self.assertEqual([k for k in flags if not flags[k]], [gate])
        for rescored in (False, 1, 'True'):
            self.assertRaises(PermissionError, dec.decide, {}, phase=1, synthetic=True,
                              joint_complete=True, rescored=rescored)

    def test_release_and_hold(self):
        results = {}
        for b in dec.DEV:
            metrics = {key: dict(overall=dict(accuracy=Q('.5'), roc_auc=Q('.5')))
                       for key in (LAST, ad.RAW, dec.FROZEN, ad.EM, ad.IM, *map(ad.grid_name, ad.GRID))}
            metrics[dec.MAIN] = metrics[ad.grid_name(ad.DEFAULT)] = dict(
                overall=dict(accuracy=Q('.6'), roc_auc=Q('.55')))
            results[b] = dict(metrics=metrics, prior_mae=dict(pi_s=Q('.15'), ens6=Q('.10')))
        kwargs = dict(phase=1, synthetic=False, joint_complete=True, rescored=True)
        result = dec.decide(results, **kwargs)
        self.assertEqual(result['status'], 'RELEASE_TO_PHASE2')
        self.assertEqual(result['V3_DevBest'], ad.DEFAULT)
        results[dec.DEV[0]]['metrics'][ad.RAW]['overall']['accuracy'] = Q('.61')
        self.assertEqual(dec.decide(results, **kwargs)['status'], 'HOLD_DEV_STOP')
        results[dec.DEV[0]]['metrics'][LAST]['overall']['roc_auc'] = None
        self.assertEqual(dec.decide(results, **kwargs)['reason'], 'missing metric')
        kwargs['joint_complete'] = False
        self.assertRaises(PermissionError, dec.decide, results, **kwargs)

    def test_landlock_forbidden_reads_and_truncate(self):
        with tempfile.TemporaryDirectory() as folder:
            blocked = Path(folder)/'sealed'
            blocked.write_bytes(b'synthetic')
            code = """
import sys, os
sys.path.insert(0, sys.argv[1])
from common import confine
p = sys.argv[2]
confine('test', [], None, [p])
try:
    os.truncate(p, 0)
except PermissionError:
    pass
else:
    raise AssertionError('truncate allowed')
"""
            subprocess.run([sys.executable, '-B', '-c', code, str(EXP/'scripts'), str(blocked)], check=True)
            self.assertEqual(blocked.read_bytes(), b'synthetic')

    def test_exact_selection_and_reporting(self):
        rows = [{ad.grid_name(k): dict(accuracy=Q(1, 2), roc_auc=Q(1, 2)) for k in ad.GRID}
                for _ in range(6)]
        self.assertEqual(dec.select_best(rows), min(ad.GRID))
        rows[0][ad.grid_name(ad.DEFAULT)]['roc_auc'] += Q(1, 10**25)
        self.assertEqual(dec.select_best(rows), ad.DEFAULT)
        rows[5][ad.grid_name(ad.GRID[-1])]['accuracy'] += Q(1, 10**30)
        self.assertEqual(dec.select_best(rows), ad.GRID[-1])
        table = dict(directions={f'{s}→{t}': dict(accuracy=Q(3, 4)) for s, t in dec.PAIRS})
        mock = {b: dict(metrics={dec.MAIN: table, ad.grid_name(ad.DEFAULT): table}) for b in dec.DEV}
        published = {b: {f'{s}→{t}': .5 for s, t in dec.PAIRS} for b in dec.DEV}
        md = diag.comparison_table(mock, ad.DEFAULT, published=published)
        self.assertIn('| USBD |'+' — |'*6, md)
        self.assertIn('| V3 默认 背景胜出方向 |'+' 3/3 |'*4+' — | — |', md)
        self.assertIn('| USBD 原文背景 1→0 |'+' — |'*6, md)
        self.assertEqual(md.splitlines()[13].split('|')[1].strip(), '3→2')

    def test_published_usbd_summary(self):
        def table(acc):
            return dict(directions={f'{s}→{t}': dict(accuracy=Q(acc), roc_auc=Q('.8'))
                                    for s, t in dec.PAIRS})

        best = ad.GRID[0]
        metrics = {dec.MAIN: table('.7'), ad.grid_name(best): table('.8')}
        results = {b: dict(metrics=metrics) for b in dec.DEV}
        lines = diag.comparison_table(results, best, metric='accuracy').splitlines()
        for label in ('USBD', '**相对 USBD**', '**胜出方向**'):
            self.assertIn(f'| {label} |'+' — |'*6, lines)
        self.assertIn('| USBD 原文背景 0→1 | 75.10 | 73.20 | 62.10 | 63.40 | — | — |', lines)
        self.assertIn('| USBD 原文背景 0→2 | 72.00 | 71.90 | 58.00 | 57.70 | — | — |', lines)
        self.assertIn('| USBD 原文背景 0→3 | 65.10 | 64.20 | 67.60 | 69.40 | — | — |', lines)
        self.assertIn('| USBD 原文背景 0→{1,2,3} | 70.73 | 69.77 | 62.57 | 63.50 | — | — |', lines)
        for s, t in dec.PAIRS:
            if s != 0:
                self.assertIn(f'| USBD 原文背景 {s}→{t} |'+' — |'*6, lines)
        self.assertIn('| V3 默认 背景点差 | -0.73 | +0.23 | +7.43 | +6.50 | — | — |', lines)
        self.assertIn('| V3 默认 背景胜出方向 | 1/3 | 1/3 | 3/3 | 3/3 | — | — |', lines)
        self.assertIn('| V3 统一最优 背景胜出方向 | 3/3 | 3/3 | 3/3 | 3/3 | — | — |', lines)
        synthetic = {b: dict(metrics=metrics) for b in dec.SYNTHETIC}
        for data, metric in ((results, 'roc_auc'), (synthetic, 'accuracy')):
            md = diag.comparison_table(data, best, metric=metric)
            self.assertIn('| USBD 原文背景 0→{1,2,3} |'+' — |'*6, md)
            self.assertIn('| V3 默认 背景胜出方向 |'+' — |'*6, md)


class ProcessTests(unittest.TestCase):
    def test_joint_pipeline(self):
        dual = os.environ.get('SFGDA_TEST_DUAL_GPU') == '1'
        args = ['--gpu-indices', '0', '1', '--workers', '4'] if dual else [
            '--cpu-fixture', '--workers', '12']
        with tempfile.TemporaryDirectory() as folder:
            tmp = Path(folder)
            root, raw = tmp/'run', tmp/'run_synthetic'
            subprocess.run([sys.executable, '-B', str(EXP/'scripts/run_experiment.py'), 'synthetic',
                            'test', str(root), *args, '--fixture-epochs', '1'], check=True)
            summary = c.read(root/'summary.json')
            self.assertIs(summary['rescored'], True)
            self.assertEqual(summary['counts'], dict(fits=2640, models=480, cells=360,
                                                      predictions=1440, grid=52920, benchmarks=6))
            self.assertEqual(c.sha(root/'score/report.json'), c.sha(root/'rescore/report.json'))
            self.assertEqual(summary['report'], c.sha(root/'score/report.json'))
            print('Joint', args, summary['counts'], 'rescored=True', summary['report'], flush=True)
            joint = c.read(root/c.FREEZE, summary['freeze'])
            self.assertEqual(len(joint['shifts']), 6)
            self.assertEqual(sum(x.endswith('.txt') for x in joint['audit']['denied']), 24)
            name = 'Synthetic0_node'
            b = root/name
            run = c.read(root/'run.json')
            if dual:
                self.assertEqual(len({x['uuid'] for x in run['physical'].values()}), 2)
                self.assertEqual(len({x['pci'] for x in run['physical'].values()}), 2)
            for key, role in [('inputs', 'prepare_shards'), (c.source(0, 0, SHARED), 'train_source'),
                              (c.blind(0, 1, 0, SHARED), 'adapt_target')]:
                evidence = c.read(b/key/'receipt.json')['audit']
                self.assertEqual(evidence['role'], role)
                self.assertIs(evidence['truncate_protected'], True)
                refused = evidence['denied']
                if role == 'prepare_shards':
                    self.assertIn(str(raw/'sealed'), refused)
                else:
                    self.assertIn(str(raw/'Synthetic0'), refused)
                    self.assertEqual(sum(x.endswith('.txt') for x in refused),
                                     3 if role == 'train_source' else 4)
                    self.assertEqual(sum(x.endswith('.npz') for x in refused), 3)
                    if role == 'adapt_target':
                        self.assertTrue(any(x.endswith('source_diagnostics.json') for x in refused))
                        self.assertTrue(any(x.endswith('.pt') for x in refused))
            for role in ('score', 'rescore'):
                refused = c.read(root/role/'receipt.json')['audit']['denied']
                self.assertIn(str(b/'inputs/0.npz'), refused)
                if role == 'rescore':
                    self.assertIn(str(root/'score/report.json'), refused)
            task = b/c.blind(0, 1, 0, SHARED)
            task.rename(tmp/'original')
            task.mkdir()
            label_path = b/'inputs/1.txt'
            old = label_path.read_bytes()
            label_path.write_bytes(old.translate(bytes.maketrans(b'01', b'10')))
            self.assertNotEqual(old, label_path.read_bytes())
            runner = """
from pathlib import Path
import sys
sys.path.insert(0,sys.argv[1])
from common import raw_dirs, registrations
from adapt_target import predict
predict(Path(sys.argv[2]), raw_dirs(Path(sys.argv[3]), registrations(True)), 'test', 0, 1, 0,
        'specshift_shared', sys.argv[4], sys.argv[5], 0 if sys.argv[6]=='gpu' else None,
        dict(phase=1,dev_best=None))
"""
            subprocess.run([sys.executable, '-B', '-c', runner, str(EXP/'scripts'), str(b),
                            str(raw), c.sha(b/c.source(0, 0, SHARED)/'frozen.pt'),
                            c.sha(b/'inputs/1.npz'), 'gpu' if dual else 'cpu'], check=True)
            for f in ('pred.npz', 'diagnostics.json'):
                self.assertEqual(c.sha(tmp/'original'/f), c.sha(task/f))
            task.rename(tmp/'perturbed')
            (tmp/'original').rename(task)
            label_path.write_bytes(old)
            path = task/'pred.npz'
            payload = path.read_bytes()
            path.write_bytes(bytes([payload[0]^1])+payload[1:])
            verify = subprocess.run([sys.executable, '-B', str(EXP/'scripts/freeze_and_score.py'),
                                     str(root), 'freeze', '--synthetic', '--joint-pin', summary['freeze'],
                                     '--run-pin', c.sha(root/'run.json'), *args], capture_output=True)
            self.assertNotEqual(verify.returncode, 0)
            self.assertIn(b'SHA-256 mismatch for pred.npz', verify.stderr)
            print('Perturbed labels left predictions unchanged. Single-byte tamper rejected.', flush=True)

    @unittest.skipUnless(torch.cuda.device_count() >= 2, 'requires paired CUDA devices')
    def test_gpu_repeatability(self):
        g, y = data()
        for gpu in (0, 1):
            device = f'cuda:{gpu}'
            self.assertIn('4080 SUPER', torch.cuda.get_device_name(gpu))
            for kind in model.TRAINED_MODELS:
                results = []
                for _ in range(2):
                    bundle, diag = st.provider(g, y, kind, 2, device=device, epochs=2)
                    net = st.validate_bundle(bundle)
                    net.load_state_dict(bundle['model_state_dict'])
                    arr, audit, _ = ad.infer(net, bundle, g, device)
                    results.append((st.manifest(bundle), c.canonical(diag), c.canonical(audit),
                                    {k: v.tobytes() for k, v in arr.items()}))
                self.assertEqual(*results)
            print(device, 'four repeated GPU manifests and predictions identical', flush=True)


if __name__ == '__main__':
    unittest.main(verbosity=2)
