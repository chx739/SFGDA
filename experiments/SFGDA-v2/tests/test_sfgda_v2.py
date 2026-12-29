"""R3 §4. Every fixture, restricted output and approval double lives outside the repo."""
import copy
import itertools
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP/'scripts'))
from common import (FAMILIES, MAIN, PAIRS, PLAN, SHUFFLED, VARIANTS, authorize, read,
                    run, save, sha, snapshot, verify_approval)

import numpy as np
from scipy.special import expit, logit
import torch
from torch import nn

from sfgda.graphs import Graph
from sfgda.domain import write_domain
from sfgda.evaluation import read_binary_labels
from src import model as net, p3_gate as gate, source_trainer as trainer
from src.preprocessing import fit, encode, canonicalize, replicate, validate_spec
from src.diagnostics import metrics, prior_audit, residual_audit, oracle_ceiling
from src.decisions import phase1_gate_report, phase2_confirm, decision
from freeze_and_score import verify_release, verify_reports
from run_experiment import freeze_shifts


def graph(i, n, edges=(), label=1):
    return Graph(i, n, np.asarray(edges, dtype=np.int64).reshape(-1, 2).T,
                 np.full((n, 1), label, dtype=np.int64))


def synthetic(count=24):
    return [graph(i, 2+i % 5, [(j, j+1) for j in range(1+i % 5)] if i % 4 else (),
                  label=i % 3) for i in range(count)]


def fixture(root):
    graphs = synthetic(36)
    owners, edges, tokens = [], [], []
    for g in graphs:
        edges.extend(f'{i+len(owners)+1},{j+len(owners)+1}' for i, j in g.edge_index.T)
        owners.extend([str(g.gid+1)] * g.num_nodes)
        tokens.extend(map(str, g.node_labels[:, 0]))
    for key, values in dict(graph_indicator=owners, A=edges, node_labels=tokens,
                            graph_labels=[str(i % 2) for i in range(len(graphs))]).items():
        (root/f'Synthetic_{key}.txt').write_text('\n'.join(values)+'\n')
    parts = [root/'source.npy', root/'target.npy']
    np.save(parts[0], np.arange(24))
    np.save(parts[1], np.arange(35, 23, -1))
    return parts


class Integration(unittest.TestCase):
    def test_dual_gpu_joint_freeze(self):
        with tempfile.TemporaryDirectory() as directory:
            d = Path(directory)
            parts = fixture(d)
            root = d/'run'
            gpus = ['--gpu-indices', 0, 1] if torch.cuda.device_count() >= 2 else []
            run('run_experiment', d, 'synthetic', 'pair', root, '--workers', 12,
                '--synthetic-parts', *parts, *gpus)
            joint = read(root/'BLIND FREEZE.json')
            self.assertEqual(set(joint['shifts']), {'Synthetic_node', 'Synthetic_edge'})
            self.assertEqual(joint['status'], 'BLIND FREEZE')
            for i, shift in enumerate(('node', 'edge')):
                member = joint['shifts'][f'Synthetic_{shift}']
                self.assertEqual(member['total_fits'], 40)
                self.assertEqual(member['fits']['v2'], 8)
                self.assertEqual(member['plan']['gpu_index'], i if gpus else None)
                self.assertEqual(len(member['costs']), sum(map(len, FAMILIES.values())))
            report = root/'score'/'report.json'
            second = root/'rescore'/'report.json'
            self.assertEqual(report.read_bytes(), second.read_bytes())
            summary = read(root/'summary.json')
            self.assertIs(summary['rescored'], True)
            self.assertFalse(summary['phase1_gate_report']['passed'])
            self.assertEqual(summary['fits'], 80)
            results = read(report)['results']
            for name, value in results.items():
                row = value['cells'][0]
                self.assertEqual(set(row['metrics']), set(VARIANTS) |
                                 {'plain_var', 'plain_both', 'inv_copy4', 'mean_only'})
                self.assertEqual(set(row['shuffled']), set(map(str, range(100, 105))))
                for k, v in row['metrics'][SHUFFLED].items():
                    self.assertAlmostEqual(v, np.mean([q[k] for q in row['shuffled'].values()]))
                self.assertLess(row['diagnostics']['inv_max_drift'], 1e-6)
                self.assertEqual(row['diagnostics']['inv_flip_rate'], 0.)
            record = read(root/'run.json')
            bad = copy.deepcopy(record)
            del bad['shifts']['Synthetic_edge']
            with self.assertRaises(ValueError):
                verify_release(root, bad, sha(root/'run.json'), None)
            cmd = [sys.executable, '-B', str(EXP/'scripts/freeze_and_score.py'), str(root),
                   'score', '--run-pin', sha(root/'run.json')]
            attempt = subprocess.run(cmd, capture_output=True)
            self.assertNotEqual(attempt.returncode, 0)
            self.assertIn(b'missing joint release', attempt.stderr)
            second.write_bytes(second.read_bytes()+b' ')
            with self.assertRaises(ValueError):
                verify_reports(root, record, summary['freeze'], joint)
            path = root/'Synthetic_node'/'blind_0_1_0_v2'/'frozen'/'inv_copy4.npz'
            path.write_bytes(path.read_bytes()+b' ')
            with self.assertRaises(ValueError):
                verify_release(root, record, sha(root/'run.json'), None)


class ReadoutTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(27)
        self.graphs = [graph(0, 1), graph(1, 3), graph(2, 5, [(0, 1), (1, 0), (1, 1)], 3)]
        self.spec = fit(self.graphs)
        self.items = [encode(g, self.spec) for g in self.graphs]
        self.batch = net.pack(self.items)

    def test_input_contract(self):
        self.assertEqual(self.spec, dict(vocab_tokens=[1, 3], input_dim=5,
                                        has_node_attributes=False, degree_feature_dim=2))
        self.assertEqual(canonicalize(self.graphs[1])[1].shape, (2, 0))
        self.assertEqual(self.items[2][1], ((0, 1),))
        np.testing.assert_allclose(self.items[2][0][:, -2:], [[math.log(2), .5]]*2 + [[0, 0]]*3)
        np.testing.assert_array_equal(encode(graph(4, 1, label=9), self.spec)[0], [[0, 0, 1, 0, 0]])
        with self.assertRaises(ValueError):
            graph(0, 0)
        with self.assertRaises(ValueError):
            canonicalize(SimpleNamespace(num_nodes=0))
        with self.assertRaises(ValueError):
            net.pack([(torch.empty(0, 5), ())])
        for field, value in [('input_dim', 5.), ('vocab_tokens', [True, 3]),
                             ('has_node_attributes', 0), ('degree_feature_dim', 2.0)]:
            with self.assertRaises(ValueError):
                validate_spec(dict(self.spec, **{field: value}))

    def test_counts_and_jk(self):
        def count(module):
            return sum(p.numel() for p in module.parameters() if p.requires_grad)
        for width in (4, 9, 23):
            for kind in trainer.HEADS:
                if kind == 'joint':
                    continue
                model = trainer.network(width, kind)
                self.assertEqual(count(model.layers), 128*width + 83456)
                self.assertEqual(count(model.ext), 33538)
                self.assertEqual(count(model), 128*width + (116994 if kind == 'plain' else 183428))
                if model.inv:
                    self.assertEqual(count(model)-count(model.ext)-count(model.layers), 66434)
                    self.assertIsInstance(model.inv.norm, nn.BatchNorm1d if kind in
                                          ('inv_bn', 'sum2_bn') else nn.LayerNorm)
                    if kind.startswith('sum2'):
                        self.assertIsNone(model.inv.first.bias)
                        self.assertEqual(model.inv.first.out_features, 256)
        model = net.ScaleDecoupledGIN(5, jk_fixed=True).eval()
        states = []
        for layer in model.layers:
            layer.register_forward_hook(lambda mod, args, h: states.append(h))
        h = model.encode_nodes(self.batch)
        torch.testing.assert_close(h, sum(states)/3, atol=0, rtol=0)

    @torch.no_grad()
    def test_copy_invariance_negatives_ties_and_degeneracy(self):
        model = net.ScaleDecoupledGIN(5).eval()
        for tie in (False, True):
            if tie:
                model.attention.zero_()
            ext, inv = model.branches(self.batch)
            for k in (1, 2, 4):
                b = net.pack([replicate(x, k) for x in self.items])
                self.assertEqual(b[-1], 3)
                self.assertEqual(b[1].shape[1], 2*k)
                other, new = model.branches(b)
                self.assertLess(float(abs(inv-new).max()), 1e-6)
                if k > 1:
                    self.assertGreater(float(abs(ext-other).max()), 1e-5)
        h = -torch.arange(1, 385).view(3, 128).float()
        pool = net.invariant_pool(h, torch.zeros(3, dtype=torch.long), 1, model.attention)
        self.assertTrue(torch.equal(pool[0, 256:], h[0]))
        self.assertTrue(torch.equal(pool[0, :128], pool[0, 128:256]))
        for p in model.inv.parameters():
            p.zero_()
        for k in (1, 2, 4):
            b = net.pack([replicate(x, k) for x in self.items])
            self.assertTrue(torch.equal(model.branches(b)[1], torch.zeros(3, 2)))

    @torch.no_grad()
    def test_homogeneous_ray_and_drift(self):
        head = net.Head(128, 128, True).eval().double()
        head.first.bias.zero_()
        head.second.bias.zero_()
        s = torch.randn(2, 128, dtype=torch.float64)
        torch.testing.assert_close(head(s), head(4*s), atol=1e-14, rtol=0.)
        head.norm.bias.fill_(-.3)
        self.assertGreater(float(abs(head(s)-head(4*s)).max()), .001)

    def test_dilution_tight_and_bridge(self):
        def pool(h, a):
            return net.invariant_pool(h, torch.zeros(len(h), dtype=torch.long), 1, a)[0].chunk(3)
        a = torch.zeros(128, dtype=torch.double)
        a[0] = math.sqrt(128)
        for delta in (.25, 2., 8.):
            motif = torch.full((2, 128), -1., dtype=torch.double)
            background = torch.full((5, 128), -1.-delta, dtype=torch.double)
            for tight in (True, False):
                if not tight:
                    motif[0, 0] += .2
                u, v, z = pool(torch.cat((motif, background)), a)
                x, y, w = pool(motif, a)
                torch.testing.assert_close(u-x, 5/7*(background.mean(0)-x))
                torch.testing.assert_close(z, w)
                bound = 5*math.exp(-delta)/(2+5*math.exp(-delta))*torch.cdist(motif, background).max()
                self.assertLessEqual(float((v-y).norm()-bound), 1e-12)
                if tight:
                    self.assertAlmostEqual(float((v-y).norm()), float(bound), places=12)
        # Actual GIN states on a path with the singleton motif joined to its background.
        model = net.ScaleDecoupledGIN(5).eval().double()
        def states(g):
            x, edges = encode(g, self.spec)
            return model.encode_nodes(net.pack([(x.double(), edges)])).detach()
        one = states(graph(0, 1))
        # Distinguish the two ends via a different token at the background end.
        g = graph(1, 3, [(0, 1), (1, 2)])
        g.node_labels[-1] = 3
        joined = states(g)
        diff = joined[:1]-joined[1:]
        a = torch.linalg.lstsq(diff, torch.full((2,), math.sqrt(128), dtype=torch.double),
                               driver='gels').solution
        boundary = (pool(joined[:1], a)[1]-pool(one, a)[1]).norm()
        self.assertGreater(float(boundary), 0.)
        self.assertLessEqual(float((pool(joined, a)[1]-pool(one, a)[1]).norm()),
                             float(boundary + 2/(math.e+2)*diff.norm(dim=1).max()) + 1e-12)

    @torch.no_grad()
    def test_population_buffers_and_single_forward(self):
        for kind in ('v2', 'sum2_ln', 'sum2_bn', 'inv_bn'):
            model = trainer.network(5, kind).eval()
            before = copy.deepcopy(model.layers.state_dict())
            a, b = model.readouts(self.batch)
            net.recompute_graph_bn_moments(model, self.batch)
            for key, value in model.layers.state_dict().items():
                self.assertTrue(torch.equal(value, before[key]))
            for head, x in [(model.ext, a), (model.inv, b)]:
                if isinstance(head.norm, nn.BatchNorm1d):
                    torch.testing.assert_close(head.norm.running_mean, x.double().mean(0))
                    torch.testing.assert_close(head.norm.running_var, x.double().var(0, correction=0))
            state = copy.deepcopy(model.state_dict())
            with patch.object(model, 'encode_nodes', wraps=model.encode_nodes) as call:
                m = model.margins(self.batch)
                self.assertEqual(call.call_count, 1)
            for k in ('var', 'both'):
                torch.testing.assert_close(m[k], m['0'], rtol=0, atol=0)
            self.assertTrue(torch.equal(m['0'], m['inv']+m['ext_only']))
            for k, v in state.items():
                self.assertTrue(torch.equal(v, model.state_dict()[k]))
            self.assertTrue(torch.isfinite(model.margins(net.pack(self.items[:1]))['both']).all())

    def test_covariance_decomposition_and_relu_flip(self):
        source = np.array([[1, 3], [4, 2], [5, 6], [1, 0]], dtype=float)
        target = np.array([[2, 5], [3, 6], [6, 3], [4, 0], [3, 1]], dtype=float)
        ps, pt = .25, .6
        s0, s1 = source[:3].mean(0), source[3:].mean(0)
        t0, t1 = target[:2].mean(0), target[2:].mean(0)
        np.testing.assert_allclose(target.mean(0)-source.mean(0),
            (1-ps)*(t0-s0)+ps*(t1-s1)+(pt-ps)*(t1-t0), atol=1e-12, rtol=0)
        def cov(x):
            return np.cov(x.T, bias=True)
        np.testing.assert_allclose(cov(target), (1-pt)*cov(target[:2])+pt*cov(target[2:])
                                   +pt*(1-pt)*np.outer(t1-t0, t1-t0), atol=1e-12, rtol=0)
        def variance(p, v1):
            return (1-p)*.25 + p*v1 + p*(1-p)*4
        self.assertEqual(variance(.5, .25), 1.25)
        self.assertEqual(variance(.25, .25), 1.)
        self.assertGreater(variance(.25, 4.), variance(.5, .25))
        self.assertGreater(variance(.5, 4.), variance(.25, 4.))
        bn = nn.BatchNorm1d(1).double()
        bn.bias.data.fill_(-.47)
        values = [net.normalize_graph(torch.tensor([1.5], dtype=torch.double), bn, torch.ones(1),
                                     torch.tensor([v], dtype=torch.double)) for v in (1.25, 1.)]
        self.assertLess(values[0].item(), 0)
        self.assertGreater(values[1].item(), 0)
        self.assertEqual(values[0].relu().item(), 0.)
        self.assertAlmostEqual(values[1].relu().item(), .03, places=5)


def arms(base, inv, var=None, both=None):
    return {'0': base, 'inv': inv, 'var': base if var is None else var,
            'both': base if both is None else both}


class GateTests(unittest.TestCase):
    def test_exhaustive_finite_identities(self):
        for n in range(1, 5):
            y = np.array(list(itertools.product((0, 1), repeat=n)))
            scores = np.array(list(itertools.product((-1., 0., 1.), repeat=n)))
            kernels = (scores[:, :, None] > scores[:, None, :]).astype(float)
            kernels += .5*(scores[:, :, None] == scores[:, None, :])
            wins = np.einsum('yi,sij,yj->sy', y, kernels, 1-y)
            accuracy = ((scores[:, None, :] >= 0) == y).mean(axis=2)
            for i, score in enumerate(scores):
                np.testing.assert_allclose(gate.midrank(score), kernels[i].mean(1), atol=0, rtol=0)
                pairs = [gate.projections(score, other) for other in scores]
                d, r = (np.array(x) for x in zip(*pairs))
                np.testing.assert_allclose(r.sum(1), 0., atol=5e-16)
                np.testing.assert_allclose(d @ (2*y.T-1)/n, accuracy-accuracy[i], atol=5e-16, rtol=0)
                np.testing.assert_allclose(r @ y.T/n, (wins-wins[i])/n**2, atol=5e-16, rtol=0)
                for label in (y[0], y[-1]):
                    self.assertEqual(gate.paired_gains(label, d[0], r[0])[1], 0)

    def test_twenty_graph_negative_auc_counterexample(self):
        eta = np.r_[.65, .35, [.825]*9, [.175]*9]
        h = logit(eta)
        b = h.copy()
        b[:2] = b[1::-1]
        m = arms(b, h)
        choice = gate.select(m, h)
        self.assertEqual(choice.arm, 'inv')
        self.assertEqual(choice.profile.mle, .5)
        np.testing.assert_equal(choice.profile.priors[[0, -1]], [.16, .84])
        self.assertTrue(min(choice.bounds['inv']) > 0)
        np.testing.assert_allclose(gate.posterior(h, .5), eta, atol=1e-15)
        worlds = np.zeros((3, 20), int)
        worlds[0, [0, *range(2, 11)]] = 1
        worlds[1, 1] = 1
        worlds[2, 1:] = 1
        prob = np.array([.65, .175, .175])
        np.testing.assert_allclose(prob @ worlds, eta)
        auc = [metrics(y, h)['roc_auc'] - metrics(y, b)['roc_auc'] for y in worlds]
        np.testing.assert_allclose(auc, [.01, -1/19, -1/19])
        self.assertAlmostEqual(prob @ auc, .0065-.35/19)
        self.assertAlmostEqual(100*(prob @ auc), -1.19, places=2)
        d, r = gate.projections(b, h)
        self.assertAlmostEqual(prob @ [gate.paired_gains(y, d, r)[1] for y in worlds], .00075)

    def test_tight_bounds_and_choice(self):
        d, r = gate.projections([1, -1], [-1, 1])
        p = np.array([.3, .7])
        eta = p-.05*np.sign(d)
        np.testing.assert_allclose(gate.lower_bounds(p, d, r), gate.paired_gains(eta, d, r),
                                   atol=1e-15, rtol=0)
        for w in [d, r]:
            self.assertAlmostEqual(abs((eta-p) @ w) / abs(w).sum(), .05)
        self.assertEqual(gate.choose({'both': (1., 1.), 'var': (1., 1.), 'inv': (1., 1.)}), 'inv')
        self.assertEqual(gate.choose({'inv': (1., 1.), 'var': (1., 2.)}), 'var')
        self.assertEqual(gate.choose({'inv': (1., 1.), 'var': (1., 2.)}, True), 'inv')
        self.assertEqual(gate.choose({'both': (1e-12, 1.), 'var': (1., 1e-12)}), '0')
        self.assertEqual(gate.choose({'inv': (1., -1.)}, True), 'inv')

    def test_profile_extremes_and_controls(self):
        h = np.array([-1000., 1000.])
        self.assertTrue(np.isfinite(gate.profile(h).scores).all())
        np.testing.assert_equal(gate.posterior(h, [0., 1.]), [[0., 0.], [1., 1.]])
        for x in (np.zeros(10), np.full(10, .001), np.full(10, -1.), np.full(10, 1000.)):
            decision = gate.select(arms(-x, x), x)
            self.assertTrue(decision.profile.endpoint)
            self.assertEqual(decision.arm, '0')
            np.testing.assert_array_equal(decision.margin, -x)
            self.assertEqual(decision.profile.scores[0], 0.)
            self.assertEqual(decision.profile.scores[-1], x.sum())
            for v in ('ctrl_p3_direct_h', 'ctrl_p3_mle_point'):
                self.assertEqual(gate.select(arms(-x, x), x, v).arm, '0')
        self.assertEqual(gate.profile(np.zeros(10)).mle, 0.)
        small = np.array([-.6, .6])
        m = arms(-small, small)
        self.assertEqual(gate.select(m, small).arm, '0')
        self.assertEqual(gate.select(m, small, 'ctrl_p3_fixed_prior').arm, 'inv')
        point = gate.select(m, small, 'ctrl_p3_mle_point')
        np.testing.assert_array_equal(point.profile.priors[[0, -1]], [0., 1.])
        self.assertEqual(point.profile.mle, .5)
        self.assertEqual(point.arm, '0')
        self.assertEqual(point.reasons['inv'], 'endpoint')
        np.testing.assert_array_equal(point.margin, m['0'])

        # An asymmetric interior profile separates the MLE from the fixed .5 prior.
        interior = np.r_[np.tile(small, 28), .6]
        m = arms(-interior, interior)
        full = gate.select(m, interior)
        point = gate.select(m, interior, 'ctrl_p3_mle_point')
        self.assertFalse(full.profile.endpoint)
        self.assertGreater(len(full.profile.priors), 1)
        self.assertEqual(full.profile.mle, .53)
        np.testing.assert_array_equal(point.profile.priors, [full.profile.mle])
        self.assertEqual(full.arm, '0')
        self.assertEqual(point.arm, 'inv')
        np.testing.assert_array_equal(point.margin, m['inv'])
        h = np.tile(h, 20)
        m = arms(-h, h, h, h)
        self.assertEqual(gate.select(m, h, 'ref_plain_p3').arm, 'var')
        np.testing.assert_equal(gate.select(m, h, 'ctrl_p3_direct_h').margin, h)
        for seed in gate.SHUFFLES:
            q = gate.select(m, h, 'ctrl_p3_shuffled_h', shuffle_seed=seed)
            np.testing.assert_equal(q.profile.scores, gate.profile(h).scores)
            self.assertEqual(q.arm, gate.select(m, np.random.default_rng(seed).permutation(h)).arm)
        # Pure threshold shift with unchanged ranks. Only no-rank-guard allows it.
        b = h-1100.
        self.assertEqual(gate.select(arms(b, h), h).arm, '0')
        self.assertEqual(gate.select(arms(b, h), h, 'ctrl_p3_no_rank_guard').arm, 'inv')

    def test_response_design_and_order(self):
        m = arms(np.array([-3.]), np.array([1.]), np.array([-1.]), np.array([2.]))
        for mode, expected in [('full', [-3, 4, 2, 3, 3, 1, 1, 2]), ('plain', [-3, 2, 3, 3, 1, 2]),
                               ('signed', [-3, 4, 2, 3]), ('m0', [-3, 3])]:
            np.testing.assert_array_equal(gate.features(m, mode), [expected])
        h = np.random.default_rng(5).normal(size=200)
        ids = np.arange(200)
        ix = np.random.default_rng(0).permutation(ids)
        for v in (MAIN, SHUFFLED):
            a = gate.select(arms(-h, h), h, v, ids=ids, shuffle_seed=100)
            b = gate.select(arms(-h[ix], h[ix]), h[ix], v, ids=ix, shuffle_seed=100)
            np.testing.assert_array_equal(a.profile.scores, b.profile.scores)
            self.assertEqual(a.bounds, b.bounds)
            np.testing.assert_array_equal(a.margin[ix], b.margin)
        self.assertEqual(gate.select(arms(h, -h), h, 'ctrl_p3_m0_only').arm, '0')

    def test_oof_groups_and_ridge(self):
        gs = synthetic(23)[::-1]
        splits = list(gate.oof_splits(gs))
        self.assertEqual(len(splits), 6)
        for axis, fn in enumerate((lambda g: g.num_nodes, lambda g: len(canonicalize(g)[0]))):
            group = splits[axis*3:axis*3+3]
            self.assertEqual([len(v) for _, v in group], [8, 8, 7])
            self.assertEqual([gs[i].gid for _, held in group for i in held],
                             [g.gid for g in sorted(gs, key=lambda g: (fn(g), g.gid))])
            for train, held in group:
                self.assertFalse(set(train) & set(held))
        x = np.array([[1., 2.], [-3., 4.], [2., 5.], [1., 1.]])
        y = np.array([1, 0, 1, 1])
        head = gate.fit_head(x, y, 'm0')
        self.assertEqual(head, gate.fit_head(x, y, 'm0'))
        p = expit(x @ head['weights']+head['intercept'])
        derivative = (p-y)*(.5/np.bincount(y)[y])
        self.assertAlmostEqual(derivative.sum(), 0., places=5)
        np.testing.assert_allclose(x.T @ derivative + .01*np.array(head['weights']), 0., atol=1e-5)
        self.assertEqual(gate.fit_head(x*0, y, 'm0')['weights'], [0., 0.])
        with self.assertRaises(ValueError):
            gate.fit_head(x, np.zeros(4), 'm0')
        with patch.object(gate, 'minimize', return_value=SimpleNamespace(success=False, message='fail')):
            with self.assertRaises(RuntimeError):
                gate.fit_head(x, y, 'm0')
        for bad in (float('nan'), float('inf'), -float('inf')):
            with self.assertRaises(ValueError):
                gate.profile([bad])
            with self.assertRaises(ValueError):
                gate.select(arms([0], [bad]), [0])
            with self.assertRaises(ValueError):
                gate.fit_head([[bad, 1], [1, 0]], [0, 1], 'm0')

    def test_prior_hull_residuals_and_score_extremes(self):
        h = np.r_[[4.]*10, [-4.]*10, 0.]
        y = np.r_[[1]*10, [0]*11]
        profile = gate.profile(h)
        audit = prior_audit(y, profile)
        self.assertTrue(audit['hull'])
        self.assertFalse(audit['discrete'])
        self.assertGreater(audit['nearest'], 0)
        vacuous = residual_audit(y, arms(h, h), h, profile, '0')
        self.assertEqual(vacuous['epsilon_obs_all'], 'NA')
        self.assertEqual(vacuous['realized']['var']['d'], 'NA')
        audit = residual_audit(y, arms(-h, h), h, gate.profile(h*0), '0')
        self.assertEqual(audit['epsilon_obs_all'], 'NA')
        self.assertEqual(audit['epsilon_obs_selected'], 'NA')
        self.assertAlmostEqual(audit['realized']['inv']['d']['n_eff'], 20)
        self.assertAlmostEqual(audit['realized']['inv']['r']['n_eff'], 20)
        m = np.array([-1001., -1000., 1000., 1001.])
        y = np.array([0, 1, 0, 1])
        result = metrics(y, m)
        self.assertEqual(result['roc_auc'], .75)
        self.assertEqual(result['nll'], 500.)
        self.assertEqual(result['ece'], .5)
        self.assertEqual(oracle_ceiling(y, m), .75)
        self.assertEqual(oracle_ceiling(y, m*0), .5)
        self.assertEqual(metrics([0, 1], [-1e-20, 0.])['accuracy'], 1.)
        self.assertAlmostEqual(metrics([0, 1], [logit(.2), logit(.8)])['ece'], .2)


class StressTests(unittest.TestCase):
    @staticmethod
    def draw(seed, pi):
        rng = np.random.default_rng(seed)
        y = (rng.random(200) < pi).astype(int)
        return rng, y, rng.normal(2*y-1, 1.)

    def test_prior_shift_and_extrapolation(self):
        from collections import Counter
        counts = Counter()
        for pi in (.25, .33, .5, .67, .75):
            for seed in range(20):
                rng, y, x = self.draw(seed, pi)
                h = 2*x
                noise = rng.normal(size=200)
                for scale in (1.5, 2., 3., 4.):
                    # Scale-sensitive nuisance destroys ordering. The second arm removes it.
                    base = x + scale*noise
                    good = gate.select(arms(base, x), h)
                    counts['beneficial_selected'] += int(good.arm == 'inv')
                    # Replacing a population mean also erases the prior-induced component.
                    frozen = h + logit(pi)
                    recentered = h - h.mean() + .1*scale*noise
                    harmful = gate.select(arms(frozen, recentered), h)
                    if np.mean((frozen >= 0) == y) > np.mean((recentered >= 0) == y):
                        counts['harmful'] += 1
                        counts['harmful_rejected'] += int(harmful.arm == '0')
                    # Extrapolation: test a misspecified, increasingly overconfident response.
                    bad = gate.select(arms(frozen, recentered), scale*recentered)
                    reason = bad.reasons['inv']
                    loss = np.mean((frozen >= 0) == y)-np.mean((bad.margin >= 0) == y)
                    counts['extrapolation_'+reason] += 1
                    counts['extrapolation_failure'] += int(loss > 0)
        print('Prior stress', dict(counts))
        self.assertGreaterEqual(counts['beneficial_selected'], 380)
        self.assertGreater(counts['harmful'], 200)
        self.assertGreaterEqual(counts['harmful_rejected'], .98*counts['harmful'])
        self.assertGreater(counts['extrapolation_failure'], 0)
        self.assertEqual(sum(counts['extrapolation_'+reason] for reason in
                             ('endpoint', 'zero_difference', 'accuracy', 'pair', 'eligible')), 400)
        # The true expected improvement is positive but below the .05 penalty.
        h = np.r_[[-8.]*99, -.1, .1, [8.]*99]
        base = h.copy()
        base[[99, 100]] *= -1
        gains = gate.paired_gains(expit(h), *gate.projections(base, h))
        self.assertGreater(min(gains), 0)
        small = gate.select(arms(base, h), h)
        self.assertEqual(small.arm, '0')
        self.assertLess(max(small.bounds['inv']), 0)

    def test_null_shift(self):
        fallback, losses = 0, []
        for seed in range(20):
            rng, y, x = self.draw(seed, .5)
            b, c = x+rng.normal(0, .3, (2, 200))
            h = 2*x
            self.assertEqual(gate.select(arms(b, b), h).arm, '0')
            choice = gate.select(arms(b, c), h)
            fallback += choice.arm == '0'
            losses.append(100*(np.mean((b >= 0) == y)-np.mean((choice.margin >= 0) == y)))
        print('Null fallback', fallback/20, 'mean and worst loss in points', np.mean(losses), max(losses))
        self.assertGreaterEqual(fallback/20, .8)
        self.assertLessEqual(np.mean(losses), .1)

    def test_two_world_reversal(self):
        h = np.tile([-9., 9.], 100)
        b = h.copy()
        b[:80] *= -1
        m = arms(b, h)
        decisions, regrets = [], []
        for y in ((b >= 0).astype(int), (h >= 0).astype(int)):
            choice = gate.select(m, h)
            decisions.append(choice.margin)
            regrets.append(np.mean((choice.margin >= 0) != y))
        np.testing.assert_array_equal(*decisions)
        self.assertEqual(sum(regrets), np.mean((b >= 0) != (h >= 0)))
        self.assertEqual(choice.arm, 'inv')
        audit = residual_audit((b >= 0).astype(int), m, h, choice.profile, choice.arm)
        self.assertGreater(audit['epsilon_obs_selected'], gate.EPS)
        self.assertGreater(audit['epsilon_obs_all'], gate.EPS)
        self.assertGreater(audit['realized']['inv']['d']['mle']['absolute'], gate.EPS)


class ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.graphs = synthetic()
        cls.y = np.arange(24) % 2
        cls.packages, cls.audit = trainer.provider(cls.graphs, cls.y, 'v2', 0, epochs=2)

    def test_default_100_epoch_fit_and_checkpoint_reuse(self):
        with patch.object(trainer, 'fit_once', wraps=trainer.fit_once) as fits, \
                patch.object(trainer, 'recompute_graph_bn_moments',
                             wraps=net.recompute_graph_bn_moments) as recompute:
            packages, log = trainer.provider(self.graphs, self.y, 'v2', 1)
        self.assertEqual(fits.call_count, 8)
        self.assertEqual(recompute.call_count, 7)
        self.assertEqual([call.args[-1] for call in fits.call_args_list], [True]*7 + [False])
        self.assertEqual([call.args[-2] for call in fits.call_args_list[:7]], [100]*7)
        for i, (rest, held) in enumerate(gate.oof_splits(self.graphs)):
            self.assertEqual(recompute.call_args_list[i].args[1][-1], len(rest))
            self.assertEqual(len(held)+len(rest), len(self.graphs))
        self.assertEqual(log['trajectories'][-2]['best'], fits.call_args_list[-1].args[-2])
        self.assertEqual(recompute.call_args_list[-1].args[1][-1], len(self.graphs))
        self.assertEqual(packages['frozen']['model_state_dict']['ext.norm.running_var'].dtype,
                         torch.float64)

    def test_budget_and_task_reset(self):
        self.assertEqual(self.audit['fits'], 8)
        self.assertEqual(self.audit['oof_rows'], 48)
        self.assertEqual(set(self.packages), {'frozen', 'full', 'signed', 'm0'})
        self.assertNotIn('p3_head', self.packages['frozen'])
        for mode in ('full', 'signed', 'm0'):
            self.assertEqual(len(self.packages[mode]['p3_head']['weights']), gate.MODES[mode])
        trajectories = self.audit['trajectories']
        self.assertTrue(all(item['reused_validation'] for item in trajectories[:6]))
        self.assertEqual(trajectories[-2]['best'], trajectories[-1]['epochs'])
        self.assertEqual([len(ix) for ix in trainer.batches(np.arange(33))], [32])
        self.assertEqual([len(ix) for ix in trainer.batches(np.arange(34))], [32, 2])
        trainer.provider(self.graphs, self.y, 'no_aux', 3, epochs=1)
        torch.rand(50)
        again, audit = trainer.provider(self.graphs, self.y, 'v2', 0, epochs=2)
        self.assertEqual(audit, self.audit)
        for mode in again:
            self.assertEqual(trainer.manifest(again[mode]), trainer.manifest(self.packages[mode]))
        with self.assertRaises(ValueError):
            trainer.provider(self.graphs, np.ones(24), 'v2', 0, epochs=1)

    def test_reject_unlisted_fields_and_storage_on_save_and_load(self):
        def mutate(bundle, case):
            state = bundle['model_state_dict']
            key = 'ext.first.weight'
            if case == 'outer':
                bundle['source_prior'] = .4
            if case == 'state':
                state['cache'] = torch.zeros(1)
            if case == 'config':
                bundle['config']['seed'] = False
            if case == 'spec':
                bundle['input_spec']['prototype'] = [1]
            if case == 'head':
                bundle['p3_head']['folds'] = []
            if case == 'head_size':
                bundle['p3_head']['weights'].append(.0)
            if case == 'head_scalar':
                bundle['p3_head']['weights'][0] = True
            if case == 'mode':
                bundle['p3_head']['feature_mode'] = 'plain'
            if case == 'nonfinite':
                state[key][0, 0] = torch.inf
            if case == 'dtype':
                state[key] = state[key].double()
            if case == 'shape':
                state[key] = state[key].flatten()
            if case == 'attachment':
                state[key].source = 'hidden'
            if case == 'storage':
                state[key] = torch.zeros(129, 128)[:128]
            if case == 'negative_var':
                state['ext.norm.running_var'][0] = -1
            if case == 'extra_head':
                bundle['config']['mode'] = 'frozen'
            if case != 'manifest':
                bundle['sha256_manifest'] = trainer.manifest(bundle)
            else:
                bundle['sha256_manifest'] = 'a'*64

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'model.pt'
            for case in ('outer', 'state', 'config', 'spec', 'head', 'head_size', 'head_scalar',
                         'mode', 'nonfinite', 'dtype', 'shape', 'attachment', 'storage', 'negative_var',
                         'extra_head', 'manifest'):
                with self.subTest(case=case):
                    bundle = copy.deepcopy(self.packages['full'])
                    mutate(bundle, case)
                    with self.assertRaises(ValueError):
                        trainer.save_bundle(path, bundle)
                    torch.save(bundle, path)
                    with self.assertRaises(ValueError):
                        trainer.load_bundle(path, sha(path))
                    path.unlink()
            pin = trainer.save_bundle(path, self.packages['full'])
            model, _ = trainer.load_bundle(path, pin)
            self.assertFalse(model.training)
            self.assertTrue(all(not p.requires_grad for p in model.parameters()))
            with self.assertRaises(ValueError):
                trainer.load_bundle(path, '0'*64)

    def test_canonical_target_order_and_frozen_state(self):
        from adapt_target import infer
        bundle = self.packages['frozen']
        model = trainer.validate_bundle(bundle)
        model.load_state_dict(bundle['model_state_dict'])
        model.eval()
        before = copy.deepcopy(model.state_dict())
        first = infer(model, bundle['input_spec'], self.graphs, 'v2')
        second = infer(model, bundle['input_spec'], self.graphs[::-1], 'v2')
        for k, v in first.items():
            np.testing.assert_array_equal(v, second[k])
        for k, v in before.items():
            self.assertTrue(torch.equal(v, model.state_dict()[k]))

    def test_real_landlock_and_hidden_perturbation(self):
        with tempfile.TemporaryDirectory() as directory:
            d = Path(directory)
            shard, source = d/'target.npz', d/'source.npz'
            target_labels, source_labels = d/'target.txt', d/'source.txt'
            pin = write_domain(shard, self.graphs, np.arange(23, 15, -1))
            write_domain(source, self.graphs, np.arange(16))
            source_labels.write_text('0\n1\n')
            model = d/'model.pt'
            digest = trainer.save_bundle(model, self.packages['frozen'])
            rejected = [source, source_labels, target_labels]
            records = []
            for i in (0, 1):
                target_labels.write_text(f'{i}\n'*8)
                if i:
                    source.write_bytes(b'hidden perturbation')
                out = d/f'blind{i}'
                out.mkdir()
                run('adapt_target', model, digest, shard, pin, out, 'test', 0, 1, 0, 'v2',
                    'frozen', '--use-landlock', '--deny', *rejected, cwd=out)
                receipt = read(out/'receipt.json')
                self.assertEqual(receipt['audit']['denied'], list(map(str, rejected)))
                self.assertGreaterEqual(receipt['audit']['abi'], 1)
                records.append({f.name: f.read_bytes() for f in out.glob('*.npz')})
            self.assertEqual(*records)

    def test_label_encoding_permutation(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'labels.txt'
            for neg, pos in ((0, 1), (1, 2), (7, -4)):
                path.write_text(''.join(f'{(neg, pos)[v]}\n' for v in self.y))
                y = read_binary_labels(path, np.arange(24), n_graphs=24, classes=(neg, pos))
                np.testing.assert_array_equal(y, self.y)
                result, _ = trainer.provider(self.graphs, y, 'v2', 0, epochs=2)
                self.assertEqual(trainer.manifest(result['full']), trainer.manifest(self.packages['full']))

    @unittest.skipUnless(torch.cuda.is_available(), 'requires CUDA')
    def test_repeat_gpu_determinism(self):
        fingerprints = []
        for device in range(min(2, torch.cuda.device_count())):
            def run_unit():
                packages, log = trainer.provider(self.graphs, self.y, 'v2', 0, f'cuda:{device}', epochs=2)
                self.assertEqual(log['fits'], 8)
                return trainer.manifest(packages['full'])
            first, second = run_unit(), run_unit()
            self.assertEqual(first, second)
            print('Repeated unit', device, torch.cuda.get_device_name(device), first)
            fingerprints.append(first)
        if len(fingerprints) == 2 and torch.cuda.get_device_name(0) == torch.cuda.get_device_name(1):
            self.assertEqual(*fingerprints)


class ApprovalTests(unittest.TestCase):
    def approved(self, root, phase):
        raw = {r['dataset']: {k: 'a'*64 for k in ('graph_indicator', 'A', 'graph_labels', 'node_labels')}
               for r in PLAN['dataset_registrations'] if r['stage'].startswith(phase)}
        return dict(id='test', phase=phase, output=str(root), review='PASS', primary_method=MAIN,
                    author='A', reviewer='B', controller='C', runner='D', raw=raw,
                    user_authorized=True, controller_approved=True, test_evidence='synthetic',
                    snapshot=snapshot(), gpu_indices=[0, 1], workers=12,
                    actions=['prepare_shards', 'train_source', 'adapt_target', 'freeze_and_score'])

    def test_device_omission_type_and_approval(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            record = self.approved(root, 'phase1')
            def verify(rec, indices):
                verify_approval(rec, 'test', 'phase1', root, indices, 12)
            verify(record, [0, 1])
            for indices in ([None], None, [], [False, 1], [0., 1], [0], [1, 0], [0, 0], [-1]):
                with self.assertRaises(PermissionError):
                    verify(record, indices)
            for key, value in [('gpu_indices', [False, 1]), ('gpu_indices', [0, 1.]),
                               ('gpu_index', 0), ('controller_approved', 1), ('user_authorized', 1),
                               ('reviewer', 'A'), ('review', 'HOLD'), ('snapshot', {}), ('raw', {})]:
                with self.assertRaises(PermissionError):
                    verify(dict(record, **{key: value}), [0, 1])
            del record['gpu_indices']
            for g in (True, .0, None):
                with self.assertRaises(PermissionError):
                    verify(dict(record, gpu_index=g), [0])
            verify(dict(record, gpu_index=0), [0])
            approval = root/'approval.json'
            save(approval, record)
            with self.assertRaises(PermissionError):
                authorize(SimpleNamespace(approval_file=approval))
            cmd = [sys.executable, '-B', str(EXP/'scripts/run_experiment.py'), str(root), 'phase1',
                   'test', str(root/'run'), '--approval-file', str(approval)]
            proc = subprocess.run(cmd, capture_output=True)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn(b'GPU indices', proc.stderr)
            self.assertFalse((root/'run').exists())

    def test_confirmation_requires_exact_rescore_and_prior_gate(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            record = self.approved(root, 'phase2')
            record['phase1_gate'] = 'PASS'
            gate_report = dict(decision='ADVANCE', passed=True, simplicity_veto=False,
                               gates={f'gate{i}': True for i in range(1, 5)})
            for i, value in enumerate((1, 'True', False, None, True)):
                prior = root/f'{i}.json'
                save(prior, dict(phase='phase1', rescored=value, phase1_gate_report=gate_report))
                record.update(phase1_summary=str(prior), phase1_sha256=sha(prior))
                if value is True:
                    verify_approval(record, 'test', 'phase2', root, [0, 1], 12)
                else:
                    with self.assertRaises(PermissionError):
                        verify_approval(record, 'test', 'phase2', root, [0, 1], 12)
            record['phase1_sha256'] = 'a'*64
            with self.assertRaises(PermissionError):
                verify_approval(record, 'test', 'phase2', root, [0, 1], 12)

    def test_parallel_queue_allocation(self):
        import threading
        with tempfile.TemporaryDirectory() as d:
            args = SimpleNamespace(out=Path(d), gpu_indices=[0, 1], phase='phase2')
            barrier = threading.Barrier(2)
            def job(a, root, reg, shift, approval, device):
                barrier.wait(3)
                return device
            with patch('run_experiment.execute', side_effect=job), patch('run_experiment.authorize',
                                                                         return_value='pin'):
                pins = freeze_shifts(args, PLAN['dataset_registrations'][1:], 'pin')
            self.assertEqual(pins, {'PROTEINS_node': 0, 'PROTEINS_edge': 1, 'NCI1_node': 0, 'NCI1_edge': 1})


class DecisionTests(unittest.TestCase):
    def setUp(self):
        self.results = {}
        for shift in ('node', 'edge'):
            cells = []
            for s, t in PAIRS:
                for seed in range(5):
                    table = {key: dict(accuracy=.65, roc_auc=.70, balanced_accuracy=.66, ece=.1)
                             for key in VARIANTS}
                    table[MAIN].update(accuracy=.70, roc_auc=.75)
                    choice = ('0', 'inv', 'var', 'both', '0')[seed]
                    key = dict(zip(('0', 'inv', 'var', 'both'),
                                   ('v2_frozen_full', 'v2_arm_inv_only', 'v2_arm_ext_var', 'v2_arm_ext_both')))
                    table[key[choice]] = dict(table[MAIN])
                    cells.append(dict(source=s, target=t, seed=seed, metrics=table,
                                      diagnostics=dict(selected=choice)))
            self.results[f'Mutagenicity_{shift}'] = dict(cells=cells)

    def report(self):
        return phase1_gate_report(self.results, PLAN, rescored=True, integrity=True, authorized=True)

    def test_four_decisions_and_order(self):
        report = self.report()
        self.assertEqual(report['decision'], 'ADVANCE')
        for field in ('rescored', 'integrity', 'authorized'):
            args = dict(rescored=True, integrity=True, authorized=True)
            args[field] = 1
            self.assertEqual(decision(report['gates'], False, **args), 'HOLD')
        for task in self.results.values():
            for row in task['cells']:
                row['metrics']['ref_plain_p3'] = dict(row['metrics'][MAIN])
        self.assertEqual(self.report()['decision'], 'STOP_SIMPLICITY')
        for c in self.results['Mutagenicity_node']['cells']:
            c['metrics']['ref_plain_gin']['accuracy'] = .9
        self.assertEqual(self.report()['decision'], 'STOP')
        self.assertEqual(decision(self.report()['gates'], True, rescored=False, integrity=True,
                                  authorized=True), 'HOLD')

    def test_each_shift_and_gate(self):
        for gate_index in range(1, 5):
            self.setUp()
            for c in self.results['Mutagenicity_edge']['cells']:
                pair = (c['source'], c['target'])
                if gate_index == 1:
                    c['metrics']['ctrl_sum2_bn_matched']['roc_auc'] = .75
                if gate_index == 2 and pair == (3, 0) and c['seed'] in (0, 1, 2):
                    c['metrics']['ref_plain_gin']['roc_auc'] = .75
                if gate_index == 3 and pair == (3, 1):
                    c['metrics']['ref_plain_gin']['accuracy'] = .706
                if gate_index == 4 and pair == (0, 3):
                    c['diagnostics']['selected'] = '0'
            report = self.report()
            self.assertEqual(report['decision'], 'STOP')
            self.assertFalse(report['gates'][f'gate{gate_index}'])

    def test_boundaries_and_missing_cells(self):
        for c in self.results['Mutagenicity_edge']['cells']:
            c['metrics']['ctrl_sum2_bn_matched'].update(accuracy=.695, roc_auc=.745)
            c['metrics'][MAIN]['ece'] = .115
        self.assertEqual(self.report()['decision'], 'ADVANCE')
        rows = self.results['Mutagenicity_node']['cells']
        for bad in (None, np.inf, np.nan):
            rows[0]['metrics'][MAIN]['accuracy'] = bad
            with self.assertRaises(ValueError):
                self.report()
        rows.pop(0)
        with self.assertRaises(ValueError):
            self.report()

    def test_phase2_joint_requirements(self):
        results = {f'{dataset}_{shift}': copy.deepcopy(self.results[f'Mutagenicity_{shift}'])
                   for dataset in ('NCI1', 'PROTEINS') for shift in ('node', 'edge')}
        self.assertTrue(phase2_confirm(results, PLAN)['passed'])
        for row in results['NCI1_edge']['cells']:
            row['metrics']['ref_plain_gin']['accuracy'] = .705
        self.assertTrue(phase2_confirm(results, PLAN)['passed'])
        for row in results['PROTEINS_node']['cells']:
            row['metrics']['ref_plain_gin']['accuracy'] = .70
        self.assertFalse(phase2_confirm(results, PLAN)['passed'])
        del results['PROTEINS_edge']
        with self.assertRaises(ValueError):
            phase2_confirm(results, PLAN)


if __name__ == '__main__':
    unittest.main()
