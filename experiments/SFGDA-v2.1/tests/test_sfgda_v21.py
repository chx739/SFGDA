"""Synthetic-only R3 regression and process isolation tests."""
import copy
from fractions import Fraction as Q
from itertools import product
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

EXP = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(EXP/'scripts'), str(EXP), str(EXP.parents[1])]
from common import (FREEZE, PLAN, TRAINED, blind, canonical, read, sha,
                    source, validate_devices, verify_approval)
import numpy as np
from scipy.special import expit
import torch

from sfgda.graphs import Graph
from sfgda.metrics import binary_metrics
from src import oracles as o
from src.decisions import BRANCHES, FAMILIES, decide
from src.diagnostics import (DRIFT, PROBES, graph_drift, infer, polarity, probe_summary,
                             spearman, structure)
from src.model import (GIN, EPS, GraphBN, HomogSumHead, SOLO, capture, margin, margins, pack,
                       recompute_graph_bn_moments, streams)
from src.preprocessing import canonicalize, encode, fit, replicate, validate_spec
from src.source_trainer import (batches, load_bundle, manifest, provider, save_bundle,
                                scale_ratio, split, validate_bundle)


def graph(i, token=None):
    labels = np.array([[i % 3 if token is None else token], [1], [2]])
    pairs = [] if i % 3 == 0 else [(0, 1), (1, 0), (0, 0), (0, 1)]
    return Graph(i, 3, np.array(pairs, dtype=np.int64).reshape(-1, 2).T, labels)


def batch(n=33):
    gs = [graph(i) for i in range(n)]
    spec = fit(gs)
    return pack([encode(g, spec) for g in gs])


class Models(unittest.TestCase):
    def test_canonical_capacity_permutation_and_oov(self):
        a, b = graph(1), graph(0)
        pairs, edge = canonicalize(a)
        self.assertEqual(pairs, ((0, 1),))
        self.assertTrue(torch.equal(edge, torch.tensor([[0, 1], [1, 0]])))
        spec = fit([a])
        x, edges = encode(b, spec)
        self.assertEqual(x.shape, (3, 5))
        self.assertEqual(edges, ())
        self.assertEqual(float(x[0, -3]), 1.)
        self.assertFalse(x[:, -2:].any())
        rep = replicate((x, edges), 4)
        self.assertEqual(pack([rep])[-1], 1)
        self.assertEqual(len(rep[0]), 12)
        self.assertEqual(rep[1], ())
        p = np.array([2, 0, 1])
        g = Graph(1, 3, np.argsort(p)[a.edge_index[:, ::-1]], a.node_labels[p])
        self.assertEqual(fit([a, b]), fit([b, g]))
        self.assertTrue(torch.equal(encode(a, spec)[0][p], encode(g, spec)[0]))
        for k in TRAINED:
            model = GIN(spec['input_dim'], k, 0).eval()
            z = [model(pack([encode(v, spec)])) for v in (a, g)]
            torch.testing.assert_close(*z)
        for field in ('node_attributes', 'edge_labels', 'edge_attributes'):
            m = np.ones((3 if field == 'node_attributes' else 4, 1), dtype=int)
            bad = Graph(1, 3, a.edge_index, a.node_labels, **{field: m})
            with self.assertRaises(ValueError):
                encode(bad, spec)
        with self.assertRaises(ValueError):
            fit([Graph(1, 3, a.edge_index, np.ones((3, 2), int))])
        for bad in (dict(spec, extra=True), dict(spec, vocab_tokens=[1, 1]),
                    dict(spec, degree_feature_dim=2.), dict(spec, vocab_tokens=[False, 2])):
            with self.assertRaises(ValueError):
                validate_spec(bad)

    def test_two_stages(self):
        for n in (3, 25, 33):
            seed_train = 303
            perm = np.random.default_rng(seed_train).permutation(n)
            cut = max(1, round(n * .1))
            y = np.zeros(n, dtype=int)
            y[perm[cut::2]] = 1
            train, val = split(y, seed_train)
            np.testing.assert_equal(train, perm[cut:])
            np.testing.assert_equal(val, perm[:cut])
            graphs = [graph(i, 999 if i in val else 0) for i in range(n)]
            spec = fit([graphs[i] for i in train])
            self.assertNotIn(999, spec['vocab_tokens'])
            self.assertEqual(encode(graphs[val[0]], spec)[0][0, -3], 1)
            bundles, diag = provider(graphs, y, TRAINED[0], 0, epochs=2)
            self.assertIn(999, bundles['frozen']['input_spec']['vocab_tokens'])
            self.assertEqual(diag['full_input_dim'], diag['train_input_dim']+1)
            self.assertEqual(diag['refit_epochs'], diag['val_selected']['epoch'])
            v = diag['val_selected']['heads']['primary']
            self.assertIsNone(v['roc_auc'])
            self.assertEqual(v['null_reason'], 'single_class_validation')
            bridge = bundles['bridge_running_bn']['model_state_dict']
            frozen = bundles['frozen']['model_state_dict']
            self.assertEqual(bridge['head.bn.running_var'].dtype, torch.float32)
            self.assertEqual(frozen['head.bn.running_var'].dtype, torch.float64)
            self.assertFalse(torch.equal(bridge['head.bn.running_var'], frozen['head.bn.running_var']))
            self.assertEqual(sum(map(len, batches(range(n), 303, 1))), 32 if n == 33 else n)
            y[:] = 0
            y[val] = 1
            with self.assertRaises(ValueError):
                provider(graphs, y, TRAINED[0], 0, epochs=1)
        self.assertIsNone(scale_ratio([0, 1, 2])['scale_ratio'])
        with self.assertRaises(ValueError):
            split(np.array([0, 1]), 303)

    def test_prefix_head_and_batch_streams(self):
        for seed in range(3):
            trunk, head, train = streams(seed)
            self.assertEqual((trunk, head, train), tuple(seed*10007+x for x in (101, 202, 303)))
            for width in (5, 6):
                base = GIN(width, TRAINED[0], seed)
                for k in TRAINED:
                    model = GIN(width, k, seed)
                    for name, v in model.encoder.state_dict().items():
                        self.assertTrue(torch.equal(base.encoder.state_dict()[name], v))
                    if k.startswith('dual_'):
                        for name, v in model.head.ext.state_dict().items():
                            self.assertTrue(torch.equal(base.head.state_dict()[name], v))
                    g = torch.Generator().manual_seed(train+2)
                    perm = torch.randperm(65, generator=g).tolist()
                    self.assertEqual(list(batches(range(65), train, 2)), [perm[:32], perm[32:64]])

    def test_counts_parallel_bn_and_hooks(self):
        counts = [116994, 116994, 183428, 183428, 183428, 183428, 116994, 116994,
                  116994, 116482, 184070, 184070, 50434, 83714]
        data = batch()
        for k, count in zip(TRAINED, counts, strict=True):
            model = GIN(6, k, 0).eval()
            self.assertEqual(sum(p.numel() for p in model.parameters()), 128*6+count)
            for mod in model.head.modules():
                if isinstance(mod, torch.nn.Linear):
                    mod.weight.data[0].zero_()
            bns = model.graph_bns()
            with capture(bns) as taps:
                model(data)
            before = copy.deepcopy(model.state_dict())
            recompute_graph_bn_moments(model, data)
            for bn in bns:
                var, mu = torch.var_mean(taps[bn].double(), dim=0, correction=0)
                self.assertTrue(torch.equal(var, bn.running_var))
                self.assertTrue(torch.equal(mu, bn.running_mean))
                self.assertEqual(var[0], 0.)
                self.assertEqual(bn.running_mean.dtype, torch.float64)
                expected = ((taps[bn]-mu)/(var+1e-5).sqrt()*bn.weight+bn.bias).float()
                self.assertTrue(torch.equal(bn(taps[bn]), expected))
            for name, x in model.state_dict().items():
                if name.startswith('encoder.') or name.endswith('num_batches_tracked'):
                    self.assertTrue(torch.equal(x, before[name]))
            gs = [graph(i) for i in range(4)]
            raw, diag, probe = infer(model, fit(gs), gs, k)
            self.assertTrue(np.isfinite(raw).all())
            self.assertEqual(k in DRIFT, 'nodes' in diag)
            self.assertEqual(k in PROBES, probe is not None)
            canonical(diag)

    def test_lemma1(self):
        head = HomogSumHead().double()
        with torch.no_grad():
            for layer in (head.first, head.second):
                layer.weight.copy_(torch.eye(128))
            head.classifier.weight.zero_()
            head.classifier.weight[1, 0] = 1
            head.classifier.bias.copy_(torch.tensor([0., -.5]))
            for r in (0, EPS/4, EPS/2, EPS, 2*EPS):
                vals = []
                for k in (1, 4):
                    h = torch.zeros((k, 128), dtype=torch.double)
                    h[:, 0] = r
                    z = head(h, torch.zeros(k, dtype=torch.long), 1)
                    vals.append(margin(z).numpy())
                    self.assertEqual(vals[-1][0], min(k*r/EPS, 1)-.5)
                row = probe_summary(*vals, np.array([r]))
                self.assertEqual(row['sub_eps_count'], int(0 < r < EPS))
                self.assertEqual(row['max_abs_delta'] > 0, 0 < r < EPS)
                self.assertEqual(row['flip_count'], int(r == EPS/4))

    def test_schema(self):
        bundles, _ = provider([graph(i) for i in range(8)], [0, 1]*4, TRAINED[0], 1, epochs=1)
        b = bundles['frozen']
        validate_bundle(b)
        for target in (None, 'config', 'input_spec', 'model_state_dict'):
            bad = copy.deepcopy(b)
            (bad if target is None else bad[target])['extra'] = True
            with self.assertRaises(ValueError):
                validate_bundle(bad)
        for key, value in [('variant_role', 'bridge_running_bn'), ('seed', True), ('kind', 'unknown')]:
            with self.assertRaises(ValueError):
                validate_bundle(dict(b, config=dict(b['config'], **{key:value})))
        key = 'head.first.bias'
        x = b['model_state_dict'][key]
        padded = torch.cat((x, torch.zeros(1)))[:128]
        self.assertEqual(padded.untyped_storage().nbytes(), 516)
        self.assertEqual(x.untyped_storage().nbytes(), 512)
        extra = x.clone()
        extra.hidden = True
        for bad in (padded, extra, x.clone().requires_grad_(), x.double(), x._neg_view(),
                    torch.nn.Parameter(x), x.repeat_interleave(2)[::2], x+float('nan')):
            state = dict(b['model_state_dict'], **{key:bad})
            with self.assertRaises(ValueError):
                validate_bundle(dict(b, model_state_dict=state))
        bad = copy.deepcopy(b)
        bad['model_state_dict'][key].add_(1)
        with self.assertRaises(ValueError):
            validate_bundle(bad)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'frozen.pt'
            pin = save_bundle(path, b)
            self.assertEqual(manifest(load_bundle(path, pin)[1]), b['sha256_manifest'])
            with self.assertRaises(ValueError):
                load_bundle(path, '0'*64)


class Oracles(unittest.TestCase):
    def test_margin_and_single(self):
        for m in (np.array([-1e-18, 0]), np.array([38., 39.])):
            self.assertEqual(expit(m)[0], expit(m)[1])
            row = o.metrics([0, 1], m)
            self.assertEqual(row['roc_auc'], 1)
            self.assertEqual(row['accuracy'], 1 if m[0] < 0 else Q(1, 2))
            cal = binary_metrics([0, 1], expit(m), bins=15)
            for k in ('nll', 'ece'):
                self.assertEqual(row[k], cal[k])
        m = np.zeros((4, 3))
        self.assertEqual(o.rates([0, 1], m[:2, 0])[1], Q(1, 2))
        self.assertIsNone(o.metrics([1]*4, m[:, 0])['roc_auc'])
        self.assertEqual(o.benchmark({k: ([1]*4, m) for k in o.CELLS}, {})['status'], o.SINGLE)
        with self.assertRaises(ValueError):
            o.combine(m.astype(np.float32))
        with self.assertRaises(ValueError):
            o.metrics([0, 1], np.array([0, np.inf]))

    def test_lemma2(self):
        for v, y in product(product((-2., -1., 0., 1., 2.), repeat=3), (0, 1)):
            row = o.graph_oracle([y], np.array([v]))
            upper = int(max(v) >= 0 if y else min(v) < 0)
            self.assertEqual(row['graph_acc_oracle'], upper)
            self.assertEqual(row['all_correct_rate'] + row['disagree_rate'], 1-row['all_wrong_rate'])
        row = o.graph_oracle([1], np.array([[3., -1., -1.]]))
        self.assertEqual(row['sole_correct_uniform_rescue'], [0, 0, 0])
        self.assertEqual(row['sole_correct'], [1, 0, 0])
        rescued = o.graph_oracle([1, 1], np.array([[1., -2., -2.]]*2))
        self.assertEqual(o.pooled([row, row, rescued])['sole_correct_uniform_rescue'][0], Q(1, 2))
        self.assertEqual(o.pooled([o.graph_oracle([1], np.ones((1, 3)))])['sole_correct'], [None]*3)

    @staticmethod
    def brute(y, m):
        result = {}
        grid = [w for w in product(range(21), repeat=3) if sum(w) == 20]
        for w in grid + [(1, 1, 1)]:
            raw = [sum(float(a)*b for a, b in zip(v, w))/sum(w) for v in m]
            pairs = [(i, j) for i, j in product(range(len(y)), repeat=2) if y[i] and not y[j]]
            twice = sum(2*int(raw[i] > raw[j]) + int(raw[i] == raw[j]) for i, j in pairs)
            result[w] = (Q(sum(int((x >= 0) == v) for x, v in zip(raw, y)), len(y)),
                         Q(twice, 2*len(pairs)))
        return result

    @staticmethod
    def winner(tables, mode):
        u = (1, 1, 1)
        def average(w, j):
            return sum(table[w][j] for table in tables)/len(tables)
        scores = []
        for w in tables[0]:
            if mode == 'safe' and any(t[w][j] < t[u][j] for t in tables for j in range(2)):
                continue
            a, b = average(w, 0), average(w, 1)
            x, y = a-average(u, 0), b-average(u, 1)
            key = {'acc': (a, b), 'auc': (b, a), 'safe': ((x+y)/2, min(x, y), x)}[mode]
            dist = sum(abs(Q(1, 3)-Q(v, sum(w))) for v in w)
            scores.append((key, -dist, tuple(-v for v in w), w))
        return max(scores)[-1]

    def test_brute_all_scopes(self):
        self.assertEqual(len(set(o.W)), 232)
        rng = np.random.default_rng(6)
        tables = {}
        for d in o.PAIRS:
            m = rng.integers(-4, 5, (6, 3)).astype(float)
            y = [1, 0, 1, 0, 1, 0]
            tables[d] = self.brute(y, m)
            self.assertEqual(tables[d], o.menu(y, m))
        suites = o.nested(tables)
        for name, suite in suites.items():
            glob = self.winner(list(tables.values()), name)
            src = {s: self.winner([t for d, t in tables.items() if d[0] == s], name) for s in range(4)}
            for d, t in tables.items():
                self.assertEqual(suite['weights'][d], (o.UNIF, glob, src[d[0]], self.winner([t], name)))
            metric = 'utility' if name == 'safe' else name
            seq = [suite['summary'][level][metric] for level in o.LEVELS]
            self.assertEqual(sorted(seq), seq)
            if name == 'safe':
                self.assertEqual(seq[0], 0)

    def test_r1_float_and_safety_counterexamples(self):
        m = np.array([[1., 2.**-60, -1.], [-1., -2.**-60, 1.]])
        self.assertEqual(o.combine(m).tolist(), [0., 0.])
        self.assertEqual(o.combine(m[:, [0, 2, 1]])[0], 2.**-60/3)
        # In exact reals the first two positives force w2=0, incompatible
        # with a negative third example. At float64 uniform all three pass.
        paradox = np.array([[-1., -2.**-60, 1.], [1., 0., -1.], [0., -1., 0.]])
        self.assertEqual(o.rates([1, 1, 0], o.combine(paradox))[0], 1)
        # Mean-safe improvements can hide damage in one cell and exceed both cell-safe optima.
        def table(x, y):
            return {w: (Q(1, 2), Q(1, 2)) if w == o.UNIF else (Q(x, 10), Q(y, 10)) for w in o.W}
        tables = [table(4, 9), table(9, 4)]
        self.assertNotEqual(o.select(tables, 'safe', mean_safe=True), o.UNIF)
        self.assertEqual(o.select(tables, 'safe'), o.UNIF)
        for t in tables:
            self.assertEqual(o.select([t], 'safe'), o.UNIF)
        # An accuracy-only safe choice can have smaller utility than a coarser choice.
        t = table(6, 9)
        t[(20, 0, 0)] = Q(7, 10), Q(5, 10)
        self.assertLess(o.utility(t, o.select([t], 'acc')), o.utility(t, o.select([t], 'safe')))

    def test_r2_tie_and_ratio(self):
        m = np.array([[-1., 3., 3.], [3., -3., -3.], [1., 3., 3.], [2., -3., -3.]])
        y = [0, 0, 1, 1]
        t = o.menu(y, m)
        for k, expected in zip(o.SUITES, [(16, 0, 4), (14, 0, 6), (16, 0, 4)]):
            self.assertEqual(o.select([t], k), expected)
            self.assertEqual(o.select([t]*3, k, mean_safe=True), expected)
        rng = np.random.default_rng(33)
        data = {key:(y, rng.integers(-4, 5, (4, 3)).astype(float)) for key in o.CELLS}
        poles = polarity([dict(mean_num_nodes=i) for i in range(4)], 'node')
        result = o.benchmark(data, poles)
        summary = result['summary']
        self.assertEqual(summary['R_src_share'], summary['U_src']/summary['U_dom'])
        gains = [v['u_adapt'] for d in result['directions'].values() for v in d['cells']]
        self.assertEqual(sum(gains)/36, summary['U_adapt'])
        flat = o.benchmark({k:(y, np.ones_like(m)) for k in o.CELLS}, poles)
        self.assertIsNone(flat['summary']['R_src_share'])

    def test_decisions(self):
        row = dict(S=Q(0), A=Q(1, 100), C=Q(1, 200), V=Q(1, 100), G=Q(0),
                   U_adapt=Q(1, 200), R_src_share=None, polarity='supported',
                   ex_rate={k:[Q(3, 100)]*3 for k in ('compression_extreme','expansion_extreme')})
        def test(i):
            data = {b:{f:row for f in FAMILIES} for b in range(6)}
            result = decide(data)
            self.assertEqual(result['decision'], BRANCHES[i])
            if i < 2:
                self.assertEqual(result['qualifying'], list(FAMILIES))
                self.assertEqual(result['representative'], FAMILIES[0])
            data[4] = dict(status=o.SINGLE)
            self.assertEqual(decide(data)['decision'], 'INDETERMINATE')
        test(3)
        row.update(R_src_share=Q(4, 5))
        test(2)
        row.update(G=Q(5, 100))
        test(1)
        row.update(U_adapt=Q(1, 100), S=Q(1, 50))
        test(0)
        row.update(V=Q(0), polarity='flat_unsupported', R_src_share=None)
        test(2)
        row.update(V=Q(1, 100), U_adapt=Q(0))
        test(2)

    def test_structure_drift_and_screen(self):
        s = structure([graph(0), graph(1)])
        self.assertEqual(s['mean_canonical_edges'], .5)
        self.assertEqual(polarity([s]*4, 'edge')['status'], 'flat_unsupported')
        self.assertEqual(polarity([dict(mean_num_nodes=i) for i in (1, 2, 1, 0)], 'node')['order'],
                         [3, 0, 2, 1])
        gs = [graph(i) for i in range(3)]
        row = graph_drift(torch.ones(3,128), GraphBN(128), gs, [encode(g, fit(gs)) for g in gs])
        self.assertEqual(row['null_reason'], 'zero_total_scatter')
        pairs = [([i]*3, [4-i]*3) for i in (0, 0, 2, 3)] + [([1, 2, None], [1]*3)]
        self.assertAlmostEqual(spearman(pairs)['rho'], -1.)
        self.assertEqual(spearman(pairs)['valid_count'], 4)
        self.assertIsNone(spearman(pairs[:2])['rho'])
        self.assertIsNone(spearman([pairs[0]]*3)['rho'])

class ProcessTests(unittest.TestCase):
    def test_devices_cli(self):
        for x in ([None], [True], [0., 1], [1, 1], [0, 1, 2], [], ['0']):
            with self.assertRaises(PermissionError):
                validate_devices(x)
        validate_devices([0, 1])
        with self.assertRaises(PermissionError):
            verify_approval(dict(gpu_indices=[0, 1]), 'run', Path('/tmp/run'), [1, 0], 12)
        with tempfile.TemporaryDirectory() as folder:
            command = [sys.executable, '-B', str(EXP/'scripts/run_experiment.py'), 'blind', 'test',
                       str(Path(folder)/'out'), '--workers', '12']
            result = subprocess.run(command, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(b'--gpu-indices', result.stderr)

    def test_joint_pipeline(self):
        dual = os.environ.get('SFGDA_TEST_DUAL_GPU') == '1'
        args = ['--gpu-indices', '0', '1', '--workers', '4'] if dual else [
            '--cpu-fixture', '--workers', '12']
        budget = [] if dual else ['--fixture-epochs', '1']
        with tempfile.TemporaryDirectory() as folder:
            tmp = Path(folder)
            root, raw = tmp/'run', tmp/'run_synthetic'
            subprocess.run([sys.executable, '-B', str(EXP/'scripts/run_experiment.py'), 'synthetic',
                            'test', str(root), *args, *budget], check=True)
            summary = read(root/'summary.json')
            self.assertIs(summary['rescored'], True)
            self.assertEqual(summary['counts'], PLAN['joint_freeze_barrier']['logical_counts'])
            self.assertEqual(sha(root/'score/report.json'), sha(root/'rescore/report.json'))
            print('Joint', args, summary['counts'], 'rescored=True', summary['report'], flush=True)
            joint = read(root/FREEZE, summary['freeze'])
            self.assertEqual(len(joint['shifts']), 6)
            name = 'Synthetic0_node'
            b = root/name
            audit = joint['audit']
            self.assertEqual(audit['role'], 'freeze')
            self.assertEqual(sum(x.endswith('.txt') for x in audit['denied']), 24)
            self.assertIn(str(raw/'Synthetic0'), audit['denied'])
            for key, role in [('inputs', 'prepare_shards'), (source(0, 0, TRAINED[0]), 'train_source'),
                              (blind(0, 1, 0, TRAINED[0]), 'infer_target')]:
                evidence = read(b/key/'receipt.json')['audit']
                self.assertEqual(evidence['role'], role)
                refused = evidence['denied']
                self.assertTrue(refused)
                if role == 'prepare_shards':
                    self.assertIn(str(raw/'sealed'), refused)
                else:
                    self.assertIn(str(raw/'Synthetic0'), refused)
                    self.assertEqual(sum(x.endswith('.txt') for x in refused),
                                     3 if role == 'train_source' else 4)
                    self.assertEqual(sum(x.endswith('.npz') for x in refused), 3)
                    if role == 'infer_target':
                        self.assertTrue(any(x.endswith('source_diagnostics.json') for x in refused))
                        self.assertTrue(any(x.endswith('.pt') for x in refused))
            for role in ('score', 'rescore'):
                refused = read(root/role/'receipt.json')['audit']['denied']
                self.assertIn(str(b/'inputs/0.npz'), refused)
                if role == 'rescore':
                    self.assertIn(str(root/'score'), refused)
                    self.assertIn(str(root/'score/report.json'), refused)
            # Rerun exactly one task in a fresh process, perturbing only its forbidden labels.
            for key in ('score', 'rescore', 'summary.json'):
                (root/key).rename(tmp/key)
            k = 'dual_jk_aux'
            task = b/blind(0, 1, 0, k)
            original = {p.name:p.read_bytes() for p in task.iterdir()}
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
from common import raw_dirs
from infer_target import predict
predict(Path(sys.argv[2]), raw_dirs(Path(sys.argv[3]), True), 'test', 0, 1, 0,
        'dual_jk_aux', sys.argv[4], sys.argv[5])
"""
            subprocess.run([sys.executable, '-B', '-c', runner, str(EXP/'scripts'), str(b),
                            str(raw), sha(b/source(0, 0, k)/'frozen.pt'), sha(b/'inputs/1.npz')], check=True)
            self.assertEqual(original, {p.name:p.read_bytes() for p in task.iterdir()})
            label_path.write_bytes(old)
            path = task/'margins.npz'
            payload = path.read_bytes()
            path.write_bytes(bytes([payload[0]^1])+payload[1:])
            verify = subprocess.run([sys.executable, '-B', str(EXP/'scripts/freeze_and_score.py'),
                                     str(root), 'freeze', '--synthetic', '--joint-pin', summary['freeze'],
                                     '--run-pin', sha(root/'run.json'), *args], capture_output=True)
            self.assertNotEqual(verify.returncode, 0)
            self.assertIn(b'SHA-256 mismatch for margins.npz', verify.stderr)

    @unittest.skipUnless(torch.cuda.device_count() >= 2, 'requires paired CUDA devices')
    def test_gpu_repeatability(self):
        graphs = [graph(i) for i in range(8)]
        for gpu in (0, 1):
            device = f'cuda:{gpu}'
            self.assertIn('4080 SUPER', torch.cuda.get_device_name(gpu))
            x = np.random.default_rng(3).normal(size=(1000, 3)).astype(np.float32)
            z = {f'head_{i+1}':torch.tensor(np.column_stack([np.zeros_like(m), m]), device=device)
                 for i, m in enumerate(x.T)}
            z['unif'] = sum(z.values())/3
            self.assertTrue(np.array_equal(margins(z)['unif'].cpu().numpy(),
                                           o.combine(x.astype(np.float64))))
            for kind in TRAINED:
                results = []
                for _ in range(2):
                    bundles, diag = provider(graphs, [0, 1]*4, kind, 2, device=device, epochs=2)
                    item = bundles['frozen']
                    model = validate_bundle(item)
                    model.load_state_dict(item['model_state_dict'])
                    raw, audit, _ = infer(model.to(device), item['input_spec'], graphs, kind, device)
                    prob = expit(o.combine(raw) if raw.ndim == 2 else raw)
                    results.append((manifest(item), raw.tobytes(), prob.tobytes(), canonical(audit)))
                self.assertEqual(*results)
            print(device, '14 repeated GPU manifests and predictions identical', flush=True)


if __name__ == '__main__':
    unittest.main(verbosity=2)

