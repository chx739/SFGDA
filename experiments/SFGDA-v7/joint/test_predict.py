"""Synthetic historical search, compact transport and independent V7 reference tests."""
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parents[2])]

import numpy as np
from sfgda._arrays import read_npz, write_npz
from sfgda.graphs import Graph
from src import methods as parent
from src.model import fit_source
from historical import v31, v4, v5, v6, v6_grid, v6_models
import joint_roster as roster
import predict
import source
import transport


def graphs(seed, n):
    rng = np.random.default_rng(seed)
    result = []
    for i in range(n):
        size = 5 + i % 3
        edges = [(j, j+1) for j in range(size-1)] + [(0, size-2)]
        pairs = np.array(edges, np.int64).T if i % 6 else np.empty((2, 0), np.int64)
        x = rng.integers(0, 5, (size, 2))
        result.append(Graph(seed*100+3*i, size, pairs, node_attributes=x))
    return result


def wins2_raw(score, positive):
    differences = score[positive, None] - score[None, ~positive]
    return int(2*np.count_nonzero(differences > 0) + np.count_nonzero(differences == 0))


def wins2_dense(rank, positive):
    # Doubled ascending midranks, with one-based tie-group endpoints.
    counts = np.bincount(rank.astype(np.int64))
    mid = 2*np.cumsum(counts)-counts+1
    n = int(positive.sum())
    return int(mid[rank[positive]].sum())-n*(n+1)


class Layout(unittest.TestCase):
    def test_contract(self):
        self.assertEqual(tuple(map(len, roster.GROUPS.values())), (113, 22, 1528, 2984, 482))
        self.assertEqual(len(roster.KEYS), 5129)
        self.assertEqual(len(roster.HIST), 4647)
        self.assertEqual(sum(r.eligible for r in roster.ROWS.values()), 4772)
        self.assertEqual(len(roster.TRACKS), 2443)
        self.assertEqual(len(set(roster.FROZEN.values())), 108)
        self.assertTrue(all(roster.TRACK[k] in roster.RAW_TRACKS for k in roster.FROZEN.values()))
        self.assertEqual(roster.CORNERS, source.CORNERS)
        self.assertEqual(roster.ROWS['V4-0018'].key, ('cut', '0.20', '0.01'))
        self.assertEqual(roster.ROWS['V5-0773'].key, v5.DEFAULT)
        self.assertEqual(roster.ROWS['V6-1527'].key, v6_grid.DEFAULT)
        self.assertEqual(roster.GROUPS['v7'], tuple(parent.V7_ROWS))
        self.assertEqual(roster.KEYS[4647+373], parent.DEFAULT)
        for name in roster.HIST:
            row = roster.ROWS[name]
            self.assertEqual(roster.BY_KEY[row.version, row.key], name)

    def test_sign_ties_sentinels_and_widths(self):
        values = np.array([1., 1., -0., 0., -1., np.nextafter(1., 2.)])
        rank, first = transport.dense(values)
        self.assertEqual((first, rank.dtype), (1, np.uint16))
        np.testing.assert_array_equal(rank, [2, 2, 1, 1, 0, 3])
        for n, dtype in [(1, np.uint16), (65534, np.uint16), (65535, np.uint32)]:
            score = -np.arange(1, n+1, dtype=np.float64)
            rank, first = transport.dense(score)
            self.assertEqual((first, rank.dtype, rank[0]), (n, dtype, n-1))
            self.assertEqual(transport.dense(-score)[1], 0)
        for invalid in (np.inf, -np.inf, np.nan):
            self.assertRaises(ValueError, transport.dense, np.array([invalid]))
        for scores in (values, np.zeros(6), -np.ones(6)):
            positive = np.arange(6) % 2 == 0
            self.assertEqual(wins2_raw(scores, positive),
                             wins2_dense(transport.dense(scores)[0], positive))

    def test_stable_gid_and_whole_ties(self):
        ids = np.arange(9, dtype=np.int64)*2
        g = np.zeros(len(ids))
        r = transport.dense(g)[0]
        for k in (0, 3, len(ids)):
            f = np.where(ids < 2*k, 0., -1.)
            mask = v5.decision(f, g, ids, 'fixed_k0')[0].astype(np.uint8)
            transport._prefix(mask, r, k)
            if k == 3:
                self.assertRaises(ValueError, transport._prefix, mask[::-1], r, k)
                self.assertRaises(ValueError, transport._prefix, mask, r, k, whole=True)
        z = np.zeros((29, 8))
        z[:, 0] = 1.
        permuted = np.arange(29, dtype=np.int64)[::-1]
        for kernel, limit in [(v5, 25), (v6, 16)]:
            indices, values = kernel.neighbors(z, permuted, row_cap=5)
            for i in range(29):
                expected = sorted(set(permuted)-{permuted[i]})[:limit]
                np.testing.assert_array_equal(permuted[indices[i]], expected)
            self.assertTrue((values == 1.).all())


class Transfer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.path = cls.root/'pred.npz'
        cls.support, cls.target = graphs(31, 12), graphs(99, 29)
        cls.y = np.arange(len(cls.support)) % 2
        source.train(cls.support, cls.y, 3, v4.base.CATEGORICAL, 'unit', cls.root)
        pins = tuple(hashlib.sha256((cls.root/k).read_bytes()).hexdigest()
                     for k in source.MODEL_FILES)
        cls.models = source.load_models(cls.root, pins, 'unit', 3)
        output = predict.infer(cls.target[::-1], cls.models)
        cls.ids, cls.scores, cls.hard = output[:3]
        cls.stats = transport.save(cls.path, *output)
        cls.pin = cls.stats['prediction']
        cls.ranks, cls.unpacked, cls.raw = transport.load(cls.path, cls.ids, cls.pin)

    def test_all_tracks(self):
        self.assertEqual(self.stats, transport.verify(self.path, self.ids, self.models, self.pin))
        np.testing.assert_array_equal(self.ids, [g.gid for g in self.target])
        np.testing.assert_array_equal(self.unpacked, self.hard)
        z = read_npz(self.path, self.pin, transport.FIELDS)
        positive = (self.ids % 4) == 0
        self.assertTrue(0 < positive.sum() < len(positive))
        for t, (score, r) in enumerate(zip(self.scores, self.ranks, strict=True)):
            self.assertEqual(wins2_raw(score, positive), wins2_dense(r, positive))
            np.testing.assert_array_equal(score >= 0., r >= z['first'][t])
            self.assertEqual(z['score_sha256'][t].tobytes(),
                             hashlib.sha256(score.astype('<f8').tobytes()).digest())
        for name in roster.HIST:
            t = roster.TRACK[name]
            self.assertEqual(z['track_index'][roster.ROW[name]], t)
            if t in roster.RAW_TRACKS:
                np.testing.assert_array_equal(self.scores[t], self.raw[name])

    def test_native_node_and_cut(self):
        three, base, controls, corners, _, _ = self.models
        for model, pkg in three.items():
            out, _ = v31.infer(pkg, self.target, 1)
            for key, score in zip(v31.variants(model, 1).values(), out['scores'], strict=True):
                name = roster.BY_KEY['v3.1', (model, *key)]
                np.testing.assert_array_equal(score, self.scores[roster.TRACK[name]])
                np.testing.assert_array_equal(score >= 0, self.hard[roster.ROW[name]])
        out, _ = v4.infer(base, controls, self.target, 1)
        for key, native in roster.V4_NATIVE.items():
            name = roster.BY_KEY['v4', key]
            j = v4.DEV.index(native)
            np.testing.assert_array_equal(out['scores'][j], self.raw[name])
            np.testing.assert_array_equal(out['hard'][j], self.hard[roster.ROW[name]])
        f, g, W, _, _ = v4.base.base_forward(base, self.target)
        for key, theta in corners.items():
            c = v4.cut.curve(f, g, W, float(key[1]))
            k, _ = v4.choose(c, c.offset+c.x@theta)
            name = roster.BY_KEY['v4', key]
            mask = self.hard[roster.ROW[name]]
            self.assertEqual(int(mask.sum()), k)
            self.assertTrue(mask[c.order[:k]].all())

    def test_native_edges(self):
        for version, kernel, bank, keys in [('v5', v5, self.models[4], v5.ALL_KEYS),
                                            ('v6', v6, self.models[5], v6_grid.ALL_KEYS)]:
            out, _ = kernel.infer(bank, self.target, tuple(keys))
            hard = np.unpackbits(out['hard'], axis=1, count=len(self.ids), bitorder='little')
            for i, key in enumerate(keys):
                name = roster.BY_KEY[version, key]
                np.testing.assert_array_equal(out['scores'][out['track_index'][i]],
                                              self.scores[roster.TRACK[name]])
                np.testing.assert_array_equal(hard[i], self.unpacked[roster.ROW[name]])

    def test_parent_three_refs(self):
        model = fit_source(self.support, self.y, 3, source='unit')
        base = self.models[5][(9, 8, 1., 4.)]
        self.assertEqual(v6_models.pack(base), parent.models.pack(model.base))
        f, t, c, B, _, p, cond, edge, _ = parent._target_readouts(self.target, model.base)
        op = parent._operators(self.ids, f, t, c, B)[10, 2]
        ordinary = op.forward(f)
        shared, _ = parent._shared_reference(op, f, p, cond, edge)
        refs = {name: (score, v6.decision(f, score, self.ids, key[-1])[0])
                for (name, key), score in zip(parent.ANCHORS.items(), (f, ordinary, shared), strict=True)}
        self.assertEqual(self.stats, transport.verify(self.path, self.ids, self.models, self.pin, refs))
        refs[parent.BASE] = (f+1., f >= 0.)
        self.assertRaises(ValueError, transport.verify, self.path, self.ids, self.models,
                          self.pin, refs)

    def test_corruption(self):
        self.assertRaises(ValueError, transport.load, self.path, self.ids, '0'*64)
        self.assertRaises(ValueError, transport.load, self.path, self.ids[::-1], self.pin)
        z = read_npz(self.path, self.pin, transport.FIELDS)
        self.assertRaises(FileExistsError, write_npz, self.path, **z)
        for field, i, delta in [('k0', 4, 1), ('hard', 0, 1), ('hard', -1, 128),
                                ('rank', 0, 1), ('raw', 0, 1), ('score_sha256', 0, -1),
                                ('first', 0, 1), ('track_index', 0, 1), ('v4_gain', 0, 1),
                                ('v4_indptr', 0, 1), ('diffusion', 3, 1)]:
            with self.subTest(field=field, i=i):
                altered = z[field].copy()
                if field == 'score_sha256':
                    altered.flat[i] ^= 1
                else:
                    altered.flat[i] += delta
                file = self.root/f'{field}-{i}.npz'
                pin = write_npz(file, **dict(z, **{field: altered}))
                self.assertRaises(ValueError, transport.verify, file, self.ids, self.models, pin)
        extra = self.root/'bad.npz'
        pin = write_npz(extra, **z, extra=np.zeros(1))
        self.assertRaises(ValueError, transport.load, extra, self.ids, pin)


if __name__ == '__main__':
    unittest.main(verbosity=2)
