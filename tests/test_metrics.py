"""Synthetic scoring checks. No external data or model imports."""

import itertools
import json
import math
import unittest

import numpy as np

from sfgda.metrics import aggregate, binary_metrics


class BinaryMetricsTests(unittest.TestCase):
    def test_hand_computed_metrics(self):
        # Positive scores win 4 pairs outright and tie 1 of 6.
        result = binary_metrics([0, 0, 0, 1, 1], [0, 0.5, 0.75, 0.5, 1], bins=2)
        expected = {
            "accuracy": 3 / 5, "balanced_accuracy": 2 / 3, "roc_auc": 4.5 / 6,
            "nll": 4 * math.log(2) / 5, "ece": 0.75 / 5, "positive_rate": 4 / 5,
            "recall_0": 1 / 3, "recall_1": 1.0,
        }
        self.assertEqual(result.keys(), expected.keys())
        for key, value in expected.items():
            self.assertAlmostEqual(result[key], value, msg=key)
        json.dumps(result, allow_nan=False)

    def test_ties_and_permutation(self):
        y = np.array([0, 1, 1, 0, 1])
        p = np.array([0.2, 0.2, 0.2, 0.8, 0.9])
        expected = binary_metrics(y, p)
        self.assertAlmostEqual(expected["roc_auc"], 3 / 6)
        for order in itertools.permutations(range(len(y))):
            idx = list(order)
            self.assertEqual(binary_metrics(y[idx], p[idx]), expected)
        self.assertEqual(binary_metrics(y, [0.5] * len(y))["roc_auc"], 0.5)

    def test_threshold_and_bin_boundaries(self):
        y, p = [1, 0, 0], [0.25, 0.5, 1.0]
        baseline = binary_metrics(y, p, bins=2)
        self.assertEqual(baseline["positive_rate"], 2 / 3)
        self.assertEqual(baseline["ece"], 0.75)
        self.assertEqual(binary_metrics(y, p, bins=1)["ece"], 0.25)
        for threshold, rate in [(0, 1), (0.25, 1), (1, 1 / 3)]:
            result = binary_metrics(y, p, threshold=threshold, bins=2)
            self.assertEqual(result["positive_rate"], rate)
            for name in ("roc_auc", "nll", "ece"):
                self.assertEqual(result[name], baseline[name])
        # Floating multiplication 0.29 * 100 rounds below the boundary.
        edge = binary_metrics([1, 0], [0.28, 0.29], bins=100)
        self.assertAlmostEqual(edge["ece"], (0.72 + 0.29) / 2)

    def test_extreme_probabilities(self):
        with np.errstate(all="raise"):
            correct = binary_metrics([0, 1], [0, 1])
            wrong = binary_metrics([0, 1], [1, 0])
            tiny = binary_metrics([1, 0], [1e-25, 1e-30])
        self.assertEqual(correct["nll"], 0)
        self.assertEqual(correct["roc_auc"], 1)
        self.assertEqual(correct["ece"], 0)
        self.assertAlmostEqual(wrong["nll"], -math.log(1e-15))
        self.assertEqual(wrong["roc_auc"], 0)
        self.assertEqual(wrong["ece"], 1)
        self.assertEqual(tiny["roc_auc"], 1)
        self.assertAlmostEqual(tiny["nll"], -math.log(1e-15) / 2)
        self.assertGreater(binary_metrics([0], [1e-30])["nll"], 0)

    def test_absent_class(self):
        for label in (0, 1):
            result = binary_metrics([label], [label])
            self.assertEqual(result["accuracy"], 1)
            self.assertEqual(result[f"recall_{label}"], 1)
            self.assertIsNone(result[f"recall_{1 - label}"])
            self.assertIsNone(result["balanced_accuracy"])
            self.assertIsNone(result["roc_auc"])
            json.dumps(result, allow_nan=False)

    def test_reject_invalid_inputs(self):
        invalid = [
            ([], []), ([0], [0, 1]), (0, 0.1), ([[1]], [[0.6]]),
            ([1], [[0.6]]), ([0.5], [0.5]), ([2], [0.9]), ([-1], [0.1]),
            ([math.nan], [0]), (["0"], [0]), ([1], ["0.9"]), ([1], [1j]),
            ([1], [-0.01]), ([0], [1.01]), ([0], [math.inf]), ([1], [math.nan]),
            (np.ma.array([1], mask=True), [1]), ([0], np.ma.array([0], mask=True)),
        ]
        for y, p in invalid:
            with self.subTest(y=y, p=p), self.assertRaises(ValueError):
                binary_metrics(y, p)
        for option, bad in [("bins", [True, 0, -1, 1.5, "15"]),
                            ("threshold", [False, -0.1, 1.1, math.nan, math.inf, "0.5"])]:
            for value in bad:
                with self.subTest(option=option, value=value), self.assertRaises(ValueError):
                    binary_metrics([0], [0], **{option: value})


class AggregateTests(unittest.TestCase):
    def setUp(self):
        self.directions = [(7, 3), (3, 7)]
        self.seeds = [21, 12]
        self.rows = [
            (7, 3, 21, {"accuracy": 1, "roc_auc": None}),
            (3, 7, 12, {"roc_auc": 0.5, "accuracy": 0.25}),
            (3, 7, 21, {"accuracy": 0.75, "roc_auc": 1}),
            (7, 3, 12, {"accuracy": 0.5, "roc_auc": 0}),
        ]

    def test_paired_means_and_undefined_propagation(self):
        result = aggregate(iter(self.rows), directions=self.directions, seeds=self.seeds)
        self.assertEqual(result, {
            "seeds": [12, 21],
            "directions": [
                {"source": 3, "target": 7, "metrics": {"accuracy": 0.5, "roc_auc": 0.75}},
                {"source": 7, "target": 3, "metrics": {"accuracy": 0.75, "roc_auc": None}},
            ],
            "overall": {"accuracy": 0.625, "roc_auc": None},
        })
        reordered = aggregate(reversed(self.rows), directions=reversed(self.directions),
                              seeds=reversed(self.seeds))
        self.assertEqual(json.dumps(result, allow_nan=False), json.dumps(reordered, allow_nan=False))

    def test_single_cell_numpy_identifiers_and_missing_class(self):
        metrics = binary_metrics([1], [0.75])
        result = aggregate([(np.int32(2), 9, 0, metrics)], directions=[(2, 9)],
                           seeds=[np.int64(0)])
        self.assertEqual(result["overall"], metrics)
        json.dumps(result, allow_nan=False)

    def test_reject_invalid_plans(self):
        invalid = [
            ([], self.seeds), (self.directions, []),
            (self.directions * 2, self.seeds), (self.directions, self.seeds * 2),
            ([(3, 3)], [1]), ([(True, 3)], [1]), ([(7, 3.0)], [1]),
            (self.directions, [12, 21.0]), (self.directions, [True]),
        ]
        for pairs, seeds in invalid:
            with self.subTest(pairs=pairs, seeds=seeds), self.assertRaises(ValueError):
                aggregate(self.rows, directions=pairs, seeds=seeds)
        with self.assertRaises(ValueError):
            aggregate([(3, 3, 1, {"accuracy": 1})], directions=[(3, 3)], seeds=[1])

    def test_reject_invalid_grid_cells(self):
        metrics = self.rows[0][3]
        for rows in [[], self.rows[1:], self.rows + [self.rows[0]],
                     self.rows[1:] + [self.rows[1]], self.rows + [(3, 2, 21, metrics)]]:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                aggregate(rows, directions=self.directions, seeds=self.seeds)
        for key in [(3, 7, 99), (7, 2, 21), (7.0, 3, 21), (7, 3, 21.0)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                aggregate([(*key, metrics), *self.rows[1:]], directions=self.directions,
                          seeds=self.seeds)

    def test_reject_invalid_metrics(self):
        for metrics in [None, {}, {1: 0}, {"": 1}, {"nll": -1}, {"accuracy": 99},
                        {"a": "1"}, {"a": math.nan}, {"a": math.inf}, {"a": True}]:
            with self.subTest(metrics=metrics), self.assertRaises(ValueError):
                aggregate([(0, 1, 2, metrics)], directions=[(0, 1)], seeds=[2])
        with self.assertRaises(ValueError):
            aggregate([(7, 3, 21, {"accuracy": 1}), *self.rows[1:]],
                      directions=self.directions, seeds=self.seeds)
