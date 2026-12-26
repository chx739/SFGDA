import gzip
import hashlib
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from sfgda.evaluation import read_binary_labels, report_bytes, score_frozen
from sfgda.predictions import check_predictions, save_predictions


class EvaluationTests(unittest.TestCase):
    def test_label_formats_and_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            text = Path(tmp) / "toy_graph_labels.txt"
            text.write_bytes(b"-1\r\n+1\r\n-1")
            def labels(path, classes=(-1, 1)):
                return read_binary_labels(path, [1, 0], n_graphs=3, classes=classes).tolist()

            self.assertEqual(labels(text), [1, 0])
            self.assertEqual(labels(text, (1, -1)), [0, 1])
            compressed = Path(tmp) / "graph-label.csv.gz"
            compressed.write_bytes(gzip.compress(b"0\n1\n0\n"))
            self.assertEqual(labels(compressed, (0, 1)), [1, 0])
            for wrong in ((0, 0), (0, 1), (1,), (False, True)):
                with self.assertRaises(ValueError):
                    labels(text, wrong)
            for raw in (b"1\n-1", b"1\n-1\n1\n0\n", b"-1\n2\n1", b"1.0\n-1\n1"):
                text.write_bytes(raw)
                with self.assertRaises(ValueError):
                    labels(text)

    def test_frozen_identity_precedes_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pred.npz"
            pin = save_predictions(path, [3, 0, 1], [.8, .4, .5], unit="test/1")
            labels = Path(tmp) / "labels.txt"
            args = dict(sha256=pin, unit="test/1", expected_ids=[3, 0, 1],
                        n_graphs=4, classes=(0, 1), label_path=labels)
            with patch("sfgda.evaluation.read_binary_labels") as reader:
                for change in ({"sha256": "0"*64}, {"unit": "test/2"},
                               {"expected_ids": [0, 3, 1]}, {"expected_ids": [3, 0]}):
                    with self.assertRaises(ValueError):
                        score_frozen(path, **{**args, **change})
                reader.assert_not_called()
            labels.write_bytes(b"0\n1\n0\n1\n")
            result = score_frozen(path, **args)
            self.assertEqual(result["metrics"]["accuracy"], 1.)
            self.assertEqual(report_bytes(result), report_bytes(dict(reversed(result.items()))))
            path.write_bytes(path.read_bytes() + b"x")
            with self.assertRaises(ValueError):
                score_frozen(path, **args)

    def test_prediction_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "pred.npz"
            for scores in ([0], [1, np.nan], [1, 2], [-1, 0], [[1], [0]]):
                with self.assertRaises(ValueError):
                    save_predictions(p, [1, 2], scores, unit="test")
            np.savez(p, ids=[1, 2], scores=[.5, .2], unit="test", extra=[1])
            with self.assertRaises(ValueError):
                check_predictions(p, sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                                  unit="test", expected_ids=[1, 2])
