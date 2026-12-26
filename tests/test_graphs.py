"""Synthetic fixtures only. OS-level access controls are checked separately."""

import gzip
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from sfgda.graphs import Graph, TU_FIELDS, load_ogb, load_tu


class GraphTests(unittest.TestCase):
    def test_constructor_checks_structure(self):
        edges = np.array([[0], [1]])
        bad_inputs = [
            (-1, 2, edges), (False, 2, edges), (0, 0, edges), (0, 2.0, edges),
            (0, 2, edges.T), (0, 2, edges.ravel()), (0, 2, edges.astype(float)),
            (0, 2, edges - 1), (0, 2, edges + 1),
        ]
        for args in bad_inputs:
            with self.subTest(args=args), self.assertRaises(ValueError):
                Graph(*args)

    def test_constructor_checks_features(self):
        edges = np.array([[0], [1]])
        bad_fields = [
            {"node_labels": np.zeros((2, 1), dtype=float)},
            {"node_attributes": np.empty((2, 0))},
            {"node_attributes": np.array([1, 2])},
            {"node_attributes": np.array([[1], [np.nan]])},
            {"edge_labels": np.ones((2, 1), dtype=int)},
            {"edge_labels": np.array([["id"]])},
            {"edge_attributes": np.array([[np.inf]])},
            {"edge_attributes": np.zeros((1, 1, 1))},
        ]
        for fields in bad_fields:
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                Graph(0, 2, edges, **fields)


class ReaderTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def tu(self, field, content):
        (self.root / f"Toy_{field}.txt").write_bytes(content.encode("ascii"))

    def ogb(self, field, content):
        (self.root / f"{field}.csv.gz").write_bytes(gzip.compress(content.encode("ascii")))

    def test_tu_keeps_graph_order_local_ids_and_all_edge_records(self):
        self.tu("graph_indicator", "2\n1\n2\n1\n3\n")
        self.tu("A", "3,1\n4, 2\n3,1\n1,1\n")
        self.tu("node_labels", "-5\n20\n10\n40\n80\n")
        self.tu("node_attributes", "1,2\n3.5,-4\n5,6\n7,8e-1\n9,10\n")
        self.tu("edge_labels", "9\n7\n5\n-3\n")
        self.tu("edge_attributes", ".1\n.2\n.3\n.4\n")
        graphs = load_tu(self.root, "Toy", fields=TU_FIELDS)
        self.assertEqual([(g.gid, g.num_nodes) for g in graphs], [(0, 2), (1, 2), (2, 1)])
        first, second, third = graphs
        np.testing.assert_array_equal(first.edge_index, [[1], [0]])
        np.testing.assert_array_equal(first.node_labels, [[20], [40]])
        np.testing.assert_array_equal(first.node_attributes, [[3.5, -4], [7, .8]])
        np.testing.assert_array_equal(second.node_labels, [[-5], [10]])
        np.testing.assert_array_equal(second.edge_index, [[1, 1, 0], [0, 0, 0]])
        np.testing.assert_array_equal(second.edge_labels, [[9], [5], [-3]])
        np.testing.assert_array_equal(second.edge_attributes, [[.1], [.3], [.4]])
        self.assertEqual(third.edge_index.shape, (2, 0))
        self.assertEqual(third.edge_labels.shape, (0, 1))

    def test_tu_structure_only_never_opens_extra_files(self):
        self.tu("graph_indicator", "1\n")
        self.tu("A", "")
        self.tu("graph_labels", "forbidden\n")
        self.tu("node_labels", "not requested\n")
        with patch("sfgda.graphs.open", create=True, wraps=open) as opened:
            (graph,) = load_tu(self.root, "Toy")
        self.assertCountEqual([c.args[0].name for c in opened.call_args_list],
                              ["Toy_A.txt", "Toy_graph_indicator.txt"])
        self.assertTrue(all(getattr(graph, field) is None for field in TU_FIELDS))
        self.assertEqual(graph.edge_index.shape, (2, 0))
        with self.assertRaises(FileNotFoundError):
            load_tu(self.root, "Toy", fields=["edge_labels"])

    def test_tu_denies_unknown_fields_before_io(self):
        for fields in (["graph_labels"], ["graph_attributes"], ["edge_labels"] * 2):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                load_tu(self.root, "Toy", fields=fields)
        with self.assertRaises(ValueError):
            load_tu(self.root, "../Toy")

    def test_tu_rejects_redirected_feature_file(self):
        self.tu("graph_indicator", "1\n")
        self.tu("A", "")
        self.tu("graph_labels", "17\n")
        (self.root / "Toy_node_labels.txt").symlink_to("Toy_graph_labels.txt")
        with self.assertRaises(ValueError):
            load_tu(self.root, "Toy", fields=["node_labels"])

    def test_tu_continuous_only_and_unrelated_records(self):
        self.tu("graph_indicator", "1\n2\n")
        self.tu("A", "")
        for other in ("1", "9e16"):
            self.tu("node_attributes", f"0.5,1,2\n-1,{other},3\n")
            first, _ = load_tu(self.root, "Toy", fields=["node_attributes"])
            np.testing.assert_array_equal(first.node_attributes, [[.5, 1, 2]])
            self.assertIsNone(first.node_labels)

    def test_tu_invalid_structure_or_fields(self):
        invalid = [
            ("graph_indicator", "1\n3\n3\n"), ("graph_indicator", "0\n1\n"),
            ("A", "1,3\n"), ("A", "0,1\n"), ("A", "4,1\n"),
            ("A", "1,2.0\n"), ("A", "1,2,3\n"),
            ("node_labels", "1\n2\n"), ("node_labels", "1\n\n2\n3\n"),
            ("node_attributes", "1\nnan\n3\n"), ("node_attributes", "1,2\n2\n3\n"),
            ("edge_labels", "1\n2\n"),
        ]
        for field, bad in invalid:
            self.tu("graph_indicator", "1\n1\n2\n")
            self.tu("A", "1,2\n")
            self.tu(field, bad)
            with self.subTest(field=field, bad=bad), self.assertRaises(ValueError):
                load_tu(self.root, "Toy", fields=[field] if field in TU_FIELDS else [])

    def ogb_fixture(self):
        self.ogb("num-node-list", "1\n2\n")
        self.ogb("num-edge-list", "0\n2\n")
        self.ogb("edge", "1,0\n0,0\n")
        self.ogb("node-feat", "8,9\n4,5\n6,7\n")
        self.ogb("edge-feat", "99\n-1\n")
        self.ogb("graph-label", "forbidden\n")

    def test_ogb_keeps_raw_local_edges_and_feature_rows(self):
        self.ogb_fixture()
        with patch("sfgda.graphs.gzip.open", wraps=gzip.open) as opened:
            first, second = load_ogb(self.root)
        self.assertCountEqual(
            [c.args[0].name for c in opened.call_args_list],
            [f"{name}.csv.gz" for name in
             ("num-node-list", "num-edge-list", "edge", "node-feat", "edge-feat")],
        )
        self.assertEqual((first.gid, second.gid), (0, 1))
        self.assertEqual(first.edge_attributes.shape, (0, 1))
        self.assertEqual(second.node_attributes.dtype, np.int64)
        self.assertIsNone(second.node_labels)
        self.assertIsNone(second.edge_labels)
        np.testing.assert_array_equal(second.edge_index, [[1, 0], [0, 0]])
        np.testing.assert_array_equal(second.node_attributes, [[4, 5], [6, 7]])
        np.testing.assert_array_equal(second.edge_attributes, [[99], [-1]])

    def test_ogb_checks_counts_and_local_endpoints(self):
        for field, bad in (
            ("num-node-list", "0\n3\n"), ("num-edge-list", "2\n"),
            ("num-edge-list", "-1\n3\n"), ("num-node-list", "2\n2\n"),
            ("edge-feat", "1\n"), ("node-feat", "1\n2\n3.5\n"),
            ("edge", "2,0\n1,0\n"), ("edge", "0,-1\n1,0\n"),
        ):
            self.ogb_fixture()
            self.ogb(field, bad)
            with self.subTest(field=field, bad=bad), self.assertRaises(ValueError):
                load_ogb(self.root)
