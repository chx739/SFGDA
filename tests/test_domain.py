import hashlib
from pathlib import Path
import tempfile
import unittest

import numpy as np

from sfgda.domain import load_domain, write_domain
from sfgda.graphs import Graph


class DomainTests(unittest.TestCase):
    def test_domain_export(self):
        edge = np.array([[0, 1], [1, 0]])
        graphs = [Graph(i, 2, edge, node_labels=np.array([[i], [3]]),
                        edge_attributes=np.ones((2, 1))) for i in range(3)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "shard.npz"
            pin = write_domain(path, graphs, [2, 0])
            selected = load_domain(path, sha256=pin)
            self.assertEqual([g.gid for g in selected], [2, 0])
            np.testing.assert_array_equal(selected[0].node_labels, [[2], [3]])
            np.testing.assert_array_equal(selected[1].edge_index, edge)
            np.testing.assert_array_equal(selected[1].edge_attributes, np.ones((2, 1)))
            self.assertIsNone(selected[0].edge_labels)
            with self.assertRaises(FileExistsError):
                write_domain(path, graphs, [0])
            with self.assertRaises(ValueError):
                load_domain(path, sha256="0"*64)
            with self.assertRaises(ValueError):
                write_domain(path, graphs[::-1], [0])

            graphs[1] = Graph(1, 1, np.empty((2, 0), dtype=int))
            other = Path(tmp) / "other.npz"
            pin2 = write_domain(other, graphs, [2, 0])
            self.assertEqual(pin, pin2)  # no influence from an invisible graph
            with np.load(other, allow_pickle=False) as z:
                good = dict(z)
            for changes in ({"y": [1, 0]}, {"ids": [0, 0]}, {"node_ptr": [0, 1, 4]},
                            {"edge_ptr": [0, 2, 5]}, {"node_labels": np.array([[0]])}):
                np.savez(other, **{**good, **changes})
                with self.assertRaises(ValueError):
                    load_domain(other, sha256=hashlib.sha256(other.read_bytes()).hexdigest())
