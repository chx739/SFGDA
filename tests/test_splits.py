import hashlib
from pathlib import Path
import tempfile
import unittest

import numpy as np

from sfgda.splits import load_partition, read_partition


class SplitTests(unittest.TestCase):
    def test_synthetic_partitions(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp) / f"{i}.npy" for i in (0, 1)]

            def load(left, right, *, pin=None):
                for p, values in zip(paths, (left, right)):
                    np.save(p, np.array(values), allow_pickle=False)
                pins = [hashlib.sha256(p.read_bytes()).hexdigest() for p in paths]
                if pin is not None:
                    pins[0] = pin
                return read_partition(paths, sha256=pins, n_graphs=4)

            a, b = load([3, 1], [0, 2])
            self.assertEqual((a.tolist(), b.tolist()), ([3, 1], [0, 2]))
            for x, y in (([1, 0], [0, 3]), ([1, 1], [0, 2]), ([1], [0, 2]),
                         ([4, 1], [0, 2]), ([-1, 1], [0, 2]), ([[3, 1]], [0, 2]),
                         ([3., 1.], [0, 2]), ([], [0, 1, 2, 3])):
                with self.subTest(x=x), self.assertRaises(ValueError):
                    load(x, y)
            with self.assertRaises(ValueError):
                load([3, 1], [0, 2], pin="0"*64)

    def test_packaged_rosters_only(self):
        # Public index files only, no raw graphs or class data.
        for dataset, n in (("Mutagenicity", 4337), ("NCI1", 4110), ("DD", 1178),
                           ("PROTEINS", 1113), ("FRANKENSTEIN", 4337), ("ogbg-molhiv", 41127)):
            for shift in ("node", "edge"):
                if dataset == "DD" and shift == "edge":
                    with self.assertRaises(ValueError):
                        load_partition(dataset, shift, n_graphs=n)
                    continue
                parts = load_partition(dataset, shift, n_graphs=n)
                self.assertEqual(len(parts), 4)
                self.assertEqual(sum(map(len, parts)), n)
        with self.assertRaises(ValueError):
            load_partition("NCI1", "node", n_graphs=4111)
