"""Synthetic process boundary from raw TU inputs to a byte-identical rescore."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from sfgda.isolation import restrict
from sfgda.graphs import load_tu
from sfgda.domain import load_domain, write_domain
from sfgda.predictions import check_predictions, save_predictions
from sfgda.evaluation import score_frozen, report_bytes


def worker(role, root, pin):
    raw = root / "toy_graph_indicator.txt"
    edges = root / "toy_A.txt"
    labels = root / "toy_graph_labels.txt"
    shard = root / "prepare" / "graphs.npz"
    predictions = root / "blind" / "pred.npz"
    ids, unit = [2, 0], "synthetic/node/1-0/seed-1/c0"
    if role == "prepare":
        restrict(read_files=[raw, edges], write_dirs=[shard.parent], denied_files=[labels])
        graphs = load_tu(root, "toy")
        print(write_domain(shard, graphs, ids))
    elif role == "blind":
        restrict(read_files=[shard], write_dirs=[predictions.parent], denied_files=[raw, edges, labels])
        graphs = load_domain(shard, sha256=pin)
        # Fixed synthetic outputs, never computed from a label.
        print(save_predictions(predictions, [g.gid for g in graphs], [.9, .1], unit=unit))
    elif role == "freeze":
        restrict(read_files=[predictions], write_dirs=[], denied_files=[shard, labels])
        check_predictions(predictions, sha256=pin, unit=unit, expected_ids=ids)
        print(pin)
    elif role in ("score", "verify"):
        restrict(read_files=[predictions, labels], write_dirs=[], denied_files=[raw, shard])
        result = score_frozen(predictions, sha256=pin, expected_ids=ids, unit=unit,
                              label_path=labels, n_graphs=3, classes=(0, 1))
        sys.stdout.buffer.write(report_bytes(result))
    else:
        raise ValueError(role)


@unittest.skipUnless(sys.platform == "linux" and os.uname().machine == "x86_64",
                     "Linux x86-64 Landlock test")
class RoleTests(unittest.TestCase):
    def test_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "prepare").mkdir()
            (root / "blind").mkdir()
            (root / "toy_graph_indicator.txt").write_bytes(b"1\n1\n2\n3\n3\n")
            (root / "toy_A.txt").write_bytes(b"1,2\n4,5\n")
            (root / "toy_graph_labels.txt").write_bytes(b"0\n0\n1\n")
            env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                       MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
            def run(stage, pin=""):
                p = subprocess.run([sys.executable, "-B", "-c",
                                    "import sys; sys.path.insert(0, 'tests'); "
                                    "from test_roles import worker, Path; "
                                    "worker(sys.argv[1],Path(sys.argv[2]),sys.argv[3])",
                                    stage, str(root), pin], cwd=Path(__file__).resolve().parents[1],
                                   capture_output=True, env=env, timeout=30)
                self.assertEqual(p.returncode, 0, p.stderr.decode())
                return p.stdout

            shard_pin = run("prepare").decode().strip()
            pred_pin = run("blind", shard_pin).decode().strip()
            frozen = run("freeze", pred_pin).decode().strip()
            self.assertEqual(frozen, pred_pin)
            output = run("score", frozen)
            self.assertEqual(output, run("verify", frozen))
            self.assertEqual(json.loads(output)["metrics"]["accuracy"], 1.)
