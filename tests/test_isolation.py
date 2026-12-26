"""Synthetic filesystem checks. Each Landlock policy lives in a new process."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
import unittest


_ROOT = Path(__file__).resolve().parents[1]
_SUPPORTED = sys.platform == "linux" and os.uname().machine == "x86_64" and sys.maxsize > 2**32
_SETUP = """
import os
from pathlib import Path
import sys
import threading
import unittest
from sfgda.isolation import restrict

check = unittest.TestCase()
root = Path(sys.argv[1])
model, target, source, labels, peer, out = (
    root / name for name in ("model", "target", "source", "labels", "peer", "out")
)
"""


@unittest.skipUnless(_SUPPORTED, "Landlock tests require Linux x86-64")
class IsolationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        for name in ("model", "target", "source", "labels", "peer"):
            (self.root / name).write_bytes(name.encode())
        (self.root / "out").mkdir()

    def worker(self, body):
        result = subprocess.run(
            [sys.executable, "-c", _SETUP + textwrap.dedent(body), str(self.root)],
            cwd=_ROOT, capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_adaptation_then_independent_reader(self):
        self.worker("""
            report = restrict(read_files=[model, target], write_dirs=[out],
                              denied_files=[source, labels])
            check.assertEqual(report["denied"], [str(source), str(labels)])
            check.assertEqual(report["pid"], os.getpid())
            check.assertGreaterEqual(report["abi"], 1)
            check.assertEqual(report["truncate_protected"], report["abi"] >= 3)
            for path in (source, labels, peer):
                with check.assertRaises(PermissionError):
                    path.read_bytes()
            with check.assertRaises(PermissionError):
                os.listdir(root)
            with check.assertRaises(PermissionError):
                target.write_bytes(b"changed")
            if report["truncate_protected"]:
                with check.assertRaises(PermissionError):
                    os.truncate(model, 0)
            with check.assertRaises(PermissionError):
                (root / "outside").write_bytes(b"changed")
            prediction = out / "prediction"
            prediction.write_bytes(model.read_bytes() + target.read_bytes())
            check.assertEqual(prediction.read_bytes(), b"modeltarget")
        """)
        self.assertEqual((self.root / "target").read_bytes(), b"target")
        self.assertEqual((self.root / "model").read_bytes(), b"model")
        self.assertFalse((self.root / "outside").exists())
        self.worker("""
            prediction = out / "prediction"
            restrict(read_files=[prediction, labels], write_dirs=[], denied_files=[source, model])
            check.assertEqual(prediction.read_bytes(), b"modeltarget")
            check.assertEqual(labels.read_bytes(), b"labels")
            with check.assertRaises(PermissionError):
                prediction.write_bytes(b"changed")
            with check.assertRaises(PermissionError):
                target.read_bytes()
        """)

    def test_reject_overbroad_or_unverifiable_policy(self):
        self.worker("""
            alias = root / "alias"
            alias.symlink_to(labels)
            for reads, writes, forbidden in (
                ([root], [out], [labels]),
                ([target], [root], [labels]),
                ([labels], [out], [labels]),
                ([alias], [out], [labels]),
                ([model], [out], []),
            ):
                with check.assertRaises(ValueError):
                    restrict(read_files=reads, write_dirs=writes, denied_files=forbidden)
            with check.assertRaises(FileNotFoundError):
                restrict(read_files=[target], write_dirs=[out], denied_files=[root / "missing"])
            with check.assertRaises(FileNotFoundError):
                restrict(read_files=[target], write_dirs=[root / "missing"], denied_files=[labels])
            os.link(labels, root / "duplicate")
            with check.assertRaises(ValueError):
                restrict(read_files=[root / "duplicate"], write_dirs=[out], denied_files=[source])
        """)

    def test_reject_existing_threads(self):
        self.worker("""
            stop = threading.Event()
            thread = threading.Thread(target=stop.wait)
            thread.start()
            try:
                with check.assertRaisesRegex(RuntimeError, "single-threaded"):
                    restrict(read_files=[target], write_dirs=[out], denied_files=[labels])
            finally:
                stop.set()
                thread.join()
        """)


if __name__ == "__main__":
    unittest.main()
