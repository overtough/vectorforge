import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np


def run_cli(*argv):
    from vectorforge.cli import main

    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(list(argv))
    return code, out.getvalue(), err.getvalue()


class TestCLI(unittest.TestCase):
    def test_full_workflow(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "db.vf")
            code, out, _ = run_cli("create", path, "--dim", "3", "--metric", "cosine")
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(out)["dim"], 3)

            for vid, vec in (("a", [1, 0, 0]), ("b", [0, 1, 0]), ("c", [1, 1, 0])):
                code, out, _ = run_cli("add", path, "--id", vid, "--vector", json.dumps(vec))
                self.assertEqual(code, 0)
            self.assertEqual(json.loads(out)["count"], 3)

            code, out, _ = run_cli("info", path)
            self.assertEqual(code, 0)
            info = json.loads(out)
            self.assertEqual(info["count"], 3)
            self.assertFalse(info["has_index"])

            code, out, _ = run_cli("search", path, "--vector", "[1, 0, 0]", "-k", "2")
            self.assertEqual(code, 0)
            res = json.loads(out)
            self.assertEqual(res["mode"], "exact")
            self.assertEqual([r["id"] for r in res["results"]], ["a", "c"])

            code, out, _ = run_cli("build", path, "--M", "4", "--ef-construction", "20", "--ef-search", "10")
            self.assertEqual(code, 0)
            built = json.loads(out)
            self.assertEqual(built["count"], 3)
            self.assertEqual(built["M"], 4)

            code, out, _ = run_cli("info", path)
            self.assertTrue(json.loads(out)["has_index"])

            code, out, _ = run_cli("search", path, "--vector", "[1, 0, 0]", "-k", "2", "--mode", "ann")
            self.assertEqual(code, 0)
            res = json.loads(out)
            self.assertEqual(res["mode"], "ann")
            self.assertEqual(res["results"][0]["id"], "a")

            # auto mode uses the built index
            code, out, _ = run_cli("search", path, "--vector", "[1, 0, 0]", "-k", "1")
            self.assertEqual(json.loads(out)["mode"], "ann")

            # adding after build keeps index in sync and persists
            code, out, _ = run_cli("add", path, "--id", "d", "--vector", "[1, 0, 0]")
            self.assertEqual(code, 0)
            code, out, _ = run_cli("info", path)
            self.assertEqual(json.loads(out)["count"], 4)

    def test_add_batch(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "db.vf")
            npy = os.path.join(tmp, "v.npy")
            ids = os.path.join(tmp, "ids.txt")
            run_cli("create", path, "--dim", "2", "--metric", "euclidean")
            np.save(npy, np.array([[0, 0], [3, 4], [1, 1]], dtype=np.float32))
            with open(ids, "w") as f:
                f.write("a\nb\nc\n")
            code, out, _ = run_cli("add-batch", path, "--vectors", npy, "--ids", ids)
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(out)["added"], 3)
            code, out, _ = run_cli("search", path, "--vector", "[0, 0]", "-k", "1")
            self.assertEqual(json.loads(out)["results"][0]["id"], "a")
            self.assertAlmostEqual(json.loads(out)["results"][0]["score"], 0.0)

    def test_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = os.path.join(tmp, "missing.vf")
            code, _, err = run_cli("info", missing)
            self.assertEqual(code, 1)
            self.assertIn("error:", err)

            path = os.path.join(tmp, "db.vf")
            run_cli("create", path, "--dim", "2")
            code, _, err = run_cli("search", path, "--vector", "[1, 0]", "--mode", "ann")
            self.assertEqual(code, 1)
            self.assertIn("no ANN index", err)
            code, _, err = run_cli("add", path, "--id", "a", "--vector", "[1]")
            self.assertEqual(code, 1)
            code, _, err = run_cli("add", path, "--id", "a", "--vector", "not-json")
            self.assertEqual(code, 1)

    def test_module_entrypoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "db.vf")
            root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            proc = subprocess.run(
                [sys.executable, "-m", "vectorforge", "create", path, "--dim", "2"],
                cwd=root,
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(json.loads(proc.stdout)["dim"], 2)
            self.assertTrue(os.path.exists(path))


if __name__ == "__main__":
    unittest.main()
