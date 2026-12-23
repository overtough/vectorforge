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

    def test_ivf_build_and_search(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "db.vf")
            code, _, _ = run_cli("create", path, "--dim", "2", "--metric", "cosine")
            self.assertEqual(code, 0)
            points = [(1.0, 0.0), (0.98, 0.2), (0.0, 1.0), (0.1, 0.99), (-1.0, 0.0)]
            for i, (x, y) in enumerate(points):
                code, _, _ = run_cli("add", path, "--id", f"p{i}", "--vector", json.dumps([x, y]))
                self.assertEqual(code, 0)

            code, out, err = run_cli(
                "build", path, "--type", "ivf", "--nlist", "2", "--nprobe", "1", "--kmeans-iters", "5"
            )
            self.assertEqual(code, 0, err)
            built = json.loads(out)
            self.assertEqual(built["built"], "ivf")
            self.assertEqual(built["nlist"], 2)
            self.assertEqual(built["clusters"], 2)
            self.assertEqual(built["nprobe"], 1)

            code, out, _ = run_cli("info", path)
            info = json.loads(out)
            self.assertEqual(info["index_type"], "ivf")
            self.assertEqual(info["index"]["nprobe"], 1)

            code, out, err = run_cli(
                "search", path, "--vector", "[1, 0]", "-k", "2", "--mode", "ann", "--nprobe", "2"
            )
            self.assertEqual(code, 0, err)
            res = json.loads(out)
            self.assertEqual(res["index_type"], "ivf")
            self.assertEqual(res["results"][0]["id"], "p0")

            # incremental add after an IVF build keeps the lists in sync
            code, _, _ = run_cli("add", path, "--id", "p5", "--vector", "[0.6, 0.8]")
            self.assertEqual(code, 0)
            code, out, _ = run_cli(
                "search", path, "--vector", "[0.6, 0.8]", "-k", "1", "--mode", "ann", "--nprobe", "2"
            )
            self.assertEqual(json.loads(out)["results"][0]["id"], "p5")

            # index-specific flags are rejected for the wrong index type
            code, _, err = run_cli("search", path, "--vector", "[1, 0]", "--mode", "ann", "--ef-search", "5")
            self.assertEqual(code, 1)
            self.assertIn("--ef-search", err)

            # rebuilding the same file as HNSW replaces the IVF index
            code, out, _ = run_cli("build", path, "--type", "hnsw", "--M", "2", "--ef-construction", "5", "--ef-search", "5")
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(out)["built"], "hnsw")
            code, _, err = run_cli("search", path, "--vector", "[1, 0]", "--mode", "ann", "--nprobe", "2")
            self.assertEqual(code, 1)
            self.assertIn("--nprobe", err)

    def test_ivf_pq_build_and_search(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "db.vf")
            code, _, _ = run_cli("create", path, "--dim", "4", "--metric", "cosine")
            self.assertEqual(code, 0)
            points = [[1, 0, 0, 0], [0.9, 0.1, 0, 0], [0, 1, 0, 0], [0, 0.9, 0.1, 0], [0, 0, 1, 0]]
            for i, vec in enumerate(points):
                code, _, _ = run_cli("add", path, "--id", f"p{i}", "--vector", json.dumps(vec))
                self.assertEqual(code, 0)
            code, out, err = run_cli(
                "build", path, "--type", "ivf_pq",
                "--nlist", "2", "--nprobe", "2",
                "--n-subquantizers", "2", "--n-centroids", "4",
                "--kmeans-iters", "5", "--pq-kmeans-iters", "5",
            )
            self.assertEqual(code, 0, err)
            built = json.loads(out)
            self.assertEqual(built["built"], "ivf_pq")
            self.assertEqual(built["n_subquantizers"], 2)
            self.assertEqual(built["n_centroids"], 4)
            self.assertEqual(built["clusters"], 2)
            code, out, _ = run_cli("info", path)
            info = json.loads(out)
            self.assertEqual(info["index_type"], "ivf_pq")
            self.assertEqual(info["index"]["type"], "ivf_pq")
            code, out, err = run_cli(
                "search", path, "--vector", "[1, 0, 0, 0]", "-k", "2", "--mode", "ann", "--nprobe", "2"
            )
            self.assertEqual(code, 0, err)
            res = json.loads(out)
            self.assertEqual(res["index_type"], "ivf_pq")
            self.assertEqual(res["results"][0]["id"], "p0")
            code, _, err = run_cli("search", path, "--vector", "[1, 0, 0, 0]", "--mode", "ann", "--ef-search", "5")
            self.assertEqual(code, 1)
            self.assertIn("--ef-search", err)
            # incremental add then search keeps codes/labels in sync
            code, _, _ = run_cli("add", path, "--id", "p5", "--vector", "[0, 0, 0, 1]")
            self.assertEqual(code, 0)
            code, out, _ = run_cli(
                "search", path, "--vector", "[0, 0, 0, 1]", "-k", "6", "--mode", "ann", "--nprobe", "2"
            )
            self.assertEqual(code, 0)
            self.assertIn("p5", [r["id"] for r in json.loads(out)["results"]])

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
