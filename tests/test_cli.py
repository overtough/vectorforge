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

    def test_ivf_pq_rerank_build_and_search(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "db.vf")
            npy = os.path.join(tmp, "v.npy")
            ids = os.path.join(tmp, "ids.txt")
            rng = np.random.default_rng(3)
            centers = rng.normal(size=(4, 8)).astype(np.float32)
            X = (
                centers[rng.integers(0, 4, 120)]
                + 0.02 * rng.normal(size=(120, 8))
            ).astype(np.float32)
            np.save(npy, X)
            with open(ids, "w") as f:
                f.write("\n".join(f"v{i}" for i in range(len(X))) + "\n")
            self.assertEqual(run_cli("create", path, "--dim", "8", "--metric", "cosine")[0], 0)
            code, _, err = run_cli("add-batch", path, "--vectors", npy, "--ids", ids)
            self.assertEqual(code, 0, err)
            code, out, err = run_cli(
                "build", path, "--type", "ivf_pq",
                "--nlist", "4", "--nprobe", "2",
                "--n-subquantizers", "4", "--n-centroids", "4",
                "--kmeans-iters", "8", "--pq-kmeans-iters", "5",
                "--rerank-k", "50",
            )
            self.assertEqual(code, 0, err)
            built = json.loads(out)
            self.assertEqual(built["built"], "ivf_pq")
            self.assertEqual(built["rerank_k"], 50)
            code, out, _ = run_cli("info", path)
            info = json.loads(out)
            self.assertEqual(info["index"]["rerank_k"], 50)
            q = X[0].tolist()
            code, out, err = run_cli(
                "search", path, "--vector", json.dumps(q),
                "-k", "5", "--mode", "ann", "--nprobe", "2",
            )
            self.assertEqual(code, 0, err)
            res = json.loads(out)["results"]
            self.assertEqual(len(res), 5)
            self.assertEqual(len({r["id"] for r in res}), 5)
            self.assertAlmostEqual(res[0]["score"], 1.0, places=5)
            # explicit 0 keeps pure ADC; omitted flag defaults to 0
            code, out, err = run_cli(
                "build", path, "--type", "ivf_pq",
                "--nlist", "4", "--nprobe", "2",
                "--n-subquantizers", "4", "--n-centroids", "4",
                "--kmeans-iters", "8", "--pq-kmeans-iters", "5",
                "--rerank-k", "0",
            )
            self.assertEqual(code, 0, err)
            self.assertEqual(json.loads(out)["rerank_k"], 0)
            code, out, err = run_cli(
                "build", path, "--type", "ivf_pq",
                "--nlist", "4", "--nprobe", "2",
                "--n-subquantizers", "4", "--n-centroids", "4",
                "--kmeans-iters", "8", "--pq-kmeans-iters", "5",
            )
            self.assertEqual(code, 0, err)
            self.assertEqual(json.loads(out)["rerank_k"], 0)
            code, out, _ = run_cli("info", path)
            self.assertEqual(json.loads(out)["index"]["rerank_k"], 0)
            # negative or non-integer values and wrong index types are rejected
            code, _, err = run_cli(
                "build", path, "--type", "ivf_pq", "--rerank-k", "-1",
                "--nlist", "4", "--nprobe", "2", "--n-subquantizers", "4",
                "--n-centroids", "4", "--kmeans-iters", "8", "--pq-kmeans-iters", "5",
            )
            self.assertEqual(code, 1)
            self.assertIn("rerank_k", err)
            code, _, err = run_cli(
                "build", path, "--type", "ivf", "--rerank-k", "3",
                "--nlist", "2", "--nprobe", "1", "--kmeans-iters", "3",
            )
            self.assertEqual(code, 1)
            self.assertIn("rerank_k", err)
            code, _, err = run_cli(
                "build", path, "--type", "hnsw", "--rerank-k", "3", "--M", "2",
                "--ef-construction", "5", "--ef-search", "5",
            )
            self.assertEqual(code, 1)
            self.assertIn("rerank_k", err)
            with self.assertRaises(SystemExit) as caught:
                run_cli("build", path, "--type", "ivf_pq", "--rerank-k", "many")
            self.assertEqual(caught.exception.code, 2)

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

    def test_metadata_delete_and_filter(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "db.vf")
            self.assertEqual(run_cli("create", path, "--dim", "2", "--metric", "euclidean")[0], 0)
            for vid, vec, meta in (
                ("a", "[0, 0]", '{"color": "red"}'),
                ("b", "[1, 0]", '{"color": "blue"}'),
                ("c", "[2, 0]", '{"color": "red"}'),
            ):
                code, _, err = run_cli(
                    "add", path, "--id", vid, "--vector", vec, "--metadata", meta
                )
                self.assertEqual(code, 0, err)
            info = json.loads(run_cli("info", path)[1])
            self.assertEqual(
                (info["count"], info["active_count"], info["deleted_count"]), (3, 3, 0)
            )
            code, out, err = run_cli(
                "search", path, "--vector", "[0, 0]", "-k", "5", "--filter", '{"color": "red"}'
            )
            self.assertEqual(code, 0, err)
            self.assertEqual([r["id"] for r in json.loads(out)["results"]], ["a", "c"])
            code, out, err = run_cli("delete", path, "--id", "a")
            self.assertEqual(code, 0, err)
            payload = json.loads(out)
            self.assertEqual((payload["active_count"], payload["deleted_count"]), (2, 1))
            info = json.loads(run_cli("info", path)[1])
            self.assertEqual(
                (info["count"], info["active_count"], info["deleted_count"]), (3, 2, 1)
            )
            code, out, _ = run_cli("search", path, "--vector", "[0, 0]", "-k", "5")
            self.assertEqual([r["id"] for r in json.loads(out)["results"]], ["b", "c"])
            code, out, _ = run_cli(
                "search", path, "--vector", "[0, 0]", "-k", "5", "--filter", '{"color": "red"}'
            )
            self.assertEqual([r["id"] for r in json.loads(out)["results"]], ["c"])
            code, _, err = run_cli("delete", path, "--id", "nope")
            self.assertEqual(code, 1)
            self.assertIn("unknown id", err)


class TestLshSqCLI(unittest.TestCase):
    def _clustered_files(self, tmp, n=80, dim=8, seed=3, noise=0.05):
        rng = np.random.default_rng(seed)
        centers = rng.normal(size=(4, dim)).astype(np.float32)
        points = (
            centers[rng.integers(0, 4, n)] + noise * rng.normal(size=(n, dim))
        ).astype(np.float32)
        npy = os.path.join(tmp, "v.npy")
        ids = os.path.join(tmp, "ids.txt")
        np.save(npy, points)
        with open(ids, "w") as f:
            f.write("\n".join(f"v{i}" for i in range(n)) + "\n")
        return points, npy, ids

    def test_lsh_build_search_info_and_incremental(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "db.vf")
            points, npy, ids = self._clustered_files(tmp, n=80)
            self.assertEqual(run_cli("create", path, "--dim", "8", "--metric", "cosine")[0], 0)
            code, _, err = run_cli("add-batch", path, "--vectors", npy, "--ids", ids)
            self.assertEqual(code, 0, err)
            code, out, err = run_cli(
                "build", path, "--type", "lsh", "--n-tables", "4", "--hash-bits", "6",
                "--probe", "1", "--seed", "9",
            )
            self.assertEqual(code, 0, err)
            built = json.loads(out)
            self.assertEqual(built["built"], "lsh")
            self.assertEqual(
                (built["n_tables"], built["hash_bits"], built["probe"], built["seed"]),
                (4, 6, 1, 9),
            )
            self.assertEqual(built["stored"], 80)
            self.assertGreater(built["buckets"], 0)
            self.assertGreater(built["memory_bytes"], 0)
            info = json.loads(run_cli("info", path)[1])
            self.assertEqual(info["index_type"], "lsh")
            self.assertEqual(info["index"]["type"], "lsh")
            self.assertEqual(info["index"]["n_tables"], 4)
            self.assertEqual(info["index"]["hash_bits"], 6)
            self.assertEqual(info["index"]["probe"], 1)
            self.assertEqual(info["index"]["seed"], 9)

            query = json.dumps(points[5].tolist())
            code, out, err = run_cli(
                "search", path, "--vector", query, "-k", "5", "--mode", "ann", "--probe", "6"
            )
            self.assertEqual(code, 0, err)
            res = json.loads(out)
            self.assertEqual(res["mode"], "ann")
            self.assertEqual(res["index_type"], "lsh")
            self.assertEqual(res["results"][0]["id"], "v5")
            self.assertEqual(len(res["results"]), 5)
            self.assertEqual(len({r["id"] for r in res["results"]}), 5)
            self.assertAlmostEqual(res["results"][0]["score"], 1.0, places=5)
            # auto mode uses the built LSH index
            code, out, err = run_cli("search", path, "--vector", query, "-k", "3")
            self.assertEqual(code, 0, err)
            payload = json.loads(out)
            self.assertEqual((payload["mode"], payload["index_type"]), ("ann", "lsh"))
            self.assertEqual(len(payload["results"]), 3)
            # incremental add stays in sync with the persisted LSH state
            new_vec = (points[5] + 0.01).astype(np.float32)
            code, _, err = run_cli(
                "add", path, "--id", "new", "--vector", json.dumps(new_vec.tolist())
            )
            self.assertEqual(code, 0, err)
            code, out, err = run_cli(
                "search", path, "--vector", json.dumps(new_vec.tolist()), "-k", "10",
                "--mode", "ann", "--probe", "6",
            )
            self.assertEqual(code, 0, err)
            payload = json.loads(out)
            self.assertEqual(payload["results"][0]["id"], "new")
            self.assertIn("new", [r["id"] for r in payload["results"]])
            info = json.loads(run_cli("info", path)[1])
            self.assertEqual((info["count"], info["index"]["stored"]), (81, 81))
            self.assertGreater(info["index"]["memory_bytes"], 0)

    def test_lsh_cli_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "db.vf")
            points, npy, ids = self._clustered_files(tmp, n=20, dim=8, seed=1, noise=0.3)
            self.assertEqual(run_cli("create", path, "--dim", "8", "--metric", "cosine")[0], 0)
            self.assertEqual(run_cli("add-batch", path, "--vectors", npy, "--ids", ids)[0], 0)
            # search flags on a database without any index
            code, _, err = run_cli(
                "search", path, "--vector", json.dumps(points[0].tolist()), "--probe", "1"
            )
            self.assertEqual(code, 1)
            self.assertIn("--probe", err)
            for flags, needle in (
                (["--type", "lsh", "--n-tables", "0"], "n_tables"),
                (["--type", "lsh", "--hash-bits", "0"], "hash_bits"),
                (["--type", "lsh", "--hash-bits", "65"], "hash_bits"),
                (["--type", "lsh", "--probe", "-1"], "probe"),
                (["--type", "lsh", "--bits", "4"], "bits"),
                (["--type", "lsh", "--rerank-k", "2"], "rerank_k"),
                (["--type", "sq", "--n-tables", "2"], "n_tables"),
                (["--type", "sq", "--hash-bits", "6"], "hash_bits"),
                (["--type", "sq", "--probe", "1"], "probe"),
                (["--type", "sq", "--bits", "3"], "bits must be 4 or 8"),
                (["--type", "sq", "--rerank-k", "2"], "rerank_k"),
                (["--type", "hnsw", "--bits", "4"], "bits"),
                (["--type", "ivf", "--hash-bits", "4"], "hash_bits"),
            ):
                with self.subTest(flags=flags):
                    code, out, err = run_cli("build", path, *flags)
                    self.assertEqual(code, 1, err)
                    self.assertEqual(out, "")
                    self.assertIn(needle, err)
            for argv in (
                ("build", path, "--type", "lsh", "--hash-bits", "many"),
                ("build", path, "--type", "sq", "--bits", "many"),
            ):
                with self.assertRaises(SystemExit) as caught:
                    run_cli(*argv)
                self.assertEqual(caught.exception.code, 2)
            # still no index after all rejected builds
            self.assertNotIn("index_type", json.loads(run_cli("info", path)[1]))

            code, _, err = run_cli(
                "build", path, "--type", "lsh", "--n-tables", "2", "--hash-bits", "4",
                "--probe", "0", "--seed", "5",
            )
            self.assertEqual(code, 0, err)
            for flag in ("--ef-search", "--nprobe"):
                with self.subTest(flag=flag):
                    code, _, err = run_cli(
                        "search", path, "--vector", json.dumps(points[0].tolist()), flag, "5"
                    )
                    self.assertEqual(code, 1)
                    self.assertIn(flag, err)
            code, _, err = run_cli(
                "search", path, "--vector", json.dumps(points[0].tolist()), "--probe", "-1"
            )
            self.assertEqual(code, 1)
            self.assertIn("probe", err)
            code, out, err = run_cli(
                "search", path, "--vector", json.dumps(points[0].tolist()), "-k", "5"
            )
            self.assertEqual(code, 0, err)
            self.assertEqual(len(json.loads(out)["results"]), 5)

            # rebuild as SQ replaces LSH; LSH/IVF/HNSW-only flags are rejected
            code, out, err = run_cli("build", path, "--type", "sq", "--bits", "4")
            self.assertEqual(code, 0, err)
            self.assertEqual(json.loads(out)["built"], "sq")
            info = json.loads(run_cli("info", path)[1])
            self.assertEqual(info["index_type"], "sq")
            self.assertNotIn("lsh", info)
            for flag in ("--probe", "--ef-search", "--nprobe"):
                with self.subTest(flag=flag):
                    code, _, err = run_cli(
                        "search", path, "--vector", json.dumps(points[0].tolist()), flag, "1"
                    )
                    self.assertEqual(code, 1)
                    self.assertIn(flag, err)
            # exact mode still works without using the index
            code, out, err = run_cli(
                "search", path, "--vector", json.dumps(points[0].tolist()), "-k", "3",
                "--mode", "exact",
            )
            self.assertEqual(code, 0, err)
            self.assertEqual(json.loads(out)["mode"], "exact")

    def test_sq_build_search_info_and_incremental(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "db.vf")
            points, npy, ids = self._clustered_files(tmp, n=100, dim=8, seed=4, noise=0.02)
            self.assertEqual(run_cli("create", path, "--dim", "8", "--metric", "cosine")[0], 0)
            code, _, err = run_cli("add-batch", path, "--vectors", npy, "--ids", ids)
            self.assertEqual(code, 0, err)
            code, out, err = run_cli("build", path, "--type", "sq", "--bits", "4")
            self.assertEqual(code, 0, err)
            built = json.loads(out)
            self.assertEqual(built["built"], "sq")
            self.assertEqual(
                (built["bits"], built["levels"], built["packed"], built["fitted"]),
                (4, 16, True, True),
            )
            self.assertEqual(built["stored"], 100)
            self.assertEqual(built["codes_shape"], [100, 4])
            self.assertEqual(built["codes_bytes"], 100 * 4)
            self.assertEqual(built["codebook_bytes"], 2 * 8 * 8)
            self.assertEqual(
                built["memory_bytes"],
                built["codebook_bytes"] + built["codes_bytes"] + 100 * 8 + 100,
            )
            info = json.loads(run_cli("info", path)[1])
            self.assertEqual(info["index_type"], "sq")
            self.assertEqual(info["index"]["type"], "sq")
            self.assertEqual(info["index"]["bits"], 4)
            self.assertEqual(info["index"]["codes_shape"], [100, 4])

            query = json.dumps(points[7].tolist())
            code, out, err = run_cli(
                "search", path, "--vector", query, "-k", "5", "--mode", "ann"
            )
            self.assertEqual(code, 0, err)
            payload = json.loads(out)
            self.assertEqual((payload["mode"], payload["index_type"]), ("ann", "sq"))
            self.assertEqual(len(payload["results"]), 5)
            self.assertEqual(len({r["id"] for r in payload["results"]}), 5)
            for r in payload["results"]:
                self.assertGreaterEqual(r["score"], -1.0)
                self.assertLessEqual(r["score"], 1.0)
            code, out, err = run_cli("search", path, "--vector", query, "-k", "3")
            self.assertEqual(code, 0, err)
            self.assertEqual(json.loads(out)["mode"], "ann")
            self.assertEqual(json.loads(out)["index_type"], "sq")

            # incremental add is encoded against the existing affine ranges
            new_vec = (points[7] + 0.01).astype(np.float32)
            code, _, err = run_cli(
                "add", path, "--id", "new", "--vector", json.dumps(new_vec.tolist())
            )
            self.assertEqual(code, 0, err)
            code, out, err = run_cli(
                "search", path, "--vector", json.dumps(new_vec.tolist()), "-k", "200",
                "--mode", "ann",
            )
            self.assertEqual(code, 0, err)
            payload = json.loads(out)
            self.assertIn("new", [r["id"] for r in payload["results"]])
            self.assertEqual(len(payload["results"]), 101)
            info = json.loads(run_cli("info", path)[1])
            self.assertEqual((info["count"], info["index"]["stored"]), (101, 101))
            self.assertEqual(info["index"]["codes_shape"], [101, 4])
            self.assertEqual(info["index"]["codes_bytes"], 101 * 4)

            # rebuilding SQ without --bits keeps the stored 4 bits; override to 8
            code, out, err = run_cli("build", path, "--type", "sq")
            self.assertEqual(code, 0, err)
            built = json.loads(out)
            self.assertEqual((built["bits"], built["packed"], built["levels"]), (4, True, 16))
            code, out, err = run_cli("build", path, "--type", "sq", "--bits", "8")
            self.assertEqual(code, 0, err)
            built = json.loads(out)
            self.assertEqual((built["bits"], built["packed"], built["levels"]), (8, False, 256))
            self.assertEqual(built["codes_shape"], [101, 8])
            self.assertEqual(built["codes_bytes"], 101 * 8)
            info = json.loads(run_cli("info", path)[1])
            self.assertEqual(info["index"]["bits"], 8)
            # with 8-bit codes the stored point is recovered as the top result
            code, out, err = run_cli(
                "search", path, "--vector", query, "-k", "5", "--mode", "ann"
            )
            self.assertEqual(code, 0, err)
            self.assertEqual(json.loads(out)["results"][0]["id"], "v7")
            # search has no --bits flag; argparse rejects it
            with self.assertRaises(SystemExit) as caught:
                run_cli("search", path, "--vector", query, "-k", "5", "--bits", "4")
            self.assertEqual(caught.exception.code, 2)
            # rebuilding as LSH clears the SQ state
            code, out, err = run_cli(
                "build", path, "--type", "lsh", "--n-tables", "2", "--hash-bits", "4",
                "--probe", "0",
            )
            self.assertEqual(code, 0, err)
            info = json.loads(run_cli("info", path)[1])
            self.assertEqual(info["index_type"], "lsh")
            self.assertNotIn("sq", info)


class TestBatchCLI(unittest.TestCase):
    def test_search_batch_workflow(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "db.vf")
            self.assertEqual(run_cli("create", path, "--dim", "3", "--metric", "cosine")[0], 0)
            for vid, vec, meta in (
                ("a", [1, 0, 0], {"color": "red"}),
                ("b", [0, 1, 0], {"color": "blue"}),
                ("c", [0.9, 0.1, 0], {"color": "red"}),
            ):
                code, _, err = run_cli(
                    "add", path, "--id", vid, "--vector", json.dumps(vec),
                    "--metadata", json.dumps(meta),
                )
                self.assertEqual(code, 0, err)
            queries = json.dumps([[1, 0, 0], [0, 1, 0], [0, 0, 1]])

            code, out, err = run_cli("search-batch", path, "--queries", queries, "-k", "2")
            self.assertEqual(code, 0, err)
            payload = json.loads(out)
            self.assertEqual(payload["mode"], "exact")
            self.assertIsNone(payload["index_type"])
            self.assertEqual((payload["k"], payload["workers"], payload["queries"]), (2, 1, 3))
            self.assertGreaterEqual(payload["elapsed_ms"], 0.0)
            self.assertEqual(
                [entry["query_index"] for entry in payload["results"]], [0, 1, 2]
            )
            self.assertEqual(
                [r["id"] for r in payload["results"][0]["results"]], ["a", "c"]
            )
            self.assertEqual(
                [r["id"] for r in payload["results"][1]["results"]], ["b", "c"]
            )
            for i, q in enumerate(json.loads(queries)):
                code, single, _ = run_cli("search", path, "--vector", json.dumps(q), "-k", "2")
                self.assertEqual(code, 0)
                self.assertEqual(payload["results"][i]["results"], json.loads(single)["results"])

            # Worker threads preserve order and give the same results as serial.
            code, out, err = run_cli(
                "search-batch", path, "--queries", queries, "-k", "2", "--workers", "4"
            )
            self.assertEqual(code, 0, err)
            threaded = json.loads(out)
            self.assertEqual(threaded["workers"], 4)
            self.assertEqual(threaded["results"], payload["results"])

            # A metadata filter is applied to every query.
            code, out, err = run_cli(
                "search-batch", path, "--queries", queries, "-k", "2", "--workers", "2",
                "--filter", '{"color": "red"}',
            )
            self.assertEqual(code, 0, err)
            filtered = json.loads(out)
            self.assertEqual(
                [r["id"] for r in filtered["results"][0]["results"]], ["a", "c"]
            )
            for i, q in enumerate(json.loads(queries)):
                code, single, _ = run_cli(
                    "search", path, "--vector", json.dumps(q), "-k", "2",
                    "--filter", '{"color": "red"}',
                )
                self.assertEqual(code, 0)
                self.assertEqual(
                    filtered["results"][i]["results"], json.loads(single)["results"]
                )

            # ANN auto mode + an index-specific override agree with single search.
            code, _, err = run_cli(
                "build", path, "--M", "4", "--ef-construction", "20", "--ef-search", "4"
            )
            self.assertEqual(code, 0, err)
            code, out, err = run_cli(
                "search-batch", path, "--queries", queries, "-k", "2", "--workers", "2",
                "--ef-search", "8",
            )
            self.assertEqual(code, 0, err)
            ann = json.loads(out)
            self.assertEqual((ann["mode"], ann["index_type"]), ("ann", "hnsw"))
            for i, q in enumerate(json.loads(queries)):
                code, single, _ = run_cli(
                    "search", path, "--vector", json.dumps(q), "-k", "2", "--mode", "ann",
                    "--ef-search", "8",
                )
                self.assertEqual(code, 0)
                self.assertEqual(ann["results"][i]["results"], json.loads(single)["results"])

            code, out, err = run_cli("search-batch", path, "--queries", "[]")
            self.assertEqual(code, 0, err)
            self.assertEqual(json.loads(out)["results"], [])

            for text, needle in (
                ("nope", "--queries"),
                ("[[1, 0]]", "shape (3,)"),
                ("[[true, 0, 0]]", "queries[0]"),
                ('{"q": [[1, 0, 0]]}', "--queries"),
            ):
                with self.subTest(queries=text):
                    code, out, err = run_cli("search-batch", path, "--queries", text)
                    self.assertEqual(code, 1)
                    self.assertEqual(out, "")
                    self.assertIn(needle, err)
            code, _, err = run_cli("search-batch", path, "--queries", queries, "--workers", "0")
            self.assertEqual(code, 1)
            self.assertIn("workers", err)
            code, _, err = run_cli("search-batch", path, "--queries", queries, "--nprobe", "2")
            self.assertEqual(code, 1)
            self.assertIn("--nprobe", err)
            with self.assertRaises(SystemExit) as caught:
                run_cli("search-batch", path, "--queries", queries, "--workers", "many")
            self.assertEqual(caught.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
