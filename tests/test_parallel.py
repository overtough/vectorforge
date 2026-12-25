"""Tests for VectorForge.search_batch and the ``search-batch`` CLI command."""

import contextlib
import io
import json
import os
import tempfile
import unittest

import numpy as np

from vectorforge import VectorForge

DIM = 8

# Small builds that still exercise every index's search code path.
INDEX_CASES = {
    "hnsw": (
        dict(M=4, ef_construction=20, ef_search=10),
        dict(ef_search=20),
    ),
    "ivf": (
        dict(nlist=4, nprobe=2, kmeans_iters=10),
        dict(nprobe=3),
    ),
    "ivf_pq": (
        dict(
            nlist=4,
            nprobe=2,
            n_subquantizers=2,
            n_centroids=8,
            kmeans_iters=8,
            pq_kmeans_iters=5,
            rerank_k=5,
        ),
        dict(nprobe=3, rerank_k=8),
    ),
    "lsh": (
        dict(n_tables=4, hash_bits=6, probe=1),
        dict(probe=2),
    ),
    "sq": (dict(bits=4), {}),
}


def run_cli(*argv):
    from vectorforge.cli import main

    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(list(argv))
    return code, out.getvalue(), err.getvalue()


def clustered(n=64, dim=DIM, seed=5, noise=0.08, nq=8):
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(4, dim)).astype(np.float32)
    data = (
        centers[rng.integers(0, 4, n)] + noise * rng.normal(size=(n, dim))
    ).astype(np.float32)
    queries = rng.normal(size=(nq, dim)).astype(np.float32)
    return data, queries


def make_engine(
    index_type=None, index_kwargs=None, metric="cosine", n=64, dim=DIM, nq=8
):
    data, queries = clustered(n=n, dim=dim, nq=nq)
    engine = VectorForge(dim, metric, seed=7)
    engine.add_batch(
        (
            f"v{i}",
            data[i],
            {"group": i % 2, "tag": "even" if i % 2 == 0 else "odd", "row": i},
        )
        for i in range(n)
    )
    if index_type is not None:
        engine.build_index(index_type, **(index_kwargs or {}))
    return engine, queries


def write_db(path, index_type=None, index_kwargs=None, dim=DIM, n=24, seed=11):
    """Save a small clustered engine (with metadata) for CLI tests."""
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(3, dim)).astype(np.float32)
    data = (
        centers[rng.integers(0, 3, n)] + 0.1 * rng.normal(size=(n, dim))
    ).astype(np.float32)
    queries = rng.normal(size=(5, dim)).astype(np.float32)
    engine = VectorForge(dim, "cosine", seed=7)
    engine.add_batch(
        (f"v{i}", data[i], {"group": i % 2, "even": i % 2 == 0}) for i in range(n)
    )
    if index_type is not None:
        engine.build_index(index_type, **(index_kwargs or {}))
    engine.save(path)
    return queries


class TestBatchSearch(unittest.TestCase):
    def test_exact_batch_matches_serial_and_preserves_order(self):
        engine, queries = make_engine(n=40, nq=10)
        self.assertFalse(engine.has_index)
        k = 6
        expected = [engine.search(q, k) for q in queries]
        self.assertEqual(engine.search_batch(queries, k), expected)
        for workers in (1, 2, 3, 8):
            with self.subTest(workers=workers):
                self.assertEqual(engine.search_batch(queries, k, workers=workers), expected)
        # Distinct queries have distinct top hits, so wrong ordering cannot hide.
        self.assertGreater(len({rows[0][0] for rows in expected}), 1)
        # Reversed input order gives reversed per-query results.
        self.assertEqual(
            engine.search_batch(list(reversed(queries)), k, workers=4),
            list(reversed(expected)),
        )
        # 2-D NumPy input and generators are accepted too.
        self.assertEqual(engine.search_batch(np.asarray(queries), k, workers=3), expected)
        self.assertEqual(
            engine.search_batch((q for q in queries), k, workers=2), expected
        )

    def test_empty_queries_and_empty_engine(self):
        engine, _ = make_engine(n=20)
        for queries in ([], (), np.empty((0, DIM), dtype=np.float32), (q for q in [])):
            self.assertEqual(engine.search_batch(queries, k=5, workers=4), [])
        empty = VectorForge(4, "cosine")
        self.assertEqual(empty.search_batch([[1, 0, 0, 0]], k=3, workers=4), [[]])
        self.assertEqual(empty.search_batch([[1, 0, 0, 0]], k=0, workers=2), [[]])
        with self.assertRaises(ValueError):
            empty.search_batch([[1, 0, 0, 0, 0]], k=3, workers=2)

    def test_workers_validation(self):
        engine, queries = make_engine(n=20, nq=3)
        expected = [engine.search(q, 3) for q in queries]
        for workers in (None, 1, 2, 8, np.int64(2)):
            with self.subTest(workers=workers):
                self.assertEqual(engine.search_batch(queries, 3, workers=workers), expected)
        for bad in (0, -1, -5, 1.5, 2.0, "2", True, False, [2]):
            with self.subTest(workers=bad):
                with self.assertRaises(ValueError) as caught:
                    engine.search_batch(queries, 3, workers=bad)
                self.assertIn("workers", str(caught.exception))
        # More workers than queries is allowed; the pool only starts what it needs.
        self.assertEqual(engine.search_batch(queries[:2], 3, workers=64), expected[:2])
        # Arguments are validated before the empty-queries shortcut.
        for kwargs in (dict(workers=0), dict(k=-1), dict(mode="fast")):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    engine.search_batch([], **kwargs)

    def test_all_index_types_match_serial_across_modes_and_k(self):
        for index_type, (build_kw, override) in INDEX_CASES.items():
            engine, queries = make_engine(index_type, build_kw)
            for mode in ("auto", "ann", "exact"):
                for k in (0, 1, 5, 100):
                    expected = [engine.search(q, k, mode=mode) for q in queries]
                    for workers in (2, 4):
                        with self.subTest(
                            index=index_type, mode=mode, k=k, workers=workers
                        ):
                            self.assertEqual(
                                engine.search_batch(queries, k, mode=mode, workers=workers),
                                expected,
                            )
            with self.subTest(index=index_type, overrides=override):
                expected = [engine.search(q, 5, mode="ann", **override) for q in queries]
                for workers in (None, 3, 8):
                    self.assertEqual(
                        engine.search_batch(
                            queries, 5, mode="ann", workers=workers, **override
                        ),
                        expected,
                    )

    def test_metrics_filters_and_deleted_rows_match_serial(self):
        for metric in ("cosine", "dot", "euclidean"):
            for index_type in (None, *INDEX_CASES):
                build_kw = INDEX_CASES[index_type][0] if index_type else None
                engine, queries = make_engine(index_type, build_kw, metric=metric)
                for vector_id in ("v0", "v3", "v17"):
                    engine.delete(vector_id)
                filters = (
                    None,
                    {"group": 1},
                    {"tag": "even", "group": 0},
                    {"group": 99},
                    lambda meta, vid: meta["tag"] == "even"
                    and meta["row"] % 4 == 0,
                    lambda meta, vid: meta["group"] == 1 and int(vid[1:]) % 5 == 0,
                )
                for flt in filters:
                    for k in (1, 5, 100):
                        expected = [
                            engine.search(q, k, filter=flt) for q in queries
                        ]
                        with self.subTest(
                            metric=metric, index=index_type, k=k, filter=flt
                        ):
                            got = engine.search_batch(
                                queries, k, workers=4, filter=flt
                            )
                            self.assertEqual(got, expected)
                            returned = {rid for rows in got for rid, _ in rows}
                            self.assertTrue(
                                returned.isdisjoint({"v0", "v3", "v17"})
                            )
            # The empty-filter case returns one empty list per query.
            engine, queries = make_engine(n=20, nq=3)
            self.assertEqual(
                engine.search_batch(queries, 5, workers=4, filter={"group": 99}),
                [[] for _ in queries],
            )

    def test_single_query_and_errors_propagate(self):
        engine, queries = make_engine("hnsw", INDEX_CASES["hnsw"][0])
        q = queries[0]
        self.assertEqual(engine.search_batch([q], k=4, workers=8), [engine.search(q, 4)])
        self.assertEqual(engine.search_batch([q], k=0, workers=4), [[]])
        for kwargs in (
            dict(k=-1, workers=4),
            dict(k=4, mode="bogus", workers=4),
            dict(k=4, workers=4, rerank_k=5),  # IVF-PQ-only override on HNSW
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    engine.search_batch([q], **kwargs)

        with self.assertRaises(RuntimeError):
            VectorForge(DIM, "cosine").search_batch(
                [q], k=4, mode="ann", workers=4
            )

        # A bad query in the middle of the batch raises and leaves the engine usable.
        bad = [queries[0], [0.0, 0.0, 0.0], queries[1]]
        with self.assertRaises(ValueError):
            engine.search_batch(bad, k=3, workers=4)
        good = engine.search_batch(queries, k=3, workers=4)
        self.assertEqual(good, [engine.search(q, 3) for q in queries])
        # Invalid filter type and an exploding callable filter both propagate.
        with self.assertRaises(ValueError):
            engine.search_batch(queries, k=3, workers=4, filter=42)

        def explode(meta, vid):
            raise RuntimeError("boom")

        with self.assertRaises(RuntimeError):
            engine.search_batch(queries, k=3, workers=4, filter=explode)
        self.assertEqual(engine.search_batch(queries, k=3, workers=4), good)

    def test_repeated_parallel_batches_are_deterministic(self):
        for index_type, (build_kw, override) in INDEX_CASES.items():
            engine, queries = make_engine(index_type, build_kw, nq=16)
            expected = [engine.search(q, 5, **override) for q in queries]
            for run in range(3):
                with self.subTest(index=index_type, run=run):
                    self.assertEqual(
                        engine.search_batch(queries, 5, workers=8, **override),
                        expected,
                    )

    def test_lsh_batch_prewarms_probe_mask_cache(self):
        engine, queries = make_engine("lsh", INDEX_CASES["lsh"][0])
        index = engine.index
        self.assertEqual(index._mask_cache, {})
        expected = [engine.search(q, 5) for q in queries]
        self.assertEqual(engine.search_batch(queries, 5, workers=4), expected)
        # The default probe radius is warmed before workers start, not inside them.
        self.assertEqual(set(index._mask_cache), {index.probe})
        expected = [engine.search(q, 5, probe=2) for q in queries]
        self.assertEqual(
            engine.search_batch(queries, 5, workers=4, probe=2), expected
        )
        self.assertIn(2, index._mask_cache)

    def test_batch_search_leaves_engine_state_unchanged(self):
        for index_type, (build_kw, _override) in INDEX_CASES.items():
            with self.subTest(index=index_type):
                engine, queries = make_engine(index_type, build_kw)
                before = engine.info()
                engine.search_batch(queries, 5, workers=8)
                self.assertEqual(engine.info(), before)
                self.assertEqual(len(engine), 64)


class TestBatchCLI(unittest.TestCase):
    def _single_results(self, path, query, *extra):
        code, out, err = run_cli(
            "search", path, "--vector", json.dumps(query), *extra
        )
        self.assertEqual(code, 0, err)
        return json.loads(out)["results"]

    def test_search_batch_cli_exact_filter_and_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "db.vf")
            queries = write_db(path)
            payload_queries = json.dumps(queries.tolist())
            for workers in (None, "1", "2", "4", "8"):
                argv = ["search-batch", path, "--queries", payload_queries, "-k", "5"]
                if workers is not None:
                    argv += ["--workers", workers]
                code, out, err = run_cli(*argv)
                self.assertEqual(code, 0, err)
                payload = json.loads(out)
                self.assertEqual(payload["mode"], "exact")
                self.assertIsNone(payload["index_type"])
                self.assertEqual(payload["k"], 5)
                self.assertEqual(payload["queries"], len(queries))
                self.assertEqual(payload["workers"], 1 if workers is None else int(workers))
                self.assertGreaterEqual(payload["elapsed_ms"], 0.0)
                self.assertEqual(
                    [entry["query_index"] for entry in payload["results"]],
                    list(range(len(queries))),
                )
                for i, query in enumerate(queries):
                    self.assertEqual(
                        payload["results"][i]["results"],
                        self._single_results(path, query.tolist(), "-k", "5"),
                    )
            # --filter matches single-query search for every query.
            filter_spec = '{"group": 0}'
            code, out, err = run_cli(
                "search-batch", path, "--queries", payload_queries, "-k", "3",
                "--workers", "3", "--filter", filter_spec,
            )
            self.assertEqual(code, 0, err)
            payload = json.loads(out)
            for i, query in enumerate(queries):
                self.assertEqual(
                    payload["results"][i]["results"],
                    self._single_results(
                        path, query.tolist(), "-k", "3", "--filter", filter_spec
                    ),
                )
            # An empty query list succeeds with no per-query entries.
            code, out, err = run_cli(
                "search-batch", path, "--queries", "[]", "--workers", "4"
            )
            self.assertEqual(code, 0, err)
            payload = json.loads(out)
            self.assertEqual((payload["queries"], payload["results"]), (0, []))

    def test_search_batch_cli_ann_matches_single_search(self):
        for index_type, build_kw, search_flags in (
            ("hnsw", dict(M=4, ef_construction=20, ef_search=10), ["--ef-search", "20"]),
            ("ivf", dict(nlist=4, nprobe=2, kmeans_iters=10), ["--nprobe", "3"]),
            (
                "ivf_pq",
                dict(
                    nlist=4, nprobe=2, n_subquantizers=2, n_centroids=8,
                    kmeans_iters=8, pq_kmeans_iters=5, rerank_k=5,
                ),
                ["--nprobe", "3"],
            ),
            ("lsh", dict(n_tables=4, hash_bits=6, probe=1), ["--probe", "2"]),
            ("sq", dict(bits=4), []),
        ):
            with self.subTest(index=index_type), tempfile.TemporaryDirectory() as tmp:
                path = os.path.join(tmp, "db.vf")
                queries = write_db(path, index_type, build_kw)
                payload_queries = json.dumps(queries.tolist())
                code, out, err = run_cli(
                    "search-batch", path, "--queries", payload_queries,
                    "-k", "4", "--mode", "ann", "--workers", "4", *search_flags,
                )
                self.assertEqual(code, 0, err)
                payload = json.loads(out)
                self.assertEqual(payload["mode"], "ann")
                self.assertEqual(payload["index_type"], index_type)
                for i, query in enumerate(queries):
                    self.assertEqual(
                        payload["results"][i]["results"],
                        self._single_results(
                            path, query.tolist(), "-k", "4", "--mode", "ann",
                            *search_flags,
                        ),
                    )

    def test_search_batch_cli_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "db.vf")
            queries = write_db(path)
            query_json = json.dumps(queries[:2].tolist())
            for text, needle in (
                ("not json", "--queries"),
                ('{"q": [[1]]}', "--queries"),
                ("[1, 2, 3]", "queries[0]"),
                ('[[1, 0, 0, 0, 0, 0], [true, false, 0, 0, 0, 0]]', "queries[1]"),
                ('[["a", "b", "c", "d", "e", "f"]]', "queries[0]"),
            ):
                with self.subTest(queries=text):
                    code, out, err = run_cli(
                        "search-batch", path, "--queries", text
                    )
                    self.assertEqual(code, 1, err)
                    self.assertEqual(out, "")
                    self.assertIn(needle, err)
            # Wrong dimension comes from the engine.
            code, _, err = run_cli("search-batch", path, "--queries", "[[1, 0]]")
            self.assertEqual(code, 1)
            self.assertIn("shape (8,)", err)
            for flag, value, needle in (
                ("--workers", "0", "workers"),
                ("--workers", "-1", "workers"),
                ("-k", "-1", "k must be"),
            ):
                with self.subTest(flag=flag, value=value):
                    code, _, err = run_cli(
                        "search-batch", path, "--queries", query_json, flag, value
                    )
                    self.assertEqual(code, 1, err)
                    self.assertIn(needle, err)
            code, _, err = run_cli(
                "search-batch", path, "--queries", query_json, "--filter", "[]"
            )
            self.assertEqual(code, 1)
            self.assertIn("--filter", err)
            code, _, err = run_cli(
                "search-batch", path, "--queries", query_json, "--mode", "ann"
            )
            self.assertEqual(code, 1)
            self.assertIn("no ANN index", err)
            code, _, err = run_cli(
                "search-batch", path, "--queries", query_json, "--ef-search", "5"
            )
            self.assertEqual(code, 1)
            self.assertIn("--ef-search", err)
            for argv in (
                ("search-batch", path, "--queries", query_json, "--workers", "many"),
                ("search-batch", path),
            ):
                with self.subTest(argv=argv):
                    with self.assertRaises(SystemExit) as caught:
                        run_cli(*argv)
                    self.assertEqual(caught.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
