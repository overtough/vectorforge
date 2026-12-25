"""Tests for the optional native helper and the pure-NumPy optimizations.

They run with the extension built (native vs forced fallback agreement) and
with it missing or disabled (both sides take the pure fallback; correctness
still checked against independent expectations).
"""

from __future__ import annotations

import os
import tempfile
import unittest

import numpy as np

from vectorforge import (
    BruteForceIndex,
    ProductQuantizer,
    ScalarQuantizer,
    VectorForge,
    VectorStore,
    _native,
)
from vectorforge.brute import score_vectors, select_top_k
from vectorforge.metrics import HIGHER_IS_BETTER


def make_data(n=120, dim=16, seed=3, centers=6, noise=0.08):
    rng = np.random.default_rng(seed)
    c = rng.normal(size=(centers, dim)).astype(np.float32)
    X = (c[rng.integers(0, centers, n)] + noise * rng.normal(size=(n, dim))).astype(
        np.float32
    )
    X[0] = 0.0  # zero row
    X[-1] = X[1]  # duplicate row
    Q = rng.normal(size=(10, dim)).astype(np.float32)
    Q[0] = 0.0  # zero query
    return X, Q


def assert_same_results(case, got, expected, *, atol=1e-5, rtol=1e-5, msg=""):
    case.assertEqual([rid for rid, _ in got], [rid for rid, _ in expected], msg)
    np.testing.assert_allclose(
        [score for _, score in got],
        [score for _, score in expected],
        atol=atol,
        rtol=rtol,
        err_msg=msg,
    )


class TestOptimizationFallback(unittest.TestCase):
    def test_native_status_and_disable_context(self):
        status = _native.status()
        self.assertIn("available", status)
        self.assertIn("enabled", status)
        with _native.disabled():
            self.assertFalse(_native.is_enabled())
        self.assertEqual(
            _native.is_enabled(), bool(status["available"]) and status["enabled"]
        )

    def test_missing_native_library_falls_back_gracefully(self):
        saved = (_native._LIB, _native._LIB_PATH, _native._LOAD_ERROR)
        try:
            _native._LIB = None
            _native._LIB_PATH = None
            self.assertFalse(_native.available())
            self.assertFalse(_native.is_enabled())
            two = np.ones((2, 2), dtype=np.float32)
            self.assertIsNone(_native.scan_l2(two, np.ones(2, dtype=np.float32)))
            self.assertIsNone(
                _native.pq_apply_tables(np.ones((2, 2)), np.zeros((1, 2), np.uint8))
            )
            self.assertIsNone(
                _native.sq_gather(np.ones((2, 2)), np.zeros((1, 2), np.uint8), 8, 2)
            )
            X, Q = make_data(n=40, dim=8)
            for metric in ("cosine", "euclidean"):
                store = VectorStore(8, metric)
                store.add_batch((f"v{i}", X[i]) for i in range(len(X)))
                res = BruteForceIndex(store).search(Q[1], 5)
                self.assertEqual(len(res), 5)
                scores = score_vectors(X, Q[1], metric)
                self.assertEqual(scores.shape, (len(X),))
                self.assertEqual(len({rid for rid, _ in res}), 5)
        finally:
            _native._LIB, _native._LIB_PATH, _native._LOAD_ERROR = saved

    def test_row_norms_cache_invalidates_on_append_and_load(self):
        X, _ = make_data(n=30, dim=8)
        store = VectorStore(8, "cosine")
        store.add_batch((f"v{i}", X[i]) for i in range(20))
        first = store.row_norms()
        expected = np.linalg.norm(store.vectors, axis=1).astype(np.float64)
        np.testing.assert_array_equal(first, expected)
        self.assertIs(store.row_norms(), first)  # cached
        self.assertEqual(first.dtype, np.float64)
        store.add_batch((f"v{i}", X[i]) for i in range(20, 30))
        second = store.row_norms()
        self.assertEqual(len(second), 30)
        np.testing.assert_array_equal(
            second, np.linalg.norm(store.vectors, axis=1).astype(np.float64)
        )
        # deleting a row leaves vectors/norms valid (tombstone only)
        store.delete("v3")
        np.testing.assert_array_equal(store.row_norms(), second)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "s.vfstore")
            store.save(path)
            loaded = VectorStore.load(path)
            self.assertIsNone(loaded._norms_cache)
            np.testing.assert_array_equal(
                loaded.row_norms(),
                np.linalg.norm(loaded.vectors, axis=1).astype(np.float64),
            )

    def test_exact_search_all_metrics_fast_path_and_native_fallback_agree(self):
        X, Q = make_data(n=120, dim=16)
        items = [(f"v{i}", X[i], {"group": i % 3}) for i in range(len(X))]
        for metric in ("cosine", "dot", "euclidean"):
            engine = VectorForge(16, metric)
            engine.add_batch(items)
            store = engine.store
            norms = store.row_norms() if metric == "cosine" else None
            # no tombstones: direct contiguous scan fast path
            for q in Q[:4]:
                got = engine.search_exact(q, 10)
                scores = score_vectors(store.vectors, q, metric, norms=norms)
                chosen = select_top_k(scores, 10, HIGHER_IS_BETTER[metric])
                expected = [(store.id_at(int(i)), float(scores[i])) for i in chosen]
                assert_same_results(
                    self, got, expected, atol=0, rtol=0, msg=f"fast {metric}"
                )
            # tombstones, filters and edges
            for rid in ("v2", "v7", "v11"):
                engine.delete(rid)
            for q, k, filt in (
                (Q[1], 5, None),
                (Q[0], 10, None),
                (Q[2], 20, {"group": 1}),
                (Q[3], 7, lambda meta, rid: meta["group"] == 2 and rid != "v5"),
                (X[1], 3, None),
            ):
                got = engine.search_exact(q, k, filter=filt)
                with _native.disabled():
                    ref = engine.search_exact(q, k, filter=filt)
                assert_same_results(self, got, ref, msg=f"{metric} k={k}")
            self.assertEqual(engine.search_exact(Q[1], 0), [])
            all_ids = [rid for rid, _ in engine.search_exact(Q[1], 500)]
            self.assertEqual(len(all_ids), len(X) - 3)
            self.assertTrue(all(rid not in {"v2", "v7", "v11"} for rid in all_ids))

    def test_score_vectors_optional_norms_and_foreign_layouts(self):
        X, Q = make_data(n=40, dim=12)
        q = Q[1]
        norms = np.linalg.norm(X, axis=1).astype(np.float64)
        for metric in ("cosine", "dot", "euclidean"):
            with _native.disabled():
                no_norms = score_vectors(X, q, metric)
                with_norms = score_vectors(
                    X, q, metric, norms=norms if metric == "cosine" else None
                )
            np.testing.assert_array_equal(no_norms, with_norms)
            got = score_vectors(
                X, q, metric, norms=norms if metric == "cosine" else None
            )
            np.testing.assert_allclose(got, no_norms, atol=1e-5, rtol=1e-5)
            f_order = np.asfortranarray(X)
            got_f = score_vectors(
                f_order, q, metric, norms=norms if metric == "cosine" else None
            )
            np.testing.assert_allclose(got_f, no_norms, atol=1e-5, rtol=1e-5)
            got64 = score_vectors(X.astype(np.float64), q.astype(np.float64), metric)
            np.testing.assert_allclose(got64, no_norms, atol=1e-4, rtol=1e-4)
        self.assertEqual(
            score_vectors(np.empty((0, 12), np.float32), q, "cosine").shape, (0,)
        )

    def test_ivf_ivfpq_lsh_sq_native_vs_fallback_agree(self):
        X, Q = make_data(n=96, dim=8, seed=5)
        items = [
            (f"v{i}", X[i], {"g": i % 2, "tag": "even" if i % 2 == 0 else "odd"})
            for i in range(len(X))
        ]
        configs = (
            ("ivf", dict(nlist=8, nprobe=3, kmeans_iters=8, seed=7), [{}]),
            (
                "ivf_pq",
                dict(
                    nlist=8,
                    nprobe=3,
                    n_subquantizers=2,
                    n_centroids=8,
                    kmeans_iters=8,
                    pq_kmeans_iters=5,
                    seed=7,
                    rerank_k=0,
                ),
                [{}, {"rerank_k": 10}, {"nprobe": 1}, {"rerank_k": 0}],
            ),
            ("lsh", dict(n_tables=4, hash_bits=6, probe=1, seed=7), [{}, {"probe": 2}, {"probe": 0}]),
            ("sq", dict(bits=8), [{}]),
            ("sq", dict(bits=4), [{}]),
        )
        for metric in ("cosine", "dot", "euclidean"):
            for name, build_kwargs, search_kwargs in configs:
                engine = VectorForge(8, metric)
                engine.add_batch(items)
                engine.delete("v3")
                engine.delete("v10")
                engine.build_index(name, **build_kwargs)
                for s_kwargs in search_kwargs:
                    for q in (Q[1], Q[2], Q[0]):
                        for k, filt in ((5, None), (3, {"g": 1})):
                            got = engine.search_ann(q, k, filter=filt, **s_kwargs)
                            with _native.disabled():
                                ref = engine.search_ann(q, k, filter=filt, **s_kwargs)
                            tolerance = 1e-4 if name == "sq" else 1e-7
                            assert_same_results(
                                self,
                                got,
                                ref,
                                atol=tolerance,
                                rtol=tolerance,
                                msg=f"{name} {metric} {s_kwargs} k={k}",
                            )

    def test_hnsw_unaffected_by_native_toggle(self):
        X, Q = make_data(n=96, dim=8, seed=5)
        engine = VectorForge(8, "cosine", M=8, ef_construction=40, ef_search=30, seed=7)
        engine.add_batch((f"v{i}", X[i]) for i in range(len(X)))
        engine.build_index("hnsw", seed=7)
        for q in Q[:3]:
            got = engine.search_ann(q, 5)
            with _native.disabled():
                ref = engine.search_ann(q, 5)
            self.assertEqual(got, ref)

    def test_sq_packed4_odd_dimension(self):
        rng = np.random.default_rng(9)
        X = rng.normal(size=(40, 5)).astype(np.float32)
        Q = rng.normal(size=(3, 5)).astype(np.float32)
        for metric in ("cosine", "dot", "euclidean"):
            engine = VectorForge(5, metric)
            engine.add_batch((f"v{i}", X[i]) for i in range(len(X)))
            engine.build_index("sq", bits=4)
            for q in Q:
                got = engine.search_ann(q, 6)
                with _native.disabled():
                    ref = engine.search_ann(q, 6)
                assert_same_results(self, got, ref, atol=1e-9, rtol=1e-9, msg=metric)

    def test_pq_gather_uint8_uint16_matches_fallback_exactly(self):
        rng = np.random.default_rng(4)
        for n_centroids, dtype in ((8, np.uint8), (300, np.uint16)):
            pq = ProductQuantizer(8, n_subquantizers=2, n_centroids=n_centroids)
            pq.codebooks = rng.normal(size=(2, n_centroids, 4)).astype(np.float32)
            pq._fitted = True
            q = rng.normal(size=8).astype(np.float32)
            codes = rng.integers(0, n_centroids, size=(30, 2), dtype=dtype)
            tables = pq.lookup_tables(q, "dot")
            got = pq.apply_tables(tables, codes)
            with _native.disabled():
                ref = pq.apply_tables(tables, codes)
            np.testing.assert_array_equal(got, ref)
            # other integer dtypes (Python lists / int64) must agree too
            got_int = pq.apply_tables(tables, codes.astype(np.int64).tolist())
            with _native.disabled():
                ref_int = pq.apply_tables(tables, codes.astype(np.int64).tolist())
            np.testing.assert_array_equal(got_int, ref_int)

    def test_sq_quantizer_4bit_helpers_unchanged(self):
        sq = ScalarQuantizer(7, bits=4)
        codes = np.random.default_rng(1).integers(0, 16, size=(12, 7), dtype=np.uint8)
        packed = sq.pack_codes(codes)
        np.testing.assert_array_equal(sq.unpack_codes(packed), codes)
        self.assertEqual(packed.shape, (12, 4))

    def test_build_helper_target_name(self):
        from vectorforge import _native_build

        target = _native_build.target_path()
        self.assertTrue(
            target.name.startswith("libvectorforge_native")
            or target.name == "vectorforge_native.dll"
        )


if __name__ == "__main__":
    unittest.main()
