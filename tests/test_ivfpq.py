import io
import json
import os
import struct
import tempfile
import unittest

import numpy as np

from vectorforge import IvfPqIndex, ProductQuantizer, VectorForge


def clustered(n=400, dim=8, nq=30, seed=3, n_centers=8, noise=0.2):
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(n_centers, dim))
    data = centers[rng.integers(0, n_centers, n + nq)] + noise * rng.normal(size=(n + nq, dim))
    return data[:n].astype(np.float32), data[n:].astype(np.float32)


def recall_at_k(ann, exact, k):
    return sum(
        len({i for i, _ in a[:k]} & {i for i, _ in e[:k]}) / k for a, e in zip(ann, exact)
    ) / len(ann)


class TestProductQuantizer(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.x = rng.normal(size=(80, 8)).astype(np.float32)
        self.q = rng.normal(size=8).astype(np.float32)

    def test_param_validation(self):
        with self.assertRaises(ValueError):
            ProductQuantizer(5, n_subquantizers=2)  # dim not divisible
        for kwargs in (
            {"dim": 0},
            {"dim": 8, "n_subquantizers": 0},
            {"dim": 8, "n_subquantizers": True},
            {"dim": 8, "n_centroids": 0},
            {"dim": 8, "kmeans_iters": 0},
            {"dim": 8, "seed": 1.5},
        ):
            with self.assertRaises(ValueError, msg=str(kwargs)):
                ProductQuantizer(**kwargs)

    def test_encode_before_train_and_bad_inputs(self):
        pq = ProductQuantizer(8, n_subquantizers=4, n_centroids=6)
        with self.assertRaises(RuntimeError):
            pq.encode(self.x)
        with self.assertRaises(RuntimeError):
            pq.lookup_tables(self.q, "l2")
        with self.assertRaises(RuntimeError):
            pq.reconstruct(np.zeros((2, 4), dtype=np.uint8))
        with self.assertRaises(RuntimeError):
            pq.write_state(io.BytesIO())
        with self.assertRaises(ValueError):
            pq.train(np.empty((0, 8), dtype=np.float32))
        pq.train(self.x)
        with self.assertRaises(ValueError):
            pq.encode(np.zeros((2, 7), dtype=np.float32))
        with self.assertRaises(ValueError):
            pq.encode(np.full((2, 8), np.nan, dtype=np.float32))
        with self.assertRaises(ValueError):
            pq.lookup_tables(np.zeros(7, dtype=np.float32), "l2")
        with self.assertRaises(ValueError):
            pq.lookup_tables(self.q, "cosine")
        with self.assertRaises(ValueError):
            pq.apply_tables(np.zeros((1, 2), dtype=np.float32), np.zeros((2, 4), dtype=np.uint8))
        with self.assertRaises(ValueError):
            pq.apply_tables(np.zeros((4, 6), dtype=np.float32), np.zeros((2, 5), dtype=np.uint8))
        with self.assertRaises(ValueError):
            pq.apply_tables(np.zeros((4, 6), dtype=np.float32), np.array([[6, 0, 0, 0]]))
        with self.assertRaises(ValueError):
            pq.apply_tables(np.zeros((4, 6), dtype=np.float32), np.array([[0.5, 0, 0, 0]]))

    def test_train_encode_reconstruct_and_tables(self):
        pq = ProductQuantizer(8, n_subquantizers=4, n_centroids=8, kmeans_iters=8, seed=3)
        pq.train(self.x)
        self.assertTrue(pq.fitted)
        self.assertEqual(pq.codebooks.shape, (4, 8, 2))
        codes = pq.encode(self.x)
        self.assertEqual(codes.shape, (80, 4))
        self.assertEqual(codes.dtype.itemsize, 1)
        self.assertTrue(np.all(codes < 8))

        recon = pq.reconstruct(codes)
        self.assertEqual(recon.shape, self.x.shape)
        self.assertTrue(np.all(np.isfinite(recon)))
        mse = float(np.mean((recon - self.x) ** 2))
        self.assertLess(mse, 0.5 * float(np.mean(self.x ** 2)))

        # lookup tables match the definition, sum matches approx_scores
        tables_l2 = pq.lookup_tables(self.q, "l2")
        tables_dot = pq.lookup_tables(self.q, "dot")
        self.assertEqual(tables_l2.shape, (4, 8))
        for m in range(4):
            q_sub = self.q[2 * m : 2 * m + 2]
            diff = pq.codebooks[m] - q_sub
            np.testing.assert_allclose(tables_l2[m], np.sum(diff * diff, axis=1), rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(tables_dot[m], pq.codebooks[m] @ q_sub, rtol=1e-5, atol=1e-5)
        scores = pq.approx_scores(self.q, codes[:5], "l2")
        manual = sum(tables_l2[m, codes[:5, m].astype(np.intp)] for m in range(4))
        np.testing.assert_allclose(scores, manual, rtol=1e-5, atol=1e-5)
        dot_scores = pq.approx_scores(self.q, codes[:5], "dot")
        manual_dot = sum(tables_dot[m, codes[:5, m].astype(np.intp)] for m in range(4))
        np.testing.assert_allclose(dot_scores, manual_dot, rtol=1e-5, atol=1e-5)

    def test_determinism_and_fewer_vectors_than_centroids(self):
        a = ProductQuantizer(8, n_subquantizers=2, n_centroids=16, kmeans_iters=5, seed=4).train(self.x)
        b = ProductQuantizer(8, n_subquantizers=2, n_centroids=16, kmeans_iters=5, seed=4).train(self.x)
        np.testing.assert_array_equal(a.codebooks, b.codebooks)
        np.testing.assert_array_equal(a.encode(self.x), b.encode(self.x))
        small = self.x[:5]
        c = ProductQuantizer(8, n_subquantizers=2, n_centroids=16, kmeans_iters=5, seed=4).train(small)
        codes = c.encode(small)
        self.assertTrue(np.all(codes < 5))  # padded centroids are never selected
        self.assertEqual(codes.shape, (5, 2))
        # empty encode
        self.assertEqual(c.encode(np.empty((0, 8), dtype=np.float32)).shape, (0, 2))

    def test_serialisation_and_uint16_codes(self):
        pq = ProductQuantizer(8, n_subquantizers=4, n_centroids=8, kmeans_iters=5, seed=2).train(self.x)
        codes = pq.encode(self.x)
        buf = io.BytesIO()
        pq.write_state(buf)
        buf.seek(0)
        loaded = ProductQuantizer.from_state(pq.meta(), buf)
        np.testing.assert_array_equal(loaded.codebooks, pq.codebooks)
        np.testing.assert_array_equal(loaded.encode(self.x), codes)
        np.testing.assert_allclose(
            loaded.approx_scores(self.q, codes[:3]), pq.approx_scores(self.q, codes[:3]), rtol=1e-6
        )
        with self.assertRaises(ValueError):
            ProductQuantizer.from_state({"dim": 8}, buf)

        # > 256 centroids -> uint16 codes
        rng = np.random.default_rng(1)
        x = rng.normal(size=(270, 2)).astype(np.float32)
        big = ProductQuantizer(2, n_subquantizers=1, n_centroids=257, kmeans_iters=3, seed=0).train(x)
        self.assertEqual(big.code_dtype.itemsize, 2)
        self.assertEqual(big.meta()["code_dtype"], "uint16")
        c = big.encode(x)
        self.assertEqual(c.dtype.itemsize, 2)
        self.assertTrue(np.all(c < 257))
        buf = io.BytesIO()
        big.write_state(buf)
        buf.seek(0)
        big2 = ProductQuantizer.from_state(big.meta(), buf)
        np.testing.assert_array_equal(big2.codebooks, big.codebooks)

    def test_memory_bytes(self):
        pq = ProductQuantizer(8, n_subquantizers=4, n_centroids=8)
        self.assertEqual(pq.memory_bytes(), 4 * 8 * 2 * 4)


class TestIvfPq(unittest.TestCase):
    def test_exact_when_residuals_are_representable(self):
        rng = np.random.default_rng(5)
        X = rng.normal(size=(12, 4)).astype(np.float32)
        Q = rng.normal(size=(5, 4)).astype(np.float32)
        for metric in ("cosine", "dot", "euclidean"):
            engine = VectorForge(4, metric, seed=1)
            engine.add_batch((f"v{i}", X[i]) for i in range(len(X)))
            engine.build_index(
                "ivf_pq", nlist=2, nprobe=2, n_subquantizers=2, n_centroids=12,
                kmeans_iters=10, pq_kmeans_iters=10,
            )
            for q in Q:
                ann = engine.search_ann(q, 5, nprobe=10)
                exact = engine.search_exact(q, 5)
                self.assertEqual([i for i, _ in ann], [i for i, _ in exact], metric)
                for (_, a), (_, e) in zip(ann, exact):
                    self.assertAlmostEqual(a, e, places=4, msg=metric)

    def test_high_capacity_recall_all_metrics(self):
        X, Q = clustered()
        for metric in ("cosine", "dot", "euclidean"):
            engine = VectorForge(8, metric, seed=5)
            engine.add_batch((f"v{i}", X[i]) for i in range(len(X)))
            engine.build_index(
                "ivf_pq", nlist=8, nprobe=8, n_subquantizers=8, n_centroids=128,
                kmeans_iters=15, pq_kmeans_iters=10,
            )
            ann = [engine.search_ann(q, 10) for q in Q]
            exact = [engine.search_exact(q, 10) for q in Q]
            self.assertGreaterEqual(recall_at_k(ann, exact, 10), 0.9, metric)

    def test_roundtrip_scores_match_decoded_vectors(self):
        """Cosine ADC scores equal dot(q_unit, centroid + decoded residual)."""
        X, Q = clustered(n=120, nq=10)
        engine = VectorForge(8, "cosine", seed=3)
        engine.add_batch((f"v{i}", X[i]) for i in range(len(X)))
        index = engine.build_index(
            "ivf_pq", nlist=4, nprobe=4, n_subquantizers=4, n_centroids=8,
            kmeans_iters=8, pq_kmeans_iters=6,
        )
        q = Q[0]
        q_unit = q / np.linalg.norm(q.astype(np.float64))
        residuals_hat = index.pq.reconstruct(index.codes)
        reconstructed = index.centroids[index.labels] + residuals_hat
        scores = reconstructed @ q_unit.astype(np.float32)
        # verify returned score equals computed ADC score for the returned IDs
        res = index.search(q, 5, nprobe=10)
        for rid, score in res:
            row = engine.store.row_of(rid)
            self.assertAlmostEqual(score, float(np.clip(scores[row], -1.0, 1.0)), places=4)

    def test_k_nprobe_and_query_edges(self):
        X, _ = clustered(n=60, nq=0)
        engine = VectorForge(8, "euclidean")
        engine.add_batch((f"v{i}", X[i]) for i in range(len(X)))
        engine.build_index("ivf_pq", nlist=4, nprobe=2, n_subquantizers=4, n_centroids=8, kmeans_iters=5, pq_kmeans_iters=3)
        self.assertEqual(engine.search_ann(X[0], 0), [])
        self.assertEqual(len(engine.search_ann(X[0], 5)), 5)
        self.assertEqual(len(engine.search_ann(X[0], 500)), 60)
        self.assertEqual(len(engine.search_ann(X[0], 10, nprobe=1)), 10)
        self.assertEqual(len({i for i, _ in engine.search_ann(X[0], 60, nprobe=1)}), 60)
        for bad in (0, -1, 1.5, True, "2"):
            with self.assertRaises(ValueError):
                engine.search_ann(X[0], 5, nprobe=bad)
        for bad_k in (-1, 1.5, True, "2"):
            with self.assertRaises(ValueError):
                engine.search_ann(X[0], bad_k)
        for bad in ([1, 2], [float("nan")] * 8, [[0.0] * 8]):
            with self.assertRaises(ValueError):
                engine.search_ann(bad, 1)

    def test_empty_index_and_incremental_after_empty_build(self):
        engine = VectorForge(8, "cosine")
        engine.build_index("ivf_pq", nlist=4, nprobe=2, n_subquantizers=2, n_centroids=4, kmeans_iters=3, pq_kmeans_iters=2)
        self.assertEqual(engine.index_type, "ivf_pq")
        self.assertEqual(engine.search_ann(np.ones(8, dtype=np.float32), 3), [])
        X, _ = clustered(n=15, nq=0, dim=8)
        for i in range(len(X)):
            engine.add(f"v{i}", X[i])
        self.assertEqual(len(engine), 15)
        self.assertEqual(len(engine.index.labels), 15)
        self.assertEqual(engine.index.codes.shape, (15, 2))
        res = engine.search_ann(X[5], 5, nprobe=100)
        self.assertEqual(len(res), 5)
        self.assertEqual(len({i for i, _ in res}), 5)
        self.assertTrue(all(i in {f"v{j}" for j in range(15)} for i, _ in res))

    def test_incremental_insert(self):
        X, Q = clustered(n=200, dim=8, nq=20)
        engine = VectorForge(8, "cosine", seed=7)
        engine.add_batch((f"v{i}", X[i]) for i in range(150))
        engine.build_index("ivf_pq", nlist=8, nprobe=8, n_subquantizers=8, n_centroids=64, kmeans_iters=10, pq_kmeans_iters=6)
        for i in range(150, 180):
            engine.add(f"v{i}", X[i])
        engine.add_batch((f"v{i}", X[i]) for i in range(180, len(X)))
        self.assertEqual(len(engine), len(X))
        self.assertEqual(len(engine.index.labels), len(X))
        self.assertEqual(engine.index.codes.shape, (len(X), 8))
        self.assertEqual(engine.search_ann(X[199], 1, nprobe=100)[0][0], "v199")

    def test_determinism(self):
        X, Q = clustered(n=150, dim=8, nq=10)
        results, metas, codes = [], [], []
        for _ in range(2):
            engine = VectorForge(8, "cosine", seed=11)
            engine.add_batch((f"v{i}", X[i]) for i in range(len(X)))
            index = engine.build_index(
                "ivf_pq", nlist=4, nprobe=3, n_subquantizers=4, n_centroids=12,
                kmeans_iters=8, pq_kmeans_iters=5,
            )
            results.append([engine.search_ann(q, 8) for q in Q])
            metas.append(index.meta())
            codes.append(index.codes)
        self.assertEqual(results[0], results[1])
        self.assertEqual(metas[0], metas[1])
        np.testing.assert_array_equal(codes[0], codes[1])

    def test_zero_vectors_and_duplicates_cosine(self):
        X = np.array(
            [[0.0] * 4, [1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]],
            dtype=np.float32,
        )
        engine = VectorForge(4, "cosine", seed=2)
        engine.add_batch((f"v{i}", X[i]) for i in range(len(X)))
        index = engine.build_index("ivf_pq", nlist=2, nprobe=2, n_subquantizers=2, n_centroids=4, kmeans_iters=5, pq_kmeans_iters=3)
        self.assertTrue(np.all(index._zero_rows == np.array([True, False, False, False])))
        # zero query: every score is 0.0 (exact cosine convention)
        zero_res = engine.search_ann([0.0, 0.0, 0.0, 0.0], 4, nprobe=2)
        self.assertEqual(len(zero_res), 4)
        self.assertEqual([s for _, s in zero_res], [0.0, 0.0, 0.0, 0.0])
        # zero stored row gets score 0.0
        res = engine.search_ann([1.0, 0.0, 0.0, 0.0], 4, nprobe=2)
        zero_id = [s for i, s in res if i == "v0"][0]
        self.assertEqual(zero_id, 0.0)
        self.assertTrue(all(s >= -1.0 and s <= 1.0 for _, s in res))

    def test_params_and_type_validation(self):
        e = VectorForge(8)
        for kwargs in (
            {"nlist": 0}, {"nprobe": 0}, {"kmeans_iters": 0}, {"pq_kmeans_iters": 0},
            {"n_subquantizers": 3}, {"n_subquantizers": 0}, {"n_centroids": 0}, {"n_centroids": 70000},
            {"n_subquantizers": True}, {"n_centroids": True},
        ):
            with self.assertRaises(ValueError, msg=str(kwargs)):
                IvfPqIndex(e.store, **kwargs)
        with self.assertRaises(ValueError):
            e.build_index("pq")
        with self.assertRaises(RuntimeError):
            e.search_ann([1] * 8, 1)
        with self.assertRaises(ValueError):
            e.build_index("ivf_pq", n_subquantizers=3)  # 3 does not divide dim 8
        with self.assertRaises(ValueError):
            e.build_index("ivf_pq", n_centroids=70000)


class TestIvfPqPersistence(unittest.TestCase):
    def _engine(self):
        X, _ = clustered(n=120, dim=8, nq=0)
        engine = VectorForge(8, "cosine", seed=3)
        engine.add_batch((f"v{i}", X[i]) for i in range(len(X)))
        engine.build_index(
            "ivf_pq", nlist=4, nprobe=2, n_subquantizers=4, n_centroids=12,
            kmeans_iters=6, pq_kmeans_iters=4,
        )
        return engine, X

    def test_round_trip_with_ivfpq(self):
        engine, X = self._engine()
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "db.vf")
            engine.save(path)
            loaded = VectorForge.load(path)
            self.assertEqual(loaded.info(), engine.info())
            self.assertEqual(loaded.index_type, "ivf_pq")
            np.testing.assert_array_equal(loaded.index.centroids, engine.index.centroids)
            np.testing.assert_array_equal(loaded.index.labels, engine.index.labels)
            np.testing.assert_array_equal(loaded.index.codes, engine.index.codes)
            np.testing.assert_array_equal(loaded.index.pq.codebooks, engine.index.pq.codebooks)
            for q in X[:10]:
                self.assertEqual(loaded.search_ann(q, 5), engine.search_ann(q, 5))
                self.assertEqual(loaded.search_exact(q, 5), engine.search_exact(q, 5))
            new_vec = np.ones(8, dtype=np.float32)
            loaded.add("new", new_vec)
            loaded.save(path)
            again = VectorForge.load(path)
            self.assertEqual(again.index_type, "ivf_pq")
            self.assertEqual(again.search_ann(new_vec, 1, nprobe=100)[0][0], "new")
            again.build_index("hnsw", M=4, ef_construction=20, ef_search=10)
            self.assertEqual(again.index_type, "hnsw")
            again.save(path)
            self.assertEqual(VectorForge.load(path).index_type, "hnsw")

    def test_round_trip_empty_ivfpq(self):
        engine = VectorForge(8, "cosine")
        engine.build_index("ivf_pq", nlist=4, n_subquantizers=2, n_centroids=4)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "db.vf")
            engine.save(path)
            loaded = VectorForge.load(path)
            self.assertEqual(loaded.index_type, "ivf_pq")
            self.assertEqual(loaded.index.centroids.shape, (0, 8))
            self.assertEqual(loaded.search_ann(np.ones(8, dtype=np.float32), 3), [])
            loaded.add("a", np.ones(8, dtype=np.float32))
            self.assertEqual(len(loaded.index.labels), 1)
            self.assertEqual(
                loaded.search_ann(np.ones(8, dtype=np.float32), 1, nprobe=10)[0][0], "a"
            )

    def test_load_truncated_ivfpq_state(self):
        engine, _ = self._engine()
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "db.vf")
            engine.save(path)
            with open(path, "rb") as f:
                good = f.read()
            for cut in (1, 4, 20, 120):
                with open(path, "wb") as f:
                    f.write(good[: len(good) - cut])
                with self.assertRaises((ValueError, OSError)):
                    VectorForge.load(path)

    def test_version_2_ivf_file_still_loads(self):
        X, _ = clustered(n=60, dim=8, nq=0)
        engine = VectorForge(8, "cosine", seed=2)
        engine.add_batch((f"v{i}", X[i]) for i in range(len(X)))
        engine.build_index("ivf", nlist=4, nprobe=2, kmeans_iters=5)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "db.vf")
            engine.save(path)
            with open(path, "rb") as f:
                data = f.read()
            magic = b"VFORGE1\n"
            (hlen,) = struct.unpack("<Q", data[len(magic) : len(magic) + 8])
            header = json.loads(data[len(magic) + 8 : len(magic) + 8 + hlen])
            header["version"] = 2
            header.pop("ivf_pq", None)
            new_header = json.dumps(header, ensure_ascii=False).encode("utf-8")
            v2 = (
                magic
                + struct.pack("<Q", len(new_header))
                + new_header
                + data[len(magic) + 8 + hlen :]
            )
            with open(path, "wb") as f:
                f.write(v2)
            loaded = VectorForge.load(path)
            self.assertEqual(loaded.info(), engine.info())
            self.assertEqual(loaded.search_ann(X[0], 5), engine.search_ann(X[0], 5))


if __name__ == "__main__":
    unittest.main()
