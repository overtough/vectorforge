import json
import os
import struct
import tempfile
import unittest

import numpy as np

from vectorforge import IvfFlatIndex, VectorForge
from vectorforge.ivf import kmeans


def clustered(n=400, dim=16, nq=30, seed=0, n_centers=10, noise=0.1):
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(n_centers, dim))
    data = centers[rng.integers(0, n_centers, n + nq)] + noise * rng.normal(size=(n + nq, dim))
    return data[:n].astype(np.float32), data[n:].astype(np.float32)


def recall_at_k(ann, exact, k):
    total = 0.0
    for a, e in zip(ann, exact):
        total += len({i for i, _ in a[:k]} & {i for i, _ in e[:k]}) / k
    return total / len(ann)


class TestIvfFlat(unittest.TestCase):
    def test_probe_all_matches_exact_all_metrics(self):
        X, Q = clustered(n=400, nq=20)
        for metric in ("cosine", "dot", "euclidean"):
            engine = VectorForge(16, metric, seed=5)
            engine.add_batch((f"v{i}", X[i]) for i in range(len(X)))
            engine.build_index("ivf", nlist=8, nprobe=8, kmeans_iters=15)
            for q in Q:
                ann = engine.search_ann(q, 10)
                exact = engine.search_exact(q, 10)
                self.assertEqual([i for i, _ in ann], [i for i, _ in exact], metric)
                for (_, a), (_, e) in zip(ann, exact):
                    self.assertAlmostEqual(a, e, places=10, msg=metric)

    def test_recall_with_few_probes(self):
        X, Q = clustered(n=800, nq=40, seed=3)
        engine = VectorForge(16, "cosine", seed=4)
        engine.add_batch((f"v{i}", X[i]) for i in range(len(X)))
        engine.build_index("ivf", nlist=16, nprobe=4, kmeans_iters=20)
        ann = [engine.search_ann(q, 10) for q in Q]
        exact = [engine.search_exact(q, 10) for q in Q]
        self.assertGreaterEqual(recall_at_k(ann, exact, 10), 0.9)

    def test_self_query_top1(self):
        X, _ = clustered(n=200)
        for metric in ("cosine", "euclidean"):
            engine = VectorForge(16, metric)
            engine.add_batch((f"v{i}", X[i]) for i in range(len(X)))
            engine.build_index("ivf", nlist=8, nprobe=8, kmeans_iters=10)
            for i in (0, 7, 199):
                self.assertEqual(engine.search_ann(X[i], 1)[0][0], f"v{i}", (metric, i))

    def test_effective_clusters_clamped(self):
        X, _ = clustered(n=5, nq=0)
        engine = VectorForge(16, "cosine")
        engine.add_batch((f"v{i}", X[i]) for i in range(len(X)))
        index = engine.build_index("ivf", nlist=50, nprobe=1, kmeans_iters=5)
        self.assertEqual(index.centroids.shape, (5, 16))
        self.assertEqual(index.meta()["clusters"], 5)
        self.assertEqual(index.meta()["nlist"], 50)
        self.assertEqual(len(engine.search_ann(X[0], 5)), 5)

    def test_k_edge_cases(self):
        X, _ = clustered(n=40)
        engine = VectorForge(16, "cosine")
        engine.add_batch((f"v{i}", X[i]) for i in range(len(X)))
        engine.build_index("ivf", nlist=4, nprobe=2, kmeans_iters=5)
        self.assertEqual(engine.search_ann(X[0], 0), [])
        self.assertEqual(len(engine.search_ann(X[0], 5)), 5)
        self.assertEqual(len(engine.search_ann(X[0], 500)), 40)
        # nprobe=1 still returns k results by probing further lists
        self.assertEqual(len(engine.search_ann(X[0], 10, nprobe=1)), 10)
        self.assertEqual(len({i for i, _ in engine.search_ann(X[0], 40, nprobe=1)}), 40)
        for bad in (0, -1, 1.5, True, "2"):
            with self.assertRaises(ValueError):
                engine.search_ann(X[0], 5, nprobe=bad)
        for bad_k in (-1, 1.5, True, "2"):
            with self.assertRaises(ValueError):
                engine.search_ann(X[0], bad_k)

    def test_empty_index(self):
        engine = VectorForge(4, "cosine")
        engine.build_index("ivf", nlist=4)
        self.assertTrue(engine.has_index)
        self.assertEqual(engine.index_type, "ivf")
        self.assertEqual(engine.search_ann([1, 0, 0, 0], 3), [])
        self.assertEqual(engine.search_ann([1, 0, 0, 0], 0), [])

    def test_empty_build_then_incremental_insert(self):
        X, _ = clustered(n=12)
        engine = VectorForge(16, "cosine")
        engine.build_index("ivf", nlist=4, nprobe=4, kmeans_iters=5)
        for i in range(len(X)):
            engine.add(f"v{i}", X[i])
        self.assertEqual(len(engine), 12)
        self.assertGreater(len(engine.index.labels), 0)
        self.assertEqual(engine.search_ann(X[5], 1, nprobe=100)[0][0], "v5")

    def test_incremental_insert(self):
        X, Q = clustered(n=200, nq=20)
        engine = VectorForge(16, "cosine", seed=9)
        engine.add_batch((f"v{i}", X[i]) for i in range(150))
        engine.build_index("ivf", nlist=8, nprobe=8, kmeans_iters=10)
        for i in range(150, 180):
            engine.add(f"v{i}", X[i])
        engine.add_batch((f"v{i}", X[i]) for i in range(180, len(X)))
        self.assertEqual(len(engine), len(X))
        self.assertEqual(len(engine.index.labels), len(X))
        self.assertEqual(engine.search_ann(X[199], 1)[0][0], "v199")
        ann = [engine.search_ann(q, 10) for q in Q]
        exact = [engine.search_exact(q, 10) for q in Q]
        self.assertGreaterEqual(recall_at_k(ann, exact, 10), 0.85)

    def test_determinism(self):
        X, Q = clustered(n=150)
        results, metas, centroids = [], [], []
        for _ in range(2):
            engine = VectorForge(16, "cosine", seed=11)
            engine.add_batch((f"v{i}", X[i]) for i in range(len(X)))
            index = engine.build_index("ivf", nlist=8, nprobe=3, kmeans_iters=10)
            results.append([engine.search_ann(q, 8) for q in Q[:10]])
            metas.append(index.meta())
            centroids.append(index.centroids)
        self.assertEqual(results[0], results[1])
        self.assertEqual(metas[0], metas[1])
        np.testing.assert_array_equal(centroids[0], centroids[1])

    def test_duplicates_and_zero_vectors(self):
        X = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]], dtype=np.float32)
        for metric in ("cosine", "dot", "euclidean"):
            engine = VectorForge(2, metric)
            engine.add_batch((f"row{i}", X[i]) for i in range(len(X)))
            index = engine.build_index("ivf", nlist=4, nprobe=4, kmeans_iters=10)
            self.assertTrue(np.all(np.isfinite(index.centroids)))
            self.assertEqual(len(index.centroids), 4)
            res = engine.search_ann([0.0, 1.0], 3, nprobe=4)
            self.assertEqual(len(res), 3)
            self.assertEqual(len({i for i, _ in res}), 3)
            self.assertTrue(all(len(i) == 4 for i, _ in res))

    def test_query_validation(self):
        engine = VectorForge(2, "cosine")
        engine.add("a", [1, 2])
        engine.build_index("ivf", nlist=2, kmeans_iters=2)
        for bad in ([1, 2, 3], [float("nan"), 0.0], [[1, 2]]):
            with self.assertRaises(ValueError):
                engine.search_ann(bad, 1)

    def test_params_validation(self):
        store = VectorForge(2).store
        for kwargs in ({"nlist": 0}, {"nlist": "4"}, {"nprobe": 0}, {"kmeans_iters": 0}, {"seed": 1.5}):
            with self.assertRaises(ValueError, msg=str(kwargs)):
                IvfFlatIndex(store, **kwargs)
        engine = VectorForge(2)
        with self.assertRaises(ValueError):
            engine.build_index("bogus")

    def test_search_ann_requires_index(self):
        engine = VectorForge(2, "cosine")
        engine.add("a", [1, 0])
        with self.assertRaises(RuntimeError):
            engine.search_ann([1, 0], 1)
        engine.build_index("ivf", nlist=1, kmeans_iters=1)
        self.assertEqual(engine.index_type, "ivf")
        self.assertEqual(engine.search([1, 0], 1, mode="auto")[0][0], "a")

    def test_meta_and_memory(self):
        X, _ = clustered(n=60)
        engine = VectorForge(16, "cosine")
        engine.add_batch((f"v{i}", X[i]) for i in range(len(X)))
        index = engine.build_index("ivf", nlist=4, nprobe=2, kmeans_iters=5)
        meta = index.meta()
        self.assertEqual(meta["type"], "ivf")
        self.assertEqual(meta["nlist"], 4)
        self.assertEqual(meta["clusters"], 4)
        self.assertEqual(meta["nprobe"], 2)
        self.assertEqual(meta["kmeans_iters"], 5)
        self.assertGreater(index.memory_bytes(), 0)
        self.assertEqual(sum(len(a) for a in index._lists), len(X))
        info = engine.info()
        self.assertEqual(info["index_type"], "ivf")
        self.assertEqual(info["index"]["type"], "ivf")

    def test_kmeans_direct(self):
        X, _ = clustered(n=120)
        centroids, labels = kmeans(X, 6, 10, seed=1)
        self.assertEqual(centroids.shape, (6, 16))
        self.assertEqual(labels.shape, (len(X),))
        self.assertTrue(np.all((labels >= 0) & (labels < 6)))
        self.assertTrue(np.all(np.isfinite(centroids)))
        centroids2, labels2 = kmeans(X, 6, 10, seed=1)
        np.testing.assert_array_equal(centroids, centroids2)
        np.testing.assert_array_equal(labels, labels2)

    def test_deleted_rows_and_filter_expand_probe(self):
        X, _ = clustered(n=120)
        engine = VectorForge(16, "cosine", seed=3)
        engine.add_batch((f"v{i}", X[i], {"group": i % 3}) for i in range(len(X)))
        engine.build_index("ivf", nlist=4, nprobe=1, kmeans_iters=10)
        q = X[0]
        label = engine.index._nearest_centroid(q)
        rows = [int(r) for r in engine.index._lists[label]]
        keep = set(rows[:2])
        deleted = {f"v{row}" for row in rows if row not in keep}
        for rid in deleted:
            engine.delete(rid)
        res = engine.search_ann(q, 5, nprobe=1)
        self.assertEqual(len(res), 5)
        self.assertTrue(all(rid not in deleted for rid, _ in res))
        allowed = {
            f"v{i}"
            for i in range(len(X))
            if f"v{i}" not in deleted and i % 3 == 1
        }
        filtered = engine.search_ann(q, 5, nprobe=1, filter={"group": 1})
        self.assertEqual(len(filtered), min(5, len(allowed)))
        self.assertTrue({rid for rid, _ in filtered} <= allowed)


class TestIvfPersistence(unittest.TestCase):
    def _engine(self, with_index=True):
        X, _ = clustered(n=120, nq=0)
        engine = VectorForge(16, "cosine", M=8, ef_construction=50, ef_search=30, seed=3)
        engine.add_batch((f"v{i}", X[i]) for i in range(len(X)))
        if with_index:
            engine.build_index("ivf", nlist=8, nprobe=3, kmeans_iters=8)
        return engine, X

    def test_round_trip_with_ivf(self):
        engine, X = self._engine()
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "db.vf")
            engine.save(path)
            loaded = VectorForge.load(path)
            self.assertEqual(loaded.info(), engine.info())
            self.assertEqual(loaded.index_type, "ivf")
            np.testing.assert_array_equal(loaded.index.centroids, engine.index.centroids)
            np.testing.assert_array_equal(loaded.index.labels, engine.index.labels)
            for q in X[:10]:
                self.assertEqual(loaded.search_ann(q, 5), engine.search_ann(q, 5))
                self.assertEqual(loaded.search_exact(q, 5), engine.search_exact(q, 5))
            new_vec = np.ones(16, dtype=np.float32)
            loaded.add("new", new_vec)
            loaded.save(path)
            again = VectorForge.load(path)
            self.assertEqual(again.search_ann(new_vec, 1)[0][0], "new")
            again.build_index("hnsw", M=4, ef_construction=20, ef_search=10)
            self.assertEqual(again.index_type, "hnsw")
            again.save(path)
            self.assertEqual(VectorForge.load(path).index_type, "hnsw")

    def test_round_trip_without_index(self):
        engine, X = self._engine(with_index=False)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "db.vf")
            engine.save(path)
            loaded = VectorForge.load(path)
            self.assertFalse(loaded.has_index)
            self.assertIsNone(loaded.index_type)
            self.assertEqual(loaded.search_exact(X[0], 3), engine.search_exact(X[0], 3))
            loaded.build_index("ivf", nlist=4, nprobe=2, kmeans_iters=5)
            self.assertEqual(loaded.index_type, "ivf")

    def test_round_trip_empty_ivf(self):
        engine = VectorForge(5, "dot")
        engine.build_index("ivf", nlist=4)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "db.vf")
            engine.save(path)
            loaded = VectorForge.load(path)
            self.assertTrue(loaded.has_index)
            self.assertEqual(loaded.index_type, "ivf")
            self.assertEqual(loaded.index.centroids.shape, (0, 5))
            self.assertEqual(loaded.search_ann([1, 2, 3, 4, 5], 3), [])
            loaded.add("a", [1, 2, 3, 4, 5])
            self.assertEqual(loaded.search_ann([1, 2, 3, 4, 5], 1)[0][0], "a")

    def test_load_truncated_ivf_state(self):
        engine, _ = self._engine()
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "db.vf")
            engine.save(path)
            with open(path, "rb") as f:
                good = f.read()
            for cut in (1, 4, 20, 12 * 4 + 3):
                with open(path, "wb") as f:
                    f.write(good[: len(good) - cut])
                with self.assertRaises((ValueError, OSError)):
                    VectorForge.load(path)

    def test_load_version_1_hnsw_file(self):
        engine = VectorForge(16, "cosine", seed=2)
        X, _ = clustered(n=40, nq=0)
        engine.add_batch((f"v{i}", X[i]) for i in range(len(X)))
        engine.build_index("hnsw", M=4, ef_construction=20, ef_search=10)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "db.vf")
            engine.save(path)
            with open(path, "rb") as f:
                data = f.read()
            magic = b"VFORGE1\n"
            assert data.startswith(magic)
            (hlen,) = struct.unpack("<Q", data[len(magic) : len(magic) + 8])
            header = json.loads(data[len(magic) + 8 : len(magic) + 8 + hlen])
            header["version"] = 1
            header.pop("ivf", None)
            new_header = json.dumps(header, ensure_ascii=False).encode("utf-8")
            v1 = magic + struct.pack("<Q", len(new_header)) + new_header + data[len(magic) + 8 + hlen :]
            with open(path, "wb") as f:
                f.write(v1)
            loaded = VectorForge.load(path)
            self.assertEqual(loaded.info(), engine.info())
            self.assertEqual(loaded.search_ann(X[0], 5), engine.search_ann(X[0], 5))


if __name__ == "__main__":
    unittest.main()
