import os
import tempfile
import unittest

import numpy as np

from vectorforge import HnswIndex, VectorForge
from vectorforge.engine import VectorForge as Engine


def clustered_data(n=400, dim=16, nq=30, seed=0, n_centers=10, noise=0.1):
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(n_centers, dim))
    X = centers[rng.integers(0, n_centers, n + nq)] + noise * rng.normal(size=(n + nq, dim))
    return X[:n].astype(np.float32), X[n:].astype(np.float32)


def recall_at_k(ann, exact, k):
    total = 0.0
    for a, e in zip(ann, exact):
        total += len({i for i, _ in a[:k]} & {i for i, _ in e[:k]}) / k
    return total / len(ann)


class TestHnsw(unittest.TestCase):
    def test_high_recall_all_metrics(self):
        X, Q = clustered_data()
        for metric in ("cosine", "dot", "euclidean"):
            engine = VectorForge(16, metric, seed=42)
            engine.add_batch((f"v{i}", X[i]) for i in range(len(X)))
            engine.build_index(M=12, ef_construction=120, ef_search=80)
            ann = [engine.search_ann(q, 10) for q in Q]
            exact = [engine.search_exact(q, 10) for q in Q]
            recall = recall_at_k(ann, exact, 10)
            self.assertGreaterEqual(recall, 0.95, metric)

    def test_self_query_is_top1_cosine_and_euclidean(self):
        X, _ = clustered_data(n=200)
        for metric in ("cosine", "euclidean"):
            engine = VectorForge(16, metric)
            engine.add_batch((f"v{i}", X[i]) for i in range(len(X)))
            engine.build_index(M=8, ef_construction=100, ef_search=64)
            for i in (0, 5, 77, 199):
                self.assertEqual(engine.search_ann(X[i], 1)[0][0], f"v{i}", (metric, i))

    def test_k_edge_cases(self):
        X, _ = clustered_data(n=50)
        engine = VectorForge(16, "cosine")
        engine.add_batch((f"v{i}", X[i]) for i in range(len(X)))
        engine.build_index(M=8, ef_construction=60, ef_search=20)
        self.assertEqual(engine.search_ann(X[0], 0), [])
        self.assertEqual(len(engine.search_ann(X[0], 5)), 5)
        self.assertEqual(len(engine.search_ann(X[0], 500)), 50)
        # ef_search smaller than k is lifted to k
        self.assertEqual(len(engine.search_ann(X[0], 10, ef_search=2)), 10)
        for bad in (0, -1, 1.5, True):
            with self.assertRaises(ValueError):
                engine.search_ann(X[0], 5, ef_search=bad)
        for bad_k in (-1, 1.5, True, "2"):
            with self.assertRaises(ValueError):
                engine.search_ann(X[0], bad_k)

    def test_empty_index(self):
        engine = VectorForge(4, "cosine")
        engine.build_index()
        self.assertEqual(engine.search_ann([1, 0, 0, 0], 3), [])
        self.assertEqual(engine.search_exact([1, 0, 0, 0], 3), [])
        self.assertTrue(engine.has_index)

    def test_search_ann_requires_index(self):
        engine = VectorForge(2, "cosine")
        engine.add("a", [1, 0])
        with self.assertRaises(RuntimeError):
            engine.search_ann([1, 0], 1)
        self.assertEqual(engine.search([1, 0], 1, mode="exact")[0][0], "a")
        self.assertEqual(engine.search([1, 0], 1, mode="auto")[0][0], "a")
        with self.assertRaises(ValueError):
            engine.search([1, 0], 1, mode="nope")

    def test_reproducible_build(self):
        X, Q = clustered_data(n=150)
        results = []
        metas = []
        for _ in range(2):
            engine = VectorForge(16, "cosine", seed=7)
            engine.add_batch((f"v{i}", X[i]) for i in range(len(X)))
            index = engine.build_index(M=8, ef_construction=60, ef_search=30)
            results.append([engine.search_ann(q, 8) for q in Q[:10]])
            metas.append(index.meta())
        self.assertEqual(metas[0], metas[1])
        self.assertEqual(results[0], results[1])

    def test_incremental_insert(self):
        X, _ = clustered_data(n=200, nq=20)
        engine = VectorForge(16, "cosine")
        engine.add_batch((f"v{i}", X[i]) for i in range(150))
        engine.build_index(M=8, ef_construction=80, ef_search=64)
        for i in range(150, len(X)):
            engine.add(f"v{i}", X[i])
        self.assertEqual(len(engine), len(X))
        self.assertEqual(engine.search_ann(X[199], 1)[0][0], "v199")
        ann = [engine.search_ann(q, 10) for q in X[100:130]]
        exact = [engine.search_exact(q, 10) for q in X[100:130]]
        self.assertGreaterEqual(recall_at_k(ann, exact, 10), 0.9)

    def test_add_batch_after_build(self):
        X, _ = clustered_data(n=100)
        engine = VectorForge(16, "euclidean")
        engine.add_batch((f"v{i}", X[i]) for i in range(80))
        engine.build_index(M=8, ef_construction=60, ef_search=40)
        engine.add_batch((f"v{i}", X[i]) for i in range(80, 100))
        self.assertEqual(len(engine), 100)
        self.assertEqual(engine.search_ann(X[95], 1)[0][0], "v95")

    def test_duplicate_add_leaves_index_consistent(self):
        engine = VectorForge(2, "cosine")
        engine.add("a", [1, 0])
        engine.build_index(M=2, ef_construction=10, ef_search=10)
        with self.assertRaises(ValueError):
            engine.add("a", [0, 1])
        self.assertEqual(len(engine), 1)
        self.assertEqual(len(engine._index._adj), 1)

    def test_m_and_parameters_validation(self):
        store = VectorForge(2).store
        for kwargs in ({"M": 1}, {"M": 0}, {"ef_construction": 0}, {"ef_search": 0}, {"seed": 1.5}):
            with self.assertRaises(ValueError, msg=str(kwargs)):
                HnswIndex(store, **kwargs)

    def test_no_heuristic_still_works(self):
        X, Q = clustered_data(n=200)
        engine = VectorForge(16, "cosine")
        engine.add_batch((f"v{i}", X[i]) for i in range(len(X)))
        index = HnswIndex(engine.store, M=8, ef_construction=80, ef_search=64, heuristic=False).build()
        ann = [index.search(q, 10) for q in Q]
        exact = [engine.search_exact(q, 10) for q in Q]
        self.assertGreaterEqual(recall_at_k(ann, exact, 10), 0.85)

    def test_min_m_build(self):
        X, _ = clustered_data(n=30)
        engine = VectorForge(16, "cosine", seed=1)
        engine.add_batch((f"v{i}", X[i]) for i in range(len(X)))
        engine.build_index(M=2, ef_construction=20, ef_search=20)
        self.assertEqual(engine.search_ann(X[3], 1)[0][0], "v3")

    def test_meta_and_memory(self):
        X, _ = clustered_data(n=60)
        engine = VectorForge(16, "cosine")
        engine.add_batch((f"v{i}", X[i]) for i in range(len(X)))
        index = engine.build_index(M=4, ef_construction=30, ef_search=20)
        meta = index.meta()
        self.assertEqual(len(meta["levels"]), 60)
        self.assertEqual(meta["entry_point"], index.entry_point)
        self.assertGreater(index.edge_count(), 0)
        self.assertGreater(index.memory_bytes(), 0)

    def test_deleted_rows_excluded_and_beam_extends(self):
        X, _ = clustered_data(n=160)
        engine = VectorForge(16, "cosine", seed=3)
        engine.add_batch((f"v{i}", X[i], {"group": i % 4}) for i in range(len(X)))
        engine.build_index(M=8, ef_construction=80, ef_search=2)
        q = X[10]
        q_norm = float(np.linalg.norm(q))
        order = sorted(
            range(len(X)),
            key=lambda i: (-float(X[i] @ q) / (float(np.linalg.norm(X[i])) * q_norm), i),
        )
        deleted = {f"v{i}" for i in order[:20]}
        for rid in deleted:
            engine.delete(rid)
        res = engine.search_ann(q, 5)
        self.assertEqual(len(res), 5)
        self.assertTrue(all(rid not in deleted for rid, _ in res))
        self.assertEqual(len(engine.search_ann(q, 500)), len(X) - len(deleted))
        filtered = engine.search_ann(q, 5, filter={"group": 3})
        self.assertEqual(len(filtered), 5)
        self.assertTrue(
            all(
                engine.metadata_of(rid)["group"] == 3 and rid not in deleted
                for rid, _ in filtered
            )
        )


class TestPersistence(unittest.TestCase):
    def _engine(self, with_index=True, metric="cosine"):
        X, _ = clustered_data(n=120, nq=0)
        engine = VectorForge(16, metric, M=8, ef_construction=50, ef_search=30, seed=3)
        engine.add_batch((f"v{i}", X[i]) for i in range(len(X)))
        if with_index:
            engine.build_index()
        return engine, X

    def test_round_trip_with_index(self):
        engine, X = self._engine(with_index=True)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "db.vf")
            engine.save(path)
            loaded = VectorForge.load(path)
            self.assertEqual(loaded.info(), engine.info())
            np.testing.assert_array_equal(loaded.store.vectors, engine.store.vectors)
            for q in X[:15]:
                self.assertEqual(loaded.search_ann(q, 5), engine.search_ann(q, 5))
                self.assertEqual(loaded.search_exact(q, 5), engine.search_exact(q, 5))
            # incremental insertion still works after load
            new_vec = np.ones(16, dtype=np.float32)
            loaded.add("new", new_vec)
            loaded.save(path)
            again = VectorForge.load(path)
            self.assertEqual(again.search_ann(new_vec, 1)[0][0], "new")

    def test_round_trip_without_index(self):
        engine, X = self._engine(with_index=False, metric="euclidean")
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "db.vf")
            engine.save(path)
            loaded = VectorForge.load(path)
            self.assertFalse(loaded.has_index)
            self.assertEqual(loaded.info(), engine.info())
            self.assertEqual(loaded.search_exact(X[0], 3), engine.search_exact(X[0], 3))
            loaded.build_index()
            self.assertTrue(loaded.has_index)
            self.assertEqual(loaded.search_ann(X[0], 1)[0][0], "v0")

    def test_round_trip_empty(self):
        engine = VectorForge(5, "dot")
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "db.vf")
            engine.save(path)
            loaded = VectorForge.load(path)
            self.assertEqual(len(loaded), 0)
            self.assertEqual(loaded.search_exact([1, 2, 3, 4, 5], 3), [])
            loaded.build_index()
            self.assertEqual(loaded.search_ann([1, 2, 3, 4, 5], 3), [])

    def test_round_trip_empty_index(self):
        engine = VectorForge(5, "cosine")
        engine.build_index()
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "db.vf")
            engine.save(path)
            loaded = VectorForge.load(path)
            self.assertTrue(loaded.has_index)
            self.assertEqual(len(loaded), 0)
            self.assertEqual(loaded.search_ann([1, 2, 3, 4, 5], 3), [])

    def test_load_rejects_foreign_and_truncated(self):
        engine, _ = self._engine(with_index=True)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "db.vf")
            engine.save(path)
            with open(path, "rb") as f:
                good = f.read()
            with open(path, "wb") as f:
                f.write(b"GARBAGE")
            with self.assertRaises(ValueError):
                VectorForge.load(path)
            with open(path, "wb") as f:
                f.write(good[: len(good) // 2])
            with self.assertRaises((ValueError, OSError)):
                VectorForge.load(path)
            # vector bytes corrupted -> truncated read fails
            with open(path, "wb") as f:
                f.write(good[: len(good) - 10])
            with self.assertRaises(ValueError):
                VectorForge.load(path)

    def test_save_no_tmp_left(self):
        engine, _ = self._engine(with_index=True)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "db.vf")
            engine.save(path)
            self.assertEqual(os.listdir(tmp), ["db.vf"])


if __name__ == "__main__":
    unittest.main()
