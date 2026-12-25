import unittest

import numpy as np

from vectorforge import BruteForceIndex, VectorStore
from vectorforge.metrics import HIGHER_IS_BETTER, metric_score


class TestBruteForce(unittest.TestCase):
    def test_matches_pure_python_scores(self):
        rng = np.random.default_rng(7)
        vectors = rng.normal(size=(40, 8)).astype(np.float32)
        queries = rng.normal(size=(5, 8)).astype(np.float32)
        for metric in ("cosine", "dot", "euclidean"):
            store = VectorStore(8, metric)
            store.add_batch((f"v{i}", vectors[i]) for i in range(len(vectors)))
            index = BruteForceIndex(store)
            for q in queries:
                got = index.search(q, k=7)
                expected = sorted(
                    (
                        (f"v{i}", metric_score(metric, vectors[i].tolist(), q.tolist()))
                        for i in range(len(vectors))
                    ),
                    key=lambda item: item[1],
                    reverse=HIGHER_IS_BETTER[metric],
                )[:7]
                self.assertEqual([rid for rid, _ in got], [rid for rid, _ in expected])
                for (_, score), (_, exp) in zip(got, expected):
                    self.assertAlmostEqual(score, exp, places=4, msg=metric)

    def test_results_sorted_by_direction(self):
        rng = np.random.default_rng(1)
        X = rng.normal(size=(50, 6)).astype(np.float32)
        q = rng.normal(size=6).astype(np.float32)
        for metric in ("cosine", "dot", "euclidean"):
            store = VectorStore(6, metric)
            store.add_batch((f"v{i}", X[i]) for i in range(len(X)))
            res = BruteForceIndex(store).search(q, k=50)
            scores = [s for _, s in res]
            if HIGHER_IS_BETTER[metric]:
                self.assertEqual(scores, sorted(scores, reverse=True), metric)
            else:
                self.assertEqual(scores, sorted(scores), metric)

    def test_k_edge_cases(self):
        store = VectorStore(2, "euclidean")
        store.add_batch([("a", [0, 0]), ("b", [1, 0])])
        index = BruteForceIndex(store)
        self.assertEqual(index.search([0, 0], k=0), [])
        self.assertEqual(len(index.search([0, 0], k=2)), 2)
        self.assertEqual(len(index.search([0, 0], k=10)), 2)
        self.assertEqual(index.search([0, 0], k=1)[0][0], "a")
        for bad_k in (-1, 1.5, True, "3"):
            with self.assertRaises(ValueError):
                index.search([0, 0], k=bad_k)

    def test_empty_index(self):
        store = VectorStore(2, "cosine")
        self.assertEqual(BruteForceIndex(store).search([1, 2], k=5), [])

    def test_query_validation(self):
        store = VectorStore(2, "cosine")
        store.add("a", [1, 2])
        index = BruteForceIndex(store)
        for bad in ([1, 2, 3], [float("nan"), 0.0], [[1, 2]]):
            with self.assertRaises(ValueError):
                index.search(bad, k=1)

    def test_cosine_zero_query_scores_zero(self):
        store = VectorStore(2, "cosine")
        store.add_batch([("a", [1, 0]), ("b", [0, 1])])
        res = BruteForceIndex(store).search([0, 0], k=2)
        self.assertEqual([s for _, s in res], [0.0, 0.0])
        self.assertEqual([rid for rid, _ in res], ["a", "b"])  # tie -> row order

    def test_cosine_zero_stored_vector(self):
        store = VectorStore(2, "cosine")
        store.add_batch([("zero", [0, 0]), ("x", [1, 0])])
        res = BruteForceIndex(store).search([1, 0], k=2)
        self.assertEqual(res[0][0], "x")
        self.assertAlmostEqual(res[0][1], 1.0)
        self.assertEqual(res[1], ("zero", 0.0))

    def test_ties_broken_by_row_order(self):
        for metric in ("cosine", "dot", "euclidean"):
            store = VectorStore(2, metric)
            store.add_batch([(f"v{i}", [1.0, 2.0]) for i in range(5)])
            res = BruteForceIndex(store).search([1.0, 2.0], k=3)
            self.assertEqual([rid for rid, _ in res], ["v0", "v1", "v2"], metric)

    def test_cosine_in_range(self):
        store = VectorStore(2, "cosine")
        store.add("a", [1.0, 0.0])
        res = BruteForceIndex(store).search([1.0, 0.0], k=1)
        self.assertLessEqual(res[0][1], 1.0)
        self.assertGreaterEqual(res[0][1], -1.0)

    def test_deleted_and_filtered_rows(self):
        store = VectorStore(2, "euclidean")
        store.add_batch(
            [
                ("a", [0, 0], {"color": "red"}),
                ("b", [1, 0], {"color": "blue"}),
                ("c", [2, 0], {"color": "red"}),
                ("d", [3, 0], {"color": "red"}),
            ]
        )
        store.delete("c")
        index = BruteForceIndex(store)
        self.assertEqual([rid for rid, _ in index.search([0, 0], 5)], ["a", "b", "d"])
        self.assertEqual(
            [rid for rid, _ in index.search([0, 0], 5, filter={"color": "red"})],
            ["a", "d"],
        )
        self.assertEqual(
            [
                rid
                for rid, _ in index.search(
                    [0, 0], 5, filter=lambda meta, rid: rid in ("b", "c")
                )
            ],
            ["b"],
        )
        self.assertEqual(index.search([0, 0], 5, filter={"color": "green"}), [])
        with self.assertRaises(ValueError):
            index.search([0, 0], 5, filter=["red"])


if __name__ == "__main__":
    unittest.main()
