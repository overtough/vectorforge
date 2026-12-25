import os
import tempfile
import unittest

import numpy as np

from vectorforge import DuplicateIDError, VectorStore


class TestVectorStore(unittest.TestCase):
    def test_add_and_read(self):
        s = VectorStore(3, "cosine")
        self.assertEqual(len(s), 0)
        s.add("a", [1, 2, 3])
        s.add("b", [4, 5, 6])
        self.assertEqual(len(s), 2)
        self.assertIn("a", s)
        self.assertNotIn("z", s)
        self.assertEqual(s.ids, ["a", "b"])
        self.assertEqual(s.row_of("b"), 1)
        self.assertEqual(s.id_at(0), "a")
        np.testing.assert_array_equal(s.get("a"), np.array([1, 2, 3], dtype=np.float32))
        self.assertEqual(s.get("a").dtype, np.float32)
        self.assertEqual(s.vectors.shape, (2, 3))

    def test_get_returns_copy(self):
        s = VectorStore(2)
        s.add("a", [1.0, 2.0])
        v = s.get("a")
        v[0] = 99.0
        np.testing.assert_array_equal(s.get("a"), np.array([1.0, 2.0], dtype=np.float32))

    def test_duplicate_id_rejected_and_store_unchanged(self):
        s = VectorStore(2)
        s.add("a", [1.0, 2.0])
        with self.assertRaises(DuplicateIDError):
            s.add("a", [3.0, 4.0])
        self.assertEqual(len(s), 1)
        np.testing.assert_array_equal(s.get("a"), np.array([1.0, 2.0], dtype=np.float32))

    def test_invalid_vectors_rejected(self):
        s = VectorStore(2)
        bad_inputs = [
            ("", [1.0, 2.0]),
            (123, [1.0, 2.0]),
            ("short", [1.0]),
            ("long", [1.0, 2.0, 3.0]),
            ("nan", [float("nan"), 1.0]),
            ("inf", [float("inf"), 1.0]),
            ("two-d", [[1.0, 2.0]]),
        ]
        for vector_id, vec in bad_inputs:
            with self.assertRaises(ValueError, msg=vector_id):
                s.add(vector_id, vec)
        self.assertEqual(len(s), 0)

    def test_invalid_constructor_arguments(self):
        for dim in (0, -1, 1.5, True, "3"):
            with self.assertRaises(ValueError):
                VectorStore(dim)
        with self.assertRaises(ValueError):
            VectorStore(3, "hamming")

    def test_growth_preserves_rows(self):
        s = VectorStore(4)
        for i in range(100):
            s.add(f"v{i}", [i, i + 1, i + 2, i + 3])
        self.assertEqual(len(s), 100)
        self.assertEqual(s.vectors.shape, (100, 4))
        for i in (0, 15, 16, 63, 64, 99):
            np.testing.assert_array_equal(
                s.get(f"v{i}"), np.array([i, i + 1, i + 2, i + 3], dtype=np.float32)
            )

    def test_add_batch_atomic(self):
        s = VectorStore(2)
        s.add("a", [1.0, 2.0])
        for bad in (
            [("b", [1.0, 2.0]), ("a", [3.0, 4.0])],
            [("b", [1.0, 2.0]), ("c", [1.0, 2.0, 3.0])],
            [("b", [1.0, 2.0]), ("b", [3.0, 4.0])],
            [("b", [float("inf"), 0.0])],
        ):
            with self.assertRaises(ValueError):
                s.add_batch(bad)
            self.assertEqual(len(s), 1)
            self.assertEqual(s.ids, ["a"])

    def test_add_batch_empty_is_noop(self):
        s = VectorStore(2)
        s.add_batch([])
        self.assertEqual(len(s), 0)

    def test_add_batch_happy_path(self):
        s = VectorStore(2)
        items = [(f"v{i}", [i, -i]) for i in range(50)]
        s.add_batch(iter(items))
        self.assertEqual(len(s), 50)
        self.assertEqual(s.id_at(49), "v49")
        np.testing.assert_array_equal(s.get("v49"), np.array([49.0, -49.0], dtype=np.float32))

    def test_save_load_round_trip(self):
        s = VectorStore(3, "dot")
        s.add_batch([("a", [1, 2, 3]), ("b", [4, 5, 6])])
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "store.vfstore")
            s.save(path)
            loaded = VectorStore.load(path)
            self.assertEqual(loaded.dim, 3)
            self.assertEqual(loaded.metric, "dot")
            self.assertEqual(loaded.ids, ["a", "b"])
            np.testing.assert_array_equal(loaded.vectors, s.vectors)
            loaded.add("c", [7, 8, 9])
            self.assertEqual(len(loaded), 3)

    def test_save_load_empty(self):
        s = VectorStore(5, "euclidean")
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "empty.vfstore")
            s.save(path)
            loaded = VectorStore.load(path)
            self.assertEqual(len(loaded), 0)
            self.assertEqual(loaded.dim, 5)
            self.assertEqual(loaded.metric, "euclidean")

    def test_load_rejects_corrupt_or_foreign_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "bad")
            with open(path, "wb") as f:
                f.write(b"NOT A STORE")
            with self.assertRaises(ValueError):
                VectorStore.load(path)
        s = VectorStore(2)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "s")
            s.save(path)
            with open(path, "rb") as f:
                data = f.read()
            with open(path, "wb") as f:
                f.write(data[:-3])
            with self.assertRaises(ValueError):
                VectorStore.load(path)

    def test_save_is_atomic_and_leaves_no_tmp(self):
        s = VectorStore(2)
        s.add("a", [1.0, 2.0])
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "s")
            s.save(path)
            self.assertEqual(sorted(os.listdir(tmp)), ["s"])

    def test_metadata_and_delete_semantics(self):
        s = VectorStore(2)
        s.add("a", [1.0, 2.0], {"color": "red"})
        s.add_batch([("b", [3.0, 4.0], {"color": "blue"}), ("c", [5.0, 6.0])])
        self.assertEqual(s.metadata_of("a"), {"color": "red"})
        self.assertEqual(s.metadata_of("c"), {})
        self.assertTrue(s.delete("b"))
        self.assertFalse(s.delete("b"))
        with self.assertRaises(KeyError):
            s.delete("missing")
        self.assertEqual((len(s), s.active_count, s.deleted_count), (3, 2, 1))
        np.testing.assert_array_equal(s.alive, [True, False, True])
        with self.assertRaises(DuplicateIDError):
            s.add("b", [0.0, 0.0])  # a deleted id cannot be re-added
        for bad in ([1, 2], {"x": float("nan")}, {1: "x"}):
            with self.assertRaises(ValueError):
                s.add("d", [1.0, 1.0], bad)
        self.assertEqual(len(s), 3)

    def test_metadata_and_deleted_round_trip(self):
        s = VectorStore(2, "dot")
        s.add_batch([("a", [1, 2], {"x": [1, 2]}), ("b", [3, 4], {"y": "z"})])
        s.delete("a")
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "s.vfstore")
            s.save(path)
            loaded = VectorStore.load(path)
            self.assertEqual(loaded.metadata_of("a"), {"x": [1, 2]})
            self.assertEqual(loaded.metadata_of("b"), {"y": "z"})
            np.testing.assert_array_equal(loaded.alive, [False, True])
            self.assertEqual((loaded.active_count, loaded.deleted_count), (1, 1))


if __name__ == "__main__":
    unittest.main()
