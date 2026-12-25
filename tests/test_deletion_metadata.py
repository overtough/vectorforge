"""Tests for metadata, tombstone deletion, filtering, persistence and CLI."""

import contextlib
import io
import json
import os
import struct
import tempfile
import unittest

import numpy as np

from vectorforge import BruteForceIndex, DuplicateIDError, VectorForge, VectorStore
from vectorforge.metrics import HIGHER_IS_BETTER, METRICS, metric_score
from vectorforge.store import validate_metadata

ENGINE_MAGIC = b"VFORGE1\n"
STORE_MAGIC = b"VFSTORE1\n"
INDEX_TYPES = ("hnsw", "ivf", "ivf_pq")


def run_cli(*argv):
    from vectorforge.cli import main

    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(list(argv))
    return code, out.getvalue(), err.getvalue()


def clustered(n=120, dim=8, nq=4, seed=5, n_centers=6, noise=0.12):
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(n_centers, dim))
    data = centers[rng.integers(0, n_centers, n + nq)] + noise * rng.normal(
        size=(n + nq, dim)
    )
    return data[:n].astype(np.float32), data[n:].astype(np.float32)


def row_metadata(i):
    return {
        "group": i % 4,
        "color": ("red", "blue", "green")[i % 3],
        "even": i % 2 == 0,
        "index": i,
        "tags": ["even"] if i % 2 == 0 else ["odd"],
    }


def build_engine(index_type=None, metric="cosine", n=120, dim=8, seed=5, metadata=True, **index_kwargs):
    X, Q = clustered(n=n, dim=dim, seed=seed)
    engine = VectorForge(dim, metric, seed=3)
    if metadata:
        engine.add_batch((f"v{i}", X[i], row_metadata(i)) for i in range(n))
    else:
        engine.add_batch((f"v{i}", X[i]) for i in range(n))
    if index_type == "hnsw":
        opts = dict(M=8, ef_construction=80, ef_search=8)
        opts.update(index_kwargs)
        engine.build_index("hnsw", **opts)
    elif index_type == "ivf":
        opts = dict(nlist=8, nprobe=2, kmeans_iters=10)
        opts.update(index_kwargs)
        engine.build_index("ivf", **opts)
    elif index_type == "ivf_pq":
        opts = dict(
            nlist=8,
            nprobe=2,
            n_subquantizers=4,
            n_centroids=16,
            kmeans_iters=10,
            pq_kmeans_iters=6,
            rerank_k=30,
        )
        opts.update(index_kwargs)
        engine.build_index("ivf_pq", **opts)
    return engine, X, Q


def rewrite_engine_header(path, mutate):
    with open(path, "rb") as handle:
        data = handle.read()
    offset = len(ENGINE_MAGIC)
    (header_len,) = struct.unpack("<Q", data[offset : offset + 8])
    header = json.loads(data[offset + 8 : offset + 8 + header_len])
    mutate(header)
    new_header = json.dumps(header, ensure_ascii=False).encode("utf-8")
    with open(path, "wb") as handle:
        handle.write(
            ENGINE_MAGIC
            + struct.pack("<Q", len(new_header))
            + new_header
            + data[offset + 8 + header_len :]
        )


def rewrite_store_header(path, mutate):
    with open(path, "rb") as handle:
        data = handle.read()
    offset = len(STORE_MAGIC)
    (header_len,) = struct.unpack("<Q", data[offset : offset + 8])
    header = json.loads(data[offset + 8 : offset + 8 + header_len])
    mutate(header)
    new_header = json.dumps(header, ensure_ascii=False).encode("utf-8")
    with open(path, "wb") as handle:
        handle.write(
            STORE_MAGIC
            + struct.pack("<Q", len(new_header))
            + new_header
            + data[offset + 8 + header_len :]
        )


def read_engine_header(path):
    with open(path, "rb") as handle:
        data = handle.read()
    offset = len(ENGINE_MAGIC)
    (header_len,) = struct.unpack("<Q", data[offset : offset + 8])
    return json.loads(data[offset + 8 : offset + 8 + header_len])


def read_store_header(path):
    with open(path, "rb") as handle:
        data = handle.read()
    offset = len(STORE_MAGIC)
    (header_len,) = struct.unpack("<Q", data[offset : offset + 8])
    return json.loads(data[offset + 8 : offset + 8 + header_len])


def exact_expected(engine, query, k, allow):
    higher = HIGHER_IS_BETTER[engine.metric]
    q = [float(x) for x in query]
    rows = [
        row
        for row in range(len(engine))
        if engine.store.is_row_alive(row)
        and allow(engine.store.metadata_at(row), engine.store.id_at(row))
    ]
    scored = [
        (
            row,
            metric_score(
                engine.metric, engine.store.get(engine.store.id_at(row)).tolist(), q
            ),
        )
        for row in rows
    ]
    scored.sort(key=lambda item: (-item[1] if higher else item[1], item[0]))
    return [(engine.store.id_at(row), score) for row, score in scored[:k]]


class TestStoreMetadataDeletion(unittest.TestCase):
    def test_add_and_retrieve_metadata(self):
        store = VectorStore(2)
        metadata = {"color": "red", "tags": ["a", "b"], "nested": {"k": [1, 2]}}
        store.add("a", [1, 2], metadata)
        store.add("b", [2, 3])
        self.assertEqual(store.metadata_of("a"), metadata)
        self.assertEqual(store.metadata_of("b"), {})
        self.assertEqual(store.all_metadata(), [metadata, {}])
        self.assertEqual(store.metadata_at(0), metadata)
        self.assertEqual(store.metadata_at(1), {})
        # mutation of the input or of returned copies never leaks into the store
        metadata["color"] = "blue"
        self.assertEqual(store.metadata_of("a")["color"], "red")
        returned = store.metadata_of("a")
        returned["tags"].append("c")
        returned["nested"]["k"].append(3)
        self.assertEqual(
            store.metadata_of("a"), {"color": "red", "tags": ["a", "b"], "nested": {"k": [1, 2]}}
        )
        # JSON normalisation: tuples become lists
        store.add("c", [3, 4], {"t": (1, 2)})
        self.assertEqual(store.metadata_of("c"), {"t": [1, 2]})

    def test_add_batch_mixed_item_forms(self):
        store = VectorStore(2)
        store.add_batch(
            [("a", [1, 2]), ("b", [3, 4], {"x": 1}), ("c", [5, 6], None)]
        )
        self.assertEqual(store.all_metadata(), [{}, {"x": 1}, {}])
        store.add_batch([("d", [7, 8], {"y": [1, {"z": True}]})])
        store.add_batch([])
        self.assertEqual(len(store), 4)
        self.assertEqual(store.metadata_of("d"), {"y": [1, {"z": True}]})
        # a bad item rejects the whole batch
        for bad in (
            [("e", [1, 2]), ("f", [3, 4], [1, 2])],
            [("e", [1, 2]), ("f", [3, 4], {"x": float("nan")})],
            [("e", [1, 2]), "not-a-pair"],
            [("e", [1, 2]), ("f", [3])],
            [("e", [1, 2]), ("f", [3, 4], {"x": 1}, "extra")],
        ):
            with self.assertRaises(ValueError):
                store.add_batch(bad)
            self.assertEqual(store.ids, ["a", "b", "c", "d"])
            self.assertEqual(store.active_count, 4)

    def test_metadata_validation(self):
        store = VectorStore(2)
        store.add("a", [1, 2], {"ok": 1})
        bad = [
            ["x"],
            "x",
            5,
            True,
            {"x": float("nan")},
            {"x": float("inf")},
            {"x": -float("inf")},
            {"x": {"y": float("nan")}},
            {"x": object()},
            {"x": {1, 2}},
            {1: "x"},
            {("a",): 1},
        ]
        for metadata in bad:
            with self.assertRaises(ValueError, msg=str(metadata)):
                store.add("bad", [1, 2], metadata)
            with self.assertRaises(ValueError, msg=str(metadata)):
                validate_metadata(metadata)
        self.assertEqual(store.ids, ["a"])
        self.assertEqual(store.metadata_of("a"), {"ok": 1})
        self.assertEqual(validate_metadata(None), {})
        self.assertEqual(validate_metadata({"t": (1, 2)}), {"t": [1, 2]})

    def test_delete_semantics(self):
        store = VectorStore(2)
        store.add_batch(
            [("a", [1, 2], {"k": "a"}), ("b", [3, 4], {"k": "b"}), ("c", [5, 6], {"k": "c"})]
        )
        self.assertTrue(store.delete("b"))
        self.assertFalse(store.delete("b"))
        with self.assertRaises(KeyError):
            store.delete("missing")
        self.assertEqual(len(store), 3)
        self.assertEqual(store.active_count, 2)
        self.assertEqual(store.deleted_count, 1)
        np.testing.assert_array_equal(store.alive, [True, False, True])
        # rows and ids are stable
        self.assertEqual(store.ids, ["a", "b", "c"])
        self.assertEqual(store.row_of("b"), 1)
        self.assertEqual(store.id_at(1), "b")
        self.assertIn("b", store)
        self.assertFalse(store.is_alive("b"))
        self.assertTrue(store.is_row_alive(0))
        self.assertFalse(store.is_row_alive(1))
        np.testing.assert_array_equal(store.get("b"), np.array([3, 4], dtype=np.float32))
        self.assertEqual(store.metadata_of("b"), {"k": "b"})
        # the id stays taken: no resurrection
        with self.assertRaises(DuplicateIDError):
            store.add("b", [9, 9], {"k": "new"})
        with self.assertRaises(DuplicateIDError):
            store.add_batch([("c", [0, 0]), ("b", [1, 1])])
        # the alive property is a copy
        mask = store.alive
        mask[:] = False
        self.assertEqual(store.active_count, 2)
        self.assertEqual(store.ids, ["a", "b", "c"])
        self.assertEqual(store.metadata_of("a"), {"k": "a"})

    def test_delete_all(self):
        store = VectorStore(2)
        store.add("a", [1, 2], {"x": 1})
        self.assertTrue(store.delete("a"))
        self.assertFalse(store.delete("a"))
        self.assertEqual((len(store), store.active_count, store.deleted_count), (1, 0, 1))
        np.testing.assert_array_equal(store.alive, [False])
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "s.vfstore")
            store.save(path)
            loaded = VectorStore.load(path)
            self.assertEqual((len(loaded), loaded.active_count, loaded.deleted_count), (1, 0, 1))
            self.assertFalse(loaded.is_alive("a"))
            self.assertEqual(loaded.metadata_of("a"), {"x": 1})

    def test_store_round_trip_metadata_and_alive(self):
        store = VectorStore(3, "dot")
        store.add_batch(
            [
                ("a", [1, 2, 3], {"color": "red", "nested": {"x": [1, 2]}}),
                ("b", [4, 5, 6], {"color": "blue"}),
                ("c", [7, 8, 9]),
            ]
        )
        store.delete("b")
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "store.vfstore")
            store.save(path)
            header = read_store_header(path)
            self.assertEqual(header["version"], 2)
            self.assertEqual(header["metadata"], store.all_metadata())
            self.assertEqual(header["alive"], [True, False, True])
            self.assertEqual(os.listdir(tmp), ["store.vfstore"])
            loaded = VectorStore.load(path)
            self.assertEqual(loaded.ids, ["a", "b", "c"])
            self.assertEqual(loaded.metadata_of("a"), {"color": "red", "nested": {"x": [1, 2]}})
            self.assertEqual(loaded.metadata_of("b"), {"color": "blue"})
            self.assertEqual(loaded.metadata_of("c"), {})
            np.testing.assert_array_equal(loaded.alive, [True, False, True])
            self.assertEqual(loaded.active_count, 2)
            self.assertEqual(loaded.deleted_count, 1)
            self.assertFalse(loaded.delete("b"))
            self.assertFalse(loaded.is_alive("b"))
            np.testing.assert_array_equal(loaded.vectors, store.vectors)
            loaded.add("d", [1, 1, 1], {"new": True})
            self.assertTrue(loaded.is_alive("d"))
            self.assertEqual(loaded.metadata_of("d"), {"new": True})
            self.assertEqual(len(loaded), 4)

    def test_store_loads_version_1_without_metadata_or_alive(self):
        store = VectorStore(2)
        store.add_batch([("a", [1, 2], {"x": 1}), ("b", [3, 4], {"y": 2}), ("c", [5, 6])])
        store.delete("b")
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "old.vfstore")
            store.save(path)

            def to_v1(header):
                header["version"] = 1
                header.pop("metadata")
                header.pop("alive")

            rewrite_store_header(path, to_v1)
            loaded = VectorStore.load(path)
            self.assertEqual(loaded.ids, ["a", "b", "c"])
            self.assertEqual(loaded.all_metadata(), [{}, {}, {}])
            np.testing.assert_array_equal(loaded.alive, [True, True, True])
            self.assertEqual(loaded.active_count, 3)
            self.assertEqual(loaded.deleted_count, 0)
            np.testing.assert_array_equal(loaded.vectors, store.vectors)

    def test_store_rejects_corrupt_metadata_or_alive(self):
        store = VectorStore(2)
        store.add_batch([("a", [1, 2], {"x": 1}), ("b", [3, 4], {"y": 2})])
        store.delete("b")
        cases = [
            ("missing metadata", lambda h: h.pop("metadata")),
            ("missing alive", lambda h: h.pop("alive")),
            ("metadata count", lambda h: h["metadata"].pop()),
            ("metadata not dict", lambda h: h["metadata"].__setitem__(0, ["x"])),
            ("metadata nan", lambda h: h["metadata"].__setitem__(0, {"x": float("nan")})),
            ("alive count", lambda h: h["alive"].pop()),
            ("alive int", lambda h: h["alive"].__setitem__(0, 1)),
            ("alive string", lambda h: h["alive"].__setitem__(0, "yes")),
            ("alive not list", lambda h: h.__setitem__("alive", "yes")),
            ("unsupported version", lambda h: h.__setitem__("version", 3)),
            ("bool version", lambda h: h.__setitem__("version", True)),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "store.vfstore")
            for name, mutate in cases:
                with self.subTest(name=name):
                    store.save(path)
                    rewrite_store_header(path, mutate)
                    with self.assertRaises(ValueError):
                        VectorStore.load(path)


class TestBruteDeletionAndFilter(unittest.TestCase):
    def test_deleted_rows_excluded_and_k_filled(self):
        engine = VectorForge(8, "euclidean")
        for i in range(20):
            engine.add(f"v{i}", [float(i)] + [0.0] * 7, {"parity": i % 2, "i": i})
        for i in (0, 1, 2, 5, 10):
            engine.delete(f"v{i}")
        res = engine.search_exact([0.0] * 8, 5)
        self.assertEqual([rid for rid, _ in res], ["v3", "v4", "v6", "v7", "v8"])
        # fewer alive than k: all alive returned
        self.assertEqual(len(engine.search_exact([0.0] * 8, 500)), 15)
        # zero and deleted-only
        self.assertEqual(engine.search_exact([0.0] * 8, 0), [])
        for rid in [f"v{i}" for i in range(20) if i not in (0, 1, 2, 5, 10)]:
            engine.delete(rid)
        self.assertEqual(engine.active_count, 0)
        self.assertEqual(engine.search_exact([0.0] * 8, 5), [])
        self.assertEqual(engine.search_exact([0.0] * 8, 5, filter=lambda m, rid: True), [])
        self.assertEqual(engine.search_exact([0.0] * 8, 5, filter={"parity": 1}), [])
        self.assertEqual(engine.search_exact([0.0] * 8, 5, filter={}), [])

    def test_filter_dict_callable_and_alive_combination(self):
        store = VectorStore(2, "euclidean")
        store.add_batch(
            [
                ("a", [0, 0], {"color": "red", "n": 1, "tags": ["x", "y"], "nested": {"k": 1}}),
                ("b", [1, 0], {"color": "blue", "n": 2}),
                ("c", [2, 0], {"color": "red", "n": 3, "tags": ["x"], "nested": {"k": 1}}),
                ("d", [3, 0], {"color": "red"}),
            ]
        )
        store.delete("c")
        index = BruteForceIndex(store)

        def ids(filter_spec):
            return [rid for rid, _ in index.search([0, 0], 10, filter=filter_spec)]

        self.assertEqual(ids(None), ["a", "b", "d"])
        self.assertEqual(ids({}), ["a", "b", "d"])
        self.assertEqual(ids({"color": "red"}), ["a", "d"])
        self.assertEqual(ids({"color": "red", "n": 1}), ["a"])
        self.assertEqual(ids({"color": "red", "missing": 1}), [])
        self.assertEqual(ids({"nested": {"k": 1}}), ["a"])
        self.assertEqual(ids({"nested": {"k": 1, "other": 2}}), [])
        self.assertEqual(ids({"tags": ["x", "y"]}), ["a"])
        self.assertEqual(ids({"tags": ("x", "y")}), ["a"])
        self.assertEqual(ids({"tags": ["x"]}), [])  # "c" is deleted
        self.assertEqual(ids(lambda meta, rid: rid in ("b", "c")), ["b"])
        self.assertEqual(ids(lambda meta, rid: meta.get("color") == "red"), ["a", "d"])
        self.assertEqual(ids(lambda meta, rid: meta.get("n")), ["a", "b"])
        # the callable never sees deleted rows
        seen = []
        self.assertEqual(
            ids(lambda meta, rid: seen.append(rid) or True), ["a", "b", "d"]
        )
        self.assertEqual(sorted(seen), ["a", "b", "d"])
        self.assertNotIn("c", seen)
        # callable receives copies: mutating them cannot corrupt the store
        def sneaky(meta, rid):
            meta["color"] = "black"
            meta["tags"] = []
            return True

        self.assertEqual(index.search([0, 0], 10, filter=sneaky)[0][0], "a")
        self.assertEqual(store.metadata_of("a")["color"], "red")
        self.assertEqual(store.metadata_of("a")["tags"], ["x", "y"])
        # invalid filters rejected even when k == 0
        for bad in (["red"], "red", 42, {"x": object()}, {"x": float("nan")}, {1: "x"}):
            for k in (0, 2):
                with self.assertRaises(ValueError, msg=str(bad)):
                    index.search([0, 0], k=k, filter=bad)
        with self.assertRaises(AssertionError):
            index.search([0, 0], 2, filter=lambda meta, rid: (_ for _ in ()).throw(AssertionError("boom")))

    def test_ties_and_filter_follow_row_order(self):
        store = VectorStore(2, "euclidean")
        store.add_batch([(f"v{i}", [1.0, 0.0], {"keep": i % 2 == 1}) for i in range(6)])
        index = BruteForceIndex(store)
        self.assertEqual(
            [rid for rid, _ in index.search([1.0, 0.0], 5, filter={"keep": True})],
            ["v1", "v3", "v5"],
        )
        store.delete("v3")
        self.assertEqual(
            [rid for rid, _ in index.search([1.0, 0.0], 5, filter={"keep": True})],
            ["v1", "v5"],
        )

    def test_filtered_exact_matches_pure_python_all_metrics(self):
        rng = np.random.default_rng(11)
        X = rng.normal(size=(30, 5)).astype(np.float32)
        q = rng.normal(size=5).astype(np.float32)
        for metric in METRICS:
            engine = VectorForge(5, metric)
            engine.add_batch(
                [(f"v{i}", X[i], {"even": i % 2 == 0, "g": i % 3}) for i in range(30)]
            )
            for i in (0, 4, 6, 15, 21):
                engine.delete(f"v{i}")
            filters = (
                (None, lambda meta, rid: True),
                ({"even": True}, lambda meta, rid: meta["even"] is True),
                ({"g": 1}, lambda meta, rid: meta["g"] == 1),
                (lambda meta, rid: meta["g"] != 0, lambda meta, rid: meta["g"] != 0),
            )
            for filter_spec, allow in filters:
                for k in (0, 3, 20):
                    with self.subTest(metric=metric, filter=filter_spec, k=k):
                        got = engine.search_exact(q, k, filter=filter_spec)
                        expected = exact_expected(engine, q, k, allow)
                        self.assertEqual([rid for rid, _ in got], [rid for rid, _ in expected])
                        for (_, got_score), (_, exp_score) in zip(got, expected):
                            self.assertAlmostEqual(got_score, exp_score, places=4)


class TestAnnDeletionAndFilter(unittest.TestCase):
    def test_matrix_all_indexes_metrics_modes(self):
        for index_type in INDEX_TYPES:
            for metric in METRICS:
                with self.subTest(index_type=index_type, metric=metric):
                    engine, X, _ = build_engine(index_type, metric=metric, n=100)
                    for i in range(0, 100, 2):
                        engine.delete(f"v{i}")
                    alive_ids = {f"v{i}" for i in range(1, 100, 2)}
                    self.assertEqual(engine.active_count, 50)
                    query = X[1]
                    for mode in ("exact", "auto", "ann"):
                        for k in (0, 1, 7, 50, 500):
                            res = engine.search(query, k, mode=mode)
                            ids = [rid for rid, _ in res]
                            self.assertEqual(len(ids), min(k, 50), (mode, k))
                            self.assertEqual(len(set(ids)), len(ids))
                            self.assertTrue(set(ids) <= alive_ids)
                        allowed = {f"v{i}" for i in range(1, 100, 2) if i % 4 == 1}
                        for k in (1, 7, 100):
                            res = engine.search(query, k, mode=mode, filter={"group": 1})
                            ids = [rid for rid, _ in res]
                            self.assertEqual(len(ids), min(k, len(allowed)), (mode, k))
                            self.assertEqual(len(set(ids)), len(ids))
                            self.assertTrue(set(ids) <= allowed)
                        allowed_callable = {f"v{i}" for i in range(1, 100, 2) if i % 8 == 3}
                        filtered = engine.search(
                            query,
                            7,
                            mode=mode,
                            filter=lambda meta, rid: meta["index"] % 8 == 3,
                        )
                        ids = [rid for rid, _ in filtered]
                        self.assertEqual(len(ids), min(7, len(allowed_callable)))
                        self.assertTrue(set(ids) <= allowed_callable)
                        self.assertEqual(
                            engine.search(query, 5, mode=mode, filter={"group": 99}), []
                        )
                        self.assertEqual(
                            engine.search(query, 500, mode=mode, filter={"even": True}), []
                        )
                        self.assertEqual(
                            engine.search(query, 500, mode=mode, filter={"tags": ["odd"]}),
                            engine.search(query, 500, mode=mode),
                        )

    def test_delete_all_and_delete_until_one(self):
        for index_type in INDEX_TYPES:
            with self.subTest(index_type=index_type):
                engine, X, _ = build_engine(index_type, n=40)
                for i in range(40):
                    engine.delete(f"v{i}")
                self.assertEqual((engine.active_count, engine.deleted_count), (0, 40))
                for mode in ("exact", "auto", "ann"):
                    self.assertEqual(engine.search(X[0], 5, mode=mode), [])
                    self.assertEqual(engine.search(X[0], 5, mode=mode, filter={}), [])
                    self.assertEqual(
                        engine.search(X[0], 0, mode=mode, filter=lambda m, rid: True), []
                    )
                # deleted-only ids remain unreachable and cannot be resurrected
                with self.assertRaises(DuplicateIDError):
                    engine.add("v0", X[0])
            with self.subTest(index_type=index_type, case="one-alive"):
                engine, X, _ = build_engine(index_type, n=40)
                for i in range(39):
                    engine.delete(f"v{i}")
                for mode in ("exact", "auto", "ann"):
                    res = engine.search(X[39], 5, mode=mode)
                    self.assertEqual([rid for rid, _ in res], ["v39"])
                    self.assertEqual(
                        engine.search(X[39], 5, mode=mode, filter={"group": 39 % 4})[0][0],
                        "v39",
                    )
                    self.assertEqual(
                        engine.search(X[39], 5, mode=mode, filter={"index": 0}), []
                    )

    def test_invalid_filters_rejected_all_modes(self):
        for index_type in INDEX_TYPES:
            engine, X, _ = build_engine(index_type, n=40)
            for mode in ("exact", "auto", "ann"):
                for bad in (["x"], "x", 5, {"x": object()}, {"x": float("nan")}, {1: "x"}):
                    for k in (0, 3):
                        with self.subTest(index_type=index_type, mode=mode, bad=bad, k=k):
                            with self.assertRaises(ValueError):
                                engine.search(X[0], k, mode=mode, filter=bad)

    def test_hnsw_extends_beam_for_deleted_and_filtered(self):
        engine, X, _ = build_engine(
            "hnsw", n=160, seed=11, M=8, ef_construction=80, ef_search=2
        )
        q = X[10]
        order = sorted(
            range(160),
            key=lambda i: (
                -metric_score("cosine", X[i].tolist(), q.tolist()),
                i,
            ),
        )
        deleted = {f"v{i}" for i in order[:20]}
        for rid in deleted:
            engine.delete(rid)
        res = engine.search_ann(q, 5)
        self.assertEqual(len(res), 5)
        self.assertTrue(all(rid not in deleted for rid, _ in res))
        # k larger than the alive pool returns every alive row
        all_res = engine.search_ann(q, 500)
        self.assertEqual(len(all_res), 160 - len(deleted))
        self.assertTrue(all(rid not in deleted for rid, _ in all_res))
        # small beam + selective filter has to retry until k allowed rows are found
        allowed_group = {
            f"v{i}" for i in range(160) if i % 4 == 3 and f"v{i}" not in deleted
        }
        filtered = engine.search_ann(q, 5, filter={"group": 3})
        self.assertEqual(len(filtered), min(5, len(allowed_group)))
        self.assertEqual(len({rid for rid, _ in filtered}), len(filtered))
        for rid, _ in filtered:
            self.assertNotIn(rid, deleted)
            self.assertEqual(engine.metadata_of(rid)["group"], 3)
            self.assertIn(rid, allowed_group)
        # a callable filter that keeps every 16th row (8 rows total) also fills k
        allowed = {
            f"v{i}" for i in range(160) if i % 16 == 5
        } - deleted
        callable_res = engine.search_ann(q, 5, filter=lambda m, rid: m["index"] % 16 == 5)
        self.assertEqual(len(callable_res), min(5, len(allowed)))
        self.assertTrue({rid for rid, _ in callable_res} <= allowed)
        # filtered result ordering stays best-first
        for mode in ("exact", "ann"):
            scores = [s for _, s in engine.search(q, 5, mode=mode, filter={"group": 3})]
            self.assertEqual(scores, sorted(scores, reverse=True))

    def test_hnsw_deleted_only_graph_still_traverses(self):
        engine, X, _ = build_engine("hnsw", n=80, M=4, ef_construction=40, ef_search=20)
        # delete a contiguous block including the entry point region
        for i in range(0, 30):
            engine.delete(f"v{i}")
        res = engine.search_ann(X[70], 5)
        self.assertEqual(len(res), 5)
        self.assertTrue(all(int(rid[1:]) >= 30 for rid, _ in res))
        self.assertIn("v70", {rid for rid, _ in res})

    def test_ivf_probes_past_deleted_and_filtered_rows(self):
        engine, X, _ = build_engine("ivf", n=120, nlist=4, nprobe=1, kmeans_iters=10)
        q = X[0]
        label = engine.index._nearest_centroid(q)
        rows = [int(r) for r in engine.index._lists[label]]
        self.assertGreater(len(rows), 3)
        keep = set(rows[:2])
        deleted = {f"v{row}" for row in rows if row not in keep}
        for rid in deleted:
            engine.delete(rid)
        # the nearest list now holds only 2 allowed rows, so probing must expand
        res = engine.search_ann(q, 5, nprobe=1)
        self.assertEqual(len(res), 5)
        self.assertTrue(all(rid not in deleted for rid, _ in res))
        self.assertEqual(len({rid for rid, _ in res}), 5)
        # the full alive pool is returned when k is huge
        self.assertEqual(len(engine.search_ann(q, 500, nprobe=1)), 120 - len(deleted))
        # a selective filter also counts only allowed rows toward k
        allowed = {
            f"v{row}"
            for row in range(120)
            if f"v{row}" not in deleted and engine.metadata_of(f"v{row}")["group"] == 1
        }
        filtered = engine.search_ann(q, 5, nprobe=1, filter={"group": 1})
        self.assertEqual(len(filtered), min(5, len(allowed)))
        for rid, _ in filtered:
            self.assertNotIn(rid, deleted)
            self.assertEqual(engine.metadata_of(rid)["group"], 1)
            self.assertIn(rid, allowed)
        everything = engine.search_ann(q, 500, nprobe=1, filter={"group": 1})
        self.assertEqual({rid for rid, _ in everything}, allowed)
        # callable filter: only 20 allowed rows total
        callable_allowed = {
            f"v{i}"
            for i in range(120)
            if f"v{i}" not in deleted and engine.metadata_of(f"v{i}")["index"] % 6 == 0
        }
        callable_res = engine.search_ann(
            q, 5, nprobe=1, filter=lambda m, rid: m["index"] % 6 == 0
        )
        self.assertEqual(len(callable_res), min(5, len(callable_allowed)))
        self.assertTrue(all(engine.metadata_of(rid)["index"] % 6 == 0 for rid, _ in callable_res))
        # exact scores are returned by IVF-Flat
        for rid, score in res:
            expected = metric_score("cosine", q.tolist(), engine.store.get(rid).tolist())
            self.assertAlmostEqual(score, expected, places=4)

    def test_ivfpq_deleted_and_filtered_with_and_without_rerank(self):
        for metric in ("cosine", "euclidean"):
            with self.subTest(metric=metric):
                engine, X, _ = build_engine(
                    "ivf_pq",
                    metric=metric,
                    n=120,
                    nlist=4,
                    nprobe=1,
                    n_subquantizers=4,
                    n_centroids=16,
                    kmeans_iters=10,
                    pq_kmeans_iters=6,
                    rerank_k=30,
                )
                q = X[3]
                label = int(engine.index.labels[3])
                rows = [int(r) for r in engine.index._lists[label]]
                deleted_rows = rows[: max(1, len(rows) // 2)]
                deleted = {f"v{row}" for row in deleted_rows}
                for rid in deleted:
                    engine.delete(rid)
                # rerank path: fewer allowed candidates in the first list than
                # max(k, rerank_k), so probing must expand to collect allowed ones
                res = engine.search_ann(q, 5)
                self.assertEqual(len(res), 5)
                self.assertEqual(len({rid for rid, _ in res}), 5)
                self.assertTrue(all(rid not in deleted for rid, _ in res))
                for rid, score in res:
                    expected = metric_score(metric, q.tolist(), engine.store.get(rid).tolist())
                    self.assertAlmostEqual(score, expected, places=4)
                # pure ADC path also drops deleted rows and fills k
                pure = engine.search_ann(q, 5, rerank_k=0)
                self.assertEqual(len(pure), 5)
                self.assertTrue(all(rid not in deleted for rid, _ in pure))
                # selective filter with a rerank shortlist longer than the
                # allowed pool: probe all lists and return only allowed rows
                allowed = {
                    f"v{i}"
                    for i in range(120)
                    if f"v{i}" not in deleted and engine.metadata_of(f"v{i}")["group"] == 1
                }
                filtered = engine.search_ann(q, 5, rerank_k=50, filter={"group": 1})
                self.assertEqual(len(filtered), min(5, len(allowed)))
                self.assertTrue({rid for rid, _ in filtered} <= allowed)
                for rid, score in filtered:
                    expected = metric_score(metric, q.tolist(), engine.store.get(rid).tolist())
                    self.assertAlmostEqual(score, expected, places=4)
                everything = engine.search_ann(q, 500, rerank_k=50, filter={"group": 1})
                self.assertEqual({rid for rid, _ in everything}, allowed)
                self.assertEqual(
                    engine.search_ann(q, 5, filter={"group": 99}), []
                )
                callable_res = engine.search_ann(
                    q, 5, rerank_k=20, filter=lambda m, rid: m["index"] % 8 == 2
                )
                callable_allowed = {
                    f"v{i}"
                    for i in range(120)
                    if f"v{i}" not in deleted and engine.metadata_of(f"v{i}")["index"] % 8 == 2
                }
                self.assertEqual(len(callable_res), min(5, len(callable_allowed)))
                self.assertTrue(
                    all(
                        engine.metadata_of(rid)["index"] % 8 == 2
                        for rid, _ in callable_res
                    )
                )


class TestEngineApi(unittest.TestCase):
    def test_engine_api_semantics(self):
        engine = VectorForge(2, "euclidean")
        engine.add("a", [0, 0], {"k": 1})
        engine.add_batch([("b", [2, 0]), ("c", [4, 0], {"k": 2})])
        self.assertIn("a", engine)
        self.assertNotIn("zz", engine)
        self.assertEqual(engine.metadata_of("a"), {"k": 1})
        self.assertEqual(engine.metadata_of("b"), {})
        self.assertEqual(engine.metadata_of("c"), {"k": 2})
        self.assertEqual(len(engine), 3)
        self.assertEqual((engine.active_count, engine.deleted_count), (3, 0))
        self.assertEqual(engine.search_exact([0, 0], 5, filter={"k": 1})[0][0], "a")
        self.assertEqual(
            [rid for rid, _ in engine.search([0, 0], 5, filter={"k": 1})], ["a"]
        )
        self.assertTrue(engine.delete("b"))
        self.assertFalse(engine.delete("b"))
        with self.assertRaises(KeyError):
            engine.delete("missing")
        self.assertEqual((len(engine), engine.active_count, engine.deleted_count), (3, 2, 1))
        self.assertEqual(engine.metadata_of("b"), {})
        with self.assertRaises(DuplicateIDError):
            engine.add("b", [1, 1])
        with self.assertRaises(DuplicateIDError):
            engine.add_batch([("x", [1, 1]), ("b", [2, 2])])
        self.assertEqual([rid for rid, _ in engine.search([0, 0], 5)], ["a", "c"])
        info = engine.info()
        self.assertEqual(info["count"], 3)
        self.assertEqual(info["active_count"], 2)
        self.assertEqual(info["deleted_count"], 1)

    def test_readd_and_metadata_validation_leave_engine_unchanged(self):
        engine = VectorForge(2, "cosine")
        engine.add("a", [1, 0], {"x": 1})
        engine.delete("a")
        for bad_meta in ({"x": float("nan")}, [1], {"x": object()}):
            with self.assertRaises(ValueError):
                engine.add("a", [1, 0], bad_meta)
        self.assertEqual([engine.store.id_at(row) for row in range(len(engine))], ["a"])
        self.assertEqual(len(engine), 1)
        self.assertEqual(engine.metadata_of("a"), {"x": 1})
        self.assertEqual(engine.active_count, 0)

    def test_filter_callable_metadata_copy_via_engine(self):
        engine = VectorForge(2, "euclidean")
        engine.add_batch([("a", [0, 0], {"tags": ["x"]}), ("b", [1, 0], {"tags": ["y"]})])

        def sneaky(meta, rid):
            meta["tags"].append("hacked")
            meta["injected"] = True
            return rid == "a"

        self.assertEqual([rid for rid, _ in engine.search([0, 0], 5, filter=sneaky)], ["a"])
        self.assertEqual(engine.metadata_of("a"), {"tags": ["x"]})
        self.assertEqual(engine.metadata_of("b"), {"tags": ["y"]})


class TestPersistenceDeletionMetadata(unittest.TestCase):
    def test_round_trip_metadata_and_deleted_all_index_types(self):
        for index_type in (*INDEX_TYPES, None):
            with self.subTest(index_type=index_type):
                engine, X, Q = build_engine(index_type, n=80)
                for i in range(0, 80, 5):
                    engine.delete(f"v{i}")
                with tempfile.TemporaryDirectory() as tmp:
                    path = os.path.join(tmp, "db.vf")
                    engine.save(path)
                    header = read_engine_header(path)
                    self.assertEqual(header["version"], 4)
                    self.assertEqual(header["metadata"], engine.store.all_metadata())
                    self.assertEqual(header["alive"], [engine.store.is_row_alive(i) for i in range(80)])
                    loaded = VectorForge.load(path)
                    self.assertEqual(loaded.info(), engine.info())
                    self.assertEqual(loaded.active_count, engine.active_count)
                    self.assertEqual(loaded.deleted_count, engine.deleted_count)
                    self.assertEqual(loaded.store.all_metadata(), engine.store.all_metadata())
                    np.testing.assert_array_equal(loaded.store.alive, engine.store.alive)
                    for rid in ("v0", "v1", "v17"):
                        self.assertEqual(loaded.metadata_of(rid), engine.metadata_of(rid))
                    for q in Q[:2]:
                        self.assertEqual(loaded.search_exact(q, 7), engine.search_exact(q, 7))
                        if index_type is not None:
                            self.assertEqual(loaded.search_ann(q, 7), engine.search_ann(q, 7))
                            self.assertEqual(
                                loaded.search_ann(q, 7, filter={"group": 2}),
                                engine.search_ann(q, 7, filter={"group": 2}),
                            )
                        self.assertEqual(
                            loaded.search(q, 7, mode="auto", filter={"color": "red"}),
                            engine.search(q, 7, mode="auto", filter={"color": "red"}),
                        )
                    # incremental add / delete after loading persist correctly
                    loaded.add("new", np.ones(8, dtype=np.float32), {"group": 2, "note": "new"})
                    self.assertEqual(loaded.metadata_of("new"), {"group": 2, "note": "new"})
                    self.assertTrue(loaded.delete("v1"))
                    loaded.save(path)
                    again = VectorForge.load(path)
                    self.assertEqual(again.metadata_of("new"), {"group": 2, "note": "new"})
                    self.assertFalse(again.store.is_alive("v1"))
                    self.assertTrue(again.store.is_alive("new"))
                    self.assertEqual(len(again), 81)
                    self.assertEqual(again.active_count, 81 - 16 - 1)
                    if index_type is not None:
                        self.assertEqual(
                            again.search_ann(np.ones(8, dtype=np.float32), 1)[0][0], "new"
                        )
                    self.assertEqual(os.listdir(tmp), ["db.vf"])

    def test_old_versions_load_with_empty_metadata_and_all_alive(self):
        cases = (
            (1, "hnsw", ("ivf", "ivf_pq")),
            (2, "ivf", ("ivf_pq",)),
            (3, "ivf_pq", ()),
            (3, None, ()),
        )
        for version, index_type, drop_keys in cases:
            with self.subTest(version=version, index_type=index_type):
                engine, X, Q = build_engine(index_type, n=60)
                with tempfile.TemporaryDirectory() as tmp:
                    path = os.path.join(tmp, "old.vf")
                    engine.save(path)

                    def downgrade(header):
                        header["version"] = version
                        header.pop("metadata")
                        header.pop("alive")
                        for key in drop_keys:
                            header.pop(key, None)

                    rewrite_engine_header(path, downgrade)
                    loaded = VectorForge.load(path)
                    self.assertEqual(loaded.active_count, len(engine))
                    self.assertEqual(loaded.deleted_count, 0)
                    self.assertTrue(all(loaded.store.is_row_alive(row) for row in range(60)))
                    self.assertEqual(loaded.store.all_metadata(), [{} for _ in range(60)])
                    self.assertEqual(loaded.info(), engine.info())
                    for rid in ("v0", "v59"):
                        self.assertEqual(loaded.metadata_of(rid), {})
                    for q in Q[:2]:
                        self.assertEqual(loaded.search_exact(q, 5), engine.search_exact(q, 5))
                        if index_type is not None:
                            self.assertEqual(loaded.search_ann(q, 5), engine.search_ann(q, 5))

    def test_v4_corruption_rejected(self):
        engine, _, _ = build_engine("hnsw", n=20)
        cases = [
            ("missing metadata", lambda h: h.pop("metadata")),
            ("missing alive", lambda h: h.pop("alive")),
            ("metadata count", lambda h: h["metadata"].pop()),
            ("metadata not dict", lambda h: h["metadata"].__setitem__(0, ["x"])),
            ("metadata nan", lambda h: h["metadata"].__setitem__(0, {"x": float("nan")})),
            ("metadata string", lambda h: h["metadata"].__setitem__(0, "nope")),
            ("alive count", lambda h: h["alive"].pop()),
            ("alive int", lambda h: h["alive"].__setitem__(0, 1)),
            ("alive string", lambda h: h["alive"].__setitem__(0, "yes")),
            ("alive not list", lambda h: h.__setitem__("alive", "yes")),
            ("unsupported version", lambda h: h.__setitem__("version", 5)),
            ("bool version", lambda h: h.__setitem__("version", True)),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "db.vf")
            for name, mutate in cases:
                with self.subTest(name=name):
                    engine.save(path)
                    rewrite_engine_header(path, mutate)
                    with self.assertRaises(ValueError):
                        VectorForge.load(path)

    def test_v4_metadata_survives_json_types(self):
        engine = VectorForge(2, "euclidean")
        metadata = {
            "s": "text",
            "n": 3,
            "f": 1.5,
            "b": True,
            "none": None,
            "list": [1, "two", {"three": 3}],
            "nested": {"a": [True, None]},
        }
        engine.add("a", [0, 0], metadata)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "db.vf")
            engine.save(path)
            loaded = VectorForge.load(path)
            self.assertEqual(loaded.metadata_of("a"), metadata)
            self.assertEqual(loaded.store.all_metadata(), engine.store.all_metadata())


class TestCliDeletionMetadata(unittest.TestCase):
    def test_add_metadata_filter_delete_info(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "db.vf")
            self.assertEqual(run_cli("create", path, "--dim", "3", "--metric", "cosine")[0], 0)
            entries = (
                ("a", [1, 0, 0], {"color": "red", "rank": 1, "tags": ["x", "y"]}),
                ("b", [0, 1, 0], {"color": "blue", "rank": 2}),
                ("c", [0.8, 0.2, 0], None),
            )
            for vid, vec, meta in entries:
                argv = ["add", path, "--id", vid, "--vector", json.dumps(vec)]
                if meta is not None:
                    argv += ["--metadata", json.dumps(meta)]
                code, _, err = run_cli(*argv)
                self.assertEqual(code, 0, err)
            code, out, _ = run_cli("info", path)
            info = json.loads(out)
            self.assertEqual((info["count"], info["active_count"], info["deleted_count"]), (3, 3, 0))
            engine = VectorForge.load(path)
            self.assertEqual(engine.metadata_of("a"), entries[0][2])
            self.assertEqual(engine.metadata_of("b"), entries[1][2])
            self.assertEqual(engine.metadata_of("c"), {})
            # dict equality filter (subset of metadata)
            for flt, expected in (
                ('{"color": "red"}', ["a"]),
                ('{"rank": 1, "color": "red"}', ["a"]),
                ('{"tags": ["x", "y"]}', ["a"]),
                ('{"color": "green"}', []),
                ('{"missing": 1}', []),
            ):
                code, out, err = run_cli(
                    "search", path, "--vector", "[1, 0, 0]", "-k", "5", "--filter", flt
                )
                self.assertEqual(code, 0, err)
                res = json.loads(out)
                self.assertEqual([r["id"] for r in res["results"]], expected, flt)
            # empty filter still applies the alive mask
            code, out, _ = run_cli("search", path, "--vector", "[1, 0, 0]", "-k", "5", "--filter", "{}")
            self.assertEqual(
                [r["id"] for r in json.loads(out)["results"]],
                [rid for rid, _ in engine.search_exact([1, 0, 0], 5)],
            )
            # delete via --id
            code, out, err = run_cli("delete", path, "--id", "b")
            self.assertEqual(code, 0, err)
            payload = json.loads(out)
            self.assertEqual(payload["deleted"], "b")
            self.assertFalse(payload["already_deleted"])
            self.assertEqual((payload["count"], payload["active_count"], payload["deleted_count"]), (3, 2, 1))
            info = json.loads(run_cli("info", path)[1])
            self.assertEqual((info["count"], info["active_count"], info["deleted_count"]), (3, 2, 1))
            # deleted row is never returned and does not satisfy filters
            code, out, _ = run_cli("search", path, "--vector", "[0, 1, 0]", "-k", "5")
            self.assertNotIn("b", [r["id"] for r in json.loads(out)["results"]])
            code, out, _ = run_cli("search", path, "--vector", "[0, 1, 0]", "-k", "5", "--filter", '{"color": "blue"}')
            self.assertEqual(json.loads(out)["results"], [])
            # deleting twice is idempotent
            code, out, _ = run_cli("delete", path, "--id", "b")
            self.assertEqual(code, 0)
            payload = json.loads(out)
            self.assertTrue(payload["already_deleted"])
            self.assertEqual((payload["active_count"], payload["deleted_count"]), (2, 1))
            # positional id form also works; metadata stays accessible
            code, out, err = run_cli("delete", path, "a")
            self.assertEqual(code, 0, err)
            payload = json.loads(out)
            self.assertEqual(payload["deleted"], "a")
            self.assertEqual((payload["count"], payload["active_count"], payload["deleted_count"]), (3, 1, 2))
            engine = VectorForge.load(path)
            self.assertEqual(engine.metadata_of("b"), entries[1][2])
            self.assertEqual([r["id"] for r in json.loads(run_cli("search", path, "--vector", "[1, 0, 0]", "-k", "5")[1])["results"]], ["c"])
            # error cases
            for bad in ("not-json", "[1, 2]", '{"x": NaN}'):
                code, out, err = run_cli("add", path, "--id", "z", "--vector", "[1, 0, 0]", "--metadata", bad)
                self.assertEqual(code, 1, bad)
                self.assertIn("error:", err)
                self.assertEqual(out, "")
            self.assertEqual(len(VectorForge.load(path)), 3)
            for bad in ("not-json", "[1]", '{"x": NaN}'):
                code, out, err = run_cli("search", path, "--vector", "[1, 0, 0]", "--filter", bad)
                self.assertEqual(code, 1, bad)
                self.assertIn("error:", err)
                self.assertEqual(out, "")
            code, _, err = run_cli("delete", path, "--id", "missing")
            self.assertEqual(code, 1)
            self.assertIn("unknown id", err)
            code, _, err = run_cli("delete", path, "a", "--id", "a")
            self.assertEqual(code, 1)
            code, _, err = run_cli("add", path, "--id", "a", "--vector", "[1, 0, 0]")
            self.assertEqual(code, 1)
            self.assertIn("duplicate", err)
            self.assertEqual(len(VectorForge.load(path)), 3)

    def test_filter_with_all_index_types(self):
        index_specs = (
            ("hnsw", ["--M", "4", "--ef-construction", "20", "--ef-search", "5"]),
            ("ivf", ["--nlist", "4", "--nprobe", "1", "--kmeans-iters", "5"]),
            (
                "ivf_pq",
                [
                    "--nlist", "4", "--nprobe", "1", "--n-subquantizers", "2",
                    "--n-centroids", "4", "--kmeans-iters", "5", "--pq-kmeans-iters", "3",
                    "--rerank-k", "10",
                ],
            ),
        )
        rng = np.random.default_rng(4)
        centers = rng.normal(size=(4, 4)).astype(np.float32)
        points = (centers[rng.integers(0, 4, 24)] + 0.05 * rng.normal(size=(24, 4))).astype(np.float32)
        for index_type, flags in index_specs:
            with self.subTest(index_type=index_type), tempfile.TemporaryDirectory() as tmp:
                path = os.path.join(tmp, "db.vf")
                self.assertEqual(run_cli("create", path, "--dim", "4", "--metric", "cosine")[0], 0)
                for i in range(24):
                    meta = {"group": i % 3, "color": ("red", "blue")[i % 2], "index": i}
                    code, _, err = run_cli(
                        "add", path, "--id", f"v{i}", "--vector", json.dumps(points[i].tolist()),
                        "--metadata", json.dumps(meta),
                    )
                    self.assertEqual(code, 0, err)
                code, _, err = run_cli("build", path, "--type", index_type, *flags)
                self.assertEqual(code, 0, err)
                for vid in ("v1", "v4"):
                    self.assertEqual(run_cli("delete", path, "--id", vid)[0], 0)
                code, out, _ = run_cli("info", path)
                info = json.loads(out)
                self.assertEqual((info["count"], info["active_count"], info["deleted_count"]), (24, 22, 2))
                self.assertEqual(info["index_type"], index_type)
                query = json.dumps(points[1].tolist())
                allowed = {f"v{i}" for i in range(24) if i % 3 == 1} - {"v1", "v4"}
                self.assertEqual(len(allowed), 6)
                for mode in ("ann", "auto"):
                    code, out, err = run_cli(
                        "search", path, "--vector", query, "-k", "5", "--mode", mode,
                        "--filter", '{"group": 1}',
                    )
                    self.assertEqual(code, 0, err)
                    payload = json.loads(out)
                    ids = [r["id"] for r in payload["results"]]
                    self.assertEqual(len(ids), 5, (index_type, mode))
                    self.assertEqual(len(set(ids)), 5)
                    self.assertTrue(set(ids) <= allowed)
                    if mode == "auto":
                        self.assertEqual(payload["mode"], "ann")
                code, out, err = run_cli(
                    "search", path, "--vector", query, "-k", "50", "--mode", "exact",
                    "--filter", '{"group": 1}',
                )
                self.assertEqual(code, 0, err)
                self.assertEqual({r["id"] for r in json.loads(out)["results"]}, allowed)
                code, out, err = run_cli(
                    "search", path, "--vector", query, "-k", "50", "--mode", "ann",
                    "--filter", '{"group": 1}',
                )
                self.assertEqual(code, 0, err)
                self.assertEqual({r["id"] for r in json.loads(out)["results"]}, allowed)
                code, out, err = run_cli(
                    "search", path, "--vector", query, "-k", "5", "--mode", "ann",
                    "--filter", '{"group": 9}',
                )
                self.assertEqual(code, 0, err)
                self.assertEqual(json.loads(out)["results"], [])
                # delete all rows of one group, the filter only sees survivors
                for vid in sorted(allowed):
                    self.assertEqual(run_cli("delete", path, "--id", vid)[0], 0)
                code, out, err = run_cli(
                    "search", path, "--vector", query, "-k", "5", "--mode", "ann",
                    "--filter", '{"group": 1}',
                )
                self.assertEqual(code, 0, err)
                self.assertEqual(json.loads(out)["results"], [])
                info = json.loads(run_cli("info", path)[1])
                self.assertEqual((info["count"], info["active_count"], info["deleted_count"]), (24, 16, 8))

    def test_add_batch_still_defaults_metadata_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "db.vf")
            npy = os.path.join(tmp, "v.npy")
            ids = os.path.join(tmp, "ids.txt")
            self.assertEqual(run_cli("create", path, "--dim", "2")[0], 0)
            np.save(npy, np.array([[0, 0], [1, 0]], dtype=np.float32))
            with open(ids, "w") as f:
                f.write("a\nb\n")
            code, out, err = run_cli("add-batch", path, "--vectors", npy, "--ids", ids)
            self.assertEqual(code, 0, err)
            engine = VectorForge.load(path)
            self.assertEqual(engine.metadata_of("a"), {})
            self.assertEqual(engine.metadata_of("b"), {})
            self.assertEqual((engine.active_count, engine.deleted_count), (2, 0))
            self.assertEqual(run_cli("delete", path, "--id", "b")[0], 0)
            self.assertEqual(VectorForge.load(path).active_count, 1)


if __name__ == "__main__":
    unittest.main()
