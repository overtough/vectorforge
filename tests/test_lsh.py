import json
import os
import struct
import tempfile
import unittest

import numpy as np

from vectorforge import LshIndex, VectorForge, VectorStore
from vectorforge.lsh import _embed_query, _embed_rows, _limit2_for
from vectorforge.metrics import metric_score

MAGIC = b"VFORGE1\n"


def clustered(n=600, dim=16, nq=30, seed=3, n_centers=8, noise=0.15):
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(n_centers, dim))
    data = centers[rng.integers(0, n_centers, n + nq)] + noise * rng.normal(
        size=(n + nq, dim)
    )
    return data[:n].astype(np.float32), data[n:].astype(np.float32)


def recall_at_k(ann, exact, k):
    return sum(
        len({i for i, _ in a[:k]} & {i for i, _ in e[:k]}) / k
        for a, e in zip(ann, exact)
    ) / len(ann)


def read_header(path):
    with open(path, "rb") as f:
        data = f.read()
    offset = len(MAGIC)
    (hlen,) = struct.unpack("<Q", data[offset : offset + 8])
    return json.loads(data[offset + 8 : offset + 8 + hlen])


def rewrite_header(path, mutate):
    with open(path, "rb") as f:
        data = f.read()
    offset = len(MAGIC)
    (hlen,) = struct.unpack("<Q", data[offset : offset + 8])
    header = json.loads(data[offset + 8 : offset + 8 + hlen])
    mutate(header)
    new_header = json.dumps(header, ensure_ascii=False).encode("utf-8")
    with open(path, "wb") as f:
        f.write(
            MAGIC
            + struct.pack("<Q", len(new_header))
            + new_header
            + data[offset + 8 + hlen :]
        )


def state_offset(data):
    offset = len(MAGIC)
    (hlen,) = struct.unpack("<Q", data[offset : offset + 8])
    header = json.loads(data[offset + 8 : offset + 8 + hlen])
    return offset + 8 + hlen + header["count"] * header["dim"] * 4


class TestLshParams(unittest.TestCase):
    def test_param_validation(self):
        store = VectorStore(4)
        for kwargs in (
            {"n_tables": 0},
            {"n_tables": -1},
            {"n_tables": True},
            {"n_tables": 1.5},
            {"n_tables": "2"},
            {"hash_bits": 0},
            {"hash_bits": 65},
            {"hash_bits": True},
            {"hash_bits": 2.0},
            {"probe": -1},
            {"probe": True},
            {"probe": 1.5},
            {"probe": "1"},
            {"seed": 1.5},
            {"seed": True},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    LshIndex(store, **kwargs)
        ok = LshIndex(
            store,
            n_tables=np.int64(2),
            hash_bits=np.int64(4),
            probe=np.int64(0),
            seed=np.int64(1),
        )
        self.assertEqual((ok.n_tables, ok.hash_bits, ok.probe, ok.seed), (2, 4, 0, 1))

        engine = VectorForge(8, "cosine")
        with self.assertRaises(ValueError):
            engine.build_index("bogus")
        self.assertIsNone(engine.index)
        for typ in ("hnsw", "ivf", "ivf_pq", "sq"):
            for kwargs in ({"n_tables": 2}, {"hash_bits": 4}, {"probe": 1}):
                with self.subTest(typ=typ, kwargs=kwargs):
                    with self.assertRaises(ValueError):
                        engine.build_index(typ, **kwargs)
        for typ in ("hnsw", "ivf", "ivf_pq", "lsh"):
            with self.assertRaises(ValueError):
                engine.build_index(typ, bits=8)
        self.assertIsNone(engine.index)

    def test_rebuild_keeps_or_overrides_lsh_params(self):
        rng = np.random.default_rng(0)
        engine = VectorForge(4, "cosine", seed=11)
        engine.add_batch((f"v{i}", rng.normal(size=4)) for i in range(20))
        index = engine.build_index("lsh", n_tables=3, hash_bits=5, probe=2, seed=7)
        self.assertEqual(index.seed, 7)
        self.assertEqual(
            (engine.lsh_n_tables, engine.lsh_hash_bits, engine.lsh_probe), (3, 5, 2)
        )
        again = engine.build_index("lsh")  # keyword omitted -> stored engine defaults
        self.assertEqual((again.n_tables, again.hash_bits, again.probe, again.seed), (3, 5, 2, 7))
        changed = engine.build_index("lsh", n_tables=4, seed=8)
        self.assertEqual((changed.n_tables, changed.hash_bits, changed.probe), (4, 5, 2))
        self.assertEqual(changed.seed, 8)
        self.assertEqual(engine.info()["index"]["seed"], 8)

    def test_index_meta_info_and_memory(self):
        rng = np.random.default_rng(3)
        X = rng.normal(size=(40, 8)).astype(np.float32)
        engine = VectorForge(8, "cosine")
        engine.add_batch((f"v{i}", X[i]) for i in range(len(X)))
        index = engine.build_index("lsh", n_tables=4, hash_bits=6, probe=1, seed=9)
        self.assertIsInstance(index, LshIndex)
        self.assertEqual(engine.index_type, "lsh")
        self.assertEqual(engine.index, index)
        self.assertEqual(index.hyperplanes.shape, (4, 6, 8))
        self.assertEqual(index.codes.shape, (40, 4))
        self.assertEqual(index.codes.dtype, np.uint64)
        self.assertTrue(np.all(index.codes < (1 << 6)))
        meta = index.meta()
        self.assertEqual(meta["type"], "lsh")
        self.assertEqual(
            (meta["n_tables"], meta["hash_bits"], meta["probe"], meta["seed"]), (4, 6, 1, 9)
        )
        self.assertEqual(meta["stored"], 40)
        self.assertEqual(meta["buckets"], index.bucket_count())
        self.assertEqual(meta["buckets"], sum(len(t) for t in index._tables))
        expected_memory = (
            index.hyperplanes.nbytes
            + index.codes.nbytes
            + sum(8 * len(rows) for t in index._tables for rows in t.values())
        )
        self.assertEqual(index.memory_bytes(), expected_memory)
        self.assertEqual(meta["memory_bytes"], index.memory_bytes())
        info = engine.info()
        self.assertEqual(info["index_type"], "lsh")
        self.assertEqual(info["index"], meta)
        before = index.memory_bytes()
        engine.add("extra", rng.normal(size=8))
        self.assertEqual(len(engine.index.codes), 41)
        self.assertGreater(engine.index.memory_bytes(), before)
        # auto uses LSH; exact ignores it
        q = X[0]
        self.assertEqual(engine.search(q, 5), engine.search_ann(q, 5))
        self.assertEqual(engine.search(q, 5, mode="exact"), engine.search_exact(q, 5))

    def test_search_override_validation(self):
        X, Q = clustered(n=30, dim=8, nq=3)
        engine = VectorForge(8, "cosine")
        engine.add_batch((f"v{i}", X[i]) for i in range(len(X)))
        index = engine.build_index("lsh", n_tables=4, hash_bits=5, probe=1, seed=2)
        for bad in (-1, True, 1.5, "2"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    engine.search_ann(Q[0], 3, probe=bad)
        self.assertEqual(engine.search_ann(Q[0], 3), index.search(Q[0], 3, probe=1))
        # probe is LSH-only, nprobe/rerank_k are LSH-inapplicable
        engine.build_index("hnsw", M=4, ef_construction=20, ef_search=10)
        with self.assertRaises(ValueError):
            engine.search_ann(Q[0], 3, probe=1)
        engine.build_index("ivf", nlist=4, nprobe=2, kmeans_iters=5)
        with self.assertRaises(ValueError):
            engine.search_ann(Q[0], 3, probe=1)
        engine.build_index(
            "ivf_pq", nlist=4, nprobe=2, n_subquantizers=4, n_centroids=4,
            kmeans_iters=5, pq_kmeans_iters=3,
        )
        with self.assertRaises(ValueError):
            engine.search_ann(Q[0], 3, probe=1)
        engine.build_index("sq", bits=8)
        with self.assertRaises(ValueError):
            engine.search_ann(Q[0], 3, probe=1)
        engine.build_index("lsh", n_tables=4, hash_bits=5, probe=1, seed=2)
        with self.assertRaises(ValueError):
            engine.search_ann(Q[0], 3, nprobe=2)
        with self.assertRaises(ValueError):
            engine.search_ann(Q[0], 3, rerank_k=2)


class TestLshBehaviour(unittest.TestCase):
    def test_embedding_reductions_are_exact_monotone(self):
        rng = np.random.default_rng(21)
        dim = 6
        X = (rng.normal(size=(30, dim)) * rng.uniform(0.2, 3.0, size=(30, 1))).astype(
            np.float32
        )
        X = np.vstack([X, np.zeros((1, dim), dtype=np.float32)])
        Q = rng.normal(size=(5, dim)).astype(np.float32)
        for metric in ("dot", "euclidean"):
            with self.subTest(metric=metric):
                limit2 = _limit2_for(metric, X)
                embeddings = _embed_rows(X, metric, limit2)
                norms = np.linalg.norm(embeddings, axis=1)
                np.testing.assert_allclose(norms, np.full(len(X), np.sqrt(limit2)), rtol=1e-6)
                for q in Q:
                    q_emb = _embed_query(q, metric, dim)
                    cos = (embeddings @ q_emb) / (
                        norms * float(np.linalg.norm(q_emb))
                    )
                    if metric == "dot":
                        want = X.astype(np.float64) @ q.astype(np.float64)
                    else:
                        want = -np.sum(
                            (X.astype(np.float64) - q.astype(np.float64)) ** 2, axis=1
                        )
                    np.testing.assert_array_equal(np.argsort(cos), np.argsort(want))
        # cosine embedding is just unit rows (zero rows stay zero)
        cosine_emb = _embed_rows(X, "cosine", 0.0)
        np.testing.assert_allclose(np.linalg.norm(cosine_emb[:-1], axis=1), 1.0, rtol=1e-6)
        self.assertTrue(np.all(cosine_emb[-1] == 0.0))
        np.testing.assert_array_equal(
            np.argsort(-(cosine_emb[:-1] @ _embed_query(Q[0], "cosine", dim))),
            np.argsort(-(X[:-1] @ Q[0] / (np.linalg.norm(X[:-1], axis=1) * np.linalg.norm(Q[0])))),
        )

    def test_recall_against_exact_all_metrics(self):
        X, Q = clustered(n=600, dim=16, nq=30, seed=3, n_centers=8, noise=0.15)
        recalls = {}
        for metric in ("cosine", "dot", "euclidean"):
            with self.subTest(metric=metric):
                engine = VectorForge(16, metric, seed=3)
                engine.add_batch((f"v{i}", X[i]) for i in range(len(X)))
                engine.build_index("lsh", n_tables=8, hash_bits=8, probe=1, seed=7)
                ann = [engine.search_ann(q, 10) for q in Q]
                exact = [engine.search_exact(q, 10) for q in Q]
                for q, res in zip(Q, ann):
                    self.assertEqual(len(res), 10)
                    self.assertEqual(len({rid for rid, _ in res}), 10)
                    scores = [s for _, s in res]
                    ordered = sorted(scores, reverse=(metric != "euclidean"))
                    for got, want in zip(scores, ordered):
                        self.assertAlmostEqual(got, want, places=9)
                    for rid, score in res:
                        row = engine.store.row_of(rid)
                        self.assertAlmostEqual(
                            score, metric_score(metric, q, X[row]), places=4
                        )
                recalls[metric] = recall_at_k(ann, exact, 10)
        self.assertGreaterEqual(recalls["cosine"], 0.9, recalls)
        self.assertGreaterEqual(recalls["dot"], 0.8, recalls)
        self.assertGreaterEqual(recalls["euclidean"], 0.55, recalls)

    def test_is_approximate_but_full_probe_is_exact(self):
        X, Q = clustered(n=1500, dim=16, nq=20, seed=11, n_centers=24, noise=0.6)
        engine = VectorForge(16, "cosine", seed=3)
        engine.add_batch((f"v{i}", X[i]) for i in range(len(X)))
        engine.build_index("lsh", n_tables=4, hash_bits=6, probe=0, seed=7)
        ann = [engine.search_ann(q, 10) for q in Q]
        exact = [engine.search_exact(q, 10) for q in Q]
        self.assertTrue(any(a != e for a, e in zip(ann, exact)))
        self.assertGreaterEqual(recall_at_k(ann, exact, 10), 0.4)
        # probe radius >= hash_bits covers every bucket -> exact scan
        for q in Q[:5]:
            self.assertEqual(engine.search_ann(q, 10, probe=6), engine.search_exact(q, 10))
            self.assertEqual(engine.search_ann(q, 10, probe=100), engine.search_exact(q, 10))
        # probe=0 still exact when the buckets collect fewer than k allowed rows
        Xs, Qs = clustered(n=40, dim=16, nq=5, seed=2, n_centers=8, noise=0.15)
        for metric in ("cosine", "dot", "euclidean"):
            eng = VectorForge(16, metric, seed=3)
            eng.add_batch((f"v{i}", Xs[i]) for i in range(len(Xs)))
            eng.build_index("lsh", n_tables=2, hash_bits=4, probe=0, seed=1)
            for q in Qs:
                self.assertEqual(eng.search_ann(q, 20, probe=4), eng.search_exact(q, 20))
                self.assertEqual(len(eng.search_ann(q, 20, probe=0)), 20)

    def test_hash_bits_64_and_probe_clamp(self):
        rng = np.random.default_rng(4)
        X = rng.normal(size=(25, 4)).astype(np.float32)
        engine = VectorForge(4, "cosine", seed=1)
        engine.add_batch((f"v{i}", X[i]) for i in range(len(X)))
        index = engine.build_index("lsh", n_tables=3, hash_bits=64, probe=0, seed=5)
        self.assertEqual(index.codes.dtype, np.uint64)
        self.assertEqual(index.codes.shape, (25, 3))
        self.assertEqual(index.hyperplanes.shape, (3, 64, 4))
        self.assertEqual(engine.info()["index"]["buckets"], index.bucket_count())
        res = engine.search_ann(X[0], 5)
        self.assertEqual(len(res), 5)
        self.assertEqual(res[0][0], "v0")
        # probe >= hash_bits covers every bucket: exact results
        for q in X[:4]:
            self.assertEqual(engine.search_ann(q, 7, probe=64), engine.search_exact(q, 7))

    def test_k_and_query_edges(self):
        rng = np.random.default_rng(6)
        X = rng.normal(size=(5, 4)).astype(np.float32)
        engine = VectorForge(4, "euclidean")
        engine.add_batch((f"v{i}", X[i]) for i in range(len(X)))
        engine.build_index("lsh", n_tables=2, hash_bits=4, probe=1, seed=1)
        self.assertEqual(engine.search_ann(X[0], 0), [])
        res = engine.search_ann(X[0], 500)
        self.assertEqual(len(res), 5)
        self.assertEqual(len({rid for rid, _ in res}), 5)
        for bad_k in (-1, 1.5, True, "2"):
            with self.assertRaises(ValueError):
                engine.search_ann(X[0], bad_k)
        for bad_q in ([1, 2], [0.0] * 4 + [1.0], [float("nan")] * 4, [[0.0] * 4]):
            with self.assertRaises(ValueError):
                engine.search_ann(bad_q, 2)
        with self.assertRaises(ValueError):
            engine.search_ann(X[0], 2, filter=[1])
        with self.assertRaises(ValueError):
            engine.search_ann(X[0], 2, filter="group")

        empty = VectorForge(4, "cosine")
        empty.build_index("lsh", n_tables=2, hash_bits=4, probe=1, seed=1)
        self.assertEqual(empty.search_ann(np.ones(4), 3), [])
        self.assertEqual(empty.search_ann(np.zeros(4), 0), [])
        self.assertEqual(empty.search_exact(np.ones(4), 3), [])

    def test_zero_query_and_cosine_zero_rules(self):
        X = np.array(
            [[0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]],
            dtype=np.float32,
        )
        zero = [0.0, 0.0, 0.0, 0.0]
        for metric in ("cosine", "dot", "euclidean"):
            with self.subTest(metric=metric):
                engine = VectorForge(4, metric, seed=2)
                engine.add_batch((f"v{i}", X[i]) for i in range(len(X)))
                engine.build_index("lsh", n_tables=4, hash_bits=6, probe=1, seed=3)
                for k in (1, 3, 4, 10):
                    self.assertEqual(engine.search_ann(zero, k), engine.search_exact(zero, k))
                    self.assertEqual(len(engine.search_ann(zero, k)), min(k, 4))
                if metric == "cosine":
                    res = engine.search_ann([1.0, 0.0, 0.0, 0.0], 4, probe=6)
                    scores = dict(res)
                    self.assertEqual(scores["v0"], 0.0)
                    self.assertEqual(len(res), 4)
                    for rid, score in res:
                        row = engine.store.row_of(rid)
                        expected = metric_score("cosine", [1.0, 0.0, 0.0, 0.0], X[row])
                        self.assertAlmostEqual(score, expected, places=5)
                        self.assertGreaterEqual(score, -1.0)
                        self.assertLessEqual(score, 1.0)

    def test_filter_deletion_and_callable(self):
        X, Q = clustered(n=120, dim=8, nq=0, seed=5, n_centers=4, noise=0.1)
        engine = VectorForge(8, "cosine", seed=3)
        engine.add_batch(
            (f"v{i}", X[i], {"group": i % 4, "color": "red" if i % 2 == 0 else "blue"})
            for i in range(len(X))
        )
        engine.build_index("lsh", n_tables=6, hash_bits=7, probe=1, seed=4)
        for i in range(0, 120, 7):
            engine.delete(f"v{i}")
        q = X[3]
        res = engine.search_ann(q, 5, filter={"group": 1})
        ids = [rid for rid, _ in res]
        self.assertEqual(len(ids), 5)
        self.assertEqual(len(set(ids)), 5)
        self.assertTrue(all(i % 4 == 1 and i % 7 != 0 for i in (int(r[1:]) for r in ids)))
        for rid, score in res:
            row = engine.store.row_of(rid)
            self.assertAlmostEqual(score, metric_score("cosine", q, X[row]), places=4)
        allowed = [f"v{i}" for i in range(120) if i % 4 == 1 and i % 7 != 0]
        everything = engine.search_ann(q, 500, filter={"group": 1})
        self.assertEqual({rid for rid, _ in everything}, set(allowed))
        self.assertEqual(len(everything), len(allowed))
        for rid, score in everything:
            row = engine.store.row_of(rid)
            self.assertAlmostEqual(score, metric_score("cosine", q, X[row]), places=4)
        # no deleted id is ever returned without a filter either
        unfiltered = engine.search_ann(q, 500)
        self.assertEqual(len(unfiltered), 120 - len(range(0, 120, 7)))
        self.assertTrue(all(int(rid[1:]) % 7 != 0 for rid, _ in unfiltered))

        seen = []

        def sneaky(meta, rid):
            seen.append(rid)
            meta["group"] = 99
            meta["injected"] = True
            return meta.get("color") == "blue"

        blue = engine.search_ann(q, 10, filter=sneaky)
        self.assertEqual(len(blue), 10)
        self.assertTrue(blue)
        self.assertTrue(all(engine.store.is_alive(rid) for rid in seen))
        for rid, score in blue:
            row = engine.store.row_of(rid)
            self.assertEqual(engine.metadata_of(rid)["group"], row % 4)
            self.assertEqual(engine.metadata_of(rid)["color"], "blue")
            self.assertNotIn("injected", engine.metadata_of(rid))
            self.assertAlmostEqual(score, metric_score("cosine", q, X[row]), places=4)

        for i in range(2, 120, 4):
            engine.delete(f"v{i}")
        self.assertEqual(engine.search_ann(q, 5, filter={"group": 2}), [])
        self.assertEqual(engine.search_ann(q, 5, filter={"missing": 1}), [])

    def test_incremental_insert_matches_fresh_build(self):
        X, Q = clustered(n=360, dim=8, nq=12, seed=4, n_centers=6, noise=0.12)
        rng = np.random.default_rng(9)
        big = (rng.normal(size=(24, 8)) * 3.0).astype(np.float32)
        X = np.concatenate([X, big])
        for metric in ("cosine", "dot", "euclidean"):
            with self.subTest(metric=metric):
                inc = VectorForge(8, metric, seed=3)
                inc.add_batch((f"v{i}", X[i]) for i in range(250))
                inc.build_index("lsh", n_tables=6, hash_bits=6, probe=1, seed=5)
                self.assertIsInstance(inc.index, LshIndex)
                for i in range(250, 262):
                    inc.add(f"v{i}", X[i])
                inc.add_batch((f"v{i}", X[i]) for i in range(262, 300))
                inc.add_batch((f"v{i}", X[i]) for i in range(300, len(X)))
                fresh = VectorForge(8, metric, seed=3)
                fresh.add_batch((f"v{i}", X[i]) for i in range(len(X)))
                fresh.build_index("lsh", n_tables=6, hash_bits=6, probe=1, seed=5)
                np.testing.assert_array_equal(inc.index.codes, fresh.index.codes)
                np.testing.assert_array_equal(inc.index.hyperplanes, fresh.index.hyperplanes)
                self.assertEqual(inc.info(), fresh.info())
                self.assertEqual(inc.index.bucket_count(), fresh.index.bucket_count())
                for q in Q:
                    self.assertEqual(inc.search_ann(q, 8), fresh.search_ann(q, 8))
                    self.assertEqual(
                        inc.search_ann(q, 8, probe=0), fresh.search_ann(q, 8, probe=0)
                    )
                index = inc.index
                for bad in (-1, len(inc.store)):
                    with self.assertRaises(ValueError):
                        index.insert_row(bad)
                with self.assertRaises(ValueError):
                    index.insert_row(1)  # out of order (already fully encoded)
                # direct store append + default insert_row() hashes the last row
                inc.store.add("direct", np.ones(8, dtype=np.float32))
                inc.index.insert_row()
                self.assertEqual(len(inc.index.codes), len(inc.store))
                self.assertEqual(
                    inc.search_ann(np.ones(8, dtype=np.float32), 500, probe=100),
                    inc.search_exact(np.ones(8, dtype=np.float32), 500),
                )
                self.assertIn(
                    "direct",
                    [rid for rid, _ in inc.search_ann(np.ones(8, dtype=np.float32), 500, probe=100)],
                )

    def test_ties_and_determinism(self):
        X = np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (30, 1))
        runs = []
        for _ in range(2):
            engine = VectorForge(4, "cosine", seed=1)
            engine.add_batch((f"v{i}", X[i]) for i in range(len(X)))
            engine.build_index("lsh", n_tables=4, hash_bits=5, probe=1, seed=2)
            runs.append(
                (
                    engine.search_ann(X[0], 8),
                    engine.index.codes.copy(),
                    engine.index.hyperplanes.copy(),
                    engine.info(),
                )
            )
        self.assertEqual(runs[0][0], runs[1][0])
        np.testing.assert_array_equal(runs[0][1], runs[1][1])
        np.testing.assert_array_equal(runs[0][2], runs[1][2])
        self.assertEqual(runs[0][3], runs[1][3])
        res = runs[0][0]
        probe_engine = VectorForge(4, "cosine", seed=1)
        probe_engine.add_batch((f"v{i}", X[i]) for i in range(len(X)))
        probe_engine.build_index("lsh", n_tables=4, hash_bits=5, probe=1, seed=2)
        self.assertEqual(res, probe_engine.search_exact(X[0], 8))
        self.assertEqual(len({rid for rid, _ in res}), 8)
        self.assertTrue(all(score == 1.0 for _, score in res))

        rng = np.random.default_rng(5)
        data = rng.normal(size=(60, 4)).astype(np.float32)
        engine = VectorForge(4, "cosine", seed=3)
        engine.add_batch((f"v{i}", data[i]) for i in range(len(data)))
        a = LshIndex(engine.store, n_tables=3, hash_bits=6, probe=1, seed=11).build()
        b = LshIndex(engine.store, n_tables=3, hash_bits=6, probe=1, seed=11).build()
        c = LshIndex(engine.store, n_tables=3, hash_bits=6, probe=1, seed=12).build()
        np.testing.assert_array_equal(a.codes, b.codes)
        np.testing.assert_array_equal(a.hyperplanes, b.hyperplanes)
        self.assertEqual(a.meta(), b.meta())
        self.assertFalse(np.array_equal(a.hyperplanes, c.hyperplanes))
        self.assertFalse(np.array_equal(a.codes, c.codes))


class TestLshPersistence(unittest.TestCase):
    def _engine(self, metric="cosine", n=120, delete=True):
        X, Q = clustered(n=n, dim=8, nq=10, seed=5, n_centers=6, noise=0.12)
        engine = VectorForge(8, metric, seed=3)
        engine.add_batch(
            (f"v{i}", X[i], {"group": i % 4, "index": i}) for i in range(len(X))
        )
        engine.build_index("lsh", n_tables=6, hash_bits=7, probe=1, seed=4)
        if delete:
            for i in (0, 7, 15):
                engine.delete(f"v{i}")
        return engine, X, Q

    def test_round_trip_all_metrics(self):
        for metric in ("cosine", "dot", "euclidean"):
            with self.subTest(metric=metric), tempfile.TemporaryDirectory() as tmp:
                engine, X, Q = self._engine(metric)
                path = os.path.join(tmp, "db.vf")
                engine.save(path)
                header = read_header(path)
                self.assertEqual(header["version"], 4)
                self.assertIsInstance(header["lsh"], dict)
                self.assertIsNone(header["sq"])
                loaded = VectorForge.load(path)
                self.assertEqual(loaded.index_type, "lsh")
                self.assertIsInstance(loaded.index, LshIndex)
                self.assertEqual(loaded.info(), engine.info())
                self.assertEqual(
                    (loaded.lsh_n_tables, loaded.lsh_hash_bits, loaded.lsh_probe, loaded.seed),
                    (6, 7, 1, 4),
                )
                np.testing.assert_array_equal(
                    loaded.index.hyperplanes, engine.index.hyperplanes
                )
                np.testing.assert_array_equal(loaded.index.codes, engine.index.codes)
                for q in Q:
                    self.assertEqual(loaded.search_ann(q, 6), engine.search_ann(q, 6))
                    self.assertEqual(
                        loaded.search_ann(q, 6, probe=2), engine.search_ann(q, 6, probe=2)
                    )
                    self.assertEqual(
                        loaded.search_ann(q, 6, filter={"group": 1}),
                        engine.search_ann(q, 6, filter={"group": 1}),
                    )
                new_vec = np.full(8, 37.0, dtype=np.float32)
                loaded.add("new", new_vec, {"group": 2, "tag": "new"})
                self.assertEqual(loaded.search_ann(new_vec, 1, probe=100)[0][0], "new")
                loaded.save(path)
                again = VectorForge.load(path)
                self.assertEqual(again.index_type, "lsh")
                self.assertEqual(again.info(), loaded.info())
                self.assertEqual(len(again.index.codes), len(again.store))
                self.assertEqual(again.metadata_of("new"), {"group": 2, "tag": "new"})
                for q in Q[:5]:
                    self.assertEqual(again.search_ann(q, 6), loaded.search_ann(q, 6))
                # rebuild replaces LSH with another index type and clears the header key
                again.build_index("hnsw", M=4, ef_construction=20, ef_search=10)
                again.save(path)
                header = read_header(path)
                self.assertIsNone(header["lsh"])
                self.assertIsInstance(header["hnsw"], dict)
                self.assertEqual(VectorForge.load(path).index_type, "hnsw")

    def test_empty_lsh_round_trip_and_incremental(self):
        engine = VectorForge(8, "cosine", seed=2)
        engine.build_index("lsh", n_tables=3, hash_bits=5, probe=1, seed=2)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "db.vf")
            engine.save(path)
            loaded = VectorForge.load(path)
            self.assertEqual(loaded.index_type, "lsh")
            self.assertEqual(loaded.info(), engine.info())
            self.assertEqual(loaded.index.codes.shape, (0, 3))
            self.assertEqual(loaded.search_ann(np.ones(8), 3), [])
            self.assertEqual(loaded.index.bucket_count(), 0)
            X, _ = clustered(n=25, dim=8, nq=0)
            for i in range(10):
                loaded.add(f"v{i}", X[i])
            loaded.add_batch((f"v{i}", X[i]) for i in range(10, 25))
            self.assertEqual(len(loaded.index.codes), 25)
            res = loaded.search_ann(X[3], 5, probe=100)
            self.assertEqual(res, loaded.search_exact(X[3], 5))
            loaded.save(path)
            again = VectorForge.load(path)
            self.assertEqual(again.info(), loaded.info())
            self.assertEqual(again.search_ann(X[3], 5), loaded.search_ann(X[3], 5))

    def test_backward_compatible_v4_and_old_versions(self):
        engine, X, Q = self._engine("cosine", delete=False)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "db.vf")
            engine.save(path)

            # version 4 file written before LSH/SQ: no "lsh"/"sq" keys -> no index
            rewrite_header(path, lambda h: (h.pop("lsh"), h.pop("sq")))
            loaded = VectorForge.load(path)
            self.assertIsNone(loaded.index_type)
            self.assertIsNone(loaded.index)
            self.assertEqual(loaded.search(q := Q[0], 5), engine.search_exact(q, 5))
            self.assertNotIn("index_type", loaded.info())

            # version 3 ignores the stray "lsh" key and the state trailing the vectors
            engine.save(path)

            def downgrade(header):
                header["version"] = 3
                header.pop("metadata")
                header.pop("alive")

            rewrite_header(path, downgrade)
            old = VectorForge.load(path)
            self.assertIsNone(old.index_type)
            self.assertEqual(old.info()["count"], len(engine))
            self.assertEqual(old.active_count, len(engine))
            self.assertEqual(old.search_exact(Q[0], 5), engine.search_exact(Q[0], 5))

    def test_corrupt_lsh_metadata_and_state(self):
        engine, X, Q = self._engine("cosine")
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "db.vf")
            engine.save(path)
            with open(path, "rb") as f:
                good = f.read()
            for cut in (1, 8, 40, 100):
                with open(path, "wb") as f:
                    f.write(good[:-cut])
                with self.subTest(cut=cut):
                    with self.assertRaises((ValueError, OSError)):
                        VectorForge.load(path)
            cases = [
                ("lsh not dict", lambda h: h.__setitem__("lsh", "nope")),
                ("lsh list", lambda h: h.__setitem__("lsh", [])),
                ("missing n_tables", lambda h: h["lsh"].pop("n_tables")),
                ("missing hash_bits", lambda h: h["lsh"].pop("hash_bits")),
                ("missing probe", lambda h: h["lsh"].pop("probe")),
                ("missing seed", lambda h: h["lsh"].pop("seed")),
                ("zero n_tables", lambda h: h["lsh"].__setitem__("n_tables", 0)),
                ("zero hash_bits", lambda h: h["lsh"].__setitem__("hash_bits", 0)),
                ("huge hash_bits", lambda h: h["lsh"].__setitem__("hash_bits", 65)),
                ("negative probe", lambda h: h["lsh"].__setitem__("probe", -1)),
                ("bool seed", lambda h: h["lsh"].__setitem__("seed", True)),
                ("bool n_tables", lambda h: h["lsh"].__setitem__("n_tables", True)),
                ("string hash_bits", lambda h: h["lsh"].__setitem__("hash_bits", "8")),
                ("stored mismatch", lambda h: h["lsh"].__setitem__("stored", 999)),
                ("stored bool", lambda h: h["lsh"].__setitem__("stored", True)),
                ("buckets mismatch", lambda h: h["lsh"].__setitem__("buckets", 999)),
                ("multiple indexes", lambda h: h.__setitem__("sq", {"bits": 8})),
            ]
            for name, mutate in cases:
                engine.save(path)
                rewrite_header(path, mutate)
                with self.subTest(name=name):
                    with self.assertRaises(ValueError):
                        VectorForge.load(path)

            # non-finite hyperplanes in the binary state
            engine.save(path)
            with open(path, "rb") as f:
                data = bytearray(f.read())
            start = state_offset(data)
            data[start : start + 8] = struct.pack("<d", float("nan"))
            with open(path, "wb") as f:
                f.write(data)
            with self.assertRaises(ValueError):
                VectorForge.load(path)

            # signature with bits above hash_bits (=7) set
            engine.save(path)
            with open(path, "rb") as f:
                data = bytearray(f.read())
            start = state_offset(data)
            hp_bytes = (
                engine.index.n_tables
                * engine.index.hash_bits
                * engine.index._hp_dim
                * 8
            )
            data[start + hp_bytes : start + hp_bytes + 8] = struct.pack("<Q", 1 << 8)
            with open(path, "wb") as f:
                f.write(data)
            with self.assertRaises(ValueError):
                VectorForge.load(path)


if __name__ == "__main__":
    unittest.main()
