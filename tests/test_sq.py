import json
import os
import struct
import tempfile
import unittest

import numpy as np

from vectorforge import ScalarQuantizer, SqIndex, VectorForge, VectorStore
from vectorforge.brute import score_vectors, select_top_k
from vectorforge.metrics import HIGHER_IS_BETTER, metric_score

MAGIC = b"VFORGE1\n"


def clustered(n=400, dim=8, nq=30, seed=3, n_centers=6, noise=0.15):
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


class TestScalarQuantizer(unittest.TestCase):
    def test_param_validation_and_errors(self):
        for kwargs in (
            {"dim": 0},
            {"dim": -1},
            {"dim": True},
            {"dim": 1.5},
            {"dim": "3"},
            {"dim": 4, "bits": 0},
            {"dim": 4, "bits": 3},
            {"dim": 4, "bits": 9},
            {"dim": 4, "bits": 16},
            {"dim": 4, "bits": True},
            {"dim": 4, "bits": 8.0},
            {"dim": 4, "bits": "8"},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    ScalarQuantizer(**kwargs)
        q4 = ScalarQuantizer(3, bits=4)
        q8 = ScalarQuantizer(4, bits=np.int64(8))
        self.assertEqual((q4.bits, q4.levels, q4.packed_width), (4, 16, 2))
        self.assertEqual((q8.bits, q8.levels, q8.packed_width), (8, 256, 4))
        with self.assertRaises(RuntimeError):
            q4.encode(np.zeros((2, 3), dtype=np.float32))
        with self.assertRaises(RuntimeError):
            q4.reconstruct(np.zeros((2, 3), dtype=np.uint8))
        with self.assertRaises(RuntimeError):
            q4.level_values()

        rng = np.random.default_rng(1)
        X = rng.normal(size=(12, 3)).astype(np.float32)
        with self.assertRaises(ValueError):
            q4.fit(np.empty((0, 3), dtype=np.float32))
        with self.assertRaises(ValueError):
            q4.fit(rng.normal(size=(2, 4)).astype(np.float32))
        with self.assertRaises(ValueError):
            q4.fit(np.full((2, 3), np.nan, dtype=np.float32))
        with self.assertRaises(ValueError):
            q4.fit(rng.normal(size=3).astype(np.float32))

        q4.fit(X)
        codes = q4.encode(X)
        self.assertEqual(codes.shape, (12, 3))
        for bad in (
            np.zeros(3, dtype=np.float32),
            np.zeros((2, 4), dtype=np.float32),
            np.full((2, 3), np.nan, dtype=np.float32),
        ):
            with self.assertRaises(ValueError):
                q4.encode(bad)
        for bad_codes in (
            np.full((2, 3), 0.5),  # float codes
            np.zeros((2, 4), dtype=np.uint8),
            np.full((2, 3), -1, dtype=np.int16),
            np.full((2, 3), 16, dtype=np.uint8),
            np.zeros((2, 3), dtype=bool),
        ):
            with self.assertRaises(ValueError):
                q4.reconstruct(bad_codes)
            with self.assertRaises(ValueError):
                q4.pack_codes(bad_codes)
        for bad_packed in (
            np.zeros((2, 2), dtype=np.float32),
            np.zeros((2, 3), dtype=np.uint8),
            np.full((2, 2), 300, dtype=np.int16),
            np.full((2, 2), -1, dtype=np.int16),
        ):
            with self.assertRaises(ValueError):
                q4.unpack_codes(bad_packed)
        self.assertEqual(q4.encode(np.empty((0, 3), dtype=np.float32)).shape, (0, 3))
        self.assertEqual(q4.encode(np.empty((0, 3), dtype=np.float32)).dtype, np.uint8)
        self.assertEqual(q4.unpack_codes(np.empty((0, 2), dtype=np.uint8)).shape, (0, 3))

    def test_fit_encode_reconstruct_bounds_endpoints_and_degenerate_dim(self):
        rng = np.random.default_rng(7)
        dim = 5
        base = rng.normal(size=(200, dim)).astype(np.float32) * np.arange(1, dim + 1)
        base[:, 2] = 3.25  # constant dimension -> step 0, lo == value
        for bits in (4, 8):
            with self.subTest(bits=bits):
                quantizer = ScalarQuantizer(dim, bits=bits).fit(base)
                levels = 1 << bits
                codes = quantizer.encode(base)
                self.assertEqual(codes.shape, base.shape)
                self.assertEqual(codes.dtype, np.uint8)
                self.assertEqual(int(codes.min()), 0)
                self.assertEqual(int(codes.max()), levels - 1)
                recon = quantizer.reconstruct(codes)
                self.assertEqual(recon.shape, base.shape)
                self.assertTrue(np.all(np.isfinite(recon)))
                np.testing.assert_allclose(recon.min(axis=0), quantizer.lo, atol=1e-9)
                np.testing.assert_allclose(
                    recon.max(axis=0),
                    quantizer.lo + (levels - 1) * quantizer.step,
                    atol=1e-9,
                )
                # nearest-code error is at most half a step per coordinate
                err = np.abs(recon - base.astype(np.float64))
                self.assertTrue(
                    np.all(err <= quantizer.step[None, :] / 2.0 + 1e-9),
                    float(err.max()),
                )
                # constant dimension: no spread, exact reconstruction
                self.assertEqual(quantizer.step[2], 0.0)
                self.assertEqual(quantizer.lo[2], 3.25)
                self.assertTrue(np.allclose(recon[:, 2], 3.25, atol=1e-9))
                # per-coordinate error is <= step/2, so MSE is <= mean(step^2)/4
                mse = float(np.mean((recon - base.astype(np.float64)) ** 2))
                self.assertLessEqual(mse, float(np.mean(quantizer.step**2)) / 4.0 + 1e-9)
                variance = float(np.mean((base - base.mean(axis=0)) ** 2))
                self.assertLess(mse, 0.1 * variance)

                # training endpoints map to the extreme codes
                ends = np.vstack(
                    [quantizer.lo, quantizer.lo + (levels - 1) * quantizer.step]
                ).astype(np.float32)
                end_codes = quantizer.encode(ends)
                np.testing.assert_array_equal(end_codes[0], np.zeros(dim, np.uint8))
                expected_max = np.full(dim, levels - 1, np.uint8)
                expected_max[2] = 0  # constant dimension stays at code 0
                np.testing.assert_array_equal(end_codes[1], expected_max)
                # out-of-range inputs clip to the end codes and reconstruct in range
                low = np.full(dim, -50.0, dtype=np.float32)
                high = np.full(dim, 50.0, dtype=np.float32)
                low[2] = 3.25
                high[2] = 3.25
                out_codes = quantizer.encode(np.vstack([low, high]))
                np.testing.assert_array_equal(out_codes[0], np.zeros(dim, np.uint8))
                np.testing.assert_array_equal(out_codes[1], expected_max)
                out_recon = quantizer.reconstruct(out_codes)
                self.assertTrue(
                    np.all(out_recon >= quantizer.lo[None, :] - 1e-9)
                    and np.all(
                        out_recon
                        <= (quantizer.lo + (levels - 1) * quantizer.step)[None, :]
                        + 1e-9
                    )
                )

    def test_toy_values_and_packed_nibble_layout(self):
        X = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], dtype=np.float32)
        quantizer = ScalarQuantizer(3, bits=4).fit(X)
        np.testing.assert_allclose(quantizer.lo, [0.0, 0.0, 0.0])
        np.testing.assert_allclose(quantizer.step, [1.0 / 15.0] * 3, rtol=1e-12)
        codes = quantizer.encode(
            np.array([[0.5, 1.0 / 15.0, 14.0 / 15.0], [0.0, 1.0, -2.0]], dtype=np.float32)
        )
        # 0.5 scales to 7.5 -> floor(8.0) = 8 (round half up); 1/15 -> 1; 14/15 -> 14
        np.testing.assert_array_equal(codes[0], [8, 1, 14])
        np.testing.assert_array_equal(codes[1], [0, 15, 0])
        recon = quantizer.reconstruct(codes)
        self.assertAlmostEqual(recon[0, 0], 8.0 / 15.0, places=12)
        packed = quantizer.pack_codes(codes)
        self.assertEqual(packed.shape, (2, 2))
        self.assertEqual(packed.dtype, np.uint8)
        # nibble layout: low nibble = even dim, high nibble = odd dim; odd tail padded 0
        self.assertEqual(int(packed[0, 0]), 8 | (1 << 4))
        self.assertEqual(int(packed[0, 1]), 14)
        self.assertEqual(int(packed[1, 0]), 0 | (15 << 4))
        self.assertEqual(int(packed[1, 1]), 0)
        np.testing.assert_array_equal(quantizer.unpack_codes(packed), codes)
        self.assertEqual(quantizer.codebook_bytes(), 2 * 3 * 8)

        # 8-bit codes are stored unpacked and also round-trip
        q8 = ScalarQuantizer(3, bits=8).fit(X)
        c8 = q8.encode(X)
        p8 = q8.pack_codes(c8)
        np.testing.assert_array_equal(p8, c8)
        np.testing.assert_array_equal(q8.unpack_codes(p8), c8)
        self.assertEqual(c8.dtype, np.uint8)

    def test_pack_unpack_roundtrip_and_padding_validation(self):
        rng = np.random.default_rng(3)
        for bits in (4, 8):
            levels = 1 << bits
            for dim in (1, 2, 3, 4, 5, 8):
                with self.subTest(bits=bits, dim=dim):
                    q = ScalarQuantizer(dim, bits=bits)
                    codes = rng.integers(0, levels, size=(17, dim), dtype=np.uint8)
                    packed = q.pack_codes(codes)
                    self.assertEqual(packed.shape, (17, q.packed_width))
                    self.assertEqual(packed.nbytes, 17 * q.packed_width)
                    if bits == 4:
                        self.assertEqual(q.packed_width, (dim + 1) // 2)
                        self.assertEqual(q.packed_width * 2, dim + (dim % 2))
                    else:
                        self.assertEqual(q.packed_width, dim)
                    np.testing.assert_array_equal(q.unpack_codes(packed), codes)
                    if bits == 4 and dim % 2 == 1:
                        bad = packed.copy()
                        bad[0, -1] |= 0x10  # non-zero padding nibble on the tail byte
                        with self.assertRaises(ValueError):
                            q.unpack_codes(bad)
        # 4-bit storage is half the bytes of 8-bit for the same rows/dim
        q4, q8 = ScalarQuantizer(8, bits=4), ScalarQuantizer(8, bits=8)
        c4 = q4.pack_codes(np.zeros((10, 8), dtype=np.uint8))
        c8 = q8.pack_codes(np.zeros((10, 8), dtype=np.uint8))
        self.assertEqual(c4.nbytes * 2, c8.nbytes)

    def test_determinism(self):
        rng = np.random.default_rng(11)
        X = rng.normal(size=(50, 6)).astype(np.float32)
        a = ScalarQuantizer(6, bits=4).fit(X)
        b = ScalarQuantizer(6, bits=4).fit(X)
        np.testing.assert_array_equal(a.lo, b.lo)
        np.testing.assert_array_equal(a.step, b.step)
        np.testing.assert_array_equal(a.encode(X), b.encode(X))
        self.assertEqual(a.meta(), b.meta())
        self.assertEqual(a.meta(), {"dim": 6, "bits": 4, "levels": 16, "packed": True})


class TestSqIndex(unittest.TestCase):
    def test_param_validation_and_engine_index_types(self):
        store = VectorStore(8)
        for bad in (0, 3, 9, 16, True, 8.0, "8"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    SqIndex(store, bits=bad)
        engine = VectorForge(8, "cosine", seed=3)
        with self.assertRaises(ValueError):
            engine.build_index("bogus")
        for typ in ("hnsw", "ivf", "ivf_pq", "lsh"):
            with self.assertRaises(ValueError):
                engine.build_index(typ, bits=4)
        self.assertIsNone(engine.index)
        index = engine.build_index("sq")  # default bits 8
        self.assertIsInstance(index, SqIndex)
        self.assertEqual((index.bits, engine.sq_bits, engine.index_type), (8, 8, "sq"))
        again = engine.build_index("sq")  # keyword omitted keeps stored bits
        self.assertEqual(again.bits, 8)
        rebuilt = engine.build_index("sq", bits=4)
        self.assertEqual((rebuilt.bits, engine.sq_bits), (4, 4))
        kept = engine.build_index("sq")
        self.assertEqual(kept.bits, 4)
        self.assertEqual(engine.info()["index_type"], "sq")
        self.assertEqual(engine.info()["index"]["type"], "sq")
        self.assertIs(engine.index, kept)

        rng = np.random.default_rng(2)
        engine.add_batch((f"v{i}", rng.normal(size=8)) for i in range(20))
        engine.build_index("sq", bits=4)
        with self.assertRaises(ValueError):
            engine.search_ann(np.ones(8), 3, probe=1)
        with self.assertRaises(ValueError):
            engine.search_ann(np.ones(8), 3, nprobe=2)
        with self.assertRaises(ValueError):
            engine.search_ann(np.ones(8), 3, rerank_k=2)

    def test_empty_index_and_incremental_after_empty_build(self):
        engine = VectorForge(8, "cosine", seed=2)
        engine.build_index("sq", bits=4)
        self.assertEqual(engine.index_type, "sq")
        self.assertEqual(engine.index.codes.shape, (0, 4))
        self.assertEqual(engine.index.meta()["fitted"], False)
        self.assertEqual(engine.index.meta()["stored"], 0)
        self.assertEqual(engine.search_ann(np.ones(8, dtype=np.float32), 3), [])
        self.assertEqual(engine.search_exact(np.ones(8, dtype=np.float32), 3), [])
        X, _ = clustered(n=15, dim=8, nq=0)
        for i in range(15):
            engine.add(f"v{i}", X[i])
        self.assertEqual(len(engine), 15)
        self.assertEqual(len(engine.index.codes), 15)
        self.assertEqual(engine.index.codes.shape, (15, 4))
        self.assertEqual(engine.index.quantizer.unpack_codes(engine.index.codes).shape, (15, 8))
        self.assertTrue(engine.index.quantizer.fitted)
        res = engine.search_ann(X[5], 5)
        self.assertEqual(len(res), 5)
        self.assertEqual(len({rid for rid, _ in res}), 5)
        self.assertTrue(all(rid in {f"v{i}" for i in range(15)} for rid, _ in res))
        # batch add after an empty build works too
        engine2 = VectorForge(8, "cosine")
        engine2.build_index("sq", bits=8)
        engine2.add_batch((f"v{i}", X[i]) for i in range(10))
        self.assertEqual(len(engine2.index.codes), 10)
        self.assertEqual(len(engine2.search_ann(X[0], 3)), 3)

    def test_incremental_uses_existing_ranges_until_rebuild(self):
        engine = VectorForge(2, "dot", seed=2)
        engine.add_batch([("a", [0.0, 0.0]), ("b", [1.0, 1.0])])
        old = engine.build_index("sq", bits=4)
        lo_before = old.quantizer.lo.copy()
        step_before = old.quantizer.step.copy()
        engine.add("c", [5.0, -5.0])  # outside fitted ranges -> clips to end codes
        np.testing.assert_array_equal(old.quantizer.lo, lo_before)
        np.testing.assert_array_equal(old.quantizer.step, step_before)
        self.assertEqual(len(old.codes), 3)
        np.testing.assert_array_equal(
            old.quantizer.unpack_codes(old.codes[2:3])[0], [15, 0]
        )
        self.assertEqual(engine.search_ann([5.0, -5.0], 1)[0][0], "c")
        # rebuild retrains the affine ranges over the enlarged data
        rebuilt = engine.build_index("sq", bits=4)
        self.assertEqual(rebuilt.bits, 4)
        self.assertEqual(rebuilt.quantizer.lo.tolist(), [0.0, -5.0])
        np.testing.assert_allclose(rebuilt.quantizer.step, [5.0 / 15.0, 6.0 / 15.0])
        self.assertEqual(
            rebuilt.quantizer.unpack_codes(rebuilt.codes[0:1])[0].tolist(), [0, 13]
        )
        # direct insert-row validation and default last-row insertion
        with self.assertRaises(ValueError):
            rebuilt.insert_row(-1)
        with self.assertRaises(ValueError):
            rebuilt.insert_row(len(engine.store))
        with self.assertRaises(ValueError):
            rebuilt.insert_row(0)  # row already encoded / out of order
        engine.store.add("direct", [0.5, 0.5])
        rebuilt.insert_row()
        self.assertEqual(len(rebuilt.codes), len(engine.store))
        res = engine.search_ann([0.5, 0.5], 10)
        self.assertEqual(len(res), 4)
        self.assertIn("direct", [rid for rid, _ in res])

    def test_adc_scores_match_reconstructed_vectors_all_metrics(self):
        X, Q = clustered(n=150, dim=8, nq=8, seed=5, n_centers=6, noise=0.2)
        X = np.vstack([X, np.zeros((1, 8), dtype=np.float32), X[:2]])
        sample_queries = Q[:3]
        for metric in ("cosine", "dot", "euclidean"):
            for bits in (8, 4):
                with self.subTest(metric=metric, bits=bits):
                    engine = VectorForge(8, metric, seed=3)
                    engine.add_batch((f"v{i}", X[i]) for i in range(len(X)))
                    index = engine.build_index("sq", bits=bits)
                    width = 4 if bits == 4 else 8
                    self.assertEqual(index.codes.shape, (len(X), width))
                    self.assertEqual(index.codes.dtype, np.uint8)
                    unpacked = index.quantizer.unpack_codes(index.codes)
                    recon_all = index.quantizer.reconstruct(unpacked)
                    self.assertEqual(recon_all.shape, X.shape)
                    self.assertEqual(index._norm2.shape, (len(X),))
                    np.testing.assert_allclose(
                        index._norm2,
                        np.einsum("ij,ij->i", recon_all, recon_all),
                        rtol=1e-12,
                    )
                    raw_zero = ~np.any(X != 0, axis=1)
                    for q in Q:
                        res = engine.search_ann(q, 12)
                        self.assertEqual(len(res), 12)
                        self.assertEqual(len({rid for rid, _ in res}), 12)
                        scores = [s for _, s in res]
                        ordered = sorted(scores, reverse=(metric != "euclidean"))
                        for got, want in zip(scores, ordered):
                            self.assertAlmostEqual(got, want, places=9)
                        for rid, score in res:
                            row = engine.store.row_of(rid)
                            expected = metric_score(metric, q, recon_all[row])
                            if metric == "cosine" and raw_zero[row]:
                                expected = 0.0
                            self.assertAlmostEqual(score, expected, places=5)
                            if metric == "cosine":
                                self.assertGreaterEqual(score, -1.0)
                                self.assertLessEqual(score, 1.0)
                        # full ADC ranking equals brute scoring of decoded vectors
                        brute_scores = score_vectors(recon_all, q, metric)
                        if metric == "cosine":
                            brute_scores[raw_zero] = 0.0
                        chosen = select_top_k(
                            brute_scores, 12, HIGHER_IS_BETTER[metric]
                        )
                        want_ids = [engine.store.id_at(int(i)) for i in chosen]
                        self.assertEqual([rid for rid, _ in res], want_ids)
                        np.testing.assert_allclose(
                            [s for _, s in res], brute_scores[chosen], rtol=1e-9, atol=1e-9
                        )

    def test_recall_sanity_all_metrics(self):
        X, Q = clustered(n=400, dim=8, nq=30, seed=3, n_centers=6, noise=0.15)
        for metric in ("cosine", "dot", "euclidean"):
            with self.subTest(metric=metric):
                recalls = {}
                for bits in (8, 4):
                    engine = VectorForge(8, metric, seed=3)
                    engine.add_batch((f"v{i}", X[i]) for i in range(len(X)))
                    engine.build_index("sq", bits=bits)
                    ann = [engine.search_ann(q, 10) for q in Q]
                    exact = [engine.search_exact(q, 10) for q in Q]
                    for res in ann:
                        self.assertEqual(len(res), 10)
                        self.assertEqual(len({rid for rid, _ in res}), 10)
                    recalls[bits] = recall_at_k(ann, exact, 10)
                self.assertGreaterEqual(recalls[8], 0.9, recalls)
                self.assertGreaterEqual(recalls[4], 0.5, recalls)
                self.assertGreater(recalls[8], recalls[4] + 0.15, recalls)

    def test_cosine_zero_conventions(self):
        X = np.array(
            [
                [0.0, 0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [-1.0, 0.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        )
        zero = [0.0, 0.0, 0.0, 0.0]
        for bits in (4, 8):
            with self.subTest(bits=bits):
                engine = VectorForge(4, "cosine", seed=2)
                engine.add_batch((f"v{i}", X[i]) for i in range(len(X)))
                index = engine.build_index("sq", bits=bits)
                for k in (1, 3, 5, 10):
                    res = engine.search_ann(zero, k)
                    self.assertEqual(res, engine.search_exact(zero, k))
                    self.assertEqual([s for _, s in res], [0.0] * len(res))
                    self.assertEqual(len(res), min(k, 5))
                res = engine.search_ann([1.0, 0.0, 0.0, 0.0], 5)
                self.assertEqual(len(res), 5)
                by_id = dict(res)
                self.assertEqual(by_id["v0"], 0.0)
                for rid, score in res:
                    row = engine.store.row_of(rid)
                    self.assertGreaterEqual(score, -1.0)
                    self.assertLessEqual(score, 1.0)
                    if not np.any(X[row]):
                        self.assertEqual(score, 0.0)
                        continue
                    xhat = index.quantizer.reconstruct(
                        index.quantizer.unpack_codes(index.codes[row : row + 1])
                    )[0]
                    self.assertAlmostEqual(
                        score, metric_score("cosine", [1.0, 0.0, 0.0, 0.0], xhat), places=5
                    )
                # duplicate/orthogonal nonzero rows keep their exact quantized scores
                self.assertAlmostEqual(by_id["v1"], by_id["v2"], places=12)
                self.assertGreater(by_id["v1"], 0.9)
                self.assertLess(by_id["v4"], -0.9)

    def test_zero_query_other_metrics_scores(self):
        rng = np.random.default_rng(8)
        X = rng.normal(size=(25, 4)).astype(np.float32)
        zero = [0.0, 0.0, 0.0, 0.0]
        for metric in ("dot", "euclidean"):
            for bits in (4, 8):
                with self.subTest(metric=metric, bits=bits):
                    engine = VectorForge(4, metric, seed=2)
                    engine.add_batch((f"v{i}", X[i]) for i in range(len(X)))
                    index = engine.build_index("sq", bits=bits)
                    res = engine.search_ann(zero, 6)
                    if metric == "dot":
                        self.assertEqual(res, engine.search_exact(zero, 6))
                    self.assertEqual(len(res), 6)
                    for rid, score in res:
                        row = engine.store.row_of(rid)
                        xhat = index.quantizer.reconstruct(
                            index.quantizer.unpack_codes(index.codes[row : row + 1])
                        )[0]
                        self.assertAlmostEqual(
                            score, metric_score(metric, zero, xhat), places=5
                        )

    def test_filter_deletion_k_edges_and_validation(self):
        X, Q = clustered(n=60, dim=8, nq=5, seed=7, n_centers=4, noise=0.1)
        engine = VectorForge(8, "cosine", seed=4)
        engine.add_batch(
            (f"v{i}", X[i], {"group": i % 4, "even": i % 2 == 0}) for i in range(len(X))
        )
        index = engine.build_index("sq", bits=4)
        deleted = set()
        for i in range(0, 60, 4):
            engine.delete(f"v{i}")
            deleted.add(i)
        for i in range(3, 60, 4):
            engine.delete(f"v{i}")
            deleted.add(i)
        self.assertEqual((len(engine), engine.active_count, engine.deleted_count), (60, 30, 30))
        q = Q[0]
        allowed_group1 = [f"v{i}" for i in range(60) if i % 4 == 1 and i not in deleted]
        res = engine.search_ann(q, 5, filter={"group": 1})
        self.assertEqual(len(res), 5)
        self.assertEqual(len({rid for rid, _ in res}), 5)
        self.assertTrue({rid for rid, _ in res} <= set(allowed_group1))
        everything = engine.search_ann(q, 100, filter={"group": 1})
        self.assertEqual({rid for rid, _ in everything}, set(allowed_group1))
        self.assertEqual(len(everything), len(allowed_group1))
        for rid, score in everything:
            row = engine.store.row_of(rid)
            xhat = index.quantizer.reconstruct(
                index.quantizer.unpack_codes(index.codes[row : row + 1])
            )[0]
            self.assertAlmostEqual(score, metric_score("cosine", q, xhat), places=5)
        # group 3 was deleted completely
        self.assertEqual(engine.search_ann(q, 5, filter={"group": 3}), [])
        self.assertEqual(engine.search_ann(q, 5, filter={"missing": True}), [])
        # deleted rows are never returned without a filter
        unfiltered = engine.search_ann(q, 100)
        self.assertEqual(len(unfiltered), engine.active_count)
        self.assertEqual(
            {rid for rid, _ in unfiltered},
            {f"v{i}" for i in range(60) if i % 4 in (1, 2)},
        )

        seen = []

        def sneaky(meta, rid):
            seen.append(rid)
            original_group = meta["group"]
            meta["group"] = 99
            meta["injected"] = True
            return original_group == 2

        hit = engine.search_ann(q, 10, filter=sneaky)
        self.assertEqual(len(hit), 10)
        self.assertTrue(all(engine.store.is_alive(rid) for rid in seen))
        for rid, _ in hit:
            self.assertEqual(engine.metadata_of(rid)["group"], int(rid[1:]) % 4)
            self.assertNotIn("injected", engine.metadata_of(rid))

        self.assertEqual(engine.search_ann(q, 0), [])
        big = engine.search_ann(q, 500)
        self.assertEqual(len(big), 30)
        self.assertEqual(
            {rid for rid, _ in big}, {f"v{i}" for i in range(60) if i % 4 in (1, 2)}
        )
        for bad in (-1, 1.5, True, "2"):
            with self.assertRaises(ValueError):
                engine.search_ann(q, bad)
        for bad_q in ([1, 2], [float("nan")] * 8, [[0.0] * 8]):
            with self.assertRaises(ValueError):
                engine.search_ann(bad_q, 2)
        for bad_filter in ([1], "group", {"x": float("nan")}):
            with self.assertRaises(ValueError):
                engine.search_ann(q, 2, filter=bad_filter)

    def test_determinism_memory_and_stats(self):
        X, Q = clustered(n=200, dim=8, nq=10, seed=5, n_centers=6, noise=0.2)
        runs = []
        for _ in range(2):
            engine = VectorForge(8, "cosine", seed=3)
            engine.add_batch((f"v{i}", X[i]) for i in range(len(X)))
            index = engine.build_index("sq", bits=4)
            runs.append(
                (
                    [engine.search_ann(q, 8) for q in Q],
                    index.codes.copy(),
                    index.quantizer.lo.copy(),
                    index.quantizer.step.copy(),
                    index.meta(),
                    engine.info(),
                )
            )
        self.assertEqual(runs[0][0], runs[1][0])
        for idx in (1, 2, 3):
            np.testing.assert_array_equal(runs[0][idx], runs[1][idx])
        self.assertEqual(runs[0][4], runs[1][4])
        self.assertEqual(runs[0][5], runs[1][5])

        for bits in (4, 8):
            with self.subTest(bits=bits):
                engine = VectorForge(8, "cosine", seed=3)
                engine.add_batch((f"v{i}", X[i]) for i in range(len(X)))
                index = engine.build_index("sq", bits=bits)
                width = 4 if bits == 4 else 8
                meta = index.meta()
                self.assertEqual(meta["type"], "sq")
                self.assertEqual(meta["bits"], bits)
                self.assertEqual(meta["levels"], 1 << bits)
                self.assertEqual(meta["packed"], bits == 4)
                self.assertEqual(meta["dim"], 8)
                self.assertEqual(meta["fitted"], True)
                self.assertEqual(meta["stored"], 200)
                self.assertEqual(meta["codes_shape"], [200, width])
                self.assertEqual(index.codes_bytes(), 200 * width)
                self.assertEqual(meta["codes_bytes"], index.codes_bytes())
                self.assertEqual(index.codebook_bytes(), 2 * 8 * 8)
                self.assertEqual(meta["codebook_bytes"], index.codebook_bytes())
                self.assertEqual(
                    index.memory_bytes(),
                    index.codebook_bytes()
                    + index.codes.nbytes
                    + index._norm2.nbytes
                    + index._zero_rows.nbytes,
                )
                self.assertEqual(meta["memory_bytes"], index.memory_bytes())
                self.assertEqual(engine.info()["index"]["type"], "sq")
                self.assertEqual(engine.info()["index_type"], "sq")
                raw_bytes = len(X) * 8 * 4
                self.assertLess(index.memory_bytes(), raw_bytes)
                before = index.memory_bytes()
                engine.add("extra", X[0])
                self.assertEqual(index.codes.shape[0], 201)
                self.assertGreater(index.memory_bytes(), before)
        four = VectorForge(8, "cosine")
        four.add_batch((f"v{i}", X[i]) for i in range(len(X)))
        four_bytes = four.build_index("sq", bits=4).codes_bytes()
        eight = VectorForge(8, "cosine")
        eight.add_batch((f"v{i}", X[i]) for i in range(len(X)))
        eight_bytes = eight.build_index("sq", bits=8).codes_bytes()
        self.assertEqual(four_bytes * 2, eight_bytes)


class TestSqPersistence(unittest.TestCase):
    def _engine(self, metric="cosine", bits=8, n=100, delete=True):
        X, Q = clustered(n=n, dim=8, nq=10, seed=6, n_centers=6, noise=0.15)
        engine = VectorForge(8, metric, seed=3)
        engine.add_batch(
            (f"v{i}", X[i], {"group": i % 4, "index": i}) for i in range(len(X))
        )
        engine.build_index("sq", bits=bits)
        if delete:
            for i in (0, 5, 17):
                engine.delete(f"v{i}")
        return engine, X, Q

    def test_round_trip_all_metrics_and_bits(self):
        for metric in ("cosine", "dot", "euclidean"):
            for bits in (8, 4):
                with self.subTest(metric=metric, bits=bits), tempfile.TemporaryDirectory() as tmp:
                    engine, X, Q = self._engine(metric, bits)
                    path = os.path.join(tmp, "db.vf")
                    engine.save(path)
                    header = read_header(path)
                    self.assertEqual(header["version"], 4)
                    self.assertIsInstance(header["sq"], dict)
                    self.assertIsNone(header["lsh"])
                    loaded = VectorForge.load(path)
                    self.assertEqual(loaded.index_type, "sq")
                    self.assertIsInstance(loaded.index, SqIndex)
                    self.assertEqual(loaded.sq_bits, bits)
                    self.assertEqual(loaded.info(), engine.info())
                    np.testing.assert_array_equal(loaded.index.codes, engine.index.codes)
                    np.testing.assert_array_equal(
                        loaded.index.quantizer.lo, engine.index.quantizer.lo
                    )
                    np.testing.assert_array_equal(
                        loaded.index.quantizer.step, engine.index.quantizer.step
                    )
                    np.testing.assert_array_equal(loaded.index._norm2, engine.index._norm2)
                    if metric == "cosine":
                        np.testing.assert_array_equal(
                            loaded.index._zero_rows, engine.index._zero_rows
                        )
                    else:
                        self.assertIsNone(loaded.index._zero_rows)
                    for q in Q:
                        self.assertEqual(loaded.search_ann(q, 6), engine.search_ann(q, 6))
                        self.assertEqual(
                            loaded.search_ann(q, 6, filter={"group": 1}),
                            engine.search_ann(q, 6, filter={"group": 1}),
                        )
                    new_vec = np.full(8, 50.0, dtype=np.float32)
                    loaded.add("new", new_vec, {"group": 2, "tag": "new"})
                    self.assertIn(
                        "new", [rid for rid, _ in loaded.search_ann(Q[0], 500)]
                    )
                    self.assertEqual(len(loaded.index.codes), len(loaded.store))
                    loaded.save(path)
                    again = VectorForge.load(path)
                    self.assertEqual(again.index_type, "sq")
                    self.assertEqual(again.info(), loaded.info())
                    self.assertEqual(len(again.index.codes), len(again.store))
                    self.assertEqual(again.metadata_of("new"), {"group": 2, "tag": "new"})
                    for q in Q[:4]:
                        self.assertEqual(again.search_ann(q, 6), loaded.search_ann(q, 6))
                    # rebuilding as another index type replaces the SQ state/key
                    again.build_index("hnsw", M=4, ef_construction=20, ef_search=10)
                    again.save(path)
                    header = read_header(path)
                    self.assertIsNone(header["sq"])
                    self.assertIsInstance(header["hnsw"], dict)
                    self.assertEqual(VectorForge.load(path).index_type, "hnsw")

    def test_empty_sq_round_trip_and_incremental(self):
        engine = VectorForge(8, "cosine", seed=2)
        engine.build_index("sq", bits=4)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "db.vf")
            engine.save(path)
            loaded = VectorForge.load(path)
            self.assertEqual(loaded.index_type, "sq")
            self.assertEqual(loaded.sq_bits, 4)
            self.assertEqual(loaded.info(), engine.info())
            self.assertEqual(loaded.index.codes.shape, (0, 4))
            self.assertFalse(loaded.index.quantizer.fitted)
            self.assertEqual(loaded.search_ann(np.ones(8), 3), [])
            X, _ = clustered(n=20, dim=8, nq=0)
            for i in range(10):
                loaded.add(f"v{i}", X[i])
            loaded.add_batch((f"v{i}", X[i]) for i in range(10, 20))
            self.assertEqual(len(loaded.index.codes), 20)
            self.assertTrue(loaded.index.quantizer.fitted)
            loaded.save(path)
            again = VectorForge.load(path)
            self.assertEqual(again.index_type, "sq")
            self.assertEqual(again.info(), loaded.info())
            self.assertEqual(again.search_ann(X[2], 5), loaded.search_ann(X[2], 5))

    def test_old_v4_and_version_gating(self):
        engine, X, Q = self._engine("cosine", bits=4, delete=False)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "db.vf")
            engine.save(path)
            rewrite_header(path, lambda h: (h.pop("sq"), h.pop("lsh")))
            loaded = VectorForge.load(path)
            self.assertIsNone(loaded.index_type)
            self.assertNotIn("index_type", loaded.info())
            self.assertEqual(loaded.search(Q[0], 5), engine.search_exact(Q[0], 5))
            engine.save(path)

            def downgrade(header):
                header["version"] = 3
                header.pop("metadata")
                header.pop("alive")

            rewrite_header(path, downgrade)
            old = VectorForge.load(path)
            self.assertIsNone(old.index_type)
            self.assertEqual(old.active_count, len(engine))
            self.assertEqual(old.search_exact(Q[0], 5), engine.search_exact(Q[0], 5))

    def test_corrupt_sq_metadata_and_state(self):
        engine, X, Q = self._engine("cosine", bits=8)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "db.vf")
            engine.save(path)
            with open(path, "rb") as f:
                good = f.read()
            for cut in (1, 4, 30, 200):
                with open(path, "wb") as f:
                    f.write(good[:-cut])
                with self.subTest(cut=cut):
                    with self.assertRaises((ValueError, OSError)):
                        VectorForge.load(path)
            cases = [
                ("sq not dict", lambda h: h.__setitem__("sq", "nope")),
                ("sq list", lambda h: h.__setitem__("sq", [])),
                ("missing bits", lambda h: h["sq"].pop("bits")),
                ("bits 3", lambda h: h["sq"].__setitem__("bits", 3)),
                ("bits bool", lambda h: h["sq"].__setitem__("bits", True)),
                ("bits string", lambda h: h["sq"].__setitem__("bits", "8")),
                ("missing fitted", lambda h: h["sq"].pop("fitted")),
                ("fitted int", lambda h: h["sq"].__setitem__("fitted", 1)),
                ("fitted false with rows", lambda h: h["sq"].__setitem__("fitted", False)),
                ("packed mismatch", lambda h: h["sq"].__setitem__("packed", True)),
                ("packed non-bool", lambda h: h["sq"].__setitem__("packed", 0)),
                ("levels mismatch", lambda h: h["sq"].__setitem__("levels", 16)),
                ("stored mismatch", lambda h: h["sq"].__setitem__("stored", 999)),
                ("stored bool", lambda h: h["sq"].__setitem__("stored", True)),
                ("codes_shape mismatch", lambda h: h["sq"].__setitem__("codes_shape", [1, 2])),
                ("multiple indexes", lambda h: h.__setitem__("lsh", {"n_tables": 2})),
            ]
            for name, mutate in cases:
                engine.save(path)
                rewrite_header(path, mutate)
                with self.subTest(name=name):
                    with self.assertRaises(ValueError):
                        VectorForge.load(path)

            # non-finite lo in the codebook
            engine.save(path)
            with open(path, "rb") as f:
                data = bytearray(f.read())
            start = state_offset(data)
            data[start : start + 8] = struct.pack("<d", float("inf"))
            with open(path, "wb") as f:
                f.write(data)
            with self.assertRaises(ValueError):
                VectorForge.load(path)

            # negative step in the codebook (after dim float64 lo values)
            engine.save(path)
            with open(path, "rb") as f:
                data = bytearray(f.read())
            start = state_offset(data)
            dim = 8
            data[start + dim * 8 : start + dim * 8 + 8] = struct.pack("<d", -1.0)
            with open(path, "wb") as f:
                f.write(data)
            with self.assertRaises(ValueError):
                VectorForge.load(path)

            # codebook truncated in the middle
            engine.save(path)
            with open(path, "rb") as f:
                data = f.read()
            with open(path, "wb") as f:
                f.write(data[: state_offset(data) + 8])
            with self.assertRaises(ValueError):
                VectorForge.load(path)

            # corrupt 4-bit nibble padding on an odd dimension
            odd = VectorForge(5, "cosine", seed=2)
            rng = np.random.default_rng(1)
            odd.add_batch((f"v{i}", rng.normal(size=5)) for i in range(10))
            odd.build_index("sq", bits=4)
            odd_path = os.path.join(tmp, "odd.vf")
            odd.save(odd_path)
            with open(odd_path, "rb") as f:
                data = bytearray(f.read())
            start = state_offset(data)
            dim = 5
            width = 3
            codes_start = start + 2 * dim * 8
            last_byte = codes_start + 10 * width - 1
            data[last_byte] = 0x10  # high nibble must be zero for the padded odd dim
            with open(odd_path, "wb") as f:
                f.write(data)
            with self.assertRaises(ValueError):
                VectorForge.load(odd_path)


if __name__ == "__main__":
    unittest.main()
