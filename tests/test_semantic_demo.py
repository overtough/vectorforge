"""Tests for the semantic-search example.

The demo pipeline is exercised offline with an injected toy embedder, so no
model, network or sentence-transformers install is needed. A real-model
retrieval test runs only when the pretrained model is already in the local
Hugging Face cache; otherwise it is skipped (making the model available is the
demo's own documented first-run download).
"""

import contextlib
import io
import os
import re
import sys
import unittest
from unittest import mock

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np

from examples import semantic_search
from examples.semantic_corpus import DOCUMENTS, QUERIES

# Demo queries with the document each should retrieve. The model-free tests
# only prove plumbing; these expectations are checked against the real model in
# test_cached_pretrained_model_semantics_when_cached.
EXPECTED_TOPICS = [
    ("What makes bread rise?", "bread"),
    ("Why is the night sky dark?", "night_sky"),
    ("How can a computer tell that two pictures mean the same thing?", "embeddings"),
    ("How did people find islands before maps and compasses existed?", "wayfinding"),
]


def fake_embed(texts):
    """One-hot 5-d stand-in: four obvious keyword topics plus a fallback axis.

    Deterministic and instant; it only proves the corpus -> index -> CLI path,
    not retrieval quality.
    """
    axes = [
        ("bread", "rise", "yeast", "bubbling", "loaf"),
        ("sky", "night", "dark", "universe", "heavens"),
        ("computer", "pictures", "photograph", "embedding"),
        ("islands", "compasses", "seabirds", "swells"),
    ]
    rows = []
    for text in texts:
        words = set(re.findall(r"[a-z]+", text.lower()))
        axis = next((i for i, keys in enumerate(axes) if words & set(keys)), 4)
        row = np.zeros(5, dtype=np.float32)
        row[axis] = 1.0
        rows.append(row)
    return np.asarray(rows)


def run_main(argv, **kwargs):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = semantic_search.main(argv, **kwargs)
    return code, out.getvalue(), err.getvalue()


def top_line(output):
    return next(line.strip() for line in output.splitlines() if line.strip().startswith("1."))


class SemanticDemoTest(unittest.TestCase):
    def test_corpus_shape_and_expected_queries(self):
        self.assertGreaterEqual(len(DOCUMENTS), 20)
        self.assertLessEqual(len(DOCUMENTS), 30)
        ids = [doc_id for doc_id, _ in DOCUMENTS]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(len({text for _, text in DOCUMENTS}), len(DOCUMENTS))
        self.assertTrue(all(doc_id and text.strip() for doc_id, text in DOCUMENTS))
        self.assertEqual([query for query, _ in EXPECTED_TOPICS], QUERIES)
        self.assertTrue({doc_id for _, doc_id in EXPECTED_TOPICS} <= set(ids))

    def test_hnsw_cli_with_injected_embeddings(self):
        code, out, err = run_main(
            ["--query", "What makes bread rise?", "--k", "3"], embed=fake_embed
        )
        self.assertEqual(code, 0, err)
        self.assertEqual(err, "")
        self.assertIn("Indexed 26 documents", out)
        self.assertIn("dim=5", out)
        self.assertIn("index=HNSW", out)
        self.assertIn("search=hnsw", out)
        self.assertIn("model=injected", out)
        line = top_line(out)
        self.assertTrue(line.startswith("1. bread"), line)
        self.assertIn("score=1.0000", line)
        self.assertIn(dict(DOCUMENTS)["bread"], line)
        # Zero-score ties among the toy fallback docs may order differently in
        # HNSW and exact search; only check that the comparison line is printed.
        self.assertRegex(out, r"HNSW vs exact: \d+/3 returned ids match")

    def test_exact_mode_returns_brute_force_results(self):
        code, out, err = run_main(
            ["--query", "Why is the night sky dark?", "--k", "2", "--exact"],
            embed=fake_embed,
        )
        self.assertEqual(code, 0, err)
        self.assertIn("search=exact", out)
        self.assertTrue(top_line(out).startswith("1. night_sky"))
        self.assertNotIn("HNSW vs exact", out)

    def test_builtin_queries_all_run(self):
        code, out, err = run_main([], embed=fake_embed)
        self.assertEqual(code, 0, err)
        blocks = out.split("Query: ")[1:]
        self.assertEqual(len(blocks), len(QUERIES))
        for (query, expected_id), block in zip(EXPECTED_TOPICS, blocks):
            self.assertTrue(block.startswith(repr(query)))
            self.assertTrue(top_line(block).startswith(f"1. {expected_id}"), block)

    def test_model_load_failure_is_reported_cleanly(self):
        with mock.patch.object(
            semantic_search, "load_encoder", side_effect=RuntimeError("no network")
        ):
            code, out, err = run_main(["--query", "anything"])
        self.assertEqual(code, 1)
        self.assertEqual(out, "")
        self.assertIn("could not load embedding model", err)
        self.assertIn("no network", err)
        self.assertIn("requirements-demo.txt", err)

    def test_cached_pretrained_model_semantics_when_cached(self):
        try:
            embed = semantic_search.load_encoder(
                semantic_search.DEFAULT_MODEL, local_files_only=True
            )
        except Exception as exc:
            self.skipTest(
                f"{semantic_search.DEFAULT_MODEL} is not cached locally: {exc}"
            )
        engine = semantic_search.build_engine(embed)
        self.assertEqual(engine.dim, 384)
        self.assertEqual(engine.index_type, "hnsw")
        self.assertEqual(engine.metric, "cosine")
        for query, expected_id in EXPECTED_TOPICS:
            q_vec = semantic_search.embed_query(embed, query)
            ann = engine.search_ann(q_vec, 5)
            exact = engine.search_exact(q_vec, 5)
            self.assertEqual(ann[0][0], expected_id, query)
            self.assertEqual(exact[0][0], expected_id, query)
            self.assertGreater(ann[0][1], 0.0)
            overlap = len({i for i, _ in ann} & {i for i, _ in exact})
            self.assertGreaterEqual(overlap, 4, f"HNSW recall too low for {query!r}")


if __name__ == "__main__":
    unittest.main()
