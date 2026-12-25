"""Semantic document search demo: pretrained sentence embeddings + VectorForge HNSW.

The core library is untouched: this example only turns text into vectors with a
small pretrained sentence-transformers model, stores them in a cosine HNSW
index, and searches that index. Embeddings are normalized before insertion.

Optional demo dependency (not needed by the core library or its tests):
    python3 -m pip install -r requirements-demo.txt

The first run downloads sentence-transformers/all-MiniLM-L6-v2 (~91 MB of model
weights, ~174 MB with tokenizer and cache overhead) from Hugging Face into
~/.cache/huggingface/hub. Later runs reuse that cache and need no network.

Usage:
    python3 examples/semantic_search.py
    python3 examples/semantic_search.py --query "Why is the night sky dark?" --k 3
    python3 examples/semantic_search.py --query "What makes bread rise?" --k 5 --exact
"""

from __future__ import annotations

import argparse
import os
import sys

# Allow running from the repository root without installing the package.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np

from examples.semantic_corpus import DOCUMENTS, QUERIES
from vectorforge import VectorForge

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def load_encoder(model_name: str = DEFAULT_MODEL, local_files_only: bool = False):
    """Load a pretrained SentenceTransformer; return ``texts -> (n, dim) float32``.

    The import is lazy so the rest of the module (and its tests) work without
    sentence-transformers installed. ``local_files_only=True`` uses only the
    Hugging Face cache and never touches the network.
    """
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:  # optional demo dependency
        raise RuntimeError(
            "sentence-transformers is not installed; run "
            "`python3 -m pip install -r requirements-demo.txt`"
        ) from exc

    model = SentenceTransformer(model_name, device="cpu", local_files_only=local_files_only)

    def encode(texts):
        vectors = model.encode(
            list(texts), normalize_embeddings=True, show_progress_bar=False
        )
        return np.asarray(vectors, dtype=np.float32)

    return encode


def _embed_rows(embed, texts: list[str]) -> np.ndarray:
    """Call an embedder and check it returned one vector per input text."""
    vectors = np.asarray(embed(list(texts)), dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[0] != len(texts):
        raise ValueError(
            f"embedder must return one vector per text: expected {len(texts)} rows, "
            f"got shape {vectors.shape}"
        )
    return vectors


def build_engine(embed, documents: list[tuple[str, str]] | None = None) -> VectorForge:
    """Embed the corpus and build the cosine HNSW index."""
    documents = DOCUMENTS if documents is None else documents
    ids = [doc_id for doc_id, _ in documents]
    vectors = _embed_rows(embed, [text for _, text in documents])
    engine = VectorForge(vectors.shape[1], "cosine")
    engine.add_batch(zip(ids, vectors))
    engine.build_index(index_type="hnsw")
    return engine


def embed_query(embed, query: str) -> np.ndarray:
    return _embed_rows(embed, [query])[0]


def main(argv: list[str] | None = None, embed=None, model_name: str = DEFAULT_MODEL) -> int:
    """Run the demo. ``embed`` can be injected by tests to avoid a model download."""
    parser = argparse.ArgumentParser(description="Semantic document search with VectorForge HNSW")
    parser.add_argument("--query", default=None, help="query text (default: the built-in example queries)")
    parser.add_argument("--k", type=int, default=5, help="number of results to return (default: 5)")
    parser.add_argument(
        "--exact",
        action="store_true",
        help="return exact brute-force results instead of HNSW approximate results",
    )
    args = parser.parse_args(argv)

    if embed is None:
        try:
            embed = load_encoder(model_name)
        except Exception as exc:  # missing package, offline with no cache, bad model name
            print(f"error: could not load embedding model {model_name!r}: {exc}", file=sys.stderr)
            print(
                "hint: install with `python3 -m pip install -r requirements-demo.txt`; the first "
                "run needs network access to Hugging Face or a model already in the cache.",
                file=sys.stderr,
            )
            return 1
        model_label = f"model={model_name}"
    else:
        model_label = "model=injected"

    engine = build_engine(embed)
    mode = "exact" if args.exact else "hnsw"
    print(
        f"Indexed {len(engine)} documents | dim={engine.dim} | metric={engine.metric} | "
        f"index=HNSW | search={mode} | {model_label}\n"
    )

    texts = dict(DOCUMENTS)
    queries = [args.query] if args.query is not None else QUERIES
    for query in queries:
        q_vec = embed_query(embed, query)
        if args.exact:
            results = engine.search_exact(q_vec, args.k)
        else:
            results = engine.search_ann(q_vec, args.k)
            exact_ids = {doc_id for doc_id, _ in engine.search_exact(q_vec, args.k)}

        print(f"Query: {query!r}")
        for rank, (doc_id, score) in enumerate(results, 1):
            print(f"  {rank}. {doc_id:18s} score={score:.4f}  {texts[doc_id]}")
        if not args.exact:
            hits = sum(1 for doc_id, _ in results if doc_id in exact_ids)
            print(f"  HNSW vs exact: {hits}/{len(results)} returned ids match")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
