"""FR10 demo: small document retrieval application built on VectorForge.

Documents are embedded with a from-scratch TF-IDF vectorizer (pure Python),
indexed with HNSW, and queried with cosine similarity.  No external embedding
model or network access is required.

Usage:
    python examples/document_search.py
    python examples/document_search.py --query "bread baking with yeast" --k 3
"""

from __future__ import annotations

import argparse
import math
import os
import re
import sys

# Allow running from the repository root without installing the package.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from vectorforge import VectorForge

DOCUMENTS = [
    ("hnsw", "HNSW builds a hierarchical navigable small world graph for approximate nearest neighbour search."),
    ("pq", "Product quantization compresses high dimensional vectors into short codes to save memory."),
    ("ivf", "An inverted file index partitions vectors into clusters and searches only the closest clusters."),
    ("cosine", "Cosine similarity measures the angle between two vectors regardless of their magnitude."),
    ("euclidean", "Euclidean distance is the straight line distance between two points in vector space."),
    ("garden", "A blooming flower garden needs sunlight, water and fertile soil to grow beautiful roses."),
    ("cricket", "The cricket team scored a century in the final over to win the tournament."),
    ("sourdough", "Sourdough bread rises slowly through wild yeast fermentation and needs gentle folding."),
    ("lsh", "Locality sensitive hashing maps similar vectors to the same buckets using random projections."),
    ("graph", "Graph based approximate search trades a small amount of recall for large speedups at scale."),
    ("rocket", "Space missions require careful orbital mechanics calculations and reliable life support systems."),
    ("coffee", "Coffee brewing depends on water temperature, grind size and extraction time."),
    ("brute", "Brute force search compares the query against every stored vector to guarantee exact results."),
    ("kmeans", "K-means clustering groups vectors around centroids and is used to train inverted file indexes."),
    ("music", "The musician tuned her guitar before playing a folk song at the evening concert."),
    ("boat", "The fishing boat returned to the harbour before the storm arrived."),
]

QUERIES = [
    "approximate nearest neighbour graph search",
    "compress vectors to save memory",
    "bread baking with yeast",
    "distance between two vectors in space",
    "guitar song concert",
]

TOKEN_RE = re.compile(r"[a-z]+")
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "before", "between", "by", "for",
    "from", "in", "into", "is", "it", "of", "on", "or", "only", "the", "their",
    "to", "two", "with", "using", "needs", "same", "her",
}


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


def build_tfidf(texts: list[str]) -> tuple[np.ndarray, dict[str, int]]:
    """Return an (n_docs, vocab) float32 TF-IDF matrix and the vocabulary."""
    tokenized = [tokenize(t) for t in texts]
    vocab: dict[str, int] = {}
    for tokens in tokenized:
        for token in tokens:
            if token not in vocab:
                vocab[token] = len(vocab)
    n_docs = len(texts)
    df = np.zeros(len(vocab), dtype=np.float64)
    for tokens in tokenized:
        for term in {vocab[t] for t in tokens}:
            df[term] += 1
    idf = np.log((1.0 + n_docs) / (1.0 + df)) + 1.0
    matrix = np.zeros((n_docs, len(vocab)), dtype=np.float32)
    for row, tokens in enumerate(tokenized):
        if not tokens:
            continue
        tf = np.zeros(len(vocab), dtype=np.float64)
        for token in tokens:
            tf[vocab[token]] += 1.0
        tf /= len(tokens)
        matrix[row] = (tf * idf).astype(np.float32)
    return matrix, vocab


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="VectorForge document search demo")
    parser.add_argument("--query", default=None, help="custom query text")
    parser.add_argument("--k", type=int, default=3)
    args = parser.parse_args(argv)

    ids = [doc_id for doc_id, _ in DOCUMENTS]
    texts = [text for _, text in DOCUMENTS]
    matrix, vocab = build_tfidf(texts)

    engine = VectorForge(matrix.shape[1], "cosine", M=6, ef_construction=100, ef_search=50)
    engine.add_batch(zip(ids, matrix))
    engine.build_index()
    print(f"Indexed {len(DOCUMENTS)} documents ({matrix.shape[1]}-dim TF-IDF vectors) with HNSW\n")

    queries = [args.query] if args.query else QUERIES
    # same idf as the corpus (matrix rows are tf * idf)
    df = (matrix > 0).sum(axis=0)
    idf = np.log((1.0 + len(DOCUMENTS)) / (1.0 + df)) + 1.0
    for query in queries:
        q_tokens = tokenize(query)
        q_vec = np.zeros(len(vocab), dtype=np.float32)
        if q_tokens:
            for token in q_tokens:
                if token in vocab:
                    q_vec[vocab[token]] += 1.0
            q_vec /= len(q_tokens)
            q_vec = (q_vec * idf).astype(np.float32)
        print(f"Query: {query!r}")
        exact = engine.search_exact(q_vec, args.k)
        ann = engine.search_ann(q_vec, args.k)
        exact_ids = {doc_id for doc_id, _ in exact}
        ann_ids = {doc_id for doc_id, _ in ann}
        for rank, (doc_id, score) in enumerate(ann, 1):
            text = dict(DOCUMENTS)[doc_id]
            print(f"  {rank}. {doc_id:10s} score={score:.4f}  {text}")
        print(f"  HNSW recall@{args.k} vs exact: {len(exact_ids & ann_ids) / args.k:.2f}\n")
    print("Note: zero-score ties may be ordered differently by HNSW than by exact search.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
