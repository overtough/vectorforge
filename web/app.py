"""Offline VectorForge search UI.

A small Flask demo over the 16-document TF-IDF corpus in
``examples/document_search.py``.  Exact search and both ANN indexes
(HNSW, IVF-Flat) are built once per process and cached per metric.
"""

from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from flask import Flask, abort, jsonify, render_template, request, send_from_directory

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from examples.document_search import DOCUMENTS, QUERIES, build_tfidf, tokenize  # noqa: E402
from vectorforge import VectorForge  # noqa: E402

DEFAULT_K = 5
MAX_K = 10
MAX_QUERY_LENGTH = 200
DEFAULT_METRIC = "cosine"
DEFAULT_MODE = "hnsw"
STARTER_QUERY = "compress vectors to save memory"
METRICS = {"cosine": "Cosine", "dot": "Dot product", "euclidean": "Euclidean"}
MODES = {"exact": "Exact", "hnsw": "HNSW", "ivf": "IVF-Flat"}
INDEX_FOR_MODE = {"exact": None, "hnsw": "hnsw", "ivf": "ivf"}
HIGHER_IS_BETTER = {"cosine": True, "dot": True, "euclidean": False}
HNSW_KWARGS = {"M": 6, "ef_construction": 100, "ef_search": 50}
MEDIA_ROOTS = ("bench/results", "docs")
MEDIA_EXTENSIONS = {".png", ".svg"}
NO_RESULTS_NOTICE = (
    "No documents matched this query. Stopwords and terms outside the "
    "16-document corpus are ignored."
)
CSP = (
    "default-src 'none'; img-src 'self'; style-src 'self' 'unsafe-inline'; "
    "form-action 'self'; base-uri 'none'; frame-ancestors 'none'"
)


class SearchError(ValueError):
    def __init__(self, message: str, field: str):
        super().__init__(message)
        self.message = message
        self.field = field


@dataclass(frozen=True)
class Corpus:
    texts: dict[str, str]
    matrix: np.ndarray
    vocab: dict[str, int]
    idf: np.ndarray
    engines: dict[tuple[str, str], VectorForge]

    @property
    def count(self) -> int:
        return len(self.texts)

    @property
    def dim(self) -> int:
        return int(self.matrix.shape[1])

    def embed(self, query: str) -> np.ndarray:
        """Query TF-IDF vector, using the corpus IDF weights."""
        tokens = tokenize(query)
        vector = np.zeros(self.dim, dtype=np.float32)
        for token in tokens:
            index = self.vocab.get(token)
            if index is not None:
                vector[index] += 1.0
        if tokens:
            vector /= len(tokens)
            vector = (vector * self.idf).astype(np.float32)
        return vector


def _build_corpus() -> Corpus:
    documents = list(DOCUMENTS)
    ids = [doc_id for doc_id, _ in documents]
    texts = {doc_id: text for doc_id, text in documents}
    matrix, vocab = build_tfidf([text for _, text in documents])
    # TF-IDF rows are tf * idf, so document frequency is the non-zero count.
    df = (matrix > 0).sum(axis=0)
    idf = np.log((1.0 + len(documents)) / (1.0 + df)) + 1.0
    engines: dict[tuple[str, str], VectorForge] = {}
    for metric in METRICS:
        for mode, index_type in INDEX_FOR_MODE.items():
            engine = VectorForge(matrix.shape[1], metric, seed=42, **HNSW_KWARGS)
            engine.add_batch(zip(ids, matrix))
            if index_type is not None:
                engine.build_index(index_type)
            engines[(metric, mode)] = engine
    return Corpus(texts=texts, matrix=matrix, vocab=vocab, idf=idf, engines=engines)


@lru_cache(maxsize=1)
def get_corpus() -> Corpus:
    """Build the corpus and all nine engines once per process."""
    return _build_corpus()


def _parse_query(raw: str | None) -> str:
    if raw is None:
        raise SearchError("Enter a search query.", "query")
    if len(raw) > MAX_QUERY_LENGTH:
        raise SearchError(
            f"Keep the query to {MAX_QUERY_LENGTH} characters or fewer.", "query"
        )
    query = raw.strip()
    if not query:
        raise SearchError("Enter a search query.", "query")
    return query


def _parse_k(raw: str | None) -> int:
    if raw is None:
        return DEFAULT_K
    text = raw.strip()
    if (
        not text.isascii()
        or not text.isdigit()
        or len(text) > len(str(MAX_K))
    ):
        raise SearchError(
            f"k must be a whole number between 1 and {MAX_K}.", "k"
        )
    k = int(text)
    if not 1 <= k <= MAX_K:
        raise SearchError(
            f"k must be a whole number between 1 and {MAX_K}.", "k"
        )
    return k


def _parse_choice(
    raw: str | None, allowed: dict[str, str], default: str, label: str, field: str
) -> str:
    if raw is None:
        return default
    if raw not in allowed:
        raise SearchError(
            f"Unknown {label}. Choose one of: {', '.join(allowed)}.", field
        )
    return raw


def _parse_search_args(args) -> tuple[dict, SearchError | None]:
    """Validate request args, keeping valid fields for re-rendering the form."""
    state = {
        "q": (args.get("q") or "").strip()[:MAX_QUERY_LENGTH],
        "k": DEFAULT_K,
        "metric": DEFAULT_METRIC,
        "mode": DEFAULT_MODE,
    }
    error: SearchError | None = None
    try:
        state["q"] = _parse_query(args.get("q"))
    except SearchError as exc:
        error = exc
    try:
        state["k"] = _parse_k(args.get("k"))
    except SearchError as exc:
        error = error or exc
    try:
        state["metric"] = _parse_choice(
            args.get("metric"), METRICS, DEFAULT_METRIC, "metric", "metric"
        )
    except SearchError as exc:
        error = error or exc
    try:
        state["mode"] = _parse_choice(
            args.get("mode"), MODES, DEFAULT_MODE, "index mode", "mode"
        )
    except SearchError as exc:
        error = error or exc
    return state, error


def _search_payload(
    corpus: Corpus, query: str, k: int, metric: str, mode: str
) -> dict:
    engine = corpus.engines[(metric, mode)]
    query_vector = corpus.embed(query)
    higher_is_better = HIGHER_IS_BETTER[metric]
    latency_ms = 0.0

    if not query_vector.any():
        hits: list[tuple[str, float]] = []
        exact_hits: list[tuple[str, float]] = []
    else:
        started = time.perf_counter()
        raw_hits = engine.search(
            query_vector, k, mode="exact" if mode == "exact" else "ann"
        )
        latency_ms = (time.perf_counter() - started) * 1000.0
        # Cosine/dot zero means no shared terms: hide zero-similarity padding.
        hits = [
            (doc_id, float(score))
            for doc_id, score in raw_hits
            if not higher_is_better or score > 0.0
        ]
        if mode == "exact":
            exact_hits = hits
        else:
            exact_hits = [
                (doc_id, float(score))
                for doc_id, score in engine.search_exact(query_vector, k)
                if not higher_is_better or score > 0.0
            ]

    # Bar length is relative to the best hit: similarity maps directly,
    # Euclidean distance maps through a decreasing 1 / (1 + d) transform.
    goodness = [
        max(score, 0.0) if higher_is_better else 1.0 / (1.0 + max(score, 0.0))
        for _, score in hits
    ]
    top = max(goodness, default=0.0)
    results = [
        {
            "rank": rank,
            "id": doc_id,
            "text": corpus.texts[doc_id],
            "score": round(score, 6),
            "bar": round(100.0 * good / top, 1) if top > 0.0 else 0.0,
        }
        for rank, ((doc_id, score), good) in enumerate(
            zip(hits, goodness), start=1
        )
    ]

    overlap = None
    if mode != "exact":
        ann_ids = {doc_id for doc_id, _ in hits}
        exact_ids = {doc_id for doc_id, _ in exact_hits}
        matched = len(ann_ids & exact_ids)
        total = len(exact_ids)
        overlap = {
            "matched": matched,
            "total": total,
            "rate": round(matched / total, 6) if total else 0.0,
        }

    info = engine.info()
    index_meta = dict(info.get("index") or {})
    index_meta.pop("levels", None)  # one level per HNSW node; too noisy for the API
    index = {
        "type": info.get("index_type", "exact"),
        "count": info["count"],
        "dim": info["dim"],
        "metric": info["metric"],
        "has_index": info["has_index"],
        "params": index_meta,
        "memory_bytes": (
            int(engine.index.memory_bytes()) if engine.index is not None else 0
        ),
    }
    return {
        "query": query,
        "k": k,
        "metric": metric,
        "mode": mode,
        "results": results,
        "latency_ms": round(latency_ms, 3),
        "overlap": overlap,
        "index": index,
        "notice": "" if results else NO_RESULTS_NOTICE,
    }


def _format_bytes(size: int) -> str:
    if size >= 1024 * 1024:
        return f"{size / (1024 * 1024):.1f} MB"
    if size >= 1024:
        return f"{size / 1024:.1f} KB"
    return f"{size} B"


def _index_rows(corpus: Corpus, metric: str, active_mode: str) -> list[dict]:
    """Rows for the index-inspection table, read from live engine objects."""
    rows = [
        {
            "key": "exact",
            "name": "Exact scan",
            "kind": "Brute force",
            "params": f"{corpus.count} rows · dim {corpus.dim} · NumPy scan",
            "state": "always available",
            "active": active_mode == "exact",
        }
    ]
    hnsw = corpus.engines[(metric, "hnsw")]
    hnsw_meta = hnsw.index.meta()
    rows.append(
        {
            "key": "hnsw",
            "name": "HNSW",
            "kind": "Graph ANN",
            "params": (
                f"M={hnsw_meta['M']} · ef_construction={hnsw_meta['ef_construction']}"
                f" · ef_search={hnsw_meta['ef_search']} · seed={hnsw_meta['seed']}"
            ),
            "state": (
                f"{corpus.count} nodes · {hnsw.index.edge_count()} edges"
                f" · max level {hnsw_meta['max_level']}"
                f" · {_format_bytes(hnsw.index.memory_bytes())} packed"
            ),
            "active": active_mode == "hnsw",
        }
    )
    ivf = corpus.engines[(metric, "ivf")]
    ivf_meta = ivf.index.meta()
    rows.append(
        {
            "key": "ivf",
            "name": "IVF-Flat",
            "kind": "Cluster ANN",
            "params": (
                f"nlist={ivf_meta['nlist']} ({ivf_meta['clusters']} clusters)"
                f" · nprobe={ivf_meta['nprobe']}"
                f" · kmeans_iters={ivf_meta['kmeans_iters']}"
                f" · seed={ivf_meta['seed']}"
            ),
            "state": f"{_format_bytes(ivf.index.memory_bytes())} packed",
            "active": active_mode == "ivf",
        }
    )
    return rows


def create_app() -> Flask:
    app = Flask(__name__)

    @app.context_processor
    def inject_limits():
        return {"max_k": MAX_K, "max_query_len": MAX_QUERY_LENGTH}

    def _render(
        state: dict,
        *,
        result: dict | None = None,
        error: str | None = None,
        status: int = 200,
        starter: bool = False,
    ):
        corpus = get_corpus()
        metric_label = METRICS[state["metric"]]
        similarity_metric = state["metric"] != "euclidean"
        return render_template(
            "index.html",
            state=state,
            result=result,
            error=error,
            starter=starter,
            samples=QUERIES,
            metrics=METRICS,
            modes=MODES,
            metric_label=metric_label,
            score_kind="similarity" if similarity_metric else "distance",
            similarity_metric=similarity_metric,
            indexes=_index_rows(corpus, state["metric"], state["mode"]),
            corpus={"count": corpus.count, "dim": corpus.dim},
        ), status

    @app.get("/")
    def index():
        query = STARTER_QUERY
        state = {
            "q": query,
            "k": DEFAULT_K,
            "metric": DEFAULT_METRIC,
            "mode": DEFAULT_MODE,
        }
        result = _search_payload(
            get_corpus(), query, DEFAULT_K, DEFAULT_METRIC, DEFAULT_MODE
        )
        return _render(state, result=result, starter=True)

    @app.get("/search")
    def search():
        state, error = _parse_search_args(request.args)
        if error is not None:
            return _render(state, error=error.message, status=400)
        result = _search_payload(
            get_corpus(), state["q"], state["k"], state["metric"], state["mode"]
        )
        return _render(state, result=result)

    @app.get("/api/search")
    def api_search():
        state, error = _parse_search_args(request.args)
        if error is not None:
            return jsonify({"error": error.message, "field": error.field}), 400
        return jsonify(
            _search_payload(
                get_corpus(), state["q"], state["k"], state["metric"], state["mode"]
            )
        )

    @app.get("/media/<path:filename>")
    def media(filename: str):
        """Serve checked-in images from bench/results and docs, read-only."""
        if "\x00" in filename:
            abort(404)
        try:
            target = (ROOT / filename).resolve()
        except (OSError, RuntimeError, ValueError):
            abort(404)
        for root in MEDIA_ROOTS:
            base = (ROOT / root).resolve()
            try:
                relative = target.relative_to(base)
            except ValueError:
                continue
            if target.is_file() and target.suffix.lower() in MEDIA_EXTENSIONS:
                return send_from_directory(base, relative.as_posix(), max_age=0)
            abort(404)
        abort(404)

    @app.after_request
    def harden(response):
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        if response.mimetype == "text/html":
            response.headers.setdefault("Content-Security-Policy", CSP)
        return response

    return app


app = create_app()


if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=int(os.environ.get("PORT", "5000")),
        debug=False,
    )
