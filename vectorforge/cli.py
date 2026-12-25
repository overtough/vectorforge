"""Command-line interface for VectorForge.

Examples:
    python -m vectorforge create db.vf --dim 3 --metric cosine
    python -m vectorforge add db.vf --id a --vector "[1, 2, 3]"
    python -m vectorforge add db.vf --id b --vector "[2, 0, 1]" --metadata '{"color": "red"}'
    python -m vectorforge delete db.vf --id b
    python -m vectorforge add-batch db.vf --vectors data.npy --ids ids.txt
    python -m vectorforge build db.vf --type hnsw --M 16 --ef-construction 200 --ef-search 50
    python -m vectorforge build db.vf --type ivf --nlist 64 --nprobe 8 --kmeans-iters 20
    python -m vectorforge build db.vf --type ivf_pq --nlist 64 --nprobe 8 --n-subquantizers 8 --n-centroids 256
    python -m vectorforge build db.vf --type ivf_pq --rerank-k 50   # exact rerank of ADC shortlist
    python -m vectorforge build db.vf --type lsh --n-tables 8 --hash-bits 8 --probe 1 --seed 42
    python -m vectorforge build db.vf --type sq --bits 4   # 4-bit packed or 8-bit codes
    python -m vectorforge search db.vf --vector "[1, 2, 3]" -k 5 [--mode auto|exact|ann]
    python -m vectorforge search db.vf --vector "[1, 2, 3]" -k 5 --probe 2   # LSH Hamming radius
    python -m vectorforge search db.vf --vector "[1, 2, 3]" --filter '{"color": "red"}'
    python -m vectorforge search-batch db.vf --queries '[[1, 2, 3], [2, 0, 1]]' -k 5 --workers 4
    python -m vectorforge info db.vf
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

from .engine import VectorForge
from .hnsw import HnswIndex
from .metrics import METRICS


def _parse_vector(text: str) -> list[float]:
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"--vector must be a JSON list of numbers: {exc}") from exc
    if not isinstance(data, list) or not all(
        isinstance(x, (int, float)) and not isinstance(x, bool) for x in data
    ):
        raise ValueError("--vector must be a JSON list of numbers")
    return [float(x) for x in data]


def _parse_queries(text: str) -> list[list[float]]:
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"--queries must be a JSON list of vectors: {exc}") from exc
    if not isinstance(data, list):
        raise ValueError("--queries must be a JSON list of vectors")
    queries = []
    for i, vector in enumerate(data):
        if not isinstance(vector, list) or not all(
            isinstance(x, (int, float)) and not isinstance(x, bool) for x in vector
        ):
            raise ValueError(f"--queries[{i}] must be a JSON list of numbers")
        queries.append([float(x) for x in vector])
    return queries


def _parse_json_object(text: str, flag: str) -> dict:
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{flag} must be a JSON object: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{flag} must be a JSON object")
    return data


def _cmd_create(args) -> int:
    path = args.path
    if os.path.exists(path):
        raise ValueError(f"{path} already exists; refusing to overwrite")
    engine = VectorForge(
        args.dim,
        args.metric,
        M=args.M,
        ef_construction=args.ef_construction,
        ef_search=args.ef_search,
        seed=args.seed,
    )
    engine.save(path)
    print(json.dumps({"created": str(path), "dim": args.dim, "metric": args.metric}))
    return 0


def _cmd_add(args) -> int:
    engine = VectorForge.load(args.path)
    metadata = (
        _parse_json_object(args.metadata, "--metadata") if args.metadata is not None else None
    )
    engine.add(args.id, _parse_vector(args.vector), metadata=metadata)
    engine.save(args.path)
    print(json.dumps({"added": args.id, "count": len(engine)}))
    return 0


def _cmd_delete(args) -> int:
    engine = VectorForge.load(args.path)
    if args.id_option is not None and args.vector_id is not None:
        raise ValueError("give the id either positionally or with --id, not both")
    vector_id = args.id_option if args.id_option is not None else args.vector_id
    if vector_id is None:
        raise ValueError("delete requires an id (positional or --id)")
    if vector_id not in engine:
        raise ValueError(f"unknown id: {vector_id!r}")
    changed = engine.delete(vector_id)
    engine.save(args.path)
    print(
        json.dumps(
            {
                "deleted": vector_id,
                "already_deleted": not changed,
                "count": len(engine),
                "active_count": engine.active_count,
                "deleted_count": engine.deleted_count,
            }
        )
    )
    return 0


def _cmd_add_batch(args) -> int:
    engine = VectorForge.load(args.path)
    try:
        vectors = np.load(args.vectors, allow_pickle=False)
    except OSError as exc:
        raise ValueError(f"cannot read vectors file: {exc}") from exc
    if vectors.ndim != 2 or vectors.shape[1] != engine.dim:
        raise ValueError(f"expected vectors of shape (n, {engine.dim}), got {vectors.shape}")
    with open(args.ids, encoding="utf-8") as f:
        ids = [line.rstrip("\r\n") for line in f if line.rstrip("\r\n")]
    if len(ids) != len(vectors):
        raise ValueError(f"got {len(ids)} ids for {len(vectors)} vectors")
    if not all(ids):
        raise ValueError("ids file contains empty ids")
    engine.add_batch(zip(ids, vectors))
    engine.save(args.path)
    print(json.dumps({"added": len(ids), "count": len(engine)}))
    return 0


def _cmd_build(args) -> int:
    engine = VectorForge.load(args.path)
    started = time.perf_counter()
    index = engine.build_index(
        index_type=args.index_type,
        M=args.M,
        ef_construction=args.ef_construction,
        ef_search=args.ef_search,
        seed=args.seed,
        nlist=args.nlist,
        nprobe=args.nprobe,
        kmeans_iters=args.kmeans_iters,
        n_subquantizers=args.n_subquantizers,
        n_centroids=args.n_centroids,
        pq_kmeans_iters=args.pq_kmeans_iters,
        rerank_k=args.rerank_k,
        n_tables=args.n_tables,
        hash_bits=args.hash_bits,
        probe=args.probe,
        bits=args.bits,
    )
    elapsed = time.perf_counter() - started
    engine.save(args.path)
    result = index.meta()
    result.pop("type", None)
    if isinstance(index, HnswIndex):
        result.pop("levels", None)  # per-node levels are too verbose for the CLI summary
        result["edges"] = index.edge_count()
    print(
        json.dumps(
            {
                "built": engine.index_type,
                "count": len(engine),
                "seconds": round(elapsed, 4),
                **result,
            }
        )
    )
    return 0


def _cmd_search(args) -> int:
    engine = VectorForge.load(args.path)
    query = _parse_vector(args.vector)
    filter_spec = (
        _parse_json_object(args.filter, "--filter") if args.filter is not None else None
    )
    mode = args.mode
    if mode == "auto":
        mode = "ann" if engine.has_index else "exact"
    if mode == "ann" and not engine.has_index:
        raise ValueError("this database has no ANN index; run 'build' first or use --mode exact")
    _check_search_overrides(engine, args)
    started = time.perf_counter()
    results = engine.search(
        query,
        k=args.k,
        mode=mode,
        ef_search=args.ef_search,
        nprobe=args.nprobe,
        probe=args.probe,
        filter=filter_spec,
    )
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    print(
        json.dumps(
            {
                "mode": mode,
                "metric": engine.metric,
                "index_type": engine.index_type,
                "k": args.k,
                "elapsed_ms": round(elapsed_ms, 3),
                "results": [{"id": rid, "score": score} for rid, score in results],
            },
            indent=2,
        )
    )
    return 0


def _check_search_overrides(engine: VectorForge, args) -> None:
    """Reject index-specific search flags that do not apply to ``engine``."""
    index_type = engine.index_type
    if args.ef_search is not None and index_type != "hnsw":
        if index_type in ("ivf", "ivf_pq"):
            raise ValueError(
                "--ef-search applies only to HNSW indexes; use --nprobe for IVF/IVF-PQ"
            )
        raise ValueError("--ef-search applies only to HNSW indexes")
    if args.nprobe is not None and index_type not in ("ivf", "ivf_pq"):
        if index_type == "hnsw":
            raise ValueError(
                "--nprobe applies only to IVF/IVF-PQ indexes; use --ef-search for HNSW"
            )
        raise ValueError("--nprobe applies only to IVF/IVF-PQ indexes")
    if args.probe is not None and index_type != "lsh":
        raise ValueError("--probe applies only to LSH indexes")


def _cmd_search_batch(args) -> int:
    engine = VectorForge.load(args.path)
    queries = _parse_queries(args.queries)
    filter_spec = (
        _parse_json_object(args.filter, "--filter") if args.filter is not None else None
    )
    mode = args.mode
    if mode == "auto":
        mode = "ann" if engine.has_index else "exact"
    if mode == "ann" and not engine.has_index:
        raise ValueError("this database has no ANN index; run 'build' first or use --mode exact")
    _check_search_overrides(engine, args)
    started = time.perf_counter()
    batches = engine.search_batch(
        queries,
        k=args.k,
        mode=mode,
        workers=args.workers,
        ef_search=args.ef_search,
        nprobe=args.nprobe,
        probe=args.probe,
        filter=filter_spec,
    )
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    print(
        json.dumps(
            {
                "mode": mode,
                "metric": engine.metric,
                "index_type": engine.index_type,
                "k": args.k,
                "workers": 1 if args.workers is None else args.workers,
                "queries": len(queries),
                "elapsed_ms": round(elapsed_ms, 3),
                "results": [
                    {
                        "query_index": i,
                        "results": [{"id": rid, "score": score} for rid, score in rows],
                    }
                    for i, rows in enumerate(batches)
                ],
            },
            indent=2,
        )
    )
    return 0


def _cmd_info(args) -> int:
    engine = VectorForge.load(args.path)
    info = engine.info()
    info["file_bytes"] = os.path.getsize(args.path)
    print(json.dumps(info, indent=2))
    return 0


def add_hnsw_build_params(p: argparse.ArgumentParser, with_defaults: bool = True) -> None:
    p.add_argument("--M", type=int, default=16 if with_defaults else None, help="HNSW neighbours per layer (default 16)")
    p.add_argument(
        "--ef-construction",
        type=int,
        default=200 if with_defaults else None,
        help="HNSW construction beam width (default 200)",
    )
    p.add_argument(
        "--ef-search",
        type=int,
        default=50 if with_defaults else None,
        help="HNSW default search beam width (default 50)",
    )
    p.add_argument("--seed", type=int, default=42 if with_defaults else None, help="index RNG seed (default 42)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vectorforge", description="VectorForge: a vector search engine built from scratch."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("create", help="create a new empty database file")
    p.add_argument("path")
    p.add_argument("--dim", type=int, required=True)
    p.add_argument("--metric", choices=METRICS, default="cosine")
    add_hnsw_build_params(p)
    p.set_defaults(func=_cmd_create)

    p = sub.add_parser("add", help="add one vector to an existing database")
    p.add_argument("path")
    p.add_argument("--id", required=True)
    p.add_argument("--vector", required=True, help="JSON list, e.g. '[0.1, 0.2, 0.3]'")
    p.add_argument("--metadata", default=None, help='JSON object stored with the vector, e.g. \'{"color": "red"}\'')
    p.set_defaults(func=_cmd_add)

    p = sub.add_parser("delete", help="tombstone (delete) one vector by id")
    p.add_argument("path")
    p.add_argument("vector_id", nargs="?", default=None, metavar="id", help="id to delete (or use --id)")
    p.add_argument("--id", dest="id_option", default=None, help="id to delete")
    p.set_defaults(func=_cmd_delete)

    p = sub.add_parser("add-batch", help="bulk-add vectors from .npy + ids file")
    p.add_argument("path")
    p.add_argument("--vectors", required=True, help=".npy file of shape (n, dim)")
    p.add_argument("--ids", required=True, help="text file with one id per line")
    p.set_defaults(func=_cmd_add_batch)

    p = sub.add_parser(
        "build", help="build (or rebuild) an ANN index: HNSW, IVF-Flat, IVF-PQ, LSH or SQ"
    )
    p.add_argument("path")
    p.add_argument("--type", choices=("hnsw", "ivf", "ivf_pq", "lsh", "sq"), default="hnsw", dest="index_type",
                   help="index type (default hnsw)")
    add_hnsw_build_params(p, with_defaults=False)
    p.add_argument("--nlist", type=int, default=None, help="IVF: number of k-means clusters (default 64)")
    p.add_argument("--nprobe", type=int, default=None, help="IVF/IVF-PQ: lists probed per query (default 8)")
    p.add_argument("--kmeans-iters", type=int, default=None, help="IVF: max Lloyd iterations (default 20)")
    p.add_argument("--n-subquantizers", type=int, default=None,
                   help="IVF-PQ: number of PQ subspaces (default 8; must divide dim)")
    p.add_argument("--n-centroids", type=int, default=None,
                   help="IVF-PQ: PQ centroids per subspace (default 256)")
    p.add_argument("--pq-kmeans-iters", type=int, default=None,
                   help="IVF-PQ: max Lloyd iterations per PQ subspace (default 10)")
    p.add_argument("--rerank-k", type=int, default=None,
                   help="IVF-PQ: exactly rerank the top max(k, rerank_k) ADC candidates (default 0 = pure ADC)")
    p.add_argument("--n-tables", type=int, default=None,
                   help="LSH: number of independent hash tables (default 8)")
    p.add_argument("--hash-bits", type=int, default=None,
                   help="LSH: sign bits (hyperplanes) per table (default 8)")
    p.add_argument("--probe", type=int, default=None,
                   help="LSH: Hamming radius of buckets probed per table (default 1)")
    p.add_argument("--bits", type=int, default=None,
                   help="SQ: per-dimension code width, 4 (packed) or 8 (default 8)")
    p.set_defaults(func=_cmd_build)

    p = sub.add_parser("search", help="search a database")
    p.add_argument("path")
    p.add_argument("--vector", required=True, help="JSON list, e.g. '[0.1, 0.2, 0.3]'")
    p.add_argument("-k", type=int, default=10)
    p.add_argument("--mode", choices=("auto", "exact", "ann"), default="auto")
    p.add_argument("--ef-search", type=int, default=None, help="HNSW: override search beam width")
    p.add_argument("--nprobe", type=int, default=None, help="IVF/IVF-PQ: override number of probed lists")
    p.add_argument("--probe", type=int, default=None,
                   help="LSH: override the Hamming radius of buckets probed per table")
    p.add_argument("--filter", default=None, help='JSON object; keep only rows whose metadata contains every key/value, e.g. \'{"color": "red"}\'')
    p.set_defaults(func=_cmd_search)

    p = sub.add_parser("search-batch", help="search many queries, optionally on worker threads")
    p.add_argument("path")
    p.add_argument(
        "--queries",
        required=True,
        help="JSON list of query vectors, e.g. '[[0.1, 0.2, 0.3], [0.2, 0.1, 0.3]]'",
    )
    p.add_argument("-k", type=int, default=10)
    p.add_argument("--mode", choices=("auto", "exact", "ann"), default="auto")
    p.add_argument(
        "--workers",
        type=int,
        default=None,
        help="worker threads (default: serial); 1 also runs serially",
    )
    p.add_argument("--ef-search", type=int, default=None, help="HNSW: override search beam width")
    p.add_argument("--nprobe", type=int, default=None, help="IVF/IVF-PQ: override number of probed lists")
    p.add_argument("--probe", type=int, default=None,
                   help="LSH: override the Hamming radius of buckets probed per table")
    p.add_argument("--filter", default=None, help='JSON object; keep only rows whose metadata contains every key/value, e.g. \'{"color": "red"}\'')
    p.set_defaults(func=_cmd_search_batch)

    p = sub.add_parser("info", help="show database contents and index parameters")
    p.add_argument("path")
    p.set_defaults(func=_cmd_info)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, RuntimeError, OSError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
