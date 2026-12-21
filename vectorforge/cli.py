"""Command-line interface for VectorForge.

Examples:
    python -m vectorforge create db.vf --dim 3 --metric cosine
    python -m vectorforge add db.vf --id a --vector "[1, 2, 3]"
    python -m vectorforge add-batch db.vf --vectors data.npy --ids ids.txt
    python -m vectorforge build db.vf --M 16 --ef-construction 200 --ef-search 50
    python -m vectorforge search db.vf --vector "[1, 2, 3]" -k 5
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
    engine.add(args.id, _parse_vector(args.vector))
    engine.save(args.path)
    print(json.dumps({"added": args.id, "count": len(engine)}))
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
        M=args.M,
        ef_construction=args.ef_construction,
        ef_search=args.ef_search,
        seed=args.seed,
    )
    elapsed = time.perf_counter() - started
    engine.save(args.path)
    print(
        json.dumps(
            {
                "built": "hnsw",
                "count": len(engine),
                "seconds": round(elapsed, 4),
                "M": index.M,
                "ef_construction": index.ef_construction,
                "ef_search": index.ef_search,
                "edges": index.edge_count(),
                "max_level": index.max_level,
            }
        )
    )
    return 0


def _cmd_search(args) -> int:
    engine = VectorForge.load(args.path)
    query = _parse_vector(args.vector)
    mode = args.mode
    if mode == "auto":
        mode = "ann" if engine.has_index else "exact"
    if mode == "ann" and not engine.has_index:
        raise ValueError("this database has no ANN index; run 'build' first or use --mode exact")
    started = time.perf_counter()
    if args.ef_search is not None:
        results = engine.search(query, k=args.k, mode=mode, ef_search=args.ef_search)
    else:
        results = engine.search(query, k=args.k, mode=mode)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    print(
        json.dumps(
            {
                "mode": mode,
                "metric": engine.metric,
                "k": args.k,
                "elapsed_ms": round(elapsed_ms, 3),
                "results": [{"id": rid, "score": score} for rid, score in results],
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vectorforge", description="VectorForge: a vector search engine built from scratch."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def add_build_params(p: argparse.ArgumentParser, with_defaults: bool = True) -> None:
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
        p.add_argument("--seed", type=int, default=42 if with_defaults else None, help="HNSW RNG seed (default 42)")

    p = sub.add_parser("create", help="create a new empty database file")
    p.add_argument("path")
    p.add_argument("--dim", type=int, required=True)
    p.add_argument("--metric", choices=METRICS, default="cosine")
    add_build_params(p)
    p.set_defaults(func=_cmd_create)

    p = sub.add_parser("add", help="add one vector to an existing database")
    p.add_argument("path")
    p.add_argument("--id", required=True)
    p.add_argument("--vector", required=True, help="JSON list, e.g. '[0.1, 0.2, 0.3]'")
    p.set_defaults(func=_cmd_add)

    p = sub.add_parser("add-batch", help="bulk-add vectors from .npy + ids file")
    p.add_argument("path")
    p.add_argument("--vectors", required=True, help=".npy file of shape (n, dim)")
    p.add_argument("--ids", required=True, help="text file with one id per line")
    p.set_defaults(func=_cmd_add_batch)

    p = sub.add_parser("build", help="build (or rebuild) the HNSW index")
    p.add_argument("path")
    add_build_params(p, with_defaults=False)
    p.set_defaults(func=_cmd_build)

    p = sub.add_parser("search", help="search a database")
    p.add_argument("path")
    p.add_argument("--vector", required=True, help="JSON list, e.g. '[0.1, 0.2, 0.3]'")
    p.add_argument("-k", type=int, default=10)
    p.add_argument("--mode", choices=("auto", "exact", "ann"), default="auto")
    p.add_argument("--ef-search", type=int, default=None)
    p.set_defaults(func=_cmd_search)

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
