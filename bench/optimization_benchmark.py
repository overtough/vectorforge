"""Reproducible ablation benchmark for the optional native path and pure-NumPy
hot-path optimizations.

Run from the repository root:
    python3 -m bench.optimization_benchmark            # 10k + 100k, clustered + gaussian
    python3 -m bench.optimization_benchmark --quick    # tiny smoke run
    python3 -m bench.optimization_benchmark --include-hnsw  # add (unchanged) HNSW

Protocol matches the other VectorForge benchmarks: cosine, 128-d, K=10, 100
held-out queries (5 warm-up), data seed 42, index seed 7, datasets clustered
(64 Gaussian centers, noise 0.15) and isotropic gaussian.  Sizes default to
10,000 and 100,000.  Timed sweeps are repeated (default 3) and the median
per-query latency is reported with min/max.

Three views are measured on the same data and queries:
  * legacy   - the pre-change package extracted from git commit 072abd2 with
               ``git archive`` and run in a worker subprocess (HNSW at 100k is
               not rebuilt; its unchanged time comes from the committed
               ``bench/results/scale.json`` and is labelled as such);
  * fallback - current package with ``VECTORFORGE_DISABLE_NATIVE`` semantics
               (pure NumPy/Python path, includes the pure-NumPy optimizations);
  * native   - current package with the optional compiled helper enabled
               (when built; otherwise equal to fallback).

Saved under ``--out`` (default ``bench/results``):
  optimization_scale.json / .csv  per-method build/search latencies for legacy,
                                  fallback and native + recall + identity flags
  optimization_legacy.json        timing-only view of the legacy worker rows
  optimization_environment.json   hardware/software, args, native status,
                                  dataset hashes, unchanged-HNSW reference
  optimization_speedup.png        speedup vs pre-change legacy (10k/100k)
  optimization_native.png         speedup native vs pure-NumPy fallback

Result identity is asserted for every query: top-K ids must be equal and
scores must agree within floating-point tolerance (rtol=1e-4, atol=1e-5);
the maximum observed score delta is saved.  Caveats: synthetic data and one
machine; timings are wall-clock medians with warm-up; ctypes/native effects
are small for short sweeps; see optimization_environment.json.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tarfile
import tempfile
import time

import numpy as np

from bench.benchmark import (
    DATA_SEED,
    DIM,
    HNSW_SEED,
    K,
    _write_csv,
    _write_json,
    collect_environment,
    make_dataset,
)
from vectorforge import VectorForge

try:  # unavailable when this module runs inside the legacy worker package
    from vectorforge import _native
except ImportError:  # pragma: no cover - legacy worker path
    _native = None

REPO_ROOT = Path(__file__).resolve().parent.parent
LEGACY_COMMIT = "072abd2"
SCORE_ATOL = 1e-5
SCORE_RTOL = 1e-4


def _native_allowed() -> bool:
    if _native is None or not _native.available():
        return False
    return not bool(_native.status().get("disabled_by_env"))


def _native_applicable(method: str, engine_metric: str) -> bool:
    """Whether this benchmark method calls a compiled C helper when enabled."""
    if method.startswith("exact_"):
        return engine_metric == "euclidean"
    return method.startswith("ivf_pq") or method.startswith("sq")


def _set_native(enabled: bool) -> None:
    if _native is not None and _native.available():
        _native.set_enabled(bool(enabled))


def _new_engine(data: np.ndarray, args, metric: str) -> VectorForge:
    engine = VectorForge(
        args.dim,
        metric,
        M=args.M,
        ef_construction=args.ef_construction,
        ef_search=args.ef_search,
        seed=args.index_seed,
    )
    engine.add_batch((f"v{i}", data[i]) for i in range(len(data)))
    return engine


def _method_groups(args, include_hnsw: bool):
    """Yield (engine_metric, build_spec_or_None, [search specs]).

    A build_spec is (index_type, build_kwargs); searches sharing a build are
    listed together so e.g. IVF-PQ ADC and exact rerank use one index.
    Each search spec is (method, config, search_kwargs).
    """
    for metric in ("cosine", "dot", "euclidean"):
        yield (
            metric,
            None,
            [(f"exact_{metric}", f"metric={metric}", None)],
        )
    yield (
        "cosine",
        (
            "ivf",
            dict(
                nlist=args.nlist,
                nprobe=args.nprobe,
                kmeans_iters=args.kmeans_iters,
                seed=args.index_seed,
            ),
        ),
        [
            (
                "ivf",
                f"nlist={args.nlist},nprobe={args.nprobe},kmeans_iters={args.kmeans_iters}",
                {},
            )
        ],
    )
    ivfpq_build = (
        "ivf_pq",
        dict(
            nlist=args.nlist,
            nprobe=args.nprobe,
            n_subquantizers=args.n_subquantizers,
            n_centroids=args.n_centroids,
            kmeans_iters=args.kmeans_iters,
            pq_kmeans_iters=args.pq_kmeans_iters,
            seed=args.index_seed,
            rerank_k=0,
        ),
    )
    pq_config = (
        f"nlist={args.nlist},nprobe={args.nprobe},"
        f"n_subquantizers={args.n_subquantizers},n_centroids={args.n_centroids},"
        f"kmeans_iters={args.kmeans_iters},pq_kmeans_iters={args.pq_kmeans_iters}"
    )
    ivfpq_searches = []
    for rk in args.rerank_ks:
        ident = "ivf_pq_adc" if rk == 0 else f"ivf_pq_rerank{rk}"
        ivfpq_searches.append((ident, f"{pq_config},rerank_k={rk}", {"rerank_k": rk}))
    yield ("cosine", ivfpq_build, ivfpq_searches)
    yield (
        "cosine",
        (
            "lsh",
            dict(
                n_tables=args.n_tables,
                hash_bits=args.hash_bits,
                probe=args.probe,
                seed=args.index_seed,
            ),
        ),
        [
            (
                "lsh",
                f"n_tables={args.n_tables},hash_bits={args.hash_bits},probe={args.probe}",
                {},
            )
        ],
    )
    for bits in args.bits_values:
        yield (
            "cosine",
            ("sq", dict(bits=bits)),
            [(f"sq{bits}", f"bits={bits}", {})],
        )
    if include_hnsw:
        yield (
            "cosine",
            (
                "hnsw",
                dict(
                    M=args.M,
                    ef_construction=args.ef_construction,
                    ef_search=args.ef_search,
                    seed=args.index_seed,
                ),
            ),
            [
                (
                    "hnsw",
                    f"M={args.M},ef_construction={args.ef_construction},"
                    f"ef_search={args.ef_search}",
                    {"ef_search": args.ef_search},
                )
            ],
        )


def _collect_result(search_fn, queries, k):
    results = [search_fn(q, k) for q in queries]
    return {
        "ids": [[rid for rid, _ in res] for res in results],
        "scores": [[float(score) for _, score in res] for res in results],
    }


def _measure_single(search_fn, queries, args):
    """One warm-up + one timed sweep (legacy worker)."""
    warm = min(args.warmup, len(queries))
    for q in queries[:warm]:
        search_fn(q, args.k)
    started = time.perf_counter()
    results = [search_fn(q, args.k) for q in queries]
    wall = time.perf_counter() - started
    return {
        "per_query_ms": wall / len(queries) * 1000.0,
        "per_query_ms_min": wall / len(queries) * 1000.0,
        "per_query_ms_max": wall / len(queries) * 1000.0,
        "walls_s": [wall],
        "ids": [[rid for rid, _ in res] for res in results],
        "scores": [[float(score) for _, score in res] for res in results],
    }


def _measure_pair(search_fn, queries, args, native_allowed: bool):
    """Warm up and time fallback and native sweeps, alternating order."""
    modes = [("fallback", False)]
    if native_allowed:
        modes.append(("native", True))
    walls = {name: [] for name, _ in modes}
    captured = {}
    warm = min(args.warmup, len(queries))
    for name, enabled in modes:
        _set_native(enabled)
        for q in queries[:warm]:
            search_fn(q, args.k)
    for rep in range(args.repeats):
        order = modes if rep % 2 == 0 else list(reversed(modes))
        for name, enabled in order:
            _set_native(enabled)
            started = time.perf_counter()
            results = [search_fn(q, args.k) for q in queries]
            wall = time.perf_counter() - started
            walls[name].append(wall)
            if rep == 0:
                captured[name] = {
                    "ids": [[rid for rid, _ in res] for res in results],
                    "scores": [[float(score) for _, score in res] for res in results],
                }
    if native_allowed:
        _set_native(True)

    def stats(name):
        per = [w / len(queries) * 1000.0 for w in walls[name]]
        return {
            "per_query_ms": statistics.median(per),
            "per_query_ms_min": min(per),
            "per_query_ms_max": max(per),
            "walls_s": walls[name],
            **captured[name],
        }

    out = {"fallback": stats("fallback"), "native": None}
    if native_allowed:
        out["native"] = stats("native")
    return out


def _measure_group(data, queries, args, include_hnsw: bool, fresh: bool, native_allowed: bool):
    rows = []
    for metric, build_spec, searches in _method_groups(args, include_hnsw):
        engine = _new_engine(data, args, metric)
        build_s = 0.0
        if build_spec is not None:
            index_type, build_kwargs = build_spec
            started = time.perf_counter()
            engine.build_index(index_type, **build_kwargs)
            build_s = time.perf_counter() - started
        for method, config, search_kwargs in searches:
            if search_kwargs is None:
                def search_fn(q, k, eng=engine):
                    return eng.search_exact(q, k)
            else:
                def search_fn(q, k, eng=engine, kw=search_kwargs):
                    return eng.search_ann(q, k, **kw)
            if fresh:
                timings = _measure_pair(search_fn, queries, args, native_allowed)
                rows.append(
                    {
                        "method": method,
                        "config": config,
                        "engine_metric": metric,
                        "build_s": build_s,
                        "fallback": timings["fallback"],
                        "native": timings["native"],
                    }
                )
            else:
                timings = _measure_single(search_fn, queries, args)
                rows.append(
                    {
                        "method": method,
                        "config": config,
                        "engine_metric": metric,
                        "build_s": build_s,
                        "fallback": timings,
                        "native": None,
                    }
                )
        del engine
    return rows


def _group_hashes(data: np.ndarray, queries: np.ndarray) -> dict:
    return {
        "data_sha256": hashlib.sha256(np.ascontiguousarray(data, dtype="<f4").tobytes()).hexdigest()[:16],
        "queries_sha256": hashlib.sha256(np.ascontiguousarray(queries, dtype="<f4").tobytes()).hexdigest()[:16],
        "data_shape": list(data.shape),
        "queries_shape": list(queries.shape),
    }


def _extract_legacy(commit: str, dest: Path) -> None:
    result = subprocess.run(
        ["git", "archive", commit, "vectorforge"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
    )
    with tarfile.open(fileobj=io.BytesIO(result.stdout), mode="r:") as archive:
        for member in archive.getmembers():
            if not member.name.startswith("vectorforge/"):
                continue
            archive.extract(member, dest)


def _run_legacy_worker(commit: str, args, raw_path: Path) -> dict:
    with tempfile.TemporaryDirectory(prefix="vf_legacy_") as tmp:
        legacy_dir = Path(tmp)
        _extract_legacy(commit, legacy_dir)
        code = (
            "import sys\n"
            "sys.path.insert(0, sys.argv[1])\n"
            "from bench.optimization_benchmark import worker_main\n"
            "raise SystemExit(worker_main(sys.argv[2:]))\n"
        )
        cmd = [sys.executable, "-c", code, str(legacy_dir), "--worker-out", str(raw_path)]
        cmd += _worker_argv(args)
        env = os.environ.copy()
        parts = [str(legacy_dir), str(REPO_ROOT)]
        if env.get("PYTHONPATH"):
            parts.append(env["PYTHONPATH"])
        env["PYTHONPATH"] = os.pathsep.join(parts)
        print(f"[legacy] git archive {commit} vectorforge -> worker subprocess", flush=True)
        subprocess.run(cmd, cwd=REPO_ROOT, env=env, check=True)
    with open(raw_path, encoding="utf-8") as f:
        return json.load(f)


def _worker_argv(args) -> list[str]:
    argv = [
        "--datasets", *args.datasets,
        "--sizes", *[str(s) for s in args.sizes],
        "--queries", str(args.queries),
        "--k", str(args.k),
        "--dim", str(args.dim),
        "--warmup", str(args.warmup),
        "--data-seed", str(args.data_seed),
        "--index-seed", str(args.index_seed),
        "--M", str(args.M),
        "--ef-construction", str(args.ef_construction),
        "--ef-search", str(args.ef_search),
        "--nlist", str(args.nlist),
        "--nprobe", str(args.nprobe),
        "--kmeans-iters", str(args.kmeans_iters),
        "--n-subquantizers", str(args.n_subquantizers),
        "--n-centroids", str(args.n_centroids),
        "--pq-kmeans-iters", str(args.pq_kmeans_iters),
        "--rerank-ks", *[str(v) for v in args.rerank_ks],
        "--n-tables", str(args.n_tables),
        "--hash-bits", str(args.hash_bits),
        "--probe", str(args.probe),
        "--bits-values", *[str(v) for v in args.bits_values],
        "--legacy-hnsw-max", str(args.legacy_hnsw_max),
    ]
    if args.include_hnsw:
        argv.append("--include-hnsw")
    return argv


def worker_main(argv=None) -> int:
    """Legacy baseline worker: runs the same workload with the package on sys.path."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.worker_out:
        parser.error("--worker-out is required in worker mode")
    payload = {"rows": [], "groups": {}}
    for dataset in args.datasets:
        for n in args.sizes:
            data, queries = make_dataset(dataset, n, args.dim, args.queries, args.data_seed)
            key = f"{dataset}:{n}"
            payload["groups"][key] = _group_hashes(data, queries)
            leg_hnsw = args.include_hnsw and n <= args.legacy_hnsw_max
            rows = _measure_group(
                data, queries, args, include_hnsw=leg_hnsw, fresh=False, native_allowed=False
            )
            for row in rows:
                row["dataset"] = dataset
                row["n"] = n
                payload["rows"].append(row)
            print(
                f"[legacy] {dataset:9s} n={n:7d} methods={len(rows)} "
                f"(hnsw={'yes' if leg_hnsw else 'no'})",
                flush=True,
            )
    with open(args.worker_out, "w", encoding="utf-8") as f:
        json.dump(payload, f)
    return 0


def _compare_results(a: dict, b: dict, atol=SCORE_ATOL, rtol=SCORE_RTOL) -> float:
    """Assert equal top-K ids and close scores; return max absolute score delta."""
    if len(a["ids"]) != len(b["ids"]):
        raise AssertionError(f"query count mismatch: {len(a['ids'])} vs {len(b['ids'])}")
    max_delta = 0.0
    for qi, (ids_a, ids_b) in enumerate(zip(a["ids"], b["ids"])):
        if ids_a != ids_b:
            raise AssertionError(f"query {qi}: ids differ: {ids_a} vs {ids_b}")
        scores_a = np.asarray(a["scores"][qi], dtype=np.float64)
        scores_b = np.asarray(b["scores"][qi], dtype=np.float64)
        if scores_a.shape != scores_b.shape:
            raise AssertionError(f"query {qi}: score length differs")
        if scores_a.size:
            delta = float(np.max(np.abs(scores_a - scores_b)))
            max_delta = max(max_delta, delta)
            if not np.allclose(scores_a, scores_b, atol=atol, rtol=rtol):
                raise AssertionError(
                    f"query {qi}: scores differ by {delta} (atol={atol}, rtol={rtol})"
                )
    return max_delta


def _recall_at_k(exact_ids, ann_ids, k: int) -> float:
    total = 0.0
    for e, a in zip(exact_ids, ann_ids):
        total += len(set(e[:k]) & set(a[:k])) / k
    return total / len(exact_ids)


def _strip_results(raw_rows: list[dict]) -> list[dict]:
    out = []
    for row in raw_rows:
        base = row["fallback"]
        out.append(
            {
                "dataset": row["dataset"],
                "n": row["n"],
                "method": row["method"],
                "config": row["config"],
                "build_s": round(row["build_s"], 5),
                "per_query_ms": round(base["per_query_ms"], 5),
                "per_query_ms_min": round(base["per_query_ms_min"], 5),
                "per_query_ms_max": round(base["per_query_ms_max"], 5),
            }
        )
    return out


def _read_committed_scale_hnsw(args) -> dict:
    """Committed pre-change HNSW timings (unchanged path at 100k), if matching."""
    defaults = (
        args.dim == DIM,
        args.k == K,
        args.queries == 100,
        args.data_seed == DATA_SEED,
        args.index_seed == HNSW_SEED,
        args.M == 16,
        args.ef_construction == 200,
        args.ef_search == 100,
    )
    if not all(defaults):
        return {}
    path = REPO_ROOT / "bench" / "results" / "scale.json"
    if not path.is_file():
        return {}
    with open(path, encoding="utf-8") as f:
        rows = json.load(f)
    out = {}
    for row in rows:
        out[(row["dataset"], row["n"])] = {
            "build_s": row["build_s"],
            "search_ms": row["ann_ms"],
            "source": "committed bench/results/scale.json (HNSW unchanged; not rebuilt in this run)",
        }
    return out


def _committed_hnsw_reference() -> list[dict]:
    path = REPO_ROOT / "bench" / "results" / "scale.json"
    if not path.is_file():
        return []
    with open(path, encoding="utf-8") as f:
        rows = json.load(f)
    return [
        {
            "dataset": r["dataset"],
            "n": r["n"],
            "build_s": r["build_s"],
            "ann_ms": r["ann_ms"],
            "recall": r["recall"],
            "source": "bench/results/scale.json",
        }
        for r in rows
        if r.get("n") in (10000, 100000)
    ]


def _write_plots(out_dir: Path, rows: list[dict]) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping plots", file=sys.stderr)
        return
    sizes = sorted({r["n"] for r in rows})
    if not sizes:
        return
    largest = sizes[-1]
    groups = [r for r in rows if r["n"] == largest]
    methods = list(dict.fromkeys(r["method"] for r in groups))
    datasets = list(dict.fromkeys(r["dataset"] for r in groups))

    fig, ax = plt.subplots(figsize=(12, 4.8))
    x = np.arange(len(methods))
    width = 0.8 / max(1, len(datasets))
    for di, dataset in enumerate(datasets):
        vals = []
        for method in methods:
            match = next(
                (r for r in groups if r["dataset"] == dataset and r["method"] == method),
                None,
            )
            vals.append(match["speedup_vs_legacy"] if match and match["speedup_vs_legacy"] else 0.0)
        offset = (di - (len(datasets) - 1) / 2) * width
        bars = ax.bar(x + offset, vals, width=width, label=dataset)
        for bar, value in zip(bars, vals):
            if value:
                ax.annotate(f"{value:.2f}x", (bar.get_x() + bar.get_width() / 2, value),
                            ha="center", va="bottom", fontsize=6, rotation=90)
    ax.axhline(1.0, color="black", linewidth=0.8, linestyle="--")
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("speedup vs pre-change legacy (x)")
    ax.set_title(
        f"Optimized vs pre-change legacy latency at n={largest} "
        f"(cosine, d={rows[0].get('dim', DIM)}, k={rows[0].get('k', K)}; >1 is faster)"
    )
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "optimization_speedup.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 4.8))
    native_vals = []
    for method in methods:
        match = next(
            (
                r
                for r in groups
                if r["method"] == method
                and r.get("native_uses_c")
                and r["native_vs_fallback"] is not None
            ),
            None,
        )
        native_vals.append(match["native_vs_fallback"] if match else 0.0)
    bars = ax.bar(x, native_vals, color="tab:green")
    for bar, value in zip(bars, native_vals):
        if value:
            ax.annotate(f"{value:.2f}x", (bar.get_x() + bar.get_width() / 2, value),
                        ha="center", va="bottom", fontsize=6, rotation=90)
    ax.axhline(1.0, color="black", linewidth=0.8, linestyle="--")
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("native / pure-NumPy latency (x)")
    ax.set_title(
        f"Native C helper ablation at n={largest} (native vs forced pure-NumPy fallback; "
        "only methods that call the helper; median of repeated sweeps)"
    )
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "optimization_native.png", dpi=150)
    plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="VectorForge optimization ablation benchmark")
    parser.add_argument("--out", default="bench/results", help="output directory")
    parser.add_argument("--datasets", nargs="+", default=["clustered", "gaussian"], choices=["clustered", "gaussian"])
    parser.add_argument("--sizes", type=int, nargs="+", default=[10000, 100000])
    parser.add_argument("--queries", type=int, default=100)
    parser.add_argument("--k", type=int, default=K)
    parser.add_argument("--dim", type=int, default=DIM)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--data-seed", type=int, default=DATA_SEED)
    parser.add_argument("--index-seed", type=int, default=HNSW_SEED)
    parser.add_argument("--M", type=int, default=16)
    parser.add_argument("--ef-construction", type=int, default=200)
    parser.add_argument("--ef-search", type=int, default=100)
    parser.add_argument("--nlist", type=int, default=64)
    parser.add_argument("--nprobe", type=int, default=8)
    parser.add_argument("--kmeans-iters", type=int, default=20)
    parser.add_argument("--n-subquantizers", type=int, default=16)
    parser.add_argument("--n-centroids", type=int, default=256)
    parser.add_argument("--pq-kmeans-iters", type=int, default=10)
    parser.add_argument("--rerank-ks", type=int, nargs="+", default=[0, 200])
    parser.add_argument("--n-tables", type=int, default=8)
    parser.add_argument("--hash-bits", type=int, default=8)
    parser.add_argument("--probe", type=int, default=1)
    parser.add_argument("--bits-values", type=int, nargs="+", default=[8, 4])
    parser.add_argument("--legacy-commit", default=LEGACY_COMMIT)
    parser.add_argument("--legacy-hnsw-max", type=int, default=10000)
    parser.add_argument("--include-hnsw", action="store_true", help="also measure unchanged HNSW (slow builds at 100k)")
    parser.add_argument("--skip-legacy", action="store_true", help="skip the git-archive legacy worker baseline")
    parser.add_argument("--worker-out", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--quick", action="store_true", help="tiny smoke run")
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.quick:
        args.sizes = [1000]
        args.queries = 30
        args.warmup = 2
        args.repeats = 1
        args.datasets = ["clustered"]
        args.nlist = min(args.nlist, 8)
        args.kmeans_iters = min(args.kmeans_iters, 8)
        args.n_subquantizers = min(args.n_subquantizers, 2)
        args.n_centroids = min(args.n_centroids, 8)
        args.pq_kmeans_iters = min(args.pq_kmeans_iters, 5)
        args.n_tables = min(args.n_tables, 4)
        args.hash_bits = min(args.hash_bits, 6)
        args.bits_values = [8, 4]
    if args.queries < 1:
        parser.error("--queries must be >= 1")
    if args.k < 0:
        parser.error("--k must be >= 0")
    if args.warmup < 0:
        parser.error("--warmup must be >= 0")
    if args.repeats < 1:
        parser.error("--repeats must be >= 1")
    if any(rk < 0 for rk in args.rerank_ks):
        parser.error("--rerank-ks must be >= 0")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    native_allowed = _native_allowed()
    native_status = _native.status() if _native is not None else {"available": False}

    legacy_raw = None
    legacy_error = None
    if not args.skip_legacy:
        with tempfile.TemporaryDirectory(prefix="vf_legacy_raw_") as tmp:
            raw_path = Path(tmp) / "legacy_raw.json"
            try:
                legacy_raw = _run_legacy_worker(args.legacy_commit, args, raw_path)
            except (OSError, subprocess.CalledProcessError, RuntimeError) as exc:
                legacy_error = str(exc)
                print(f"[legacy] unavailable ({exc}); continuing without pre-change rerun", file=sys.stderr, flush=True)
    else:
        legacy_error = "skipped by --skip-legacy"

    legacy_index = {}
    if legacy_raw is not None:
        for row in legacy_raw["rows"]:
            key = (row["dataset"], row["n"], row["method"])
            legacy_index[key] = {
                "build_s": row["build_s"],
                "per_query_ms": row["fallback"]["per_query_ms"],
                "ids": row["fallback"]["ids"],
                "scores": row["fallback"]["scores"],
            }
        _write_json(out_dir / "optimization_legacy.json", _strip_results(legacy_raw["rows"]))

    committed_hnsw = _read_committed_scale_hnsw(args)
    rows = []
    group_hashes = {}
    for dataset in args.datasets:
        for n in args.sizes:
            data, queries = make_dataset(dataset, n, args.dim, args.queries, args.data_seed)
            key = f"{dataset}:{n}"
            data_hashes = _group_hashes(data, queries)
            if legacy_raw is not None:
                legacy_hashes = legacy_raw["groups"].get(key)
                if legacy_hashes != data_hashes:
                    raise AssertionError(
                        f"{key}: legacy worker saw different data/queries hashes: "
                        f"{legacy_hashes} vs {data_hashes}"
                    )
            group_hashes[key] = data_hashes
            fresh_rows = _measure_group(
                data,
                queries,
                args,
                include_hnsw=args.include_hnsw,
                fresh=True,
                native_allowed=native_allowed,
            )
            for row in fresh_rows:
                row["dataset"] = dataset
                row["n"] = n
            truth_row = next(
                (r for r in fresh_rows if r["method"] == "exact_cosine"), None
            )
            truth_ids = None
            if truth_row is not None:
                best = truth_row["native"] or truth_row["fallback"]
                truth_ids = best["ids"]
            for row in fresh_rows:
                method = row["method"]
                fallback = row["fallback"]
                native = row["native"]
                optimized = native if native is not None else fallback
                max_native = None
                if native is not None:
                    max_native = _compare_results(fallback, native)
                legacy_row = legacy_index.get((dataset, n, method))
                max_legacy = None
                identical_legacy = None
                legacy_source = None
                legacy_ms = None
                build_s_legacy = None
                legacy_ids = None
                if legacy_row is not None:
                    max_legacy = _compare_results(optimized, legacy_row)
                    identical_legacy = True
                    legacy_source = f"rerun: git {args.legacy_commit} vectorforge"
                    legacy_ms = legacy_row["per_query_ms"]
                    build_s_legacy = legacy_row["build_s"]
                    legacy_ids = legacy_row["ids"]
                elif method == "hnsw" and (dataset, n) in committed_hnsw:
                    ref = committed_hnsw[(dataset, n)]
                    legacy_ms = ref["search_ms"]
                    build_s_legacy = ref["build_s"]
                    legacy_source = ref["source"]
                recall = None
                recall_legacy = None
                if method.startswith("exact_"):
                    recall = 1.0 if method == "exact_cosine" else None
                elif truth_ids is not None:
                    recall = _recall_at_k(truth_ids, optimized["ids"], args.k)
                    if legacy_ids is not None:
                        recall_legacy = _recall_at_k(truth_ids, legacy_ids, args.k)
                out = {
                    "dataset": dataset,
                    "n": n,
                    "method": method,
                    "config": row["config"],
                    "metric": row["engine_metric"],
                    "dim": args.dim,
                    "k": args.k,
                    "queries": args.queries,
                    "warmup": args.warmup,
                    "repeats": args.repeats,
                    "data_seed": args.data_seed,
                    "index_seed": args.index_seed,
                    "build_s_legacy": round(build_s_legacy, 5) if build_s_legacy is not None else None,
                    "build_s_optimized": round(row["build_s"], 5),
                    "legacy_ms": round(legacy_ms, 5) if legacy_ms is not None else None,
                    "fallback_ms": round(fallback["per_query_ms"], 5),
                    "native_ms": round(native["per_query_ms"], 5) if native is not None else None,
                    "optimized_ms": round(optimized["per_query_ms"], 5),
                    "optimized_min_ms": round(optimized["per_query_ms_min"], 5),
                    "optimized_max_ms": round(optimized["per_query_ms_max"], 5),
                    "native_vs_fallback": (
                        round(fallback["per_query_ms"] / native["per_query_ms"], 3)
                        if native is not None
                        else None
                    ),
                    "speedup_vs_legacy": (
                        round(legacy_ms / optimized["per_query_ms"], 3)
                        if legacy_ms is not None
                        else None
                    ),
                    "fallback_native_identical": True if native is not None else None,
                    "native_uses_c": _native_applicable(method, row["engine_metric"]),
                    "legacy_optimized_identical": identical_legacy,
                    "max_score_delta_native": max_native,
                    "max_score_delta_legacy": max_legacy,
                    "legacy_source": legacy_source,
                    "recall": round(recall, 5) if recall is not None else None,
                    "recall_legacy": round(recall_legacy, 5) if recall_legacy is not None else None,
                }
                rows.append(out)
                legacy_txt = f" legacy={legacy_ms:.3f}ms({legacy_ms / optimized['per_query_ms']:.2f}x)" if legacy_ms else ""
                native_txt = (
                    f" native={native['per_query_ms']:.3f}ms({fallback['per_query_ms'] / native['per_query_ms']:.2f}x vs fallback)"
                    if native is not None
                    else f" fallback={fallback['per_query_ms']:.3f}ms"
                )
                print(
                    f"[opt] {dataset:9s} n={n:7d} {method:16s} build={row['build_s']:7.3f}s"
                    f"{native_txt}{legacy_txt} recall={recall if recall is None else round(recall, 3)}"
                    f" ids_equal_legacy={identical_legacy}",
                    flush=True,
                )
    _write_json(out_dir / "optimization_scale.json", rows)
    _write_csv(out_dir / "optimization_scale.csv", rows)

    env = collect_environment()
    env.update(
        {
            "benchmark": "optimization_ablation",
            "protocol": {
                "metric": "cosine",
                "dim": args.dim,
                "k": args.k,
                "queries": args.queries,
                "warmup": args.warmup,
                "repeats": args.repeats,
                "data_seed": args.data_seed,
                "index_seed": args.index_seed,
                "datasets": args.datasets,
                "sizes": args.sizes,
                "score_tolerance": {"atol": SCORE_ATOL, "rtol": SCORE_RTOL},
            },
            "args": vars(args),
            "native": native_status,
            "native_available_for_benchmark": native_allowed,
            "build_command": "python3 -m vectorforge._native_build",
            "fallback_switch": "VECTORFORGE_DISABLE_NATIVE=1 (or omit the compiled helper)",
            "legacy": {
                "commit": args.legacy_commit,
                "ran": legacy_raw is not None,
                "rows": len(legacy_raw["rows"]) if legacy_raw is not None else 0,
                "error": legacy_error,
                "method": "git archive <commit> vectorforge + subprocess worker",
                "hnsw_100k": "committed bench/results/scale.json (unchanged HNSW not rebuilt)",
            },
            "dataset_hashes": group_hashes,
            "unchanged_hnsw_committed": _committed_hnsw_reference(),
            "protocol_note": (
                "Timings are medians of repeated full query sweeps after warm-up; "
                "legacy worker runs one sweep; fallback and native sweeps alternate order. "
                "Top-K ids are asserted identical between fallback/native and between "
                "optimized/legacy where a fresh legacy row exists; scores within tolerance. "
                "HNSW is unchanged; 100k legacy HNSW timing is committed old evidence."
            ),
        }
    )
    _write_json(out_dir / "optimization_environment.json", env)
    if not args.no_plots:
        _write_plots(out_dir, rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
