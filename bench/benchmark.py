"""Reproducible benchmarks for VectorForge.

Usage (from repository root):
    python -m bench.benchmark                 # full experiment (~5 min)
    python -m bench.benchmark --quick         # tiny smoke run
    python -m bench.benchmark --no-plots

Datasets (all synthetic, generated with fixed seeds):
    clustered : 64 Gaussian centers, points = center + 0.15 * N(0, I)
    gaussian  : i.i.d. N(0, I)  (harder: distances concentrate in high dim)

Protocol:
    * metric: cosine, dim: 128, K: 10, queries: 100 held-out samples from the
      same generative distribution.
    * warm-up: 5 unmeasured queries for both exact and ANN search.
    * recall@K = mean over queries of |exact top-K ∩ ann top-K| / K.
    * latency  = wall time of the query loop divided by number of queries.
    * speedup  = exact latency / ann latency.
    * build_s  = HNSW graph construction time (excludes data generation and
      vector insertion).
    * memory   = packed footprint: vectors (n * dim * 4) + HNSW adjacency
      (uint32 count + uint32 neighbour ids per list) + for cosine the
      normalised copy of the vectors (n * dim * 4).  Python object overheads
      are excluded; see DESIGN.md.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np

from vectorforge import VectorForge

K = 10
DIM = 128
DATA_SEED = 42
HNSW_SEED = 7
N_CENTERS = 64
NOISE = 0.15


def make_dataset(name: str, n: int, dim: int, nq: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    if name == "clustered":
        centers = rng.normal(size=(N_CENTERS, dim))
        labels = rng.integers(0, N_CENTERS, n + nq)
        data = centers[labels] + NOISE * rng.normal(size=(n + nq, dim))
    elif name == "gaussian":
        data = rng.normal(size=(n + nq, dim))
    else:
        raise ValueError(f"unknown dataset {name!r}")
    data = data.astype(np.float32)
    return data[:n], data[n:]


def recall_at_k(exact, ann, k: int) -> float:
    total = 0.0
    for e, a in zip(exact, ann):
        total += len({i for i, _ in e[:k]} & {i for i, _ in a[:k]}) / k
    return total / len(exact)


def measure_search(search_fn, queries: np.ndarray, k: int, warmup: int = 5) -> tuple[float, list]:
    for q in queries[:warmup]:
        search_fn(q, k)
    started = time.perf_counter()
    results = [search_fn(q, k) for q in queries]
    elapsed_ms = (time.perf_counter() - started) / len(queries) * 1000.0
    return elapsed_ms, results


def build_engine(
    data: np.ndarray,
    metric: str,
    M: int,
    ef_construction: int,
    ef_search: int,
    hnsw_seed: int = HNSW_SEED,
) -> tuple[VectorForge, float]:
    engine = VectorForge(data.shape[1], metric, M=M, ef_construction=ef_construction, ef_search=ef_search, seed=hnsw_seed)
    engine.add_batch((f"v{i}", data[i]) for i in range(len(data)))
    started = time.perf_counter()
    engine.build_index()
    build_s = time.perf_counter() - started
    return engine, build_s


def memory_report(engine: VectorForge) -> dict:
    vectors_bytes = len(engine) * engine.dim * 4
    index_bytes = engine._index.memory_bytes() if engine.has_index else 0
    return {
        "vectors_bytes": vectors_bytes,
        "index_bytes": index_bytes,
        "total_bytes": vectors_bytes + index_bytes,
    }


def run_scale(args, datasets, sizes, out_dir: Path) -> list[dict]:
    rows = []
    for name in datasets:
        for n in sizes:
            data, queries = make_dataset(name, n, args.dim, args.queries, args.data_seed)
            engine, build_s = build_engine(data, "cosine", args.M, args.ef_construction, args.ef_search, args.hnsw_seed)
            exact_ms, exact_res = measure_search(lambda q, k: engine.search_exact(q, k), queries, args.k)
            ann_ms, ann_res = measure_search(
                lambda q, k: engine.search_ann(q, k, ef_search=args.ef_search), queries, args.k
            )
            row = {
                "dataset": name,
                "n": n,
                "dim": args.dim,
                "metric": "cosine",
                "k": args.k,
                "queries": args.queries,
                "M": args.M,
                "ef_construction": args.ef_construction,
                "ef_search": args.ef_search,
                "data_seed": args.data_seed,
                "hnsw_seed": args.hnsw_seed,
                "build_s": round(build_s, 4),
                "exact_ms": round(exact_ms, 5),
                "ann_ms": round(ann_ms, 5),
                "speedup": round(exact_ms / ann_ms, 3),
                "recall": round(recall_at_k(exact_res, ann_res, args.k), 5),
                **memory_report(engine),
            }
            rows.append(row)
            print(
                f"[scale] {name:9s} n={n:7d} build={row['build_s']:7.2f}s "
                f"exact={row['exact_ms']:.3f}ms ann={row['ann_ms']:.3f}ms "
                f"speedup={row['speedup']:.2f}x recall={row['recall']:.4f}",
                flush=True,
            )
    _write_json(out_dir / "scale.json", rows)
    _write_csv(out_dir / "scale.csv", rows)
    return rows


def run_sweep_ef(args, datasets, out_dir: Path) -> list[dict]:
    rows = []
    for name in datasets:
        data, queries = make_dataset(name, args.sweep_size, args.dim, args.queries, args.data_seed)
        engine, build_s = build_engine(data, "cosine", args.M, args.ef_construction, args.ef_search, args.hnsw_seed)
        exact_ms, exact_res = measure_search(lambda q, k: engine.search_exact(q, k), queries, args.k)
        for ef in args.ef_values:
            ann_ms, ann_res = measure_search(
                lambda q, k, ef=ef: engine.search_ann(q, k, ef_search=ef), queries, args.k
            )
            row = {
                "dataset": name,
                "n": args.sweep_size,
                "dim": args.dim,
                "metric": "cosine",
                "k": args.k,
                "queries": args.queries,
                "M": args.M,
                "ef_construction": args.ef_construction,
                "ef_search": ef,
                "data_seed": args.data_seed,
                "hnsw_seed": args.hnsw_seed,
                "build_s": round(build_s, 4),
                "exact_ms": round(exact_ms, 5),
                "ann_ms": round(ann_ms, 5),
                "speedup": round(exact_ms / ann_ms, 3),
                "recall": round(recall_at_k(exact_res, ann_res, args.k), 5),
                **memory_report(engine),
            }
            rows.append(row)
            print(
                f"[sweep ef] {name:9s} ef={ef:4d} recall={row['recall']:.4f} "
                f"ann={row['ann_ms']:.3f}ms speedup={row['speedup']:.2f}x",
                flush=True,
            )
    _write_json(out_dir / "sweep_ef.json", rows)
    _write_csv(out_dir / "sweep_ef.csv", rows)
    return rows


def run_sweep_M(args, dataset: str, out_dir: Path) -> list[dict]:
    rows = []
    data, queries = make_dataset(dataset, args.sweep_size, args.dim, args.queries, args.data_seed)
    for M in args.M_values:
        engine, build_s = build_engine(data, "cosine", M, args.ef_construction, args.ef_search, args.hnsw_seed)
        exact_ms, exact_res = measure_search(lambda q, k: engine.search_exact(q, k), queries, args.k)
        ann_ms, ann_res = measure_search(
            lambda q, k: engine.search_ann(q, k, ef_search=args.ef_search), queries, args.k
        )
        row = {
            "dataset": dataset,
            "n": args.sweep_size,
            "dim": args.dim,
            "metric": "cosine",
            "k": args.k,
            "queries": args.queries,
            "M": M,
            "ef_construction": args.ef_construction,
            "ef_search": args.ef_search,
            "data_seed": args.data_seed,
            "hnsw_seed": args.hnsw_seed,
            "build_s": round(build_s, 4),
            "exact_ms": round(exact_ms, 5),
            "ann_ms": round(ann_ms, 5),
            "speedup": round(exact_ms / ann_ms, 3),
            "recall": round(recall_at_k(exact_res, ann_res, args.k), 5),
            "edges": engine._index.edge_count(),
            "max_level": engine._index.max_level,
            **memory_report(engine),
        }
        rows.append(row)
        print(
            f"[sweep M] {dataset:9s} M={M:3d} build={row['build_s']:6.2f}s recall={row['recall']:.4f} "
            f"ann={row['ann_ms']:.3f}ms memory={row['index_bytes'] / 1e6:.1f}MB",
            flush=True,
        )
    _write_json(out_dir / "sweep_M.json", rows)
    _write_csv(out_dir / "sweep_M.csv", rows)
    return rows


def run_sweep_efc(args, dataset: str, out_dir: Path) -> list[dict]:
    rows = []
    data, queries = make_dataset(dataset, args.sweep_size, args.dim, args.queries, args.data_seed)
    for efc in args.efc_values:
        engine, build_s = build_engine(data, "cosine", args.M, efc, args.ef_search, args.hnsw_seed)
        exact_ms, exact_res = measure_search(lambda q, k: engine.search_exact(q, k), queries, args.k)
        ann_ms, ann_res = measure_search(
            lambda q, k: engine.search_ann(q, k, ef_search=args.ef_search), queries, args.k
        )
        row = {
            "dataset": dataset,
            "n": args.sweep_size,
            "dim": args.dim,
            "metric": "cosine",
            "k": args.k,
            "queries": args.queries,
            "M": args.M,
            "ef_construction": efc,
            "ef_search": args.ef_search,
            "data_seed": args.data_seed,
            "hnsw_seed": args.hnsw_seed,
            "build_s": round(build_s, 4),
            "exact_ms": round(exact_ms, 5),
            "ann_ms": round(ann_ms, 5),
            "speedup": round(exact_ms / ann_ms, 3),
            "recall": round(recall_at_k(exact_res, ann_res, args.k), 5),
            **memory_report(engine),
        }
        rows.append(row)
        print(
            f"[sweep efc] {dataset:9s} efc={efc:4d} build={row['build_s']:6.2f}s recall={row['recall']:.4f} "
            f"ann={row['ann_ms']:.3f}ms",
            flush=True,
        )
    _write_json(out_dir / "sweep_ef_construction.json", rows)
    _write_csv(out_dir / "sweep_ef_construction.csv", rows)
    return rows


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def collect_environment() -> dict:
    cpu = None
    try:
        cpu = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, timeout=5
        ).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        pass
    return {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or None,
        "cpu": cpu,
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "dataset": {"dim": DIM, "metric": "cosine", "k": K, "data_seed": DATA_SEED, "hnsw_seed": HNSW_SEED,
                    "cluster_centers": N_CENTERS, "cluster_noise": NOISE},
    }


def make_plots(out_dir: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping plots", file=sys.stderr)
        return

    scale = _read_json(out_dir / "scale.json")
    sweep_ef = _read_json(out_dir / "sweep_ef.json")
    sweep_M = _read_json(out_dir / "sweep_M.json")
    sweep_efc = _read_json(out_dir / "sweep_ef_construction.json")

    # 1. recall vs latency for the ef sweep (one line per dataset)
    if sweep_ef:
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        for name in dict.fromkeys(r["dataset"] for r in sweep_ef):
            rows = [r for r in sweep_ef if r["dataset"] == name]
            ax.plot([r["ann_ms"] for r in rows], [r["recall"] for r in rows], marker="o", label=name)
            for i, r in enumerate(rows):
                offset = (4, 4) if i % 2 == 0 else (4, -11)
                ax.annotate(f"ef={r['ef_search']}", (r["ann_ms"], r["recall"]),
                            textcoords="offset points", xytext=offset, fontsize=7)
        ax.set_xlabel("ANN query latency (ms)")
        ax.set_ylabel("Recall@10")
        ax.set_title(f"Recall vs latency (n={sweep_ef[0]['n']}, d={sweep_ef[0]['dim']}, cosine)")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / "recall_vs_latency.png", dpi=150)
        plt.close(fig)

    # 2. scaling: build time and query latency vs N
    if scale:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        for name in dict.fromkeys(r["dataset"] for r in scale):
            rows = sorted([r for r in scale if r["dataset"] == name], key=lambda r: r["n"])
            ns = [r["n"] for r in rows]
            axes[0].plot(ns, [r["build_s"] for r in rows], marker="o", label=name)
            axes[1].plot(ns, [r["ann_ms"] for r in rows], marker="o", label=f"{name} (HNSW)")
            axes[1].plot(ns, [r["exact_ms"] for r in rows], marker="s", linestyle="--", label=f"{name} (exact)")
        axes[0].set_xscale("log")
        axes[0].set_yscale("log")
        axes[0].set_xlabel("vectors (n)")
        axes[0].set_ylabel("HNSW build time (s)")
        axes[0].set_title("Index construction time vs n")
        axes[0].grid(True, which="both", alpha=0.3)
        axes[0].legend()
        axes[1].set_xscale("log")
        axes[1].set_yscale("log")
        axes[1].set_xlabel("vectors (n)")
        axes[1].set_ylabel("query latency (ms)")
        axes[1].set_title("Query latency vs n")
        axes[1].grid(True, which="both", alpha=0.3)
        axes[1].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out_dir / "scaling.png", dpi=150)
        plt.close(fig)

    # 3. construction sweeps: recall vs memory (M) and build time vs recall (ef_construction)
    if sweep_M or sweep_efc:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        if sweep_M:
            rows = sorted(sweep_M, key=lambda r: r["M"])
            ax = axes[0]
            ax.plot([r["index_bytes"] / 1e6 for r in rows], [r["recall"] for r in rows], marker="o", color="tab:blue")
            for i, r in enumerate(rows):
                offset = (4, 4) if i % 2 == 0 else (4, -11)
                ax.annotate(f"M={r['M']}", (r["index_bytes"] / 1e6, r["recall"]),
                            textcoords="offset points", xytext=offset, fontsize=8)
            ax.set_xlabel("index memory (MB, packed estimate)")
            ax.set_ylabel("Recall@10")
            ax.set_title(f"M sweep (n={sweep_M[0]['n']}, efc={sweep_M[0]['ef_construction']}, ef={sweep_M[0]['ef_search']})")
            ax.grid(True, alpha=0.3)
        if sweep_efc:
            rows = sorted(sweep_efc, key=lambda r: r["ef_construction"])
            ax = axes[1]
            ax.plot([r["recall"] for r in rows], [r["build_s"] for r in rows], marker="o", color="tab:orange")
            for i, r in enumerate(rows):
                offset = (4, 4) if i % 2 == 0 else (4, -11)
                ax.annotate(f"efc={r['ef_construction']}", (r["recall"], r["build_s"]),
                            textcoords="offset points", xytext=offset, fontsize=8)
            ax.set_xlabel("Recall@10")
            ax.set_ylabel("HNSW build time (s)")
            ax.set_title(f"ef_construction sweep (n={sweep_efc[0]['n']}, M={sweep_efc[0]['M']}, ef={sweep_efc[0]['ef_search']})")
            ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_dir / "construction_sweeps.png", dpi=150)
        plt.close(fig)


def _read_json(path: Path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="VectorForge benchmark suite")
    parser.add_argument("--out", default="bench/results", help="output directory (default bench/results)")
    parser.add_argument("--sizes", type=int, nargs="+", default=[1000, 10000, 100000])
    parser.add_argument("--sweep-size", type=int, default=10000)
    parser.add_argument("--dim", type=int, default=DIM)
    parser.add_argument("--queries", type=int, default=100)
    parser.add_argument("--k", type=int, default=K)
    parser.add_argument("--M", type=int, default=16)
    parser.add_argument("--ef-construction", type=int, default=200)
    parser.add_argument("--ef-search", type=int, default=100)
    parser.add_argument("--ef-values", type=int, nargs="+", default=[10, 20, 40, 80, 160, 320])
    parser.add_argument("--M-values", type=int, nargs="+", default=[4, 8, 16, 32])
    parser.add_argument("--efc-values", type=int, nargs="+", default=[50, 100, 200, 400])
    parser.add_argument("--datasets", nargs="+", default=["clustered", "gaussian"], choices=["clustered", "gaussian"])
    parser.add_argument("--data-seed", type=int, default=DATA_SEED)
    parser.add_argument("--hnsw-seed", type=int, default=HNSW_SEED)
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--quick", action="store_true", help="tiny sizes for a quick smoke test")
    args = parser.parse_args(argv)

    if args.quick:
        args.sizes = [300, 1000]
        args.sweep_size = 500
        args.queries = 20
        args.efc_values = [40, 80]
        args.M_values = [4, 8]
        args.ef_values = [10, 40]

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_json(out_dir / "environment.json", {**collect_environment(), "args": vars(args)})

    run_scale(args, args.datasets, args.sizes, out_dir)
    run_sweep_ef(args, args.datasets, out_dir)
    hard = "gaussian" if "gaussian" in args.datasets else args.datasets[-1]
    run_sweep_M(args, hard, out_dir)
    run_sweep_efc(args, hard, out_dir)

    if not args.no_plots:
        make_plots(out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
