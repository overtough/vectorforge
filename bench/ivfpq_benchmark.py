"""Reproducible benchmarks for IVF-PQ (IVF coarse quantizer + residual PQ).

Run from the repository root:
    python3 -m bench.ivfpq_benchmark            # full run (about 1 minute)
    python3 -m bench.ivfpq_benchmark --quick    # tiny smoke run

Protocol matches bench/benchmark.py (same datasets, seeds, queries, metric):
cosine, 128-d, K=10, 100 held-out queries, 5 warm-up queries, data seed 42,
index seed 7.  Main IVF-PQ config: nlist=64, nprobe=8, n_subquantizers=16,
n_centroids=256, kmeans_iters=20, pq_kmeans_iters=10.

Outputs (in --out, default bench/results):
    ivfpq_scale.{json,csv}                build / latency / recall / memory
    ivfpq_sweep_nprobe.{json,csv}         nprobe recall-latency trade-off
    ivfpq_sweep_rerank.{json,csv}         rerank_k recall-latency trade-off
    ivfpq_sweep_subquantizers.{json,csv}  code size vs recall
    ivfpq_sweep_centroids.{json,csv}      codebook size vs recall
    ivfpq_recall_vs_latency.png, ivfpq_scaling.png, ivfpq_sweeps.png,
    ivfpq_rerank.png
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

from vectorforge import VectorForge

from bench.benchmark import (
    DATA_SEED,
    DIM,
    K,
    _write_csv,
    _write_json,
    make_dataset,
    measure_search,
    recall_at_k,
)

INDEX_SEED = 7


def _build(data, args, nlist, nprobe, n_sub, n_cent):
    engine = VectorForge(args.dim, "cosine", seed=args.index_seed)
    engine.add_batch((f"v{i}", data[i]) for i in range(len(data)))
    started = time.perf_counter()
    index = engine.build_index(
        "ivf_pq",
        nlist=nlist,
        nprobe=nprobe,
        n_subquantizers=n_sub,
        n_centroids=n_cent,
        kmeans_iters=args.kmeans_iters,
        pq_kmeans_iters=args.pq_kmeans_iters,
    )
    build_s = time.perf_counter() - started
    return engine, index, build_s


def _memory(engine: VectorForge, index) -> dict:
    vectors_bytes = len(engine) * engine.dim * 4
    index_bytes = index.memory_bytes()
    vector_bytes_per_row = engine.dim * 4
    code_bytes_per_row = index.codes.shape[1] * index.codes.dtype.itemsize if len(index.codes) else 0
    return {
        "vectors_bytes": vectors_bytes,
        "index_bytes": index_bytes,
        "total_bytes": vectors_bytes + index_bytes,
        "codes_bytes": index.codes_bytes(),
        "codebook_bytes": index.codebook_bytes(),
        "code_bytes_per_vector": code_bytes_per_row,
        "compression_vs_raw_vectors": (
            round(vector_bytes_per_row / code_bytes_per_row, 2) if code_bytes_per_row else None
        ),
    }


def _row(args, name, n, index, build_s, nprobe, payload):
    return {
        "dataset": name,
        "n": n,
        "dim": args.dim,
        "metric": "cosine",
        "k": args.k,
        "queries": args.queries,
        "index": "ivf_pq",
        "nlist": args.nlist if "nlist" not in payload else payload["nlist"],
        "clusters": index.meta()["clusters"],
        "nprobe": nprobe,
        "n_subquantizers": index.n_subquantizers,
        "n_centroids": index.n_centroids,
        "kmeans_iters": args.kmeans_iters,
        "pq_kmeans_iters": args.pq_kmeans_iters,
        "data_seed": args.data_seed,
        "index_seed": args.index_seed,
        "build_s": round(build_s, 4),
        "exact_ms": payload["exact_ms"],
        "ann_ms": payload["ann_ms"],
        "speedup": round(payload["exact_ms"] / payload["ann_ms"], 3),
        "recall": payload["recall"],
    }


def run_scale(args, datasets, sizes, out_dir: Path) -> list[dict]:
    rows = []
    for name in datasets:
        for n in sizes:
            data, queries = make_dataset(name, n, args.dim, args.queries, args.data_seed)
            engine, index, build_s = _build(
                data, args, args.nlist, args.nprobe, args.n_subquantizers, args.n_centroids
            )
            exact_ms, exact_res = measure_search(lambda q, k: engine.search_exact(q, k), queries, args.k)
            ann_ms, ann_res = measure_search(
                lambda q, k: engine.search_ann(q, k, nprobe=args.nprobe), queries, args.k
            )
            row = _row(
                args, name, n, index, build_s, args.nprobe,
                {
                    "exact_ms": round(exact_ms, 5),
                    "ann_ms": round(ann_ms, 5),
                    "recall": round(recall_at_k(exact_res, ann_res, args.k), 5),
                    "nlist": args.nlist,
                },
            )
            row.update(_memory(engine, index))
            rows.append(row)
            print(
                f"[ivfpq scale] {name:9s} n={n:7d} build={row['build_s']:7.2f}s "
                f"exact={row['exact_ms']:.3f}ms pq={row['ann_ms']:.3f}ms "
                f"speedup={row['speedup']:.2f}x recall={row['recall']:.4f} "
                f"idx={row['index_bytes'] / 1e6:.2f}MB compression={row['compression_vs_raw_vectors']}x",
                flush=True,
            )
    _write_json(out_dir / "ivfpq_scale.json", rows)
    _write_csv(out_dir / "ivfpq_scale.csv", rows)
    return rows


def run_sweep_nprobe(args, datasets, out_dir: Path) -> list[dict]:
    rows = []
    for name in datasets:
        data, queries = make_dataset(name, args.sweep_size, args.dim, args.queries, args.data_seed)
        engine, index, build_s = _build(
            data, args, args.nlist, args.nprobe, args.n_subquantizers, args.n_centroids
        )
        exact_ms, exact_res = measure_search(lambda q, k: engine.search_exact(q, k), queries, args.k)
        for probe in args.nprobe_values:
            ann_ms, ann_res = measure_search(
                lambda q, k, p=probe: engine.search_ann(q, k, nprobe=p), queries, args.k
            )
            row = _row(
                args, name, args.sweep_size, index, build_s, probe,
                {
                    "exact_ms": round(exact_ms, 5),
                    "ann_ms": round(ann_ms, 5),
                    "recall": round(recall_at_k(exact_res, ann_res, args.k), 5),
                    "nlist": args.nlist,
                },
            )
            row.update(_memory(engine, index))
            rows.append(row)
            print(
                f"[ivfpq nprobe] {name:9s} nprobe={probe:3d} recall={row['recall']:.4f} "
                f"ann={row['ann_ms']:.3f}ms speedup={row['speedup']:.2f}x",
                flush=True,
            )
    _write_json(out_dir / "ivfpq_sweep_nprobe.json", rows)
    _write_csv(out_dir / "ivfpq_sweep_nprobe.csv", rows)
    return rows


def run_sweep_subquantizers(args, dataset: str, out_dir: Path) -> list[dict]:
    rows = []
    data, queries = make_dataset(dataset, args.sweep_size, args.dim, args.queries, args.data_seed)
    for n_sub in args.n_subquantizers_values:
        engine, index, build_s = _build(
            data, args, args.nlist, args.nprobe, n_sub, args.n_centroids
        )
        exact_ms, exact_res = measure_search(lambda q, k: engine.search_exact(q, k), queries, args.k)
        ann_ms, ann_res = measure_search(
            lambda q, k: engine.search_ann(q, k, nprobe=args.nprobe), queries, args.k
        )
        row = _row(
            args, dataset, args.sweep_size, index, build_s, args.nprobe,
            {
                "exact_ms": round(exact_ms, 5),
                "ann_ms": round(ann_ms, 5),
                "recall": round(recall_at_k(exact_res, ann_res, args.k), 5),
                "nlist": args.nlist,
            },
        )
        row.update(_memory(engine, index))
        rows.append(row)
        print(
            f"[ivfpq subquantizers] {dataset:9s} M={n_sub:3d} build={row['build_s']:6.2f}s "
            f"recall={row['recall']:.4f} ann={row['ann_ms']:.3f}ms "
            f"codes={row['codes_bytes'] / 1e3:.0f}KB compression={row['compression_vs_raw_vectors']}x",
            flush=True,
        )
    _write_json(out_dir / "ivfpq_sweep_subquantizers.json", rows)
    _write_csv(out_dir / "ivfpq_sweep_subquantizers.csv", rows)
    return rows


def run_sweep_rerank(args, datasets, out_dir: Path) -> list[dict]:
    """Sweep rerank_k at the sweep size: build once per dataset, override rerank_k per query."""
    rows = []
    for name in datasets:
        data, queries = make_dataset(name, args.sweep_size, args.dim, args.queries, args.data_seed)
        engine, index, build_s = _build(
            data, args, args.nlist, args.nprobe, args.n_subquantizers, args.n_centroids
        )
        exact_ms, exact_res = measure_search(lambda q, k: engine.search_exact(q, k), queries, args.k)
        for rk in args.rerank_k_values:
            ann_ms, ann_res = measure_search(
                lambda q, k, rk=rk: engine.search_ann(q, k, nprobe=args.nprobe, rerank_k=rk),
                queries,
                args.k,
            )
            row = _row(
                args, name, args.sweep_size, index, build_s, args.nprobe,
                {
                    "exact_ms": round(exact_ms, 5),
                    "ann_ms": round(ann_ms, 5),
                    "recall": round(recall_at_k(exact_res, ann_res, args.k), 5),
                    "nlist": args.nlist,
                },
            )
            row["rerank_k"] = rk
            row.update(_memory(engine, index))
            rows.append(row)
            print(
                f"[ivfpq rerank] {name:9s} rerank_k={rk:3d} recall={row['recall']:.4f} "
                f"ann={row['ann_ms']:.3f}ms speedup={row['speedup']:.2f}x",
                flush=True,
            )
    _write_json(out_dir / "ivfpq_sweep_rerank.json", rows)
    _write_csv(out_dir / "ivfpq_sweep_rerank.csv", rows)
    return rows


def run_sweep_centroids(args, dataset: str, out_dir: Path) -> list[dict]:
    rows = []
    data, queries = make_dataset(dataset, args.sweep_size, args.dim, args.queries, args.data_seed)
    for n_cent in args.n_centroids_values:
        engine, index, build_s = _build(
            data, args, args.nlist, args.nprobe, args.n_subquantizers, n_cent
        )
        exact_ms, exact_res = measure_search(lambda q, k: engine.search_exact(q, k), queries, args.k)
        ann_ms, ann_res = measure_search(
            lambda q, k: engine.search_ann(q, k, nprobe=args.nprobe), queries, args.k
        )
        row = _row(
            args, dataset, args.sweep_size, index, build_s, args.nprobe,
            {
                "exact_ms": round(exact_ms, 5),
                "ann_ms": round(ann_ms, 5),
                "recall": round(recall_at_k(exact_res, ann_res, args.k), 5),
                "nlist": args.nlist,
            },
        )
        row.update(_memory(engine, index))
        rows.append(row)
        print(
            f"[ivfpq centroids] {dataset:9s} ksub={n_cent:3d} build={row['build_s']:6.2f}s "
            f"recall={row['recall']:.4f} ann={row['ann_ms']:.3f}ms "
            f"codebook={row['codebook_bytes'] / 1e3:.1f}KB",
            flush=True,
        )
    _write_json(out_dir / "ivfpq_sweep_centroids.json", rows)
    _write_csv(out_dir / "ivfpq_sweep_centroids.csv", rows)
    return rows


def _read_json(path: Path):
    import json

    with open(path, encoding="utf-8") as f:
        return json.load(f)


def make_plots(out_dir: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping plots")
        return

    sweep_nprobe = _read_json(out_dir / "ivfpq_sweep_nprobe.json")
    scale = _read_json(out_dir / "ivfpq_scale.json")
    sweep_sub = _read_json(out_dir / "ivfpq_sweep_subquantizers.json")
    sweep_cent = _read_json(out_dir / "ivfpq_sweep_centroids.json")
    rerank_path = out_dir / "ivfpq_sweep_rerank.json"
    sweep_rerank = _read_json(rerank_path) if rerank_path.exists() else []

    if sweep_nprobe:
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        for name in dict.fromkeys(r["dataset"] for r in sweep_nprobe):
            rows = [r for r in sweep_nprobe if r["dataset"] == name]
            ax.plot([r["ann_ms"] for r in rows], [r["recall"] for r in rows], marker="o", label=name)
            for i, r in enumerate(rows):
                last = i == len(rows) - 1
                offset = (-6, 6) if last else ((4, 4) if i % 2 == 0 else (4, -11))
                ax.annotate(f"nprobe={r['nprobe']}", (r["ann_ms"], r["recall"]),
                            textcoords="offset points", xytext=offset,
                            ha="right" if last else "left", fontsize=7)
        ax.set_xlabel("IVF-PQ query latency (ms)")
        ax.set_ylabel("Recall@10")
        ax.set_title(
            f"IVF-PQ recall vs latency (n={sweep_nprobe[0]['n']}, nlist={sweep_nprobe[0]['nlist']}, M={sweep_nprobe[0]['n_subquantizers']}, ksub={sweep_nprobe[0]['n_centroids']})"
        )
        ax.grid(True, alpha=0.3)
        ax.legend()
        ax.margins(x=0.1)
        fig.tight_layout()
        fig.savefig(out_dir / "ivfpq_recall_vs_latency.png", dpi=150)
        plt.close(fig)

    if scale:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        for name in dict.fromkeys(r["dataset"] for r in scale):
            rows = sorted([r for r in scale if r["dataset"] == name], key=lambda r: r["n"])
            ns = [r["n"] for r in rows]
            axes[0].plot(ns, [r["build_s"] for r in rows], marker="o", label=name)
            axes[1].plot(ns, [r["ann_ms"] for r in rows], marker="o", label=f"{name} (IVF-PQ)")
            axes[1].plot(ns, [r["exact_ms"] for r in rows], marker="s", linestyle="--", label=f"{name} (exact)")
        axes[0].set_xscale("log")
        axes[0].set_yscale("log")
        axes[0].set_xlabel("vectors (n)")
        axes[0].set_ylabel("IVF-PQ build time (s)")
        axes[0].set_title("IVF-PQ build time vs n")
        axes[0].grid(True, which="both", alpha=0.3)
        axes[0].legend()
        axes[1].set_xscale("log")
        axes[1].set_yscale("log")
        axes[1].set_xlabel("vectors (n)")
        axes[1].set_ylabel("query latency (ms)")
        axes[1].set_title("IVF-PQ query latency vs n")
        axes[1].grid(True, which="both", alpha=0.3)
        axes[1].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out_dir / "ivfpq_scaling.png", dpi=150)
        plt.close(fig)

    if sweep_sub or sweep_cent:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        if sweep_sub:
            rows = sorted(sweep_sub, key=lambda r: r["n_subquantizers"])
            ax = axes[0]
            ax.plot([r["code_bytes_per_vector"] for r in rows], [r["recall"] for r in rows],
                    marker="o", color="teal")
            for i, r in enumerate(rows):
                last = i == len(rows) - 1
                offset = (-6, -16) if last else ((4, 4) if i % 2 == 0 else (4, -11))
                ax.annotate(
                    f"M={r['n_subquantizers']}\n({r['code_bytes_per_vector']}B, {r['compression_vs_raw_vectors']}x)",
                    (r["code_bytes_per_vector"], r["recall"]),
                    textcoords="offset points", xytext=offset,
                    ha="right" if last else "left", fontsize=7,
                )
            ax.set_xlabel("PQ code bytes per vector")
            ax.set_ylabel("Recall@10")
            ax.set_title(f"PQ subquantizer sweep ({sweep_sub[0]['dataset']}, n={sweep_sub[0]['n']}, nprobe={sweep_sub[0]['nprobe']})")
            ax.grid(True, alpha=0.3)
            ax.margins(x=0.15)
            ax.margins(y=0.12)
        if sweep_cent:
            rows = sorted(sweep_cent, key=lambda r: r["n_centroids"])
            ax = axes[1]
            ax.plot([r["codebook_bytes"] / 1e3 for r in rows], [r["recall"] for r in rows],
                    marker="o", color="tab:orange")
            for i, r in enumerate(rows):
                last = i == len(rows) - 1
                offset = (-6, -16) if last else ((4, 4) if i % 2 == 0 else (4, -11))
                ax.annotate(f"ksub={r['n_centroids']}", (r["codebook_bytes"] / 1e3, r["recall"]),
                            textcoords="offset points", xytext=offset,
                            ha="right" if last else "left", fontsize=7)
            ax.set_xlabel("PQ codebook memory (KB)")
            ax.set_ylabel("Recall@10")
            ax.set_title(f"PQ centroid sweep ({sweep_cent[0]['dataset']}, n={sweep_cent[0]['n']}, nprobe={sweep_cent[0]['nprobe']})")
            ax.grid(True, alpha=0.3)
            ax.margins(x=0.15)
            ax.margins(y=0.12)
        fig.tight_layout()
        fig.savefig(out_dir / "ivfpq_sweeps.png", dpi=150)
        plt.close(fig)

    if sweep_rerank:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        for name in dict.fromkeys(r["dataset"] for r in sweep_rerank):
            rows = sorted(
                [r for r in sweep_rerank if r["dataset"] == name], key=lambda r: r["rerank_k"]
            )
            rks = [r["rerank_k"] for r in rows]
            axes[0].plot(rks, [r["recall"] for r in rows], marker="o", label=name)
            axes[1].plot(rks, [r["ann_ms"] for r in rows], marker="o", label=name)
            for r in rows:
                axes[0].annotate(
                    f"{r['recall']:.3f}", (r["rerank_k"], r["recall"]),
                    textcoords="offset points", xytext=(4, 4), fontsize=7,
                )
        axes[0].set_xlabel("rerank_k (top max(k, rerank_k) ADC candidates rescored exactly)")
        axes[0].set_ylabel("Recall@10")
        axes[0].set_title(
            f"IVF-PQ exact rerank recall (n={sweep_rerank[0]['n']}, nprobe={sweep_rerank[0]['nprobe']})"
        )
        axes[0].set_ylim(0.0, 1.05)
        axes[0].grid(True, alpha=0.3)
        axes[0].legend()
        axes[1].set_xlabel("rerank_k")
        axes[1].set_ylabel("IVF-PQ query latency (ms)")
        axes[1].set_title("IVF-PQ exact rerank latency")
        axes[1].grid(True, alpha=0.3)
        axes[1].legend()
        fig.tight_layout()
        fig.savefig(out_dir / "ivfpq_rerank.png", dpi=150)
        plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="VectorForge IVF-PQ benchmarks")
    parser.add_argument("--out", default="bench/results")
    parser.add_argument("--sizes", type=int, nargs="+", default=[1000, 10000, 100000])
    parser.add_argument("--sweep-size", type=int, default=10000)
    parser.add_argument("--dim", type=int, default=DIM)
    parser.add_argument("--queries", type=int, default=100)
    parser.add_argument("--k", type=int, default=K)
    parser.add_argument("--nlist", type=int, default=64)
    parser.add_argument("--nprobe", type=int, default=8)
    parser.add_argument("--n-subquantizers", type=int, default=16)
    parser.add_argument("--n-centroids", type=int, default=256)
    parser.add_argument("--kmeans-iters", type=int, default=20)
    parser.add_argument("--pq-kmeans-iters", type=int, default=10)
    parser.add_argument("--data-seed", type=int, default=DATA_SEED)
    parser.add_argument("--index-seed", type=int, default=INDEX_SEED)
    parser.add_argument("--nprobe-values", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64])
    parser.add_argument("--rerank-k-values", type=int, nargs="+", default=[0, 50, 200])
    parser.add_argument("--n-subquantizers-values", type=int, nargs="+", default=[8, 16, 32])
    parser.add_argument("--n-centroids-values", type=int, nargs="+", default=[16, 64, 256])
    parser.add_argument("--datasets", nargs="+", default=["clustered", "gaussian"], choices=["clustered", "gaussian"])
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args(argv)

    if args.quick:
        args.sizes = [300, 1000]
        args.sweep_size = 500
        args.queries = 20
        args.nlist = 8
        args.nprobe = 2
        args.n_subquantizers = 4
        args.n_centroids = 16
        args.kmeans_iters = 10
        args.pq_kmeans_iters = 5
        args.nprobe_values = [1, 2, 4, 8]
        args.rerank_k_values = [0, 5, 20]
        args.n_subquantizers_values = [4, 8]
        args.n_centroids_values = [4, 16]

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_scale(args, args.datasets, args.sizes, out_dir)
    run_sweep_nprobe(args, args.datasets, out_dir)
    run_sweep_rerank(args, args.datasets, out_dir)
    hard = "gaussian" if "gaussian" in args.datasets else args.datasets[-1]
    run_sweep_subquantizers(args, hard, out_dir)
    run_sweep_centroids(args, hard, out_dir)
    if not args.no_plots:
        make_plots(out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
