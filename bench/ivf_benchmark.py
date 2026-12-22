"""Reproducible benchmarks for the IVF-Flat index (second ANN algorithm).

Run from the repository root:
    python3 -m bench.ivf_benchmark            # full run (about 1-2 minutes)
    python3 -m bench.ivf_benchmark --quick    # tiny smoke run

Protocol matches bench/benchmark.py (same datasets, seeds, queries, metrics):
cosine, 128-d, K=10, 100 held-out queries, 5 warm-up queries, data seed 42,
index seed 7.  Main IVF configuration: nlist=64, nprobe=8, kmeans_iters=20.

Outputs (in --out, default bench/results):
    ivf_scale.{json,csv}              build time / latency / recall / memory
    ivf_sweep_nprobe.{json,csv}       recall-latency trade-off at sweep-size
    ivf_sweep_nlist.{json,csv}        memory/build cost vs recall at sweep-size
    ivf_recall_vs_latency.png
    ivf_scaling.png
    ivf_sweeps.png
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


def _build(data, args, nlist: int, nprobe: int):
    engine = VectorForge(args.dim, "cosine", seed=args.index_seed)
    engine.add_batch((f"v{i}", data[i]) for i in range(len(data)))
    started = time.perf_counter()
    index = engine.build_index(
        "ivf",
        nlist=nlist,
        nprobe=nprobe,
        kmeans_iters=args.kmeans_iters,
    )
    build_s = time.perf_counter() - started
    return engine, index, build_s


def _memory(engine: VectorForge) -> dict:
    vectors_bytes = len(engine) * engine.dim * 4
    index_bytes = engine.index.memory_bytes()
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
            engine, index, build_s = _build(data, args, args.nlist, args.nprobe)
            exact_ms, exact_res = measure_search(lambda q, k: engine.search_exact(q, k), queries, args.k)
            ann_ms, ann_res = measure_search(
                lambda q, k: engine.search_ann(q, k, nprobe=args.nprobe), queries, args.k
            )
            row = {
                "dataset": name,
                "n": n,
                "dim": args.dim,
                "metric": "cosine",
                "k": args.k,
                "queries": args.queries,
                "index": "ivf",
                "nlist": args.nlist,
                "clusters": index.meta()["clusters"],
                "nprobe": args.nprobe,
                "kmeans_iters": args.kmeans_iters,
                "data_seed": args.data_seed,
                "index_seed": args.index_seed,
                "build_s": round(build_s, 4),
                "exact_ms": round(exact_ms, 5),
                "ann_ms": round(ann_ms, 5),
                "speedup": round(exact_ms / ann_ms, 3),
                "recall": round(recall_at_k(exact_res, ann_res, args.k), 5),
                **_memory(engine),
            }
            rows.append(row)
            print(
                f"[ivf scale] {name:9s} n={n:7d} build={row['build_s']:7.3f}s "
                f"exact={row['exact_ms']:.3f}ms ann={row['ann_ms']:.3f}ms "
                f"speedup={row['speedup']:.2f}x recall={row['recall']:.4f}",
                flush=True,
            )
    _write_json(out_dir / "ivf_scale.json", rows)
    _write_csv(out_dir / "ivf_scale.csv", rows)
    return rows


def run_sweep_nprobe(args, datasets, out_dir: Path) -> list[dict]:
    rows = []
    for name in datasets:
        data, queries = make_dataset(name, args.sweep_size, args.dim, args.queries, args.data_seed)
        engine, index, build_s = _build(data, args, args.nlist, args.nprobe)
        exact_ms, exact_res = measure_search(lambda q, k: engine.search_exact(q, k), queries, args.k)
        for probe in args.nprobe_values:
            ann_ms, ann_res = measure_search(
                lambda q, k, p=probe: engine.search_ann(q, k, nprobe=p), queries, args.k
            )
            row = {
                "dataset": name,
                "n": args.sweep_size,
                "dim": args.dim,
                "metric": "cosine",
                "k": args.k,
                "queries": args.queries,
                "index": "ivf",
                "nlist": args.nlist,
                "clusters": index.meta()["clusters"],
                "nprobe": probe,
                "kmeans_iters": args.kmeans_iters,
                "data_seed": args.data_seed,
                "index_seed": args.index_seed,
                "build_s": round(build_s, 4),
                "exact_ms": round(exact_ms, 5),
                "ann_ms": round(ann_ms, 5),
                "speedup": round(exact_ms / ann_ms, 3),
                "recall": round(recall_at_k(exact_res, ann_res, args.k), 5),
                **_memory(engine),
            }
            rows.append(row)
            print(
                f"[ivf nprobe] {name:9s} nprobe={probe:3d} recall={row['recall']:.4f} "
                f"ann={row['ann_ms']:.3f}ms speedup={row['speedup']:.2f}x",
                flush=True,
            )
    _write_json(out_dir / "ivf_sweep_nprobe.json", rows)
    _write_csv(out_dir / "ivf_sweep_nprobe.csv", rows)
    return rows


def run_sweep_nlist(args, dataset: str, out_dir: Path) -> list[dict]:
    rows = []
    data, queries = make_dataset(dataset, args.sweep_size, args.dim, args.queries, args.data_seed)
    for nlist in args.nlist_values:
        probe = min(args.nprobe, nlist)
        engine, index, build_s = _build(data, args, nlist, probe)
        exact_ms, exact_res = measure_search(lambda q, k: engine.search_exact(q, k), queries, args.k)
        ann_ms, ann_res = measure_search(
            lambda q, k: engine.search_ann(q, k, nprobe=probe), queries, args.k
        )
        row = {
            "dataset": dataset,
            "n": args.sweep_size,
            "dim": args.dim,
            "metric": "cosine",
            "k": args.k,
            "queries": args.queries,
            "index": "ivf",
            "nlist": nlist,
            "clusters": index.meta()["clusters"],
            "nprobe": probe,
            "kmeans_iters": args.kmeans_iters,
            "data_seed": args.data_seed,
            "index_seed": args.index_seed,
            "build_s": round(build_s, 4),
            "exact_ms": round(exact_ms, 5),
            "ann_ms": round(ann_ms, 5),
            "speedup": round(exact_ms / ann_ms, 3),
            "recall": round(recall_at_k(exact_res, ann_res, args.k), 5),
            **_memory(engine),
        }
        rows.append(row)
        print(
            f"[ivf nlist] {dataset:9s} nlist={nlist:4d} build={row['build_s']:6.3f}s "
            f"recall={row['recall']:.4f} ann={row['ann_ms']:.3f}ms "
            f"memory={row['index_bytes'] / 1e6:.2f}MB",
            flush=True,
        )
    _write_json(out_dir / "ivf_sweep_nlist.json", rows)
    _write_csv(out_dir / "ivf_sweep_nlist.csv", rows)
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

    sweep_nprobe = _read_json(out_dir / "ivf_sweep_nprobe.json")
    scale = _read_json(out_dir / "ivf_scale.json")
    sweep_nlist = _read_json(out_dir / "ivf_sweep_nlist.json")

    if sweep_nprobe:
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        for name in dict.fromkeys(r["dataset"] for r in sweep_nprobe):
            rows = [r for r in sweep_nprobe if r["dataset"] == name]
            ax.plot([r["ann_ms"] for r in rows], [r["recall"] for r in rows], marker="o", label=name)
            for i, r in enumerate(rows):
                last = i == len(rows) - 1
                if name == "clustered":
                    # clustered recall is ~1.0: stack labels below the flat line
                    offset, ha = (4, -12 - 12 * (i % 3)), "left"
                else:
                    offset = (-6, 6) if last else ((4, 4) if i % 2 == 0 else (4, -11))
                    ha = "right" if last else "left"
                ax.annotate(f"nprobe={r['nprobe']}", (r["ann_ms"], r["recall"]),
                            textcoords="offset points", xytext=offset, ha=ha, fontsize=7)
        ax.set_xlabel("IVF query latency (ms)")
        ax.set_ylabel("Recall@10")
        ax.set_title(
            f"IVF-Flat recall vs latency (n={sweep_nprobe[0]['n']}, nlist={sweep_nprobe[0]['nlist']}, d={sweep_nprobe[0]['dim']})"
        )
        ax.grid(True, alpha=0.3)
        ax.legend()
        ax.margins(x=0.1)
        fig.tight_layout()
        fig.savefig(out_dir / "ivf_recall_vs_latency.png", dpi=150)
        plt.close(fig)

    if scale:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        for name in dict.fromkeys(r["dataset"] for r in scale):
            rows = sorted([r for r in scale if r["dataset"] == name], key=lambda r: r["n"])
            ns = [r["n"] for r in rows]
            axes[0].plot(ns, [r["build_s"] for r in rows], marker="o", label=name)
            axes[1].plot(ns, [r["ann_ms"] for r in rows], marker="o", label=f"{name} (IVF)")
            axes[1].plot(ns, [r["exact_ms"] for r in rows], marker="s", linestyle="--", label=f"{name} (exact)")
        axes[0].set_xscale("log")
        axes[0].set_yscale("log")
        axes[0].set_xlabel("vectors (n)")
        axes[0].set_ylabel("IVF build time (s)")
        axes[0].set_title("IVF-Flat build time vs n")
        axes[0].grid(True, which="both", alpha=0.3)
        axes[0].legend()
        axes[1].set_xscale("log")
        axes[1].set_yscale("log")
        axes[1].set_xlabel("vectors (n)")
        axes[1].set_ylabel("query latency (ms)")
        axes[1].set_title("IVF-Flat query latency vs n")
        axes[1].grid(True, which="both", alpha=0.3)
        axes[1].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out_dir / "ivf_scaling.png", dpi=150)
        plt.close(fig)

    if sweep_nlist:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        rows = sorted(sweep_nlist, key=lambda r: r["nlist"])
        ax = axes[0]
        ax.plot([r["build_s"] for r in rows], [r["recall"] for r in rows], marker="o", color="tab:green")
        for i, r in enumerate(rows):
            last = i == len(rows) - 1
            offset = (-6, 6) if last else ((4, 4) if i % 2 == 0 else (4, -11))
            ax.annotate(f"nlist={r['nlist']}", (r["build_s"], r["recall"]),
                        textcoords="offset points", xytext=offset, ha="right" if last else "left", fontsize=8)
        ax.set_xlabel("IVF build time (s)")
        ax.set_ylabel("Recall@10")
        ax.set_title(f"nlist sweep: recall vs build time (n={rows[0]['n']}, nprobe={rows[0]['nprobe']})")
        ax.grid(True, alpha=0.3)
        ax.margins(x=0.1)
        ax = axes[1]
        ax.plot([r["index_bytes"] / 1e6 for r in rows], [r["recall"] for r in rows], marker="o", color="tab:purple")
        for i, r in enumerate(rows):
            last = i == len(rows) - 1
            offset = (-6, 6) if last else ((4, 4) if i % 2 == 0 else (4, -11))
            ax.annotate(f"nlist={r['nlist']}", (r["index_bytes"] / 1e6, r["recall"]),
                        textcoords="offset points", xytext=offset, ha="right" if last else "left", fontsize=8)
        ax.set_xlabel("IVF index memory (MB, packed estimate)")
        ax.set_ylabel("Recall@10")
        ax.set_title(f"nlist sweep: recall vs memory (n={rows[0]['n']}, nprobe={rows[0]['nprobe']})")
        ax.grid(True, alpha=0.3)
        ax.margins(x=0.1)
        fig.tight_layout()
        fig.savefig(out_dir / "ivf_sweeps.png", dpi=150)
        plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="VectorForge IVF-Flat benchmarks")
    parser.add_argument("--out", default="bench/results")
    parser.add_argument("--sizes", type=int, nargs="+", default=[1000, 10000, 100000])
    parser.add_argument("--sweep-size", type=int, default=10000)
    parser.add_argument("--dim", type=int, default=DIM)
    parser.add_argument("--queries", type=int, default=100)
    parser.add_argument("--k", type=int, default=K)
    parser.add_argument("--nlist", type=int, default=64)
    parser.add_argument("--nprobe", type=int, default=8)
    parser.add_argument("--kmeans-iters", type=int, default=20)
    parser.add_argument("--data-seed", type=int, default=DATA_SEED)
    parser.add_argument("--index-seed", type=int, default=INDEX_SEED)
    parser.add_argument("--nprobe-values", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64])
    parser.add_argument("--nlist-values", type=int, nargs="+", default=[16, 32, 64, 128])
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
        args.kmeans_iters = 10
        args.nprobe_values = [1, 2, 4, 8]
        args.nlist_values = [4, 8, 16]

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_scale(args, args.datasets, args.sizes, out_dir)
    run_sweep_nprobe(args, args.datasets, out_dir)
    hard = "gaussian" if "gaussian" in args.datasets else args.datasets[-1]
    run_sweep_nlist(args, hard, out_dir)
    if not args.no_plots:
        make_plots(out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
