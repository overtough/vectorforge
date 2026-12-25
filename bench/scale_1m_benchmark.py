"""Reproducible 1M-vector scale benchmark for VectorForge.

Run from the repository root:
    python3 -m bench.scale_1m_benchmark
    python3 -m bench.scale_1m_benchmark --quick --out /tmp/vf_scale_quick
    python3 -m bench.scale_1m_benchmark --datasets clustered --no-plots
    VECTORFORGE_DISABLE_NATIVE=1 python3 -m bench.scale_1m_benchmark   # fallback

Protocol (matches bench/benchmark.py, bench/ivf_benchmark.py and
bench/ivfpq_benchmark.py): cosine, 128-d, float32, K=10, 100 held-out queries,
5 warm-up queries, data seed 42, index seed 7.  Datasets are the existing
synthetic generators: clustered (64 Gaussian centers, isotropic noise 0.15)
and isotropic Gaussian (i.i.d. N(0, I)); both n=1,000,000 by default (raw
float32 vectors = 512,000,000 bytes each; generated on the fly, never saved).

Compared indexes and configurations:
    exact     brute force (the baseline)
    ivf       IVF-Flat, nlist=64, nprobe=8, kmeans_iters=20
    ivf_pq    IVF-PQ, nlist=64, nprobe=8, M=16 subquantizers, ksub=256
              centroids, kmeans_iters=20, pq_kmeans_iters=10, measured for
              rerank_k in --rerank-k-values (default 0 and 200; 200 reranks
              the top 200 ADC candidates with exact raw-vector scores)
    sq        flat scalar quantization, bits=8 (default); 4-bit not measured
    lsh       random-hyperplane LSH, n_tables=8, hash_bits=8, probe=1

HNSW is deliberately not run at 1M.  The committed 100k pure-Python HNSW build
is 112.2 s (clustered) / 209.3 s (gaussian) in bench/results/scale.json; a
naive 10x extrapolation is ~19-35 min before queries, outside this bounded
run.  The exclusion and its measured basis are saved in environment.json;
no 1M HNSW result is claimed.

Outputs under --out (default bench/results_1m):
    scale_1m.json, scale_1m.csv     one row per (dataset, index, rerank_k)
    scale_1m_latency.png            query latency per method/dataset (log ms)
    scale_1m_recall_vs_latency.png  Recall@10 vs query latency
    scale_1m_build.png              index build time per method/dataset (log s)
    scale_1m_memory.png             stored vectors + packed index memory
    environment.json                platform, RAM, peak RSS, native status,
                                    args, protocol, exclusions, wall time

Timing: `build_s` times only `engine.build_index(...)` (excludes data
generation and `add_batch`; `load_s` reports the vector-load time separately).
`ann_ms` / `exact_ms` are wall time for the query loop divided by the number
of queries, after `warmup` unmeasured queries, exactly like measure_search().
Ties, recall and correctness follow the core implementations and existing
benchmarks: recall@K = mean |exact top-K ∩ ANN top-K| / K.  Timings are one
machine, one run; no repeats.

Memory accounting follows the existing benchmarks: `vectors_bytes` is the
stored float32 matrix (n*dim*4), `index_bytes` is `index.memory_bytes()` (the
core's packed estimate; excludes Python object overhead, notably LSH bucket
dicts and lists), and `total_bytes = vectors_bytes + index_bytes`.  Cosine
exact search also lazily caches n float64 row norms; these are reported as
`norms_cache_bytes` and included in `total_with_norms_bytes`, not in the
existing-convention `total_bytes`.  `rss_bytes` and `peak_rss_bytes` are
actual process measurements (`ps -o rss=` at row completion and
`getrusage().ru_maxrss`, bytes).

The optional native ctypes helper is used when available/enabled (it affects
IVF-PQ ADC and SQ query paths; cosine exact/IVF-Flat stay on NumPy).  native
status and a fallback command are recorded in environment.json.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import platform
import resource
import shlex
import subprocess
import sys
import time

import numpy as np

from bench.benchmark import (
    DATA_SEED,
    DIM,
    K,
    _write_csv,
    _write_json,
    collect_environment,
    make_dataset,
    measure_search,
    recall_at_k,
)
from vectorforge import VectorForge, _native

INDEX_SEED = 7
REPO_ROOT = Path(__file__).resolve().parent.parent
_CONFIG_KEYS = (
    "nlist",
    "nprobe",
    "kmeans_iters",
    "n_subquantizers",
    "n_centroids",
    "pq_kmeans_iters",
    "rerank_k",
    "bits",
    "n_tables",
    "hash_bits",
    "probe",
)


# --------------------------------------------------------------------- helpers
def _human_bytes(value: int | None) -> str:
    if value is None:
        return "n/a"
    return f"{value / 2**30:.2f} GiB"


def _sysctl(name: str) -> str | None:
    try:
        out = subprocess.run(
            ["sysctl", "-n", name], capture_output=True, text=True, timeout=5
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return out or None


def _ram_bytes() -> int | None:
    text = _sysctl("hw.memsize")
    if text is None:
        try:
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            return int(pages) * int(page_size)
        except (AttributeError, OSError, ValueError):
            return None
    try:
        return int(text)
    except ValueError:
        return None


def _current_rss_bytes() -> int | None:
    try:
        out = subprocess.run(
            ["ps", "-o", "rss=", "-p", str(os.getpid())],
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout.strip()
        return int(out) * 1024 if out else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def _peak_rss_bytes() -> int | None:
    try:
        peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    except (AttributeError, OSError, ValueError):
        return None
    # ru_maxrss is bytes on macOS and KiB on Linux.
    return peak if sys.platform == "darwin" else peak * 1024


def _config(**values) -> dict:
    config = {key: None for key in _CONFIG_KEYS}
    config.update(values)
    return config


def _memory_report(engine: VectorForge) -> dict:
    n = len(engine)
    vectors_bytes = n * engine.dim * 4
    index = engine.index
    index_bytes = int(index.memory_bytes()) if index is not None else 0
    norms_bytes = n * 8 if engine.store.metric == "cosine" else 0
    report = {
        "vectors_bytes": vectors_bytes,
        "index_bytes": index_bytes,
        "total_bytes": vectors_bytes + index_bytes,
        "codes_bytes": None,
        "codebook_bytes": None,
        "code_bytes_per_vector": None,
        "norms_cache_bytes": norms_bytes,
        "total_with_norms_bytes": vectors_bytes + index_bytes + norms_bytes,
    }
    if index is not None:
        if hasattr(index, "codes_bytes"):
            report["codes_bytes"] = int(index.codes_bytes())
        if hasattr(index, "codebook_bytes"):
            report["codebook_bytes"] = int(index.codebook_bytes())
        codes = getattr(index, "codes", None)
        if codes is not None and len(codes):
            report["code_bytes_per_vector"] = int(codes.shape[1] * codes.dtype.itemsize)
    return report


def _row_label(row: dict) -> str:
    index = row["index"]
    if index == "exact":
        return "exact"
    if index == "ivf":
        return "IVF-Flat"
    if index == "ivf_pq":
        return f"IVF-PQ rk={row.get('rerank_k')}"
    if index == "sq":
        return f"SQ{row.get('bits')}"
    if index == "lsh":
        return "LSH"
    return str(index)


def _index_label(row: dict) -> str:
    """Label collapsing IVF-PQ rerank variants for build/memory charts."""
    if row["index"] == "ivf_pq":
        return "IVF-PQ"
    return _row_label(row)


def _make_row(
    args: argparse.Namespace,
    dataset: str,
    index: str,
    config: dict,
    build_s: float,
    load_s: float,
    exact_ms: float,
    ann_ms: float,
    recall: float,
    engine: VectorForge,
) -> dict:
    row = {
        "dataset": dataset,
        "n": len(engine),
        "dim": engine.dim,
        "metric": engine.store.metric,
        "k": args.k,
        "queries": args.queries,
        "warmup": args.warmup,
        "data_seed": args.data_seed,
        "index_seed": args.index_seed,
        "index": index,
    }
    row.update({key: config.get(key) for key in _CONFIG_KEYS})
    row.update(
        {
            "build_s": round(float(build_s), 4),
            "load_s": round(float(load_s), 4),
            "exact_ms": round(float(exact_ms), 5),
            "ann_ms": round(float(ann_ms), 5),
            "speedup": round(float(exact_ms) / float(ann_ms), 3) if ann_ms > 0 else None,
            "recall": round(float(recall), 5),
        }
    )
    row.update(_memory_report(engine))
    row.update(
        {
            "native_enabled": bool(_native.is_enabled()),
            "rss_bytes": _current_rss_bytes(),
            "peak_rss_bytes": _peak_rss_bytes(),
        }
    )
    return row


def _print_row(row: dict) -> None:
    speedup = row["speedup"]
    speedup_text = f"{speedup:.2f}x" if speedup is not None else "n/a"
    print(
        f"[scale_1m] {row['dataset']:9s} {_row_label(row):16s} n={row['n']:,} "
        f"build={row['build_s']:.3f}s load={row['load_s']:.2f}s "
        f"exact={row['exact_ms']:.3f}ms ann={row['ann_ms']:.3f}ms "
        f"speedup={speedup_text} recall={row['recall']:.4f} "
        f"index={row['index_bytes'] / 1e6:.2f}MB total={row['total_bytes'] / 1e6:.1f}MB "
        f"peak_rss={_human_bytes(row['peak_rss_bytes'])}",
        flush=True,
    )


# ------------------------------------------------------------------ benchmark
def run_dataset(args: argparse.Namespace, name: str) -> tuple[list[dict], dict]:
    started = time.perf_counter()
    data, queries = make_dataset(name, args.n, args.dim, args.queries, args.data_seed)
    data_gen_s = time.perf_counter() - started
    rss_after_gen = _peak_rss_bytes()
    print(
        f"[scale_1m] {name}: generated n={len(data):,} d={args.dim} "
        f"queries={len(queries)} in {data_gen_s:.2f}s "
        f"(peak_rss={_human_bytes(rss_after_gen)})",
        flush=True,
    )

    engine = VectorForge(args.dim, "cosine", seed=args.index_seed)
    started = time.perf_counter()
    engine.add_batch((f"v{i}", data[i]) for i in range(len(data)))
    load_s = time.perf_counter() - started
    rss_after_load = _peak_rss_bytes()
    del data
    gc.collect()
    print(
        f"[scale_1m] {name}: loaded {len(engine):,} vectors in {load_s:.2f}s "
        f"(peak_rss={_human_bytes(rss_after_load)})",
        flush=True,
    )

    rows: list[dict] = []
    exact_ms, exact_res = measure_search(
        lambda q, k: engine.search_exact(q, k), queries, args.k, args.warmup
    )
    row = _make_row(args, name, "exact", _config(), 0.0, load_s, exact_ms, exact_ms, 1.0, engine)
    rows.append(row)
    _print_row(row)

    # IVF-Flat
    started = time.perf_counter()
    engine.build_index(
        "ivf", nlist=args.nlist, nprobe=args.nprobe, kmeans_iters=args.kmeans_iters
    )
    build_s = time.perf_counter() - started
    ann_ms, ann_res = measure_search(
        lambda q, k: engine.search_ann(q, k, nprobe=args.nprobe),
        queries,
        args.k,
        args.warmup,
    )
    row = _make_row(
        args,
        name,
        "ivf",
        _config(nlist=args.nlist, nprobe=args.nprobe, kmeans_iters=args.kmeans_iters),
        build_s,
        load_s,
        exact_ms,
        ann_ms,
        recall_at_k(exact_res, ann_res, args.k),
        engine,
    )
    rows.append(row)
    _print_row(row)

    # IVF-PQ (one build, measured for each rerank_k value)
    started = time.perf_counter()
    engine.build_index(
        "ivf_pq",
        nlist=args.nlist,
        nprobe=args.nprobe,
        n_subquantizers=args.n_subquantizers,
        n_centroids=args.n_centroids,
        kmeans_iters=args.kmeans_iters,
        pq_kmeans_iters=args.pq_kmeans_iters,
        rerank_k=args.rerank_k_values[0],
    )
    build_s = time.perf_counter() - started
    for rerank_k in args.rerank_k_values:
        ann_ms, ann_res = measure_search(
            lambda q, k, rk=rerank_k: engine.search_ann(
                q, k, nprobe=args.nprobe, rerank_k=rk
            ),
            queries,
            args.k,
            args.warmup,
        )
        row = _make_row(
            args,
            name,
            "ivf_pq",
            _config(
                nlist=args.nlist,
                nprobe=args.nprobe,
                kmeans_iters=args.kmeans_iters,
                n_subquantizers=args.n_subquantizers,
                n_centroids=args.n_centroids,
                pq_kmeans_iters=args.pq_kmeans_iters,
                rerank_k=rerank_k,
            ),
            build_s,
            load_s,
            exact_ms,
            ann_ms,
            recall_at_k(exact_res, ann_res, args.k),
            engine,
        )
        rows.append(row)
        _print_row(row)

    # Scalar quantization (flat, 8-bit default)
    started = time.perf_counter()
    engine.build_index("sq", bits=args.sq_bits)
    build_s = time.perf_counter() - started
    ann_ms, ann_res = measure_search(
        lambda q, k: engine.search_ann(q, k), queries, args.k, args.warmup
    )
    row = _make_row(
        args,
        name,
        "sq",
        _config(bits=args.sq_bits),
        build_s,
        load_s,
        exact_ms,
        ann_ms,
        recall_at_k(exact_res, ann_res, args.k),
        engine,
    )
    rows.append(row)
    _print_row(row)

    # LSH (random hyperplanes)
    started = time.perf_counter()
    engine.build_index(
        "lsh",
        n_tables=args.lsh_n_tables,
        hash_bits=args.lsh_hash_bits,
        probe=args.lsh_probe,
    )
    build_s = time.perf_counter() - started
    ann_ms, ann_res = measure_search(
        lambda q, k: engine.search_ann(q, k), queries, args.k, args.warmup
    )
    row = _make_row(
        args,
        name,
        "lsh",
        _config(
            n_tables=args.lsh_n_tables,
            hash_bits=args.lsh_hash_bits,
            probe=args.lsh_probe,
        ),
        build_s,
        load_s,
        exact_ms,
        ann_ms,
        recall_at_k(exact_res, ann_res, args.k),
        engine,
    )
    rows.append(row)
    _print_row(row)

    peak_rss = _peak_rss_bytes()
    meta = {
        "dataset": name,
        "n": args.n,
        "queries": args.queries,
        "data_gen_s": round(data_gen_s, 3),
        "load_s": round(load_s, 3),
        "raw_vectors_bytes": args.n * args.dim * 4,
    }
    del engine, queries, exact_res
    gc.collect()
    return rows, meta

# ----------------------------------------------------------------- exclusions
def _fallback_reference_100k() -> dict:
    path = REPO_ROOT / "bench/results/optimization_scale.json"
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    out = {}
    for method in ("ivf_pq_rerank200", "sq8"):
        hits = [
            r
            for r in rows
            if r.get("n") == 100000
            and r.get("dataset") == "clustered"
            and r.get("method") == method
        ]
        if hits:
            out[method] = {
                "fallback_ms": hits[0].get("fallback_ms"),
                "native_ms": hits[0].get("native_ms"),
            }
    return out


def _hnsw_exclusion() -> dict:
    reference: dict[str, float] = {}
    path = REPO_ROOT / "bench/results/scale.json"
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
        for name in ("clustered", "gaussian"):
            hits = [
                r
                for r in rows
                if r.get("dataset") == name and r.get("n") == 100000
            ]
            if hits and hits[0].get("build_s") is not None:
                reference[name] = float(hits[0]["build_s"])
    except (OSError, ValueError, KeyError, TypeError):
        pass
    extrapolated = {name: round(value * 10.0, 1) for name, value in reference.items()}
    if reference:
        ref_text = " / ".join(f"{name}={value:.1f}s" for name, value in reference.items())
        est_text = " / ".join(f"{name}={value:.0f}s" for name, value in extrapolated.items())
        basis = (
            "Pure-Python HNSW build is not feasible in this bounded 1M run. "
            f"Committed 100k builds in bench/results/scale.json: {ref_text}; "
            f"a naive 10x linear extrapolation is {est_text} (~19-35 min) before "
            "any queries, and HNSW construction is superlinear at larger n. "
            "No 1M HNSW timing or recall is claimed."
        )
    else:
        basis = (
            "Pure-Python HNSW build is not feasible in this bounded 1M run: the "
            "committed 100k benchmarks (bench/results/scale.json) measured "
            "112.2 s (clustered) and 209.3 s (gaussian); a naive 10x extrapolation "
            "is ~19-35 min before queries. No 1M HNSW timing or recall is claimed."
        )
    return {
        "index": "hnsw",
        "status": "excluded",
        "measured": False,
        "reference_100k_build_s": reference,
        "linear_10x_extrapolation_s": extrapolated,
        "basis": basis,
    }


# --------------------------------------------------------------------- plots
def _read_json(path: Path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _fmt_ms(value: float) -> str:
    return f"{value:.2f}" if value < 10 else f"{value:.1f}"


def _fmt_s(value: float) -> str:
    return f"{value:.3f}" if value < 1 else f"{value:.2f}"


def _fmt_mb(value: float) -> str:
    return f"{value:.1f}"


def make_plots(out_dir: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
        from matplotlib.patches import Patch
    except ImportError:
        print("matplotlib not installed; skipping plots", file=sys.stderr)
        return

    rows = _read_json(out_dir / "scale_1m.json")
    if not rows:
        return
    datasets = list(dict.fromkeys(r["dataset"] for r in rows))
    methods = list(dict.fromkeys(_row_label(r) for r in rows))
    n = rows[0]["n"]
    ds_colors = {name: f"tab:{color}" for name, color in zip(datasets, ("blue", "orange", "green"))}

    def grouped_bars(ax, labels, lookup, fmt, log_y=False):
        x = np.arange(len(labels))
        width = 0.8 / max(1, len(datasets))
        for j, ds in enumerate(datasets):
            values = [lookup.get((ds, label)) for label in labels]
            numeric = [float("nan") if v is None else float(v) for v in values]
            pos = x - 0.4 + width * (j + 0.5)
            bars = ax.bar(pos, numeric, width=width, label=ds, color=ds_colors[ds], alpha=0.85)
            for rect, value in zip(bars, numeric):
                if not np.isnan(value):
                    ax.annotate(
                        fmt(value),
                        (rect.get_x() + rect.get_width() / 2, value),
                        textcoords="offset points",
                        xytext=(0, 2),
                        ha="center",
                        va="bottom",
                        fontsize=7,
                    )
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8)
        ax.grid(True, axis="y", alpha=0.3)
        if log_y:
            ax.set_yscale("log")

    # 1. query latency per method/dataset
    latency = {(r["dataset"], _row_label(r)): r["ann_ms"] for r in rows}
    fig, ax = plt.subplots(figsize=(11.0, 4.6))
    grouped_bars(ax, methods, latency, _fmt_ms, log_y=True)
    ax.set_ylabel("query latency (ms/query, log scale)")
    ax.set_title(
        f"1M-scale query latency (n={n:,}, d={rows[0]['dim']}, cosine, K={rows[0]['k']}, "
        f"{rows[0]['queries']} queries + {rows[0]['warmup']} warm-up)"
    )
    ax.legend(title="dataset", fontsize=8, title_fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(out_dir / "scale_1m_latency.png", dpi=150)
    plt.close(fig)

    # 2. recall@K vs query latency (both datasets, all measured rows)
    fig, ax = plt.subplots(figsize=(9.0, 5.4))
    color_of = {label: plt.get_cmap("tab10")(i % 10) for i, label in enumerate(methods)}
    markers = {"clustered": "o", "gaussian": "s"}
    for row in rows:
        label = _row_label(row)
        ds = row["dataset"]
        ax.scatter(
            row["ann_ms"],
            row["recall"],
            color=color_of[label],
            marker=markers.get(ds, "o"),
            s=62,
            edgecolor="black",
            linewidth=0.4,
            zorder=3,
        )
        # Exact/IVF-Flat clustered sit at recall 1.0 and nearly the same
        # latency; hand-place those labels (and the rest) to avoid overlap.
        if label == "exact":
            offset, ha = ((-6, 12), "right") if ds == "gaussian" else ((6, 4), "left")
        elif label == "IVF-Flat" and ds == "clustered":
            offset, ha = (7, -13), "left"
        elif label == "IVF-Flat":
            offset, ha = (7, 4), "left"
        elif label == "IVF-PQ rk=200":
            offset, ha = ((-8, 7), "right") if ds == "clustered" else ((7, 4), "left")
        elif label == "IVF-PQ rk=0":
            offset, ha = (7, 4), "left"
        elif label == "SQ8":
            offset, ha = (7, -12), "left"
        elif label == "LSH":
            offset, ha = ((7, 4) if ds == "clustered" else (7, -12)), "left"
        else:
            offset, ha = ((6, 5) if ds == "clustered" else (6, -12)), "left"
        ax.annotate(
            label,
            (row["ann_ms"], row["recall"]),
            textcoords="offset points",
            xytext=offset,
            ha=ha,
            fontsize=7,
        )
    handle_map = {d: markers.get(d, "o") for d in datasets}
    handles = [
        Line2D([0], [0], marker=marker, color="gray", linestyle="", label=ds)
        for ds, marker in handle_map.items()
    ]
    ax.set_xscale("log")
    ax.margins(x=0.12)
    ax.set_ylim(-0.04, 1.08)
    ax.set_xlabel("query latency (ms/query, log scale)")
    ax.set_ylabel(f"Recall@{rows[0]['k']} vs exact")
    ax.set_title(
        f"Recall@{rows[0]['k']} vs query latency at n={n:,} (d={rows[0]['dim']}, cosine; "
        f"{rows[0]['queries']} queries + {rows[0]['warmup']} warm-up)"
    )
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(handles=handles, title="dataset", fontsize=8, title_fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(out_dir / "scale_1m_recall_vs_latency.png", dpi=150)
    plt.close(fig)

    # 3. build time (IVF-PQ rerank variants share one build; exact has none)
    build_lookup = {}
    for row in rows:
        if row["index"] == "exact":
            continue
        build_lookup.setdefault((row["dataset"], _index_label(row)), row["build_s"])
    build_labels = [
        label
        for label in dict.fromkeys(_index_label(r) for r in rows)
        if label != "exact"
    ]
    fig, ax = plt.subplots(figsize=(10.0, 4.6))
    grouped_bars(ax, build_labels, build_lookup, _fmt_s, log_y=True)
    ax.set_ylabel("index build time (s, log scale)")
    ax.set_title(f"Index build time at n={n:,} (excludes data generation and add_batch)")
    ax.legend(title="dataset", fontsize=8, title_fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(out_dir / "scale_1m_build.png", dpi=150)
    plt.close(fig)

    # 4. memory accounting: stored float32 vectors + packed index estimate
    mem_lookup = {}
    for row in rows:
        label = _index_label(row)
        mem_lookup.setdefault(
            (row["dataset"], label),
            (row["vectors_bytes"] / 1e6, row["index_bytes"] / 1e6),
        )
    mem_labels = list(dict.fromkeys(_index_label(r) for r in rows))
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    x = np.arange(len(mem_labels))
    width = 0.8 / max(1, len(datasets))
    max_total = 0.0
    for j, ds in enumerate(datasets):
        color = ds_colors[ds]
        pos = x - 0.4 + width * (j + 0.5)
        vectors = [mem_lookup.get((ds, label), (0.0, 0.0))[0] for label in mem_labels]
        index_mb = [mem_lookup.get((ds, label), (0.0, 0.0))[1] for label in mem_labels]
        totals = [v + i for v, i in zip(vectors, index_mb)]
        max_total = max(max_total, max(totals) if totals else 0.0)
        ax.bar(pos, vectors, width=width, color=color, alpha=0.35, hatch="//", edgecolor=color, linewidth=0.6)
        ax.bar(pos, index_mb, width=width, bottom=vectors, color=color, edgecolor="black", linewidth=0.4)
        for px, total, vectors_mb, idx_mb in zip(pos, totals, vectors, index_mb):
            idx_text = f"+{idx_mb:.1f} MB idx" if idx_mb > 0 else "no index"
            ax.annotate(
                f"{idx_text}\n{total:.0f} MB total",
                (px, total),
                textcoords="offset points",
                xytext=(0, 2),
                ha="center",
                va="bottom",
                fontsize=6.5,
            )
    ax.set_xticks(x)
    ax.set_xticklabels(mem_labels, fontsize=8)
    ax.set_ylabel("memory (MB, decimal)")
    ax.set_ylim(0, max_total * 1.28)
    ax.set_title(
        f"Memory at n={n:,}: stored vectors + packed index (MB; Python overhead excluded)"
    )
    handles = [Patch(facecolor=ds_colors[d], alpha=0.8, label=d) for d in datasets]
    ax.legend(handles=handles, title="dataset", fontsize=8, title_fontsize=8, loc="upper right")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "scale_1m_memory.png", dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------ main/env
def _build_environment(
    args: argparse.Namespace,
    rows: list[dict],
    dataset_meta: list[dict],
    benchmark_wall_s: float,
    total_wall_s: float,
) -> dict:
    env = collect_environment()
    ram = _ram_bytes()
    native = _native.status()
    native_enabled = bool(_native.is_enabled())
    if native_enabled:
        native_note = (
            "This run used the optional ctypes native helper where core applies it "
            "(IVF-PQ ADC and SQ query paths; cosine exact and IVF-Flat are NumPy-only). "
            "Set VECTORFORGE_DISABLE_NATIVE=1 to rerun on the pure-NumPy fallback; "
            "no 1M fallback timings are included in this file. The committed 100k "
            "ablation in bench/results/optimization_scale.json is cited under "
            "fallback_reference_100k."
        )
    else:
        native_note = (
            "This run used the pure NumPy/Python fallback path (native helper disabled, "
            "unavailable, or disabled via VECTORFORGE_DISABLE_NATIVE); no native "
            "timings are included in this file."
        )
    argv = shlex.join(sys.argv[1:])
    command = "python3 -m bench.scale_1m_benchmark" + (f" {argv}" if argv else "")
    env.update(
        {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "macos_version": platform.mac_ver()[0] or None,
            "cpu": env.get("cpu") or _sysctl("machdep.cpu.brand_string"),
            "cpu_count": os.cpu_count(),
            "ram_bytes": ram,
            "ram_gib": round(ram / 2**30, 2) if ram is not None else None,
            "peak_rss_bytes": _peak_rss_bytes(),
            "native": native,
            "native_note": native_note,
            "fallback_reference_100k": _fallback_reference_100k(),
            "args": vars(args),
            "protocol": {
                "n": args.n,
                "dim": args.dim,
                "metric": "cosine",
                "k": args.k,
                "queries": args.queries,
                "warmup": args.warmup,
                "datasets": list(args.datasets),
                "data_seed": args.data_seed,
                "index_seed": args.index_seed,
                "cluster_centers": 64,
                "cluster_noise": 0.15,
                "nlist": args.nlist,
                "nprobe": args.nprobe,
                "kmeans_iters": args.kmeans_iters,
                "n_subquantizers": args.n_subquantizers,
                "n_centroids": args.n_centroids,
                "pq_kmeans_iters": args.pq_kmeans_iters,
                "rerank_k_values": list(args.rerank_k_values),
                "sq_bits": args.sq_bits,
                "lsh_n_tables": args.lsh_n_tables,
                "lsh_hash_bits": args.lsh_hash_bits,
                "lsh_probe": args.lsh_probe,
            },
            "datasets": dataset_meta,
            "raw_vectors_bytes": args.n * args.dim * 4,
            "raw_vectors_mib": round(args.n * args.dim * 4 / 2**20, 2),
            "exclusions": [_hnsw_exclusion()],
            "memory_accounting": (
                "vectors_bytes=n*dim*4 (stored float32 matrix); index_bytes=index.memory_bytes() "
                "packed estimate excluding Python object overhead (notably LSH bucket dicts/lists); "
                "total_bytes=vectors_bytes+index_bytes; norms_cache_bytes=n*8 float64 cosine row "
                "norms cached lazily by exact search; total_with_norms_bytes adds it; rss_bytes "
                "and peak_rss_bytes are process-level measurements (bytes). Dataset arrays are "
                "deleted after add_batch; raw datasets are never written to disk."
            ),
            "command": command,
            "fallback_command": "VECTORFORGE_DISABLE_NATIVE=1 " + command,
            "benchmark_wall_s": round(benchmark_wall_s, 3),
            "total_wall_s": round(total_wall_s, 3),
            "rows": len(rows),
            "notes": [
                "Synthetic generators and seeds match bench/benchmark.py; queries are the last "
                "nq held-out samples from the same generator call (data seed 42).",
                "build_s covers only engine.build_index(); load_s covers engine.add_batch() and "
                "is reported separately. Timings are single-run wall clock on one machine.",
                "Non-timing result fields (recall, configs, memory accounting) are deterministic "
                "for fixed args; timings and RSS vary with machine load.",
                "HNSW is excluded with measured 100k basis under exclusions; no 1M HNSW number "
                "is measured or claimed. SQ4 and LSH/SQ parameter sweeps are not part of this "
                "scale run.",
            ],
        }
    )
    return env


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="VectorForge 1M-vector scale benchmark")
    parser.add_argument("--out", default="bench/results_1m", help="output directory")
    parser.add_argument("--n", type=int, default=1_000_000, help="vectors per dataset")
    parser.add_argument("--dim", type=int, default=DIM)
    parser.add_argument("--queries", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--k", type=int, default=K)
    parser.add_argument("--datasets", nargs="+", default=["clustered", "gaussian"],
                        choices=["clustered", "gaussian"])
    parser.add_argument("--data-seed", type=int, default=DATA_SEED)
    parser.add_argument("--index-seed", type=int, default=INDEX_SEED)
    parser.add_argument("--nlist", type=int, default=64)
    parser.add_argument("--nprobe", type=int, default=8)
    parser.add_argument("--kmeans-iters", type=int, default=20)
    parser.add_argument("--n-subquantizers", type=int, default=16)
    parser.add_argument("--n-centroids", type=int, default=256)
    parser.add_argument("--pq-kmeans-iters", type=int, default=10)
    parser.add_argument("--rerank-k-values", type=int, nargs="+", default=[0, 200])
    parser.add_argument("--sq-bits", type=int, default=8, choices=[4, 8])
    parser.add_argument("--lsh-n-tables", type=int, default=8)
    parser.add_argument("--lsh-hash-bits", type=int, default=8)
    parser.add_argument("--lsh-probe", type=int, default=1)
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--quick", action="store_true", help="10k-vector, 20-query smoke run")
    args = parser.parse_args(argv)

    if args.quick:
        args.n = min(args.n, 10_000)
        args.queries = min(args.queries, 20)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    exclusion = _hnsw_exclusion()
    print(f"[scale_1m] args: {vars(args)}")
    print(f"[scale_1m] native: {_native.status()}")
    print(f"[scale_1m] HNSW excluded: {exclusion['basis']}")

    started = time.perf_counter()
    rows: list[dict] = []
    dataset_meta: list[dict] = []
    for name in args.datasets:
        dataset_rows, meta = run_dataset(args, name)
        rows.extend(dataset_rows)
        dataset_meta.append(meta)
    benchmark_wall_s = time.perf_counter() - started

    _write_json(out_dir / "scale_1m.json", rows)
    _write_csv(out_dir / "scale_1m.csv", rows)
    if not args.no_plots:
        make_plots(out_dir)
    total_wall_s = time.perf_counter() - started
    env = _build_environment(args, rows, dataset_meta, benchmark_wall_s, total_wall_s)
    _write_json(out_dir / "environment.json", env)

    print(
        f"[scale_1m] saved {out_dir}/scale_1m.json/.csv, environment.json"
        + ("" if args.no_plots else " and scale_1m_*.png"),
        flush=True,
    )
    print(
        f"[scale_1m] benchmark_wall={benchmark_wall_s:.1f}s total_wall={total_wall_s:.1f}s "
        f"peak_rss={_human_bytes(_peak_rss_bytes())}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
