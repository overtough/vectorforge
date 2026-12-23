"""Generate docs/architecture.png and docs/architecture.svg.

Run from the repository root:
    python3 docs/make_architecture.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

INK = "#14202b"
MUTED = "#465868"
IF_FC, IF_EC = "#eaf2fb", "#3f78b5"
FACADE_FC, FACADE_TITLE, FACADE_BODY = "#17324d", "#ffffff", "#d8e6f4"
STORE_FC, STORE_EC = "#e8f6ee", "#2f8f5b"
BRUTE_FC, BRUTE_EC = "#fff3dd", "#b87712"
HNSW_FC, HNSW_EC = "#f1e8fb", "#7b4bb3"
FOUND_FC, FOUND_EC = "#f4f5f7", "#98a4b0"
SUB_FC = "#ffffff"
DEP = "#5b6d7e"


def rounded(ax, x, y, w, h, fc, ec, lw=1.6, r=1.6, z=2):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle=f"round,pad=0,rounding_size={r}",
            linewidth=lw,
            edgecolor=ec,
            facecolor=fc,
            zorder=z,
        )
    )


def card(
    ax,
    x,
    y,
    w,
    h,
    title,
    body,
    fc,
    ec,
    title_color=INK,
    body_color=MUTED,
    title_size=11.5,
    body_size=8.5,
    lw=1.6,
    r=1.6,
    z=2,
    title_drop=1.7,
    body_font=None,
    title_font=None,
    body_linespacing=1.45,
):
    rounded(ax, x, y, w, h, fc, ec, lw=lw, r=r, z=z)
    cx = x + w / 2
    ax.text(
        cx,
        y + h - title_drop,
        title,
        ha="center",
        va="top",
        fontsize=title_size,
        fontweight="bold",
        color=title_color,
        zorder=z + 1,
        family=title_font,
    )
    if body:
        top = y + h - title_drop - 2.5
        bottom = y + 1.0
        ax.text(
            cx,
            (top + bottom) / 2,
            body,
            ha="center",
            va="center",
            fontsize=body_size,
            color=body_color,
            zorder=z + 1,
            family=body_font,
            linespacing=body_linespacing,
        )


def arrow(ax, x1, y1, x2, y2, color=MUTED, lw=1.4, z=4):
    ax.add_patch(
        FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle="-|>",
            mutation_scale=12,
            linewidth=lw,
            color=color,
            shrinkA=0,
            shrinkB=0,
            zorder=z,
        )
    )


def main() -> None:
    fig = plt.figure(figsize=(14, 9.2), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    # ---------------------------------------------------------------- heading
    ax.text(3, 98.2, "VectorForge — system architecture", fontsize=20, fontweight="bold", color=INK, va="top")
    ax.text(
        3,
        93.1,
        "Vector search built from scratch: exact brute force + HNSW / IVF / IVF-PQ indexes · repository module in parentheses",
        fontsize=10,
        color=MUTED,
        va="top",
    )

    # ------------------------------------------------------------- interfaces
    interfaces = [
        ("CLI  (cli.py)", "python -m vectorforge\ncreate · add · add-batch\nbuild · search · info"),
        ("Python API / library", "from vectorforge import VectorForge\nembed the engine in your code\nVectorForge · 3 ANN index classes"),
        ("Demo app  (examples/)", "document_search.py\nfrom-scratch TF-IDF vectors\ncosine retrieval with HNSW"),
        ("Benchmarks  (bench/)", "benchmark.py\nscale runs (1k / 10k / 100k)\nef · M · ef_construction sweeps"),
    ]
    x0, w, gap, y, h = 3.0, 21.7, 2.4, 80.0, 10.2
    for i, (title, body) in enumerate(interfaces):
        bx = x0 + i * (w + gap)
        card(ax, bx, y, w, h, title, body, IF_FC, IF_EC, title_size=10.2, body_size=8.2, title_drop=1.5)
        arrow(ax, bx + w / 2, y, bx + w / 2, 74.0 + 0.1, color=IF_EC)

    # ---------------------------------------------------------------- facade
    card(
        ax,
        3,
        60,
        94,
        14,
        "VectorForge facade  (engine.py)",
        "owns VectorStore + BruteForceIndex + optional HnswIndex / IvfFlatIndex / IvfPqIndex   ·   add / add_batch (validated, index in sync)   ·   build_index\n"
        "search(query, k, mode='auto' | 'exact' | 'ann', ef_search / nprobe)   ·   save(path) / load(path)   ·   info()",
        FACADE_FC,
        FACADE_FC,
        title_color=FACADE_TITLE,
        body_color=FACADE_BODY,
        title_size=13.5,
        body_size=9.2,
        lw=1.6,
        title_drop=2.4,
    )

    # ------------------------------------------------------------------ core
    core_y, core_h, core_w = 34.0, 20.0, 22.0
    core_xs = (3.0, 27.0, 51.0, 75.0)
    card(
        ax, core_xs[0], core_y, core_w, core_h,
        "VectorStore  (store.py)",
        "unique string ids ↔ row index\ndimension + metric validation\nfloat32 (N × d) growable buffer\natomic add_batch (validate first)\nstandalone .vfstore save / load",
        STORE_FC, STORE_EC, title_size=10.2, body_size=7.9,
    )
    card(
        ax, core_xs[1], core_y, core_w, core_h,
        "BruteForceIndex (brute.py)",
        "exact Top-K, O(N · d) scan\nvectorised scoring (BLAS)\nargpartition + lexsort\nties → insertion order\nRecall@K / speedup baseline",
        BRUTE_FC, BRUTE_EC, title_size=10.2, body_size=7.9,
    )
    card(
        ax, core_xs[2], core_y, core_w, core_h,
        "HnswIndex (hnsw.py)",
        "layered navigable graph (M, ef)\nbest-first heap search, layer 0\ndiversity heuristic · seeded build\nincremental insert\ncosine: normalised + batched distances",
        HNSW_FC, HNSW_EC, title_size=10.2, body_size=7.9,
    )
    IVF_FC, IVF_EC = "#e6f5f7", "#1c8796"
    card(
        ax, core_xs[3], core_y, core_w, core_h,
        "IVF / PQ indexes",
        "(ivf.py · ivfpq.py · pq.py)\nIVF-Flat: k-means++ cells\nIVF-PQ: residual PQ codes · ADC\nProductQuantizer: subspace codebooks\nincremental encode · seeded training",
        IVF_FC, IVF_EC, title_size=10.2, body_size=7.9,
    )

    # facade -> core
    for cx, label in (
        (14, "owns / mutates"),
        (38, "delegates exact search"),
        (62, "builds + ANN search"),
        (86, "trains + probes"),
    ):
        arrow(ax, cx, 60, cx, core_y + core_h + 0.1, color="#35506b")
        ax.text(cx + 0.7, 57.15, label, ha="left", va="center", fontsize=7.4, color=MUTED, style="italic")

    # core dependencies: all three indexes read vectors from the store
    arrow(ax, 27, 44, 25.1, 44, color=DEP)
    ax.text(26, 45.4, "uses", ha="center", va="center", fontsize=6.8, color=MUTED)
    ax.plot([62, 62], [34, 30.3], color=DEP, lw=1.4, zorder=4)
    ax.plot([86, 86], [34, 30.3], color=DEP, lw=1.4, zorder=4)
    ax.plot([86, 14], [30.3, 30.3], color=DEP, lw=1.4, zorder=4)
    arrow(ax, 14, 30.3, 14, 34.0 + 0.05, color=DEP)
    ax.text(
        50, 30.3,
        " reads row vectors (ids ↔ row index) ",
        ha="center", va="center", fontsize=7.8, color=MUTED,
        bbox=dict(facecolor="white", edgecolor="none", pad=1.2), zorder=5,
    )

    # ----------------------------------------------------------- foundations
    rounded(ax, 3, 7.0, 94, 17.0, FOUND_FC, FOUND_EC, lw=1.2, z=1)
    ax.text(5.2, 22.7, "Foundations — shared by all core modules", ha="left", va="top",
            fontsize=9.8, fontweight="bold", color=MUTED, zorder=2)

    fy, fh = 8.9, 11.5
    card(
        ax, 5, fy, 29.0, fh,
        "metrics.py  (pure Python)",
        "cosine similarity · dot product · euclidean\nscore ↔ distance conversions (ordering)\nzero-vector cosine = 0.0 · dim checks\nexact reference for tests",
        SUB_FC, "#c2cbd4", title_color=INK, body_color=MUTED,
        title_size=9.6, body_size=7.8, lw=1.0, r=1.2, title_drop=1.4, body_linespacing=1.4,
    )
    card(
        ax, 36, fy, 38.0, fh,
        "Persistence  —  single .vf file",
        "magic 'VFORGE1\\n' + u64 header length + JSON header\n(dim, metric, ids, index type, params, levels, entry point)\nfloat32 vectors (N × d) + index state (HNSW adjacency,\nIVF centroids+labels, or IVF-PQ codes+codebooks) · atomic write · validated load",
        SUB_FC, "#c2cbd4", title_color=INK, body_color=MUTED,
        title_size=9.6, body_size=7.5, lw=1.0, r=1.2, title_drop=1.4, body_linespacing=1.4,
    )
    card(
        ax, 76, fy, 19.5, fh,
        "NumPy  —  helpers only",
        "dot · norms · float32 arrays\nargpartition / lexsort\n(no ANN / index libraries)",
        SUB_FC, "#c2cbd4", title_color=INK, body_color=MUTED,
        title_size=9.6, body_size=7.5, lw=1.0, r=1.2, title_drop=1.4, body_linespacing=1.4,
    )

    # ------------------------------------------------------------------ footer
    ax.text(3, 4.4, "Read as: interfaces → VectorForge facade → core engine → shared foundations.   Arrows = uses / depends on.",
            fontsize=8.6, color=MUTED, style="italic", va="center")
    ax.text(3, 1.9, "Exact: BruteForceIndex full scan.  ANN: HnswIndex (graph), IvfFlatIndex (lists) or IvfPqIndex (compressed codes).  Core algorithms from scratch; NumPy only for basic linear algebra.",
            fontsize=8.6, color=MUTED, style="italic", va="center")

    out = Path(__file__).resolve().parent
    fig.savefig(out / "architecture.png", dpi=160, facecolor="white")
    fig.savefig(out / "architecture.svg", facecolor="white")
    plt.close(fig)
    print(f"wrote {out / 'architecture.png'} and {out / 'architecture.svg'}")


if __name__ == "__main__":
    main()
