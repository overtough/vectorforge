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
IVF_FC, IVF_EC = "#e6f5f7", "#1c8796"
LSH_FC, LSH_EC = "#fdeef4", "#b04278"
SQ_FC, SQ_EC = "#eef4e4", "#5a7d2b"
NATIVE_FC, NATIVE_EC = "#f2f0fa", "#5c5794"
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
    )
    if body:
        top = y + h - title_drop - 2.3
        bottom = y + 0.9
        ax.text(
            cx,
            (top + bottom) / 2,
            body,
            ha="center",
            va="center",
            fontsize=body_size,
            color=body_color,
            zorder=z + 1,
            linespacing=body_linespacing,
        )


def arrow(ax, x1, y1, x2, y2, color=MUTED, lw=1.4, z=4, mutation=11):
    ax.add_patch(
        FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle="-|>",
            mutation_scale=mutation,
            linewidth=lw,
            color=color,
            shrinkA=0,
            shrinkB=0,
            zorder=z,
        )
    )


def main() -> None:
    fig = plt.figure(figsize=(16, 11.4), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    # ---------------------------------------------------------------- heading
    ax.text(3, 98.8, "VectorForge — system architecture", fontsize=21, fontweight="bold", color=INK, va="top")
    ax.text(
        3,
        94.4,
        "Vector search built from scratch: exact brute force + HNSW / IVF-Flat / IVF-PQ (exact rerank) / LSH / SQ  ·  repository module in parentheses",
        fontsize=9.6,
        color=MUTED,
        va="top",
    )

    # ------------------------------------------------------------- interfaces
    interfaces = [
        (
            "CLI  (cli.py)",
            "create · add · delete · add-batch\nbuild · search · search-batch · info\nJSON output · metadata + filters",
        ),
        (
            "Python API / library",
            "VectorForge facade + five index classes\nadd / delete / metadata / filter\nsearch · search_batch · save / load",
        ),
        (
            "Demos  (examples/)",
            "document_search.py · TF-IDF + HNSW\nsemantic_search.py · MiniLM 384-d\noptional requirements-demo.txt / .[demo]",
        ),
        (
            "Web UI  (web/app.py)",
            "Flask: / · /search · /api/search\n/media allow-list · exact/HNSW/IVF\nlocal offline demo · 13 UI tests",
        ),
        (
            "Benchmarks  (bench/)",
            "HNSW · IVF · IVF-PQ + rerank sweep\nparallel batch · optimization ablation\n1M scale · committed results + plots",
        ),
    ]
    x0, w, gap, y, h = 3.0, 17.3, 1.85, 82.8, 9.4
    for i, (title, body) in enumerate(interfaces):
        bx = x0 + i * (w + gap)
        card(
            ax, bx, y, w, h, title, body, IF_FC, IF_EC,
            title_size=9.9, body_size=7.45, title_drop=1.45, body_linespacing=1.32,
        )
        arrow(ax, bx + w / 2, y, bx + w / 2, 78.05, color=IF_EC)

    # ---------------------------------------------------------------- facade
    card(
        ax,
        3,
        66.0,
        94,
        12.0,
        "VectorForge facade  (engine.py)",
        "owns VectorStore (metadata, tombstones, alive mask) + BruteForceIndex + optional one of HnswIndex / IvfFlatIndex / IvfPqIndex / LshIndex / SqIndex\n"
        "add / add_batch / delete(id) · metadata_of(id) · build_index(type, params) · search / search_batch(mode, filter, index overrides) · save / load (.vf v4) · info\n"
        "every search combines the alive mask with the optional metadata filter; the exact path scans contiguous rows when no tombstones or filter are active",
        FACADE_FC,
        FACADE_FC,
        title_color=FACADE_TITLE,
        body_color=FACADE_BODY,
        title_size=13.2,
        body_size=8.3,
        lw=1.6,
        title_drop=2.15,
        body_linespacing=1.4,
    )

    # ------------------------------------------- storage, exact path, native
    sy, sh = 45.6, 14.4
    store_x, store_w = 3.0, 34.0
    brute_x, brute_w = 39.2, 27.0
    native_x, native_w = 68.4, 28.6

    card(
        ax, store_x, sy, store_w, sh,
        "VectorStore  (store.py)",
        "unique ids ↔ row index · growable float32 (N × dim) buffer\n"
        "per-row JSON metadata + alive/tombstone mask\n"
        "validated inserts: shape, finite, metadata, duplicate ids\n"
        "active_count / deleted_count; deleted ids stay taken\n"
        ".vfstore v2 round-trip (loads v1) · atomic save",
        STORE_FC, STORE_EC, title_size=10.4, body_size=7.35, title_drop=1.55, body_linespacing=1.38,
    )
    card(
        ax, brute_x, sy, brute_w, sh,
        "BruteForceIndex  (brute.py)",
        "exact Top-K baseline, O(N · d) scan\n"
        "contiguous direct scan without tombstones/filter\n"
        "allowed-row mask otherwise; cached row norms\n"
        "argpartition + lexsort · ties → row order\n"
        "select_top_k shared by exact + ANN",
        BRUTE_FC, BRUTE_EC, title_size=9.9, body_size=7.35, title_drop=1.55, body_linespacing=1.38,
    )
    card(
        ax, native_x, sy, native_w, sh,
        "Optional native helper  (_native.c · _native.py)",
        "ctypes shared library · no Python/NumPy C API\n"
        "Euclidean scan · PQ/SQ ADC table gathers\n"
        "missing or disabled → pure NumPy/Python fallback\n"
        "build: python3 -m vectorforge._native_build\n"
        "VECTORFORGE_DISABLE_NATIVE=1 forces fallback",
        NATIVE_FC, NATIVE_EC, title_size=9.7, body_size=7.15, title_drop=1.55, body_linespacing=1.38,
    )

    for cx in (store_x + store_w / 2, brute_x + brute_w / 2, native_x + native_w / 2):
        arrow(ax, cx, 66.0, cx, sy + sh + 0.08)
    ax.text(store_x + store_w / 2 + 0.8, 62.9, "owns", ha="left", va="center", fontsize=7.1, color=MUTED, style="italic")
    ax.text(brute_x + brute_w / 2 + 0.8, 62.9, "exact path", ha="left", va="center", fontsize=7.1, color=MUTED, style="italic")
    ax.text(native_x + native_w / 2 + 0.8, 62.9, "optional", ha="left", va="center", fontsize=7.1, color=MUTED, style="italic")

    # ------------------------------------------------------------- ANN row
    ay, ah = 24.0, 17.8
    ann_cards = [
        (
            "HnswIndex  (hnsw.py)", HNSW_FC, HNSW_EC,
            "layered navigable graph (M, ef)\n"
            "seeded build + incremental insert\n"
            "best-first heap search, layer 0\n"
            "cosine unit cache · batched neighbour distances\n"
            "alive/filter aware · extends search beam\n"
            "build + query graph is pure Python",
        ),
        (
            "IvfFlatIndex  (ivf.py)", IVF_FC, IVF_EC,
            "from-scratch k-means++ / Lloyd cells\n"
            "nlist · nprobe · kmeans_iters · seed\n"
            "inverted lists keyed by cluster label\n"
            "probes past deleted/filtered rows\n"
            "nprobe = nlist matches exact results\n"
            "incremental insert assigns existing cells",
        ),
        (
            "IvfPqIndex + ProductQuantizer\n(ivfpq.py · pq.py)", IVF_FC, IVF_EC,
            "coarse IVF cells + residual PQ codes\n"
            "n_subquantizers · n_centroids · ADC tables\n"
            "uint8 / uint16 codes + subspace codebooks\n"
            "rerank_k > 0: exact rescore of ADC shortlist\n"
            "incremental encode · 16 B/vec at M=16\n"
            "lossy ADC unless reranked",
        ),
        (
            "LshIndex  (lsh.py)", LSH_FC, LSH_EC,
            "random-hyperplane SimHash buckets\n"
            "n_tables · hash_bits · probe radius · seed\n"
            "stored row signatures per table\n"
            "Hamming-ball probing + exact rescore\n"
            "zero query / full probe / shortfall → exact\n"
            "dot + euclidean hash via exact embeddings",
        ),
        (
            "SqIndex + ScalarQuantizer  (sq.py)", SQ_FC, SQ_EC,
            "per-dimension affine 4-bit (packed) / 8-bit\n"
            "lo/step codebook + packed uint8 codes\n"
            "asymmetric ADC gather table per query\n"
            "exact cosine zero rules · ties by row\n"
            "incremental encode against fixed ranges\n"
            "flat scan of allowed rows",
        ),
    ]
    aw = 17.3
    for i, (title, fc, ec, body) in enumerate(ann_cards):
        bx = x0 + i * (aw + gap)
        card(
            ax, bx, ay, aw, ah, title, body, fc, ec,
            title_size=9.3, body_size=7.05, title_drop=1.5, body_linespacing=1.34,
        )

    # facade -> ANN row via left margin + horizontal bus between the rows
    bus_y = 43.15
    ax.plot([3.0, 1.35, 1.35], [69.2, 69.2, bus_y], color="#35506b", lw=1.4, zorder=4)
    ax.plot([1.35, 88.25], [bus_y, bus_y], color="#35506b", lw=1.4, zorder=4)
    for i in range(5):
        cx = x0 + i * (aw + gap) + aw / 2
        arrow(ax, cx, bus_y, cx, ay + ah + 0.08, color="#35506b", mutation=10)
    ax.text(
        49.95, 44.15,
        "attaches one ANN index · all five read rows, metadata and alive flags from VectorStore",
        ha="center", va="center", fontsize=7.15, color=MUTED, style="italic",
        bbox=dict(facecolor="white", edgecolor="none", pad=1.0), zorder=5,
    )

    # ------------------------------------------------------------ foundations
    rounded(ax, 3, 4.8, 94, 14.8, FOUND_FC, FOUND_EC, lw=1.2, z=1)
    ax.text(5.2, 18.9, "Foundations — shared by all core modules", ha="left", va="top",
            fontsize=9.6, fontweight="bold", color=MUTED, zorder=2)

    fy, fh = 6.3, 11.2
    card(
        ax, 5, fy, 23.5, fh,
        "metrics.py  (pure Python)",
        "cosine similarity · dot product · euclidean\n"
        "score ↔ distance conversions (ordering)\n"
        "zero-vector cosine = 0.0 · dim checks\n"
        "exact reference for tests",
        SUB_FC, "#c2cbd4", title_color=INK, body_color=MUTED,
        title_size=9.2, body_size=7.05, title_drop=1.4, body_linespacing=1.34, lw=1.0, r=1.2,
    )
    card(
        ax, 30.3, fy, 43.4, fh,
        "Persistence  —  single .vf v4 file  ·  optional .vfstore v2",
        "magic 'VFORGE1\\n' + u64 header length + JSON header (dim, metric, count, ids, metadata, alive, index params) + float32 vectors\n"
        "index state: HNSW adjacency · IVF centroids+labels · IVF-PQ codes+codebooks · LSH hyperplanes+signatures · SQ lo/step+codes\n"
        "loads v1–v4; old versions default metadata {} and all alive; v4 files without lsh/sq keys still load; atomic write + validated load\n"
        ".vfstore v2 embeds metadata + alive flags (v1 still loads)",
        SUB_FC, "#c2cbd4", title_color=INK, body_color=MUTED,
        title_size=9.2, body_size=6.95, title_drop=1.4, body_linespacing=1.32, lw=1.0, r=1.2,
    )
    card(
        ax, 75.5, fy, 19.5, fh,
        "NumPy  —  helpers only",
        "dot · norms · matrix products\n"
        "argpartition / lexsort\n"
        "no ANN / index libraries\n"
        "optional C helper is local",
        SUB_FC, "#c2cbd4", title_color=INK, body_color=MUTED,
        title_size=9.2, body_size=7.05, title_drop=1.4, body_linespacing=1.34, lw=1.0, r=1.2,
    )

    # ------------------------------------------------------------------ footer
    ax.text(
        3, 3.05,
        "Read as: interfaces → VectorForge facade → core indexes → shared foundations.   Arrows = owns / routes / uses.   Optional demo dependencies (Flask, sentence-transformers) never enter the core.",
        fontsize=7.65, color=MUTED, style="italic", va="center",
    )
    ax.text(
        3, 1.15,
        "Exact: BruteForceIndex full scan.  ANN: one of the five from-scratch indexes above.  Metadata filters and tombstones apply in every search mode; deleted rows are never returned.",
        fontsize=7.65, color=MUTED, style="italic", va="center",
    )

    out = Path(__file__).resolve().parent
    fig.savefig(out / "architecture.png", dpi=160, facecolor="white")
    svg_path = out / "architecture.svg"
    fig.savefig(svg_path, facecolor="white")
    # matplotlib's SVG backend leaves spaces on some path lines; strip them so
    # the committed SVG has a clean diff (the drawing is unchanged).
    svg_path.write_text(
        "\n".join(line.rstrip() for line in svg_path.read_text(encoding="utf-8").splitlines()) + "\n",
        encoding="utf-8",
    )
    plt.close(fig)
    print(f"wrote {out / 'architecture.png'} and {out / 'architecture.svg'}")


if __name__ == "__main__":
    main()
