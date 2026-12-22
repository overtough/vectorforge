"""Compare the baseline (per-neighbour np.dot) with the batched-distance run.

Reads the committed JSON results and prints build / query latency changes on
the identical benchmark protocol.  Run from the repository root:
    python -m bench.ablation.compare
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = json.loads((HERE / "baseline_per_neighbor" / "scale.json").read_text())
CUR = json.loads((HERE.parent / "results" / "scale.json").read_text())


def main() -> None:
    base = {(r["dataset"], r["n"]): r for r in BASE}
    print(f"{'dataset':10s} {'n':>7s} {'build base':>10s} {'build new':>10s} {'build Δ':>8s}"
          f" {'ann base':>9s} {'ann new':>9s} {'ann Δ':>8s} {'recall base':>11s} {'recall new':>10s}")
    for row in CUR:
        b = base.get((row["dataset"], row["n"]))
        if not b:
            continue
        bd = (row["build_s"] / b["build_s"] - 1.0) * 100.0
        ad = (row["ann_ms"] / b["ann_ms"] - 1.0) * 100.0
        print(f"{row['dataset']:10s} {row['n']:7d} {b['build_s']:10.2f} {row['build_s']:10.2f} {bd:+7.1f}%"
              f" {b['ann_ms']:9.3f} {row['ann_ms']:9.3f} {ad:+7.1f}%"
              f" {b['recall']:11.4f} {row['recall']:10.4f}")


if __name__ == "__main__":
    main()
