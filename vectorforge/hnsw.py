"""HNSW (Hierarchical Navigable Small World) approximate nearest-neighbour index.

Implemented from scratch following Malkov & Yashunin (arXiv:1603.09320):

* ``_random_level``  - exponentially decaying node levels.
* ``_greedy``        - greedy search on the upper layers (ef = 1).
* ``_search_layer``  - best-first search with a bounded result heap (ef).
* ``_select_neighbors`` - Algorithm 4 diversity heuristic (optional).
* ``_insert_node``   - link new node on every layer down to 0, prune
  neighbours to ``M_max`` (``2 * M`` on layer 0, ``M`` above).

Only NumPy's basic linear algebra (dot product / norm) is used to evaluate
distances; the graph, heaps and search loop are all written here.  Node ids are
row positions in the attached ``VectorStore``; the store is append-only so
positions stay stable as vectors are added.

Cosine optimisation: rows are L2-normalised once (in a growable float32 buffer)
so a cosine distance is ``1 - dot(unit[a], unit[b])`` with no per-call norm.
"""

from __future__ import annotations

import heapq
import math
import random
import struct

import numpy as np

from .metrics import distance_to_score
from .store import VectorStore, as_vector, filter_predicate

_UINT32 = struct.Struct("<I")


def _validate_params(M: int, ef_construction: int, ef_search: int, seed: int) -> tuple[int, int, int, int]:
    for name, value, minimum in (
        ("M", M, 2),
        ("ef_construction", ef_construction, 1),
        ("ef_search", ef_search, 1),
    ):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError("seed must be an integer")
    return int(M), int(ef_construction), int(ef_search), int(seed)


class HnswIndex:
    def __init__(
        self,
        store: VectorStore,
        M: int = 16,
        ef_construction: int = 200,
        ef_search: int = 50,
        seed: int = 42,
        heuristic: bool = True,
    ):
        self.M, self.ef_construction, self.ef_search, self.seed = _validate_params(
            M, ef_construction, ef_search, seed
        )
        self.heuristic = bool(heuristic)
        self.store = store
        self._ml = 1.0 / math.log(self.M)
        self._rng = random.Random(self.seed)
        self._adj: list[list[list[int]]] = []  # _adj[node][layer] -> neighbour nodes
        self.entry_point: int | None = None
        self.max_level = -1
        # cos-only: growable buffer of L2-normalised rows, valid for rows < _unit_size
        self._unit: np.ndarray | None = None
        self._unit_size = 0

    # -------------------------------------------------------------- distances
    def _ensure_units(self) -> None:
        """Make normalised rows available for every vector currently stored."""
        if self.store.metric != "cosine":
            return
        vectors = self.store.vectors
        n = len(vectors)
        if self._unit is None:
            self._unit = np.empty((max(16, n), self.store.dim), dtype=np.float32)
            self._unit_size = 0
        elif self._unit.shape[0] < n:
            buf = np.empty((max(n, self._unit.shape[0] * 2), self.store.dim), dtype=np.float32)
            buf[: self._unit_size] = self._unit[: self._unit_size]
            self._unit = buf
        if n > self._unit_size:
            new = vectors[self._unit_size :]
            norms = np.linalg.norm(new.astype(np.float64), axis=1)
            unit = np.zeros_like(new, dtype=np.float32)
            nonzero = norms > 0
            unit[nonzero] = new[nonzero] / norms[nonzero, None]
            self._unit[self._unit_size : n] = unit
            self._unit_size = n

    def _dist_to_vec(self, q, unit, node: int) -> float:
        """Distance from a query to a stored node.

        q is a stored row (float32 vector); for cosine we pass its unit row,
        otherwise q is the raw query vector.  ``unit`` is the (already
        normalised) query for cosine, or None for other metrics.
        """
        metric = self.store.metric
        if metric == "dot":
            return -float(np.dot(q, self.store.vectors[node]))
        if metric == "cosine":
            return 1.0 - float(np.dot(unit, self._unit[node]))  # type: ignore[index]
        diff = q - self.store.vectors[node]
        return float(np.dot(diff, diff))

    def _dist_to_nodes(self, q, unit, nodes: list[int]) -> np.ndarray:
        """Distances from one query to several stored nodes, vectorised.

        Neighbours of an expanded graph node are scored in a single NumPy
        matvec instead of one tiny ``np.dot`` call per neighbour.
        """
        metric = self.store.metric
        if metric == "cosine":
            return 1.0 - (self._unit[nodes] @ unit)  # type: ignore[index]
        rows = self.store.vectors[nodes]
        if metric == "dot":
            return -(rows @ q)
        diff = rows - q
        return np.einsum("ij,ij->i", diff, diff)

    def _node_dists(self, a: int, nodes: list[int]) -> np.ndarray:
        """Distances from stored node ``a`` to each node in ``nodes``."""
        metric = self.store.metric
        if metric == "cosine":
            return 1.0 - (self._unit[nodes] @ self._unit[a])  # type: ignore[index]
        vectors = self.store.vectors
        rows = vectors[nodes]
        if metric == "dot":
            return -(rows @ vectors[a])
        diff = rows - vectors[a]
        return np.einsum("ij,ij->i", diff, diff)

    def _node_dist(self, a: int, b: int) -> float:
        """Distance between two stored nodes (used where short-circuiting helps)."""
        metric = self.store.metric
        if metric == "cosine":
            return 1.0 - float(np.dot(self._unit[a], self._unit[b]))  # type: ignore[index]
        vectors = self.store.vectors
        if metric == "dot":
            return -float(np.dot(vectors[a], vectors[b]))
        diff = vectors[a] - vectors[b]
        return float(np.dot(diff, diff))

    def _greedy(self, q, unit, entry: int, layer: int) -> int:
        best = entry
        best_d = self._dist_to_vec(q, unit, best)
        while True:
            neighbors = self._adj[best][layer]
            if not neighbors:
                return best
            dists = self._dist_to_nodes(q, unit, neighbors)
            i = int(np.argmin(dists))
            d = float(dists[i])
            if d < best_d:
                best, best_d = neighbors[i], d
            else:
                return best

    def _search_layer(
        self, q, unit, entry_points: list[int], ef: int, layer: int
    ) -> list[tuple[float, int]]:
        """Best-first search on one layer. Returns (distance, node) best-first."""
        visited = set(entry_points)
        candidates: list[tuple[float, int]] = []  # min-heap: closest first
        results: list[tuple[float, int]] = []  # max-heap via (-distance, -node)
        if entry_points:
            for ep, d in zip(entry_points, self._dist_to_nodes(q, unit, entry_points)):
                d = float(d)
                heapq.heappush(candidates, (d, ep))
                heapq.heappush(results, (-d, -ep))
        while candidates:
            d_c, c = heapq.heappop(candidates)
            worst = -results[0][0]
            if len(results) >= ef and d_c > worst:
                break
            fresh = []
            for nb in self._adj[c][layer]:
                if nb not in visited:
                    visited.add(nb)
                    fresh.append(nb)
            if not fresh:
                continue
            dists = self._dist_to_nodes(q, unit, fresh)
            for nb, d in zip(fresh, dists):
                d = float(d)
                if len(results) < ef or d < -results[0][0]:
                    heapq.heappush(candidates, (d, nb))
                    heapq.heappush(results, (-d, -nb))
                    if len(results) > ef:
                        heapq.heappop(results)
        return sorted((-nd, -nn) for nd, nn in results)

    # --------------------------------------------------------------- insertion
    def _random_level(self) -> int:
        u = self._rng.random()
        while u == 0.0:
            u = self._rng.random()
        return int(-math.log(u) * self._ml)

    def _select_neighbors(self, candidates: list[tuple[float, int]], m: int) -> list[tuple[float, int]]:
        """Pick up to m neighbours; candidate list must be sorted by distance."""
        if not self.heuristic or len(candidates) <= m:
            return candidates[:m]
        selected: list[tuple[float, int]] = []
        skipped: list[tuple[float, int]] = []
        for d, node in candidates:
            if len(selected) >= m:
                break
            if all(self._node_dist(node, other) >= d for _, other in selected):
                selected.append((d, node))
            else:
                skipped.append((d, node))
        if len(selected) < m:
            selected.extend(skipped[: m - len(selected)])
        return selected

    def _insert_node(self, node: int) -> None:
        q = self.store.vectors[node]
        unit = self._unit[node] if self.store.metric == "cosine" else None
        level = self._random_level()
        self._adj.append([[] for _ in range(level + 1)])
        if self.entry_point is None:
            self.entry_point = node
            self.max_level = level
            return
        ep = self.entry_point
        for layer in range(self.max_level, level, -1):
            ep = self._greedy(q, unit, ep, layer)
        for layer in range(min(level, self.max_level), -1, -1):
            found = self._search_layer(q, unit, [ep], self.ef_construction, layer)
            chosen = [n for _, n in self._select_neighbors(found, self.M)]
            self._adj[node][layer] = chosen
            max_links = 2 * self.M if layer == 0 else self.M
            for nb in chosen:
                links = self._adj[nb][layer]
                links.append(node)
                if len(links) > max_links:
                    order = np.argsort(self._node_dists(nb, links), kind="stable")
                    links[:] = [links[int(i)] for i in order[:max_links]]
            if found:
                ep = found[0][1]
        if level > self.max_level:
            self.entry_point = node
            self.max_level = level

    def build(self) -> "HnswIndex":
        """(Re)build the graph from all vectors currently in the store."""
        self._adj = []
        self.entry_point = None
        self.max_level = -1
        self._rng = random.Random(self.seed)
        self._unit = None
        self._unit_size = 0
        self._ensure_units()
        for node in range(len(self.store)):
            self._insert_node(node)
        return self

    def insert_row(self, row: int | None = None) -> None:
        """Insert one newly appended store row (rows must arrive in order)."""
        if row is None:
            row = len(self.store) - 1
        if row < 0 or row >= len(self.store):
            raise ValueError(f"row {row} out of range")
        if row != len(self._adj):
            raise ValueError(
                f"rows must be inserted in order: expected {len(self._adj)}, got {row}"
            )
        self._ensure_units()
        self._insert_node(row)

    # ------------------------------------------------------------------ search
    def search(
        self,
        query,
        k: int = 10,
        ef_search: int | None = None,
        filter=None,
    ) -> list[tuple[str, float]]:
        """Approximate top-k among alive rows matching ``filter``.

        Deleted rows stay in the graph and may be traversed, but they are
        never returned.  When the beam holds fewer than ``k`` allowed rows the
        layer search is retried with a wider beam (up to the store size), so
        fewer than ``k`` results only happen when fewer than ``k`` rows are
        allowed.  ``filter`` is a metadata dict (subset equality) or
        ``callable(metadata, id) -> bool``, combined with the alive mask.
        """
        from .brute import validate_k

        k = validate_k(k)
        if ef_search is not None and (
            isinstance(ef_search, bool) or not isinstance(ef_search, (int, np.integer)) or ef_search < 1
        ):
            raise ValueError("ef_search must be an integer >= 1")
        q = as_vector(query, self.store.dim)
        predicate = filter_predicate(self.store, filter)
        if k == 0 or self.entry_point is None:
            return []
        self._ensure_units()
        n = len(self.store)
        ef = min(max(int(ef_search) if ef_search is not None else self.ef_search, k), n)
        q_eff = q
        unit = None
        zero_query = False
        if self.store.metric == "cosine":
            qn = float(np.linalg.norm(q.astype(np.float64)))
            zero_query = qn == 0.0
            unit = q / qn if not zero_query else np.zeros(self.store.dim, dtype=np.float32)
            q_eff = None
        ep = self.entry_point
        for layer in range(self.max_level, 0, -1):
            ep = self._greedy(q_eff, unit, ep, layer)
        if predicate is None:
            alive_buf = self.store._alive_buf

            def allowed(node: int) -> bool:
                return bool(alive_buf[node])
        else:
            allowed = predicate
        while True:
            found = self._search_layer(q_eff, unit, [ep], ef, 0)
            selected = [(d, node) for d, node in found if allowed(node)][:k]
            if len(selected) >= k or ef >= n or len(found) < ef:
                break
            ef = min(n, max(ef + 1, ef * 2))
        metric = self.store.metric
        out = []
        for d, node in selected:
            score = distance_to_score(metric, d)
            if zero_query:
                score = 0.0
            out.append((self.store.id_at(node), score))
        return out

    # -------------------------------------------------------------- serialising
    def levels(self) -> list[int]:
        return [len(per_node) - 1 for per_node in self._adj]

    def edge_count(self) -> int:
        return sum(len(links) for per_node in self._adj for links in per_node)

    def memory_bytes(self) -> int:
        """Packed footprint: adjacency (uint32 count + ids) + normalised rows."""
        total = 0
        for per_node in self._adj:
            for links in per_node:
                total += 4 + 4 * len(links)
        if self.store.metric == "cosine":
            total += len(self.store) * self.store.dim * 4
        return total

    def meta(self) -> dict:
        return {
            "M": self.M,
            "ef_construction": self.ef_construction,
            "ef_search": self.ef_search,
            "seed": self.seed,
            "heuristic": self.heuristic,
            "entry_point": self.entry_point,
            "max_level": self.max_level,
            "levels": self.levels(),
        }

    def write_edges(self, f) -> None:
        for per_node in self._adj:
            for links in per_node:
                f.write(_UINT32.pack(len(links)))
                if links:
                    f.write(np.asarray(links, dtype="<u4").tobytes())

    @classmethod
    def from_edges(cls, store: VectorStore, meta: dict, f) -> "HnswIndex":
        index = cls(
            store,
            M=int(meta["M"]),
            ef_construction=int(meta["ef_construction"]),
            ef_search=int(meta["ef_search"]),
            seed=int(meta["seed"]),
            heuristic=bool(meta.get("heuristic", True)),
        )
        n = len(store)
        levels = meta.get("levels")
        if not isinstance(levels, list) or len(levels) != n:
            raise ValueError("corrupt index: levels do not match vector count")
        entry = meta.get("entry_point")
        if entry is not None and (not isinstance(entry, int) or not 0 <= entry < n):
            raise ValueError("corrupt index: invalid entry point")
        max_level = int(meta["max_level"])
        if n == 0 and (entry is not None or max_level != -1):
            raise ValueError("corrupt index: empty index has an entry point")
        if n > 0 and entry is None:
            raise ValueError("corrupt index: missing entry point")
        if entry is not None and meta.get("levels", [])[entry] != max_level:
            raise ValueError("corrupt index: entry point level does not match max_level")
        adjacency: list[list[list[int]]] = []
        max_links_any = 2 * index.M
        for node in range(n):
            level = levels[node]
            if isinstance(level, bool) or not isinstance(level, int) or level < 0 or level > max_level + 1:
                raise ValueError("corrupt index: invalid node level")
            per_node: list[list[int]] = []
            for _layer in range(level + 1):
                raw_count = f.read(4)
                if len(raw_count) != 4:
                    raise ValueError("corrupt index: truncated adjacency")
                (count,) = _UINT32.unpack(raw_count)
                if count > max_links_any:
                    raise ValueError("corrupt index: neighbour count too large")
                raw = f.read(4 * count)
                if len(raw) != 4 * count:
                    raise ValueError("corrupt index: truncated adjacency")
                links = [int(x) for x in np.frombuffer(raw, dtype="<u4")]
                if any(nb >= n or nb == node for nb in links) or len(set(links)) != len(links):
                    raise ValueError("corrupt index: invalid neighbour ids")
                per_node.append(links)
            adjacency.append(per_node)
        index._adj = adjacency
        index.entry_point = entry
        index.max_level = max_level
        index._ensure_units()
        return index
