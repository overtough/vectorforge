"""Per-dimension affine scalar quantization (SQ) and a flat SQ index.

``ScalarQuantizer`` fits one affine codebook per dimension from the training
rows: ``lo[d] = min x[d]``, ``hi[d] = max x[d]`` and
``step[d] = (hi[d] - lo[d]) / (2^bits - 1)`` (``step = 0`` for a constant
dimension).  Encoding maps every coordinate to
``code = clip(floor((x - lo) / step + 0.5), 0, 2^bits - 1)`` (values outside the
training range clip to the end codes) and reconstruction is
``lo + code * step`` (``lo``/``step`` are float64).  ``bits`` is 4 (two codes
packed per uint8 byte: the even dimension in the low nibble, the odd in the
high nibble; an odd last dimension leaves its high nibble zero) or 8 (one
uint8 code per dimension).

``SqIndex`` trains the codebook on all current rows (no k-means, no random
state), stores only packed codes plus the tiny per-dimension codebooks, and
encodes rows inserted later against the existing ranges (ranges are retrained
only by ``build()``).  Search is asymmetric (ADC): the query stays
uncompressed and, per dimension and code level, a lookup table is built once:

* cosine / dot: ``table[d, c] = q[d] * (lo[d] + c * step[d])``; the table
  entries selected by a row's codes are summed into an approximate dot
  product (cosine divides by ``||q||`` and the stored norm of the
  reconstructed row).
* euclidean: ``table[d, c] = (q[d] - (lo[d] + c * step[d]))^2``; selected
  entries are summed and square-rooted into an approximate L2 distance.

Cosine keeps the exact-search zero rules: a zero query scores every row 0.0,
and a zero stored row scores 0.0 against any query (both detected from the
raw rows, before quantization).  Ties break by ascending row index.
"""

from __future__ import annotations

import numpy as np

from . import _native
from .brute import select_top_k, validate_k
from .metrics import HIGHER_IS_BETTER
from .store import VectorStore, as_vector, filter_predicate

DEFAULT_SQ_BITS = 8
SQ_BITS = (4, 8)


def _validate_dim(dim) -> int:
    if (
        isinstance(dim, bool)
        or not isinstance(dim, (int, np.integer))
        or int(dim) <= 0
    ):
        raise ValueError("dim must be a positive integer")
    return int(dim)


def _validate_bits(bits) -> int:
    if (
        isinstance(bits, bool)
        or not isinstance(bits, (int, np.integer))
        or int(bits) not in SQ_BITS
    ):
        raise ValueError("bits must be 4 or 8")
    return int(bits)


class ScalarQuantizer:
    def __init__(self, dim: int, bits: int = DEFAULT_SQ_BITS):
        self.dim = _validate_dim(dim)
        self.bits = _validate_bits(bits)
        self.levels = 1 << self.bits
        self.lo = np.zeros(self.dim, dtype=np.float64)
        self.step = np.zeros(self.dim, dtype=np.float64)
        self._fitted = False

    # ------------------------------------------------------------------ helpers
    @property
    def fitted(self) -> bool:
        return self._fitted

    @property
    def packed_width(self) -> int:
        return (self.dim + 1) // 2 if self.bits == 4 else self.dim

    def _check_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("ScalarQuantizer is not fitted; call fit() first")

    def _check_matrix(self, vectors) -> np.ndarray:
        arr = np.asarray(vectors, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != self.dim:
            raise ValueError(
                f"expected vectors of shape (n, {self.dim}), got {arr.shape}"
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError("vectors contain NaN or infinity")
        return arr

    def _check_codes(self, codes) -> np.ndarray:
        arr = np.asarray(codes)
        if arr.ndim != 2 or arr.shape[1] != self.dim:
            raise ValueError(
                f"expected codes of shape (n, {self.dim}), got {arr.shape}"
            )
        if not np.issubdtype(arr.dtype, np.integer):
            raise ValueError("codes must be an integer array")
        if arr.size and (int(arr.min()) < 0 or int(arr.max()) >= self.levels):
            raise ValueError("code out of range")
        return arr

    # ------------------------------------------------------------------ training
    def fit(self, vectors) -> "ScalarQuantizer":
        x = self._check_matrix(vectors)
        if len(x) == 0:
            raise ValueError("cannot fit on an empty matrix")
        lo = x.min(axis=0).astype(np.float64, copy=True)
        hi = x.max(axis=0).astype(np.float64, copy=True)
        self.lo = lo
        self.step = ((hi - lo) / float(self.levels - 1)).astype(np.float64, copy=True)
        self._fitted = True
        return self

    # ----------------------------------------------------------------- encoding
    def encode(self, vectors) -> np.ndarray:
        self._check_fitted()
        x = self._check_matrix(vectors)
        if len(x) == 0:
            return np.empty((0, self.dim), dtype=np.uint8)
        positive = self.step > 0.0
        safe_step = np.where(positive, self.step, 1.0)
        scaled = np.where(positive, (x - self.lo) / safe_step, 0.0)
        codes = np.floor(scaled + 0.5)
        codes = np.clip(codes, 0.0, float(self.levels - 1)).astype(np.uint8)
        return codes

    def reconstruct(self, codes) -> np.ndarray:
        self._check_fitted()
        arr = self._check_codes(codes)
        return self.lo + arr.astype(np.float64) * self.step

    def level_values(self) -> np.ndarray:
        """``(dim, levels)`` reconstructed coordinate values per code level."""
        self._check_fitted()
        steps = np.arange(self.levels, dtype=np.float64)
        return self.lo[:, None] + steps[None, :] * self.step[:, None]

    # ------------------------------------------------------------------ packing
    def pack_codes(self, codes) -> np.ndarray:
        arr = self._check_codes(codes)
        n = len(arr)
        if self.bits == 8:
            return arr.astype(np.uint8, copy=True)
        loose = arr.astype(np.uint8)
        out = np.zeros((n, self.packed_width), dtype=np.uint8)
        low = loose[:, 0::2]
        high = loose[:, 1::2]
        out[:, : low.shape[1]] = low
        out[:, : high.shape[1]] |= high << np.uint8(4)
        return out

    def unpack_codes(self, packed) -> np.ndarray:
        arr = np.asarray(packed)
        width = self.packed_width
        if arr.ndim != 2 or arr.shape[1] != width:
            raise ValueError(
                f"expected packed codes of shape (n, {width}), got {arr.shape}"
            )
        if not np.issubdtype(arr.dtype, np.integer):
            raise ValueError("packed codes must be an integer array")
        if arr.size and (int(arr.min()) < 0 or int(arr.max()) > 255):
            raise ValueError("packed codes out of byte range")
        data = arr.astype(np.uint8)
        n = len(data)
        if self.bits == 8:
            return data.astype(np.uint8, copy=True)
        if self.dim % 2 == 1 and n and np.any(data[:, -1] >> np.uint8(4)):
            raise ValueError("packed codes have non-zero padding bits")
        out = np.empty((n, self.dim), dtype=np.uint8)
        out[:, 0::2] = data & np.uint8(0x0F)
        out[:, 1::2] = (data >> np.uint8(4))[:, : self.dim // 2]
        return out

    # -------------------------------------------------------------- serialising
    def codebook_bytes(self) -> int:
        return int(self.lo.nbytes + self.step.nbytes)

    def meta(self) -> dict:
        return {
            "dim": self.dim,
            "bits": self.bits,
            "levels": self.levels,
            "packed": self.bits == 4,
        }


class SqIndex:
    def __init__(self, store: VectorStore, bits: int = DEFAULT_SQ_BITS):
        self.store = store
        self.dim = store.dim
        self.bits = _validate_bits(bits)
        self.quantizer = ScalarQuantizer(self.dim, bits=self.bits)
        self.codes = np.empty(
            (0, self.quantizer.packed_width), dtype=np.uint8
        )
        self._norm2 = np.empty(0, dtype=np.float64)
        self._zero_rows: np.ndarray | None = (
            np.empty(0, dtype=bool) if store.metric == "cosine" else None
        )

    # --------------------------------------------------------------- indexing
    def _refresh_derived(self, vectors: np.ndarray) -> None:
        """Recompute per-row reconstructed squared norms and cosine zero flags."""
        n = len(self.codes)
        if n == 0:
            self._norm2 = np.empty(0, dtype=np.float64)
        else:
            unpacked = self.quantizer.unpack_codes(self.codes)
            x_hat = self.quantizer.lo + unpacked.astype(np.float64) * self.quantizer.step
            self._norm2 = np.einsum("ij,ij->i", x_hat, x_hat)
        if self.store.metric == "cosine":
            self._zero_rows = ~np.any(vectors != 0, axis=1)
        else:
            self._zero_rows = None

    def build(self) -> "SqIndex":
        """Fit the per-dimension affine codebook on all rows and encode them."""
        self.quantizer = ScalarQuantizer(self.dim, bits=self.bits)
        vectors = self.store.vectors
        n = len(vectors)
        if n == 0:
            self.codes = np.empty(
                (0, self.quantizer.packed_width), dtype=np.uint8
            )
            self._norm2 = np.empty(0, dtype=np.float64)
            self._zero_rows = (
                np.empty(0, dtype=bool) if self.store.metric == "cosine" else None
            )
            return self
        self.quantizer.fit(vectors)
        self.codes = self.quantizer.pack_codes(self.quantizer.encode(vectors))
        self._refresh_derived(vectors)
        return self

    def insert_row(self, row: int | None = None) -> None:
        """Encode one newly stored row with the existing ranges."""
        if row is None:
            row = len(self.store) - 1
        if row < 0 or row >= len(self.store):
            raise ValueError(f"row {row} out of range")
        if row != len(self.codes):
            raise ValueError(
                f"rows must be inserted in order: expected {len(self.codes)}, got {row}"
            )
        if not self.quantizer.fitted:
            # Index was built over an empty store: fit on the current rows.
            self.quantizer.fit(self.store.vectors)
        vector = self.store.vectors[row : row + 1]
        packed = self.quantizer.pack_codes(self.quantizer.encode(vector))
        self.codes = np.concatenate([self.codes, packed], axis=0)
        unpacked = self.quantizer.unpack_codes(packed)
        x_hat = self.quantizer.lo + unpacked[0].astype(np.float64) * self.quantizer.step
        self._norm2 = np.append(self._norm2, float(np.dot(x_hat, x_hat)))
        if self._zero_rows is not None:
            is_zero = not bool(np.any(self.store.vectors[row] != 0))
            self._zero_rows = np.append(self._zero_rows, is_zero)

    # ------------------------------------------------------------------ search
    def search(
        self,
        query,
        k: int = 10,
        filter=None,
    ) -> list[tuple[str, float]]:
        """Top-k ADC scores among alive rows matching ``filter``.

        Every allowed row is scored on its quantized approximation; the query
        is not compressed.  Cosine zero rules and tie order follow exact search.
        """
        k = validate_k(k)
        q = as_vector(query, self.store.dim)
        predicate = filter_predicate(self.store, filter)
        n = len(self.store)
        if k == 0 or n == 0 or len(self.codes) == 0 or not self.quantizer.fitted:
            return []
        if predicate is None:
            rows = np.flatnonzero(self.store.alive)
        else:
            rows = np.fromiter(
                (row for row in range(n) if predicate(row)),
                dtype=np.int64,
            )
        if len(rows) == 0:
            return []
        q64 = q.astype(np.float64)
        table = self.quantizer.level_values()  # (dim, levels) reconstructed values
        metric = self.store.metric
        codes_rows = self.codes[rows]
        if metric == "euclidean":
            diff = q64[:, None] - table
            tables = np.ascontiguousarray(diff * diff, dtype=np.float64)
            gathered = _native.sq_gather(tables, codes_rows, self.bits, self.dim)
            if gathered is not None:
                scores = np.sqrt(np.maximum(gathered, 0.0))
            else:
                unpacked = self.quantizer.unpack_codes(codes_rows)
                dims = np.arange(self.dim)[None, :]
                sq = tables[dims, unpacked].sum(axis=1)
                scores = np.sqrt(np.maximum(sq, 0.0))
        else:
            dot_table = q64[:, None] * table
            tables = np.ascontiguousarray(dot_table, dtype=np.float64)
            gathered = _native.sq_gather(tables, codes_rows, self.bits, self.dim)
            if gathered is not None:
                dots = gathered
            else:
                unpacked = self.quantizer.unpack_codes(codes_rows)
                dims = np.arange(self.dim)[None, :]
                dots = tables[dims, unpacked].sum(axis=1)
            if metric == "dot":
                scores = dots
            else:
                scores = np.zeros(len(rows), dtype=np.float64)
                q_norm = float(np.linalg.norm(q64))
                if q_norm > 0.0:
                    norms = np.sqrt(np.maximum(self._norm2[rows], 0.0))
                    denom = q_norm * norms
                    nonzero = denom > 0.0
                    np.divide(dots, denom, out=scores, where=nonzero)
                    np.clip(scores, -1.0, 1.0, out=scores)
                if self._zero_rows is not None:
                    scores[self._zero_rows[rows]] = 0.0
        chosen = select_top_k(scores, k, HIGHER_IS_BETTER[metric])
        return [(self.store.id_at(int(rows[i])), float(scores[i])) for i in chosen]

    # -------------------------------------------------------------- serialising
    def memory_bytes(self) -> int:
        total = (
            self.quantizer.codebook_bytes()
            + int(self.codes.nbytes)
            + int(self._norm2.nbytes)
        )
        if self._zero_rows is not None:
            total += int(self._zero_rows.nbytes)
        return total

    def codes_bytes(self) -> int:
        return int(self.codes.nbytes)

    def codebook_bytes(self) -> int:
        return self.quantizer.codebook_bytes()

    def meta(self) -> dict:
        return {
            "type": "sq",
            "dim": self.dim,
            "bits": self.bits,
            "levels": self.quantizer.levels,
            "packed": self.bits == 4,
            "fitted": self.quantizer.fitted,
            "stored": int(len(self.codes)),
            "codes_shape": [int(len(self.codes)), int(self.codes.shape[1])],
            "codes_bytes": self.codes_bytes(),
            "codebook_bytes": self.codebook_bytes(),
            "memory_bytes": self.memory_bytes(),
        }

    def write_state(self, f) -> None:
        """Write (if fitted) float64 lo/step codebooks, then uint8 codes."""
        if self.quantizer.fitted:
            f.write(np.ascontiguousarray(self.quantizer.lo, dtype="<f8").tobytes())
            f.write(np.ascontiguousarray(self.quantizer.step, dtype="<f8").tobytes())
        f.write(np.ascontiguousarray(self.codes, dtype="<u1").tobytes())

    @classmethod
    def from_state(cls, store: VectorStore, meta: dict, f) -> "SqIndex":
        bits = meta.get("bits")
        if isinstance(bits, bool) or not isinstance(bits, int):
            raise ValueError("corrupt index: bad SQ metadata")
        try:
            index = cls(store, bits=bits)
        except ValueError as exc:
            raise ValueError("corrupt index: bad SQ metadata") from exc
        if "packed" in meta:
            packed = meta["packed"]
            if not isinstance(packed, bool) or packed != (index.bits == 4):
                raise ValueError("corrupt index: SQ packing mismatch")
        if "levels" in meta:
            levels = meta["levels"]
            if (
                isinstance(levels, bool)
                or not isinstance(levels, int)
                or levels != index.quantizer.levels
            ):
                raise ValueError("corrupt index: SQ level count mismatch")
        fitted = meta.get("fitted")
        if not isinstance(fitted, bool):
            raise ValueError("corrupt index: bad SQ fitted flag")
        n = len(store)
        if "stored" in meta:
            stored = meta["stored"]
            if isinstance(stored, bool) or not isinstance(stored, int) or stored != n:
                raise ValueError("corrupt index: SQ row count mismatch")
        width = index.quantizer.packed_width
        if "codes_shape" in meta:
            shape = meta["codes_shape"]
            if not isinstance(shape, list) or shape != [n, width]:
                raise ValueError("corrupt index: SQ codes shape mismatch")
        if fitted:
            dim = index.dim
            raw = f.read(2 * dim * 8)
            if len(raw) != 2 * dim * 8:
                raise ValueError("corrupt index: truncated SQ codebook")
            lo, step = np.frombuffer(raw, dtype="<f8").reshape(2, dim)
            if not np.all(np.isfinite(lo)) or not np.all(np.isfinite(step)):
                raise ValueError("corrupt index: non-finite SQ codebook")
            if np.any(step < 0.0):
                raise ValueError("corrupt index: negative SQ step")
            index.quantizer.lo = lo.astype(np.float64, copy=True)
            index.quantizer.step = step.astype(np.float64, copy=True)
            index.quantizer._fitted = True
        elif n > 0:
            raise ValueError("corrupt index: SQ rows without a fitted quantizer")
        expected = n * width
        raw = f.read(expected)
        if len(raw) != expected:
            raise ValueError("corrupt index: truncated SQ codes")
        codes = np.frombuffer(raw, dtype=np.uint8).reshape(n, width).astype(
            np.uint8, copy=True
        )
        try:
            index.quantizer.unpack_codes(codes)
        except ValueError as exc:
            raise ValueError("corrupt index: invalid SQ codes") from exc
        index.codes = codes
        if fitted and n > 0:
            index._refresh_derived(store.vectors)
        else:
            index._norm2 = np.empty(0, dtype=np.float64)
            index._zero_rows = (
                np.empty(0, dtype=bool) if store.metric == "cosine" else None
            )
        return index
