"""Optional ctypes bridge to the native C hot-path helpers.

The extension is strictly optional:

* if ``vectorforge/_native_build/libvectorforge_native.so`` (or ``.dylib`` /
  ``.dll``) exists, it is loaded with :mod:`ctypes` and used where it helps;
* otherwise (no compiler / library not built / load failure / disabled) every
  function returns ``None`` and the pure NumPy/Python reference path runs.

Environment:
    VECTORFORGE_DISABLE_NATIVE=1   force the pure NumPy fallback
    VECTORFORGE_NATIVE_LIB=/path   load an explicit shared library

Build with ``python3 -m vectorforge._native_build``.

The C code uses no Python or NumPy C API: pointers to contiguous float32 /
float64 / uint8 arrays are passed with ctypes.  ctypes releases the GIL around
the C calls, so batch search can overlap native scoring across threads.
"""

from __future__ import annotations

from contextlib import contextmanager
import ctypes
import os
from pathlib import Path

import numpy as np

_PKG_DIR = Path(__file__).resolve().parent
_BUILD_NAMES = (
    "libvectorforge_native.so",
    "libvectorforge_native.dylib",
    "vectorforge_native.dll",
    "_native.so",
)

_F32P = ctypes.POINTER(ctypes.c_float)
_F64P = ctypes.POINTER(ctypes.c_double)
_U8P = ctypes.POINTER(ctypes.c_uint8)
_U16P = ctypes.POINTER(ctypes.c_uint16)

_ENV_DISABLE = "VECTORFORGE_DISABLE_NATIVE"
_ENV_LIB = "VECTORFORGE_NATIVE_LIB"

_LIB: ctypes.CDLL | None = None
_LIB_PATH: str | None = None
_LOAD_ERROR: str | None = None
_ENABLED = os.environ.get(_ENV_DISABLE, "").strip().lower() not in (
    "1",
    "true",
    "yes",
    "on",
)


def _library_candidates() -> list[Path]:
    explicit = os.environ.get(_ENV_LIB)
    if explicit:
        return [Path(explicit)]
    paths: list[Path] = []
    build_dir = _PKG_DIR / "_native_build"
    for name in _BUILD_NAMES:
        paths.append(build_dir / name)
    for name in ("_native.so", "libvectorforge_native.so", "libvectorforge_native.dylib"):
        paths.append(_PKG_DIR / name)
    return paths


def _configure(lib: ctypes.CDLL) -> None:
    lib.vf_scan_l2.argtypes = [
        _F32P,
        _F32P,
        ctypes.c_int64,
        ctypes.c_int64,
        _F64P,
    ]
    lib.vf_scan_l2.restype = None
    for name, code_ptr in (
        ("vf_gather_sum_f64_u8", _U8P),
        ("vf_gather_sum_f64_u16", _U16P),
    ):
        fn = getattr(lib, name)
        fn.argtypes = [_F64P, code_ptr, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, _F64P]
        fn.restype = None
    lib.vf_gather_sum_f64_packed4.argtypes = [
        _F64P,
        _U8P,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        _F64P,
    ]
    lib.vf_gather_sum_f64_packed4.restype = None


def _load() -> None:
    global _LIB, _LIB_PATH, _LOAD_ERROR
    for path in _library_candidates():
        if not path.is_file():
            continue
        try:
            lib = ctypes.CDLL(str(path))
            _configure(lib)
        except (OSError, AttributeError) as exc:
            _LOAD_ERROR = f"{path}: {exc}"
            continue
        _LIB = lib
        _LIB_PATH = str(path)
        _LOAD_ERROR = None
        return
    if os.environ.get(_ENV_LIB):
        _LOAD_ERROR = f"explicit native library not usable: {os.environ[_ENV_LIB]}"


_load()


def available() -> bool:
    """True when the shared library is loaded (even if currently disabled)."""
    return _LIB is not None


def is_enabled() -> bool:
    return _LIB is not None and _ENABLED


def set_enabled(enabled: bool) -> None:
    """Enable/disable the native path in this process (for ablation/tests)."""
    global _ENABLED
    _ENABLED = bool(enabled)


@contextmanager
def disabled():
    """Temporarily force the pure NumPy/Python fallback path."""
    previous = _ENABLED
    set_enabled(False)
    try:
        yield
    finally:
        set_enabled(previous)


def status() -> dict:
    return {
        "available": _LIB is not None,
        "enabled": is_enabled(),
        "path": _LIB_PATH,
        "load_error": _LOAD_ERROR,
        "disabled_by_env": os.environ.get(_ENV_DISABLE),
    }


def _ptr_f32(arr: np.ndarray):
    return arr.ctypes.data_as(_F32P)


def _ptr_f64(arr: np.ndarray):
    return arr.ctypes.data_as(_F64P)


def scan_l2(vectors, query):
    """Native Euclidean distances, or ``None`` when unavailable/ineligible.

    Returns float64 L2 distances matching ``score_vectors(..., "euclidean")``.
    Only Euclidean is native: NumPy BLAS matvec beats the scalar C loop for
    cosine/dot, so those stay on the pure NumPy path.
    """
    if not is_enabled():
        return None
    vec = np.asarray(vectors)
    if vec.dtype != np.float32 or vec.ndim != 2 or not vec.flags.c_contiguous:
        return None
    q = np.asarray(query)
    if q.dtype != np.float32 or q.ndim != 1 or q.shape[0] != vec.shape[1]:
        return None
    if not q.flags.c_contiguous:
        q = np.ascontiguousarray(q)
    n, dim = vec.shape
    out = np.empty(n, dtype=np.float64)
    if n == 0:
        return out
    _LIB.vf_scan_l2(_ptr_f32(vec), _ptr_f32(q), n, dim, _ptr_f64(out))
    return out


def pq_apply_tables(tables, codes):
    """PQ ADC table gather, bit-compatible with ``ProductQuantizer.apply_tables``."""
    if not is_enabled():
        return None
    tab = np.asarray(tables)
    if tab.ndim != 2 or not tab.flags.c_contiguous:
        tab = np.ascontiguousarray(tab)
    if tab.ndim != 2:
        return None
    code_arr = np.asarray(codes)
    if code_arr.ndim != 2 or code_arr.shape[1] != tab.shape[0]:
        return None
    levels = tab.shape[1]
    if code_arr.dtype == np.uint8:
        if levels < 256 and code_arr.size and int(code_arr.max()) >= levels:
            return None
        code_arr = np.ascontiguousarray(code_arr)
        fn = _LIB.vf_gather_sum_f64_u8
        ptr = code_arr.ctypes.data_as(_U8P)
    elif code_arr.dtype == np.uint16:
        if levels < 65536 and code_arr.size and int(code_arr.max()) >= levels:
            return None
        code_arr = np.ascontiguousarray(code_arr)
        fn = _LIB.vf_gather_sum_f64_u16
        ptr = code_arr.ctypes.data_as(_U16P)
    else:
        # Integer codes from other dtypes (e.g. Python lists -> int64):
        # range-check before narrowing so C can never index out of bounds.
        if code_arr.size and (
            int(code_arr.min()) < 0 or int(code_arr.max()) >= levels
        ):
            return None
        if levels <= 256:
            code_arr = np.ascontiguousarray(code_arr, dtype=np.uint8)
            fn = _LIB.vf_gather_sum_f64_u8
            ptr = code_arr.ctypes.data_as(_U8P)
        else:
            code_arr = np.ascontiguousarray(code_arr, dtype=np.uint16)
            fn = _LIB.vf_gather_sum_f64_u16
            ptr = code_arr.ctypes.data_as(_U16P)
    n = code_arr.shape[0]
    out = np.empty(n, dtype=np.float64)
    if n == 0:
        return out
    tab64 = np.ascontiguousarray(tab, dtype=np.float64)
    fn(
        _ptr_f64(tab64),
        ptr,
        n,
        tab.shape[0],
        levels,
        _ptr_f64(out),
    )
    return out


def sq_gather(tables, codes, bits: int, dim: int):
    """SQ ADC table gather for 4-bit packed or 8-bit codes."""
    if not is_enabled() or bits not in (4, 8):
        return None
    tab = np.asarray(tables)
    if tab.ndim != 2 or not tab.flags.c_contiguous:
        tab = np.ascontiguousarray(tab)
    if tab.ndim != 2 or tab.shape[0] != dim:
        return None
    code_arr = np.asarray(codes)
    if code_arr.dtype != np.uint8:
        return None
    code_arr = np.ascontiguousarray(code_arr)
    levels = tab.shape[1]
    width = (dim + 1) // 2 if bits == 4 else dim
    if code_arr.ndim != 2 or code_arr.shape[1] != width:
        return None
    n = code_arr.shape[0]
    out = np.empty(n, dtype=np.float64)
    if n == 0:
        return out
    tab64 = np.ascontiguousarray(tab, dtype=np.float64)
    if bits == 4:
        _LIB.vf_gather_sum_f64_packed4(
            _ptr_f64(tab64),
            code_arr.ctypes.data_as(_U8P),
            n,
            dim,
            levels,
            _ptr_f64(out),
        )
    else:
        if code_arr.size and int(code_arr.max()) >= levels:
            return None
        _LIB.vf_gather_sum_f64_u8(
            _ptr_f64(tab64),
            code_arr.ctypes.data_as(_U8P),
            n,
            dim,
            levels,
            _ptr_f64(out),
        )
    return out
