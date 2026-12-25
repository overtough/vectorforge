"""Build the optional VectorForge native C helper.

Usage (from the repository root):
    python3 -m vectorforge._native_build            # build if missing/stale
    python3 -m vectorforge._native_build --force    # rebuild unconditionally

Compiles ``vectorforge/_native.c`` into
``vectorforge/_native_build/libvectorforge_native.so`` (``.dll`` on Windows)
with the system C compiler (``CC`` env var, else sysconfig's compiler, else
``cc``).  The extension is optional: without this step VectorForge falls back
to its pure NumPy/Python implementation automatically.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys
import sysconfig

PKG_DIR = Path(__file__).resolve().parent
SOURCE = PKG_DIR / "_native.c"
BUILD_DIR = PKG_DIR / "_native_build"
LIB_NAME = "vectorforge_native.dll" if os.name == "nt" else "libvectorforge_native.so"


def target_path() -> Path:
    return BUILD_DIR / LIB_NAME


def build(force: bool = False) -> Path:
    target = target_path()
    if not SOURCE.is_file():
        raise RuntimeError(f"native source missing: {SOURCE}")
    if target.is_file() and not force and target.stat().st_mtime >= SOURCE.stat().st_mtime:
        return target
    cc = os.environ.get("CC") or sysconfig.get_config_var("CC") or "cc"
    compiler = shlex.split(str(cc)) or ["cc"]
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    cmd = compiler + [
        "-O3",
        "-std=c99",
        "-fPIC",
        "-shared",
        str(SOURCE),
        "-o",
        str(tmp),
    ]
    if os.name == "nt":
        cmd.append("-lm")
    try:
        subprocess.run(cmd, check=True)
        os.replace(tmp, target)
    except (OSError, subprocess.CalledProcessError) as exc:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise RuntimeError(
            f"failed to build optional native helper with {compiler!r}: {exc}; "
            "the pure NumPy fallback still works"
        ) from exc
    return target


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Build the optional VectorForge native helper")
    parser.add_argument("--force", action="store_true", help="rebuild even if up to date")
    args = parser.parse_args(argv)
    try:
        path = build(force=args.force)
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
