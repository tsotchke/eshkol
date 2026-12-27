#!/usr/bin/env python3
"""Parallel AOT precompile cache warmer for Eshkol core/math stdlib modules.

Populates `ESHKOL_AOT_MODULE_CACHE_DIR` (or `--cache-dir`) with SHA-256 +
ABI-fingerprint keyed `.o`/`.bc` entries via `eshkol-run --shared-lib -c`
so repeated compilations of heavy `lib/core/*` and `lib/math/*` modules hit
the native AOT module cache instead of re-lowering LLVM IR from scratch.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Iterable, Sequence

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]

DEFAULT_CORE_MODULES: tuple[str, ...] = (
    "lib/core/ring.esk",
    "lib/core/groebner.esk",
    "lib/core/exact_linalg.esk",
    "lib/core/ad/rigorous_interval.esk",
    "lib/core/ad/interval_jet.esk",
    "lib/math/validated_ode.esk",
)


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def abi_fingerprint(compiler: pathlib.Path) -> str:
    proc = subprocess.run(
        [str(compiler), "--abi-fingerprint"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0 and proc.stdout.strip():
        return proc.stdout.strip()
    stat = compiler.stat()
    return f"{compiler.resolve()}:{stat.st_size}:{stat.st_mtime_ns}"


def _precompile_one(
    compiler: pathlib.Path,
    module_path: pathlib.Path,
    cache_dir: pathlib.Path,
    include_dir: pathlib.Path,
    opt_level: int,
) -> dict[str, object]:
    t0 = time.perf_counter()
    env = os.environ.copy()
    env["ESHKOL_AOT_MODULE_CACHE_DIR"] = str(cache_dir)

    with tempfile.TemporaryDirectory(prefix="eshkol_precompile_") as tmp:
        out_obj = pathlib.Path(tmp) / f"{module_path.stem}.o"
        cmd = [
            str(compiler),
            "--shared-lib",
            "-c",
            f"-O{opt_level}",
            "-I",
            str(include_dir),
            "-o",
            str(out_obj),
            str(module_path),
        ]
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if proc.returncode != 0 or not out_obj.is_file():
            return {
                "module": str(module_path),
                "ok": False,
                "returncode": proc.returncode,
                "elapsed_ms": elapsed_ms,
                "stderr": proc.stderr[-1000:],
            }
        cache_hit = "AOT module cache hit" in (proc.stdout + proc.stderr)
        return {
            "module": str(module_path),
            "ok": True,
            "sha256": sha256_file(module_path),
            "object_bytes": out_obj.stat().st_size,
            "cache_hit": cache_hit,
            "elapsed_ms": elapsed_ms,
        }


def precompile_modules(
    compiler: pathlib.Path,
    modules: Sequence[pathlib.Path],
    cache_dir: pathlib.Path,
    include_dir: pathlib.Path,
    *,
    opt_level: int = 2,
    jobs: int = 2,
) -> dict[str, object]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    fp = abi_fingerprint(compiler)
    results: list[dict[str, object]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        futs = [
            pool.submit(_precompile_one, compiler, m, cache_dir, include_dir, opt_level)
            for m in modules
        ]
        for fut in concurrent.futures.as_completed(futs):
            results.append(fut.result())

    results.sort(key=lambda r: str(r["module"]))
    manifest = {
        "schema": "eshkol-core-precompile-cache-v1",
        "abi_fingerprint": fp,
        "opt_level": opt_level,
        "cache_dir": str(cache_dir.resolve()),
        "ok": all(bool(r["ok"]) for r in results),
        "modules": results,
    }
    manifest_path = cache_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def parse_args(argv: Sequence[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Pre-warm Eshkol AOT core module cache.")
    p.add_argument(
        "--compiler",
        default=os.environ.get("ESHKOL_RUN") or shutil.which("eshkol-run") or "",
        help="Path to eshkol-run binary (default: $ESHKOL_RUN or PATH)",
    )
    p.add_argument(
        "--cache-dir",
        default=os.environ.get("ESHKOL_AOT_MODULE_CACHE_DIR")
        or str(pathlib.Path.home() / ".cache" / "eshkol" / "modules"),
        help="Target AOT module cache directory",
    )
    p.add_argument(
        "--include-dir",
        default=str(REPO_ROOT / "lib"),
        help="Module search path passed via -I",
    )
    p.add_argument("--opt-level", type=int, default=2, choices=(0, 1, 2, 3))
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("modules", nargs="*", help="Module .esk paths to precompile")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv if argv is not None else sys.argv[1:])
    if not args.compiler or not pathlib.Path(args.compiler).is_file():
        print("error: eshkol-run compiler not found; pass --compiler", file=sys.stderr)
        return 2

    raw_mods: Iterable[str] = args.modules or [str(REPO_ROOT / m) for m in DEFAULT_CORE_MODULES]
    mod_paths = [pathlib.Path(m).resolve() for m in raw_mods]
    manifest = precompile_modules(
        pathlib.Path(args.compiler).resolve(),
        mod_paths,
        pathlib.Path(args.cache_dir).resolve(),
        pathlib.Path(args.include_dir).resolve(),
        opt_level=args.opt_level,
        jobs=args.jobs,
    )
    print(json.dumps(manifest, indent=2))
    return 0 if manifest["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
