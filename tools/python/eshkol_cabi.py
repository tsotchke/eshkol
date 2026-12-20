"""
tools/python/eshkol_cabi.py -- Drop-in Python / NumPy / C-ABI Kernel Interop
Bridge for Eshkol (`v1.4.1-python-cabi-kernel-interop`).

Compiles any Eshkol AD / math / exact-arithmetic kernel into a native shared
library (`eshkol-run --shared-lib -O 2`) cached by SHA-256(source + compiler +
ABI), loads it in-process via `ctypes`, initializes the OALR arena once via
`__eshkol_lib_init__(get_global_arena())`, and exposes exported Eshkol
functions directly as native Python callables with zero IPC/serialization
overhead and explicit exactness-preservation guards.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

VALUE_NULL = 0
VALUE_INT64 = 1
VALUE_DOUBLE = 2
VALUE_BOOL = 3
VALUE_HEAP_PTR = 8

EXACT_FLAG = 0x10
INEXACT_FLAG = 0x20


class ExactnessDemotionError(TypeError):
    """Raised when `require_exact=True` is requested and the kernel returned an inexact value."""


class _TaggedData(ctypes.Union):
    _fields_ = [
        ("int_val", ctypes.c_int64),
        ("double_val", ctypes.c_double),
        ("ptr_val", ctypes.c_uint64),
    ]


class EshkolTaggedValue(ctypes.Structure):
    """Exact 16-byte C ABI mirror of `eshkol_tagged_value_t` (<eshkol/eshkol.h>)."""

    _fields_ = [
        ("type", ctypes.c_uint8),
        ("flags", ctypes.c_uint8),
        ("reserved", ctypes.c_uint16),
        ("data", _TaggedData),
    ]


def to_tagged(value: Any) -> EshkolTaggedValue:
    tv = EshkolTaggedValue()
    tv.reserved = 0
    if isinstance(value, EshkolTaggedValue):
        return value
    if isinstance(value, bool):
        tv.type = VALUE_BOOL
        tv.flags = EXACT_FLAG
        tv.data.int_val = 1 if value else 0
        return tv
    if isinstance(value, int):
        tv.type = VALUE_INT64
        tv.flags = EXACT_FLAG
        tv.data.int_val = value
        return tv
    if isinstance(value, float):
        tv.type = VALUE_DOUBLE
        tv.flags = INEXACT_FLAG
        tv.data.double_val = value
        return tv
    raise TypeError(f"Unsupported Python -> Eshkol C-ABI argument type: {type(value).__name__}")


def from_tagged(tv: EshkolTaggedValue, *, require_exact: bool = False) -> Any:
    if require_exact and (tv.flags & INEXACT_FLAG):
        raise ExactnessDemotionError(
            f"Silent demotion refused: expected exact value, got type={tv.type} flags=0x{tv.flags:02x}"
        )
    if tv.type == VALUE_INT64:
        return int(tv.data.int_val)
    if tv.type == VALUE_DOUBLE:
        if require_exact:
            raise ExactnessDemotionError("Silent demotion refused: expected exact value, got DOUBLE")
        return float(tv.data.double_val)
    if tv.type == VALUE_BOOL:
        return bool(tv.data.int_val)
    if tv.type == VALUE_NULL:
        return None
    return tv


def _shared_lib_suffix() -> str:
    sys_name = platform.system()
    if sys_name == "Darwin":
        return ".dylib"
    if sys_name == "Windows":
        return ".dll"
    return ".so"


class EshkolKernelLibrary:
    """In-process compiled Eshkol shared library callable directly from Python."""

    def __init__(self, lib_path: Path, *, cache_hit: bool = False):
        self.lib_path = Path(lib_path)
        self.cache_hit = cache_hit
        self._cdll = ctypes.CDLL(str(self.lib_path))
        lib_init = self._cdll["__eshkol_lib_init__"]
        lib_init.argtypes = [ctypes.c_void_p]
        lib_init.restype = None
        get_arena = self._cdll["get_global_arena"]
        get_arena.restype = ctypes.c_void_p
        lib_init(get_arena())
        self._fn_cache: dict[tuple[str, int], Any] = {}

    @classmethod
    def compile(
        cls,
        source: str,
        *,
        eshkol_run: Optional[str | Path] = None,
        build_dir: Optional[str | Path] = None,
        lib_dir: Optional[str | Path] = None,
        cache_dir: Optional[str | Path] = None,
        opt_level: int = 2,
    ) -> "EshkolKernelLibrary":
        compiler = Path(eshkol_run) if eshkol_run else Path(shutil.which("eshkol-run") or "eshkol-run")
        compiler_resolved = str(compiler.resolve()) if compiler.exists() else str(compiler)
        bdir = Path(build_dir).resolve() if build_dir else compiler.resolve().parent
        ldir = Path(lib_dir).resolve() if lib_dir else (bdir.parent / "lib")

        key_h = hashlib.sha256()
        key_h.update(source.encode("utf-8"))
        key_h.update(b"\0")
        key_h.update(compiler_resolved.encode("utf-8"))
        key_h.update(b"\0")
        key_h.update(str(bdir).encode("utf-8"))
        key_h.update(f"\0O{opt_level}".encode("utf-8"))
        digest = key_h.hexdigest()[:24]

        cdir = Path(cache_dir) if cache_dir else Path(tempfile.gettempdir()) / "eshkol-py-cabi-cache"
        cdir.mkdir(parents=True, exist_ok=True)
        out_lib = cdir / f"eshkol_kernel_{digest}{_shared_lib_suffix()}"

        if out_lib.exists() and out_lib.stat().st_size > 0:
            return cls(out_lib, cache_hit=True)

        src_file = cdir / f"eshkol_kernel_{digest}.esk"
        src_file.write_text(source, encoding="utf-8")

        env = os.environ.copy()
        if ldir.exists():
            env["ESHKOL_PATH"] = str(ldir)

        cmd = [
            str(compiler),
            "--shared-lib",
            "-O",
            str(opt_level),
            f"-L{bdir}",
            "-o",
            str(out_lib),
            str(src_file),
        ]
        res = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(
                f"eshkol-run --shared-lib failed (rc={res.returncode}):\n{res.stdout}\n{res.stderr}"
            )
        return cls(out_lib, cache_hit=False)

    def _resolve(self, name: str, arity: int):
        key = (name, arity)
        fn = self._fn_cache.get(key)
        if fn is None:
            fn = self._cdll[name]
            fn.argtypes = [EshkolTaggedValue] * arity
            fn.restype = EshkolTaggedValue
            self._fn_cache[key] = fn
        return fn

    def call(self, name: str, *args: Any, require_exact: bool = False) -> Any:
        fn = self._resolve(name, len(args))
        c_args = [to_tagged(a) for a in args]
        tv = fn(*c_args)
        return from_tagged(tv, require_exact=require_exact)

    def map_scalar(self, name: str, xs: Iterable[float | int], *, require_exact: bool = False) -> list[Any]:
        fn = self._resolve(name, 1)
        out = []
        for x in xs:
            out.append(from_tagged(fn(to_tagged(x)), require_exact=require_exact))
        return out
