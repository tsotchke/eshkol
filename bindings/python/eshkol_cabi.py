"""Zero-compile Python C-ABI bridge for native LLVM-compiled Eshkol kernels.

Compiles `.esk` source files or strings into native shared libraries via
`eshkol-run --shared-lib` (with content-addressed SHA-256 + ABI-fingerprint
caching) and calls exported Eshkol functions directly through `ctypes` with
zero IPC overhead and optional NumPy tensor unpacking.

Example:
    >>> import eshkol_cabi as esk
    >>> lib = esk.compile_library('''
    ...   (define (rosenbrock-dx x y)
    ...     (derivative (lambda (t) (+ (* (- 1.0 t) (- 1.0 t))
    ...                                (* 100.0 (* (- y (* t t)) (- y (* t t))))))
    ...                 x))
    ... ''')
    >>> lib.call("rosenbrock-dx", 1.0, 1.0)
    0.0
"""

from __future__ import annotations

import ctypes
from decimal import Decimal
from fractions import Fraction
import hashlib
import os
import pathlib
import platform
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Callable, Iterable, Optional, Sequence, Union

try:
    import numpy as _np  # type: ignore
except ImportError:  # pragma: no cover - numpy is optional
    _np = None

# ── Eshkol tagged-value ABI constants (inc/eshkol/eshkol.h) ──────────────────

ESHKOL_VALUE_NULL = 0
ESHKOL_VALUE_INT64 = 1
ESHKOL_VALUE_DOUBLE = 2
ESHKOL_VALUE_BOOL = 3
ESHKOL_VALUE_CHAR = 4
ESHKOL_VALUE_HEAP_PTR = 8

ESHKOL_VALUE_EXACT_FLAG = 0x10
ESHKOL_VALUE_INEXACT_FLAG = 0x20

HEAP_SUBTYPE_STRING = 1
HEAP_SUBTYPE_VECTOR = 2
HEAP_SUBTYPE_TENSOR = 3
HEAP_SUBTYPE_BIGNUM = 11
HEAP_SUBTYPE_RATIONAL = 19

_INT64_MIN = -(1 << 63)
_INT64_MAX = (1 << 63) - 1


class ExactnessDemotionError(ValueError):
    """Raised when an exact numeric value would be silently demoted to float64."""


class _TaggedData(ctypes.Union):
    _fields_ = [
        ("int_val", ctypes.c_int64),
        ("double_val", ctypes.c_double),
        ("ptr_val", ctypes.c_uint64),
    ]


class EshkolTaggedValue(ctypes.Structure):
    """Exact 16-byte C-ABI layout of `eshkol_tagged_value_t`."""

    _fields_ = [
        ("type", ctypes.c_uint8),
        ("flags", ctypes.c_uint8),
        ("reserved", ctypes.c_uint16),
        ("data", _TaggedData),
    ]


class _ObjectHeader(ctypes.Structure):
    """8-byte `eshkol_object_header_t` (ABI v1) stored immediately before heap payloads."""

    _fields_ = [
        ("subtype", ctypes.c_uint8),
        ("flags", ctypes.c_uint8),
        ("ref_count", ctypes.c_uint16),
        ("size", ctypes.c_uint32),
    ]


class _ObjectHeaderV2(ctypes.Structure):
    """32-byte `eshkol_object_header_v2_t` (ABI v2) stored immediately before heap payloads."""

    _fields_ = [
        ("payload_size", ctypes.c_uint32),
        ("layout_id", ctypes.c_uint16),
        ("subtype", ctypes.c_uint8),
        ("flags", ctypes.c_uint8),
        ("object_id", ctypes.c_uint64),
        ("home", ctypes.c_uint64),
        ("aux", ctypes.c_uint64),
    ]


class _TensorStruct(ctypes.Structure):
    """Exact layout of Eshkol's N-D double tensor payload."""

    _fields_ = [
        ("dimensions", ctypes.POINTER(ctypes.c_uint64)),
        ("num_dimensions", ctypes.c_uint64),
        ("elements", ctypes.POINTER(ctypes.c_double)),
        ("total_elements", ctypes.c_uint64),
    ]


class _BignumStruct(ctypes.Structure):
    """Exact layout of `eshkol_bignum_t` (inc/eshkol/core/bignum.h)."""

    _fields_ = [
        ("sign", ctypes.c_int32),
        ("num_limbs", ctypes.c_uint32),
    ]


class _RationalStruct(ctypes.Structure):
    """Exact layout of `eshkol_rational_t` (inc/eshkol/core/rational.h)."""

    _fields_ = [
        ("numerator", ctypes.c_int64),
        ("denominator", ctypes.c_int64),
        ("is_big", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("big_num", ctypes.c_void_p),
        ("big_den", ctypes.c_void_p),
    ]


def _unpack_bignum_ptr(ptr: int) -> int:
    bn = _BignumStruct.from_address(ptr)
    limbs_addr = ptr + ctypes.sizeof(_BignumStruct)
    val = 0
    for i in range(int(bn.num_limbs)):
        limb = ctypes.c_uint64.from_address(limbs_addr + i * 8).value
        val |= int(limb) << (64 * i)
    return -val if bn.sign else val


def _unpack_rational_ptr(ptr: int) -> Fraction:
    rat = _RationalStruct.from_address(ptr)
    if rat.is_big:
        if not rat.big_num or not rat.big_den:
            raise ValueError("Corrupt big rational: NULL bignum pointer")
        return Fraction(_unpack_bignum_ptr(int(rat.big_num)), _unpack_bignum_ptr(int(rat.big_den)))
    return Fraction(int(rat.numerator), int(rat.denominator))


def pack_value(value: Any, *, allow_inexact_demotion: bool = False) -> EshkolTaggedValue:
    """Pack a Python scalar (`int`, `float`, `bool`, `None`) into `EshkolTaggedValue`.

    Refuses silent demotion of exact values (`Fraction`, `Decimal`, or `int`
    outside signed 64-bit range) unless `allow_inexact_demotion=True` is
    explicitly passed. Use `EshkolLibrary.call()` to pass exact `Fraction` and
    arbitrary-precision `int` values losslessly into Eshkol's arena.
    """
    if isinstance(value, EshkolTaggedValue):
        return value
    tv = EshkolTaggedValue()
    tv.reserved = 0
    if value is None:
        tv.type = ESHKOL_VALUE_NULL
        tv.flags = 0
        tv.data.int_val = 0
        return tv
    if isinstance(value, bool):
        tv.type = ESHKOL_VALUE_BOOL
        tv.flags = 0
        tv.data.int_val = 1 if value else 0
        return tv
    if isinstance(value, int):
        if value < _INT64_MIN or value > _INT64_MAX:
            if not allow_inexact_demotion:
                raise ExactnessDemotionError(
                    f"Exact integer {value} exceeds int64 range; refusing silent "
                    f"demotion to float64 (pass via EshkolLibrary.call() for exact "
                    f"bignum packing, or set allow_inexact_demotion=True)"
                )
            tv.type = ESHKOL_VALUE_DOUBLE
            tv.flags = ESHKOL_VALUE_INEXACT_FLAG
            tv.data.double_val = float(value)
            return tv
        tv.type = ESHKOL_VALUE_INT64
        tv.flags = ESHKOL_VALUE_EXACT_FLAG
        tv.data.int_val = int(value)
        return tv
    if isinstance(value, (Fraction, Decimal)):
        if not allow_inexact_demotion:
            raise ExactnessDemotionError(
                f"Refusing silent demotion of exact {type(value).__name__}({value!r}) "
                f"to float64 (pass via EshkolLibrary.call() for exact rational packing, "
                f"or set allow_inexact_demotion=True)"
            )
        tv.type = ESHKOL_VALUE_DOUBLE
        tv.flags = ESHKOL_VALUE_INEXACT_FLAG
        tv.data.double_val = float(value)
        return tv
    if isinstance(value, float):
        tv.type = ESHKOL_VALUE_DOUBLE
        tv.flags = ESHKOL_VALUE_INEXACT_FLAG
        tv.data.double_val = float(value)
        return tv
    raise TypeError(
        f"Unsupported Python argument type for Eshkol C-ABI: {type(value).__name__}"
    )


def to_numpy_exact(values: Sequence[Any], *, allow_inexact_demotion: bool = False) -> Any:
    """Convert a Python sequence to a NumPy array without silent exactness loss.

    If any element is an exact `Fraction`, `Decimal`, or out-of-int64 `int`,
    returns an object-dtype NumPy array preserving exactness; if NumPy is
    unavailable returns a list. Setting `allow_inexact_demotion=True` explicitly
    permits conversion to `np.float64`.
    """
    has_exact_extended = any(
        isinstance(v, (Fraction, Decimal))
        or (isinstance(v, int) and not isinstance(v, bool) and (v < _INT64_MIN or v > _INT64_MAX))
        for v in values
    )
    if _np is None:
        return [float(v) for v in values] if allow_inexact_demotion else list(values)
    if has_exact_extended and not allow_inexact_demotion:
        return _np.array(list(values), dtype=object)
    if allow_inexact_demotion:
        return _np.array([float(v) for v in values], dtype=_np.float64)
    return _np.array(list(values))


def _reshape_flat(flat: list[float], dims: list[int]) -> Any:
    if len(dims) <= 1:
        return flat
    stride = 1
    for d in dims[1:]:
        stride *= d
    return [
        _reshape_flat(flat[i * stride : (i + 1) * stride], dims[1:])
        for i in range(dims[0])
    ]


def unpack_value(
    tv: EshkolTaggedValue,
    *,
    as_numpy: bool = True,
    header_size: int = 8,
) -> Any:
    """Unpack an `EshkolTaggedValue` into a native Python value (or NumPy array)."""
    base_type = tv.type & 0x0F
    if base_type == ESHKOL_VALUE_NULL:
        return None
    if base_type == ESHKOL_VALUE_BOOL:
        return bool(tv.data.int_val)
    if base_type == ESHKOL_VALUE_INT64:
        return int(tv.data.int_val)
    if base_type == ESHKOL_VALUE_DOUBLE:
        return float(tv.data.double_val)
    if base_type == ESHKOL_VALUE_CHAR:
        return chr(int(tv.data.int_val))
    if base_type == ESHKOL_VALUE_HEAP_PTR:
        ptr = tv.data.ptr_val
        if not ptr:
            return None
        hdr_cls = _ObjectHeaderV2 if header_size == ctypes.sizeof(_ObjectHeaderV2) else _ObjectHeader
        hdr = hdr_cls.from_address(ptr - ctypes.sizeof(hdr_cls))
        if hdr.subtype == HEAP_SUBTYPE_STRING:
            return ctypes.string_at(ptr).decode("utf-8", errors="replace")
        if hdr.subtype == HEAP_SUBTYPE_BIGNUM:
            return _unpack_bignum_ptr(ptr)
        if hdr.subtype == HEAP_SUBTYPE_RATIONAL:
            return _unpack_rational_ptr(ptr)
        if hdr.subtype == HEAP_SUBTYPE_TENSOR:
            tens = _TensorStruct.from_address(ptr)
            ndim = int(tens.num_dimensions)
            total = int(tens.total_elements)
            dims = [int(tens.dimensions[i]) for i in range(ndim)]
            flat = [float(tens.elements[i]) for i in range(total)]
            if as_numpy and _np is not None:
                return _np.array(flat, dtype=_np.float64).reshape(dims)
            return _reshape_flat(flat, dims)
        if hdr.subtype == HEAP_SUBTYPE_VECTOR:
            count = ctypes.c_uint64.from_address(ptr).value
            elem_base = ptr + 8
            elem_size = ctypes.sizeof(EshkolTaggedValue)
            return [
                unpack_value(
                    EshkolTaggedValue.from_address(elem_base + i * elem_size),
                    as_numpy=as_numpy,
                    header_size=header_size,
                )
                for i in range(count)
            ]
        return ptr
    raise ValueError(f"Unsupported Eshkol tagged value type={tv.type:#x} flags={tv.flags:#x}")


class EshkolLibrary:
    """Handle to a loaded Eshkol shared library (`.dylib` / `.so` / `.dll`)."""

    def __init__(self, lib_path: Union[str, os.PathLike[str]], *, cache_hit: bool = False):
        self.path = pathlib.Path(lib_path)
        self.cache_hit = cache_hit
        self._cdll = ctypes.CDLL(str(self.path))
        self._fn_cache: dict[tuple[str, int], Callable[..., EshkolTaggedValue]] = {}

        # Initialize the Eshkol library runtime once against its global arena.
        lib_init = self._cdll["__eshkol_lib_init__"]
        lib_init.argtypes = [ctypes.c_void_p]
        lib_init.restype = None
        get_arena = self._cdll["get_global_arena"]
        get_arena.argtypes = []
        get_arena.restype = ctypes.c_void_p
        self._arena = get_arena()
        lib_init(self._arena)

        self._header_size = 8
        hdr_size_fn = getattr(self._cdll, "eshkol_abi_runtime_header_size", None)
        if hdr_size_fn is not None:
            hdr_size_fn.argtypes = []
            hdr_size_fn.restype = ctypes.c_size_t
            self._header_size = int(hdr_size_fn())

        # Optional exact numeric constructors for lossless Python -> Eshkol packing.
        self._bignum_from_str = getattr(self._cdll, "eshkol_bignum_from_string", None)
        if self._bignum_from_str is not None:
            self._bignum_from_str.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t]
            self._bignum_from_str.restype = ctypes.c_void_p
        self._rational_create = getattr(self._cdll, "eshkol_rational_create", None)
        if self._rational_create is not None:
            self._rational_create.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64]
            self._rational_create.restype = ctypes.c_void_p

    def pack_arg(self, value: Any, *, allow_inexact_demotion: bool = False) -> EshkolTaggedValue:
        """Pack a Python value, using Eshkol's arena for exact bignums and rationals."""
        if isinstance(value, int) and not isinstance(value, bool):
            if value < _INT64_MIN or value > _INT64_MAX:
                if self._bignum_from_str is not None:
                    s = str(value).encode("ascii")
                    ptr = self._bignum_from_str(self._arena, s, len(s))
                    if not ptr:
                        raise MemoryError("eshkol_bignum_from_string returned NULL")
                    tv = EshkolTaggedValue()
                    tv.type = ESHKOL_VALUE_HEAP_PTR
                    tv.flags = ESHKOL_VALUE_EXACT_FLAG
                    tv.reserved = 0
                    tv.data.ptr_val = int(ptr)
                    return tv
        if isinstance(value, Fraction):
            num, den = value.numerator, value.denominator
            if (
                self._rational_create is not None
                and _INT64_MIN <= num <= _INT64_MAX
                and _INT64_MIN <= den <= _INT64_MAX
            ):
                ptr = self._rational_create(self._arena, int(num), int(den))
                if not ptr:
                    raise MemoryError("eshkol_rational_create returned NULL")
                tv = EshkolTaggedValue()
                tv.type = ESHKOL_VALUE_HEAP_PTR
                tv.flags = ESHKOL_VALUE_EXACT_FLAG
                tv.reserved = 0
                tv.data.ptr_val = int(ptr)
                return tv
        return pack_value(value, allow_inexact_demotion=allow_inexact_demotion)

    def raw_fn(self, name: str, arity: int) -> Callable[..., EshkolTaggedValue]:
        """Return a cached `ctypes` callable for exported symbol `name`."""
        key = (name, arity)
        fn = self._fn_cache.get(key)
        if fn is None:
            fn = self._cdll[name]
            fn.argtypes = [EshkolTaggedValue] * arity
            fn.restype = EshkolTaggedValue
            self._fn_cache[key] = fn
        return fn

    def call(
        self,
        name: str,
        *args: Any,
        as_numpy: bool = True,
        allow_inexact_demotion: bool = False,
    ) -> Any:
        """Call exported Eshkol function `name` with Python args and unpack result."""
        fn = self.raw_fn(name, len(args))
        packed = [self.pack_arg(a, allow_inexact_demotion=allow_inexact_demotion) for a in args]
        result = fn(*packed)
        return unpack_value(result, as_numpy=as_numpy, header_size=self._header_size)

    def bind(
        self,
        name: str,
        arity: int,
        *,
        as_numpy: bool = True,
        allow_inexact_demotion: bool = False,
    ) -> Callable[..., Any]:
        """Return a fast Python wrapper bound to exported Eshkol function `name`."""
        fn = self.raw_fn(name, arity)

        def _wrapper(*args: Any) -> Any:
            if len(args) != arity:
                raise TypeError(f"{name} expects {arity} arguments, got {len(args)}")
            return unpack_value(
                fn(*(self.pack_arg(a, allow_inexact_demotion=allow_inexact_demotion) for a in args)),
                as_numpy=as_numpy,
                header_size=self._header_size,
            )

        _wrapper.__name__ = name.replace("-", "_")
        return _wrapper


def _shared_lib_suffix() -> str:
    if sys.platform == "darwin":
        return ".dylib"
    if os.name == "nt":
        return ".dll"
    return ".so"


def find_eshkol_run(explicit: Optional[Union[str, os.PathLike[str]]] = None) -> pathlib.Path:
    """Locate the `eshkol-run` compiler binary."""
    if explicit is not None:
        p = pathlib.Path(explicit)
        if not p.is_file():
            raise FileNotFoundError(f"eshkol-run not found at {p}")
        return p
    env_bin = os.environ.get("ESHKOL_RUN")
    if env_bin:
        p = pathlib.Path(env_bin)
        if p.is_file():
            return p
    which = shutil.which("eshkol-run")
    if which:
        return pathlib.Path(which)
    raise FileNotFoundError(
        "Could not locate `eshkol-run`. Pass `eshkol_run=...` or set ESHKOL_RUN."
    )


def _abi_fingerprint(compiler: pathlib.Path) -> str:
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


def default_cache_dir() -> pathlib.Path:
    env_dir = os.environ.get("ESHKOL_PYTHON_CACHE_DIR")
    if env_dir:
        return pathlib.Path(env_dir)
    return pathlib.Path(tempfile.gettempdir()) / "eshkol-python-cabi-cache"


def compile_library(
    source_or_path: Union[str, os.PathLike[str]],
    *,
    eshkol_run: Optional[Union[str, os.PathLike[str]]] = None,
    opt_level: int = 2,
    cache_dir: Optional[Union[str, os.PathLike[str]]] = None,
    extra_flags: Sequence[str] = (),
) -> EshkolLibrary:
    """Compile an Eshkol `.esk` file or source string into a cached shared library."""
    compiler = find_eshkol_run(eshkol_run)
    cache_root = pathlib.Path(cache_dir) if cache_dir is not None else default_cache_dir()
    cache_root.mkdir(parents=True, exist_ok=True)

    is_path = isinstance(source_or_path, os.PathLike) or (
        isinstance(source_or_path, str)
        and "\n" not in source_or_path
        and pathlib.Path(source_or_path).is_file()
    )
    if is_path:
        src_path = pathlib.Path(source_or_path).resolve()
        src_text = src_path.read_text(encoding="utf-8")
    else:
        src_path = None
        src_text = str(source_or_path)

    fingerprint = _abi_fingerprint(compiler)
    key_material = "\0".join(
        [
            "eshkol-cabi-v1",
            platform.platform(),
            fingerprint,
            f"O{opt_level}",
            "\x1f".join(extra_flags),
            src_text,
        ]
    ).encode("utf-8")
    digest = hashlib.sha256(key_material).hexdigest()[:24]
    out_lib = cache_root / f"libeshkol_kernel_{digest}{_shared_lib_suffix()}"

    if out_lib.is_file():
        return EshkolLibrary(out_lib, cache_hit=True)

    with tempfile.TemporaryDirectory(prefix="eshkol_cabi_build_") as tmpdir:
        tmp = pathlib.Path(tmpdir)
        if src_path is None:
            compile_src = tmp / "kernel.esk"
            compile_src.write_text(src_text, encoding="utf-8")
        else:
            compile_src = src_path

        staged_out = tmp / out_lib.name
        cmd = [
            str(compiler),
            "--shared-lib",
            f"-O{opt_level}",
            *extra_flags,
            "-o",
            str(staged_out),
            str(compile_src),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0 or not staged_out.is_file():
            raise RuntimeError(
                f"eshkol-run --shared-lib failed (rc={proc.returncode}):\n"
                f"cmd: {' '.join(cmd)}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
            )
        shutil.move(str(staged_out), str(out_lib))

    return EshkolLibrary(out_lib, cache_hit=False)
