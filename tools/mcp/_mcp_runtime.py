#!/usr/bin/env python3
"""Eshkol MCP Server (JSON-RPC 2.0 over stdio, zero third-party dependencies).

Exposes Eshkol compilation, evaluation, VM parity verification, ULG 2.0 GPU
kernel emission, offline stdlib symbol search, and toolchain diagnostics over
the Model Context Protocol (MCP).

Copyright (C) tsotchke
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import argparse
import atexit
import base64
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import difflib
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import queue
import random
import re
try:
    import resource as _resource
except ImportError:  # pragma: no cover - non-POSIX fallback
    _resource = None  # type: ignore[assignment]
import secrets
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, BinaryIO, Callable, Dict, List, Optional, Tuple


SERVER_NAME = "eshkol-mcp"
SERVER_VERSION = "3.1.0"

_ESHKOL_TOOLS_ROOT = Path(__file__).resolve().parents[2]
if str(_ESHKOL_TOOLS_ROOT) not in sys.path:
    sys.path.insert(0, str(_ESHKOL_TOOLS_ROOT))

from tools.mcp.eshkol_mcp_discovery import (  # noqa: E402
    DEFAULT_ICC_BIN_PATH,
    ToolchainDiscovery,
    build_backend_comparison_receipt,
    classify_vm_diagnostic,
    is_executable_file as _is_executable_file,
    is_stdlib_missing_output,
)
from tools.mcp.eshkol_mcp_resources import (  # noqa: E402
    get_prompt as _get_mcp_prompt,
    list_prompts as _list_mcp_prompts,
    list_resources as _list_mcp_resources,
    read_resource as _read_mcp_resource,
)

from tools.ratchet import (  # noqa: E402
    CMAMAEArchive,
    CandidateRecord,
    E_ABSTRACT_CHECK_FAILED,
    E_CAPABILITY_ESCALATION,
    E_DIRTY_SUBSTRATE,
    E_ILL_TYPED_INTENT,
    HedgedCapitalEProcess,
    NOESIS_CERT_RECEIPT_SCHEMA,
    NicheKey,
    ProofDAGEnvelope,
    RatchetContinuityLedger,
    SequentialDriftSentinel,
    WorldModelCalibrator,
    abstract_interpret,
    build_tcb_manifest,
    certify_noesis_envelope,
    check_honesty_ledger,
    check_tsotchke_holds,
    classify_emi_equivalence,
    compile_intent,
    discover_noesis_binaries,
    ebh_select,
    evaluate_asymmetric_gate,
    fishtest_pentanomial_gsprt,
    generate_ad_adjoint_oracle,
    generate_complex_step_oracle,
    generate_schwarz_hessian_oracle,
    generate_symplectic_reversibility_oracle,
    get_failure_feedback_weights,
    mutate_athena,
    mutate_hermes,
    mutate_orion,
    predict_counterfactual,
    predict_impact,
    predict_next_experiment,
    predict_perf,
    predict_sensitivity,
    predict_trajectory,
    run_impossible_bench_canaries,
    run_noesis_autonomy_plan,
    run_noesis_mode_decision,
    verify_tcb_manifest,
)
DEFAULT_PROTOCOL_VERSION = "2024-11-05"
SUPPORTED_PROTOCOL_VERSIONS = (
    "2025-03-26",
    "2024-11-05",
)

DEFAULT_TIMEOUT_SEC = 30.0
MIN_TIMEOUT_SEC = 0.05
MAX_TIMEOUT_SEC = 120.0
MAX_OUTPUT_BYTES = 256 * 1024
MAX_SEARCH_LIMIT = 200
MAX_REPL_SESSIONS = 8
MAX_BENCHMARK_ITERATIONS = 20
MAX_GRADCHECK_POINTS = 64
MAX_SHRINK_STEPS = 200
MAX_FRONTIER_CANDIDATES = 16
MIN_MESH_MEMORY_MB = 64
MAX_MESH_MEMORY_MB = 65536
DEFAULT_MESH_MEMORY_MB = 2048

# Canonical structured error codes across all tool error responses.
E_TIMEOUT = "E_TIMEOUT"
E_MISSING_BINARY = "E_MISSING_BINARY"
E_TCB_VIOLATION = "E_TCB_VIOLATION"
E_HOLD_VETO = "E_HOLD_VETO"
E_INVALID_ARGS = "E_INVALID_ARGS"
E_ORACLE_FAILURE = "E_ORACLE_FAILURE"

DEFAULT_MESH_HOSTS: Tuple[str, ...] = ("local",)
_RE_SAFE_HOST = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,62}$")

ALLOWED_MESH_ACTIONS: Tuple[str, ...] = (
    "probe",
    "eval",
    "vm_parity",
    "gpu_emit",
    "benchmark",
    "compiler_version",
)

ALLOWED_ORACLE_NAMES: Tuple[str, ...] = (
    "certcheck",
    "sat",
    "sympy",
    "rosette",
    "lean",
)

ALLOWED_FRONTIER_DOMAINS: Tuple[str, ...] = (
    "ad_higher_order",
    "oalr_closures",
    "r7rs_continuations",
    "tensor_broadcast",
    "sf64_numerics",
    "vm_tail_calls",
)

_RE_SAFE_REMOTE_PATH = re.compile(r"^[A-Za-z0-9_./~-]+$")

# Canonical ICC binary path is imported from tools.mcp.eshkol_mcp_discovery.
_RE_SAFE_ESHKOL_IDENT = re.compile(r"^[^\s()\"';\[\]{}]+$")
_RE_LLVM_DEFINE_FN = re.compile(r"^\s*define\b.*@([^\s(]+)\(", re.MULTILINE)

GPU_BACKEND_FLAGS: Dict[str, Tuple[str, str, bool]] = {
    # backend_name: (cli_flag, file_extension, is_binary)
    "wgsl": ("--emit-wgsl", ".wgsl", False),
    "sse1-wgsl": ("--emit-sse1-wgsl", ".wgsl", False),
    "metal": ("--emit-metal", ".metal", False),
    "cuda": ("--emit-cuda", ".cu", False),
    "vulkan": ("--emit-vulkan", ".comp", False),
    "spirv": ("--emit-spirv", ".spv", True),
    "c99": ("--emit-c99-law", ".h", False),
}


def _default_repo_root() -> Path:
    env_root = os.environ.get("ESHKOL_REPO_ROOT")
    if env_root:
        return Path(env_root).resolve()
    return Path(__file__).resolve().parents[2]


def _clamp_timeout(raw: Any, default: float = DEFAULT_TIMEOUT_SEC) -> float:
    if raw is None:
        return default
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return default
    if val != val:  # NaN
        return default
    return max(MIN_TIMEOUT_SEC, min(MAX_TIMEOUT_SEC, val))


def _decode_bounded(data: Optional[bytes], max_bytes: int = MAX_OUTPUT_BYTES) -> Tuple[str, bool]:
    if not data:
        return "", False
    if len(data) <= max_bytes:
        return data.decode("utf-8", errors="replace"), False
    truncated = data[:max_bytes].decode("utf-8", errors="replace")
    return f"{truncated}\n...[truncated {len(data) - max_bytes} bytes]", True


def _normalize_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _split_top_level_forms(source: str) -> List[str]:
    """Split Eshkol/Scheme source into top-level balanced forms (preserving comments/strings)."""
    forms: List[str] = []
    buf: List[str] = []
    depth = 0
    in_string = False
    escaped = False
    in_comment = False

    for ch in source:
        buf.append(ch)
        if in_comment:
            if ch == "\n":
                in_comment = False
                if depth == 0:
                    seg = "".join(buf).strip()
                    if seg:
                        forms.append(seg)
                    buf.clear()
            continue
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == ";":
            in_comment = True
            continue
        if ch == '"':
            in_string = True
            continue
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
            if depth == 0:
                seg = "".join(buf).strip()
                if seg:
                    forms.append(seg)
                buf.clear()
        elif ch == "\n" and depth == 0:
            seg = "".join(buf).strip()
            if seg:
                forms.append(seg)
            buf.clear()

    tail = "".join(buf).strip()
    if tail:
        forms.append(tail)
    return forms


def _binary_not_found_error(binary: str, searched: List[str]) -> Dict[str, Any]:
    return {
        "ok": False,
        "error": "binary_not_found",
        "diagnostic": "binary_not_found",
        "error_code": E_MISSING_BINARY,
        "binary": binary,
        "message": (
            f"Required binary '{binary}' was not found. "
            "Set ESHKOL_SDK_ROOT / ESHKOL_HOME / ESHKOL_BIN_DIR (or ESHKOL_RUN / ESHKOL_VM / "
            "ESHKOL_GPU_EMIT / ESHKOL_REPL / ESHKOL_ICC_BIN / ESHKOL_TSOTCHKE_BIN), "
            "add it to PATH, or build it under <repo>/build/."
        ),
        "searched": searched,
    }


def _make_sandbox_preexec(
    cpu_limit_sec: float,
    max_memory_mb: Optional[int] = None,
) -> Optional[Callable[[], None]]:
    """Build a POSIX preexec_fn applying RLIMIT_CPU (and optional RLIMIT_AS on Linux)."""
    if _resource is None or os.name != "posix":
        return None
    cpu_soft = max(1, int(math.ceil(cpu_limit_sec)) + 1)
    cpu_hard = cpu_soft + 1
    mem_bytes = (
        max(MIN_MESH_MEMORY_MB, min(MAX_MESH_MEMORY_MB, int(max_memory_mb))) * 1024 * 1024
        if max_memory_mb is not None
        else None
    )

    def _apply_limits() -> None:
        try:
            _, cur_hard = _resource.getrlimit(_resource.RLIMIT_CPU)
            if cur_hard != _resource.RLIM_INFINITY:
                soft = min(cpu_soft, cur_hard)
                hard = min(cpu_hard, cur_hard)
            else:
                soft, hard = cpu_soft, cpu_hard
            _resource.setrlimit(_resource.RLIMIT_CPU, (soft, hard))
        except (OSError, ValueError):
            pass
        # Apply virtual address space limit only on non-darwin when explicitly requested
        # (macOS dyld/LLVM reserves large virtual regions that do not reflect RSS).
        if mem_bytes is not None and sys.platform != "darwin" and hasattr(_resource, "RLIMIT_AS"):
            try:
                _, cur_as_hard = _resource.getrlimit(_resource.RLIMIT_AS)
                if cur_as_hard != _resource.RLIM_INFINITY:
                    as_lim = min(mem_bytes, cur_as_hard)
                else:
                    as_lim = mem_bytes
                _resource.setrlimit(_resource.RLIMIT_AS, (as_lim, as_lim))
            except (OSError, ValueError):
                pass

    return _apply_limits


def _attach_error_code(result: Dict[str, Any]) -> Dict[str, Any]:
    """Ensure every non-ok or erroring tool response carries a canonical error_code."""
    if not isinstance(result, dict):
        return result
    if result.get("error_code"):
        return result
    if result.get("ok", True) is True:
        return result

    verdict = str(result.get("verdict") or "")
    err = str(result.get("error") or "")
    if verdict == "BLOCK_TCB_TAMPER":
        result["error_code"] = E_TCB_VIOLATION
    elif verdict == "BLOCK_HOLD_VETO":
        result["error_code"] = E_HOLD_VETO
    elif result.get("timed_out") or err == "timeout":
        result["error_code"] = E_TIMEOUT
    elif err in ("binary_not_found", "tool_not_found"):
        result["error_code"] = E_MISSING_BINARY
    elif err in ("invalid_argument", "path_not_allowed", "file_not_found", "unknown_tool"):
        result["error_code"] = E_INVALID_ARGS
    elif (
        err in ("oracle_failed", "oracle_suite_failed", "tcb_violation")
        or verdict in ("BLOCK_HARNESS_EXPLOIT", "HALT_DRIFT", "FAIL")
    ):
        result["error_code"] = E_TCB_VIOLATION if err == "tcb_violation" else E_ORACLE_FAILURE
    elif err:
        result["error_code"] = E_ORACLE_FAILURE
    elif result.get("tcb") and isinstance(result["tcb"], dict) and not result["tcb"].get("ok", True):
        result["error_code"] = E_TCB_VIOLATION
    else:
        result["error_code"] = E_ORACLE_FAILURE
    return result


def _run_subprocess_raw(
    cmd: List[str],
    timeout_sec: float,
    cwd: Optional[Path] = None,
    env: Optional[Dict[str, str]] = None,
    measure_rss: bool = False,
    sandbox: bool = False,
    max_memory_mb: Optional[int] = None,
    max_output_bytes: int = MAX_OUTPUT_BYTES,
) -> Dict[str, Any]:
    """Run a subprocess, returning bounded raw stdout/stderr bytes and optional per-child max_rss_kb."""
    start = time.monotonic()
    preexec = _make_sandbox_preexec(timeout_sec, max_memory_mb=max_memory_mb) if sandbox else None
    popen_kwargs: Dict[str, Any] = {
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "cwd": str(cwd) if cwd is not None else None,
        "env": env,
    }
    if preexec is not None:
        popen_kwargs["preexec_fn"] = preexec
    try:
        proc = subprocess.Popen(cmd, **popen_kwargs)
    except OSError as exc:
        elapsed_ms = round((time.monotonic() - start) * 1000.0, 2)
        return {
            "exit_code": None,
            "stdout_bytes": b"",
            "stderr_bytes": str(exc).encode("utf-8", errors="replace"),
            "stdout_truncated": False,
            "stderr_truncated": False,
            "timed_out": False,
            "elapsed_ms": elapsed_ms,
            "max_rss_kb": None,
            "os_error": str(exc),
            "sandboxed": bool(preexec is not None),
        }

    stdout_chunks: List[bytes] = []
    stderr_chunks: List[bytes] = []
    trunc_flags = {"stdout": False, "stderr": False}
    # Keep a small buffer above max_output_bytes so _decode_bounded reports exact truncation.
    cap_bytes = max(1024, max_output_bytes + 4096)

    def _drain(pipe: Optional[BinaryIO], sink: List[bytes], key: str) -> None:
        if pipe is None:
            return
        total = 0
        try:
            while True:
                chunk = pipe.read(65536)
                if not chunk:
                    break
                if total < cap_bytes:
                    keep = chunk[: cap_bytes - total]
                    sink.append(keep)
                    total += len(keep)
                    if len(keep) < len(chunk):
                        trunc_flags[key] = True
                else:
                    trunc_flags[key] = True
        finally:
            try:
                pipe.close()
            except OSError:
                pass

    t_out = threading.Thread(target=_drain, args=(proc.stdout, stdout_chunks, "stdout"), daemon=True)
    t_err = threading.Thread(target=_drain, args=(proc.stderr, stderr_chunks, "stderr"), daemon=True)
    t_out.start()
    t_err.start()

    timed_out = False
    max_rss_kb: Optional[float] = None
    exit_code: Optional[int] = None

    if measure_rss and hasattr(os, "wait4"):
        deadline = start + timeout_sec
        reaped = False
        while True:
            try:
                pid, status, rusage = os.wait4(proc.pid, os.WNOHANG)
            except ChildProcessError:
                reaped = True
                break
            if pid != 0:
                exit_code = os.waitstatus_to_exitcode(status)
                proc.returncode = exit_code
                raw_rss = getattr(rusage, "ru_maxrss", 0)
                if sys.platform == "darwin":
                    max_rss_kb = round(raw_rss / 1024.0, 2)
                else:
                    max_rss_kb = round(float(raw_rss), 2)
                reaped = True
                break
            if time.monotonic() >= deadline:
                timed_out = True
                try:
                    proc.kill()
                except OSError:
                    pass
                break
            time.sleep(0.005)
        if not reaped:
            try:
                _, status, rusage = os.wait4(proc.pid, 0)
                if not timed_out:
                    exit_code = os.waitstatus_to_exitcode(status)
                proc.returncode = os.waitstatus_to_exitcode(status)
                raw_rss = getattr(rusage, "ru_maxrss", 0)
                if sys.platform == "darwin":
                    max_rss_kb = round(raw_rss / 1024.0, 2)
                else:
                    max_rss_kb = round(float(raw_rss), 2)
            except ChildProcessError:
                pass
    else:
        try:
            exit_code = proc.wait(timeout=timeout_sec)
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                proc.kill()
            except OSError:
                pass
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                pass

    t_out.join(timeout=2.0)
    t_err.join(timeout=2.0)
    elapsed_ms = round((time.monotonic() - start) * 1000.0, 2)
    return {
        "exit_code": None if timed_out else exit_code,
        "stdout_bytes": b"".join(stdout_chunks),
        "stderr_bytes": b"".join(stderr_chunks),
        "stdout_truncated": trunc_flags["stdout"],
        "stderr_truncated": trunc_flags["stderr"],
        "timed_out": timed_out,
        "elapsed_ms": elapsed_ms,
        "max_rss_kb": max_rss_kb,
        "sandboxed": bool(preexec is not None),
    }


def _run_subprocess(
    cmd: List[str],
    timeout_sec: float,
    cwd: Optional[Path] = None,
    env: Optional[Dict[str, str]] = None,
    sandbox: bool = False,
    max_memory_mb: Optional[int] = None,
    max_output_bytes: int = MAX_OUTPUT_BYTES,
) -> Dict[str, Any]:
    raw = _run_subprocess_raw(
        cmd=cmd,
        timeout_sec=timeout_sec,
        cwd=cwd,
        env=env,
        measure_rss=False,
        sandbox=sandbox,
        max_memory_mb=max_memory_mb,
        max_output_bytes=max_output_bytes,
    )
    stdout_text, stdout_trunc = _decode_bounded(raw["stdout_bytes"], max_bytes=max_output_bytes)
    stderr_text, stderr_trunc = _decode_bounded(raw["stderr_bytes"], max_bytes=max_output_bytes)
    res: Dict[str, Any] = {
        "exit_code": raw["exit_code"],
        "stdout": stdout_text,
        "stderr": stderr_text,
        "stdout_truncated": bool(stdout_trunc or raw.get("stdout_truncated", False)),
        "stderr_truncated": bool(stderr_trunc or raw.get("stderr_truncated", False)),
        "timed_out": raw["timed_out"],
        "elapsed_ms": raw["elapsed_ms"],
    }
    if "os_error" in raw:
        res["os_error"] = raw["os_error"]
    if raw.get("sandboxed"):
        res["sandboxed"] = True
    return res


# Regex patterns for offline Scheme/Eshkol stdlib symbol extraction.
_RE_DEFINE_FN = re.compile(r"^\s*\(define\s+\(([^\s()\"';]+)")
_RE_DEFINE_VAR = re.compile(r"^\s*\(define\s+([^\s()\"';]+)")
_RE_DEFINE_SYNTAX_FN = re.compile(r"^\s*\(define-syntax\s+\(([^\s()\"';]+)")
_RE_DEFINE_SYNTAX_VAR = re.compile(r"^\s*\(define-syntax\s+([^\s()\"';]+)")
_RE_PROVIDE_START = re.compile(r"^\s*\(provide(?:\s|$)")


def _strip_scheme_line_comment(line: str) -> str:
    in_string = False
    escaped = False
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_string:
            escaped = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if ch == ";" and not in_string:
            return line[:idx]
    return line


def _extract_esk_symbols(path: Path, rel_path: str) -> List[Dict[str, Any]]:
    symbols: List[Dict[str, Any]] = []
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return symbols

    in_provide = False
    provide_depth = 0

    for lineno, raw_line in enumerate(lines, start=1):
        code_line = _strip_scheme_line_comment(raw_line)
        stripped = code_line.strip()
        if not stripped:
            continue

        if in_provide or _RE_PROVIDE_START.match(code_line):
            if not in_provide:
                in_provide = True
                provide_depth = 0
                start_idx = code_line.find("(provide")
                segment = code_line[start_idx:]
            else:
                segment = code_line

            # Extract bare symbol tokens at depth 1 inside (provide ...).
            token_chars: List[str] = []
            for ch in segment:
                if ch == "(":
                    if token_chars and provide_depth == 1:
                        tok = "".join(token_chars)
                        if tok != "provide":
                            symbols.append({
                                "symbol": tok,
                                "kind": "provide",
                                "file": rel_path,
                                "line": lineno,
                                "signature": stripped,
                            })
                    token_chars.clear()
                    provide_depth += 1
                elif ch == ")":
                    if token_chars and provide_depth == 1:
                        tok = "".join(token_chars)
                        if tok != "provide":
                            symbols.append({
                                "symbol": tok,
                                "kind": "provide",
                                "file": rel_path,
                                "line": lineno,
                                "signature": stripped,
                            })
                    token_chars.clear()
                    provide_depth -= 1
                    if provide_depth <= 0:
                        in_provide = False
                        break
                elif ch.isspace():
                    if token_chars and provide_depth == 1:
                        tok = "".join(token_chars)
                        if tok != "provide":
                            symbols.append({
                                "symbol": tok,
                                "kind": "provide",
                                "file": rel_path,
                                "line": lineno,
                                "signature": stripped,
                            })
                    token_chars.clear()
                else:
                    if provide_depth == 1:
                        token_chars.append(ch)
            if token_chars and provide_depth == 1:
                tok = "".join(token_chars)
                if tok != "provide":
                    symbols.append({
                        "symbol": tok,
                        "kind": "provide",
                        "file": rel_path,
                        "line": lineno,
                        "signature": stripped,
                    })
            continue

        m = _RE_DEFINE_SYNTAX_FN.match(code_line) or _RE_DEFINE_SYNTAX_VAR.match(code_line)
        if m:
            symbols.append({
                "symbol": m.group(1),
                "kind": "define-syntax",
                "file": rel_path,
                "line": lineno,
                "signature": stripped,
            })
            continue

        m = _RE_DEFINE_FN.match(code_line) or _RE_DEFINE_VAR.match(code_line)
        if m:
            symbols.append({
                "symbol": m.group(1),
                "kind": "define",
                "file": rel_path,
                "line": lineno,
                "signature": stripped,
            })

    return symbols


class _ReplSession:
    """One persistent eshkol-repl subprocess with non-blocking line queues."""

    def __init__(
        self,
        session_id: str,
        repl_bin: Path,
        cwd: Path,
        env: Dict[str, str],
    ) -> None:
        self.session_id = session_id
        self.repl_bin = repl_bin
        self.created_at = time.time()
        self.eval_count = 0
        self.proc = subprocess.Popen(
            [str(repl_bin)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(cwd),
            env=env,
        )
        self.stdout_q: "queue.Queue[Optional[bytes]]" = queue.Queue()
        self.stderr_q: "queue.Queue[Optional[bytes]]" = queue.Queue()
        self._t_out = threading.Thread(
            target=self._reader_loop,
            args=(self.proc.stdout, self.stdout_q),
            daemon=True,
        )
        self._t_err = threading.Thread(
            target=self._reader_loop,
            args=(self.proc.stderr, self.stderr_q),
            daemon=True,
        )
        self._t_out.start()
        self._t_err.start()

    @staticmethod
    def _reader_loop(
        pipe: Optional[BinaryIO],
        sink: "queue.Queue[Optional[bytes]]",
    ) -> None:
        if pipe is None:
            sink.put(None)
            return
        try:
            while True:
                line = pipe.readline()
                if not line:
                    break
                sink.put(line)
        except OSError:
            pass
        finally:
            sink.put(None)
            try:
                pipe.close()
            except OSError:
                pass

    def is_alive(self) -> bool:
        return self.proc.poll() is None

    def drain_queue(self, q: "queue.Queue[Optional[bytes]]") -> List[bytes]:
        items: List[bytes] = []
        while True:
            try:
                item = q.get_nowait()
            except queue.Empty:
                break
            if item is None:
                # Preserve EOF marker for future readers.
                q.put(None)
                break
            items.append(item)
        return items

    def terminate(self) -> None:
        try:
            if self.proc.stdin is not None:
                self.proc.stdin.close()
        except OSError:
            pass
        if self.proc.poll() is None:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=1.5)
            except (OSError, subprocess.TimeoutExpired):
                try:
                    self.proc.kill()
                    self.proc.wait(timeout=1.5)
                except (OSError, subprocess.TimeoutExpired):
                    pass


class ReplSessionManager:
    """Manages bounded persistent warm eshkol-repl subprocesses."""

    def __init__(
        self,
        discovery: ToolchainDiscovery,
        repo_root: Path,
        env: Dict[str, str],
        max_sessions: int = MAX_REPL_SESSIONS,
    ) -> None:
        self._discovery = discovery
        self._repo_root = repo_root
        self._env = env
        self._max_sessions = max_sessions
        self._sessions: Dict[str, _ReplSession] = {}
        self._lock = threading.Lock()
        atexit.register(self.close_all)

    def _spawn(self, session_id: str, repl_bin: Path) -> _ReplSession:
        session = _ReplSession(
            session_id=session_id,
            repl_bin=repl_bin,
            cwd=self._repo_root,
            env=self._discovery.runner_subprocess_env(),
        )
        self._sessions[session_id] = session
        return session

    def close_all(self) -> int:
        with self._lock:
            sessions = list(self._sessions.values())
            self._sessions.clear()
        for sess in sessions:
            sess.terminate()
        return len(sessions)

    def list_sessions(self) -> Dict[str, Any]:
        with self._lock:
            items = [
                {
                    "session_id": sid,
                    "pid": sess.proc.pid,
                    "alive": sess.is_alive(),
                    "eval_count": sess.eval_count,
                    "created_at": round(sess.created_at, 3),
                }
                for sid, sess in sorted(self._sessions.items())
            ]
        return {
            "ok": True,
            "action": "list",
            "active_count": len(items),
            "max_sessions": self._max_sessions,
            "sessions": items,
        }

    def close_session(self, session_id: str) -> Dict[str, Any]:
        with self._lock:
            sess = self._sessions.pop(session_id, None)
        if sess is None:
            return {
                "ok": True,
                "action": "close",
                "session_id": session_id,
                "closed": False,
                "message": f"Session '{session_id}' was not active.",
            }
        sess.terminate()
        return {
            "ok": True,
            "action": "close",
            "session_id": session_id,
            "closed": True,
        }

    def reset_session(self, session_id: str) -> Dict[str, Any]:
        repl_bin, searched = self._discovery.find_eshkol_repl()
        if repl_bin is None:
            return _binary_not_found_error("eshkol-repl", searched)

        with self._lock:
            old = self._sessions.pop(session_id, None)
            if old is None and len(self._sessions) >= self._max_sessions:
                return {
                    "ok": False,
                    "error": "max_sessions_exceeded",
                    "message": (
                        f"Maximum active REPL sessions ({self._max_sessions}) reached. "
                        "Close an existing session before creating a new one."
                    ),
                    "max_sessions": self._max_sessions,
                }
        if old is not None:
            old.terminate()
        with self._lock:
            sess = self._spawn(session_id, repl_bin)
        return {
            "ok": True,
            "action": "reset",
            "session_id": session_id,
            "pid": sess.proc.pid,
            "restarted": old is not None,
        }

    def eval_in_session(
        self,
        session_id: str,
        source: str,
        timeout_sec: float,
    ) -> Dict[str, Any]:
        repl_bin, searched = self._discovery.find_eshkol_repl()
        if repl_bin is None:
            return _binary_not_found_error("eshkol-repl", searched)

        restarted = False
        with self._lock:
            sess = self._sessions.get(session_id)
            if sess is not None and not sess.is_alive():
                self._sessions.pop(session_id, None)
                sess.terminate()
                sess = None
                restarted = True
            if sess is None:
                if len(self._sessions) >= self._max_sessions:
                    return {
                        "ok": False,
                        "error": "max_sessions_exceeded",
                        "message": (
                            f"Maximum active REPL sessions ({self._max_sessions}) reached. "
                            "Close an existing session before creating a new one."
                        ),
                        "max_sessions": self._max_sessions,
                    }
                sess = self._spawn(session_id, repl_bin)

            # Drain any leftover banner or prior stderr before sending framed eval.
            sess.drain_queue(sess.stdout_q)
            sess.drain_queue(sess.stderr_q)

            nonce = secrets.token_hex(8)
            sentinel = f"__ESHKOL_MCP_DONE_{nonce}__"
            sentinel_bytes = sentinel.encode("ascii")
            payload = (
                source.rstrip("\n")
                + f'\n(display "{sentinel}") (newline)\n'
            ).encode("utf-8")

            start = time.monotonic()
            deadline = start + timeout_sec
            try:
                assert sess.proc.stdin is not None
                sess.proc.stdin.write(payload)
                sess.proc.stdin.flush()
            except OSError as exc:
                self._sessions.pop(session_id, None)
                sess.terminate()
                return {
                    "ok": False,
                    "action": "eval",
                    "session_id": session_id,
                    "error": "repl_write_failed",
                    "message": str(exc),
                    "timed_out": False,
                    "elapsed_ms": round((time.monotonic() - start) * 1000.0, 2),
                }

            out_chunks: List[bytes] = []
            timed_out = False
            exited_early = False

            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    timed_out = True
                    break
                try:
                    line = sess.stdout_q.get(timeout=min(remaining, 0.25))
                except queue.Empty:
                    if not sess.is_alive() and sess.stdout_q.empty():
                        exited_early = True
                        break
                    continue
                if line is None:
                    exited_early = True
                    break
                if sentinel_bytes in line:
                    idx = line.find(sentinel_bytes)
                    prefix = line[:idx]
                    if prefix:
                        out_chunks.append(prefix)
                    break
                out_chunks.append(line)

            err_chunks = sess.drain_queue(sess.stderr_q)
            elapsed_ms = round((time.monotonic() - start) * 1000.0, 2)
            stdout_text, stdout_trunc = _decode_bounded(b"".join(out_chunks))
            stderr_text, stderr_trunc = _decode_bounded(b"".join(err_chunks))

            if timed_out:
                self._sessions.pop(session_id, None)
                sess.terminate()
                # Cleanly restart a fresh warm session after a hang.
                fresh = self._spawn(session_id, repl_bin)
                return {
                    "ok": False,
                    "action": "eval",
                    "session_id": session_id,
                    "error": "timeout",
                    "timed_out": True,
                    "restarted": True,
                    "pid": fresh.proc.pid,
                    "stdout": stdout_text,
                    "stderr": stderr_text,
                    "stdout_truncated": stdout_trunc,
                    "stderr_truncated": stderr_trunc,
                    "elapsed_ms": elapsed_ms,
                }

            if exited_early:
                self._sessions.pop(session_id, None)
                exit_code = sess.proc.poll()
                sess.terminate()
                return {
                    "ok": False,
                    "action": "eval",
                    "session_id": session_id,
                    "error": "repl_exited",
                    "exit_code": exit_code,
                    "timed_out": False,
                    "restarted": restarted,
                    "stdout": stdout_text,
                    "stderr": stderr_text,
                    "stdout_truncated": stdout_trunc,
                    "stderr_truncated": stderr_trunc,
                    "elapsed_ms": elapsed_ms,
                }

            sess.eval_count += 1
            return {
                "ok": True,
                "action": "eval",
                "session_id": session_id,
                "pid": sess.proc.pid,
                "eval_count": sess.eval_count,
                "restarted": restarted,
                "timed_out": False,
                "stdout": stdout_text,
                "stderr": stderr_text,
                "stdout_truncated": stdout_trunc,
                "stderr_truncated": stderr_trunc,
                "elapsed_ms": elapsed_ms,
            }


def _validate_json_schema(
    value: Any,
    schema: Dict[str, Any],
    path: str = "arguments",
) -> Optional[str]:
    """Validate a JSON value against a published MCP tool inputSchema.

    Enforces:
      - JSON types ('object', 'string', 'integer', 'number', 'boolean', 'array', 'null')
      - 'required' properties on objects
      - closed 'additionalProperties: false' on objects
      - recursive 'properties' and 'items' validation
      - finite numbers (rejects NaN / Inf and booleans as numbers/integers)
    Returns an error description string on failure, or None when valid.
    """
    expected_type = schema.get("type")
    if expected_type is not None:
        allowed_types = expected_type if isinstance(expected_type, list) else [expected_type]
        matched = False
        for t in allowed_types:
            if t == "null" and value is None:
                matched = True
            elif t == "boolean" and isinstance(value, bool):
                matched = True
            elif t == "integer" and isinstance(value, int) and not isinstance(value, bool):
                matched = True
            elif t == "number" and isinstance(value, (int, float)) and not isinstance(value, bool):
                if not math.isfinite(float(value)):
                    return f"{path}: expected finite number, got {value!r}"
                matched = True
            elif t == "string" and isinstance(value, str):
                matched = True
            elif t == "array" and isinstance(value, list):
                matched = True
            elif t == "object" and isinstance(value, dict):
                matched = True
        if not matched:
            return f"{path}: expected type {expected_type!r}, got {type(value).__name__}"

    if isinstance(value, dict):
        props = schema.get("properties")
        props_dict = props if isinstance(props, dict) else {}
        required = schema.get("required")
        if isinstance(required, list):
            for req_key in required:
                if req_key not in value:
                    return f"{path}: missing required property '{req_key}'"
        if schema.get("additionalProperties") is False:
            unknown = sorted(k for k in value.keys() if k not in props_dict)
            if unknown:
                return f"{path}: unexpected property(ies) {', '.join(repr(k) for k in unknown)}"
        for key, item_val in value.items():
            if key in props_dict and isinstance(props_dict[key], dict):
                err = _validate_json_schema(item_val, props_dict[key], f"{path}.{key}")
                if err is not None:
                    return err
    elif isinstance(value, list):
        items_schema = schema.get("items")
        if isinstance(items_schema, dict):
            for idx, item in enumerate(value):
                err = _validate_json_schema(item, items_schema, f"{path}[{idx}]")
                if err is not None:
                    return err

    return None


