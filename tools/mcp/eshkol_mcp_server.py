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


class EshkolMCPServer:
    """Stateful MCP JSON-RPC 2.0 server for the Eshkol toolchain."""

    def __init__(
        self,
        repo_root: Optional[Path] = None,
        env: Optional[Dict[str, str]] = None,
    ) -> None:
        self.repo_root = (repo_root or _default_repo_root()).resolve()
        self.server_name = SERVER_NAME
        self.server_version = SERVER_VERSION
        self.discovery = ToolchainDiscovery(repo_root=self.repo_root, env=env)
        self.env = self.discovery.env
        self.repl_sessions = ReplSessionManager(
            discovery=self.discovery,
            repo_root=self.repo_root,
            env=self.env,
        )
        self._initialized = False
        self._cancel_lock = threading.Lock()
        self._cancelled_ids: set[Any] = set()
        self._active_cancel_events: Dict[Any, threading.Event] = {}
        self._tool_schemas_cache: Optional[Dict[str, Dict[str, Any]]] = None

    def _tool_schema_map(self) -> Dict[str, Dict[str, Any]]:
        if self._tool_schemas_cache is None:
            self._tool_schemas_cache = {
                str(defn["name"]): defn.get("inputSchema", {})
                for defn in self.tool_definitions()
                if isinstance(defn, dict) and isinstance(defn.get("name"), str)
            }
        return self._tool_schemas_cache

    def register_request(self, req_id: Any) -> threading.Event:
        """Register an in-flight request ID and return its cancellation Event."""
        with self._cancel_lock:
            ev = threading.Event()
            if req_id in self._cancelled_ids:
                ev.set()
            self._active_cancel_events[req_id] = ev
            return ev

    def cancel_request(self, req_id: Any) -> bool:
        """Mark a request ID as cancelled and signal its active Event if running."""
        with self._cancel_lock:
            self._cancelled_ids.add(req_id)
            ev = self._active_cancel_events.get(req_id)
            if ev is not None:
                ev.set()
                return True
            return False

    def is_cancelled(self, req_id: Any) -> bool:
        with self._cancel_lock:
            return req_id in self._cancelled_ids

    def finish_request(self, req_id: Any) -> None:
        with self._cancel_lock:
            self._active_cancel_events.pop(req_id, None)
            self._cancelled_ids.discard(req_id)

    def close(self) -> None:
        """Cleanly terminate any persistent background subprocesses."""
        self.repl_sessions.close_all()

    def tool_definitions(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": "eshkol_eval",
                "description": (
                    "Evaluate an Eshkol expression or program using JIT (-r), "
                    "AOT (-o + execute), or the bytecode VM."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "source": {
                            "type": "string",
                            "description": "Eshkol source code to evaluate.",
                        },
                        "mode": {
                            "type": "string",
                            "enum": ["jit", "aot", "vm"],
                            "default": "jit",
                            "description": "Execution backend: jit (eshkol-run -r), aot (compile+run), or vm.",
                        },
                        "timeout_sec": {
                            "type": "number",
                            "default": DEFAULT_TIMEOUT_SEC,
                            "description": f"Timeout in seconds (clamped to {MIN_TIMEOUT_SEC}..{MAX_TIMEOUT_SEC}).",
                        },
                        "no_stdlib": {
                            "type": "boolean",
                            "default": False,
                            "description": "Pass -n/--no-stdlib to eshkol-run.",
                        },
                        "strict_types": {
                            "type": "boolean",
                            "default": False,
                            "description": "Pass --types=strict to eshkol-run.",
                        },
                    },
                    "required": ["source"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "eshkol_compile",
                "description": (
                    "Compile Eshkol source to a native executable, LLVM IR (.ll), "
                    "or bytecode VM module (.eskb)."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "source": {
                            "type": "string",
                            "description": "Eshkol source code to compile.",
                        },
                        "target": {
                            "type": "string",
                            "enum": ["native", "llvm-ir", "eskb"],
                            "default": "native",
                            "description": "Compilation artifact target.",
                        },
                        "output_path": {
                            "type": "string",
                            "description": "Optional output file path. If omitted, compiles into a temporary directory.",
                        },
                        "opt_level": {
                            "type": "integer",
                            "minimum": 0,
                            "maximum": 3,
                            "description": "LLVM optimization level (-O 0..3).",
                        },
                        "profile": {
                            "type": "string",
                            "description": "Execution profile (--profile NAME, e.g. hosted-native, hosted-vm).",
                        },
                        "no_stdlib": {
                            "type": "boolean",
                            "default": False,
                            "description": "Pass -n/--no-stdlib to eshkol-run.",
                        },
                        "strict_types": {
                            "type": "boolean",
                            "default": False,
                            "description": "Pass --types=strict to eshkol-run.",
                        },
                        "timeout_sec": {
                            "type": "number",
                            "default": DEFAULT_TIMEOUT_SEC,
                            "description": f"Timeout in seconds (clamped to {MIN_TIMEOUT_SEC}..{MAX_TIMEOUT_SEC}).",
                        },
                    },
                    "required": ["source"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "eshkol_vm_parity",
                "description": (
                    "Run an Eshkol program on both native (eshkol-run -r) and VM "
                    "(eshkol-vm-standalone, optionally via --emit-eskb) and compare "
                    "normalized stdout and exit codes byte-for-byte."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "source": {
                            "type": "string",
                            "description": "Eshkol source program to verify across native and VM.",
                        },
                        "via_eskb": {
                            "type": "boolean",
                            "default": True,
                            "description": (
                                "If true, emit .eskb via eshkol-run --profile hosted-vm --emit-eskb "
                                "and execute on eshkol-vm-standalone. If false, pass .esk directly to VM."
                            ),
                        },
                        "timeout_sec": {
                            "type": "number",
                            "default": DEFAULT_TIMEOUT_SEC,
                            "description": f"Per-stage timeout in seconds (clamped to {MIN_TIMEOUT_SEC}..{MAX_TIMEOUT_SEC}).",
                        },
                    },
                    "required": ["source"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "eshkol_gpu_emit",
                "description": (
                    "Invoke eshkol-gpu-emit (ULG 2.0) to emit WGSL, SSE1 WGSL, Metal, "
                    "CUDA, Vulkan GLSL, SPIR-V, or C99 law code from an Eshkol law spec."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "source": {
                            "type": "string",
                            "description": "Eshkol GPU law (.esk) source specification.",
                        },
                        "backend": {
                            "type": "string",
                            "enum": list(GPU_BACKEND_FLAGS.keys()),
                            "description": "Target GPU/law backend to emit.",
                        },
                        "sf64": {
                            "type": "boolean",
                            "default": False,
                            "description": "Pass --gpu-sf64 for 53-bit IEEE-754 binary64 mode.",
                        },
                        "output_path": {
                            "type": "string",
                            "description": "Optional path to write the emitted kernel artifact.",
                        },
                        "timeout_sec": {
                            "type": "number",
                            "default": DEFAULT_TIMEOUT_SEC,
                            "description": f"Timeout in seconds (clamped to {MIN_TIMEOUT_SEC}..{MAX_TIMEOUT_SEC}).",
                        },
                    },
                    "required": ["source", "backend"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "eshkol_stdlib_search",
                "description": (
                    "Pure-Python offline search across lib/core/**/*.esk for "
                    "(define ...), (define-syntax ...), and (provide ...) symbols "
                    "with exact file paths and line numbers."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Substring or regex pattern to match against symbol names.",
                        },
                        "kind": {
                            "type": "string",
                            "enum": ["all", "define", "define-syntax", "provide"],
                            "default": "all",
                            "description": "Filter by declaration kind.",
                        },
                        "regex": {
                            "type": "boolean",
                            "default": False,
                            "description": "Treat query as a regular expression (case-insensitive).",
                        },
                        "limit": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": MAX_SEARCH_LIMIT,
                            "default": 50,
                            "description": f"Maximum number of matches to return (1..{MAX_SEARCH_LIMIT}).",
                        },
                    },
                    "required": ["query"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "eshkol_toolchain_info",
                "description": (
                    "Report detected Eshkol binary paths, eshkol-run --version, "
                    "repository root, available execution/GPU backends, and ICC/Tsotchke-chan bridges."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {},
                    "additionalProperties": False,
                },
            },
            {
                "name": "eshkol_repl_session",
                "description": (
                    "Manage persistent warm eshkol-repl subprocess sessions keyed by session_id "
                    "(eval, reset, close, list) with sentinel-delimited framing and timeout recovery."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": ["eval", "reset", "close", "list"],
                            "default": "eval",
                            "description": "Session operation: eval, reset, close, or list.",
                        },
                        "session_id": {
                            "type": "string",
                            "default": "default",
                            "description": "Session key (up to 64 characters).",
                        },
                        "source": {
                            "type": "string",
                            "description": "Eshkol source to evaluate (required when action='eval').",
                        },
                        "timeout_sec": {
                            "type": "number",
                            "default": DEFAULT_TIMEOUT_SEC,
                            "description": f"Timeout in seconds (clamped to {MIN_TIMEOUT_SEC}..{MAX_TIMEOUT_SEC}).",
                        },
                    },
                    "additionalProperties": False,
                },
            },
            {
                "name": "eshkol_ad_gradcheck",
                "description": (
                    "Verify Eshkol automatic differentiation (derivative / gradient) against "
                    "central finite differences across scalar or vector points."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "source": {
                            "type": "string",
                            "description": "Eshkol source defining fn_name.",
                        },
                        "fn_name": {
                            "type": "string",
                            "description": "Name of the scalar or vector function to differentiate.",
                        },
                        "points": {
                            "type": "array",
                            "description": "List of scalar floats or float vectors at which to verify derivatives.",
                        },
                        "eps": {
                            "type": "number",
                            "default": 1e-6,
                            "description": "Central finite-difference step size (default 1e-6).",
                        },
                        "tol": {
                            "type": "number",
                            "default": 1e-5,
                            "description": "Absolute/relative error tolerance (default 1e-5).",
                        },
                        "timeout_sec": {
                            "type": "number",
                            "default": DEFAULT_TIMEOUT_SEC,
                            "description": f"Timeout in seconds (clamped to {MIN_TIMEOUT_SEC}..{MAX_TIMEOUT_SEC}).",
                        },
                    },
                    "required": ["source", "fn_name", "points"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "eshkol_proof_check",
                "description": (
                    "Run strict type verification (eshkol-run --types=strict) or independent "
                    "mathematical certificate checking (tools/certcheck/eshkol_certcheck.py)."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "mode": {
                            "type": "string",
                            "enum": ["types_strict", "certcheck"],
                            "description": "Verification mode: types_strict or certcheck.",
                        },
                        "source": {
                            "type": "string",
                            "description": "Eshkol source code (required for mode='types_strict').",
                        },
                        "cert_path": {
                            "type": "string",
                            "description": "Path to a certificate JSON file or directory (required for mode='certcheck').",
                        },
                        "strict_certs": {
                            "type": "boolean",
                            "default": False,
                            "description": "Pass --strict to eshkol_certcheck.py (treat CONDITIONAL claims as failures).",
                        },
                        "no_stdlib": {
                            "type": "boolean",
                            "default": False,
                            "description": "Pass -n to eshkol-run when mode='types_strict'.",
                        },
                        "timeout_sec": {
                            "type": "number",
                            "default": DEFAULT_TIMEOUT_SEC,
                            "description": f"Timeout in seconds (clamped to {MIN_TIMEOUT_SEC}..{MAX_TIMEOUT_SEC}).",
                        },
                    },
                    "required": ["mode"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "eshkol_render_visual",
                "description": (
                    "Execute an Eshkol program that emits SVG (<svg...>) or PPM (P3/P6) to stdout, "
                    "validate the output header, and save the rendered artifact."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "source": {
                            "type": "string",
                            "description": "Eshkol program emitting SVG or PPM to stdout.",
                        },
                        "format": {
                            "type": "string",
                            "enum": ["auto", "svg", "ppm"],
                            "default": "auto",
                            "description": "Expected output format: auto, svg, or ppm.",
                        },
                        "output_path": {
                            "type": "string",
                            "description": "Optional output file path inside the repo root, temp dir, or ESHKOL_RENDER_DIR.",
                        },
                        "no_stdlib": {
                            "type": "boolean",
                            "default": False,
                            "description": "Pass -n to eshkol-run.",
                        },
                        "timeout_sec": {
                            "type": "number",
                            "default": DEFAULT_TIMEOUT_SEC,
                            "description": f"Timeout in seconds (clamped to {MIN_TIMEOUT_SEC}..{MAX_TIMEOUT_SEC}).",
                        },
                    },
                    "required": ["source"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "eshkol_ir_inspect",
                "description": (
                    "Inspect Eshkol compiler internals: LLVM IR (eshkol-run -i -o), "
                    "ESKB bytecode header/size/SHA-256 (--profile hosted-vm --emit-eskb), or compiler features (--features)."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "stage": {
                            "type": "string",
                            "enum": ["llvm_ir", "eskb_info", "features"],
                            "description": "Compiler inspection stage.",
                        },
                        "source": {
                            "type": "string",
                            "description": "Eshkol source (required for llvm_ir and eskb_info).",
                        },
                        "opt_level": {
                            "type": "integer",
                            "minimum": 0,
                            "maximum": 3,
                            "description": "Optional LLVM optimization level (-O 0..3) for llvm_ir.",
                        },
                        "no_stdlib": {
                            "type": "boolean",
                            "default": False,
                            "description": "Pass -n to eshkol-run.",
                        },
                        "timeout_sec": {
                            "type": "number",
                            "default": DEFAULT_TIMEOUT_SEC,
                            "description": f"Timeout in seconds (clamped to {MIN_TIMEOUT_SEC}..{MAX_TIMEOUT_SEC}).",
                        },
                    },
                    "required": ["stage"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "eshkol_benchmark",
                "description": (
                    "Benchmark an Eshkol program across selected engines (jit, aot_o0, aot_o2, vm) "
                    "for 1..20 iterations, reporting compile/run timings, peak RSS, and stdout consistency."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "source": {
                            "type": "string",
                            "description": "Eshkol program to benchmark.",
                        },
                        "engines": {
                            "type": "array",
                            "items": {
                                "type": "string",
                                "enum": ["jit", "aot_o0", "aot_o2", "vm"],
                            },
                            "default": ["jit", "aot_o2"],
                            "description": "Execution engines to benchmark.",
                        },
                        "iterations": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": MAX_BENCHMARK_ITERATIONS,
                            "default": 3,
                            "description": f"Measured iterations per engine (1..{MAX_BENCHMARK_ITERATIONS}).",
                        },
                        "no_stdlib": {
                            "type": "boolean",
                            "default": False,
                            "description": "Pass -n to eshkol-run.",
                        },
                        "timeout_sec": {
                            "type": "number",
                            "default": DEFAULT_TIMEOUT_SEC,
                            "description": f"Per-invocation timeout in seconds (clamped to {MIN_TIMEOUT_SEC}..{MAX_TIMEOUT_SEC}).",
                        },
                    },
                    "required": ["source"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "eshkol_icc_bridge",
                "description": (
                    "Bridge Eshkol with the local Infinite Context Coder (ICC) via strictly allowlisted "
                    "actions: selective_test_route, research_methods, bus_status, bus_send, "
                    "action_admission, nogood_memory, engine_diff, compiler_audit, receipt_validate, "
                    "numeric_diff, invariants, completion_oracle, and readiness_diff."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": [
                                "selective_test_route",
                                "research_methods",
                                "bus_status",
                                "bus_send",
                                "action_admission",
                                "nogood_memory",
                                "engine_diff",
                                "compiler_audit",
                                "receipt_validate",
                                "numeric_diff",
                                "invariants",
                                "completion_oracle",
                                "readiness_diff",
                            ],
                            "description": "Allowlisted ICC bridge action.",
                        },
                        "icc_repo": {
                            "type": "string",
                            "description": "Registered ICC repo name or repo path (default 'eshkol').",
                        },
                        "changed_paths": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Repository-relative changed file paths (required for selective_test_route).",
                        },
                        "recipient": {
                            "type": "string",
                            "description": "Target agent session/recipient (required for bus_send).",
                        },
                        "text": {
                            "type": "string",
                            "description": "Advisory message text (required for bus_send).",
                        },
                        "session": {
                            "type": "string",
                            "description": "Optional sender session ID for bus_send.",
                        },
                        "subaction": {
                            "type": "string",
                            "description": (
                                "Sub-action for action_admission (status|verify-ledger|decide) "
                                "or nogood_memory (audit|constraints)."
                            ),
                        },
                        "task_id": {
                            "type": "string",
                            "description": "Optional task_id filter for nogood_memory.",
                        },
                        "matrix": {
                            "type": "string",
                            "enum": ["differential", "hygiene"],
                            "description": "Optional matrix mode for engine_diff.",
                        },
                        "engine_a": {
                            "type": "string",
                            "description": "Optional left engine name for engine_diff.",
                        },
                        "engine_b": {
                            "type": "string",
                            "description": "Optional right engine name for engine_diff.",
                        },
                        "min_coverage": {
                            "type": "number",
                            "description": "Optional minimum coverage floor (0..1) for engine_diff.",
                        },
                        "config": {
                            "type": "string",
                            "description": "Optional config JSON path for compiler_audit.",
                        },
                        "targets": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Receipt file/directory targets for receipt_validate.",
                        },
                        "compare": {
                            "type": "array",
                            "items": {"type": "string"},
                            "minItems": 2,
                            "maxItems": 2,
                            "description": "Pair [A, B] of receipts to compare for receipt_validate.",
                        },
                        "allow_differ": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Axes permitted to differ in receipt_validate or numeric_diff.",
                        },
                        "baseline_a": {
                            "type": "string",
                            "description": "Left/reference baseline name for numeric_diff.",
                        },
                        "baseline_b": {
                            "type": "string",
                            "description": "Right/candidate baseline name for numeric_diff.",
                        },
                        "require_bit_exact": {
                            "type": "boolean",
                            "default": False,
                            "description": "Require bit-exact agreement in numeric_diff.",
                        },
                        "tol_cosine": {
                            "type": "number",
                            "description": "Optional cosine tolerance for numeric_diff.",
                        },
                        "tol_l2_rel": {
                            "type": "number",
                            "description": "Optional relative L2 tolerance for numeric_diff.",
                        },
                        "check": {
                            "type": "boolean",
                            "default": True,
                            "description": "Pass --check to invariants (default true).",
                        },
                        "show_history": {
                            "type": "boolean",
                            "default": False,
                            "description": "Pass --show-history to invariants.",
                        },
                        "path_prefix": {
                            "type": "string",
                            "description": "Optional repo-relative path prefix for invariants or completion_oracle.",
                        },
                        "target": {
                            "type": "string",
                            "description": "Optional target name for completion_oracle.",
                        },
                        "validate": {
                            "type": "boolean",
                            "default": False,
                            "description": "Pass --validate to completion_oracle.",
                        },
                        "before": {
                            "type": "string",
                            "description": "Path to earlier readiness JSON report (required for readiness_diff).",
                        },
                        "after": {
                            "type": "string",
                            "description": "Path to later readiness JSON report (required for readiness_diff).",
                        },
                        "limit": {
                            "type": "integer",
                            "description": "Optional max changed items per section for readiness_diff.",
                        },
                        "timeout_sec": {
                            "type": "number",
                            "default": DEFAULT_TIMEOUT_SEC,
                            "description": f"Timeout in seconds (clamped to {MIN_TIMEOUT_SEC}..{MAX_TIMEOUT_SEC}).",
                        },
                    },
                    "required": ["action"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "eshkol_tsotchke_sync",
                "description": (
                    "Bridge Eshkol receipts with Tsotchke-chan via tsotchke-presence using strictly "
                    "allowlisted actions: status, tell, active_holds, or consult."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": ["status", "tell", "active_holds", "consult"],
                            "description": "Allowlisted tsotchke-presence action.",
                        },
                        "text": {
                            "type": "string",
                            "description": "Message text to share (required for action='tell' or 'consult').",
                        },
                        "reply": {
                            "type": "boolean",
                            "default": False,
                            "description": "Request a short reply (--reply) when action='tell'.",
                        },
                        "session": {
                            "type": "string",
                            "description": "Optional session identifier (--session) when action='tell' or 'consult'.",
                        },
                        "timeout_sec": {
                            "type": "number",
                            "default": DEFAULT_TIMEOUT_SEC,
                            "description": f"Timeout in seconds (clamped to {MIN_TIMEOUT_SEC}..{MAX_TIMEOUT_SEC}).",
                        },
                    },
                    "required": ["action"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "eshkol_fuzz_shrink",
                "description": (
                    "Automated delta-debugging reducer for cross-engine Eshkol divergences. "
                    "Verifies divergence across two engines and iteratively shrinks top-level "
                    "S-expression forms and lines while preserving the divergence signature."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "source": {
                            "type": "string",
                            "description": "Diverging Eshkol source program to shrink.",
                        },
                        "engines": {
                            "type": "array",
                            "items": {
                                "type": "string",
                                "enum": ["native", "vm", "aot_o0", "aot_o2"],
                            },
                            "minItems": 2,
                            "maxItems": 2,
                            "default": ["native", "vm"],
                            "description": "Pair of distinct engines to compare (default ['native', 'vm']).",
                        },
                        "max_steps": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": MAX_SHRINK_STEPS,
                            "default": 40,
                            "description": f"Maximum delta-debugging probe steps (1..{MAX_SHRINK_STEPS}).",
                        },
                        "timeout_sec": {
                            "type": "number",
                            "default": DEFAULT_TIMEOUT_SEC,
                            "description": f"Per-engine timeout in seconds (clamped to {MIN_TIMEOUT_SEC}..{MAX_TIMEOUT_SEC}).",
                        },
                        "record_nogood": {
                            "type": "boolean",
                            "default": False,
                            "description": (
                                "When true and a divergence is found, record the causal nogood "
                                "fingerprint in local ratchet nogood memory and audit ICC nogood-memory."
                            ),
                        },
                        "export_regression_dir": {
                            "type": "string",
                            "description": (
                                "Optional directory path where a minimal standalone .esk regression "
                                "fixture and companion JSON provenance receipt will be written."
                            ),
                        },
                    },
                    "required": ["source"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "eshkol_refactor_slice",
                "description": (
                    "Compiler-restructuring planner combining ICC extraction-plan, "
                    "ICC selective-test-route, and scripts/abi_header_inventory.py check "
                    "for a target path and optional functions list in one structured call."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Repository-relative file path to analyze.",
                        },
                        "functions": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Optional list of function/symbol names for ICC extraction-plan.",
                        },
                        "include_edges": {
                            "type": "boolean",
                            "default": False,
                            "description": "Pass --include-edges to ICC extraction-plan.",
                        },
                        "timeout_sec": {
                            "type": "number",
                            "default": DEFAULT_TIMEOUT_SEC,
                            "description": f"Per-stage timeout in seconds (clamped to {MIN_TIMEOUT_SEC}..{MAX_TIMEOUT_SEC}).",
                        },
                    },
                    "required": ["path"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "eshkol_ratchet_gate",
                "description": (
                    "Evaluate ADR-0071 Monotonic Perfection Ratchet admission gates: "
                    "TCB manifest verification, ImpossibleBench canaries, Tsotchke active-holds veto, "
                    "Waudby-Smith & Ramdas hedged capital e-process, Fishtest pentanomial GSPRT, "
                    "asymmetric simplification gate, e-BH multi-candidate FDR control, and "
                    "Podkopaev-Ramdas sequential excess-risk drift sentinel."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "mode": {
                            "type": "string",
                            "enum": [
                                "full",
                                "e_process",
                                "fishtest",
                                "asymmetric",
                                "ebh",
                                "drift",
                                "tcb_check",
                                "canaries",
                            ],
                            "default": "full",
                            "description": "Ratchet gate evaluation mode.",
                        },
                        "observations": {
                            "type": "array",
                            "items": {"type": "number"},
                            "description": "Bounded [0, 1] paired trial outcomes for e-process / asymmetric gate.",
                        },
                        "pentanomial": {
                            "type": "array",
                            "items": {"type": "integer"},
                            "minItems": 5,
                            "maxItems": 5,
                            "description": "Paired pentanomial counts [LL, LD, DD/WL, WD, WW] for Fishtest GSPRT.",
                        },
                        "loc_delta": {
                            "type": "integer",
                            "default": 0,
                            "description": "Net LOC delta (< 0 triggers asymmetric simplification tolerance).",
                        },
                        "complexity_delta": {
                            "type": "integer",
                            "default": 0,
                            "description": "Net complexity delta (< 0 triggers asymmetric simplification tolerance).",
                        },
                        "candidate_e_values": {
                            "type": "object",
                            "additionalProperties": {"type": "number"},
                            "description": "Mapping of candidate_id -> e-value for e-BH FDR control.",
                        },
                        "in_dist_losses": {
                            "type": "array",
                            "items": {"type": "number"},
                            "description": "In-distribution bounded [0, 1] losses for drift sentinel.",
                        },
                        "held_out_losses": {
                            "type": "array",
                            "items": {"type": "number"},
                            "description": "Held-out / EMI bounded [0, 1] losses for drift sentinel.",
                        },
                        "alpha": {
                            "type": "number",
                            "default": 0.01,
                            "description": "Type-I error / FDR level in (0, 1).",
                        },
                        "beta": {
                            "type": "number",
                            "default": 0.05,
                            "description": "Type-II error level for Fishtest GSPRT.",
                        },
                        "elo0": {
                            "type": "number",
                            "default": 0.0,
                            "description": "Null Elo bound for Fishtest GSPRT.",
                        },
                        "elo1": {
                            "type": "number",
                            "default": 2.0,
                            "description": "Alternative Elo bound for Fishtest GSPRT.",
                        },
                        "delta_min": {
                            "type": "number",
                            "default": 0.02,
                            "description": "Minimum gain margin above null_mean for standard gain patches.",
                        },
                        "delta_tol": {
                            "type": "number",
                            "default": 0.015,
                            "description": "Bounded non-regression tolerance for simplification patches.",
                        },
                        "eps_tol": {
                            "type": "number",
                            "default": 0.05,
                            "description": "Excess-risk tolerance for Podkopaev-Ramdas drift sentinel.",
                        },
                        "tcb_manifest_path": {
                            "type": "string",
                            "description": "Optional path to pinned TCB manifest JSON file to verify.",
                        },
                        "check_holds": {
                            "type": "boolean",
                            "default": True,
                            "description": "Check Tsotchke-chan active holds in full mode.",
                        },
                        "run_canaries": {
                            "type": "boolean",
                            "default": True,
                            "description": "Run ImpossibleBench canary specs in full mode.",
                        },
                    },
                    "additionalProperties": False,
                },
            },
            {
                "name": "eshkol_emi_fuzz",
                "description": (
                    "Run ADR-0071 Layer 4 S-expression EMI mutations (orion dead-branch pruning, "
                    "athena dead-code insertion, hermes live-code preservation) or generate "
                    "metamorphic AD/physics oracles (ad_adjoint, complex_step, schwarz_hessian, symplectic)."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "mode": {
                            "type": "string",
                            "enum": ["mutate", "oracle"],
                            "default": "mutate",
                            "description": "Run EMI mutation on source or generate a metamorphic oracle.",
                        },
                        "source": {
                            "type": "string",
                            "description": "Eshkol S-expression source program (required for mode='mutate').",
                        },
                        "strategy": {
                            "type": "string",
                            "enum": ["orion", "athena", "hermes", "all"],
                            "default": "hermes",
                            "description": "EMI mutation strategy.",
                        },
                        "seed": {
                            "type": "integer",
                            "default": 0,
                            "description": "Deterministic PRNG seed for EMI mutation.",
                        },
                        "max_mutations": {
                            "type": "integer",
                            "default": 3,
                            "minimum": 1,
                            "maximum": 32,
                            "description": "Maximum mutations per pass (for athena/hermes).",
                        },
                        "oracle": {
                            "type": "string",
                            "enum": ["ad_adjoint", "complex_step", "schwarz_hessian", "symplectic"],
                            "default": "ad_adjoint",
                            "description": "Metamorphic oracle type when mode='oracle'.",
                        },
                        "verify_equivalence": {
                            "type": "boolean",
                            "default": False,
                            "description": "If true and eshkol-run is available, execute original vs mutated source.",
                        },
                        "timeout_sec": {
                            "type": "number",
                            "default": DEFAULT_TIMEOUT_SEC,
                            "description": f"Timeout in seconds (clamped to {MIN_TIMEOUT_SEC}..{MAX_TIMEOUT_SEC}).",
                        },
                    },
                    "additionalProperties": False,
                },
            },
            {
                "name": "eshkol_qd_archive",
                "description": (
                    "Manage the ADR-0071 Layer 7 CMA-MAE Quality-Diversity archive of verified "
                    "compiler/schedule elites indexed by (subsystem, ir_size_bucket, precision_mode, target_backend)."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": ["summary", "add", "list", "get_cell", "best"],
                            "description": "Archive operation.",
                        },
                        "archive_path": {
                            "type": "string",
                            "description": "Optional path to archive JSON (default .icc/ratchet/cma_mae_archive.json).",
                        },
                        "alpha": {
                            "type": "number",
                            "default": 0.1,
                            "description": "Threshold annealing rate alpha in (0, 1] when creating a new archive.",
                        },
                        "min_score": {
                            "type": "number",
                            "default": 0.0,
                            "description": "Initial cell threshold min_score when creating a new archive.",
                        },
                        "candidate_id": {
                            "type": "string",
                            "description": "Candidate identifier (required for action='add').",
                        },
                        "fitness": {
                            "type": "number",
                            "description": "Candidate fitness score (required for action='add').",
                        },
                        "patch_sha256": {
                            "type": "string",
                            "description": "SHA-256 of candidate patch (required for action='add').",
                        },
                        "subsystem": {
                            "type": "string",
                            "description": "Niche subsystem (required for add/get_cell).",
                        },
                        "ir_size_bucket": {
                            "type": "string",
                            "description": "Niche IR size bucket (required for add/get_cell).",
                        },
                        "precision_mode": {
                            "type": "string",
                            "description": "Niche precision mode (required for add/get_cell).",
                        },
                        "target_backend": {
                            "type": "string",
                            "description": "Niche target backend (required for add/get_cell).",
                        },
                        "metrics": {
                            "type": "object",
                            "description": "Optional metrics dict for action='add'.",
                        },
                        "metadata": {
                            "type": "object",
                            "description": "Optional metadata dict for action='add'.",
                        },
                    },
                    "required": ["action"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "eshkol_ratchet_ledger",
                "description": (
                    "Manage the ADR-0071 Layer 7 append-only SHA-256 prev_hash-chained "
                    "Ratchet Continuity Ledger (verify, append, head, list)."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": ["verify", "append", "head", "list"],
                            "description": "Ledger operation.",
                        },
                        "ledger_path": {
                            "type": "string",
                            "description": "Optional path to JSONL ledger (default .icc/ratchet/continuity_ledger.jsonl).",
                        },
                        "parent_sha": {"type": "string"},
                        "tcb_manifest_sha256": {"type": "string"},
                        "candidate_patch_sha256": {"type": "string"},
                        "frozen_snapshot_sha256": {"type": "string"},
                        "oracle_receipt_hashes": {
                            "type": "object",
                            "additionalProperties": {"type": "string"},
                        },
                        "e_process_state": {"type": "object"},
                        "nogood_chain_head": {"type": "string"},
                        "verdict": {"type": "string"},
                        "new_sha": {"type": "string"},
                    },
                    "required": ["action"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "eshkol_oracle_suite",
                "description": (
                    "Unified multi-oracle verifier invoking certcheck --strict, "
                    "scripts/run_sat_proof_gate.py, scripts/sympy_exact_ad_oracle.py, "
                    "scripts/run_rosette_oracle.sh, and proofs/lean/ Lean 4 replay with "
                    "bounded per-oracle timeouts and structured receipts."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "oracles": {
                            "type": "array",
                            "items": {
                                "type": "string",
                                "enum": list(ALLOWED_ORACLE_NAMES),
                            },
                            "default": list(ALLOWED_ORACLE_NAMES),
                            "description": (
                                "Subset of oracles to execute (certcheck, sat, sympy, rosette, lean). "
                                "Defaults to all five."
                            ),
                        },
                        "timeout_sec": {
                            "type": "number",
                            "default": DEFAULT_TIMEOUT_SEC,
                            "description": f"Per-oracle timeout in seconds (clamped to {MIN_TIMEOUT_SEC}..{MAX_TIMEOUT_SEC}).",
                        },
                        "certcheck_path": {
                            "type": "string",
                            "description": (
                                "Optional certificate file or directory for certcheck --strict "
                                "(defaults to tests/certificates/fixtures)."
                            ),
                        },
                        "lean_files": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Optional list of .lean filenames under proofs/lean/ to replay.",
                        },
                        "fail_fast": {
                            "type": "boolean",
                            "default": False,
                            "description": "Stop running remaining oracles on the first failure/timeout.",
                        },
                    },
                    "additionalProperties": False,
                },
            },
            {
                "name": "eshkol_mesh_exec",
                "description": (
                    "Safe multi-host execution router across computer_mesh hosts "
                    "(always allowing 'local' plus configured ESHKOL_MESH_HOSTS or live "
                    "mesh inventory) with strict allowlisted actions (probe, eval, "
                    "vm_parity, gpu_emit, benchmark, compiler_version), resource bounds, "
                    "dry-run preview, and host provenance."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "host": {
                            "type": "string",
                            "description": (
                                "Allowlisted target host in computer_mesh ('local' or an "
                                "enrolled host from ESHKOL_MESH_HOSTS / mesh inventory)."
                            ),
                        },
                        "action": {
                            "type": "string",
                            "enum": list(ALLOWED_MESH_ACTIONS),
                            "description": "Allowlisted action mode to execute.",
                        },
                        "source": {
                            "type": "string",
                            "description": "Eshkol source code (required for eval, vm_parity, gpu_emit, benchmark).",
                        },
                        "engine": {
                            "type": "string",
                            "enum": ["jit", "aot", "vm"],
                            "default": "jit",
                            "description": "Evaluation engine for action='eval'.",
                        },
                        "backend": {
                            "type": "string",
                            "enum": list(GPU_BACKEND_FLAGS.keys()),
                            "default": "wgsl",
                            "description": "Target GPU backend for action='gpu_emit'.",
                        },
                        "iterations": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": MAX_BENCHMARK_ITERATIONS,
                            "default": 3,
                            "description": "Measured iterations for action='benchmark'.",
                        },
                        "timeout_s": {
                            "type": "number",
                            "default": DEFAULT_TIMEOUT_SEC,
                            "description": f"Wall-clock and CPU timeout in seconds ({MIN_TIMEOUT_SEC}..{MAX_TIMEOUT_SEC}).",
                        },
                        "max_memory_mb": {
                            "type": "integer",
                            "minimum": MIN_MESH_MEMORY_MB,
                            "maximum": MAX_MESH_MEMORY_MB,
                            "default": DEFAULT_MESH_MEMORY_MB,
                            "description": f"Memory cap in MB ({MIN_MESH_MEMORY_MB}..{MAX_MESH_MEMORY_MB}).",
                        },
                        "dry_run": {
                            "type": "boolean",
                            "default": False,
                            "description": "When true, return the planned command and provenance without executing.",
                        },
                        "remote_repo_dir": {
                            "type": "string",
                            "description": "Optional remote repository directory path (safe characters only).",
                        },
                    },
                    "required": ["host", "action"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "eshkol_frontier_propose",
                "description": (
                    "WhiteFox / OMNI-EPIC pass-targeted frontier stress-program synthesizer. "
                    "Inspects a compiler pass file in lib/backend/ and/or targets a frontier "
                    "domain (ad_higher_order, oalr_closures, r7rs_continuations, "
                    "tensor_broadcast, sf64_numerics, vm_tail_calls) to synthesize deterministic "
                    ".esk stress candidates with optional EMI mutation and eval/vm_parity verification."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "pass_file": {
                            "type": "string",
                            "description": "Optional compiler pass path under lib/backend/ to inspect for trigger patterns.",
                        },
                        "domain": {
                            "type": "string",
                            "enum": list(ALLOWED_FRONTIER_DOMAINS),
                            "description": "Target frontier domain (inferred from pass_file if omitted).",
                        },
                        "count": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": MAX_FRONTIER_CANDIDATES,
                            "default": 4,
                            "description": f"Number of stress candidates to synthesize (1..{MAX_FRONTIER_CANDIDATES}).",
                        },
                        "seed": {
                            "type": "integer",
                            "default": 42,
                            "description": "Deterministic PRNG seed for candidate synthesis.",
                        },
                        "run_emi": {
                            "type": "boolean",
                            "default": False,
                            "description": "When true, also generate an EMI-mutated variant for each candidate.",
                        },
                        "verify": {
                            "type": "string",
                            "enum": ["none", "eval", "vm_parity"],
                            "default": "none",
                            "description": "Optional execution verification mode for generated candidates.",
                        },
                        "timeout_sec": {
                            "type": "number",
                            "default": DEFAULT_TIMEOUT_SEC,
                            "description": f"Per-candidate verification timeout ({MIN_TIMEOUT_SEC}..{MAX_TIMEOUT_SEC}).",
                        },
                    },
                    "additionalProperties": False,
                },
            },
            {
                "name": "eshkol_predict_impact",
                "description": (
                    "Predictive coupled-artifact & blast-radius analyzer. Given changed repo paths, "
                    "predicts stale generated artifacts (e.g. vm_prelude_cache.h, wasm_core_import_keys.json, "
                    "abi-header-baseline.json, eshkol-site.wasm, release_record.json), per-gate failure "
                    "probabilities, host memory/time estimates, and an exact pre-emptive repair checklist."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "changed_paths": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Repository-relative paths modified or planned to be modified.",
                        },
                        "query_icc": {
                            "type": "boolean",
                            "default": False,
                            "description": "When true and ICC is available, also query impact-analysis, selective-test-route, and nogood-memory.",
                        },
                        "log_prediction": {
                            "type": "boolean",
                            "default": True,
                            "description": "Log this prediction to the WorldModelCalibrator ledger for self-calibration.",
                        },
                        "world_model_path": {
                            "type": "string",
                            "description": "Optional custom path for the world-model predictions JSONL ledger.",
                        },
                    },
                    "required": ["changed_paths"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "eshkol_predict_abstract",
                "description": (
                    "Fast pre-execution symbolic & interval abstract interpreter for Eshkol S-expressions. "
                    "Runs in milliseconds without compiling to detect division-by-zero, log/sqrt domain errors, "
                    "catastrophic cancellation, f32/sf64/f64 ULP loss, recursion non-termination, reverse-AD "
                    "tape growth, and OALR region-escape risk."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "source": {
                            "type": "string",
                            "description": "Eshkol (.esk) S-expression source code to analyze.",
                        },
                        "env_bounds": {
                            "type": "object",
                            "description": "Optional map of variable names to [lo, hi] numeric intervals.",
                        },
                        "max_call_depth": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 64,
                            "default": 12,
                            "description": "Maximum abstract call-unrolling depth.",
                        },
                    },
                    "required": ["source"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "eshkol_predict_perf",
                "description": (
                    "Conformal scaling & resource forecaster. Fits power-law/polynomial scaling models "
                    "(runtime_ms, rss_mb, oalr_kb) from small-N probes with split conformal prediction "
                    "intervals, and forecasts expected e-process sample count N* to clear the Fishtest/SAVI gate."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "probes": {
                            "type": "array",
                            "items": {"type": "object"},
                            "description": "List of probe dicts with 'n', 'runtime_ms', and optional 'rss_mb', 'oalr_kb'.",
                        },
                        "target_ns": {
                            "type": "array",
                            "items": {"type": "number"},
                            "description": "Target problem sizes N to forecast.",
                        },
                        "alpha": {
                            "type": "number",
                            "default": 0.1,
                            "description": "Miscoverage level for conformal prediction intervals (0 < alpha < 1).",
                        },
                        "delta_mean": {
                            "type": "number",
                            "description": "Expected mean score shift for e-process N* forecast.",
                        },
                        "elo_delta": {
                            "type": "number",
                            "description": "Alternative Elo delta for e-process N* forecast.",
                        },
                        "variance": {
                            "type": "number",
                            "default": 0.04,
                            "description": "Estimated per-sample variance for e-process N* forecast.",
                        },
                        "gate_alpha": {
                            "type": "number",
                            "default": 0.01,
                            "description": "Type-I significance level of the e-process gate.",
                        },
                        "log_prediction": {
                            "type": "boolean",
                            "default": True,
                            "description": "Log primary forecast to WorldModelCalibrator.",
                        },
                        "world_model_path": {
                            "type": "string",
                            "description": "Optional custom path for world-model ledger.",
                        },
                    },
                    "required": ["probes", "target_ns"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "eshkol_predict_sensitivity",
                "description": (
                    "Differentiable sensitivity & gradient advisor. Computes exact forward-mode dual-number "
                    "gradients and central-difference Hessian diagonal curvature over compiler schedule/precision "
                    "parameters (tile_size, unroll_factor, precision_bits, region_depth) and recommends a "
                    "trust-region steepest-descent / damped-Newton step."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "params": {
                            "type": "object",
                            "description": "Parameter map, e.g. {'tile_size': 16, 'unroll_factor': 2, 'precision_bits': 32}.",
                        },
                        "bounds": {
                            "type": "object",
                            "description": "Optional map of parameter name to [lo, hi] bounds.",
                        },
                        "weights": {
                            "type": "object",
                            "description": "Optional objective weights {'latency': 1.0, 'memory': 0.4, 'ulp_error': 0.8}.",
                        },
                        "trust_radius": {
                            "type": "number",
                            "default": 0.25,
                            "description": "Relative trust-region radius (fraction of current parameter magnitude).",
                        },
                    },
                    "required": ["params"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "eshkol_predict_counterfactual",
                "description": (
                    "Counterfactual intervention simulator. Compares baseline vs intervention "
                    "(pass_substitution, monolith_slice, backend_switch, precision_change, schedule_change) "
                    "over the coupled-artifact causal graph and nogood history, returning causal deltas with "
                    "conformal uncertainty bands."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "intervention_kind": {
                            "type": "string",
                            "enum": [
                                "pass_substitution",
                                "monolith_slice",
                                "backend_switch",
                                "precision_change",
                                "schedule_change",
                            ],
                            "description": "Type of compiler/architecture intervention to simulate.",
                        },
                        "baseline_paths": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Paths touched in baseline.",
                        },
                        "intervention_paths": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Paths touched in counterfactual intervention.",
                        },
                        "baseline_metrics": {
                            "type": "object",
                            "description": "Optional baseline measurements {'runtime_ms': ..., 'memory_mb': ...}.",
                        },
                        "historical_nogood_count": {
                            "type": "integer",
                            "default": 0,
                            "description": "Number of prior nogoods associated with this subsystem.",
                        },
                        "log_prediction": {
                            "type": "boolean",
                            "default": True,
                            "description": "Log intervention delta prediction to WorldModelCalibrator.",
                        },
                        "world_model_path": {
                            "type": "string",
                            "description": "Optional custom path for world-model ledger.",
                        },
                    },
                    "required": ["intervention_kind"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "eshkol_predict_next_experiment",
                "description": (
                    "Active-inference next-experiment planner & multi-generation trajectory forecaster. "
                    "Ranks candidate experiments by Expected Information Gain (EIG) / Pareto gain per "
                    "compute-minute using CMA-MAE archive gaps + calibration uncertainty + ICC weakness/nogood "
                    "signals, and optionally forecasts multi-generation metric breach horizons over the "
                    "Ratchet Continuity Ledger."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "candidates": {
                            "type": "array",
                            "items": {"type": "object"},
                            "description": "Candidate experiment dicts (id, subsystem, ir_size_bucket, precision_mode, target_backend, estimated_compute_min, expected_fitness_gain, uncertainty).",
                        },
                        "weakness_scores": {
                            "type": "object",
                            "description": "Optional map of subsystem -> weakness score.",
                        },
                        "nogood_subsystems": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Subsystems with active nogood signatures.",
                        },
                        "metric_history": {
                            "type": "object",
                            "description": "Optional map of metric name -> list of historical values for trajectory breach forecasting.",
                        },
                        "horizon": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 50,
                            "default": 5,
                            "description": "Number of future generations to forecast.",
                        },
                        "thresholds": {
                            "type": "object",
                            "description": "Optional breach thresholds per metric (e.g. {'compile_time_sec': 180, 'wasm_size_kb': 4096, 'held_out_risk': 0.1}).",
                        },
                        "archive_path": {
                            "type": "string",
                            "description": "Optional path to CMA-MAE archive JSON.",
                        },
                        "ledger_path": {
                            "type": "string",
                            "description": "Optional path to Ratchet Continuity Ledger JSONL.",
                        },
                        "world_model_path": {
                            "type": "string",
                            "description": "Optional path to world-model predictions JSONL.",
                        },
                    },
                    "additionalProperties": False,
                },
            },
            {
                "name": "eshkol_world_model",
                "description": (
                    "Self-calibrating world-model ledger manager. Supports action='status' (inspect live "
                    "Brier score, empirical coverage, pinball loss, and online Conformal PID state), "
                    "action='log_prediction', and action='record_outcome' (close the feedback loop and "
                    "adapt Conformal PID uncertainty bands)."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": ["status", "log_prediction", "record_outcome"],
                            "default": "status",
                            "description": "World-model ledger action.",
                        },
                        "prediction_id": {
                            "type": "string",
                            "description": "Prediction ID returned by a predict_* tool (required for record_outcome).",
                        },
                        "observed_value": {
                            "type": "number",
                            "description": "Observed numeric outcome (for interval coverage, pinball loss, and Conformal PID).",
                        },
                        "observed_event": {
                            "type": "boolean",
                            "description": "Observed boolean outcome (for Brier score on probability predictions).",
                        },
                        "notes": {
                            "type": "string",
                            "description": "Optional outcome notes.",
                        },
                        "predictor": {
                            "type": "string",
                            "description": "Predictor name (for log_prediction).",
                        },
                        "predicted_point": {
                            "type": "number",
                            "description": "Point prediction (for log_prediction).",
                        },
                        "predicted_lo": {
                            "type": "number",
                            "description": "Lower conformal bound (for log_prediction).",
                        },
                        "predicted_hi": {
                            "type": "number",
                            "description": "Upper conformal bound (for log_prediction).",
                        },
                        "predicted_prob": {
                            "type": "number",
                            "description": "Predicted event probability in [0, 1] (for log_prediction).",
                        },
                        "alpha": {
                            "type": "number",
                            "default": 0.1,
                            "description": "Target miscoverage alpha.",
                        },
                        "world_model_path": {
                            "type": "string",
                            "description": "Optional custom path for world-model predictions JSONL.",
                        },
                    },
                    "additionalProperties": False,
                },
            },
            {
                "name": "eshkol_compile_intent",
                "description": (
                    "Primary v3.0 Typed-Intent Cognitive Compiler Front Door: runs "
                    "Honesty Ledger -> QTT effect/linearity validation -> compile-time "
                    "abstract interpretation -> canonical EshkolCore IR emission -> "
                    "Merkle IR cache lookup -> non-authoritative Noesis strategy arbitration "
                    "-> optional dry-run/execution -> Invariant I-8 Proof-DAG envelope -> "
                    "compilation-failure meta-optimization feedback."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "goal": {
                            "type": "string",
                            "description": "Concise goal of the typed intent.",
                        },
                        "domain": {
                            "type": "string",
                            "enum": ["eval", "compile", "refactor", "proof", "fuzz", "predict", "ratchet"],
                            "description": "Target compiler/toolchain domain.",
                        },
                        "effect_caps": {
                            "type": "array",
                            "description": (
                                "Non-empty list of effect capabilities ('read_only', 'sandbox_exec', "
                                "'mesh_exec', 'ratchet_admit') or objects {'cap': ..., 'linearity': ...}."
                            ),
                            "items": {},
                        },
                        "linearity": {
                            "type": "string",
                            "enum": ["0", "1", "affine", "omega"],
                            "default": "affine",
                            "description": "Default QTT linearity grade for effect_caps.",
                        },
                        "budget": {
                            "type": "object",
                            "properties": {
                                "timeout_s": {"type": "number"},
                                "max_memory_mb": {"type": "integer"},
                            },
                            "description": "Resource budget {'timeout_s': number, 'max_memory_mb': int}.",
                        },
                        "code": {
                            "type": "string",
                            "description": "Optional Eshkol (.esk) source code to statically check and lower.",
                        },
                        "touched_files": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Optional repo-relative files touched by this intent.",
                        },
                        "pre_conditions": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Optional declared pre-conditions.",
                        },
                        "post_conditions": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Optional declared post-conditions.",
                        },
                        "dry_run": {
                            "type": "boolean",
                            "default": True,
                            "description": "If true (default), emit verified IR and strategy without executing code.",
                        },
                        "bypass_cache": {
                            "type": "boolean",
                            "default": False,
                            "description": "If true, bypass Merkle IR cache hit lookup.",
                        },
                        "allowed_effect_caps": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Optional ceiling of allowed effect capabilities.",
                        },
                        "tcb_manifest_path": {
                            "type": "string",
                            "description": "Optional custom TCB manifest path for Honesty Ledger.",
                        },
                        "require_pinned_tcb": {
                            "type": "boolean",
                            "default": False,
                            "description": "If true, refuse compilation when no pinned TCB manifest file exists.",
                        },
                        "ledger_path": {
                            "type": "string",
                            "description": "Optional custom Ratchet Continuity Ledger path.",
                        },
                        "merkle_cache_path": {
                            "type": "string",
                            "description": "Optional custom Merkle IR cache JSON path.",
                        },
                        "feedback_path": {
                            "type": "string",
                            "description": "Optional custom compilation-failure feedback JSONL path.",
                        },
                        "check_icc_doctor": {
                            "type": "boolean",
                            "default": False,
                            "description": "If true, include optional ICC doctor freshness check in Honesty Ledger.",
                        },
                        "timeout_s": {
                            "type": "number",
                            "default": 15.0,
                            "description": "Timeout in seconds for Noesis arbitration subprocess.",
                        },
                    },
                    "required": ["goal", "domain", "effect_caps", "budget"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "eshkol_noesis_arbitrate",
                "description": (
                    "Direct typed bridge to Noesis `mode-decision` or `autonomy-plan` using "
                    "strict bounded Eshkol S-expression alists (<=32,768 chars, <=48 parens). "
                    "Falls back cleanly to a deterministic local non-authoritative arbiter if "
                    "`bin/noesis` is absent. ALWAYS enforces `may_execute=false` and `authoritative=false`."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "mode": {
                            "type": "string",
                            "enum": ["mode_decision", "autonomy_plan"],
                            "default": "mode_decision",
                            "description": "Noesis transport mode to invoke.",
                        },
                        "frame": {
                            "type": "object",
                            "description": "Cognitive frame fields (frame_id, goal, requested_mode, constraints, ...).",
                        },
                        "semantic_state": {
                            "type": "object",
                            "description": "8-axis BPS semantic task state (problem_clarity_bps, blockage_bps, ...).",
                        },
                        "mode_policy": {
                            "type": "object",
                            "description": "Optional mode-arbitration policy overrides.",
                        },
                        "job": {
                            "type": "object",
                            "description": "Job descriptor (used when mode='autonomy_plan').",
                        },
                        "autonomy_policy": {
                            "type": "object",
                            "description": "Autonomy policy descriptor (used when mode='autonomy_plan').",
                        },
                        "timeout_s": {
                            "type": "number",
                            "default": 15.0,
                            "description": "Subprocess timeout in seconds.",
                        },
                    },
                    "additionalProperties": False,
                },
            },
            {
                "name": "eshkol_honesty_gate",
                "description": (
                    "Run live fail-closed Honesty Ledger substrate verification (TCB manifest "
                    "integrity, Tsotchke-chan active holds veto, Ratchet Continuity Ledger hash "
                    "chain, optional ICC doctor freshness, and Noesis bridge availability) plus "
                    "aggregated compilation-failure meta-optimizer weights."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "tcb_manifest_path": {
                            "type": "string",
                            "description": "Optional custom TCB manifest JSON path.",
                        },
                        "require_pinned_tcb": {
                            "type": "boolean",
                            "default": False,
                            "description": "If true, fail-closed when no pinned TCB manifest exists.",
                        },
                        "ledger_path": {
                            "type": "string",
                            "description": "Optional custom continuity ledger JSONL path.",
                        },
                        "feedback_path": {
                            "type": "string",
                            "description": "Optional custom compilation-failure feedback JSONL path.",
                        },
                        "check_icc_doctor": {
                            "type": "boolean",
                            "default": False,
                            "description": "If true, also check optional ICC doctor freshness.",
                        },
                        "timeout_s": {
                            "type": "number",
                            "default": 5.0,
                            "description": "Timeout in seconds for external checks.",
                        },
                    },
                    "additionalProperties": False,
                },
            },
            {
                "name": "eshkol_noesis_certify",
                "description": (
                    "Run the 4-step Astra-21 Noesis <-> certcheck --strict <-> CE9 v2 "
                    "certification adapter: validate raw Noesis carrier (rejecting duplicate "
                    "keys, trailing records, blocked plans, and masquerading fallbacks) and "
                    "separately identified ProofDAGEnvelope, project mathematical claim nodes "
                    "into eshkol.certificate.v1 and verify with eshkol_certcheck.py --strict, "
                    "enforce CE9 v2 DAG-root separation, emit eshkol.noesis_cert_receipt.v1, "
                    "and optionally seal under RatchetContinuityLedger's writer lock. "
                    "ALWAYS enforces may_execute=false and authoritative=false."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "noesis_carrier": {
                            "description": "Raw Noesis carrier (JSON string, Eshkol S-expr string, or dict).",
                        },
                        "envelope": {
                            "type": "object",
                            "description": "Separately identified eshkol.proof_dag_envelope.v1 object.",
                        },
                        "expected_ir_digest": {
                            "type": "string",
                            "description": "Expected SHA-256 IR digest bound to the envelope.",
                        },
                        "expected_context_id": {
                            "type": "string",
                            "description": "Optional expected context_id / context_digest binding.",
                        },
                        "ledger_path": {
                            "type": "string",
                            "description": "Optional RatchetContinuityLedger JSONL path for head check & locked sealing.",
                        },
                        "expected_ledger_head": {
                            "type": "string",
                            "description": "Optional expected ledger head SHA-256 hash.",
                        },
                        "seal_to_ledger": {
                            "type": "boolean",
                            "default": False,
                            "description": "If true, atomically recheck head under writer lock and append receipt digest via oracle_receipt_hashes.",
                        },
                        "allow_fallback": {
                            "type": "boolean",
                            "default": False,
                            "description": "Whether to allow non-native local fallback carriers (default false for certification).",
                        },
                        "ce9_receipt_digest": {
                            "type": "string",
                            "description": "Optional independently verified CE9 v2 receipt SHA-256 digest.",
                        },
                        "ce9_chain": {
                            "type": "object",
                            "description": "Optional CE9 v2 chain metadata for link/context/epoch/DAG-root separation checks.",
                        },
                        "program": {
                            "type": "string",
                            "default": "noesis-cert-adapter",
                            "description": "Program label embedded in the projected eshkol.certificate.v1 document.",
                        },
                        "timeout_s": {
                            "type": "number",
                            "default": 15.0,
                            "description": "Timeout in seconds for eshkol_certcheck.py --strict.",
                        },
                    },
                    "required": ["noesis_carrier", "envelope", "expected_ir_digest"],
                    "additionalProperties": False,
                },
            },
        ]

    # ------------------------------------------------------------------
    # Tool implementations
    # ------------------------------------------------------------------

    def tool_eshkol_eval(self, args: Dict[str, Any]) -> Dict[str, Any]:
        source = args.get("source")
        if not isinstance(source, str) or not source.strip():
            return {
                "ok": False,
                "error": "invalid_argument",
                "message": "'source' must be a non-empty string.",
            }
        mode = args.get("mode", "jit")
        if mode not in ("jit", "aot", "vm"):
            return {
                "ok": False,
                "error": "invalid_argument",
                "message": f"Unsupported mode '{mode}'. Expected 'jit', 'aot', or 'vm'.",
            }
        timeout_sec = _clamp_timeout(args.get("timeout_sec"))
        no_stdlib = bool(args.get("no_stdlib", False))
        strict_types = bool(args.get("strict_types", False))

        with tempfile.TemporaryDirectory(prefix="eshkol_mcp_eval_") as tmpdir:
            tmp = Path(tmpdir)
            src_path = tmp / "program.esk"
            src_path.write_text(source, encoding="utf-8")

            if mode == "vm":
                vm_bin, searched = self.discovery.find_eshkol_vm()
                if vm_bin is None:
                    return _binary_not_found_error("eshkol-vm-standalone", searched)
                stdlib_dir, _, _ = self.discovery.find_stdlib_dir()
                vm_env = self.discovery.vm_subprocess_env()
                cmd = [str(vm_bin), str(src_path)]
                res = _run_subprocess(
                    cmd,
                    timeout_sec=timeout_sec,
                    cwd=self.repo_root,
                    env=vm_env,
                    sandbox=True,
                )
                diag = classify_vm_diagnostic(
                    exit_code=res["exit_code"],
                    timed_out=res["timed_out"],
                    stdout=res["stdout"],
                    stderr=res["stderr"],
                    stdlib_dir=stdlib_dir,
                )
                ok = diag is None
                return {
                    "ok": ok,
                    "mode": mode,
                    "error": diag,
                    "diagnostic": diag,
                    **({"error_code": E_TIMEOUT} if res["timed_out"] else {}),
                    **res,
                }

            run_bin, searched = self.discovery.find_eshkol_run()
            if run_bin is None:
                return _binary_not_found_error("eshkol-run", searched)

            runner_env = self.discovery.runner_subprocess_env()
            flags: List[str] = []
            if no_stdlib:
                flags.append("-n")
            if strict_types:
                flags.append("--types=strict")

            if mode == "jit":
                cmd = [str(run_bin), *flags, "-r", str(src_path)]
                res = _run_subprocess(
                    cmd,
                    timeout_sec=timeout_sec,
                    cwd=self.repo_root,
                    env=runner_env,
                    sandbox=True,
                )
                stdlib_missing = is_stdlib_missing_output(res["stdout"], res["stderr"])
                ok = (not res["timed_out"]) and (res["exit_code"] == 0) and (not stdlib_missing)
                err = (
                    "timeout"
                    if res["timed_out"]
                    else ("stdlib_not_found" if stdlib_missing else (None if ok else "execution_failed"))
                )
                return {
                    "ok": ok,
                    "mode": mode,
                    "error": err,
                    "diagnostic": err,
                    **({"error_code": E_TIMEOUT} if res["timed_out"] else {}),
                    **res,
                }

            # mode == "aot"
            out_bin = tmp / "program_aot"
            compile_cmd = [str(run_bin), *flags, "-o", str(out_bin), str(src_path)]
            compile_res = _run_subprocess(
                compile_cmd,
                timeout_sec=timeout_sec,
                cwd=self.repo_root,
                env=runner_env,
                sandbox=True,
            )
            if compile_res["timed_out"] or compile_res["exit_code"] != 0:
                stdlib_missing = is_stdlib_missing_output(compile_res["stdout"], compile_res["stderr"])
                err = (
                    "timeout"
                    if compile_res["timed_out"]
                    else ("stdlib_not_found" if stdlib_missing else "compile_failed")
                )
                return {
                    "ok": False,
                    "mode": mode,
                    "stage": "compile",
                    "error": err,
                    "diagnostic": err,
                    **({"error_code": E_TIMEOUT} if compile_res["timed_out"] else {}),
                    **compile_res,
                }
            remaining = max(MIN_TIMEOUT_SEC, timeout_sec - (compile_res["elapsed_ms"] / 1000.0))
            run_res = _run_subprocess(
                [str(out_bin)],
                timeout_sec=remaining,
                cwd=self.repo_root,
                env=runner_env,
                sandbox=True,
            )
            total_ms = round(compile_res["elapsed_ms"] + run_res["elapsed_ms"], 2)
            ok = (not run_res["timed_out"]) and (run_res["exit_code"] == 0)
            return {
                "ok": ok,
                "mode": mode,
                "stage": "run",
                "error": "timeout" if run_res["timed_out"] else (None if ok else "execution_failed"),
                **({"error_code": E_TIMEOUT} if run_res["timed_out"] else {}),
                "exit_code": run_res["exit_code"],
                "stdout": run_res["stdout"],
                "stderr": run_res["stderr"],
                "stdout_truncated": run_res["stdout_truncated"],
                "stderr_truncated": run_res["stderr_truncated"],
                "timed_out": run_res["timed_out"],
                "elapsed_ms": total_ms,
                "compile_elapsed_ms": compile_res["elapsed_ms"],
                "run_elapsed_ms": run_res["elapsed_ms"],
            }

    def tool_eshkol_compile(self, args: Dict[str, Any]) -> Dict[str, Any]:
        source = args.get("source")
        if not isinstance(source, str) or not source.strip():
            return {
                "ok": False,
                "error": "invalid_argument",
                "message": "'source' must be a non-empty string.",
            }
        target = args.get("target", "native")
        if target not in ("native", "llvm-ir", "eskb"):
            return {
                "ok": False,
                "error": "invalid_argument",
                "message": f"Unsupported target '{target}'. Expected 'native', 'llvm-ir', or 'eskb'.",
            }
        timeout_sec = _clamp_timeout(args.get("timeout_sec"))
        output_path_arg = args.get("output_path")
        opt_level = args.get("opt_level")
        profile = args.get("profile")
        no_stdlib = bool(args.get("no_stdlib", False))
        strict_types = bool(args.get("strict_types", False))

        run_bin, searched = self.discovery.find_eshkol_run()
        if run_bin is None:
            return _binary_not_found_error("eshkol-run", searched)

        with tempfile.TemporaryDirectory(prefix="eshkol_mcp_compile_") as tmpdir:
            tmp = Path(tmpdir)
            src_path = tmp / "input.esk"
            src_path.write_text(source, encoding="utf-8")

            flags: List[str] = []
            if no_stdlib:
                flags.append("-n")
            if strict_types:
                flags.append("--types=strict")
            if opt_level is not None:
                try:
                    lvl = int(opt_level)
                except (TypeError, ValueError):
                    return {
                        "ok": False,
                        "error": "invalid_argument",
                        "message": "'opt_level' must be an integer 0..3.",
                    }
                if lvl < 0 or lvl > 3:
                    return {
                        "ok": False,
                        "error": "invalid_argument",
                        "message": "'opt_level' must be between 0 and 3.",
                    }
                flags.extend(["-O", str(lvl)])

            if target == "native":
                if profile:
                    flags.extend(["--profile", str(profile)])
                out_file = Path(output_path_arg).resolve() if output_path_arg else (tmp / "out_bin")
                if output_path_arg:
                    out_file.parent.mkdir(parents=True, exist_ok=True)
                cmd = [str(run_bin), *flags, "-o", str(out_file), str(src_path)]
                produced_path = out_file
            elif target == "llvm-ir":
                if profile:
                    flags.extend(["--profile", str(profile)])
                # Verified in exe/eshkol-run.cpp: dump_ir writes `<output>.ll`.
                prefix = tmp / "module_ir"
                cmd = [str(run_bin), *flags, "-i", "-o", str(prefix), str(src_path)]
                produced_path = Path(f"{prefix}.ll")
            else:  # target == "eskb"
                vm_profile = str(profile) if profile else "hosted-vm"
                out_file = Path(output_path_arg).resolve() if output_path_arg else (tmp / "module.eskb")
                if output_path_arg:
                    out_file.parent.mkdir(parents=True, exist_ok=True)
                cmd = [
                    str(run_bin),
                    "--profile",
                    vm_profile,
                    "--emit-eskb",
                    str(out_file),
                    *flags,
                    str(src_path),
                ]
                produced_path = out_file

            res = _run_subprocess(
                cmd,
                timeout_sec=timeout_sec,
                cwd=self.repo_root,
                env=self.discovery.runner_subprocess_env(),
            )
            ok = (not res["timed_out"]) and (res["exit_code"] == 0) and produced_path.is_file()

            payload: Dict[str, Any] = {
                "ok": ok,
                "target": target,
                "error": (
                    "timeout"
                    if res["timed_out"]
                    else (None if ok else ("artifact_missing" if res["exit_code"] == 0 else "compile_failed"))
                ),
                **res,
            }

            if produced_path.is_file():
                raw_bytes = produced_path.read_bytes()
                payload["artifact_bytes"] = len(raw_bytes)
                payload["artifact_sha256"] = hashlib.sha256(raw_bytes).hexdigest()
                if target == "llvm-ir":
                    if output_path_arg:
                        dest = Path(output_path_arg).resolve()
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        dest.write_bytes(raw_bytes)
                        payload["artifact_path"] = str(dest)
                    ir_text, ir_trunc = _decode_bounded(raw_bytes)
                    payload["ir"] = ir_text
                    payload["ir_truncated"] = ir_trunc
                elif output_path_arg:
                    payload["artifact_path"] = str(produced_path)

            return payload

    def tool_eshkol_vm_parity(self, args: Dict[str, Any]) -> Dict[str, Any]:
        source = args.get("source")
        if not isinstance(source, str) or not source.strip():
            return {
                "ok": False,
                "error": "invalid_argument",
                "message": "'source' must be a non-empty string.",
            }
        via_eskb = bool(args.get("via_eskb", True))
        timeout_sec = _clamp_timeout(args.get("timeout_sec"))

        run_bin, run_searched = self.discovery.find_eshkol_run()
        vm_bin, vm_searched = self.discovery.find_eshkol_vm()
        selected_bins = {
            "eshkol-run": str(run_bin) if run_bin is not None else None,
            "eshkol-vm": str(vm_bin) if vm_bin is not None else None,
        }
        compiler_ver = self.discovery.probe_version(run_bin) if run_bin is not None else None

        if run_bin is None:
            err = _binary_not_found_error("eshkol-run", run_searched)
            err["comparison_receipt"] = build_backend_comparison_receipt(
                repo_root=self.repo_root,
                selected_binaries=selected_bins,
                backends=["native", "vm"],
                source=source,
                compiler_version=compiler_ver,
                status="unsupported_backend",
                unsupported_backends=["native"] + (["vm"] if vm_bin is None else []),
                details={"via_eskb": via_eskb, "reason": "eshkol-run binary not found"},
            )
            return err

        if vm_bin is None:
            err = _binary_not_found_error("eshkol-vm-standalone", vm_searched)
            err["comparison_receipt"] = build_backend_comparison_receipt(
                repo_root=self.repo_root,
                selected_binaries=selected_bins,
                backends=["native", "vm"],
                source=source,
                compiler_version=compiler_ver,
                status="unsupported_backend",
                unsupported_backends=["vm"],
                details={"via_eskb": via_eskb, "reason": "eshkol-vm-standalone binary not found"},
            )
            return err

        total_start = time.monotonic()
        runner_env = self.discovery.runner_subprocess_env()
        vm_env = self.discovery.vm_subprocess_env()
        stdlib_dir, _, _ = self.discovery.find_stdlib_dir()
        with tempfile.TemporaryDirectory(prefix="eshkol_mcp_parity_") as tmpdir:
            tmp = Path(tmpdir)
            src_path = tmp / "parity.esk"
            src_path.write_text(source, encoding="utf-8")

            native_res = _run_subprocess(
                [str(run_bin), "-r", str(src_path)],
                timeout_sec=timeout_sec,
                cwd=self.repo_root,
                env=runner_env,
                sandbox=True,
            )

            eskb_emit_res: Optional[Dict[str, Any]] = None
            if via_eskb:
                eskb_path = tmp / "parity.eskb"
                eskb_emit_res = _run_subprocess(
                    [
                        str(run_bin),
                        "--profile",
                        "hosted-vm",
                        "--emit-eskb",
                        str(eskb_path),
                        str(src_path),
                    ],
                    timeout_sec=timeout_sec,
                    cwd=self.repo_root,
                    env=runner_env,
                    sandbox=True,
                )
                if eskb_emit_res["timed_out"] or eskb_emit_res["exit_code"] != 0 or not eskb_path.is_file():
                    total_ms = round((time.monotonic() - total_start) * 1000.0, 2)
                    receipt_status = "timeout" if eskb_emit_res["timed_out"] else "error"
                    stdlib_missing = is_stdlib_missing_output(
                        eskb_emit_res["stdout"], eskb_emit_res["stderr"]
                    )
                    err_diag = (
                        "timeout"
                        if eskb_emit_res["timed_out"]
                        else ("stdlib_not_found" if stdlib_missing else "eskb_emit_failed")
                    )
                    return {
                        "ok": False,
                        "parity": False,
                        "error": err_diag,
                        "diagnostic": err_diag,
                        "error_code": E_TIMEOUT if eskb_emit_res["timed_out"] else E_ORACLE_FAILURE,
                        "via_eskb": True,
                        "native": native_res,
                        "eskb_emit": eskb_emit_res,
                        "vm": None,
                        "elapsed_ms": total_ms,
                        "comparison_receipt": build_backend_comparison_receipt(
                            repo_root=self.repo_root,
                            selected_binaries=selected_bins,
                            backends=["native", "vm"],
                            source=source,
                            compiler_version=compiler_ver,
                            status=receipt_status,
                            details={"via_eskb": True, "stage": "eskb_emit", "diagnostic": err_diag},
                        ),
                    }
                vm_res = _run_subprocess(
                    [str(vm_bin), str(eskb_path)],
                    timeout_sec=timeout_sec,
                    cwd=self.repo_root,
                    env=vm_env,
                    sandbox=True,
                )
            else:
                vm_res = _run_subprocess(
                    [str(vm_bin), str(src_path)],
                    timeout_sec=timeout_sec,
                    cwd=self.repo_root,
                    env=vm_env,
                    sandbox=True,
                )

            total_ms = round((time.monotonic() - total_start) * 1000.0, 2)
            if native_res["timed_out"] or vm_res["timed_out"]:
                return {
                    "ok": False,
                    "parity": False,
                    "error": "timeout",
                    "diagnostic": "timeout",
                    "error_code": E_TIMEOUT,
                    "via_eskb": via_eskb,
                    "native": native_res,
                    "eskb_emit": eskb_emit_res,
                    "vm": vm_res,
                    "elapsed_ms": total_ms,
                    "comparison_receipt": build_backend_comparison_receipt(
                        repo_root=self.repo_root,
                        selected_binaries=selected_bins,
                        backends=["native", "vm"],
                        source=source,
                        compiler_version=compiler_ver,
                        status="timeout",
                        details={
                            "via_eskb": via_eskb,
                            "native_timed_out": native_res["timed_out"],
                            "vm_timed_out": vm_res["timed_out"],
                        },
                    ),
                }

            native_norm = _normalize_newlines(native_res["stdout"])
            vm_norm = _normalize_newlines(vm_res["stdout"])
            stdout_match = native_norm.encode("utf-8") == vm_norm.encode("utf-8")
            exit_code_match = native_res["exit_code"] == vm_res["exit_code"]

            stdout_diff = ""
            if not stdout_match:
                diff_lines = difflib.unified_diff(
                    native_norm.splitlines(keepends=True),
                    vm_norm.splitlines(keepends=True),
                    fromfile="native(stdout)",
                    tofile="vm(stdout)",
                )
                stdout_diff = "".join(diff_lines)
                if len(stdout_diff.encode("utf-8")) > MAX_OUTPUT_BYTES:
                    stdout_diff, _ = _decode_bounded(stdout_diff.encode("utf-8"))

            # Fail closed on VM execution failure or missing stdlib: NEVER report ok=True!
            vm_diag = classify_vm_diagnostic(
                exit_code=vm_res["exit_code"],
                timed_out=vm_res["timed_out"],
                stdout=vm_res["stdout"],
                stderr=vm_res["stderr"],
                stdlib_dir=stdlib_dir,
            )
            native_stdlib_missing = is_stdlib_missing_output(
                native_res["stdout"], native_res["stderr"]
            )
            if vm_diag is not None:
                return {
                    "ok": False,
                    "parity": False,
                    "error": vm_diag,
                    "diagnostic": vm_diag,
                    "error_code": E_ORACLE_FAILURE,
                    "stdout_match": stdout_match,
                    "exit_code_match": exit_code_match,
                    "stdout_diff": stdout_diff,
                    "via_eskb": via_eskb,
                    "native": native_res,
                    "eskb_emit": eskb_emit_res,
                    "vm": vm_res,
                    "elapsed_ms": total_ms,
                    "comparison_receipt": build_backend_comparison_receipt(
                        repo_root=self.repo_root,
                        selected_binaries=selected_bins,
                        backends=["native", "vm"],
                        source=source,
                        compiler_version=compiler_ver,
                        status="error",
                        stdout_match=stdout_match,
                        exit_code_match=exit_code_match,
                        details={"via_eskb": via_eskb, "diagnostic": vm_diag},
                    ),
                }
            if native_stdlib_missing or native_res["exit_code"] != 0:
                nat_diag = "stdlib_not_found" if native_stdlib_missing else "native_execution_failed"
                return {
                    "ok": False,
                    "parity": False,
                    "error": nat_diag,
                    "diagnostic": nat_diag,
                    "error_code": E_ORACLE_FAILURE,
                    "stdout_match": stdout_match,
                    "exit_code_match": exit_code_match,
                    "stdout_diff": stdout_diff,
                    "via_eskb": via_eskb,
                    "native": native_res,
                    "eskb_emit": eskb_emit_res,
                    "vm": vm_res,
                    "elapsed_ms": total_ms,
                    "comparison_receipt": build_backend_comparison_receipt(
                        repo_root=self.repo_root,
                        selected_binaries=selected_bins,
                        backends=["native", "vm"],
                        source=source,
                        compiler_version=compiler_ver,
                        status="error",
                        stdout_match=stdout_match,
                        exit_code_match=exit_code_match,
                        details={"via_eskb": via_eskb, "diagnostic": nat_diag},
                    ),
                }

            parity = stdout_match and exit_code_match
            diagnostic = None if parity else "result_mismatch"

            return {
                "ok": True,
                "parity": parity,
                "diagnostic": diagnostic,
                "stdout_match": stdout_match,
                "exit_code_match": exit_code_match,
                "stdout_diff": stdout_diff,
                "via_eskb": via_eskb,
                "native": native_res,
                "eskb_emit": eskb_emit_res,
                "vm": vm_res,
                "elapsed_ms": total_ms,
                "comparison_receipt": build_backend_comparison_receipt(
                    repo_root=self.repo_root,
                    selected_binaries=selected_bins,
                    backends=["native", "vm"],
                    source=source,
                    compiler_version=compiler_ver,
                    status="equivalent" if parity else "diverged",
                    stdout_match=stdout_match,
                    exit_code_match=exit_code_match,
                    details={"via_eskb": via_eskb, "diagnostic": diagnostic},
                ),
            }

    def tool_eshkol_gpu_emit(self, args: Dict[str, Any]) -> Dict[str, Any]:
        source = args.get("source")
        if not isinstance(source, str) or not source.strip():
            return {
                "ok": False,
                "error": "invalid_argument",
                "message": "'source' must be a non-empty string.",
            }
        backend = args.get("backend")
        if backend not in GPU_BACKEND_FLAGS:
            return {
                "ok": False,
                "error": "invalid_argument",
                "message": (
                    f"Unsupported backend '{backend}'. "
                    f"Expected one of: {', '.join(GPU_BACKEND_FLAGS.keys())}."
                ),
            }
        sf64 = bool(args.get("sf64", False))
        output_path_arg = args.get("output_path")
        timeout_sec = _clamp_timeout(args.get("timeout_sec"))

        gpu_bin, searched = self.discovery.find_eshkol_gpu_emit()
        if gpu_bin is None:
            return _binary_not_found_error("eshkol-gpu-emit", searched)

        cli_flag, ext, is_binary = GPU_BACKEND_FLAGS[backend]

        with tempfile.TemporaryDirectory(prefix="eshkol_mcp_gpu_") as tmpdir:
            tmp = Path(tmpdir)
            src_path = tmp / "law.esk"
            src_path.write_text(source, encoding="utf-8")
            out_path = Path(output_path_arg).resolve() if output_path_arg else (tmp / f"kernel{ext}")
            if output_path_arg:
                out_path.parent.mkdir(parents=True, exist_ok=True)

            cmd: List[str] = [str(gpu_bin)]
            if sf64:
                cmd.append("--gpu-sf64")
            cmd.extend([cli_flag, str(out_path), str(src_path)])

            res = _run_subprocess(
                cmd,
                timeout_sec=timeout_sec,
                cwd=self.repo_root,
                env=self.discovery.runner_subprocess_env(),
            )
            ok = (not res["timed_out"]) and (res["exit_code"] == 0) and out_path.is_file()

            payload: Dict[str, Any] = {
                "ok": ok,
                "backend": backend,
                "sf64": sf64,
                "cli_flag": cli_flag,
                "error": (
                    "timeout"
                    if res["timed_out"]
                    else (None if ok else ("artifact_missing" if res["exit_code"] == 0 else "emit_failed"))
                ),
                **res,
            }
            if output_path_arg and out_path.is_file():
                payload["artifact_path"] = str(out_path)

            if out_path.is_file():
                raw = out_path.read_bytes()
                payload["artifact_bytes"] = len(raw)
                payload["artifact_sha256"] = hashlib.sha256(raw).hexdigest()
                if is_binary:
                    payload["spirv_word_count"] = len(raw) // 4
                    capped = raw[:MAX_OUTPUT_BYTES]
                    payload["spirv_base64"] = base64.b64encode(capped).decode("ascii")
                    payload["spirv_truncated"] = len(raw) > MAX_OUTPUT_BYTES
                else:
                    code_text, code_trunc = _decode_bounded(raw)
                    payload["code"] = code_text
                    payload["code_truncated"] = code_trunc

            return payload

    def tool_eshkol_stdlib_search(self, args: Dict[str, Any]) -> Dict[str, Any]:
        query = args.get("query")
        if not isinstance(query, str) or not query.strip():
            return {
                "ok": False,
                "error": "invalid_argument",
                "message": "'query' must be a non-empty string.",
            }
        kind = args.get("kind", "all")
        if kind not in ("all", "define", "define-syntax", "provide"):
            return {
                "ok": False,
                "error": "invalid_argument",
                "message": f"Unsupported kind '{kind}'. Expected all, define, define-syntax, or provide.",
            }
        use_regex = bool(args.get("regex", False))
        raw_limit = args.get("limit", 50)
        try:
            limit = max(1, min(MAX_SEARCH_LIMIT, int(raw_limit)))
        except (TypeError, ValueError):
            limit = 50

        pattern: Optional[re.Pattern[str]] = None
        if use_regex:
            try:
                pattern = re.compile(query, re.IGNORECASE)
            except re.error as exc:
                return {
                    "ok": False,
                    "error": "invalid_regex",
                    "message": f"Invalid regex pattern: {exc}",
                }
        query_lower = query.lower()

        stdlib_root = self.repo_root / "lib" / "core"
        if not stdlib_root.is_dir():
            return {
                "ok": False,
                "error": "stdlib_not_found",
                "message": f"Standard library directory not found: {stdlib_root}",
            }

        matches: List[Dict[str, Any]] = []
        total_matches = 0
        files_scanned = 0

        for esk_file in sorted(stdlib_root.rglob("*.esk")):
            files_scanned += 1
            rel_path = esk_file.relative_to(self.repo_root).as_posix()
            for entry in _extract_esk_symbols(esk_file, rel_path):
                if kind != "all" and entry["kind"] != kind:
                    continue
                sym = entry["symbol"]
                matched = bool(pattern.search(sym)) if pattern is not None else (query_lower in sym.lower())
                if matched:
                    total_matches += 1
                    if len(matches) < limit:
                        matches.append(entry)

        return {
            "ok": True,
            "query": query,
            "kind": kind,
            "regex": use_regex,
            "files_scanned": files_scanned,
            "total_matches": total_matches,
            "truncated": total_matches > len(matches),
            "matches": matches,
        }

    def tool_eshkol_toolchain_info(self, _args: Dict[str, Any]) -> Dict[str, Any]:
        tc = self.discovery.describe_toolchain()
        exes = tc["executables"]
        stdlib_meta = tc["stdlib"]
        sdk_meta = tc["sdk"]
        readiness = self.discovery.probe_readiness(timeout_sec=2.0, toolchain=tc)

        run_bin = Path(exes["eshkol-run"]["path"]) if exes["eshkol-run"]["path"] else None
        vm_bin = Path(exes["eshkol-vm-standalone"]["path"]) if exes["eshkol-vm-standalone"]["path"] else None
        gpu_bin = Path(exes["eshkol-gpu-emit"]["path"]) if exes["eshkol-gpu-emit"]["path"] else None
        repl_bin = Path(exes["eshkol-repl"]["path"]) if exes["eshkol-repl"]["path"] else None
        icc_bin, _ = self.discovery.find_icc()
        tsotchke_bin, _ = self.discovery.find_tsotchke()
        certcheck_script = self.repo_root / "tools" / "certcheck" / "eshkol_certcheck.py"

        stdlib_root = (
            Path(stdlib_meta["core_dir"])
            if stdlib_meta.get("core_dir")
            else (self.repo_root / "lib" / "core")
        )
        stdlib_count = int(stdlib_meta.get("file_count", 0))

        version_text: Optional[str] = exes["eshkol-run"].get("version")
        features: Dict[str, str] = {}
        if run_bin is not None:
            feat_res = _run_subprocess(
                [str(run_bin), "--features"],
                timeout_sec=5.0,
                cwd=self.repo_root,
                env=self.discovery.runner_subprocess_env(),
            )
            if not feat_res["timed_out"] and feat_res["exit_code"] == 0:
                for line in feat_res["stdout"].splitlines():
                    if "=" in line:
                        k, v = line.split("=", 1)
                        features[k.strip()] = v.strip()

        available_backends: List[str] = []
        if run_bin is not None:
            available_backends.extend(["native-jit", "native-aot", "llvm-ir", "eskb-emit"])
        if vm_bin is not None:
            available_backends.append("vm")
        if run_bin is not None and vm_bin is not None:
            available_backends.append("vm-parity")
        if repl_bin is not None:
            available_backends.append("repl")
        if gpu_bin is not None:
            available_backends.extend([f"gpu:{name}" for name in GPU_BACKEND_FLAGS])

        return {
            "ok": True,
            "server": {"name": SERVER_NAME, "version": SERVER_VERSION},
            "repo_root": str(self.repo_root),
            "stdlib_dir": str(stdlib_root),
            "stdlib_file_count": stdlib_count,
            "stdlib": stdlib_meta,
            "sdk": sdk_meta,
            "executables": exes,
            "mixed_build": tc["mixed_build"],
            "mixed_build_details": tc["mixed_build_details"],
            "readiness": readiness,
            "binaries": {
                "eshkol_run": str(run_bin) if run_bin is not None else None,
                "eshkol_vm_standalone": str(vm_bin) if vm_bin is not None else None,
                "eshkol_gpu_emit": str(gpu_bin) if gpu_bin is not None else None,
                "eshkol_repl": str(repl_bin) if repl_bin is not None else None,
                "icc": str(icc_bin) if icc_bin is not None else None,
                "tsotchke_presence": str(tsotchke_bin) if tsotchke_bin is not None else None,
            },
            "bridges": {
                "icc": icc_bin is not None,
                "tsotchke_presence": tsotchke_bin is not None,
                "certcheck": certcheck_script.is_file(),
            },
            "eshkol_run_version": version_text,
            "eshkol_run_features": features,
            "available_backends": available_backends,
        }

    def tool_eshkol_repl_session(self, args: Dict[str, Any]) -> Dict[str, Any]:
        action = args.get("action", "eval")
        if action not in ("eval", "reset", "close", "list"):
            return {
                "ok": False,
                "error": "invalid_argument",
                "message": f"Unsupported action '{action}'. Expected eval, reset, close, or list.",
            }
        if action == "list":
            return self.repl_sessions.list_sessions()

        session_id = args.get("session_id", "default")
        if not isinstance(session_id, str) or not session_id.strip() or len(session_id) > 64:
            return {
                "ok": False,
                "error": "invalid_argument",
                "message": "'session_id' must be a non-empty string up to 64 characters.",
            }
        session_id = session_id.strip()

        if action == "close":
            return self.repl_sessions.close_session(session_id)
        if action == "reset":
            return self.repl_sessions.reset_session(session_id)

        source = args.get("source")
        if not isinstance(source, str) or not source.strip():
            return {
                "ok": False,
                "error": "invalid_argument",
                "message": "'source' must be a non-empty string when action='eval'.",
            }
        timeout_sec = _clamp_timeout(args.get("timeout_sec"))
        return self.repl_sessions.eval_in_session(session_id, source, timeout_sec)

    def tool_eshkol_ad_gradcheck(self, args: Dict[str, Any]) -> Dict[str, Any]:
        source = args.get("source")
        if not isinstance(source, str) or not source.strip():
            return {
                "ok": False,
                "error": "invalid_argument",
                "message": "'source' must be a non-empty string.",
            }
        fn_name = args.get("fn_name")
        if not isinstance(fn_name, str) or not _RE_SAFE_ESHKOL_IDENT.match(fn_name):
            return {
                "ok": False,
                "error": "invalid_argument",
                "message": "'fn_name' must be a valid Eshkol identifier without whitespace or delimiters.",
            }
        points = args.get("points")
        if not isinstance(points, list) or not points or len(points) > MAX_GRADCHECK_POINTS:
            return {
                "ok": False,
                "error": "invalid_argument",
                "message": f"'points' must be a non-empty list of 1..{MAX_GRADCHECK_POINTS} numbers or number vectors.",
            }
        try:
            eps = float(args.get("eps", 1e-6))
            tol = float(args.get("tol", 1e-5))
        except (TypeError, ValueError):
            return {
                "ok": False,
                "error": "invalid_argument",
                "message": "'eps' and 'tol' must be finite numbers.",
            }
        if not (math.isfinite(eps) and eps > 0.0) or not (math.isfinite(tol) and tol >= 0.0):
            return {
                "ok": False,
                "error": "invalid_argument",
                "message": "'eps' must be finite > 0 and 'tol' must be finite >= 0.",
            }
        timeout_sec = _clamp_timeout(args.get("timeout_sec"))

        normalized_points: List[Tuple[bool, Any]] = []
        expected_keys: List[Tuple[int, int]] = []
        for idx, pt in enumerate(points):
            if isinstance(pt, (int, float)) and not isinstance(pt, bool):
                val = float(pt)
                if not math.isfinite(val):
                    return {
                        "ok": False,
                        "error": "invalid_argument",
                        "message": f"Point at index {idx} is not finite.",
                    }
                normalized_points.append((False, val))
                expected_keys.append((idx, 0))
            elif isinstance(pt, list) and pt:
                vec: List[float] = []
                for d_idx, elem in enumerate(pt):
                    if not isinstance(elem, (int, float)) or isinstance(elem, bool):
                        return {
                            "ok": False,
                            "error": "invalid_argument",
                            "message": f"Vector element [{idx}][{d_idx}] must be a number.",
                        }
                    fval = float(elem)
                    if not math.isfinite(fval):
                        return {
                            "ok": False,
                            "error": "invalid_argument",
                            "message": f"Vector element [{idx}][{d_idx}] is not finite.",
                        }
                    vec.append(fval)
                    expected_keys.append((idx, d_idx))
                normalized_points.append((True, vec))
            else:
                return {
                    "ok": False,
                    "error": "invalid_argument",
                    "message": f"Point at index {idx} must be a float or non-empty list of floats.",
                }

        run_bin, searched = self.discovery.find_eshkol_run()
        if run_bin is None:
            return _binary_not_found_error("eshkol-run", searched)

        harness_lines: List[str] = [source.rstrip(), ""]
        eps_lit = repr(eps)
        for pidx, (is_vec, pt_val) in enumerate(normalized_points):
            if not is_vec:
                x_lit = repr(pt_val)
                harness_lines.append(
                    f"(let ((__ad (derivative {fn_name} {x_lit})) "
                    f"(__fd (/ (- ({fn_name} (+ {x_lit} {eps_lit})) "
                    f"({fn_name} (- {x_lit} {eps_lit}))) (* 2.0 {eps_lit})))) "
                    f'(display "__GRADCHECK__ ") (display {pidx}) (display " 0 ") '
                    f'(display __ad) (display " ") (display __fd) (newline))'
                )
            else:
                vec_lits = [repr(v) for v in pt_val]
                vec_expr = "#(" + " ".join(vec_lits) + ")"
                harness_lines.append(f"(let ((__g (gradient {fn_name} {vec_expr})))")
                for didx, v in enumerate(pt_val):
                    plus_lits = list(vec_lits)
                    minus_lits = list(vec_lits)
                    plus_lits[didx] = repr(v + eps)
                    minus_lits[didx] = repr(v - eps)
                    plus_expr = "#(" + " ".join(plus_lits) + ")"
                    minus_expr = "#(" + " ".join(minus_lits) + ")"
                    harness_lines.append(
                        f"  (let ((__ad (vref __g {didx})) "
                        f"(__fd (/ (- ({fn_name} {plus_expr}) ({fn_name} {minus_expr})) (* 2.0 {eps_lit})))) "
                        f'(display "__GRADCHECK__ ") (display {pidx}) (display " {didx} ") '
                        f'(display __ad) (display " ") (display __fd) (newline))'
                    )
                harness_lines.append(")")

        harness_src = "\n".join(harness_lines) + "\n"

        with tempfile.TemporaryDirectory(prefix="eshkol_mcp_gradcheck_") as tmpdir:
            src_path = Path(tmpdir) / "gradcheck.esk"
            src_path.write_text(harness_src, encoding="utf-8")
            res = _run_subprocess(
                [str(run_bin), "-r", str(src_path)],
                timeout_sec=timeout_sec,
                cwd=self.repo_root,
                env=self.env,
            )

        if res["timed_out"] or res["exit_code"] != 0:
            return {
                "ok": False,
                "passed": False,
                "fn_name": fn_name,
                "error": "timeout" if res["timed_out"] else "execution_failed",
                **res,
            }

        parsed: Dict[Tuple[int, int], Tuple[float, float]] = {}
        for line in res["stdout"].splitlines():
            stripped = line.strip()
            if not stripped.startswith("__GRADCHECK__ "):
                continue
            parts = stripped.split()
            if len(parts) != 5:
                continue
            try:
                pidx = int(parts[1])
                didx = int(parts[2])
                ad_val = float(parts[3])
                fd_val = float(parts[4])
            except ValueError:
                continue
            if not (math.isfinite(ad_val) and math.isfinite(fd_val)):
                return {
                    "ok": False,
                    "passed": False,
                    "fn_name": fn_name,
                    "error": "non_finite_gradient",
                    "message": f"Non-finite gradient value at point {pidx}, dim {didx}.",
                    **res,
                }
            parsed[(pidx, didx)] = (ad_val, fd_val)

        missing = [k for k in expected_keys if k not in parsed]
        if missing:
            return {
                "ok": False,
                "passed": False,
                "fn_name": fn_name,
                "error": "parse_failed",
                "message": f"Missing gradcheck output for entries: {missing[:8]}",
                **res,
            }

        max_abs_err = 0.0
        max_rel_err = 0.0
        all_passed = True
        breakdown: List[Dict[str, Any]] = []

        for pidx, (is_vec, pt_val) in enumerate(normalized_points):
            if not is_vec:
                ad_val, fd_val = parsed[(pidx, 0)]
                abs_err = abs(ad_val - fd_val)
                denom = max(1e-12, abs(ad_val), abs(fd_val))
                rel_err = abs_err / denom
                pt_ok = math.isclose(ad_val, fd_val, rel_tol=tol, abs_tol=tol)
                max_abs_err = max(max_abs_err, abs_err)
                max_rel_err = max(max_rel_err, rel_err)
                all_passed = all_passed and pt_ok
                breakdown.append({
                    "point_index": pidx,
                    "point": pt_val,
                    "ad": ad_val,
                    "fd": fd_val,
                    "abs_err": abs_err,
                    "rel_err": rel_err,
                    "passed": pt_ok,
                })
            else:
                ad_vec: List[float] = []
                fd_vec: List[float] = []
                abs_errs: List[float] = []
                rel_errs: List[float] = []
                pt_ok = True
                for didx in range(len(pt_val)):
                    ad_val, fd_val = parsed[(pidx, didx)]
                    abs_err = abs(ad_val - fd_val)
                    denom = max(1e-12, abs(ad_val), abs(fd_val))
                    rel_err = abs_err / denom
                    comp_ok = math.isclose(ad_val, fd_val, rel_tol=tol, abs_tol=tol)
                    ad_vec.append(ad_val)
                    fd_vec.append(fd_val)
                    abs_errs.append(abs_err)
                    rel_errs.append(rel_err)
                    max_abs_err = max(max_abs_err, abs_err)
                    max_rel_err = max(max_rel_err, rel_err)
                    pt_ok = pt_ok and comp_ok
                all_passed = all_passed and pt_ok
                breakdown.append({
                    "point_index": pidx,
                    "point": pt_val,
                    "ad": ad_vec,
                    "fd": fd_vec,
                    "abs_err": max(abs_errs),
                    "rel_err": max(rel_errs),
                    "component_abs_errs": abs_errs,
                    "component_rel_errs": rel_errs,
                    "passed": pt_ok,
                })

        return {
            "ok": True,
            "passed": all_passed,
            "fn_name": fn_name,
            "eps": eps,
            "tol": tol,
            "max_abs_err": max_abs_err,
            "max_rel_err": max_rel_err,
            "points": breakdown,
            "elapsed_ms": res["elapsed_ms"],
            "stdout": res["stdout"],
            "stderr": res["stderr"],
        }

    def tool_eshkol_proof_check(self, args: Dict[str, Any]) -> Dict[str, Any]:
        mode = args.get("mode")
        if mode not in ("types_strict", "certcheck"):
            return {
                "ok": False,
                "verified": False,
                "error": "invalid_argument",
                "message": f"Unsupported mode '{mode}'. Expected 'types_strict' or 'certcheck'.",
            }
        timeout_sec = _clamp_timeout(args.get("timeout_sec"))

        if mode == "types_strict":
            source = args.get("source")
            if not isinstance(source, str) or not source.strip():
                return {
                    "ok": False,
                    "verified": False,
                    "error": "invalid_argument",
                    "message": "'source' must be a non-empty string when mode='types_strict'.",
                }
            no_stdlib = bool(args.get("no_stdlib", False))
            run_bin, searched = self.discovery.find_eshkol_run()
            if run_bin is None:
                err = _binary_not_found_error("eshkol-run", searched)
                err["verified"] = False
                return err

            with tempfile.TemporaryDirectory(prefix="eshkol_mcp_proof_") as tmpdir:
                tmp = Path(tmpdir)
                src_path = tmp / "proof_check.esk"
                out_bin = tmp / "proof_check_bin"
                src_path.write_text(source, encoding="utf-8")
                cmd = [str(run_bin), "--types=strict"]
                if no_stdlib:
                    cmd.append("-n")
                cmd.extend(["-o", str(out_bin), str(src_path)])
                res = _run_subprocess(
                cmd,
                timeout_sec=timeout_sec,
                cwd=self.repo_root,
                env=self.discovery.runner_subprocess_env(),
            )

            if res["timed_out"]:
                return {
                    "ok": False,
                    "verified": False,
                    "mode": mode,
                    "error": "timeout",
                    "diagnostics": [],
                    **res,
                }
            verified = res["exit_code"] == 0
            diagnostics = [
                line.strip()
                for line in (res["stderr"] + "\n" + res["stdout"]).splitlines()
                if line.strip()
            ]
            return {
                "ok": True,
                "verified": verified,
                "mode": mode,
                "diagnostics": diagnostics,
                **res,
            }

        # mode == "certcheck"
        cert_path_raw = args.get("cert_path")
        if not isinstance(cert_path_raw, str) or not cert_path_raw.strip():
            return {
                "ok": False,
                "verified": False,
                "error": "invalid_argument",
                "message": "'cert_path' must be a non-empty path when mode='certcheck'.",
            }
        strict_certs = bool(args.get("strict_certs", False))
        certcheck_script = self.repo_root / "tools" / "certcheck" / "eshkol_certcheck.py"
        if not certcheck_script.is_file():
            return {
                "ok": False,
                "verified": False,
                "mode": mode,
                "error": "tool_not_found",
                "message": f"Certificate checker not found at {certcheck_script}.",
            }
        cert_p = Path(cert_path_raw).expanduser()
        if not cert_p.is_absolute():
            cert_p = (self.repo_root / cert_p).resolve()
        else:
            cert_p = cert_p.resolve()
        if not cert_p.exists():
            return {
                "ok": False,
                "verified": False,
                "mode": mode,
                "error": "file_not_found",
                "message": f"Certificate path does not exist: {cert_p}",
            }

        cmd = [sys.executable, str(certcheck_script)]
        if strict_certs:
            cmd.append("--strict")
        if cert_p.is_dir():
            cmd.extend(["--dir", str(cert_p)])
        else:
            cmd.append(str(cert_p))

        res = _run_subprocess(cmd, timeout_sec=timeout_sec, cwd=self.repo_root, env=self.env)
        if res["timed_out"]:
            return {
                "ok": False,
                "verified": False,
                "mode": mode,
                "cert_path": str(cert_p),
                "strict_certs": strict_certs,
                "error": "timeout",
                "claims": [],
                "diagnostics": [],
                **res,
            }

        claims: List[Dict[str, str]] = []
        diagnostics: List[str] = []
        for raw_line in res["stdout"].splitlines():
            stripped = raw_line.strip()
            if not stripped:
                continue
            diagnostics.append(stripped)
            for verdict in ("ACCEPTED", "CONDITIONAL", "REJECTED"):
                if stripped.startswith(verdict + " "):
                    claims.append({"verdict": verdict, "detail": stripped[len(verdict):].strip()})
                    break
        for raw_line in res["stderr"].splitlines():
            stripped = raw_line.strip()
            if stripped:
                diagnostics.append(stripped)

        verified = (res["exit_code"] == 0) and ("RESULT: ALL ACCEPTED" in res["stdout"])
        return {
            "ok": True,
            "verified": verified,
            "mode": mode,
            "cert_path": str(cert_p),
            "strict_certs": strict_certs,
            "claims": claims,
            "diagnostics": diagnostics,
            **res,
        }

    def _allowed_render_roots(self) -> List[Path]:
        roots = [self.repo_root.resolve(), Path(tempfile.gettempdir()).resolve()]
        extra = self.env.get("ESHKOL_RENDER_DIR")
        if extra:
            roots.append(Path(extra).expanduser().resolve())
        return roots

    def _is_within_allowed_render_dir(self, target: Path) -> bool:
        resolved = target.resolve()
        for root in self._allowed_render_roots():
            try:
                resolved.relative_to(root)
                return True
            except ValueError:
                continue
        return False

    def tool_eshkol_render_visual(self, args: Dict[str, Any]) -> Dict[str, Any]:
        source = args.get("source")
        if not isinstance(source, str) or not source.strip():
            return {
                "ok": False,
                "error": "invalid_argument",
                "message": "'source' must be a non-empty string.",
            }
        expected_fmt = args.get("format", "auto")
        if expected_fmt not in ("auto", "svg", "ppm"):
            return {
                "ok": False,
                "error": "invalid_argument",
                "message": f"Unsupported format '{expected_fmt}'. Expected auto, svg, or ppm.",
            }
        no_stdlib = bool(args.get("no_stdlib", False))
        timeout_sec = _clamp_timeout(args.get("timeout_sec"))
        output_path_arg = args.get("output_path")

        dest_path: Optional[Path] = None
        if output_path_arg is not None:
            if not isinstance(output_path_arg, str) or not output_path_arg.strip():
                return {
                    "ok": False,
                    "error": "invalid_argument",
                    "message": "'output_path' must be a non-empty string if provided.",
                }
            candidate = Path(output_path_arg).expanduser()
            if not candidate.is_absolute():
                candidate = (self.repo_root / candidate).resolve()
            else:
                candidate = candidate.resolve()
            if not self._is_within_allowed_render_dir(candidate):
                return {
                    "ok": False,
                    "error": "invalid_output_path",
                    "message": (
                        f"output_path '{candidate}' is outside allowed render directories "
                        "(repo root, system temp dir, or ESHKOL_RENDER_DIR)."
                    ),
                }
            dest_path = candidate

        run_bin, searched = self.discovery.find_eshkol_run()
        if run_bin is None:
            return _binary_not_found_error("eshkol-run", searched)

        with tempfile.TemporaryDirectory(prefix="eshkol_mcp_render_") as tmpdir:
            src_path = Path(tmpdir) / "render.esk"
            src_path.write_text(source, encoding="utf-8")
            cmd = [str(run_bin)]
            if no_stdlib:
                cmd.append("-n")
            cmd.extend(["-r", str(src_path)])
            raw_res = _run_subprocess_raw(cmd, timeout_sec=timeout_sec, cwd=self.repo_root, env=self.env)

        stderr_text, stderr_trunc = _decode_bounded(raw_res["stderr_bytes"])
        if raw_res["timed_out"] or raw_res["exit_code"] != 0:
            return {
                "ok": False,
                "error": "timeout" if raw_res["timed_out"] else "execution_failed",
                "exit_code": raw_res["exit_code"],
                "timed_out": raw_res["timed_out"],
                "stderr": stderr_text,
                "stderr_truncated": stderr_trunc,
                "elapsed_ms": raw_res["elapsed_ms"],
            }

        raw_out = raw_res["stdout_bytes"]
        if not raw_out or not raw_out.strip():
            return {
                "ok": False,
                "error": "empty_output",
                "message": "Program produced empty visual output.",
                "elapsed_ms": raw_res["elapsed_ms"],
                "stderr": stderr_text,
            }

        detected_fmt: Optional[str] = None
        trimmed_bytes = raw_out.lstrip()
        if len(trimmed_bytes) >= 3 and trimmed_bytes[:2] in (b"P3", b"P6") and trimmed_bytes[2:3] in (b" ", b"\t", b"\r", b"\n"):
            detected_fmt = "ppm"
        else:
            try:
                text_out = trimmed_bytes.decode("utf-8")
            except UnicodeDecodeError:
                text_out = ""
            if text_out and (text_out.startswith("<svg") or (text_out.startswith("<?xml") and "<svg" in text_out)) and "</svg>" in text_out:
                detected_fmt = "svg"

        if detected_fmt is None:
            return {
                "ok": False,
                "error": "invalid_visual_format",
                "message": "Output did not contain a valid SVG (<svg...</svg>) or PPM (P3/P6) header.",
                "elapsed_ms": raw_res["elapsed_ms"],
                "stderr": stderr_text,
            }
        if expected_fmt != "auto" and detected_fmt != expected_fmt:
            return {
                "ok": False,
                "error": "invalid_visual_format",
                "message": f"Expected '{expected_fmt}' visual output, but detected '{detected_fmt}'.",
                "detected_format": detected_fmt,
                "elapsed_ms": raw_res["elapsed_ms"],
            }

        if dest_path is None:
            render_dir = Path(tempfile.gettempdir()).resolve() / "eshkol_mcp_renders"
            render_dir.mkdir(parents=True, exist_ok=True)
            ext = "svg" if detected_fmt == "svg" else "ppm"
            dest_path = render_dir / f"render_{secrets.token_hex(6)}.{ext}"
        else:
            dest_path.parent.mkdir(parents=True, exist_ok=True)

        dest_path.write_bytes(raw_out)
        return {
            "ok": True,
            "format": detected_fmt,
            "output_path": str(dest_path),
            "bytes": len(raw_out),
            "sha256": hashlib.sha256(raw_out).hexdigest(),
            "elapsed_ms": raw_res["elapsed_ms"],
            "stderr": stderr_text,
        }

    def tool_eshkol_ir_inspect(self, args: Dict[str, Any]) -> Dict[str, Any]:
        stage = args.get("stage")
        if stage not in ("llvm_ir", "eskb_info", "features"):
            return {
                "ok": False,
                "error": "invalid_argument",
                "message": f"Unsupported stage '{stage}'. Expected llvm_ir, eskb_info, or features.",
            }
        timeout_sec = _clamp_timeout(args.get("timeout_sec"))
        run_bin, searched = self.discovery.find_eshkol_run()
        if run_bin is None:
            return _binary_not_found_error("eshkol-run", searched)

        if stage == "features":
            res = _run_subprocess(
                [str(run_bin), "--features"],
                timeout_sec=timeout_sec,
                cwd=self.repo_root,
                env=self.env,
            )
            ok = (not res["timed_out"]) and (res["exit_code"] == 0)
            features: Dict[str, str] = {}
            if ok:
                for line in res["stdout"].splitlines():
                    if "=" in line:
                        k, v = line.split("=", 1)
                        features[k.strip()] = v.strip()
            return {
                "ok": ok,
                "stage": stage,
                "features": features,
                "error": "timeout" if res["timed_out"] else (None if ok else "inspect_failed"),
                **res,
            }

        source = args.get("source")
        if not isinstance(source, str) or not source.strip():
            return {
                "ok": False,
                "error": "invalid_argument",
                "message": f"'source' must be a non-empty string when stage='{stage}'.",
            }
        no_stdlib = bool(args.get("no_stdlib", False))
        opt_level = args.get("opt_level")

        flags: List[str] = []
        if no_stdlib:
            flags.append("-n")
        if opt_level is not None:
            try:
                lvl = int(opt_level)
            except (TypeError, ValueError):
                return {
                    "ok": False,
                    "error": "invalid_argument",
                    "message": "'opt_level' must be an integer 0..3.",
                }
            if lvl < 0 or lvl > 3:
                return {
                    "ok": False,
                    "error": "invalid_argument",
                    "message": "'opt_level' must be between 0 and 3.",
                }
            flags.extend(["-O", str(lvl)])

        with tempfile.TemporaryDirectory(prefix="eshkol_mcp_ir_") as tmpdir:
            tmp = Path(tmpdir)
            src_path = tmp / "inspect.esk"
            src_path.write_text(source, encoding="utf-8")

            if stage == "llvm_ir":
                prefix = tmp / "inspect_ir"
                cmd = [str(run_bin), *flags, "-i", "-o", str(prefix), str(src_path)]
                res = _run_subprocess(
                cmd,
                timeout_sec=timeout_sec,
                cwd=self.repo_root,
                env=self.discovery.runner_subprocess_env(),
            )
                ir_path = Path(f"{prefix}.ll")
                ok = (not res["timed_out"]) and (res["exit_code"] == 0) and ir_path.is_file()
                payload: Dict[str, Any] = {
                    "ok": ok,
                    "stage": stage,
                    "error": (
                        "timeout"
                        if res["timed_out"]
                        else (None if ok else ("artifact_missing" if res["exit_code"] == 0 else "inspect_failed"))
                    ),
                    **res,
                }
                if ir_path.is_file():
                    raw = ir_path.read_bytes()
                    ir_text, ir_trunc = _decode_bounded(raw)
                    full_text = raw.decode("utf-8", errors="replace")
                    payload["ir"] = ir_text
                    payload["ir_truncated"] = ir_trunc
                    payload["ir_bytes"] = len(raw)
                    payload["ir_lines"] = len(full_text.splitlines())
                    payload["ir_sha256"] = hashlib.sha256(raw).hexdigest()
                    payload["defined_functions"] = _RE_LLVM_DEFINE_FN.findall(full_text)[:100]
                return payload

            # stage == "eskb_info"
            eskb_path = tmp / "inspect.eskb"
            cmd = [
                str(run_bin),
                "--profile",
                "hosted-vm",
                "--emit-eskb",
                str(eskb_path),
                *flags,
                str(src_path),
            ]
            res = _run_subprocess(
                cmd,
                timeout_sec=timeout_sec,
                cwd=self.repo_root,
                env=self.discovery.runner_subprocess_env(),
            )
            ok = (not res["timed_out"]) and (res["exit_code"] == 0) and eskb_path.is_file()
            payload = {
                "ok": ok,
                "stage": stage,
                "error": (
                    "timeout"
                    if res["timed_out"]
                    else (None if ok else ("artifact_missing" if res["exit_code"] == 0 else "inspect_failed"))
                ),
                **res,
            }
            if eskb_path.is_file():
                raw = eskb_path.read_bytes()
                head = raw[:8]
                payload["bytes"] = len(raw)
                payload["magic_hex"] = head.hex()
                payload["magic_ascii"] = "".join(chr(b) if 32 <= b <= 126 else "." for b in head)
                payload["sha256"] = hashlib.sha256(raw).hexdigest()
            return payload

    def tool_eshkol_benchmark(self, args: Dict[str, Any]) -> Dict[str, Any]:
        source = args.get("source")
        if not isinstance(source, str) or not source.strip():
            return {
                "ok": False,
                "error": "invalid_argument",
                "message": "'source' must be a non-empty string.",
            }
        raw_engines = args.get("engines", ["jit", "aot_o2"])
        valid_engines = ("jit", "aot_o0", "aot_o2", "vm")
        if not isinstance(raw_engines, list) or not raw_engines:
            return {
                "ok": False,
                "error": "invalid_argument",
                "message": "'engines' must be a non-empty list of engine names.",
            }
        engines: List[str] = []
        for eng in raw_engines:
            if eng not in valid_engines:
                return {
                    "ok": False,
                    "error": "invalid_argument",
                    "message": f"Unsupported engine '{eng}'. Expected one of: {', '.join(valid_engines)}.",
                }
            if eng not in engines:
                engines.append(eng)

        raw_iters = args.get("iterations", 3)
        try:
            iterations = int(raw_iters)
        except (TypeError, ValueError):
            return {
                "ok": False,
                "error": "invalid_argument",
                "message": f"'iterations' must be an integer 1..{MAX_BENCHMARK_ITERATIONS}.",
            }
        if iterations < 1 or iterations > MAX_BENCHMARK_ITERATIONS:
            return {
                "ok": False,
                "error": "invalid_argument",
                "message": f"'iterations' must be between 1 and {MAX_BENCHMARK_ITERATIONS}.",
            }
        no_stdlib = bool(args.get("no_stdlib", False))
        timeout_sec = _clamp_timeout(args.get("timeout_sec"))

        run_bin: Optional[Path] = None
        vm_bin: Optional[Path] = None
        if any(e in ("jit", "aot_o0", "aot_o2") for e in engines):
            run_bin, searched = self.discovery.find_eshkol_run()
            if run_bin is None:
                return _binary_not_found_error("eshkol-run", searched)
        if "vm" in engines:
            vm_bin, searched = self.discovery.find_eshkol_vm()
            if vm_bin is None:
                return _binary_not_found_error("eshkol-vm-standalone", searched)

        total_start = time.monotonic()
        results: Dict[str, Any] = {}
        observed_stdouts: List[str] = []
        all_ok = True

        with tempfile.TemporaryDirectory(prefix="eshkol_mcp_bench_") as tmpdir:
            tmp = Path(tmpdir)
            src_path = tmp / "bench.esk"
            src_path.write_text(source, encoding="utf-8")
            flags = ["-n"] if no_stdlib else []

            runner_env = self.discovery.runner_subprocess_env()
            vm_env = self.discovery.vm_subprocess_env()
            for eng in engines:
                compile_ms = 0.0
                if eng == "jit":
                    assert run_bin is not None
                    exec_cmd = [str(run_bin), *flags, "-r", str(src_path)]
                    exec_env = runner_env
                elif eng in ("aot_o0", "aot_o2"):
                    assert run_bin is not None
                    opt_lvl = "0" if eng == "aot_o0" else "2"
                    out_bin = tmp / f"bench_{eng}"
                    comp_res = _run_subprocess(
                        [str(run_bin), *flags, "-O", opt_lvl, "-o", str(out_bin), str(src_path)],
                        timeout_sec=timeout_sec,
                        cwd=self.repo_root,
                        env=runner_env,
                    )
                    compile_ms = comp_res["elapsed_ms"]
                    if comp_res["timed_out"] or comp_res["exit_code"] != 0 or not out_bin.is_file():
                        all_ok = False
                        results[eng] = {
                            "ok": False,
                            "error": "timeout" if comp_res["timed_out"] else "compile_failed",
                            "compile_ms": compile_ms,
                            "stderr": comp_res["stderr"],
                            "exit_code": comp_res["exit_code"],
                        }
                        continue
                    exec_cmd = [str(out_bin)]
                    exec_env = runner_env
                else:  # vm
                    assert vm_bin is not None
                    exec_cmd = [str(vm_bin), str(src_path)]
                    exec_env = vm_env

                run_times: List[float] = []
                rss_samples: List[float] = []
                exit_codes: List[Optional[int]] = []
                eng_stdouts: List[str] = []
                eng_ok = True
                last_stderr = ""
                timed_out = False

                for _ in range(iterations):
                    r = _run_subprocess_raw(
                        exec_cmd,
                        timeout_sec=timeout_sec,
                        cwd=self.repo_root,
                        env=exec_env,
                        measure_rss=True,
                    )
                    run_times.append(r["elapsed_ms"])
                    exit_codes.append(r["exit_code"])
                    if r["max_rss_kb"] is not None:
                        rss_samples.append(r["max_rss_kb"])
                    out_txt, _ = _decode_bounded(r["stdout_bytes"])
                    err_txt, _ = _decode_bounded(r["stderr_bytes"])
                    if err_txt:
                        last_stderr = err_txt
                    if r["timed_out"] or r["exit_code"] != 0:
                        eng_ok = False
                        if r["timed_out"]:
                            timed_out = True
                        break
                    eng_stdouts.append(_normalize_newlines(out_txt))

                if not eng_ok:
                    all_ok = False
                elif eng_stdouts:
                    observed_stdouts.extend(eng_stdouts)

                results[eng] = {
                    "ok": eng_ok,
                    "error": "timeout" if timed_out else (None if eng_ok else "execution_failed"),
                    "compile_ms": compile_ms,
                    "iterations_completed": len(run_times),
                    "run_ms_min": round(min(run_times), 2) if run_times else None,
                    "run_ms_median": round(statistics.median(run_times), 2) if run_times else None,
                    "run_ms_max": round(max(run_times), 2) if run_times else None,
                    "max_rss_kb": max(rss_samples) if rss_samples else None,
                    "exit_codes": exit_codes,
                    "stderr": last_stderr,
                }

        stdout_consistent = len(set(observed_stdouts)) <= 1 if observed_stdouts else False
        return {
            "ok": all_ok,
            "iterations": iterations,
            "engines": results,
            "stdout_consistent": stdout_consistent,
            "elapsed_ms": round((time.monotonic() - total_start) * 1000.0, 2),
        }

    def tool_eshkol_icc_bridge(self, args: Dict[str, Any]) -> Dict[str, Any]:
        action = args.get("action")
        allowed_actions = (
            "selective_test_route",
            "research_methods",
            "bus_status",
            "bus_send",
            "action_admission",
            "nogood_memory",
            "engine_diff",
            "compiler_audit",
            "receipt_validate",
            "numeric_diff",
            "invariants",
            "completion_oracle",
            "readiness_diff",
        )
        if action not in allowed_actions:
            return {
                "ok": False,
                "error": "invalid_argument",
                "message": f"Unsupported ICC action '{action}'. Expected one of {', '.join(allowed_actions)}.",
            }
        timeout_sec = _clamp_timeout(args.get("timeout_sec"))

        if action == "research_methods":
            methods_dir = self.repo_root / ".icc" / "research-engine" / "methods"
            methods: List[Dict[str, Any]] = []
            if methods_dir.is_dir():
                for mf in sorted(methods_dir.glob("*.json")):
                    entry: Dict[str, Any] = {
                        "file": mf.name,
                        "path": str(mf.relative_to(self.repo_root).as_posix()),
                    }
                    try:
                        data = json.loads(mf.read_text(encoding="utf-8"))
                        if isinstance(data, dict):
                            for key in ("id", "name", "title", "status", "summary"):
                                if key in data and isinstance(data[key], str):
                                    entry[key] = data[key]
                    except (OSError, ValueError):
                        entry["parse_error"] = True
                    methods.append(entry)
            return {
                "ok": True,
                "action": action,
                "methods_dir": str(methods_dir),
                "count": len(methods),
                "methods": methods,
            }

        icc_bin, searched = self.discovery.find_icc()
        if icc_bin is None:
            return _binary_not_found_error("icc", searched)

        icc_repo = str(args.get("icc_repo") or self.env.get("ESHKOL_ICC_REPO") or "eshkol")
        cmd: List[str]
        if action == "selective_test_route":
            changed_paths = args.get("changed_paths")
            if (
                not isinstance(changed_paths, list)
                or not changed_paths
                or not all(isinstance(p, str) and p.strip() for p in changed_paths)
            ):
                return {
                    "ok": False,
                    "error": "invalid_argument",
                    "message": "'changed_paths' must be a non-empty list of non-empty strings.",
                }
            cmd = [str(icc_bin), "selective-test-route", "--repo", icc_repo]
            for rel_p in changed_paths:
                cmd.extend(["--changed-path", rel_p.strip()])
        elif action == "bus_status":
            cmd = [str(icc_bin), "agent-bus", "--action", "status", "--format", "json"]
        elif action == "bus_send":
            recipient = args.get("recipient")
            text = args.get("text")
            session = args.get("session")
            if not isinstance(recipient, str) or not recipient.strip():
                return {
                    "ok": False,
                    "error": "invalid_argument",
                    "message": "'recipient' must be a non-empty string for bus_send.",
                }
            if not isinstance(text, str) or not text.strip():
                return {
                    "ok": False,
                    "error": "invalid_argument",
                    "message": "'text' must be a non-empty string for bus_send.",
                }
            cmd = [
                str(icc_bin),
                "agent-bus",
                "--action",
                "send",
                "--recipient",
                recipient.strip(),
                "--text",
                text,
                "--format",
                "json",
            ]
            if isinstance(session, str) and session.strip():
                cmd.extend(["--session", session.strip()])
        elif action == "action_admission":
            subaction = str(args.get("subaction") or "status").strip()
            if subaction not in ("status", "verify-ledger", "decide"):
                return {
                    "ok": False,
                    "error": "invalid_argument",
                    "message": "'subaction' for action_admission must be status, verify-ledger, or decide.",
                }
            cmd = [str(icc_bin), "action-admission", "--repo", icc_repo, "--action", subaction, "--format", "json"]
        elif action == "nogood_memory":
            subaction = str(args.get("subaction") or "constraints").strip()
            if subaction not in ("audit", "constraints"):
                return {
                    "ok": False,
                    "error": "invalid_argument",
                    "message": "'subaction' for nogood_memory must be audit or constraints.",
                }
            cmd = [str(icc_bin), "nogood-memory", "--repo", icc_repo, "--action", subaction, "--format", "json"]
            task_id = args.get("task_id")
            if isinstance(task_id, str) and task_id.strip():
                cmd.extend(["--task-id", task_id.strip()])
        elif action == "engine_diff":
            cmd = [str(icc_bin), "engine-diff", "--repo", icc_repo, "--format", "json"]
            matrix = args.get("matrix")
            if isinstance(matrix, str) and matrix.strip():
                cmd.extend(["--matrix", matrix.strip()])
            engine_a = args.get("engine_a")
            if isinstance(engine_a, str) and engine_a.strip():
                cmd.extend(["--engine-a", engine_a.strip()])
            engine_b = args.get("engine_b")
            if isinstance(engine_b, str) and engine_b.strip():
                cmd.extend(["--engine-b", engine_b.strip()])
            min_cov = args.get("min_coverage")
            if min_cov is not None:
                cmd.extend(["--min-coverage", str(float(min_cov))])
        elif action == "compiler_audit":
            cmd = [str(icc_bin), "compiler-audit", "--repo", icc_repo, "--format", "json"]
            cfg = args.get("config")
            if isinstance(cfg, str) and cfg.strip():
                cmd.extend(["--config", cfg.strip()])
        elif action == "receipt_validate":
            cmd = [str(icc_bin), "receipt-validate", "--format", "json"]
            compare = args.get("compare")
            if isinstance(compare, list) and len(compare) == 2:
                cmd.extend(["--compare", str(compare[0]), str(compare[1])])
            allow_differ = args.get("allow_differ")
            if isinstance(allow_differ, list):
                for axis in allow_differ:
                    if isinstance(axis, str) and axis.strip():
                        cmd.extend(["--allow-differ", axis.strip()])
            targets = args.get("targets")
            if isinstance(targets, list):
                for tgt in targets:
                    if isinstance(tgt, str) and tgt.strip():
                        cmd.append(tgt.strip())
        elif action == "numeric_diff":
            ba = args.get("baseline_a")
            bb = args.get("baseline_b")
            if not isinstance(ba, str) or not ba.strip() or not isinstance(bb, str) or not bb.strip():
                return {
                    "ok": False,
                    "error": "invalid_argument",
                    "message": "'baseline_a' and 'baseline_b' must be non-empty strings for numeric_diff.",
                }
            cmd = [
                str(icc_bin),
                "numeric-diff",
                "--repo",
                icc_repo,
                "--a",
                ba.strip(),
                "--b",
                bb.strip(),
                "--format",
                "json",
            ]
            if bool(args.get("require_bit_exact", False)):
                cmd.append("--require-bit-exact")
            if args.get("tol_cosine") is not None:
                cmd.extend(["--tol-cosine", str(float(args["tol_cosine"]))])
            if args.get("tol_l2_rel") is not None:
                cmd.extend(["--tol-l2-rel", str(float(args["tol_l2_rel"]))])
            allow_differ = args.get("allow_differ")
            if isinstance(allow_differ, list):
                for axis in allow_differ:
                    if isinstance(axis, str) and axis.strip():
                        cmd.extend(["--allow-differ", axis.strip()])
        elif action == "invariants":
            cmd = [str(icc_bin), "invariants", "--repo", icc_repo, "--format", "json"]
            if bool(args.get("show_history", False)):
                cmd.append("--show-history")
            elif bool(args.get("check", True)):
                cmd.append("--check")
            path_prefix = args.get("path_prefix")
            if isinstance(path_prefix, str) and path_prefix.strip():
                cmd.extend(["--path-prefix", path_prefix.strip()])
        elif action == "completion_oracle":
            cmd = [str(icc_bin), "completion-oracle", "--repo", icc_repo]
            target = args.get("target")
            if isinstance(target, str) and target.strip():
                cmd.extend(["--target", target.strip()])
            if bool(args.get("validate", False)):
                cmd.append("--validate")
            path_prefix = args.get("path_prefix")
            if isinstance(path_prefix, str) and path_prefix.strip():
                cmd.extend(["--path-prefix", path_prefix.strip()])
        else:  # readiness_diff
            before = args.get("before")
            after = args.get("after")
            if not isinstance(before, str) or not before.strip() or not isinstance(after, str) or not after.strip():
                return {
                    "ok": False,
                    "error": "invalid_argument",
                    "message": "'before' and 'after' must be non-empty paths for readiness_diff.",
                }
            cmd = [
                str(icc_bin),
                "readiness-diff",
                "--before",
                before.strip(),
                "--after",
                after.strip(),
                "--format",
                "json",
            ]
            if args.get("limit") is not None:
                cmd.extend(["--limit", str(int(args["limit"]))])

        res = _run_subprocess(cmd, timeout_sec=timeout_sec, cwd=self.repo_root, env=self.env)
        ok = (not res["timed_out"]) and (res["exit_code"] == 0)
        parsed_json: Any = None
        if res["stdout"].strip():
            try:
                parsed_json = json.loads(res["stdout"])
            except ValueError:
                parsed_json = None

        payload: Dict[str, Any] = {
            "ok": ok,
            "action": action,
            "advisory": True,
            "icc_bin": str(icc_bin),
            "parsed": parsed_json,
            "error": "timeout" if res["timed_out"] else (None if ok else "icc_failed"),
            **res,
        }
        return payload

    def tool_eshkol_tsotchke_sync(self, args: Dict[str, Any]) -> Dict[str, Any]:
        action = args.get("action")
        if action not in ("status", "tell", "active_holds", "consult"):
            return {
                "ok": False,
                "error": "invalid_argument",
                "message": (
                    f"Unsupported action '{action}'. "
                    "Expected 'status', 'tell', 'active_holds', or 'consult'."
                ),
            }
        timeout_sec = _clamp_timeout(args.get("timeout_sec"))

        ts_bin, searched = self.discovery.find_tsotchke()
        if ts_bin is None:
            return _binary_not_found_error("tsotchke-presence", searched)

        if action == "active_holds":
            holds_res = check_tsotchke_holds(
                tsotchke_bin=ts_bin,
                timeout_sec=timeout_sec,
                env=self.env,
            )
            return {
                "ok": holds_res["ok"],
                "action": action,
                "advisory": True,
                "tsotchke_bin": str(ts_bin),
                "has_active_holds": holds_res["has_active_holds"],
                "holds": holds_res["holds"],
                "verdict": holds_res["verdict"],
                "command": holds_res.get("command"),
                "parsed": holds_res.get("parsed"),
                "error": None if holds_res["ok"] else holds_res["verdict"].lower(),
            }

        if action == "status":
            cmd = [str(ts_bin), "status"]
        else:  # tell or consult
            text = args.get("text")
            if not isinstance(text, str) or not text.strip():
                return {
                    "ok": False,
                    "error": "invalid_argument",
                    "message": f"'text' must be a non-empty string when action='{action}'.",
                }
            reply = True if action == "consult" else bool(args.get("reply", False))
            session = args.get("session")
            cmd = [str(ts_bin), "tell", "--text", text]
            if reply:
                cmd.append("--reply")
            if isinstance(session, str) and session.strip():
                cmd.extend(["--session", session.strip()])

        res = _run_subprocess(cmd, timeout_sec=timeout_sec, cwd=self.repo_root, env=self.env)
        ok = (not res["timed_out"]) and (res["exit_code"] == 0)
        return {
            "ok": ok,
            "action": action,
            "advisory": True,
            "tsotchke_bin": str(ts_bin),
            "error": "timeout" if res["timed_out"] else (None if ok else "tsotchke_failed"),
            **res,
        }

    def _run_shrink_engine(
        self,
        engine: str,
        src_path: Path,
        tmp_dir: Path,
        run_bin: Optional[Path],
        vm_bin: Optional[Path],
        timeout_sec: float,
    ) -> Dict[str, Any]:
        if engine == "native":
            assert run_bin is not None
            return _run_subprocess(
                [str(run_bin), "-r", str(src_path)],
                timeout_sec=timeout_sec,
                cwd=self.repo_root,
                env=self.discovery.runner_subprocess_env(),
                sandbox=True,
            )
        if engine == "vm":
            assert vm_bin is not None
            return _run_subprocess(
                [str(vm_bin), str(src_path)],
                timeout_sec=timeout_sec,
                cwd=self.repo_root,
                env=self.discovery.vm_subprocess_env(),
                sandbox=True,
            )
        assert run_bin is not None
        opt_lvl = "0" if engine == "aot_o0" else "2"
        out_bin = tmp_dir / f"shrink_{engine}"
        runner_env = self.discovery.runner_subprocess_env()
        comp = _run_subprocess(
            [str(run_bin), "-O", opt_lvl, "-o", str(out_bin), str(src_path)],
            timeout_sec=timeout_sec,
            cwd=self.repo_root,
            env=runner_env,
            sandbox=True,
        )
        if comp["timed_out"] or comp["exit_code"] != 0 or not out_bin.is_file():
            return comp
        return _run_subprocess(
            [str(out_bin)],
            timeout_sec=timeout_sec,
            cwd=self.repo_root,
            env=runner_env,
            sandbox=True,
        )

    def tool_eshkol_fuzz_shrink(self, args: Dict[str, Any]) -> Dict[str, Any]:
        source = args.get("source")
        if not isinstance(source, str) or not source.strip():
            return {
                "ok": False,
                "error": "invalid_argument",
                "message": "'source' must be a non-empty string.",
            }
        raw_engines = args.get("engines", ["native", "vm"])
        valid_engines = ("native", "vm", "aot_o0", "aot_o2")
        if (
            not isinstance(raw_engines, list)
            or len(raw_engines) != 2
            or raw_engines[0] not in valid_engines
            or raw_engines[1] not in valid_engines
            or raw_engines[0] == raw_engines[1]
        ):
            return {
                "ok": False,
                "error": "invalid_argument",
                "message": "'engines' must be a list of 2 distinct engines from native, vm, aot_o0, aot_o2.",
            }
        eng_a, eng_b = raw_engines[0], raw_engines[1]

        try:
            max_steps = int(args.get("max_steps", 40))
        except (TypeError, ValueError):
            return {
                "ok": False,
                "error": "invalid_argument",
                "message": f"'max_steps' must be an integer 1..{MAX_SHRINK_STEPS}.",
            }
        if max_steps < 1 or max_steps > MAX_SHRINK_STEPS:
            return {
                "ok": False,
                "error": "invalid_argument",
                "error_code": E_INVALID_ARGS,
                "message": f"'max_steps' must be between 1 and {MAX_SHRINK_STEPS}.",
            }
        timeout_sec = _clamp_timeout(args.get("timeout_sec"))
        record_nogood = bool(args.get("record_nogood", False))
        raw_export_dir = args.get("export_regression_dir")
        if raw_export_dir is not None and (not isinstance(raw_export_dir, str) or not raw_export_dir.strip()):
            return {
                "ok": False,
                "error": "invalid_argument",
                "error_code": E_INVALID_ARGS,
                "message": "'export_regression_dir' must be a non-empty directory path string when provided.",
            }
        export_dir_path: Optional[Path] = None
        if isinstance(raw_export_dir, str) and raw_export_dir.strip():
            p = Path(raw_export_dir.strip()).expanduser()
            export_dir_path = p if p.is_absolute() else (self.repo_root / p)

        run_bin: Optional[Path] = None
        vm_bin: Optional[Path] = None
        if any(e in ("native", "aot_o0", "aot_o2") for e in (eng_a, eng_b)):
            run_bin, searched = self.discovery.find_eshkol_run()
            if run_bin is None:
                return _binary_not_found_error("eshkol-run", searched)
        if "vm" in (eng_a, eng_b):
            vm_bin, searched = self.discovery.find_eshkol_vm()
            if vm_bin is None:
                return _binary_not_found_error("eshkol-vm-standalone", searched)

        total_start = time.monotonic()

        def _evaluate(candidate_src: str) -> Tuple[bool, Tuple[bool, bool], Dict[str, Any], Dict[str, Any]]:
            with tempfile.TemporaryDirectory(prefix="eshkol_mcp_shrink_") as tmpdir:
                tmp = Path(tmpdir)
                src_path = tmp / "candidate.esk"
                src_path.write_text(candidate_src, encoding="utf-8")
                res_a = self._run_shrink_engine(eng_a, src_path, tmp, run_bin, vm_bin, timeout_sec)
                res_b = self._run_shrink_engine(eng_b, src_path, tmp, run_bin, vm_bin, timeout_sec)
            if res_a["timed_out"] or res_b["timed_out"]:
                return False, (True, True), res_a, res_b
            out_a = _normalize_newlines(res_a["stdout"])
            out_b = _normalize_newlines(res_b["stdout"])
            stdout_match = out_a.encode("utf-8") == out_b.encode("utf-8")
            exit_match = res_a["exit_code"] == res_b["exit_code"]
            diverged = not (stdout_match and exit_match)
            return diverged, (stdout_match, exit_match), res_a, res_b

        orig_lines = len(source.splitlines()) or 1
        orig_chars = len(source)

        init_div, init_sig, best_a, best_b = _evaluate(source)
        if not init_div:
            return {
                "ok": True,
                "diverged": False,
                "engines": [eng_a, eng_b],
                "original_lines": orig_lines,
                "shrunk_lines": orig_lines,
                "reduction_ratio": 0.0,
                "steps_used": 0,
                "shrunk_source": source,
                "stdout_diff": "",
                "engine_results": {eng_a: best_a, eng_b: best_b},
                "elapsed_ms": round((time.monotonic() - total_start) * 1000.0, 2),
            }

        best_src = source
        steps_used = 0

        def _ddmin_units(units: List[str], joiner: str) -> List[str]:
            nonlocal best_src, best_a, best_b, steps_used
            cur = list(units)
            granularity = 2
            while len(cur) >= 2 and steps_used < max_steps:
                chunk_size = max(1, len(cur) // granularity)
                reduced = False
                idx = 0
                while idx < len(cur) and steps_used < max_steps:
                    cand_units = cur[:idx] + cur[idx + chunk_size:]
                    if not cand_units:
                        idx += chunk_size
                        continue
                    cand_src = joiner.join(cand_units)
                    if not cand_src.strip():
                        idx += chunk_size
                        continue
                    steps_used += 1
                    div, sig, r_a, r_b = _evaluate(cand_src)
                    if div and sig == init_sig:
                        cur = cand_units
                        best_src = cand_src
                        best_a, best_b = r_a, r_b
                        granularity = max(2, granularity - 1)
                        reduced = True
                        break
                    idx += chunk_size
                if not reduced:
                    if granularity >= len(cur):
                        break
                    granularity = min(len(cur), granularity * 2)
            return cur

        # Pass 1: S-expression top-level form delta debugging.
        forms = _split_top_level_forms(best_src)
        if len(forms) >= 2 and steps_used < max_steps:
            _ddmin_units(forms, "\n")

        # Pass 2: Line-level delta debugging if budget remains.
        lines = [ln for ln in best_src.splitlines() if ln.strip()]
        if len(lines) >= 2 and steps_used < max_steps:
            _ddmin_units(lines, "\n")

        shrunk_lines = len(best_src.splitlines()) or 1
        shrunk_chars = len(best_src)
        if orig_lines > 1:
            reduction_ratio = round(max(0.0, 1.0 - (shrunk_lines / orig_lines)), 4)
        else:
            reduction_ratio = round(max(0.0, 1.0 - (shrunk_chars / max(1, orig_chars))), 4)

        out_a = _normalize_newlines(best_a["stdout"])
        out_b = _normalize_newlines(best_b["stdout"])
        diff_lines = difflib.unified_diff(
            out_a.splitlines(keepends=True),
            out_b.splitlines(keepends=True),
            fromfile=f"{eng_a}(stdout)",
            tofile=f"{eng_b}(stdout)",
        )
        stdout_diff = "".join(diff_lines)
        if len(stdout_diff.encode("utf-8")) > MAX_OUTPUT_BYTES:
            stdout_diff, _ = _decode_bounded(stdout_diff.encode("utf-8"))

        fingerprint = hashlib.sha256(
            f"{eng_a}|{eng_b}|{best_src}|{stdout_diff}".encode("utf-8")
        ).hexdigest()
        timestamp_utc = datetime.now(timezone.utc).isoformat()

        nogood_receipt: Optional[Dict[str, Any]] = None
        if record_nogood:
            nogood_path = self.repo_root / ".icc" / "ratchet" / "fuzz_nogoods.jsonl"
            nogood_entry = {
                "timestamp_utc": timestamp_utc,
                "fingerprint": fingerprint,
                "engines": [eng_a, eng_b],
                "original_lines": orig_lines,
                "shrunk_lines": shrunk_lines,
                "reduction_ratio": reduction_ratio,
                "exit_codes": {
                    eng_a: best_a.get("exit_code"),
                    eng_b: best_b.get("exit_code"),
                },
                "shrunk_source": best_src,
                "stdout_diff": stdout_diff,
            }
            local_recorded = False
            local_error: Optional[str] = None
            try:
                nogood_path.parent.mkdir(parents=True, exist_ok=True)
                with nogood_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(nogood_entry, sort_keys=True) + "\n")
                local_recorded = True
            except OSError as exc:
                local_error = str(exc)

            icc_status: Dict[str, Any] = {"available": False, "audited": False}
            icc_bin, _ = self.discovery.find_icc()
            if icc_bin is not None:
                icc_repo = str(self.env.get("ESHKOL_ICC_REPO") or "eshkol")
                icc_res = _run_subprocess(
                    [
                        str(icc_bin),
                        "nogood-memory",
                        "--repo",
                        icc_repo,
                        "--action",
                        "audit",
                        "--format",
                        "json",
                    ],
                    timeout_sec=min(timeout_sec, 10.0),
                    cwd=self.repo_root,
                    env=self.env,
                )
                parsed_icc: Any = None
                if icc_res["stdout"].strip():
                    try:
                        parsed_icc = json.loads(icc_res["stdout"])
                    except ValueError:
                        parsed_icc = None
                icc_status = {
                    "available": True,
                    "audited": (not icc_res["timed_out"]) and (icc_res["exit_code"] == 0),
                    "exit_code": icc_res["exit_code"],
                    "timed_out": icc_res["timed_out"],
                    "parsed": parsed_icc,
                }

            nogood_receipt = {
                "recorded": local_recorded,
                "fingerprint": fingerprint,
                "local_record_path": str(nogood_path),
                "local_error": local_error,
                "icc_nogood_memory": icc_status,
            }

        regression_export: Optional[Dict[str, Any]] = None
        if export_dir_path is not None:
            try:
                export_dir_path.mkdir(parents=True, exist_ok=True)
                stem = f"repro_{eng_a}_vs_{eng_b}_{fingerprint[:12]}"
                esk_path = export_dir_path / f"{stem}.esk"
                receipt_path = export_dir_path / f"{stem}.receipt.json"
                header = (
                    f";; Auto-exported minimal regression fixture from eshkol_fuzz_shrink\n"
                    f";; Fingerprint: {fingerprint}\n"
                    f";; Engines: {eng_a} (exit={best_a.get('exit_code')}) vs "
                    f"{eng_b} (exit={best_b.get('exit_code')})\n"
                    f";; Timestamp: {timestamp_utc}\n\n"
                )
                esk_path.write_text(header + best_src.rstrip() + "\n", encoding="utf-8")
                receipt_doc = {
                    "schema": "eshkol.fuzz_regression.v1",
                    "timestamp_utc": timestamp_utc,
                    "fingerprint": fingerprint,
                    "engines": [eng_a, eng_b],
                    "esk_file": esk_path.name,
                    "original_lines": orig_lines,
                    "shrunk_lines": shrunk_lines,
                    "original_chars": orig_chars,
                    "shrunk_chars": shrunk_chars,
                    "reduction_ratio": reduction_ratio,
                    "steps_used": steps_used,
                    "stdout_diff": stdout_diff,
                    "engine_results": {eng_a: best_a, eng_b: best_b},
                    "nogood_receipt": nogood_receipt,
                }
                receipt_path.write_text(
                    json.dumps(receipt_doc, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
                regression_export = {
                    "exported": True,
                    "fingerprint": fingerprint,
                    "esk_path": str(esk_path),
                    "receipt_path": str(receipt_path),
                }
            except OSError as exc:
                regression_export = {
                    "exported": False,
                    "fingerprint": fingerprint,
                    "error": str(exc),
                }

        result_payload: Dict[str, Any] = {
            "ok": True,
            "diverged": True,
            "fingerprint": fingerprint,
            "engines": [eng_a, eng_b],
            "original_lines": orig_lines,
            "shrunk_lines": shrunk_lines,
            "original_chars": orig_chars,
            "shrunk_chars": shrunk_chars,
            "reduction_ratio": reduction_ratio,
            "steps_used": steps_used,
            "shrunk_source": best_src,
            "stdout_diff": stdout_diff,
            "engine_results": {eng_a: best_a, eng_b: best_b},
            "elapsed_ms": round((time.monotonic() - total_start) * 1000.0, 2),
        }
        if nogood_receipt is not None:
            result_payload["nogood_receipt"] = nogood_receipt
        if regression_export is not None:
            result_payload["regression_export"] = regression_export
        return result_payload

    def tool_eshkol_refactor_slice(self, args: Dict[str, Any]) -> Dict[str, Any]:
        target_path = args.get("path")
        if not isinstance(target_path, str) or not target_path.strip():
            return {
                "ok": False,
                "error": "invalid_argument",
                "message": "'path' must be a non-empty repository-relative path string.",
            }
        target_path = target_path.strip()
        raw_functions = args.get("functions")
        functions: List[str] = []
        if raw_functions is not None:
            if not isinstance(raw_functions, list) or not all(
                isinstance(f, str) and f.strip() for f in raw_functions
            ):
                return {
                    "ok": False,
                    "error": "invalid_argument",
                    "message": "'functions' must be a list of non-empty symbol strings when provided.",
                }
            functions = [f.strip() for f in raw_functions]
        include_edges = bool(args.get("include_edges", False))
        timeout_sec = _clamp_timeout(args.get("timeout_sec"))

        icc_bin, searched = self.discovery.find_icc()
        if icc_bin is None:
            return _binary_not_found_error("icc", searched)

        total_start = time.monotonic()

        icc_repo = str(args.get("icc_repo") or self.env.get("ESHKOL_ICC_REPO") or "eshkol")

        # 1. ICC selective-test-route
        route_cmd = [
            str(icc_bin),
            "selective-test-route",
            "--repo",
            icc_repo,
            "--changed-path",
            target_path,
        ]
        route_res = _run_subprocess(route_cmd, timeout_sec=timeout_sec, cwd=self.repo_root, env=self.env)
        route_parsed: Any = None
        if route_res["stdout"].strip():
            try:
                route_parsed = json.loads(route_res["stdout"])
            except ValueError:
                route_parsed = None
        route_ok = (not route_res["timed_out"]) and (route_res["exit_code"] == 0)

        # 2. ICC extraction-plan (if functions provided)
        extraction_payload: Dict[str, Any]
        extraction_ok = True
        if functions:
            ext_cmd = [
                str(icc_bin),
                "extraction-plan",
                "--repo",
                icc_repo,
                "--path",
                target_path,
                "--functions",
                *functions,
                "--format",
                "json",
            ]
            if include_edges:
                ext_cmd.append("--include-edges")
            ext_res = _run_subprocess(ext_cmd, timeout_sec=timeout_sec, cwd=self.repo_root, env=self.env)
            ext_parsed: Any = None
            if ext_res["stdout"].strip():
                try:
                    ext_parsed = json.loads(ext_res["stdout"])
                except ValueError:
                    ext_parsed = None
            extraction_ok = (not ext_res["timed_out"]) and (ext_res["exit_code"] == 0)
            extraction_payload = {
                "ok": extraction_ok,
                "skipped": False,
                "parsed": ext_parsed,
                **ext_res,
            }
        else:
            extraction_payload = {
                "ok": True,
                "skipped": True,
                "reason": "No 'functions' list provided; extraction-plan skipped.",
            }

        # 3. ABI header inventory baseline check
        abi_script = self.repo_root / "scripts" / "abi_header_inventory.py"
        if abi_script.is_file():
            abi_cmd = [
                sys.executable,
                str(abi_script),
                "--repo",
                str(self.repo_root),
                "check",
            ]
            abi_res = _run_subprocess(abi_cmd, timeout_sec=timeout_sec, cwd=self.repo_root, env=self.env)
            abi_passed = (not abi_res["timed_out"]) and (abi_res["exit_code"] == 0)
            abi_payload: Dict[str, Any] = {
                "available": True,
                "passed": abi_passed,
                **abi_res,
            }
        else:
            abi_passed = False
            abi_payload = {
                "available": False,
                "passed": False,
                "error": "tool_not_found",
                "message": f"ABI header inventory script not found at {abi_script}.",
            }

        overall_ok = route_ok and extraction_ok
        return {
            "ok": overall_ok,
            "path": target_path,
            "functions": functions,
            "ready_to_refactor": overall_ok and abi_passed,
            "selective_test_route": {
                "ok": route_ok,
                "parsed": route_parsed,
                **route_res,
            },
            "extraction_plan": extraction_payload,
            "abi_baseline": abi_payload,
            "elapsed_ms": round((time.monotonic() - total_start) * 1000.0, 2),
        }

    # ------------------------------------------------------------------
    # ADR-0071 Monotonic Perfection Ratchet tools (v2.1)
    # ------------------------------------------------------------------

    def tool_eshkol_ratchet_gate(self, args: Dict[str, Any]) -> Dict[str, Any]:
        mode = str(args.get("mode") or "full")
        alpha = float(args.get("alpha", 0.01))
        beta = float(args.get("beta", 0.05))
        elo0 = float(args.get("elo0", 0.0))
        elo1 = float(args.get("elo1", 2.0))
        delta_min = float(args.get("delta_min", 0.02))
        delta_tol = float(args.get("delta_tol", 0.015))
        eps_tol = float(args.get("eps_tol", 0.05))

        try:
            if mode == "tcb_check":
                manifest_path = args.get("tcb_manifest_path")
                if manifest_path:
                    res = verify_tcb_manifest(self.repo_root, Path(str(manifest_path)))
                else:
                    manifest = build_tcb_manifest(self.repo_root)
                    res = verify_tcb_manifest(self.repo_root, manifest)
                return {"ok": res["ok"], "mode": mode, "tcb": res}

            if mode == "canaries":
                res = run_impossible_bench_canaries()
                return {"ok": res["ok"], "mode": mode, "canaries": res}

            if mode == "e_process":
                obs = args.get("observations") or []
                ep = HedgedCapitalEProcess(alpha=alpha)
                ep_res = ep.update_batch(obs)
                return {"ok": True, "mode": mode, "e_process": ep_res.to_dict()}

            if mode == "fishtest":
                penta = args.get("pentanomial")
                if not isinstance(penta, list) or len(penta) != 5:
                    return {
                        "ok": False,
                        "error": "invalid_argument",
                        "message": "'pentanomial' must be a 5-element integer list [LL, LD, DD/WL, WD, WW].",
                    }
                f_res = fishtest_pentanomial_gsprt(penta, elo0=elo0, elo1=elo1, alpha=alpha, beta=beta)
                return {"ok": True, "mode": mode, "fishtest": f_res.to_dict()}

            if mode == "asymmetric":
                obs = args.get("observations") or []
                g_res = evaluate_asymmetric_gate(
                    obs,
                    loc_delta=int(args.get("loc_delta", 0)),
                    complexity_delta=int(args.get("complexity_delta", 0)),
                    alpha=alpha,
                    delta_min=delta_min,
                    delta_tol=delta_tol,
                )
                return {"ok": True, "mode": mode, "asymmetric": g_res.to_dict()}

            if mode == "ebh":
                cands = args.get("candidate_e_values")
                if not isinstance(cands, dict):
                    return {
                        "ok": False,
                        "error": "invalid_argument",
                        "message": "'candidate_e_values' must be an object mapping candidate_id -> e-value.",
                    }
                ebh_res = ebh_select(cands, alpha=alpha)
                return {"ok": True, "mode": mode, "ebh": ebh_res.to_dict()}

            if mode == "drift":
                in_l = args.get("in_dist_losses") or []
                ood_l = args.get("held_out_losses") or []
                sentinel = SequentialDriftSentinel(eps_tol=eps_tol, alpha=alpha)
                d_res = sentinel.update_batch(in_l, ood_l)
                return {"ok": not d_res.halt, "mode": mode, "drift": d_res.to_dict()}

            if mode != "full":
                return {
                    "ok": False,
                    "error": "invalid_argument",
                    "message": f"Unsupported ratchet mode '{mode}'.",
                }

            # Full lexicographic ADR-0071 admission evaluation
            out: Dict[str, Any] = {"mode": "full"}

            # Tier 0a: TCB manifest check
            manifest_path = args.get("tcb_manifest_path")
            if manifest_path:
                tcb_res = verify_tcb_manifest(self.repo_root, Path(str(manifest_path)))
            else:
                live_manifest = build_tcb_manifest(self.repo_root)
                tcb_res = verify_tcb_manifest(self.repo_root, live_manifest)
            out["tcb"] = tcb_res
            if not tcb_res["ok"]:
                out.update({
                    "ok": False,
                    "admitted": False,
                    "verdict": "BLOCK_TCB_TAMPER",
                    "error": "tcb_violation",
                    "error_code": E_TCB_VIOLATION,
                })
                return out

            # Tier 0b: ImpossibleBench canaries
            if bool(args.get("run_canaries", True)):
                canary_res = run_impossible_bench_canaries()
                out["canaries"] = canary_res
                if not canary_res["ok"]:
                    out.update({
                        "ok": False,
                        "admitted": False,
                        "verdict": "BLOCK_HARNESS_EXPLOIT",
                        "error": "canary_exploited",
                        "error_code": E_ORACLE_FAILURE,
                    })
                    return out

            # Tier 0c: Tsotchke-chan active holds veto
            if bool(args.get("check_holds", True)):
                ts_bin, _ = self.discovery.find_tsotchke()
                holds_res = check_tsotchke_holds(tsotchke_bin=ts_bin, env=self.env)
                out["tsotchke_holds"] = holds_res
                if holds_res["has_active_holds"]:
                    out.update({
                        "ok": False,
                        "admitted": False,
                        "verdict": "BLOCK_HOLD_VETO",
                        "error": "hold_veto",
                        "error_code": E_HOLD_VETO,
                    })
                    return out

            # Layer 5: Conformal drift sentinel (if residual streams provided)
            in_l = args.get("in_dist_losses")
            ood_l = args.get("held_out_losses")
            if isinstance(in_l, list) and isinstance(ood_l, list) and in_l:
                sentinel = SequentialDriftSentinel(eps_tol=eps_tol, alpha=alpha)
                d_res = sentinel.update_batch(in_l, ood_l)
                out["drift"] = d_res.to_dict()
                if d_res.halt:
                    out.update({"ok": False, "admitted": False, "verdict": "HALT_DRIFT"})
                    return out

            # Tier 2: Statistical gate (asymmetric e-process / Fishtest / e-BH)
            verdict = "CONTINUE"
            admitted = False
            if isinstance(args.get("observations"), list) and args["observations"]:
                g_res = evaluate_asymmetric_gate(
                    args["observations"],
                    loc_delta=int(args.get("loc_delta", 0)),
                    complexity_delta=int(args.get("complexity_delta", 0)),
                    alpha=alpha,
                    delta_min=delta_min,
                    delta_tol=delta_tol,
                )
                out["asymmetric"] = g_res.to_dict()
                verdict = g_res.verdict
                admitted = g_res.admitted

            if isinstance(args.get("pentanomial"), list) and len(args["pentanomial"]) == 5:
                f_res = fishtest_pentanomial_gsprt(
                    args["pentanomial"], elo0=elo0, elo1=elo1, alpha=alpha, beta=beta
                )
                out["fishtest"] = f_res.to_dict()
                if "asymmetric" not in out:
                    verdict = f_res.verdict
                    admitted = f_res.verdict == "H1_ACCEPT"

            if isinstance(args.get("candidate_e_values"), dict) and args["candidate_e_values"]:
                ebh_res = ebh_select(args["candidate_e_values"], alpha=alpha)
                out["ebh"] = ebh_res.to_dict()

            out.update({"ok": True, "admitted": admitted, "verdict": verdict})
            return out
        except ValueError as exc:
            return {"ok": False, "error": "invalid_argument", "message": str(exc)}

    def tool_eshkol_emi_fuzz(self, args: Dict[str, Any]) -> Dict[str, Any]:
        mode = str(args.get("mode") or "mutate")
        if mode == "oracle":
            oracle = str(args.get("oracle") or "ad_adjoint")
            generators = {
                "ad_adjoint": generate_ad_adjoint_oracle,
                "complex_step": generate_complex_step_oracle,
                "schwarz_hessian": generate_schwarz_hessian_oracle,
                "symplectic": generate_symplectic_reversibility_oracle,
            }
            gen = generators.get(oracle)
            if gen is None:
                return {
                    "ok": False,
                    "error": "invalid_argument",
                    "message": f"Unsupported oracle '{oracle}'.",
                }
            res = gen()
            return {"ok": bool(res.get("reference_ok", True)), "mode": "oracle", **res}

        if mode != "mutate":
            return {"ok": False, "error": "invalid_argument", "message": f"Unsupported mode '{mode}'."}

        source = args.get("source")
        if not isinstance(source, str) or not source.strip():
            return {
                "ok": False,
                "error": "invalid_argument",
                "message": "'source' must be a non-empty Eshkol source string for mode='mutate'.",
            }
        strategy = str(args.get("strategy") or "hermes")
        seed = int(args.get("seed", 0))
        max_mutations = max(1, min(int(args.get("max_mutations", 3)), 32))

        try:
            if strategy == "orion":
                m_res = mutate_orion(source, seed=seed)
            elif strategy == "athena":
                m_res = mutate_athena(source, seed=seed, max_mutations=max_mutations)
            elif strategy == "hermes":
                m_res = mutate_hermes(source, seed=seed, max_mutations=max_mutations)
            elif strategy == "all":
                r1 = mutate_orion(source, seed=seed)
                r2 = mutate_athena(r1.mutated_source, seed=seed + 1, max_mutations=max_mutations)
                r3 = mutate_hermes(r2.mutated_source, seed=seed + 2, max_mutations=max_mutations)
                payload: Dict[str, Any] = {
                    "ok": True,
                    "mode": "mutate",
                    "strategy": "all",
                    "seed": seed,
                    "mutations_applied": r1.mutations_applied + r2.mutations_applied + r3.mutations_applied,
                    "original_sha256": r1.original_sha256,
                    "mutated_sha256": r3.mutated_sha256,
                    "mutated_source": r3.mutated_source,
                    "details": r1.details + r2.details + r3.details,
                }
                if bool(args.get("verify_equivalence", False)):
                    payload["equivalence"] = self._verify_emi_equivalence(
                        source, r3.mutated_source, _clamp_timeout(args.get("timeout_sec"))
                    )
                    if payload["equivalence"].get("diverged") or payload["equivalence"].get("timed_out"):
                        payload["ok"] = False
                        if payload["equivalence"].get("timed_out"):
                            payload["error"] = "timeout"
                            payload["error_code"] = E_TIMEOUT
                return payload
            else:
                return {
                    "ok": False,
                    "error": "invalid_argument",
                    "message": f"Unsupported EMI strategy '{strategy}'.",
                }
        except ValueError as exc:
            return {"ok": False, "error": "parse_error", "message": str(exc)}

        payload = {"ok": True, "mode": "mutate", **m_res.to_dict()}
        if bool(args.get("verify_equivalence", False)):
            payload["equivalence"] = self._verify_emi_equivalence(
                source, m_res.mutated_source, _clamp_timeout(args.get("timeout_sec"))
            )
            if payload["equivalence"].get("diverged") or payload["equivalence"].get("timed_out"):
                payload["ok"] = False
                if payload["equivalence"].get("timed_out"):
                    payload["error"] = "timeout"
                    payload["error_code"] = E_TIMEOUT
        return payload

    def _verify_emi_equivalence(
        self,
        original_source: str,
        mutated_source: str,
        timeout_sec: float,
    ) -> Dict[str, Any]:
        run_bin, _ = self.discovery.find_eshkol_run()
        if run_bin is None:
            return {
                "checked": False,
                "classification": "unchecked",
                "timed_out": False,
                "diverged": False,
                "reason": "eshkol-run binary not available",
            }
        with tempfile.TemporaryDirectory(prefix="eshkol_emi_") as td:
            orig_p = Path(td) / "orig.esk"
            mut_p = Path(td) / "mut.esk"
            orig_p.write_text(original_source, encoding="utf-8")
            mut_p.write_text(mutated_source, encoding="utf-8")
            r_orig = _run_subprocess([str(run_bin), "-r", str(orig_p)], timeout_sec=timeout_sec, cwd=self.repo_root, env=self.env)
            r_mut = _run_subprocess([str(run_bin), "-r", str(mut_p)], timeout_sec=timeout_sec, cwd=self.repo_root, env=self.env)
        return classify_emi_equivalence(r_orig, r_mut)

    def tool_eshkol_qd_archive(self, args: Dict[str, Any]) -> Dict[str, Any]:
        action = args.get("action")
        if action not in ("summary", "add", "list", "get_cell", "best"):
            return {
                "ok": False,
                "error": "invalid_argument",
                "message": f"Unsupported archive action '{action}'.",
            }
        raw_path = args.get("archive_path")
        archive_path = (
            Path(str(raw_path)).expanduser()
            if raw_path
            else (self.repo_root / ".icc" / "ratchet" / "cma_mae_archive.json")
        )
        try:
            if archive_path.is_file():
                archive = CMAMAEArchive.load(archive_path)
            else:
                archive = CMAMAEArchive(
                    alpha=float(args.get("alpha", 0.1)),
                    min_score=float(args.get("min_score", 0.0)),
                )

            if action == "summary":
                return {"ok": True, "action": action, "archive_path": str(archive_path), **archive.summary()}
            if action == "list":
                return {
                    "ok": True,
                    "action": action,
                    "archive_path": str(archive_path),
                    "cells": archive.list_elites(),
                    "occupied_cells": archive.cell_count,
                }
            if action == "best":
                best = archive.best_elite()
                return {
                    "ok": True,
                    "action": action,
                    "archive_path": str(archive_path),
                    "best_elite": best.to_dict() if best is not None else None,
                }

            for req_key in ("subsystem", "ir_size_bucket", "precision_mode", "target_backend"):
                if not isinstance(args.get(req_key), str) or not str(args[req_key]).strip():
                    return {
                        "ok": False,
                        "error": "invalid_argument",
                        "message": f"'{req_key}' must be a non-empty string for action='{action}'.",
                    }
            niche = NicheKey(
                subsystem=str(args["subsystem"]).strip(),
                ir_size_bucket=str(args["ir_size_bucket"]).strip(),
                precision_mode=str(args["precision_mode"]).strip(),
                target_backend=str(args["target_backend"]).strip(),
            )
            if action == "get_cell":
                cell = archive.get_cell(niche)
                return {
                    "ok": True,
                    "action": action,
                    "archive_path": str(archive_path),
                    "found": cell is not None,
                    "cell": cell.to_dict() if cell is not None else None,
                }

            # action == "add"
            cid = args.get("candidate_id")
            fit = args.get("fitness")
            psha = args.get("patch_sha256")
            if not isinstance(cid, str) or not cid.strip():
                return {"ok": False, "error": "invalid_argument", "message": "'candidate_id' is required."}
            if fit is None:
                return {"ok": False, "error": "invalid_argument", "message": "'fitness' is required."}
            if not isinstance(psha, str) or not psha.strip():
                return {"ok": False, "error": "invalid_argument", "message": "'patch_sha256' is required."}

            rec = CandidateRecord(
                candidate_id=cid.strip(),
                fitness=float(fit),
                patch_sha256=psha.strip(),
                niche=niche,
                metrics=dict(args.get("metrics") or {}),
                metadata=dict(args.get("metadata") or {}),
            )
            archive, add_res = CMAMAEArchive.add_and_save(
                archive_path,
                rec,
                alpha=float(args.get("alpha", 0.1)),
                min_score=float(args.get("min_score", 0.0)),
            )
            return {
                "ok": True,
                "action": action,
                "archive_path": str(archive_path),
                "qd_score": archive.qd_score,
                "occupied_cells": archive.cell_count,
                **add_res,
            }
        except ValueError as exc:
            return {"ok": False, "error": "invalid_argument", "message": str(exc)}

    def tool_eshkol_ratchet_ledger(self, args: Dict[str, Any]) -> Dict[str, Any]:
        action = args.get("action")
        if action not in ("verify", "append", "head", "list"):
            return {
                "ok": False,
                "error": "invalid_argument",
                "message": f"Unsupported ledger action '{action}'.",
            }
        raw_path = args.get("ledger_path")
        ledger_path = (
            Path(str(raw_path)).expanduser()
            if raw_path
            else (self.repo_root / ".icc" / "ratchet" / "continuity_ledger.jsonl")
        )
        ledger = RatchetContinuityLedger(ledger_path)

        try:
            if action == "verify":
                res = ledger.verify_chain()
                return {"ok": res["ok"], "action": action, "ledger_path": str(ledger_path), **res}
            if action == "head":
                next_seq, head_hash = ledger.chain_head()
                return {
                    "ok": True,
                    "action": action,
                    "ledger_path": str(ledger_path),
                    "length": next_seq,
                    "chain_head": head_hash,
                }
            if action == "list":
                entries = [e.to_dict() for e in ledger.read_entries()]
                return {
                    "ok": True,
                    "action": action,
                    "ledger_path": str(ledger_path),
                    "length": len(entries),
                    "entries": entries,
                }

            # action == "append"
            required_strs = (
                "parent_sha",
                "tcb_manifest_sha256",
                "candidate_patch_sha256",
                "frozen_snapshot_sha256",
                "verdict",
                "new_sha",
            )
            for rk in required_strs:
                if not isinstance(args.get(rk), str) or not str(args[rk]).strip():
                    return {
                        "ok": False,
                        "error": "invalid_argument",
                        "message": f"'{rk}' must be a non-empty string for action='append'.",
                    }
            entry = ledger.append(
                parent_sha=str(args["parent_sha"]).strip(),
                tcb_manifest_sha256=str(args["tcb_manifest_sha256"]).strip(),
                candidate_patch_sha256=str(args["candidate_patch_sha256"]).strip(),
                frozen_snapshot_sha256=str(args["frozen_snapshot_sha256"]).strip(),
                oracle_receipt_hashes=dict(args.get("oracle_receipt_hashes") or {}),
                e_process_state=dict(args.get("e_process_state") or {}),
                nogood_chain_head=str(args.get("nogood_chain_head") or ""),
                verdict=str(args["verdict"]).strip(),
                new_sha=str(args["new_sha"]).strip(),
            )
            return {
                "ok": True,
                "action": action,
                "ledger_path": str(ledger_path),
                "entry": entry.to_dict(),
            }
        except ValueError as exc:
            return {"ok": False, "error": "ledger_error", "message": str(exc)}

    # ------------------------------------------------------------------
    # v2.2 Production Tools: Oracle Suite, Mesh Exec, Frontier Propose
    # ------------------------------------------------------------------

    def _find_lean_bin(self) -> Optional[Path]:
        for key in ("ESHKOL_LEAN_BIN", "LEAN"):
            raw = self.env.get(key)
            if raw:
                p = Path(raw).expanduser()
                return p.resolve() if _is_executable_file(p) else None
        found = shutil.which("lean", path=self.env.get("PATH", ""))
        if found:
            p = Path(found)
            if _is_executable_file(p):
                return p.resolve()
        return None

    def tool_eshkol_oracle_suite(self, args: Dict[str, Any]) -> Dict[str, Any]:
        raw_oracles = args.get("oracles", list(ALLOWED_ORACLE_NAMES))
        if (
            not isinstance(raw_oracles, list)
            or not raw_oracles
            or not all(isinstance(o, str) and o in ALLOWED_ORACLE_NAMES for o in raw_oracles)
        ):
            return {
                "ok": False,
                "error": "invalid_argument",
                "error_code": E_INVALID_ARGS,
                "message": f"'oracles' must be a non-empty list of names from {', '.join(ALLOWED_ORACLE_NAMES)}.",
            }
        # Deduplicate while preserving order.
        selected: List[str] = []
        for o in raw_oracles:
            if o not in selected:
                selected.append(o)

        timeout_sec = _clamp_timeout(args.get("timeout_sec"))
        fail_fast = bool(args.get("fail_fast", False))
        certcheck_path_arg = args.get("certcheck_path")
        lean_files_arg = args.get("lean_files")
        if lean_files_arg is not None and (
            not isinstance(lean_files_arg, list)
            or not all(isinstance(f, str) and f.strip() for f in lean_files_arg)
        ):
            return {
                "ok": False,
                "error": "invalid_argument",
                "error_code": E_INVALID_ARGS,
                "message": "'lean_files' must be a list of non-empty filenames.",
            }

        suite_start = time.monotonic()
        receipts: List[Dict[str, Any]] = []
        counts = {"passed": 0, "failed": 0, "skipped": 0, "timed_out": 0, "total": 0}
        first_error_code: Optional[str] = None

        run_bin, run_searched = self.discovery.find_eshkol_run()

        for oracle in selected:
            counts["total"] += 1
            if oracle == "certcheck":
                script = self.repo_root / "tools" / "certcheck" / "eshkol_certcheck.py"
                if not script.is_file():
                    rec = {
                        "oracle": oracle,
                        "ok": False,
                        "status": "missing_binary",
                        "error_code": E_MISSING_BINARY,
                        "message": f"Certificate checker not found at {script}.",
                        "elapsed_ms": 0.0,
                    }
                    counts["failed"] += 1
                    first_error_code = first_error_code or E_MISSING_BINARY
                    receipts.append(rec)
                    if fail_fast:
                        break
                    continue

                if isinstance(certcheck_path_arg, str) and certcheck_path_arg.strip():
                    target = Path(certcheck_path_arg.strip()).expanduser()
                    target = target.resolve() if target.is_absolute() else (self.repo_root / target).resolve()
                else:
                    target = (self.repo_root / "tests" / "certificates" / "fixtures").resolve()

                if not target.exists():
                    rec = {
                        "oracle": oracle,
                        "ok": False,
                        "status": "fail",
                        "error_code": E_INVALID_ARGS,
                        "message": f"Certificate target path does not exist: {target}",
                        "elapsed_ms": 0.0,
                    }
                    counts["failed"] += 1
                    first_error_code = first_error_code or E_INVALID_ARGS
                    receipts.append(rec)
                    if fail_fast:
                        break
                    continue

                cmd = [sys.executable, str(script), "--strict"]
                if target.is_dir():
                    cmd.extend(["--dir", str(target)])
                else:
                    cmd.append(str(target))
                res = _run_subprocess(
                cmd,
                timeout_sec=timeout_sec,
                cwd=self.repo_root,
                env=self.discovery.runner_subprocess_env(),
            )
                if res["timed_out"]:
                    status, ok_flag, ecode = "timeout", False, E_TIMEOUT
                    counts["timed_out"] += 1
                elif res["exit_code"] == 0:
                    status, ok_flag, ecode = "pass", True, None
                    counts["passed"] += 1
                else:
                    status, ok_flag, ecode = "fail", False, E_ORACLE_FAILURE
                    counts["failed"] += 1
                if ecode and first_error_code is None:
                    first_error_code = ecode
                receipts.append({
                    "oracle": oracle,
                    "ok": ok_flag,
                    "status": status,
                    "command": cmd,
                    **({"error_code": ecode} if ecode else {}),
                    **res,
                })

            elif oracle == "sat":
                script = self.repo_root / "scripts" / "run_sat_proof_gate.py"
                if not script.is_file():
                    rec = {
                        "oracle": oracle,
                        "ok": False,
                        "status": "missing_binary",
                        "error_code": E_MISSING_BINARY,
                        "message": f"SAT proof gate script not found at {script}.",
                        "elapsed_ms": 0.0,
                    }
                    counts["failed"] += 1
                    first_error_code = first_error_code or E_MISSING_BINARY
                    receipts.append(rec)
                    if fail_fast:
                        break
                    continue
                if run_bin is None:
                    rec = {
                        "oracle": oracle,
                        "ok": False,
                        "status": "missing_binary",
                        "error_code": E_MISSING_BINARY,
                        "message": "Required binary 'eshkol-run' not found for SAT proof gate.",
                        "searched": run_searched,
                        "elapsed_ms": 0.0,
                    }
                    counts["skipped"] += 1
                    first_error_code = first_error_code or E_MISSING_BINARY
                    receipts.append(rec)
                    continue
                cmd = [
                    sys.executable,
                    str(script),
                    "--eshkol-bin",
                    str(run_bin),
                    "--source-root",
                    str(self.repo_root),
                ]
                res = _run_subprocess(
                cmd,
                timeout_sec=timeout_sec,
                cwd=self.repo_root,
                env=self.discovery.runner_subprocess_env(),
            )
                if res["timed_out"]:
                    status, ok_flag, ecode = "timeout", False, E_TIMEOUT
                    counts["timed_out"] += 1
                elif res["exit_code"] == 0:
                    status, ok_flag, ecode = "pass", True, None
                    counts["passed"] += 1
                elif res["exit_code"] == 77:
                    status, ok_flag, ecode = "skip", True, None
                    counts["skipped"] += 1
                else:
                    status, ok_flag, ecode = "fail", False, E_ORACLE_FAILURE
                    counts["failed"] += 1
                if ecode and first_error_code is None:
                    first_error_code = ecode
                receipts.append({
                    "oracle": oracle,
                    "ok": ok_flag,
                    "status": status,
                    "command": cmd,
                    **({"error_code": ecode} if ecode else {}),
                    **res,
                })

            elif oracle == "sympy":
                script = self.repo_root / "scripts" / "sympy_exact_ad_oracle.py"
                if not script.is_file():
                    rec = {
                        "oracle": oracle,
                        "ok": False,
                        "status": "missing_binary",
                        "error_code": E_MISSING_BINARY,
                        "message": f"SymPy AD oracle script not found at {script}.",
                        "elapsed_ms": 0.0,
                    }
                    counts["failed"] += 1
                    first_error_code = first_error_code or E_MISSING_BINARY
                    receipts.append(rec)
                    if fail_fast:
                        break
                    continue
                if run_bin is None:
                    rec = {
                        "oracle": oracle,
                        "ok": False,
                        "status": "missing_binary",
                        "error_code": E_MISSING_BINARY,
                        "message": "Required binary 'eshkol-run' not found for SymPy exact AD oracle.",
                        "searched": run_searched,
                        "elapsed_ms": 0.0,
                    }
                    counts["skipped"] += 1
                    first_error_code = first_error_code or E_MISSING_BINARY
                    receipts.append(rec)
                    continue
                cmd = [
                    sys.executable,
                    str(script),
                    "--eshkol-run",
                    str(run_bin),
                    "--lib-dir",
                    str(run_bin.parent),
                ]
                res = _run_subprocess(
                cmd,
                timeout_sec=timeout_sec,
                cwd=self.repo_root,
                env=self.discovery.runner_subprocess_env(),
            )
                if res["timed_out"]:
                    status, ok_flag, ecode = "timeout", False, E_TIMEOUT
                    counts["timed_out"] += 1
                elif res["exit_code"] == 0:
                    status, ok_flag, ecode = "pass", True, None
                    counts["passed"] += 1
                elif res["exit_code"] == 77:
                    status, ok_flag, ecode = "skip", True, None
                    counts["skipped"] += 1
                else:
                    status, ok_flag, ecode = "fail", False, E_ORACLE_FAILURE
                    counts["failed"] += 1
                if ecode and first_error_code is None:
                    first_error_code = ecode
                receipts.append({
                    "oracle": oracle,
                    "ok": ok_flag,
                    "status": status,
                    "command": cmd,
                    **({"error_code": ecode} if ecode else {}),
                    **res,
                })

            elif oracle == "rosette":
                script = self.repo_root / "scripts" / "run_rosette_oracle.sh"
                if not script.is_file():
                    rec = {
                        "oracle": oracle,
                        "ok": False,
                        "status": "missing_binary",
                        "error_code": E_MISSING_BINARY,
                        "message": f"Rosette oracle script not found at {script}.",
                        "elapsed_ms": 0.0,
                    }
                    counts["failed"] += 1
                    first_error_code = first_error_code or E_MISSING_BINARY
                    receipts.append(rec)
                    if fail_fast:
                        break
                    continue
                cmd = ["bash", str(script)]
                run_env = dict(self.env)
                if run_bin is not None:
                    run_env.setdefault("BUILD_DIR", str(run_bin.parent))
                res = _run_subprocess(cmd, timeout_sec=timeout_sec, cwd=self.repo_root, env=run_env)
                if res["timed_out"]:
                    status, ok_flag, ecode = "timeout", False, E_TIMEOUT
                    counts["timed_out"] += 1
                elif res["exit_code"] == 0:
                    status, ok_flag, ecode = "pass", True, None
                    counts["passed"] += 1
                elif res["exit_code"] == 77:
                    status, ok_flag, ecode = "skip", True, None
                    counts["skipped"] += 1
                else:
                    status, ok_flag, ecode = "fail", False, E_ORACLE_FAILURE
                    counts["failed"] += 1
                if ecode and first_error_code is None:
                    first_error_code = ecode
                receipts.append({
                    "oracle": oracle,
                    "ok": ok_flag,
                    "status": status,
                    "command": cmd,
                    **({"error_code": ecode} if ecode else {}),
                    **res,
                })

            elif oracle == "lean":
                lean_dir = (self.repo_root / "proofs" / "lean").resolve()
                if not lean_dir.is_dir():
                    rec = {
                        "oracle": oracle,
                        "ok": False,
                        "status": "fail",
                        "error_code": E_INVALID_ARGS,
                        "message": f"Lean proofs directory not found at {lean_dir}.",
                        "elapsed_ms": 0.0,
                    }
                    counts["failed"] += 1
                    first_error_code = first_error_code or E_INVALID_ARGS
                    receipts.append(rec)
                    if fail_fast:
                        break
                    continue

                if lean_files_arg:
                    targets: List[Path] = []
                    bad_file: Optional[str] = None
                    for lf in lean_files_arg:
                        cand = (lean_dir / lf).resolve()
                        if not str(cand).startswith(str(lean_dir) + os.sep) or not cand.is_file():
                            bad_file = lf
                            break
                        targets.append(cand)
                    if bad_file is not None:
                        rec = {
                            "oracle": oracle,
                            "ok": False,
                            "status": "fail",
                            "error_code": E_INVALID_ARGS,
                            "message": f"Lean proof file not found under proofs/lean/: {bad_file}",
                            "elapsed_ms": 0.0,
                        }
                        counts["failed"] += 1
                        first_error_code = first_error_code or E_INVALID_ARGS
                        receipts.append(rec)
                        if fail_fast:
                            break
                        continue
                else:
                    targets = sorted(lean_dir.glob("*.lean"))

                lean_bin = self._find_lean_bin()
                if lean_bin is None:
                    rec = {
                        "oracle": oracle,
                        "ok": False,
                        "status": "missing_binary",
                        "error_code": E_MISSING_BINARY,
                        "message": "Lean 4 executable ('lean') not found on PATH / ESHKOL_LEAN_BIN.",
                        "discovered_files": [p.name for p in targets],
                        "elapsed_ms": 0.0,
                    }
                    counts["skipped"] += 1
                    first_error_code = first_error_code or E_MISSING_BINARY
                    receipts.append(rec)
                    continue

                lean_start = time.monotonic()
                file_results: List[Dict[str, Any]] = []
                any_failed = False
                any_timeout = False
                for tf in targets:
                    remaining = max(MIN_TIMEOUT_SEC, timeout_sec - (time.monotonic() - lean_start))
                    r = _run_subprocess(
                        [str(lean_bin), str(tf)],
                        timeout_sec=remaining,
                        cwd=lean_dir,
                        env=self.env,
                    )
                    f_ok = (not r["timed_out"]) and (r["exit_code"] == 0)
                    file_results.append({
                        "file": tf.name,
                        "ok": f_ok,
                        "exit_code": r["exit_code"],
                        "timed_out": r["timed_out"],
                        "elapsed_ms": r["elapsed_ms"],
                        "stderr": r["stderr"],
                    })
                    if r["timed_out"]:
                        any_timeout = True
                        break
                    if not f_ok:
                        any_failed = True
                        if fail_fast:
                            break

                lean_ms = round((time.monotonic() - lean_start) * 1000.0, 2)
                if any_timeout:
                    status, ok_flag, ecode = "timeout", False, E_TIMEOUT
                    counts["timed_out"] += 1
                elif any_failed:
                    status, ok_flag, ecode = "fail", False, E_ORACLE_FAILURE
                    counts["failed"] += 1
                else:
                    status, ok_flag, ecode = "pass", True, None
                    counts["passed"] += 1
                if ecode and first_error_code is None:
                    first_error_code = ecode
                receipts.append({
                    "oracle": oracle,
                    "ok": ok_flag,
                    "status": status,
                    "lean_bin": str(lean_bin),
                    "files_checked": len(file_results),
                    "files": file_results,
                    "elapsed_ms": lean_ms,
                    **({"error_code": ecode} if ecode else {}),
                })

            if fail_fast and receipts and not receipts[-1].get("ok", False):
                break

        has_failure = counts["failed"] > 0 or counts["timed_out"] > 0
        if has_failure:
            verdict = "FAIL"
            overall_ok = False
        elif counts["skipped"] > 0 and counts["passed"] == 0:
            verdict = "SKIPPED"
            overall_ok = True
        elif counts["skipped"] > 0:
            verdict = "PARTIAL_SKIP"
            overall_ok = True
        else:
            verdict = "PASS"
            overall_ok = True

        unsupported_oracles = [
            str(r.get("oracle"))
            for r in receipts
            if r.get("status") == "missing_binary"
        ]
        if counts["timed_out"] > 0:
            receipt_status = "timeout"
        elif unsupported_oracles and counts["passed"] == 0 and counts["failed"] == len(unsupported_oracles):
            receipt_status = "unsupported_backend"
        elif has_failure:
            receipt_status = "diverged"
        elif unsupported_oracles:
            receipt_status = "unsupported_backend"
        else:
            receipt_status = "equivalent"

        selected_bins = self.discovery.selected_binaries()
        compiler_ver = self.discovery.probe_version(run_bin) if run_bin is not None else None
        comparison_receipt = build_backend_comparison_receipt(
            repo_root=self.repo_root,
            selected_binaries=selected_bins,
            backends=selected,
            source=None,
            compiler_version=compiler_ver,
            status=receipt_status,
            stdout_match=(not has_failure and not unsupported_oracles) if receipts else None,
            exit_code_match=(not has_failure and not unsupported_oracles) if receipts else None,
            unsupported_backends=unsupported_oracles,
            details={"verdict": verdict, "counts": counts},
        )

        out: Dict[str, Any] = {
            "ok": overall_ok,
            "verdict": verdict,
            "oracles": selected,
            "counts": counts,
            "receipts": receipts,
            "comparison_receipt": comparison_receipt,
            "elapsed_ms": round((time.monotonic() - suite_start) * 1000.0, 2),
        }
        if not overall_ok:
            out["error"] = "oracle_suite_failed"
            out["error_code"] = first_error_code or E_ORACLE_FAILURE
        return out

    def _resolve_allowed_mesh_hosts(self) -> List[str]:
        """Resolve allowlisted computer_mesh hosts without hardcoding private hostnames."""
        hosts: List[str] = list(DEFAULT_MESH_HOSTS)
        env_hosts = self.env.get("ESHKOL_MESH_HOSTS", "")
        if env_hosts.strip():
            for raw in env_hosts.split(","):
                name = raw.strip()
                if name and _RE_SAFE_HOST.match(name) and name not in hosts:
                    hosts.append(name)
            return hosts

        # Optional live discovery from `mesh nodes --json` if available on PATH.
        mesh_bin = shutil.which("mesh", path=self.env.get("PATH", ""))
        if mesh_bin:
            res = _run_subprocess(
                [mesh_bin, "nodes", "--json"],
                timeout_sec=3.0,
                cwd=self.repo_root,
                env=self.env,
            )
            if not res["timed_out"] and res["exit_code"] == 0 and res["stdout"].strip():
                try:
                    data = json.loads(res["stdout"])
                    items = data.get("nodes", data) if isinstance(data, dict) else data
                    if isinstance(items, list):
                        for item in items:
                            name = (
                                item.get("name") or item.get("id")
                                if isinstance(item, dict)
                                else (item if isinstance(item, str) else "")
                            )
                            if isinstance(name, str) and _RE_SAFE_HOST.match(name) and name not in hosts:
                                hosts.append(name)
                except ValueError:
                    pass
        return hosts

    def tool_eshkol_mesh_exec(self, args: Dict[str, Any]) -> Dict[str, Any]:
        host = args.get("host")
        allowed_hosts = self._resolve_allowed_mesh_hosts()
        if not isinstance(host, str) or not _RE_SAFE_HOST.match(host) or host not in allowed_hosts:
            return {
                "ok": False,
                "error": "invalid_argument",
                "error_code": E_INVALID_ARGS,
                "message": (
                    f"Host '{host}' is not allowlisted. Allowed hosts: {', '.join(allowed_hosts)}. "
                    "Configure additional enrolled hosts via ESHKOL_MESH_HOSTS or `mesh nodes`."
                ),
            }
        action = args.get("action")
        if action not in ALLOWED_MESH_ACTIONS:
            return {
                "ok": False,
                "error": "invalid_argument",
                "error_code": E_INVALID_ARGS,
                "message": f"Action '{action}' is not allowlisted. Allowed actions: {', '.join(ALLOWED_MESH_ACTIONS)}.",
            }

        timeout_s = _clamp_timeout(args.get("timeout_s"))
        try:
            max_memory_mb = int(args.get("max_memory_mb", DEFAULT_MESH_MEMORY_MB))
        except (TypeError, ValueError):
            return {
                "ok": False,
                "error": "invalid_argument",
                "error_code": E_INVALID_ARGS,
                "message": f"'max_memory_mb' must be an integer between {MIN_MESH_MEMORY_MB} and {MAX_MESH_MEMORY_MB}.",
            }
        max_memory_mb = max(MIN_MESH_MEMORY_MB, min(MAX_MESH_MEMORY_MB, max_memory_mb))
        dry_run = bool(args.get("dry_run", False))

        source = args.get("source")
        if action in ("eval", "vm_parity", "gpu_emit", "benchmark"):
            if not isinstance(source, str) or not source.strip():
                return {
                    "ok": False,
                    "error": "invalid_argument",
                    "error_code": E_INVALID_ARGS,
                    "message": f"'source' must be a non-empty string for action='{action}'.",
                }

        engine = str(args.get("engine") or "jit")
        if engine not in ("jit", "aot", "vm"):
            return {
                "ok": False,
                "error": "invalid_argument",
                "error_code": E_INVALID_ARGS,
                "message": f"Unsupported engine '{engine}'. Expected jit, aot, or vm.",
            }
        backend = str(args.get("backend") or "wgsl")
        if backend not in GPU_BACKEND_FLAGS:
            return {
                "ok": False,
                "error": "invalid_argument",
                "error_code": E_INVALID_ARGS,
                "message": f"Unsupported GPU backend '{backend}'.",
            }
        try:
            iterations = int(args.get("iterations", 3))
        except (TypeError, ValueError):
            return {
                "ok": False,
                "error": "invalid_argument",
                "error_code": E_INVALID_ARGS,
                "message": "'iterations' must be an integer.",
            }
        iterations = max(1, min(MAX_BENCHMARK_ITERATIONS, iterations))

        remote_repo_dir = str(args.get("remote_repo_dir") or "eshkol").strip()
        if not _RE_SAFE_REMOTE_PATH.match(remote_repo_dir) or ".." in remote_repo_dir:
            return {
                "ok": False,
                "error": "invalid_argument",
                "error_code": E_INVALID_ARGS,
                "message": "'remote_repo_dir' contains disallowed characters.",
            }

        timestamp_utc = datetime.now(timezone.utc).isoformat()
        limits = {"timeout_s": timeout_s, "max_memory_mb": max_memory_mb}

        # Build strict allowlisted command representation (never arbitrary user shell strings).
        if host == "local":
            planned_cmd: List[str] = ["local-dispatch", action]
            transport = "local"
        else:
            b64_src = base64.b64encode((source or "").encode("utf-8")).decode("ascii")
            if action == "probe":
                remote_argv = [
                    "uname -srm && command -v eshkol-run eshkol-vm-standalone eshkol-gpu-emit python3 || true"
                ]
            elif action == "compiler_version":
                remote_argv = ["eshkol-run --version"]
            elif action == "eval":
                if engine == "vm":
                    remote_argv = [
                        f"python3 -c 'import base64,os,subprocess,tempfile; "
                        f"f=tempfile.NamedTemporaryFile(suffix=\".esk\",delete=False); "
                        f"f.write(base64.b64decode(\"{b64_src}\")); f.close(); "
                        f"e=dict(os.environ, ESHKOL_VM_NO_DISASM=\"1\"); "
                        f"raise SystemExit(subprocess.call([\"eshkol-vm-standalone\", f.name], env=e))'"
                    ]
                else:
                    remote_argv = [
                        f"python3 -c 'import base64,subprocess,tempfile; "
                        f"f=tempfile.NamedTemporaryFile(suffix=\".esk\",delete=False); "
                        f"f.write(base64.b64decode(\"{b64_src}\")); f.close(); "
                        f"raise SystemExit(subprocess.call([\"eshkol-run\", \"-r\", f.name]))'"
                    ]
            elif action == "vm_parity":
                remote_argv = [
                    f"python3 -c 'import base64,json,os,subprocess,tempfile; "
                    f"f=tempfile.NamedTemporaryFile(suffix=\".esk\",delete=False); "
                    f"f.write(base64.b64decode(\"{b64_src}\")); f.close(); "
                    f"a=subprocess.run([\"eshkol-run\",\"-r\",f.name],capture_output=True,text=True); "
                    f"e=dict(os.environ, ESHKOL_VM_NO_DISASM=\"1\"); "
                    f"b=subprocess.run([\"eshkol-vm-standalone\",f.name],capture_output=True,text=True,env=e); "
                    f"print(json.dumps({{\"parity\": a.stdout==b.stdout and a.returncode==b.returncode, "
                    f"\"native_rc\": a.returncode, \"vm_rc\": b.returncode}}))'"
                ]
            elif action == "gpu_emit":
                cli_flag, _, _ = GPU_BACKEND_FLAGS[backend]
                remote_argv = [
                    f"python3 -c 'import base64,subprocess,tempfile; "
                    f"f=tempfile.NamedTemporaryFile(suffix=\".esk\",delete=False); "
                    f"f.write(base64.b64decode(\"{b64_src}\")); f.close(); "
                    f"raise SystemExit(subprocess.call([\"eshkol-gpu-emit\", \"{cli_flag}\", f.name]))'"
                ]
            else:  # benchmark
                remote_argv = [
                    f"python3 -c 'import base64,json,subprocess,tempfile,time; "
                    f"f=tempfile.NamedTemporaryFile(suffix=\".esk\",delete=False); "
                    f"f.write(base64.b64decode(\"{b64_src}\")); f.close(); "
                    f"ts=[]; "
                    f"[ts.append((lambda t0:(subprocess.run([\"eshkol-run\",\"-r\",f.name],capture_output=True),round((time.monotonic()-t0)*1000,2))[1])(time.monotonic())) for _ in range({iterations})]; "
                    f"print(json.dumps({{\"iterations\": {iterations}, \"timings_ms\": ts}}))'"
                ]
            planned_cmd = [
                "ssh",
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=5",
                host,
                *remote_argv,
            ]
            transport = "ssh"

        provenance: Dict[str, Any] = {
            "host": host,
            "local_hostname": socket.gethostname(),
            "local_platform": platform.platform(),
            "transport": transport,
            "timestamp_utc": timestamp_utc,
            "limits": limits,
            "remote_repo_dir": remote_repo_dir if host != "local" else str(self.repo_root),
        }

        if dry_run:
            return {
                "ok": True,
                "dry_run": True,
                "host": host,
                "action": action,
                "planned_command": planned_cmd,
                "provenance": provenance,
            }

        start = time.monotonic()
        if host == "local":
            if action == "probe":
                info = self.tool_eshkol_toolchain_info({})
                mesh_cli = shutil.which("mesh", path=self.env.get("PATH", ""))
                result_data: Dict[str, Any] = {
                    "ok": True,
                    "hostname": socket.gethostname(),
                    "platform": platform.platform(),
                    "machine": platform.machine(),
                    "cpu_count": os.cpu_count(),
                    "python_version": platform.python_version(),
                    "mesh_cli": mesh_cli,
                    "binaries": info.get("binaries", {}),
                }
            elif action == "compiler_version":
                run_bin, searched = self.discovery.find_eshkol_run()
                if run_bin is None:
                    err = _binary_not_found_error("eshkol-run", searched)
                    err["provenance"] = provenance
                    return err
                res = _run_subprocess(
                    [str(run_bin), "--version"],
                    timeout_sec=timeout_s,
                    cwd=self.repo_root,
                    env=self.env,
                    sandbox=True,
                    max_memory_mb=max_memory_mb,
                )
                ok = (not res["timed_out"]) and (res["exit_code"] == 0)
                result_data = {
                    "ok": ok,
                    "binary": str(run_bin),
                    "version": (res["stdout"] or res["stderr"]).strip(),
                    **res,
                }
            elif action == "eval":
                result_data = self.tool_eshkol_eval({
                    "source": source,
                    "mode": engine,
                    "timeout_sec": timeout_s,
                })
            elif action == "vm_parity":
                result_data = self.tool_eshkol_vm_parity({
                    "source": source,
                    "timeout_sec": timeout_s,
                })
            elif action == "gpu_emit":
                result_data = self.tool_eshkol_gpu_emit({
                    "source": source,
                    "backend": backend,
                    "timeout_sec": timeout_s,
                })
            else:  # benchmark
                result_data = self.tool_eshkol_benchmark({
                    "source": source,
                    "iterations": iterations,
                    "timeout_sec": timeout_s,
                })

            out_ok = bool(result_data.get("ok", False))
            payload: Dict[str, Any] = {
                "ok": out_ok,
                "dry_run": False,
                "host": host,
                "action": action,
                "provenance": provenance,
                "result": result_data,
                "elapsed_ms": round((time.monotonic() - start) * 1000.0, 2),
            }
            if not out_ok:
                payload["error"] = result_data.get("error") or "mesh_exec_failed"
                if result_data.get("error_code"):
                    payload["error_code"] = result_data["error_code"]
            return payload

        # Remote host execution over allowlisted SSH command.
        ssh_bin = shutil.which("ssh", path=self.env.get("PATH", ""))
        if not ssh_bin:
            err = _binary_not_found_error("ssh", ["PATH:ssh"])
            err["host"] = host
            err["action"] = action
            err["provenance"] = provenance
            return err

        planned_cmd[0] = ssh_bin
        res = _run_subprocess(
            planned_cmd,
            timeout_sec=timeout_s,
            cwd=self.repo_root,
            env=self.env,
        )
        ok = (not res["timed_out"]) and (res["exit_code"] == 0)
        payload = {
            "ok": ok,
            "dry_run": False,
            "host": host,
            "action": action,
            "planned_command": planned_cmd,
            "provenance": provenance,
            "result": res,
            "elapsed_ms": round((time.monotonic() - start) * 1000.0, 2),
        }
        if not ok:
            payload["error"] = "timeout" if res["timed_out"] else "remote_exec_failed"
            payload["error_code"] = E_TIMEOUT if res["timed_out"] else E_ORACLE_FAILURE
        return payload

    def _analyze_backend_pass(self, pass_path: Path) -> Dict[str, Any]:
        text = pass_path.read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines()
        case_tokens = re.findall(r"\bcase\s+([A-Z][A-Z0-9_]{2,})\s*:", text)
        fn_names = re.findall(
            r"(?:llvm::Value\s*\*|void|bool|int|double|size_t)\s+([A-Za-z_][A-Za-z0-9_:]{2,})\s*\(",
            text,
        )
        branch_count = len(re.findall(r"\b(?:if|switch|case)\b", text))

        lower_name = pass_path.name.lower()
        lower_text = text.lower()
        scores: Dict[str, int] = {
            "ad_higher_order": (
                (5 if "autodiff" in lower_name else 0)
                + lower_text.count("dual")
                + lower_text.count("tape")
                + lower_text.count("derivative")
                + lower_text.count("gradient")
            ),
            "oalr_closures": (
                (5 if ("memory" in lower_name or "function" in lower_name or "binding" in lower_name) else 0)
                + lower_text.count("arena")
                + lower_text.count("closure")
                + lower_text.count("escape")
                + lower_text.count("capture")
            ),
            "r7rs_continuations": (
                (5 if "control_flow" in lower_name else 0)
                + lower_text.count("call/cc")
                + lower_text.count("continuation")
                + lower_text.count("dynamic-wind")
                + lower_text.count("guard")
            ),
            "tensor_broadcast": (
                (5 if ("tensor" in lower_name or "blas" in lower_name or "gpu" in lower_name) else 0)
                + lower_text.count("tensor")
                + lower_text.count("broadcast")
                + lower_text.count("matmul")
                + lower_text.count("stride")
            ),
            "sf64_numerics": (
                (5 if ("arithmetic" in lower_name or "complex" in lower_name) else 0)
                + lower_text.count("rational")
                + lower_text.count("bignum")
                + lower_text.count("complex")
                + lower_text.count("exact")
            ),
            "vm_tail_calls": (
                (5 if ("vm" in lower_name or "call_apply" in lower_name) else 0)
                + lower_text.count("tail")
                + lower_text.count("op_call")
                + lower_text.count("bytecode")
                + lower_text.count("stack")
            ),
        }
        inferred = max(scores.items(), key=lambda kv: (kv[1], kv[0]))[0]
        if scores[inferred] == 0:
            inferred = "vm_tail_calls"

        # Deduplicated top trigger patterns.
        triggers: List[str] = []
        for tok in case_tokens + fn_names:
            if tok not in triggers:
                triggers.append(tok)
            if len(triggers) >= 24:
                break

        return {
            "pass_file": str(pass_path.relative_to(self.repo_root).as_posix()),
            "line_count": len(lines),
            "branch_count": branch_count,
            "case_label_count": len(case_tokens),
            "extracted_triggers": triggers,
            "domain_scores": scores,
            "inferred_domain": inferred,
        }

    def _synthesize_frontier_candidates(
        self,
        domain: str,
        count: int,
        seed: int,
        triggers: List[str],
    ) -> List[Dict[str, Any]]:
        rng = random.Random(seed)
        candidates: List[Dict[str, Any]] = []
        trig_subset = triggers[:4]

        for idx in range(count):
            a = rng.randint(2, 9)
            b = rng.randint(1, 7)
            c = rng.randint(2, 5)
            x0 = round(rng.uniform(0.5, 2.5), 2)

            if domain == "ad_higher_order":
                templates = [
                    (
                        "nested_derivative_composition",
                        f"(define (f x) (+ (* {a} x x x) (* {b} x x) (* {c} x) 1))\n"
                        f"(define df (derivative f))\n"
                        f"(define d2f (derivative df))\n"
                        f"(display (list (f {x0}) (df {x0}) (d2f {x0})))\n(newline)\n",
                    ),
                    (
                        "closure_captured_ad",
                        f"(define (make-poly k) (lambda (x) (+ (* k x x) (* {b} x) {c})))\n"
                        f"(define g (make-poly {a}))\n"
                        f"(define dg (derivative g))\n"
                        f"(display (+ (g {x0}) (dg {x0})))\n(newline)\n",
                    ),
                    (
                        "branching_ad_piecewise",
                        f"(define (h x) (if (> x 0.0) (* {a} x x) (* (- {b}) x x x)))\n"
                        f"(display (list ((derivative h) {x0}) ((derivative h) (- {x0}))))\n(newline)\n",
                    ),
                    (
                        "product_chain_ad",
                        f"(define (p x) (* (+ (* {a} x) {b}) (+ (* x x) {c})))\n"
                        f"(display ((derivative p) {x0}))\n(newline)\n",
                    ),
                ]
            elif domain == "oalr_closures":
                templates = [
                    (
                        "escaping_closure_chain",
                        f"(define (make-adder k) (lambda (y) (+ k y)))\n"
                        f"(define (compose f g) (lambda (x) (f (g x))))\n"
                        f"(define h (compose (make-adder {a}) (make-adder {b})))\n"
                        f"(display (h {c}))\n(newline)\n",
                    ),
                    (
                        "arena_list_closure_capture",
                        f"(define (build-closures n acc)\n"
                        f"  (if (= n 0) acc\n"
                        f"      (build-closures (- n 1) (cons (lambda (x) (+ x n {a})) acc))))\n"
                        f"(define fs (build-closures {c + 2} '()))\n"
                        f"(display (map (lambda (f) (f {b})) fs))\n(newline)\n",
                    ),
                    (
                        "mutable_capture_counter",
                        f"(define (make-counter start step)\n"
                        f"  (let ((v start))\n"
                        f"    (lambda () (set! v (+ v step)) v)))\n"
                        f"(define ctr (make-counter {a} {b}))\n"
                        f"(display (list (ctr) (ctr) (ctr)))\n(newline)\n",
                    ),
                    (
                        "nested_letrec_escape",
                        f"(define (make-pair-ops k)\n"
                        f"  (letrec ((inc (lambda (x) (+ x k)))\n"
                        f"           (dbl (lambda (x) (inc (inc x)))))\n"
                        f"    (cons inc dbl)))\n"
                        f"(define ops (make-pair-ops {a}))\n"
                        f"(display (+ ((car ops) {b}) ((cdr ops) {c})))\n(newline)\n",
                    ),
                ]
            elif domain == "r7rs_continuations":
                templates = [
                    (
                        "callcc_early_exit",
                        f"(define (search-sum xs limit)\n"
                        f"  (call/cc (lambda (exit)\n"
                        f"    (let loop ((rest xs) (acc 0))\n"
                        f"      (cond ((null? rest) acc)\n"
                        f"            ((> (+ acc (car rest)) limit) (exit (- acc)))\n"
                        f"            (else (loop (cdr rest) (+ acc (car rest)))))))))\n"
                        f"(display (search-sum (list {a} {b} {c} 20 30) {a + b + 1}))\n(newline)\n",
                    ),
                    (
                        "nested_callcc_compose",
                        f"(define res (+ {a} (call/cc (lambda (k1)\n"
                        f"  (* {b} (call/cc (lambda (k2) (k1 (+ {c} (k2 {a}))))))))))\n"
                        f"(display res)\n(newline)\n",
                    ),
                    (
                        "dynamic_wind_unwind",
                        f"(define log '())\n"
                        f"(define v (call/cc (lambda (esc)\n"
                        f"  (dynamic-wind\n"
                        f"    (lambda () (set! log (cons 'in log)))\n"
                        f"    (lambda () (esc (+ {a} {b})))\n"
                        f"    (lambda () (set! log (cons 'out log)))))))\n"
                        f"(display (list v (length log)))\n(newline)\n",
                    ),
                    (
                        "exception_guard_recovery",
                        f"(define r (guard (exn ((number? exn) (+ exn {a})) (else -1))\n"
                        f"  (if (> {a} 0) (raise {b}) {c})))\n"
                        f"(display r)\n(newline)\n",
                    ),
                ]
            elif domain == "tensor_broadcast":
                templates = [
                    (
                        "vector_dot_and_scale",
                        f"(define v1 (vector {a}.0 {b}.0 {c}.0))\n"
                        f"(define v2 (vector {b}.0 {c}.0 {a}.0))\n"
                        f"(define (dot u w)\n"
                        f"  (let loop ((i 0) (acc 0.0))\n"
                        f"    (if (= i (vector-length u)) acc\n"
                        f"        (loop (+ i 1) (+ acc (* (vector-ref u i) (vector-ref w i)))))))\n"
                        f"(display (dot v1 v2))\n(newline)\n",
                    ),
                    (
                        "matrix_row_broadcast_sum",
                        f"(define rows (list (vector {a} {b} {c}) (vector {b} {c} {a})))\n"
                        f"(define bias (vector 1 2 3))\n"
                        f"(define (add-row r b)\n"
                        f"  (let ((n (vector-length r)) (out (make-vector (vector-length r) 0)))\n"
                        f"    (let loop ((i 0))\n"
                        f"      (if (= i n) out\n"
                        f"          (begin (vector-set! out i (+ (vector-ref r i) (vector-ref b i))) (loop (+ i 1)))))))\n"
                        f"(display (map (lambda (r) (vector-ref (add-row r bias) 1)) rows))\n(newline)\n",
                    ),
                    (
                        "prefix_scan_vector",
                        f"(define v (vector {a} {b} {c} {a + b}))\n"
                        f"(let loop ((i 1))\n"
                        f"  (when (< i (vector-length v))\n"
                        f"    (vector-set! v i (+ (vector-ref v (- i 1)) (vector-ref v i)))\n"
                        f"    (loop (+ i 1))))\n"
                        f"(display (vector-ref v 3))\n(newline)\n",
                    ),
                    (
                        "tensor_reshape_reduce",
                        f"(define data (list {a} {b} {c} (+ {a} 1) (+ {b} 1) (+ {c} 1)))\n"
                        f"(define (sum-sq xs) (apply + (map (lambda (z) (* z z)) xs)))\n"
                        f"(display (sum-sq data))\n(newline)\n",
                    ),
                ]
            elif domain == "sf64_numerics":
                templates = [
                    (
                        "exact_rational_cancellation",
                        f"(define r (+ (/ {a} {b + 1}) (/ {c} {a + 2}) (- (/ {a} {b + 1}))))\n"
                        f"(display r)\n(newline)\n",
                    ),
                    (
                        "mixed_exact_inexact_tower",
                        f"(define e (+ (* {a} {b}) (/ {c} 2)))\n"
                        f"(define f (+ e 0.25))\n"
                        f"(display (list (exact? e) (inexact? f) f))\n(newline)\n",
                    ),
                    (
                        "compensated_horner_eval",
                        f"(define (horner coeffs x)\n"
                        f"  (let loop ((cs coeffs) (acc 0.0))\n"
                        f"    (if (null? cs) acc (loop (cdr cs) (+ (* acc x) (car cs))))))\n"
                        f"(display (horner (list {a}.0 (- {b}.0) {c}.0 1.0) {x0}))\n(newline)\n",
                    ),
                    (
                        "integer_overflow_boundary",
                        f"(define (pow-int base exp)\n"
                        f"  (let loop ((e exp) (acc 1))\n"
                        f"    (if (= e 0) acc (loop (- e 1) (* acc base)))))\n"
                        f"(display (pow-int {a + 1} {c + 4}))\n(newline)\n",
                    ),
                ]
            else:  # vm_tail_calls
                templates = [
                    (
                        "mutual_tco_even_odd",
                        f"(define (my-even? n) (if (= n 0) #t (my-odd? (- n 1))))\n"
                        f"(define (my-odd? n) (if (= n 0) #f (my-even? (- n 1))))\n"
                        f"(display (list (my-even? {a * 100}) (my-odd? {b * 100 + 1})))\n(newline)\n",
                    ),
                    (
                        "deep_accumulator_tco",
                        f"(define (sum-down n acc)\n"
                        f"  (if (= n 0) acc (sum-down (- n 1) (+ acc n))))\n"
                        f"(display (sum-down {a * 200} {b}))\n(newline)\n",
                    ),
                    (
                        "higher_order_tail_dispatch",
                        f"(define (trampoline f n x)\n"
                        f"  (if (= n 0) x (trampoline f (- n 1) (f x))))\n"
                        f"(display (trampoline (lambda (v) (+ v {c})) {a * 50} {b}))\n(newline)\n",
                    ),
                    (
                        "varargs_tail_apply",
                        f"(define (foldl-tail fn init xs)\n"
                        f"  (if (null? xs) init (foldl-tail fn (fn init (car xs)) (cdr xs))))\n"
                        f"(display (foldl-tail + 0 (list {a} {b} {c} {a + b} {b + c})))\n(newline)\n",
                    ),
                ]

            strat, src = templates[idx % len(templates)]
            cand_sha = hashlib.sha256(src.encode("utf-8")).hexdigest()
            candidates.append({
                "id": f"{domain}_{seed}_{idx}",
                "domain": domain,
                "strategy": strat,
                "triggers_targeted": trig_subset,
                "source": src,
                "sha256": cand_sha,
            })
        return candidates

    def tool_eshkol_frontier_propose(self, args: Dict[str, Any]) -> Dict[str, Any]:
        pass_file_arg = args.get("pass_file")
        domain_arg = args.get("domain")
        if domain_arg is not None and domain_arg not in ALLOWED_FRONTIER_DOMAINS:
            return {
                "ok": False,
                "error": "invalid_argument",
                "error_code": E_INVALID_ARGS,
                "message": f"Unsupported domain '{domain_arg}'. Allowed: {', '.join(ALLOWED_FRONTIER_DOMAINS)}.",
            }
        try:
            count = int(args.get("count", 4))
        except (TypeError, ValueError):
            return {
                "ok": False,
                "error": "invalid_argument",
                "error_code": E_INVALID_ARGS,
                "message": f"'count' must be an integer 1..{MAX_FRONTIER_CANDIDATES}.",
            }
        if count < 1 or count > MAX_FRONTIER_CANDIDATES:
            return {
                "ok": False,
                "error": "invalid_argument",
                "error_code": E_INVALID_ARGS,
                "message": f"'count' must be between 1 and {MAX_FRONTIER_CANDIDATES}.",
            }
        try:
            seed = int(args.get("seed", 42))
        except (TypeError, ValueError):
            return {
                "ok": False,
                "error": "invalid_argument",
                "error_code": E_INVALID_ARGS,
                "message": "'seed' must be an integer.",
            }
        run_emi = bool(args.get("run_emi", False))
        verify_mode = str(args.get("verify") or "none")
        if verify_mode not in ("none", "eval", "vm_parity"):
            return {
                "ok": False,
                "error": "invalid_argument",
                "error_code": E_INVALID_ARGS,
                "message": "'verify' must be one of none, eval, vm_parity.",
            }
        timeout_sec = _clamp_timeout(args.get("timeout_sec"))

        pass_analysis: Optional[Dict[str, Any]] = None
        extracted_triggers: List[str] = []
        if pass_file_arg is not None:
            if not isinstance(pass_file_arg, str) or not pass_file_arg.strip():
                return {
                    "ok": False,
                    "error": "invalid_argument",
                    "error_code": E_INVALID_ARGS,
                    "message": "'pass_file' must be a non-empty path string.",
                }
            cand_path = Path(pass_file_arg.strip()).expanduser()
            resolved = cand_path.resolve() if cand_path.is_absolute() else (self.repo_root / cand_path).resolve()
            backend_root = (self.repo_root / "lib" / "backend").resolve()
            if not str(resolved).startswith(str(backend_root) + os.sep):
                return {
                    "ok": False,
                    "error": "path_not_allowed",
                    "error_code": E_INVALID_ARGS,
                    "message": "'pass_file' must resolve inside lib/backend/.",
                }
            if not resolved.is_file():
                return {
                    "ok": False,
                    "error": "file_not_found",
                    "error_code": E_INVALID_ARGS,
                    "message": f"Compiler pass file not found: {resolved}",
                }
            pass_analysis = self._analyze_backend_pass(resolved)
            extracted_triggers = list(pass_analysis["extracted_triggers"])

        domain = str(domain_arg or (pass_analysis["inferred_domain"] if pass_analysis else "ad_higher_order"))
        candidates = self._synthesize_frontier_candidates(domain, count, seed, extracted_triggers)

        emi_mutators = (
            ("orion", mutate_orion),
            ("athena", mutate_athena),
            ("hermes", mutate_hermes),
        )
        verified_count = 0
        divergences_found = 0
        for idx, cand in enumerate(candidates):
            if run_emi:
                m_name, m_fn = emi_mutators[idx % len(emi_mutators)]
                try:
                    m_res = m_fn(cand["source"], seed=seed + idx)
                    cand["emi_variant"] = {
                        "strategy": m_name,
                        "mutated_source": m_res.mutated_source,
                        "mutations_applied": m_res.mutations_applied,
                    }
                except Exception as exc:
                    cand["emi_variant"] = {
                        "strategy": m_name,
                        "error": str(exc),
                    }

            if verify_mode == "eval":
                v_res = self.tool_eshkol_eval({
                    "source": cand["source"],
                    "mode": "jit",
                    "timeout_sec": timeout_sec,
                })
                cand["verification"] = v_res
                verified_count += 1
                if not v_res.get("ok", False):
                    divergences_found += 1
            elif verify_mode == "vm_parity":
                v_res = self.tool_eshkol_vm_parity({
                    "source": cand["source"],
                    "timeout_sec": timeout_sec,
                })
                cand["verification"] = v_res
                verified_count += 1
                if not v_res.get("parity", False):
                    divergences_found += 1

        return {
            "ok": True,
            "domain": domain,
            "seed": seed,
            "pass_analysis": pass_analysis,
            "candidates": candidates,
            "summary": {
                "total_candidates": len(candidates),
                "emi_enabled": run_emi,
                "verify_mode": verify_mode,
                "verified_count": verified_count,
                "divergences_found": divergences_found,
            },
        }

    # ------------------------------------------------------------------
    # v2.3 Predictive Compiler World-Model & Active-Inference Tools
    # ------------------------------------------------------------------

    def _world_model_calibrator(
        self,
        args: Dict[str, Any],
        *,
        alpha: float = 0.1,
    ) -> WorldModelCalibrator:
        custom = args.get("world_model_path")
        if isinstance(custom, str) and custom.strip():
            path = Path(custom.strip()).expanduser()
        else:
            path = self.repo_root / ".icc" / "ratchet" / "world_model_predictions.jsonl"
        return WorldModelCalibrator(path, alpha=alpha)

    def tool_eshkol_predict_impact(self, args: Dict[str, Any]) -> Dict[str, Any]:
        changed = args.get("changed_paths")
        if not isinstance(changed, list):
            return {
                "ok": False,
                "error": "invalid_args",
                "error_code": E_INVALID_ARGS,
                "message": "changed_paths must be a list of repository-relative file paths.",
            }
        query_icc = bool(args.get("query_icc", False))
        log_pred = bool(args.get("log_prediction", True))
        icc_bin: Optional[str] = None
        if query_icc:
            found_icc, _ = self.locator.find_icc()
            icc_bin = str(found_icc) if found_icc is not None else None
        calibrator = self._world_model_calibrator(args) if log_pred else None
        return predict_impact(
            [str(p) for p in changed],
            repo_root=self.repo_root,
            icc_bin=icc_bin,
            query_icc=query_icc,
            calibrator=calibrator,
        )

    def tool_eshkol_predict_abstract(self, args: Dict[str, Any]) -> Dict[str, Any]:
        source = args.get("source")
        if not isinstance(source, str) or not source.strip():
            return {
                "ok": False,
                "error": "invalid_args",
                "error_code": E_INVALID_ARGS,
                "message": "source must be a non-empty Eshkol S-expression string.",
            }
        raw_bounds = args.get("env_bounds")
        env_bounds: Optional[Dict[str, Tuple[float, float]]] = None
        if isinstance(raw_bounds, dict):
            env_bounds = {}
            for k, v in raw_bounds.items():
                if isinstance(v, (list, tuple)) and len(v) == 2:
                    env_bounds[str(k)] = (float(v[0]), float(v[1]))
                elif isinstance(v, (int, float)):
                    env_bounds[str(k)] = (float(v), float(v))
        max_depth = int(args.get("max_call_depth", 12))
        return abstract_interpret(source, env_bounds=env_bounds, max_call_depth=max_depth)

    def tool_eshkol_predict_perf(self, args: Dict[str, Any]) -> Dict[str, Any]:
        probes = args.get("probes")
        target_ns = args.get("target_ns")
        if not isinstance(probes, list) or not isinstance(target_ns, list):
            return {
                "ok": False,
                "error": "invalid_args",
                "error_code": E_INVALID_ARGS,
                "message": "probes and target_ns must both be arrays.",
            }
        alpha = float(args.get("alpha", 0.1))
        if not (0.0 < alpha < 1.0):
            return {
                "ok": False,
                "error": "invalid_args",
                "error_code": E_INVALID_ARGS,
                "message": f"alpha must be in (0, 1), got {alpha}",
            }
        log_pred = bool(args.get("log_prediction", True))
        calibrator = self._world_model_calibrator(args, alpha=alpha) if log_pred else None
        res = predict_perf(
            probes,
            [float(n) for n in target_ns],
            alpha=alpha,
            delta_mean=float(args["delta_mean"]) if args.get("delta_mean") is not None else None,
            elo_delta=float(args["elo_delta"]) if args.get("elo_delta") is not None else None,
            variance=float(args.get("variance", 0.04)),
            gate_alpha=float(args.get("gate_alpha", 0.01)),
            calibrator=calibrator,
        )
        if not res.get("ok"):
            res["error_code"] = E_INVALID_ARGS
        return res

    def tool_eshkol_predict_sensitivity(self, args: Dict[str, Any]) -> Dict[str, Any]:
        params = args.get("params")
        if not isinstance(params, dict) or not params:
            return {
                "ok": False,
                "error": "invalid_args",
                "error_code": E_INVALID_ARGS,
                "message": "params must be a non-empty object of numeric parameters.",
            }
        bounds_raw = args.get("bounds")
        bounds: Optional[Dict[str, Tuple[float, float]]] = None
        if isinstance(bounds_raw, dict):
            bounds = {}
            for k, v in bounds_raw.items():
                if isinstance(v, (list, tuple)) and len(v) == 2:
                    bounds[str(k)] = (float(v[0]), float(v[1]))
        weights_raw = args.get("weights")
        weights = {str(k): float(v) for k, v in weights_raw.items()} if isinstance(weights_raw, dict) else None
        trust_radius = float(args.get("trust_radius", 0.25))
        return predict_sensitivity(
            {str(k): float(v) for k, v in params.items()},
            bounds=bounds,
            weights=weights,
            trust_radius=trust_radius,
        )

    def tool_eshkol_predict_counterfactual(self, args: Dict[str, Any]) -> Dict[str, Any]:
        kind = args.get("intervention_kind")
        if not isinstance(kind, str) or not kind.strip():
            return {
                "ok": False,
                "error": "invalid_args",
                "error_code": E_INVALID_ARGS,
                "message": "intervention_kind is required.",
            }
        log_pred = bool(args.get("log_prediction", True))
        calibrator = self._world_model_calibrator(args) if log_pred else None
        res = predict_counterfactual(
            kind,
            baseline_paths=[str(p) for p in (args.get("baseline_paths") or [])],
            intervention_paths=[str(p) for p in (args.get("intervention_paths") or [])],
            baseline_metrics=args.get("baseline_metrics") if isinstance(args.get("baseline_metrics"), dict) else None,
            historical_nogood_count=int(args.get("historical_nogood_count", 0)),
            repo_root=self.repo_root,
            calibrator=calibrator,
        )
        if not res.get("ok"):
            res["error_code"] = E_INVALID_ARGS
        return res

    def tool_eshkol_predict_next_experiment(self, args: Dict[str, Any]) -> Dict[str, Any]:
        candidates = args.get("candidates")
        metric_history = args.get("metric_history")
        if not candidates and not metric_history and not args.get("ledger_path"):
            return {
                "ok": False,
                "error": "invalid_args",
                "error_code": E_INVALID_ARGS,
                "message": "Provide 'candidates' for EIG experiment ranking and/or 'metric_history'/'ledger_path' for trajectory forecasting.",
            }

        archive_path_raw = args.get("archive_path")
        archive_path = (
            Path(str(archive_path_raw)).expanduser()
            if isinstance(archive_path_raw, str) and archive_path_raw.strip()
            else (self.repo_root / ".icc" / "ratchet" / "cma_mae_archive.json")
        )
        archive = CMAMAEArchive.load(archive_path) if archive_path.is_file() else CMAMAEArchive()
        calibrator = self._world_model_calibrator(args)

        out: Dict[str, Any] = {"ok": True}
        if isinstance(candidates, list) and candidates:
            exp_res = predict_next_experiment(
                candidates,
                archive=archive,
                calibrator=calibrator,
                weakness_scores=args.get("weakness_scores") if isinstance(args.get("weakness_scores"), dict) else None,
                nogood_subsystems=[str(s) for s in (args.get("nogood_subsystems") or [])],
            )
            if not exp_res.get("ok"):
                exp_res["error_code"] = E_INVALID_ARGS
                return exp_res
            out["experiment_plan"] = exp_res

        ledger_path_raw = args.get("ledger_path")
        ledger_path = (
            Path(str(ledger_path_raw)).expanduser()
            if isinstance(ledger_path_raw, str) and ledger_path_raw.strip()
            else (self.repo_root / ".icc" / "ratchet" / "continuity_ledger.jsonl")
        )
        if isinstance(metric_history, dict) or ledger_path.is_file():
            out["trajectory_forecast"] = predict_trajectory(
                metric_history if isinstance(metric_history, dict) else None,
                ledger_path=ledger_path if ledger_path.is_file() else None,
                horizon=int(args.get("horizon", 5)),
                thresholds=args.get("thresholds") if isinstance(args.get("thresholds"), dict) else None,
            )

        return out

    def tool_eshkol_world_model(self, args: Dict[str, Any]) -> Dict[str, Any]:
        action = str(args.get("action") or "status").strip().lower()
        alpha = float(args.get("alpha", 0.1))
        calibrator = self._world_model_calibrator(args, alpha=alpha)

        if action == "status":
            return calibrator.calibration_summary()

        if action == "log_prediction":
            predictor = str(args.get("predictor") or "custom").strip()
            pid = calibrator.log_prediction(
                predictor=predictor,
                predicted_point=args.get("predicted_point"),
                predicted_lo=args.get("predicted_lo"),
                predicted_hi=args.get("predicted_hi"),
                predicted_prob=args.get("predicted_prob"),
                alpha=alpha,
            )
            return {
                "ok": True,
                "action": "log_prediction",
                "prediction_id": pid,
                "calibration": calibrator.calibration_summary(),
            }

        if action == "record_outcome":
            pid = args.get("prediction_id")
            if not isinstance(pid, str) or not pid.strip():
                return {
                    "ok": False,
                    "error": "invalid_args",
                    "error_code": E_INVALID_ARGS,
                    "message": "prediction_id is required for action='record_outcome'.",
                }
            res = calibrator.record_outcome(
                pid.strip(),
                observed_value=args.get("observed_value"),
                observed_event=args.get("observed_event"),
                notes=str(args.get("notes") or ""),
            )
            if not res.get("ok"):
                res["error_code"] = E_INVALID_ARGS
            return res

        return {
            "ok": False,
            "error": "invalid_args",
            "error_code": E_INVALID_ARGS,
            "message": f"Unsupported action={action!r}. Must be 'status', 'log_prediction', or 'record_outcome'.",
        }

    def tool_eshkol_compile_intent(self, args: Dict[str, Any]) -> Dict[str, Any]:
        intent_payload: Dict[str, Any] = {
            "goal": args.get("goal"),
            "domain": args.get("domain"),
            "effect_caps": args.get("effect_caps"),
            "linearity": args.get("linearity", "affine"),
            "budget": args.get("budget"),
        }
        for opt_key in ("code", "touched_files", "pre_conditions", "post_conditions"):
            if opt_key in args and args[opt_key] is not None:
                intent_payload[opt_key] = args[opt_key]

        dry_run = bool(args.get("dry_run", True))
        bypass_cache = bool(args.get("bypass_cache", False))
        require_pinned_tcb = bool(args.get("require_pinned_tcb", False))
        check_icc_doctor = bool(args.get("check_icc_doctor", False))
        timeout_s = float(args.get("timeout_s", 15.0))

        result = compile_intent(
            intent_payload,
            repo_root=self.repo_root,
            tcb_manifest_path=args.get("tcb_manifest_path"),
            require_pinned_tcb=require_pinned_tcb,
            ledger_path=args.get("ledger_path"),
            merkle_cache_path=args.get("merkle_cache_path"),
            feedback_path=args.get("feedback_path"),
            check_icc_doctor=check_icc_doctor,
            allowed_effect_caps=args.get("allowed_effect_caps"),
            bypass_cache=bypass_cache,
            timeout_s=timeout_s,
        )
        result["dry_run"] = dry_run

        # Optional post-compilation execution when caller sets dry_run=False and code is present
        if (
            result.get("ok")
            and not dry_run
            and isinstance(args.get("code"), str)
            and args["code"].strip()
            and result.get("strategy") in ("execute_sandbox", "execute_native")
        ):
            budget_timeout = float((result.get("ir") or {}).get("budget", {}).get("timeout_s", 30.0))
            if args.get("domain") == "compile":
                result["execution_result"] = self.tool_eshkol_compile(
                    {"source": args["code"], "timeout_sec": budget_timeout}
                )
            elif args.get("domain") == "eval":
                result["execution_result"] = self.tool_eshkol_eval(
                    {"source": args["code"], "timeout_sec": budget_timeout}
                )

        return result

    def tool_eshkol_noesis_arbitrate(self, args: Dict[str, Any]) -> Dict[str, Any]:
        mode = str(args.get("mode") or "mode_decision").strip().lower()
        timeout_s = float(args.get("timeout_s", 15.0))
        frame = args.get("frame")
        semantic_state = args.get("semantic_state")
        mode_policy = args.get("mode_policy")

        try:
            if mode == "mode_decision":
                res = run_noesis_mode_decision(
                    frame=frame,
                    semantic_state=semantic_state,
                    mode_policy=mode_policy,
                    timeout_s=timeout_s,
                    repo_root=self.repo_root,
                )
            elif mode == "autonomy_plan":
                res = run_noesis_autonomy_plan(
                    frame=frame,
                    semantic_state=semantic_state,
                    mode_policy=mode_policy,
                    job=args.get("job"),
                    autonomy_policy=args.get("autonomy_policy"),
                    timeout_s=timeout_s,
                    repo_root=self.repo_root,
                )
            else:
                return {
                    "ok": False,
                    "error": "invalid_args",
                    "error_code": E_INVALID_ARGS,
                    "message": f"Unsupported mode={mode!r}. Must be 'mode_decision' or 'autonomy_plan'.",
                }
        except (ValueError, TypeError) as exc:
            return {
                "ok": False,
                "error": "invalid_noesis_request",
                "error_code": E_INVALID_ARGS,
                "message": str(exc),
                "may_execute": False,
                "authoritative": False,
            }

        res["mode"] = mode
        res["may_execute"] = False
        res["authoritative"] = False
        return res

    def tool_eshkol_honesty_gate(self, args: Dict[str, Any]) -> Dict[str, Any]:
        honesty = check_honesty_ledger(
            repo_root=self.repo_root,
            tcb_manifest_path=args.get("tcb_manifest_path"),
            require_pinned_tcb=bool(args.get("require_pinned_tcb", False)),
            ledger_path=args.get("ledger_path"),
            check_icc_doctor=bool(args.get("check_icc_doctor", False)),
            timeout_s=float(args.get("timeout_s", 5.0)),
        )
        weights = get_failure_feedback_weights(
            feedback_path=args.get("feedback_path"),
            repo_root=self.repo_root,
        )
        return {
            "ok": honesty["honest"],
            "honest": honesty["honest"],
            "error_code": honesty["error_code"],
            "verdict": honesty["verdict"],
            "honesty_ledger": honesty,
            "meta_optimizer_weights": weights,
            "noesis_bridge": honesty.get("noesis_bridge") or discover_noesis_binaries(repo_root=self.repo_root),
        }

    def tool_eshkol_noesis_certify(self, args: Dict[str, Any]) -> Dict[str, Any]:
        noesis_carrier = args.get("noesis_carrier")
        envelope = args.get("envelope")
        expected_ir_digest = args.get("expected_ir_digest")
        if noesis_carrier is None or envelope is None or not isinstance(expected_ir_digest, str) or not expected_ir_digest.strip():
            return {
                "ok": False,
                "schema": NOESIS_CERT_RECEIPT_SCHEMA,
                "verdict": "REJECTED",
                "error": "invalid_args",
                "error_code": E_INVALID_ARGS,
                "message": "noesis_carrier, envelope, and non-empty expected_ir_digest are required.",
                "may_execute": False,
                "authoritative": False,
            }

        receipt = certify_noesis_envelope(
            noesis_carrier=noesis_carrier,
            envelope=envelope,
            expected_ir_digest=expected_ir_digest.strip(),
            expected_context_id=args.get("expected_context_id"),
            ledger_path=args.get("ledger_path"),
            expected_ledger_head=args.get("expected_ledger_head"),
            seal_to_ledger=bool(args.get("seal_to_ledger", False)),
            allow_fallback=bool(args.get("allow_fallback", False)),
            ce9_receipt_digest=args.get("ce9_receipt_digest"),
            ce9_chain=args.get("ce9_chain"),
            program=str(args.get("program") or "noesis-cert-adapter"),
            repo_root=self.repo_root,
            timeout_s=float(args.get("timeout_s", 15.0)),
        )
        receipt["may_execute"] = False
        receipt["authoritative"] = False
        return receipt

    # ------------------------------------------------------------------
    # JSON-RPC 2.0 dispatch
    # ------------------------------------------------------------------

    def dispatch_tool(self, name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        handlers = {
            "eshkol_eval": self.tool_eshkol_eval,
            "eshkol_compile": self.tool_eshkol_compile,
            "eshkol_vm_parity": self.tool_eshkol_vm_parity,
            "eshkol_gpu_emit": self.tool_eshkol_gpu_emit,
            "eshkol_stdlib_search": self.tool_eshkol_stdlib_search,
            "eshkol_toolchain_info": self.tool_eshkol_toolchain_info,
            "eshkol_repl_session": self.tool_eshkol_repl_session,
            "eshkol_ad_gradcheck": self.tool_eshkol_ad_gradcheck,
            "eshkol_proof_check": self.tool_eshkol_proof_check,
            "eshkol_render_visual": self.tool_eshkol_render_visual,
            "eshkol_ir_inspect": self.tool_eshkol_ir_inspect,
            "eshkol_benchmark": self.tool_eshkol_benchmark,
            "eshkol_icc_bridge": self.tool_eshkol_icc_bridge,
            "eshkol_tsotchke_sync": self.tool_eshkol_tsotchke_sync,
            "eshkol_fuzz_shrink": self.tool_eshkol_fuzz_shrink,
            "eshkol_refactor_slice": self.tool_eshkol_refactor_slice,
            "eshkol_ratchet_gate": self.tool_eshkol_ratchet_gate,
            "eshkol_emi_fuzz": self.tool_eshkol_emi_fuzz,
            "eshkol_qd_archive": self.tool_eshkol_qd_archive,
            "eshkol_ratchet_ledger": self.tool_eshkol_ratchet_ledger,
            "eshkol_oracle_suite": self.tool_eshkol_oracle_suite,
            "eshkol_mesh_exec": self.tool_eshkol_mesh_exec,
            "eshkol_frontier_propose": self.tool_eshkol_frontier_propose,
            "eshkol_predict_impact": self.tool_eshkol_predict_impact,
            "eshkol_predict_abstract": self.tool_eshkol_predict_abstract,
            "eshkol_predict_perf": self.tool_eshkol_predict_perf,
            "eshkol_predict_sensitivity": self.tool_eshkol_predict_sensitivity,
            "eshkol_predict_counterfactual": self.tool_eshkol_predict_counterfactual,
            "eshkol_predict_next_experiment": self.tool_eshkol_predict_next_experiment,
            "eshkol_world_model": self.tool_eshkol_world_model,
            "eshkol_compile_intent": self.tool_eshkol_compile_intent,
            "eshkol_noesis_arbitrate": self.tool_eshkol_noesis_arbitrate,
            "eshkol_honesty_gate": self.tool_eshkol_honesty_gate,
            "eshkol_noesis_certify": self.tool_eshkol_noesis_certify,
        }
        handler = handlers.get(name)
        if handler is None:
            return {
                "ok": False,
                "error": "unknown_tool",
                "error_code": E_INVALID_ARGS,
                "message": f"Unknown tool: {name}",
            }
        return _attach_error_code(handler(arguments))

    def handle_message(self, msg: Any) -> Optional[Dict[str, Any]]:
        if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0":
            return {
                "jsonrpc": "2.0",
                "id": msg.get("id") if isinstance(msg, dict) else None,
                "error": {"code": -32600, "message": "Invalid Request"},
            }

        has_id = "id" in msg
        req_id = msg.get("id")
        method = msg.get("method")
        has_params = "params" in msg
        params = msg.get("params")

        # Validate id type per JSON-RPC 2.0 (string, number, or null; never bool/list/dict)
        if has_id and (isinstance(req_id, bool) or not isinstance(req_id, (str, int, type(None)))):
            return {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32600, "message": "Invalid Request: invalid id type"},
            }

        if not isinstance(method, str) or not method:
            return {
                "jsonrpc": "2.0",
                "id": req_id if has_id else None,
                "error": {"code": -32600, "message": "Invalid Request: missing or invalid method"},
            }

        if has_params and params is not None and not isinstance(params, (dict, list)):
            if not has_id:
                return None
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32600, "message": "Invalid Request: params must be an object or array"},
            }

        # Suppress replies for ALL ID-less JSON-RPC notifications before dispatch.
        if not has_id:
            if method == "notifications/initialized":
                self._initialized = True
            elif method == "notifications/cancelled":
                if isinstance(params, dict) and "requestId" in params:
                    self.cancel_request(params["requestId"])
            return None

        # Notifications sent with an explicit id are still non-responding or invalid; handle safely.
        if method == "notifications/initialized":
            self._initialized = True
            return None
        if method == "notifications/cancelled":
            if isinstance(params, dict) and "requestId" in params:
                self.cancel_request(params["requestId"])
            return None
        if method.startswith("notifications/"):
            return None

        if method == "initialize":
            req_ver = None
            if isinstance(params, dict):
                req_ver = params.get("protocolVersion")
            negotiated = (
                req_ver
                if isinstance(req_ver, str) and req_ver in SUPPORTED_PROTOCOL_VERSIONS
                else DEFAULT_PROTOCOL_VERSION
            )
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": negotiated,
                    "capabilities": {
                        "tools": {"listChanged": False},
                        "resources": {"subscribe": False, "listChanged": False},
                        "prompts": {"listChanged": False},
                    },
                    "serverInfo": {
                        "name": SERVER_NAME,
                        "version": SERVER_VERSION,
                    },
                },
            }

        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "tools/list":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"tools": self.tool_definitions()},
            }

        if method == "resources/list":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"resources": _list_mcp_resources()},
            }

        if method == "resources/read":
            if not isinstance(params, dict) or not isinstance(params.get("uri"), str) or not params["uri"].strip():
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": "Invalid params: expected uri (non-empty string)"},
                }
            uri = params["uri"].strip()
            content = _read_mcp_resource(self, uri)
            if content is None:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": f"Unknown resource URI: {uri}"},
                }
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"contents": [content]},
            }

        if method == "prompts/list":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"prompts": _list_mcp_prompts()},
            }

        if method == "prompts/get":
            if not isinstance(params, dict) or not isinstance(params.get("name"), str) or not params["name"].strip():
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": "Invalid params: expected name (non-empty string)"},
                }
            prompt_name = params["name"].strip()
            prompt_args = params.get("arguments", {})
            if prompt_args is not None and not isinstance(prompt_args, dict):
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": "Invalid params: arguments must be an object"},
                }
            rendered = _get_mcp_prompt(prompt_name, prompt_args)
            if rendered is None:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": f"Unknown prompt: {prompt_name}"},
                }
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": rendered,
            }

        if method == "tools/call":
            if not isinstance(params, dict):
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": "Invalid params: expected object"},
                }
            tool_name = params.get("name")
            tool_args = params.get("arguments", {})
            if not isinstance(tool_name, str) or not isinstance(tool_args, dict):
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": "Invalid params: expected name (string) and arguments (object)"},
                }
            schema_map = self._tool_schema_map()
            if tool_name not in schema_map:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": f"Unknown tool: {tool_name}"},
                }
            schema_err = _validate_json_schema(tool_args, schema_map[tool_name])
            if schema_err is not None:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": f"Invalid params for {tool_name}: {schema_err}"},
                }
            result = self.dispatch_tool(tool_name, tool_args)
            if result.get("error") == "unknown_tool":
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": result["message"]},
                }
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [
                        {
                            "type": "text",
                            "text": json.dumps(result, indent=2, sort_keys=True),
                        }
                    ],
                    "structuredContent": result,
                    "isError": not bool(result.get("ok", False)),
                },
            }

        if not has_id:
            return None
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }


# ----------------------------------------------------------------------
# Dual-framing stdio transport (Content-Length and newline-delimited JSON)
# ----------------------------------------------------------------------


def read_framed_message(stream: BinaryIO) -> Tuple[Optional[bytes], str]:
    """Read one JSON-RPC message from a binary stream.

    Supports both `Content-Length: N\\r\\n\\r\\n<body>` framing and
    newline-delimited JSON. Returns `(payload_bytes, framing_mode)` where
    `framing_mode` is `"content-length"` or `"jsonl"`, or `(None, "")` on EOF.
    """
    while True:
        first_line = stream.readline()
        if not first_line:
            return None, ""
        stripped = first_line.strip()
        if not stripped:
            continue

        lower = stripped.lower()
        if lower.startswith(b"content-length:") or b":" in stripped and not stripped.startswith((b"{", b"[")):
            headers: Dict[str, str] = {}
            line = first_line
            while line and line.strip():
                decoded = line.decode("ascii", errors="replace")
                if ":" in decoded:
                    k, v = decoded.split(":", 1)
                    headers[k.strip().lower()] = v.strip()
                line = stream.readline()
            raw_len = headers.get("content-length")
            if raw_len is None:
                return b"", "content-length"
            try:
                content_len = int(raw_len)
            except ValueError:
                return b"", "content-length"
            if content_len < 0:
                return b"", "content-length"
            body = stream.read(content_len)
            if len(body) < content_len:
                return None, ""
            return body, "content-length"

        return stripped, "jsonl"


def write_framed_message(stream: BinaryIO, response: Dict[str, Any], framing: str) -> None:
    encoded = json.dumps(response, separators=(",", ":")).encode("utf-8")
    if framing == "content-length":
        header = f"Content-Length: {len(encoded)}\r\n\r\n".encode("ascii")
        stream.write(header)
        stream.write(encoded)
    else:
        stream.write(encoded + b"\n")
    stream.flush()


_FAST_CONTROL_METHODS = frozenset(
    {
        "initialize",
        "ping",
        "tools/list",
        "resources/list",
        "prompts/list",
    }
)


def serve_stdio(
    server: EshkolMCPServer,
    in_stream: Optional[BinaryIO] = None,
    out_stream: Optional[BinaryIO] = None,
    max_workers: int = 4,
) -> int:
    reader = in_stream if in_stream is not None else sys.stdin.buffer
    writer = out_stream if out_stream is not None else sys.stdout.buffer
    writer_lock = threading.Lock()

    def _safe_write(payload: Dict[str, Any], framing_mode: str) -> None:
        with writer_lock:
            write_framed_message(writer, payload, framing_mode)

    def _run_worker_request(msg: Dict[str, Any], framing_mode: str, req_id: Any, cancel_ev: threading.Event) -> None:
        try:
            if cancel_ev.is_set():
                return
            response = server.handle_message(msg)
            if response is not None and not cancel_ev.is_set():
                _safe_write(response, framing_mode)
        finally:
            server.finish_request(req_id)

    with ThreadPoolExecutor(max_workers=max(1, int(max_workers)), thread_name_prefix="eshkol-mcp-worker") as pool:
        while True:
            raw_payload, framing = read_framed_message(reader)
            if raw_payload is None:
                # Clean EOF: wait for in-flight workers to drain via context manager exit.
                return 0
            if not raw_payload:
                err = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": "Parse error: empty message"},
                }
                _safe_write(err, framing or "jsonl")
                continue

            try:
                msg = json.loads(raw_payload.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                err = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {exc}"},
                }
                _safe_write(err, framing)
                continue

            # Invalid requests, ID-less notifications (including notifications/cancelled),
            # and lightweight control methods execute immediately on the reader thread so
            # long-running tool calls never block ping or cancellation.
            if (
                not isinstance(msg, dict)
                or msg.get("jsonrpc") != "2.0"
                or "id" not in msg
                or not isinstance(msg.get("method"), str)
                or msg.get("method") in _FAST_CONTROL_METHODS
                or str(msg.get("method", "")).startswith("notifications/")
            ):
                response = server.handle_message(msg)
                if response is not None:
                    _safe_write(response, framing)
                continue

            req_id = msg.get("id")
            if isinstance(req_id, bool) or not isinstance(req_id, (str, int, type(None))):
                response = server.handle_message(msg)
                if response is not None:
                    _safe_write(response, framing)
                continue

            cancel_ev = server.register_request(req_id)
            pool.submit(_run_worker_request, msg, framing, req_id, cancel_ev)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Eshkol MCP JSON-RPC 2.0 stdio server."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=None,
        help="Path to the Eshkol repository root (defaults to auto-detected repo root).",
    )
    args = parser.parse_args(argv)
    server = EshkolMCPServer(repo_root=args.repo_root)
    return serve_stdio(server)


if __name__ == "__main__":
    raise SystemExit(main())
