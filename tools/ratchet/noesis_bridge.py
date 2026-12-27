"""Live Noesis Bridge & Proof-DAG Envelope (Invariant I-8) for Eshkol MCP v3.0.

Provides:
  - Dynamic discovery of Noesis binaries (`bin/noesis`, `bin/noesis-tool-daemon`)
    via `ESHKOL_NOESIS_BIN`, `ESHKOL_NOESIS_ROOT`, sibling `noesis` repo, or PATH.
  - Strict bounded Eshkol S-expression alist transport for:
      * `tsotchke.noesis.mode-request.v1` (exact 4 unique keys, <=32768 chars, <=48 parens)
      * `tsotchke.noesis.autonomy-request.v1` (exact 6 unique keys, <=32768 chars, <=48 parens)
  - Non-authoritative enforcement (`may_execute = False`, `authoritative = False`)
    on both live `noesis` CLI responses and deterministic local fallback responses
    (`producer = "local_fallback_non_authoritative"`).
  - `ProofDAGEnvelope`: Noesis Invariant I-8 replayable proof-DAG + calibrated
    uncertainty distribution + SHA-256 Merkle derivation root + `chain_head_hash`
    builder and cryptographic verifier.

Copyright (C) tsotchke
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union


NOESIS_REQUEST_MAX_CHARS = 32768
NOESIS_REQUEST_MAX_DEPTH = 48

MODE_REQUEST_SCHEMA = "tsotchke.noesis.mode-request.v1"
MODE_REQUEST_KEYS = (":schema", ":frame", ":semantic-state", ":mode-policy")

AUTONOMY_REQUEST_SCHEMA = "tsotchke.noesis.autonomy-request.v1"
AUTONOMY_REQUEST_KEYS = (
    ":schema",
    ":frame",
    ":semantic-state",
    ":mode-policy",
    ":job",
    ":autonomy-policy",
)

COGNITIVE_FRAME_SCHEMA = "tsotchke.noesis.cognitive-frame.v1"
SEMANTIC_TASK_STATE_SCHEMA = "tsotchke.noesis.semantic-task-state.v1"
MODE_POLICY_SCHEMA = "tsotchke.noesis.mode-arbitration-policy.v1"
AUTONOMY_POLICY_SCHEMA = "tsotchke.noesis.autonomy-policy.v1"
PROOF_DAG_ENVELOPE_SCHEMA = "eshkol.proof_dag_envelope.v1"

GENESIS_CHAIN_HASH = "0" * 64

NOESIS_MODE_ORDER: Tuple[str, ...] = (
    "reasoning",
    "coding",
    "execution",
    "verification",
    "reflection",
    "waiting",
)

DEFAULT_MODE_ANCHORS: Dict[str, Tuple[int, ...]] = {
    "reasoning": (2000, 2000, 1500, 0, 0, 0, 1000, 0),
    "coding": (9000, 8500, 9000, 2500, 2000, 0, 1000, 0),
    "execution": (9500, 9000, 9500, 10000, 10000, 3500, 1000, 0),
    "verification": (9500, 9000, 9500, 10000, 6000, 1500, 4000, 0),
    "reflection": (9500, 9500, 9500, 10000, 9000, 10000, 9000, 0),
    "waiting": (0, 0, 0, 0, 0, 0, 0, 10000),
}

DEFAULT_BLOCKED_THRESHOLD_BPS = 7500
DEFAULT_REQUESTED_MODE_BIAS_SQUARED = 5_000_000


class NoesisSymbol:
    """Explicit wrapper for an unquoted Eshkol/Scheme symbol."""

    __slots__ = ("name",)

    def __init__(self, name: str) -> None:
        cleaned = str(name).strip()
        if not cleaned or any(ch.isspace() or ch in '()";#' for ch in cleaned):
            raise ValueError(f"Invalid Eshkol symbol: {name!r}")
        self.name = cleaned

    def __repr__(self) -> str:
        return f"NoesisSymbol({self.name!r})"

    def __eq__(self, other: object) -> bool:
        return isinstance(other, NoesisSymbol) and self.name == other.name


def _sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _is_hex64(value: Any) -> bool:
    if not isinstance(value, str) or len(value) != 64:
        return False
    return all(ch in "0123456789abcdefABCDEF" for ch in value)


def _clamp_bps(value: Any, default: int = 0) -> int:
    try:
        iv = int(round(float(value)))
    except (TypeError, ValueError):
        iv = default
    return max(0, min(10000, iv))


def _escape_scheme_string(text: str) -> str:
    out: List[str] = ['"']
    for ch in text:
        if ch == "\\":
            out.append("\\\\")
        elif ch == '"':
            out.append('\\"')
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\t":
            out.append("\\t")
        else:
            out.append(ch)
    out.append('"')
    return "".join(out)


def format_eshkol_datum(value: Any) -> str:
    """Serialize a Python value into a canonical Eshkol/Scheme datum."""
    if isinstance(value, NoesisSymbol):
        return value.name
    if isinstance(value, bool):
        return "#t" if value else "#f"
    if value is None:
        return "#f"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            raise ValueError(f"Non-finite float cannot be serialized to Noesis datum: {value!r}")
        return repr(value)
    if isinstance(value, str):
        return _escape_scheme_string(value)
    if isinstance(value, tuple) and len(value) == 2 and isinstance(value[0], NoesisSymbol):
        # Explicit cons pair (key . value)
        return f"({value[0].name} . {format_eshkol_datum(value[1])})"
    if isinstance(value, (list, tuple)):
        return "(" + " ".join(format_eshkol_datum(item) for item in value) + ")"
    if isinstance(value, Mapping):
        pairs: List[str] = []
        for k, v in value.items():
            key_sym = k if isinstance(k, NoesisSymbol) else NoesisSymbol(str(k))
            pairs.append(f"({key_sym.name} . {format_eshkol_datum(v)})")
        return "(" + " ".join(pairs) + ")"
    raise TypeError(f"Unsupported value type for Eshkol datum serialization: {type(value).__name__}")


def validate_bounded_datum(text: str) -> Tuple[bool, Optional[str]]:
    """Enforce Noesis RPC datum bounds: <=32,768 chars, <=48 paren depth, safe # dispatch."""
    if not isinstance(text, str):
        return False, "request-not-string"
    if len(text) > NOESIS_REQUEST_MAX_CHARS:
        return False, f"request-exceeds-character-limit ({len(text)} > {NOESIS_REQUEST_MAX_CHARS})"

    depth = 0
    max_depth = 0
    quoted = False
    escaped = False
    comment = False
    size = len(text)
    i = 0

    while i < size:
        ch = text[i]
        if comment:
            if ch == "\n":
                comment = False
            i += 1
            continue
        if quoted:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                quoted = False
            i += 1
            continue
        if ch == ";":
            comment = True
            i += 1
            continue
        if ch == '"':
            quoted = True
            i += 1
            continue
        if ch == "#":
            if i + 1 >= size or text[i + 1] not in ("t", "f"):
                return False, "disallowed-reader-dispatch"
            if i + 2 < size and text[i + 2] not in (" ", "\t", "\n", "\r", "(", ")", ";"):
                return False, "malformed-boolean-literal"
            i += 2
            continue
        if ch == "(":
            depth += 1
            if depth > max_depth:
                max_depth = depth
            if depth > NOESIS_REQUEST_MAX_DEPTH:
                return False, f"request-exceeds-paren-depth ({depth} > {NOESIS_REQUEST_MAX_DEPTH})"
            i += 1
            continue
        if ch == ")":
            depth -= 1
            if depth < 0:
                return False, "unbalanced-closing-paren"
            i += 1
            continue
        i += 1

    if quoted:
        return False, "unterminated-string"
    if depth != 0:
        return False, f"unbalanced-open-parens ({depth})"
    return True, None


# ---------------------------------------------------------------------------
# Dynamic Noesis Binary Discovery (Zero Hardcoded Personal Paths)
# ---------------------------------------------------------------------------


def _is_executable(path: Path) -> bool:
    try:
        return path.is_file() and os.access(path, os.X_OK)
    except OSError:
        return False


def discover_noesis_binaries(
    repo_root: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Dynamically locate `bin/noesis` and `bin/noesis-tool-daemon`.

    Resolution order:
      1. `ESHKOL_NOESIS_BIN` environment variable (explicit binary path; empty string disables).
      2. `ESHKOL_NOESIS_ROOT` environment variable (`<root>/bin/noesis`).
      3. Sibling `noesis` directory next to `repo_root` (`repo_root.parent / "noesis"`),
         and when running inside a git worktree (`<repo>/.worktrees/<name>`),
         also `<repo>.parent / "noesis"`.
      4. `PATH` lookup via `shutil.which("noesis")`.
    """
    noesis_bin: Optional[Path] = None
    daemon_bin: Optional[Path] = None
    noesis_root: Optional[Path] = None
    source = "missing"

    if "ESHKOL_NOESIS_BIN" in os.environ:
        env_bin = os.environ.get("ESHKOL_NOESIS_BIN", "").strip()
        if not env_bin:
            return {
                "available": False,
                "noesis_bin": None,
                "daemon_bin": None,
                "noesis_root": None,
                "source": "disabled_by_env",
            }
        cand = Path(env_bin).expanduser()
        if _is_executable(cand):
            noesis_bin = cand.resolve()
            noesis_root = noesis_bin.parent.parent if noesis_bin.parent.name == "bin" else noesis_bin.parent
            source = "env:ESHKOL_NOESIS_BIN"

    if noesis_bin is None:
        env_root = os.environ.get("ESHKOL_NOESIS_ROOT", "").strip()
        if env_root:
            root_cand = Path(env_root).expanduser().resolve()
            bin_cand = root_cand / "bin" / "noesis"
            if _is_executable(bin_cand):
                noesis_bin = bin_cand
                noesis_root = root_cand
                source = "env:ESHKOL_NOESIS_ROOT"

    if noesis_bin is None:
        base_root = (
            Path(repo_root).expanduser().resolve()
            if repo_root is not None
            else Path(__file__).resolve().parents[2]
        )
        candidate_roots: List[Path] = [base_root.parent / "noesis"]
        if base_root.parent.name == ".worktrees" and len(base_root.parents) >= 3:
            candidate_roots.append(base_root.parents[2] / "noesis")
        for root_cand in candidate_roots:
            bin_cand = root_cand / "bin" / "noesis"
            if _is_executable(bin_cand):
                noesis_bin = bin_cand.resolve()
                noesis_root = root_cand.resolve()
                source = "sibling_repo"
                break

    if noesis_bin is None:
        which_bin = shutil.which("noesis")
        if which_bin:
            noesis_bin = Path(which_bin).resolve()
            noesis_root = noesis_bin.parent.parent if noesis_bin.parent.name == "bin" else noesis_bin.parent
            source = "PATH"

    if noesis_root is not None:
        daemon_cand = noesis_root / "bin" / "noesis-tool-daemon"
        if _is_executable(daemon_cand):
            daemon_bin = daemon_cand.resolve()
    if daemon_bin is None:
        which_daemon = shutil.which("noesis-tool-daemon")
        if which_daemon:
            daemon_bin = Path(which_daemon).resolve()

    return {
        "available": noesis_bin is not None,
        "noesis_bin": str(noesis_bin) if noesis_bin is not None else None,
        "daemon_bin": str(daemon_bin) if daemon_bin is not None else None,
        "noesis_root": str(noesis_root) if noesis_root is not None else None,
        "source": source,
    }


# ---------------------------------------------------------------------------
# Canonical Normalization & Request Builders
# ---------------------------------------------------------------------------


def _normalize_mode_name(mode: Any, default: str = "execution") -> str:
    if isinstance(mode, NoesisSymbol):
        name = mode.name.lower()
    elif isinstance(mode, str) and mode.strip():
        name = mode.strip().lower()
    else:
        return default
    return name if name in NOESIS_MODE_ORDER else default


def normalize_semantic_state(semantic_state: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Normalize a Python dict into a valid `tsotchke.noesis.semantic-task-state.v1` record."""
    src = dict(semantic_state or {})
    task_id = str(src.get(":task-id") or src.get("task_id") or "eshkol-intent-task").strip() or "eshkol-intent-task"
    prev_raw = src.get(":previous-mode", src.get("previous_mode", None))
    prev_sym: Optional[NoesisSymbol] = None
    if prev_raw not in (None, False, "", "none", "null"):
        prev_sym = NoesisSymbol(_normalize_mode_name(prev_raw))

    def _axis(colon_k: str, snake_k: str, default: int) -> int:
        val = src.get(colon_k, src.get(snake_k, default))
        return _clamp_bps(val, default)

    return {
        ":schema": SEMANTIC_TASK_STATE_SCHEMA,
        ":task-id": task_id,
        ":previous-mode": prev_sym if prev_sym is not None else False,
        ":problem-clarity-bps": _axis(":problem-clarity-bps", "problem_clarity_bps", 9000),
        ":evidence-coverage-bps": _axis(":evidence-coverage-bps", "evidence_coverage_bps", 8500),
        ":specification-bps": _axis(":specification-bps", "specification_bps", 9000),
        ":artifact-bps": _axis(":artifact-bps", "artifact_bps", 8000),
        ":execution-readiness-bps": _axis(":execution-readiness-bps", "execution_readiness_bps", 8500),
        ":verification-coverage-bps": _axis(":verification-coverage-bps", "verification_coverage_bps", 3500),
        ":reflection-demand-bps": _axis(":reflection-demand-bps", "reflection_demand_bps", 1000),
        ":blockage-bps": _axis(":blockage-bps", "blockage_bps", 0),
    }


def compute_semantic_state_digest(norm_state: Mapping[str, Any]) -> str:
    """Compute the exact Noesis `semantic-task-state-digest` (SHA-256 of canonical S-expr)."""
    vec = [
        norm_state[":problem-clarity-bps"],
        norm_state[":evidence-coverage-bps"],
        norm_state[":specification-bps"],
        norm_state[":artifact-bps"],
        norm_state[":execution-readiness-bps"],
        norm_state[":verification-coverage-bps"],
        norm_state[":reflection-demand-bps"],
        norm_state[":blockage-bps"],
    ]
    canonical = [
        NoesisSymbol("semantic-task-state-v1"),
        norm_state[":task-id"],
        norm_state[":previous-mode"],
        vec,
    ]
    return _sha256_hex(format_eshkol_datum(canonical))


def normalize_mode_policy(mode_policy: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Normalize a Python dict into a valid `tsotchke.noesis.mode-arbitration-policy.v1` record."""
    src = dict(mode_policy or {})
    policy_version = (
        str(src.get(":policy-version") or src.get("policy_version") or "eshkol-intent-policy-v1").strip()
        or "eshkol-intent-policy-v1"
    )
    raw_anchors = src.get(":anchors") or src.get("anchors")
    anchors_list: List[List[Any]] = []
    for mode in NOESIS_MODE_ORDER:
        vec_raw: Optional[Sequence[Any]] = None
        if isinstance(raw_anchors, Mapping):
            vec_raw = raw_anchors.get(mode)
        if vec_raw is not None and len(vec_raw) == 8:
            vec = [_clamp_bps(v, 0) for v in vec_raw]
        else:
            vec = list(DEFAULT_MODE_ANCHORS[mode])
        anchors_list.append([NoesisSymbol(mode), *vec])

    blocked_threshold = _clamp_bps(
        src.get(":blocked-threshold-bps", src.get("blocked_threshold_bps", DEFAULT_BLOCKED_THRESHOLD_BPS)),
        DEFAULT_BLOCKED_THRESHOLD_BPS,
    )
    bias_raw = src.get(
        ":requested-mode-bias-squared",
        src.get("requested_mode_bias_squared", DEFAULT_REQUESTED_MODE_BIAS_SQUARED),
    )
    try:
        bias = max(0, int(bias_raw))
    except (TypeError, ValueError):
        bias = DEFAULT_REQUESTED_MODE_BIAS_SQUARED

    return {
        ":schema": MODE_POLICY_SCHEMA,
        ":authority": "noesis",
        ":policy-version": policy_version,
        ":router-version": "semantic-mode-manifold-v1",
        ":dag-version": "native-faculty-dag-v1",
        ":anchors": anchors_list,
        ":blocked-threshold-bps": blocked_threshold,
        ":requested-mode-bias-squared": bias,
    }


def normalize_cognitive_frame(
    frame: Optional[Mapping[str, Any]],
    norm_state: Mapping[str, Any],
    norm_policy: Mapping[str, Any],
) -> Dict[str, Any]:
    """Normalize a Python dict into a valid `tsotchke.noesis.cognitive-frame.v1` record."""
    src = dict(frame or {})
    frame_id = str(src.get(":frame-id") or src.get("frame_id") or "eshkol-frame-1").strip() or "eshkol-frame-1"
    parent_raw = src.get(":parent-frame-id", src.get("parent_frame_id", None))
    parent_id: Union[str, bool] = str(parent_raw).strip() if isinstance(parent_raw, str) and parent_raw.strip() else False
    try:
        epoch = max(0, int(src.get(":epoch", src.get("epoch", 1))))
    except (TypeError, ValueError):
        epoch = 1
    goal = str(src.get(":goal") or src.get("goal") or "Compile typed Eshkol intent").strip() or "Compile typed Eshkol intent"

    def _digest(colon_k: str, snake_k: str, seed: str) -> str:
        val = src.get(colon_k, src.get(snake_k))
        if _is_hex64(val):
            return str(val).lower()
        return _sha256_hex(seed)

    input_digest = _digest(":input-digest", "input_digest", f"input:{frame_id}:{goal}")
    context_digest = _digest(":context-digest", "context_digest", f"context:{frame_id}:{epoch}")
    state_digest_raw = src.get(":state-digest", src.get("state_digest"))
    state_digest = (
        str(state_digest_raw).lower()
        if _is_hex64(state_digest_raw)
        else compute_semantic_state_digest(norm_state)
    )
    policy_version = str(
        src.get(":policy-version") or src.get("policy_version") or norm_policy[":policy-version"]
    )
    req_mode = _normalize_mode_name(
        src.get(":requested-mode", src.get("requested_mode", "execution")),
        default="execution",
    )
    raw_constraints = src.get(":constraints", src.get("constraints", []))
    constraints: List[str] = []
    if isinstance(raw_constraints, (list, tuple)):
        constraints = [str(c).strip() for c in raw_constraints if str(c).strip()]

    return {
        ":schema": COGNITIVE_FRAME_SCHEMA,
        ":frame-id": frame_id,
        ":parent-frame-id": parent_id,
        ":epoch": epoch,
        ":goal": goal,
        ":input-digest": input_digest,
        ":context-digest": context_digest,
        ":state-digest": state_digest,
        ":policy-version": policy_version,
        ":requested-mode": NoesisSymbol(req_mode),
        ":constraints": constraints,
    }


def normalize_autonomy_job(job: Optional[Mapping[str, Any]], task_id: str) -> Dict[str, Any]:
    src = dict(job or {})
    return {
        ":id": str(src.get(":id") or src.get("id") or task_id).strip() or task_id,
        ":tool": str(src.get(":tool") or src.get("tool") or "Learning").strip() or "Learning",
        ":action": str(src.get(":action") or src.get("action") or "summary").strip() or "summary",
        ":target-substrate": str(
            src.get(":target-substrate") or src.get("target_substrate") or "eshkol_agent"
        ).strip()
        or "eshkol_agent",
        ":execution-backend": str(
            src.get(":execution-backend") or src.get("execution_backend") or "eshkol"
        ).strip()
        or "eshkol",
    }


def normalize_autonomy_policy(
    autonomy_policy: Optional[Mapping[str, Any]],
    norm_job: Mapping[str, Any],
) -> Dict[str, Any]:
    src = dict(autonomy_policy or {})

    def _str_list(colon_k: str, snake_k: str, default: List[str]) -> List[str]:
        val = src.get(colon_k, src.get(snake_k))
        if isinstance(val, (list, tuple)) and val:
            return [str(x).strip() for x in val if str(x).strip()]
        return list(default)

    src_digest = src.get(":policy-source-digest", src.get("policy_source_digest"))
    rcpt_digest = src.get(":policy-verification-receipt-digest", src.get("policy_verification_receipt_digest"))

    return {
        ":schema": AUTONOMY_POLICY_SCHEMA,
        ":authority": str(
            src.get(":authority") or src.get("authority") or "externally-verified-policy-provider"
        ),
        ":policy-id": str(src.get(":policy-id") or src.get("policy_id") or "eshkol-autonomy-policy-v1"),
        ":policy-version": str(src.get(":policy-version") or src.get("policy_version") or "2026-12-13.1"),
        ":policy-source": str(
            src.get(":policy-source") or src.get("policy_source") or "eshkol-mcp-intent-compiler"
        ),
        ":policy-source-digest": (
            str(src_digest).lower()
            if _is_hex64(src_digest)
            else _sha256_hex("eshkol-autonomy-policy-source-v1")
        ),
        ":policy-verification-receipt-digest": (
            str(rcpt_digest).lower()
            if _is_hex64(rcpt_digest)
            else _sha256_hex("eshkol-autonomy-policy-receipt-v1")
        ),
        ":allowed-obligation-ids": _str_list(
            ":allowed-obligation-ids", "allowed_obligation_ids", [norm_job[":id"]]
        ),
        ":allowed-target-substrates": _str_list(
            ":allowed-target-substrates", "allowed_target_substrates", [norm_job[":target-substrate"]]
        ),
        ":allowed-tools": _str_list(":allowed-tools", "allowed_tools", [norm_job[":tool"]]),
        ":allowed-actions": _str_list(":allowed-actions", "allowed_actions", [norm_job[":action"]]),
        ":allowed-execution-backends": _str_list(
            ":allowed-execution-backends", "allowed_execution_backends", [norm_job[":execution-backend"]]
        ),
    }


def serialize_noesis_mode_request(
    frame: Optional[Mapping[str, Any]],
    semantic_state: Optional[Mapping[str, Any]],
    mode_policy: Optional[Mapping[str, Any]],
) -> Tuple[str, Dict[str, Any]]:
    """Build and validate a strict 4-key `tsotchke.noesis.mode-request.v1` alist."""
    norm_state = normalize_semantic_state(semantic_state)
    norm_policy = normalize_mode_policy(mode_policy)
    norm_frame = normalize_cognitive_frame(frame, norm_state, norm_policy)
    request_obj = {
        ":schema": MODE_REQUEST_SCHEMA,
        ":frame": norm_frame,
        ":semantic-state": norm_state,
        ":mode-policy": norm_policy,
    }
    if tuple(request_obj.keys()) != MODE_REQUEST_KEYS:
        raise ValueError("Mode request keys must be exact and unique")
    alist_str = format_eshkol_datum(request_obj) + "\n"
    ok, reason = validate_bounded_datum(alist_str)
    if not ok:
        raise ValueError(f"Mode request violates Noesis datum contract: {reason}")
    return alist_str, request_obj


def serialize_noesis_autonomy_request(
    frame: Optional[Mapping[str, Any]],
    semantic_state: Optional[Mapping[str, Any]],
    mode_policy: Optional[Mapping[str, Any]],
    job: Optional[Mapping[str, Any]],
    autonomy_policy: Optional[Mapping[str, Any]],
) -> Tuple[str, Dict[str, Any]]:
    """Build and validate a strict 6-key `tsotchke.noesis.autonomy-request.v1` alist."""
    norm_state = normalize_semantic_state(semantic_state)
    norm_policy = normalize_mode_policy(mode_policy)
    norm_frame = normalize_cognitive_frame(frame, norm_state, norm_policy)
    norm_job = normalize_autonomy_job(job, norm_state[":task-id"])
    norm_autonomy = normalize_autonomy_policy(autonomy_policy, norm_job)
    request_obj = {
        ":schema": AUTONOMY_REQUEST_SCHEMA,
        ":frame": norm_frame,
        ":semantic-state": norm_state,
        ":mode-policy": norm_policy,
        ":job": norm_job,
        ":autonomy-policy": norm_autonomy,
    }
    if tuple(request_obj.keys()) != AUTONOMY_REQUEST_KEYS:
        raise ValueError("Autonomy request keys must be exact and unique")
    alist_str = format_eshkol_datum(request_obj) + "\n"
    ok, reason = validate_bounded_datum(alist_str)
    if not ok:
        raise ValueError(f"Autonomy request violates Noesis datum contract: {reason}")
    return alist_str, request_obj


# ---------------------------------------------------------------------------
# Deterministic Local Non-Authoritative Fallback Arbiter
# ---------------------------------------------------------------------------


def _local_mode_arbitrate(request_obj: Mapping[str, Any]) -> Dict[str, Any]:
    """Deterministic mirror of Noesis's 8-axis integer squared-distance mode manifold.

    Always returns `producer = "local_fallback_non_authoritative"`,
    `may_execute = False`, and `authoritative = False`.
    """
    frame = request_obj[":frame"]
    state = request_obj[":semantic-state"]
    policy = request_obj[":mode-policy"]

    vec = [
        state[":problem-clarity-bps"],
        state[":evidence-coverage-bps"],
        state[":specification-bps"],
        state[":artifact-bps"],
        state[":execution-readiness-bps"],
        state[":verification-coverage-bps"],
        state[":reflection-demand-bps"],
        state[":blockage-bps"],
    ]
    req_mode = frame[":requested-mode"].name
    blocked_threshold = int(policy[":blocked-threshold-bps"])
    req_bias = int(policy[":requested-mode-bias-squared"])

    anchor_map: Dict[str, List[int]] = {}
    for entry in policy[":anchors"]:
        anchor_map[entry[0].name] = [int(x) for x in entry[1:]]

    basis: List[List[Any]] = []
    if vec[7] >= blocked_threshold:
        selected_mode = "waiting"
        selection_reason = "blocked_threshold_exceeded"
        confidence_bps = min(10000, max(7500, vec[7]))
        for mode in NOESIS_MODE_ORDER:
            anchor = anchor_map[mode]
            dist_sq = sum((vec[i] - anchor[i]) ** 2 for i in range(8))
            basis.append([mode, dist_sq, 0, dist_sq])
    else:
        best_mode = NOESIS_MODE_ORDER[0]
        best_score: Optional[int] = None
        second_score: Optional[int] = None
        for mode in NOESIS_MODE_ORDER:
            anchor = anchor_map[mode]
            dist_sq = sum((vec[i] - anchor[i]) ** 2 for i in range(8))
            bias_applied = req_bias if mode == req_mode else 0
            eff = max(0, dist_sq - bias_applied)
            basis.append([mode, dist_sq, bias_applied, eff])
            if best_score is None or eff < best_score:
                second_score = best_score
                best_score = eff
                best_mode = mode
            elif second_score is None or eff < second_score:
                second_score = eff
        selected_mode = best_mode
        selection_reason = "requested_mode_preferred" if selected_mode == req_mode else "nearest_semantic_anchor"
        if second_score is not None and second_score > 0 and best_score is not None:
            margin = max(0.0, min(1.0, (second_score - best_score) / float(second_score)))
            confidence_bps = int(round(5500 + 4500 * margin))
        else:
            confidence_bps = 8500

    state_digest = compute_semantic_state_digest(state)
    frame_digest = _sha256_hex(format_eshkol_datum(frame))
    policy_digest = _sha256_hex(format_eshkol_datum(policy))
    decision_digest = _sha256_hex(f"local-fallback:{frame_digest}:{state_digest}:{selected_mode}:{confidence_bps}")

    return {
        "ok": True,
        "producer": "local_fallback_non_authoritative",
        "may_execute": False,
        "authoritative": False,
        "selected_mode": selected_mode,
        "selection_reason": selection_reason,
        "confidence_basis_points": confidence_bps,
        "semantic_vector": vec,
        "geometric_basis": basis,
        "frame_id": frame[":frame-id"],
        "frame_digest": frame_digest,
        "semantic_state_digest": state_digest,
        "policy_digest": policy_digest,
        "decision_digest": decision_digest,
        "next_control_action": {
            "action": "noesis_mode_arbitrated",
            "control_mode": selected_mode,
            "may_execute": False,
            "authoritative": False,
            "producer": "local_fallback_non_authoritative",
        },
    }


def _local_autonomy_plan(request_obj: Mapping[str, Any]) -> Dict[str, Any]:
    """Deterministic local fallback for `autonomy-plan` (strictly non-authoritative)."""
    mode_res = _local_mode_arbitrate(request_obj)
    job = request_obj[":job"]
    pol = request_obj[":autonomy-policy"]

    allowed_checks = [
        (job[":id"] in pol[":allowed-obligation-ids"], "obligation_id_not_allowed"),
        (job[":target-substrate"] in pol[":allowed-target-substrates"], "target_substrate_not_allowed"),
        (job[":tool"] in pol[":allowed-tools"], "tool_not_allowed"),
        (job[":action"] in pol[":allowed-actions"], "action_not_allowed"),
        (job[":execution-backend"] in pol[":allowed-execution-backends"], "execution_backend_not_allowed"),
    ]
    denied = [reason for ok_flag, reason in allowed_checks if not ok_flag]
    if mode_res["selected_mode"] == "waiting":
        status = "blocked"
        reason = "mode_waiting_blocked"
    elif denied:
        status = "blocked"
        reason = denied[0]
    else:
        status = "conditional_plan"
        reason = "policy_checked_non_authoritative"

    plan_digest = _sha256_hex(
        json.dumps(
            {
                "frame_digest": mode_res["frame_digest"],
                "decision_digest": mode_res["decision_digest"],
                "job_id": job[":id"],
                "status": status,
            },
            sort_keys=True,
        )
    )
    return {
        "ok": status != "blocked",
        "status": status,
        "reason": reason,
        "producer": "local_fallback_non_authoritative",
        "may_execute": False,
        "authoritative": False,
        "selected_mode": mode_res["selected_mode"],
        "confidence_basis_points": mode_res["confidence_basis_points"],
        "plan_id": f"local-plan-{plan_digest[:16]}",
        "decision_digest": mode_res["decision_digest"],
        "policy_id": pol[":policy-id"],
        "policy_version": pol[":policy-version"],
        "job": {
            "id": job[":id"],
            "tool": job[":tool"],
            "action": job[":action"],
            "target_substrate": job[":target-substrate"],
            "execution_backend": job[":execution-backend"],
        },
    }


# ---------------------------------------------------------------------------
# Public Noesis RPC Entrypoints
# ---------------------------------------------------------------------------


def run_noesis_mode_decision(
    frame: Optional[Mapping[str, Any]],
    semantic_state: Optional[Mapping[str, Any]],
    mode_policy: Optional[Mapping[str, Any]] = None,
    timeout_s: float = 15.0,
    *,
    repo_root: Optional[Union[str, Path]] = None,
    noesis_bin: Optional[str] = None,
) -> Dict[str, Any]:
    """Invoke `noesis mode-decision --stdin` with strict bounded alist transport.

    Falls back to a deterministic local typed arbiter (`producer =
    "local_fallback_non_authoritative"`) if `bin/noesis` is unavailable.
    ALWAYS enforces `may_execute = False` and `authoritative = False`.
    """
    alist_str, request_obj = serialize_noesis_mode_request(frame, semantic_state, mode_policy)

    resolved_bin: Optional[str]
    if noesis_bin is not None:
        resolved_bin = noesis_bin.strip() or None
    else:
        resolved_bin = discover_noesis_binaries(repo_root=repo_root)["noesis_bin"]

    if not resolved_bin or not _is_executable(Path(resolved_bin)):
        fallback = _local_mode_arbitrate(request_obj)
        fallback["fallback_reason"] = "noesis_binary_unavailable"
        fallback["request_chars"] = len(alist_str)
        fallback["may_execute"] = False
        fallback["authoritative"] = False
        return fallback

    try:
        proc = subprocess.run(
            [resolved_bin, "mode-decision", "--stdin"],
            input=alist_str,
            capture_output=True,
            text=True,
            timeout=max(0.5, float(timeout_s)),
            check=False,
        )
    except (subprocess.TimeoutExpired, OSError) as exc:
        fallback = _local_mode_arbitrate(request_obj)
        fallback["fallback_reason"] = f"noesis_invocation_failed:{type(exc).__name__}"
        fallback["request_chars"] = len(alist_str)
        fallback["may_execute"] = False
        fallback["authoritative"] = False
        return fallback

    stdout = (proc.stdout or "").strip()
    if proc.returncode == 0 and stdout:
        try:
            parsed = json.loads(stdout)
            nca = parsed.get("next_control_action") if isinstance(parsed, dict) else None
            decision = nca.get("noesis_mode_decision") if isinstance(nca, dict) else None
            if isinstance(nca, dict) and isinstance(decision, dict):
                # Hard-enforce non-authority regardless of subprocess output.
                nca["may_execute"] = False
                nca["authoritative"] = False
                return {
                    "ok": True,
                    "producer": "noesis_cli",
                    "noesis_bin": resolved_bin,
                    "may_execute": False,
                    "authoritative": False,
                    "selected_mode": str(decision.get("selected_mode") or nca.get("control_mode") or "waiting"),
                    "selection_reason": str(decision.get("selection_reason") or "noesis_arbitrated"),
                    "confidence_basis_points": int(decision.get("confidence_basis_points", 0)),
                    "semantic_vector": list(decision.get("semantic_vector") or []),
                    "geometric_basis": list(decision.get("geometric_basis") or []),
                    "faculty_dag": list(decision.get("faculty_dag") or []),
                    "frame_id": str(decision.get("frame_id") or ""),
                    "frame_digest": str(decision.get("frame_digest") or ""),
                    "semantic_state_digest": str(decision.get("semantic_state_digest") or ""),
                    "policy_digest": str(decision.get("policy_digest") or ""),
                    "decision_digest": str(decision.get("decision_digest") or ""),
                    "request_digest": str(decision.get("request_digest") or ""),
                    "request_chars": len(alist_str),
                    "raw_carrier": stdout,
                    "raw_carrier_digest": _sha256_hex(stdout),
                    "next_control_action": nca,
                }
        except ValueError:
            pass

    fallback = _local_mode_arbitrate(request_obj)
    fallback["fallback_reason"] = f"noesis_cli_rc_{proc.returncode}"
    fallback["cli_stdout_excerpt"] = stdout[:240]
    fallback["cli_stderr_excerpt"] = (proc.stderr or "").strip()[:240]
    fallback["request_chars"] = len(alist_str)
    fallback["may_execute"] = False
    fallback["authoritative"] = False
    return fallback


def run_noesis_autonomy_plan(
    frame: Optional[Mapping[str, Any]],
    semantic_state: Optional[Mapping[str, Any]],
    mode_policy: Optional[Mapping[str, Any]],
    job: Optional[Mapping[str, Any]],
    autonomy_policy: Optional[Mapping[str, Any]],
    timeout_s: float = 15.0,
    *,
    repo_root: Optional[Union[str, Path]] = None,
    noesis_bin: Optional[str] = None,
) -> Dict[str, Any]:
    """Invoke `noesis autonomy-plan --stdin --json-plan` with strict 6-key alist transport.

    Falls back gracefully to a deterministic local non-authoritative planner
    (`producer = "local_fallback_non_authoritative"`) when `bin/noesis` is unavailable.
    ALWAYS enforces `may_execute = False` and `authoritative = False`.
    """
    alist_str, request_obj = serialize_noesis_autonomy_request(
        frame, semantic_state, mode_policy, job, autonomy_policy
    )

    resolved_bin: Optional[str]
    if noesis_bin is not None:
        resolved_bin = noesis_bin.strip() or None
    else:
        resolved_bin = discover_noesis_binaries(repo_root=repo_root)["noesis_bin"]

    if not resolved_bin or not _is_executable(Path(resolved_bin)):
        fallback = _local_autonomy_plan(request_obj)
        fallback["fallback_reason"] = "noesis_binary_unavailable"
        fallback["request_chars"] = len(alist_str)
        fallback["may_execute"] = False
        fallback["authoritative"] = False
        return fallback

    try:
        proc = subprocess.run(
            [resolved_bin, "autonomy-plan", "--stdin", "--json-plan"],
            input=alist_str,
            capture_output=True,
            text=True,
            timeout=max(0.5, float(timeout_s)),
            check=False,
        )
    except (subprocess.TimeoutExpired, OSError) as exc:
        fallback = _local_autonomy_plan(request_obj)
        fallback["fallback_reason"] = f"noesis_invocation_failed:{type(exc).__name__}"
        fallback["request_chars"] = len(alist_str)
        fallback["may_execute"] = False
        fallback["authoritative"] = False
        return fallback

    stdout = (proc.stdout or "").strip()
    if stdout:
        try:
            parsed = json.loads(stdout)
            if isinstance(parsed, dict):
                is_error = parsed.get("schema") == "tsotchke.noesis.autonomy-rpc-error.v1" or parsed.get("status") == "blocked"
                return {
                    "ok": (proc.returncode == 0) and (not is_error),
                    "status": "blocked" if is_error else "conditional_plan",
                    "reason": str(parsed.get("reason") or ("noesis_plan_emitted" if not is_error else "blocked")),
                    "producer": "noesis_cli",
                    "noesis_bin": resolved_bin,
                    "may_execute": False,
                    "authoritative": False,
                    "plan_id": str(parsed.get("plan_id") or ""),
                    "decision_digest": str(parsed.get("decision_digest") or ""),
                    "confidence_basis_points": int(parsed.get("confidence_basis_points", 0)),
                    "request_chars": len(alist_str),
                    "raw_carrier": stdout,
                    "raw_carrier_digest": _sha256_hex(stdout),
                    "consumer_plan": parsed,
                }
        except ValueError:
            pass

    fallback = _local_autonomy_plan(request_obj)
    fallback["fallback_reason"] = f"noesis_cli_rc_{proc.returncode}"
    fallback["cli_stdout_excerpt"] = stdout[:240]
    fallback["cli_stderr_excerpt"] = (proc.stderr or "").strip()[:240]
    fallback["request_chars"] = len(alist_str)
    fallback["may_execute"] = False
    fallback["authoritative"] = False
    return fallback


# ---------------------------------------------------------------------------
# ProofDAGEnvelope (Noesis Invariant I-8)
# ---------------------------------------------------------------------------


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _compute_node_digest(node: Mapping[str, Any]) -> str:
    body = {k: v for k, v in node.items() if k != "node_digest"}
    return _sha256_hex(_canonical_json(body))


def _compute_merkle_root(leaf_hashes: Sequence[str]) -> str:
    if not leaf_hashes:
        return _sha256_hex("empty-proof-dag")
    level = list(leaf_hashes)
    while len(level) > 1:
        nxt: List[str] = []
        for i in range(0, len(level), 2):
            left = level[i]
            right = level[i + 1] if i + 1 < len(level) else left
            nxt.append(_sha256_hex(f"{left}:{right}"))
        level = nxt
    return level[0]


def _compute_chain_head_hash(prev_chain_head_hash: str, merkle_root: str, ir_digest: str) -> str:
    return _sha256_hex(f"{prev_chain_head_hash}:{merkle_root}:{ir_digest}")


@dataclass(frozen=True)
class ProofDAGEnvelope:
    """Noesis Invariant I-8 replayable proof-DAG envelope with Merkle derivation root."""

    schema: str
    envelope_id: str
    timestamp_utc: str
    ir_digest: str
    nodes: List[Dict[str, Any]]
    uncertainty_distribution: Dict[str, float]
    entropy_nats: float
    confidence_bps: int
    merkle_root: str
    prev_chain_head_hash: str
    chain_head_hash: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ProofDAGEnvelope":
        return cls(
            schema=str(data["schema"]),
            envelope_id=str(data["envelope_id"]),
            timestamp_utc=str(data["timestamp_utc"]),
            ir_digest=str(data["ir_digest"]),
            nodes=[dict(n) for n in (data.get("nodes") or [])],
            uncertainty_distribution={
                str(k): float(v) for k, v in (data.get("uncertainty_distribution") or {}).items()
            },
            entropy_nats=float(data.get("entropy_nats", 0.0)),
            confidence_bps=int(data.get("confidence_bps", 0)),
            merkle_root=str(data["merkle_root"]),
            prev_chain_head_hash=str(data["prev_chain_head_hash"]),
            chain_head_hash=str(data["chain_head_hash"]),
        )

    @classmethod
    def build(
        cls,
        *,
        ir_digest: str,
        raw_nodes: Sequence[Mapping[str, Any]],
        uncertainty_distribution: Mapping[str, float],
        prev_chain_head_hash: str = GENESIS_CHAIN_HASH,
        timestamp_utc: Optional[str] = None,
    ) -> "ProofDAGEnvelope":
        """Build a canonical, Merkle-rooted ProofDAGEnvelope."""
        ts = timestamp_utc or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        # Normalize uncertainty distribution to sum to 1.0
        clean_dist: Dict[str, float] = {}
        for k, v in sorted(uncertainty_distribution.items()):
            fv = max(0.0, float(v))
            clean_dist[str(k)] = fv
        total = sum(clean_dist.values())
        if total <= 0.0:
            clean_dist = {"unknown": 1.0}
        else:
            clean_dist = {k: round(v / total, 6) for k, v in clean_dist.items()}
            # Adjust largest key so sum is exact 1.0 within float rounding
            diff = round(1.0 - sum(clean_dist.values()), 6)
            if diff != 0.0:
                top_k = max(clean_dist, key=lambda k: clean_dist[k])
                clean_dist[top_k] = round(max(0.0, clean_dist[top_k] + diff), 6)

        entropy = -sum(p * math.log(p) for p in clean_dist.values() if p > 0.0)
        max_p = max(clean_dist.values()) if clean_dist else 0.0
        confidence_bps = _clamp_bps(max_p * 10000.0, 0)

        sealed_nodes: List[Dict[str, Any]] = []
        leaf_hashes: List[str] = []
        for idx, raw in enumerate(raw_nodes):
            node = {
                "node_id": str(raw.get("node_id") or f"n{idx}"),
                "kind": str(raw.get("kind") or "derivation"),
                "parents": [str(p) for p in (raw.get("parents") or [])],
                "input_digest": str(raw.get("input_digest") or _sha256_hex(f"in:{idx}")),
                "output_digest": str(raw.get("output_digest") or _sha256_hex(f"out:{idx}")),
                "verdict": str(raw.get("verdict") or "pass"),
                "evidence": dict(raw.get("evidence") or {}),
            }
            node_digest = _compute_node_digest(node)
            node["node_digest"] = node_digest
            sealed_nodes.append(node)
            leaf_hashes.append(node_digest)

        merkle_root = _compute_merkle_root(leaf_hashes)
        chain_head_hash = _compute_chain_head_hash(prev_chain_head_hash, merkle_root, ir_digest)
        envelope_id = f"pdag-{chain_head_hash[:16]}"

        return cls(
            schema=PROOF_DAG_ENVELOPE_SCHEMA,
            envelope_id=envelope_id,
            timestamp_utc=ts,
            ir_digest=ir_digest,
            nodes=sealed_nodes,
            uncertainty_distribution=clean_dist,
            entropy_nats=round(entropy, 6),
            confidence_bps=confidence_bps,
            merkle_root=merkle_root,
            prev_chain_head_hash=prev_chain_head_hash,
            chain_head_hash=chain_head_hash,
        )

    def verify(self) -> Dict[str, Any]:
        """Verify DAG acyclicity, node digests, Merkle root, chain head, and uncertainty distribution."""
        errors: List[str] = []

        if self.schema != PROOF_DAG_ENVELOPE_SCHEMA:
            errors.append(f"unexpected_schema:{self.schema}")

        seen_ids: set[str] = set()
        leaf_hashes: List[str] = []
        for idx, node in enumerate(self.nodes):
            nid = str(node.get("node_id") or "")
            if not nid:
                errors.append(f"node[{idx}]:missing_node_id")
                continue
            if nid in seen_ids:
                errors.append(f"node[{idx}]:duplicate_node_id:{nid}")
            for parent in node.get("parents") or []:
                if str(parent) not in seen_ids:
                    errors.append(f"node[{idx}]:parent_not_topologically_prior:{parent}")
            recorded_digest = str(node.get("node_digest") or "")
            recomputed = _compute_node_digest(node)
            if recorded_digest != recomputed:
                errors.append(f"node[{idx}]:node_digest_mismatch:{nid}")
            leaf_hashes.append(recomputed)
            seen_ids.add(nid)

        recomputed_merkle = _compute_merkle_root(leaf_hashes)
        if recomputed_merkle != self.merkle_root:
            errors.append("merkle_root_mismatch")

        recomputed_chain = _compute_chain_head_hash(
            self.prev_chain_head_hash, recomputed_merkle, self.ir_digest
        )
        if recomputed_chain != self.chain_head_hash:
            errors.append("chain_head_hash_mismatch")

        if not self.uncertainty_distribution:
            errors.append("empty_uncertainty_distribution")
        else:
            probs = list(self.uncertainty_distribution.values())
            if any(p < 0.0 or p > 1.0 for p in probs):
                errors.append("uncertainty_probability_out_of_bounds")
            prob_sum = sum(probs)
            if abs(prob_sum - 1.0) > 1e-3:
                errors.append(f"uncertainty_distribution_unnormalized:{prob_sum:.6f}")

        return {
            "ok": len(errors) == 0,
            "envelope_id": self.envelope_id,
            "node_count": len(self.nodes),
            "merkle_root": self.merkle_root,
            "recomputed_merkle_root": recomputed_merkle,
            "chain_head_hash": self.chain_head_hash,
            "recomputed_chain_head_hash": recomputed_chain,
            "errors": errors,
        }


def certify_noesis_decision(
    noesis_carrier: Union[str, Mapping[str, Any]],
    envelope: Union[ProofDAGEnvelope, Mapping[str, Any]],
    expected_ir_digest: str,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Delegate to the Astra-21 4-step Noesis <-> certcheck <-> CE9 v2 adapter."""
    from .noesis_cert_adapter import certify_noesis_envelope

    return certify_noesis_envelope(
        noesis_carrier=noesis_carrier,
        envelope=envelope,
        expected_ir_digest=expected_ir_digest,
        **kwargs,
    )


__all__ = [
    "AUTONOMY_POLICY_SCHEMA",
    "AUTONOMY_REQUEST_KEYS",
    "AUTONOMY_REQUEST_SCHEMA",
    "COGNITIVE_FRAME_SCHEMA",
    "DEFAULT_BLOCKED_THRESHOLD_BPS",
    "DEFAULT_MODE_ANCHORS",
    "DEFAULT_REQUESTED_MODE_BIAS_SQUARED",
    "GENESIS_CHAIN_HASH",
    "MODE_POLICY_SCHEMA",
    "MODE_REQUEST_KEYS",
    "MODE_REQUEST_SCHEMA",
    "NOESIS_MODE_ORDER",
    "NOESIS_REQUEST_MAX_CHARS",
    "NOESIS_REQUEST_MAX_DEPTH",
    "NoesisSymbol",
    "PROOF_DAG_ENVELOPE_SCHEMA",
    "ProofDAGEnvelope",
    "SEMANTIC_TASK_STATE_SCHEMA",
    "certify_noesis_decision",
    "compute_semantic_state_digest",
    "discover_noesis_binaries",
    "format_eshkol_datum",
    "normalize_autonomy_job",
    "normalize_autonomy_policy",
    "normalize_cognitive_frame",
    "normalize_mode_policy",
    "normalize_semantic_state",
    "run_noesis_autonomy_plan",
    "run_noesis_mode_decision",
    "serialize_noesis_autonomy_request",
    "serialize_noesis_mode_request",
    "validate_bounded_datum",
]
