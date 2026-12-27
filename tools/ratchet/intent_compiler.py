"""Typed-Intent Cognitive Compiler Front Door (`compile(intent) -> Typed Verifiable IR`).

Implements Eshkol MCP v3.0:
  1. Honesty Ledger (`check_honesty_ledger`): hard fail-closed substrate check over
     TCB manifest integrity, Tsotchke-chan active holds veto, Ratchet Continuity
     Ledger hash-chain integrity, and optional ICC doctor freshness.
  2. Typed Intent Lowering (`validate_intent`, `compile_intent`): QTT linearity
     (`0`, `1`, `affine`, `omega`) & effect capability (`read_only`, `sandbox_exec`,
     `mesh_exec`, `ratchet_admit`) checking, compile-time abstract-interpretation
     hard-failure rejection (`div_by_zero`, `domain_error`), canonical `EshkolCore`
     typed IR emission with content-addressed SHA-256 `ir_digest`, and Merkle IR
     memoization in `.icc/ratchet/merkle_ir_cache.json`.
  3. Noesis Strategy Arbitration: routes compiled IR through
     `noesis_bridge.run_noesis_mode_decision` (strictly non-authoritative) to pick
     an execution strategy (`retrieve_merkle_cache`, `execute_sandbox`,
     `execute_native`, `decompose_obligation`, `ask_clarification`,
     `halt_dirty_substrate`).
  4. Proof-DAG Envelope (Invariant I-8): seals every compilation stage into a
     replayable Merkle-rooted `ProofDAGEnvelope` chained to the continuity ledger.
  5. Compilation-Failure Meta-Optimization Feedback (`record_failure_feedback`,
     `get_failure_feedback_weights`): logs every rejected compilation or obligation
     to `.icc/ratchet/compilation_failure_feedback.jsonl` and exposes aggregated
     heuristic weight deltas for Noesis arbitration.

Copyright (C) tsotchke
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from .abstract_interpreter import abstract_interpret
from .continuity_ledger import GENESIS_HASH, RatchetContinuityLedger
from .noesis_bridge import (
    ProofDAGEnvelope,
    discover_noesis_binaries,
    run_noesis_mode_decision,
)
from .tcb_manifest import (
    build_tcb_manifest,
    check_tsotchke_holds,
    verify_tcb_manifest,
)


INTENT_IR_SCHEMA = "eshkol.core_intent_ir.v1"
MERKLE_CACHE_SCHEMA = "eshkol.merkle_ir_cache.v1"
FAILURE_FEEDBACK_SCHEMA = "eshkol.compilation_failure_feedback.v1"

E_DIRTY_SUBSTRATE = "E_DIRTY_SUBSTRATE"
E_HOLD_VETO = "E_HOLD_VETO"
E_ILL_TYPED_INTENT = "E_ILL_TYPED_INTENT"
E_CAPABILITY_ESCALATION = "E_CAPABILITY_ESCALATION"
E_ABSTRACT_CHECK_FAILED = "E_ABSTRACT_CHECK_FAILED"

VALID_DOMAINS = frozenset({"eval", "compile", "refactor", "proof", "fuzz", "predict", "ratchet"})
VALID_LINEARITIES = frozenset({"0", "1", "affine", "omega"})
VALID_EFFECT_CAPS = frozenset({"read_only", "sandbox_exec", "mesh_exec", "ratchet_admit"})
VALID_STRATEGIES = frozenset(
    {
        "retrieve_merkle_cache",
        "execute_sandbox",
        "execute_native",
        "decompose_obligation",
        "ask_clarification",
        "halt_dirty_substrate",
    }
)

# Effect capability privilege lattice (higher = more privileged)
_CAP_RANK: Dict[str, int] = {
    "read_only": 0,
    "sandbox_exec": 1,
    "mesh_exec": 2,
    "ratchet_admit": 3,
}

# Domain -> allowed effect capabilities
_DOMAIN_ALLOWED_CAPS: Dict[str, frozenset[str]] = {
    "eval": frozenset({"read_only", "sandbox_exec", "mesh_exec"}),
    "compile": frozenset({"read_only", "sandbox_exec", "mesh_exec"}),
    "refactor": frozenset({"read_only", "sandbox_exec"}),
    "proof": frozenset({"read_only", "sandbox_exec"}),
    "fuzz": frozenset({"read_only", "sandbox_exec", "mesh_exec"}),
    "predict": frozenset({"read_only"}),
    "ratchet": frozenset({"read_only", "sandbox_exec", "mesh_exec", "ratchet_admit"}),
}

HARD_ABSTRACT_FAILURE_KINDS = frozenset({"division_by_zero", "div_by_zero", "domain_error"})

DEFAULT_MAX_TIMEOUT_S = 3600.0
DEFAULT_MAX_MEMORY_MB = 65536


def _sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _default_merkle_cache_path(repo_root: Path) -> Path:
    return repo_root / ".icc" / "ratchet" / "merkle_ir_cache.json"


def _default_feedback_path(repo_root: Path) -> Path:
    return repo_root / ".icc" / "ratchet" / "compilation_failure_feedback.jsonl"


def _default_tcb_manifest_path(repo_root: Path) -> Path:
    return repo_root / ".icc" / "ratchet" / "tcb_manifest.json"


def _default_ledger_path(repo_root: Path) -> Path:
    return repo_root / ".icc" / "ratchet" / "continuity_ledger.jsonl"


def _discover_icc_binary(repo_root: Path) -> Optional[str]:
    """Dynamically locate `icc` without hardcoding personal paths."""
    if "ESHKOL_ICC_BIN" in os.environ:
        env_val = os.environ.get("ESHKOL_ICC_BIN", "").strip()
        if not env_val:
            return None
        p = Path(env_val).expanduser()
        return str(p.resolve()) if p.is_file() and os.access(p, os.X_OK) else None

    candidates = [repo_root.parent / "infinite_context_coder" / "bin" / "icc"]
    if repo_root.parent.name == ".worktrees" and len(repo_root.parents) >= 3:
        candidates.append(repo_root.parents[2] / "infinite_context_coder" / "bin" / "icc")
    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand.resolve())
    found = shutil.which("icc")
    return found


# ---------------------------------------------------------------------------
# 1. Honesty Ledger (Hard Fail-Closed Substrate Verification)
# ---------------------------------------------------------------------------


def check_honesty_ledger(
    repo_root: Optional[Union[str, Path]] = None,
    *,
    tcb_manifest_path: Optional[Union[str, Path]] = None,
    expected_tcb_manifest: Optional[Mapping[str, Any]] = None,
    require_pinned_tcb: bool = False,
    ledger_path: Optional[Union[str, Path]] = None,
    tsotchke_bin: Optional[str] = None,
    holds_override: Optional[Mapping[str, Any]] = None,
    check_icc_doctor: bool = False,
    icc_bin: Optional[str] = None,
    timeout_s: float = 5.0,
) -> Dict[str, Any]:
    """Verify substrate honesty across TCB manifest, active holds, continuity ledger, and optional ICC doctor.

    Fail-closed: if ANY hard gate is dirty or held, returns `honest = False` with
    exact `error_code` (`E_HOLD_VETO` or `E_DIRTY_SUBSTRATE`) and `blocking_reasons`.
    """
    root = Path(repo_root).expanduser().resolve() if repo_root is not None else _default_repo_root()
    blocking_reasons: List[str] = []
    error_code: Optional[str] = None

    # Gate (a): TCB manifest integrity
    tcb_path = Path(tcb_manifest_path) if tcb_manifest_path is not None else _default_tcb_manifest_path(root)
    if expected_tcb_manifest is not None:
        tcb_gate = verify_tcb_manifest(root, dict(expected_tcb_manifest))
        tcb_gate["pinned"] = True
        if not tcb_gate.get("ok"):
            blocking_reasons.append(
                f"tcb_manifest_tampered: modified={len(tcb_gate.get('modified_files', []))}, "
                f"missing={len(tcb_gate.get('missing_files', []))}, "
                f"unexpected={len(tcb_gate.get('unexpected_files', []))}"
            )
            error_code = error_code or E_DIRTY_SUBSTRATE
    elif tcb_path.is_file():
        try:
            tcb_gate = verify_tcb_manifest(root, tcb_path)
            tcb_gate["pinned"] = True
            tcb_gate["manifest_path"] = str(tcb_path)
            if not tcb_gate.get("ok"):
                blocking_reasons.append(
                    f"tcb_manifest_tampered: modified={len(tcb_gate.get('modified_files', []))}, "
                    f"missing={len(tcb_gate.get('missing_files', []))}, "
                    f"unexpected={len(tcb_gate.get('unexpected_files', []))}"
                )
                error_code = error_code or E_DIRTY_SUBSTRATE
        except (OSError, ValueError) as exc:
            tcb_gate = {
                "ok": False,
                "pinned": True,
                "verdict": "BLOCK_TCB_CORRUPT",
                "manifest_path": str(tcb_path),
                "detail": str(exc),
            }
            blocking_reasons.append(f"tcb_manifest_unreadable: {exc}")
            error_code = error_code or E_DIRTY_SUBSTRATE
    else:
        live_manifest = build_tcb_manifest(root)
        if require_pinned_tcb:
            tcb_gate = {
                "ok": False,
                "pinned": False,
                "verdict": "BLOCK_TCB_UNPINNED",
                "actual_sha256": live_manifest["tcb_manifest_sha256"],
                "file_count": live_manifest["file_count"],
                "manifest_path": str(tcb_path),
            }
            blocking_reasons.append("tcb_manifest_unpinned_and_required")
            error_code = error_code or E_DIRTY_SUBSTRATE
        else:
            tcb_gate = {
                "ok": True,
                "pinned": False,
                "verdict": "LIVE_UNPINNED",
                "actual_sha256": live_manifest["tcb_manifest_sha256"],
                "file_count": live_manifest["file_count"],
                "manifest_path": str(tcb_path),
            }

    # Gate (b): Tsotchke-chan active_holds veto
    if holds_override is not None:
        holds_gate = dict(holds_override)
    else:
        holds_gate = check_tsotchke_holds(tsotchke_bin=tsotchke_bin, timeout_sec=timeout_s)

    if holds_gate.get("has_active_holds"):
        blocking_reasons.append(
            f"tsotchke_active_holds_veto: count={len(holds_gate.get('holds') or [])}"
        )
        # Hold veto takes explicit precedence as E_HOLD_VETO
        error_code = E_HOLD_VETO

    # Gate (c): Ratchet Continuity Ledger hash-chain integrity
    lpath = Path(ledger_path) if ledger_path is not None else _default_ledger_path(root)
    ledger = RatchetContinuityLedger(lpath)
    ledger_gate = ledger.verify_chain()
    ledger_gate["ledger_path"] = str(lpath)
    if not ledger_gate.get("ok"):
        blocking_reasons.append(
            f"continuity_ledger_corrupt: {'; '.join(ledger_gate.get('errors') or ['chain_mismatch'])}"
        )
        error_code = error_code or E_DIRTY_SUBSTRATE

    # Gate (d): Optional ICC doctor freshness
    icc_gate: Dict[str, Any] = {
        "checked": bool(check_icc_doctor),
        "ok": True,
        "available": False,
        "verdict": "SKIPPED",
    }
    if check_icc_doctor:
        resolved_icc = icc_bin if icc_bin is not None else _discover_icc_binary(root)
        if not resolved_icc:
            icc_gate = {
                "checked": True,
                "ok": True,
                "available": False,
                "verdict": "UNAVAILABLE",
            }
        else:
            try:
                proc = subprocess.run(
                    [resolved_icc, "doctor", "--repo", str(root)],
                    capture_output=True,
                    text=True,
                    timeout=max(1.0, float(timeout_s)),
                    check=False,
                )
                icc_ok = proc.returncode == 0
                icc_gate = {
                    "checked": True,
                    "ok": icc_ok,
                    "available": True,
                    "verdict": "FRESH" if icc_ok else "STALE_OR_ERROR",
                    "returncode": proc.returncode,
                    "stdout_excerpt": (proc.stdout or "").strip()[:240],
                }
                if not icc_ok:
                    blocking_reasons.append(f"icc_doctor_failed: rc={proc.returncode}")
                    error_code = error_code or E_DIRTY_SUBSTRATE
            except (subprocess.TimeoutExpired, OSError) as exc:
                icc_gate = {
                    "checked": True,
                    "ok": False,
                    "available": True,
                    "verdict": "ERROR",
                    "detail": str(exc),
                }
                blocking_reasons.append(f"icc_doctor_error: {exc}")
                error_code = error_code or E_DIRTY_SUBSTRATE

    honest = len(blocking_reasons) == 0
    return {
        "honest": honest,
        "error_code": None if honest else (error_code or E_DIRTY_SUBSTRATE),
        "verdict": "HONEST_SUBSTRATE" if honest else (error_code or E_DIRTY_SUBSTRATE),
        "blocking_reasons": blocking_reasons,
        "chain_head_hash": str(ledger_gate.get("chain_head") or GENESIS_HASH),
        "gates": {
            "tcb_manifest": tcb_gate,
            "active_holds": holds_gate,
            "continuity_ledger": ledger_gate,
            "icc_doctor": icc_gate,
        },
        "noesis_bridge": discover_noesis_binaries(repo_root=root),
    }


# ---------------------------------------------------------------------------
# 2. Compilation-Failure Meta-Optimization Feedback
# ---------------------------------------------------------------------------


_DEFAULT_PIVOT_MAP: Dict[str, Tuple[str, float]] = {
    E_DIRTY_SUBSTRATE: ("halt_dirty_substrate", -0.25),
    E_HOLD_VETO: ("halt_dirty_substrate", -0.35),
    E_ILL_TYPED_INTENT: ("ask_clarification", -0.15),
    E_CAPABILITY_ESCALATION: ("decompose_obligation", -0.20),
    E_ABSTRACT_CHECK_FAILED: ("decompose_obligation", -0.20),
}


def record_failure_feedback(
    *,
    failure_class: str,
    error_code: str,
    domain: str,
    counterexample: Any,
    suggested_strategy_pivot: Optional[str] = None,
    heuristic_weight_delta: Optional[float] = None,
    feedback_path: Optional[Union[str, Path]] = None,
    repo_root: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Append a structured compilation-failure feedback record for meta-optimization."""
    root = Path(repo_root).expanduser().resolve() if repo_root is not None else _default_repo_root()
    fpath = Path(feedback_path) if feedback_path is not None else _default_feedback_path(root)

    default_pivot, default_delta = _DEFAULT_PIVOT_MAP.get(error_code, ("decompose_obligation", -0.10))
    pivot = suggested_strategy_pivot or default_pivot
    delta = float(default_delta if heuristic_weight_delta is None else heuristic_weight_delta)

    record = {
        "schema": FAILURE_FEEDBACK_SCHEMA,
        "timestamp_utc": _utc_now(),
        "failure_class": str(failure_class),
        "error_code": str(error_code),
        "domain": str(domain),
        "counterexample": counterexample,
        "suggested_strategy_pivot": str(pivot),
        "heuristic_weight_delta": round(delta, 6),
    }
    record["record_digest"] = _sha256_hex(_canonical_json(record))

    fpath.parent.mkdir(parents=True, exist_ok=True)
    with fpath.open("a", encoding="utf-8") as fh:
        fh.write(_canonical_json(record) + "\n")
    return record


def get_failure_feedback_weights(
    feedback_path: Optional[Union[str, Path]] = None,
    *,
    repo_root: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Aggregate heuristic weight adjustments from `.icc/ratchet/compilation_failure_feedback.jsonl`."""
    root = Path(repo_root).expanduser().resolve() if repo_root is not None else _default_repo_root()
    fpath = Path(feedback_path) if feedback_path is not None else _default_feedback_path(root)

    by_failure_class: Dict[str, int] = {}
    by_error_code: Dict[str, int] = {}
    strategy_weight_deltas: Dict[str, float] = {}
    domain_failure_counts: Dict[str, int] = {}
    total = 0

    if fpath.is_file():
        for raw_line in fpath.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if not isinstance(rec, dict):
                continue
            total += 1
            fc = str(rec.get("failure_class") or "unknown")
            ec = str(rec.get("error_code") or "unknown")
            dom = str(rec.get("domain") or "unknown")
            pivot = str(rec.get("suggested_strategy_pivot") or "decompose_obligation")
            try:
                delta = float(rec.get("heuristic_weight_delta", 0.0))
            except (TypeError, ValueError):
                delta = 0.0

            by_failure_class[fc] = by_failure_class.get(fc, 0) + 1
            by_error_code[ec] = by_error_code.get(ec, 0) + 1
            domain_failure_counts[dom] = domain_failure_counts.get(dom, 0) + 1
            # Negative deltas penalize direct execution and boost the suggested pivot
            strategy_weight_deltas[pivot] = round(
                strategy_weight_deltas.get(pivot, 0.0) + abs(delta), 6
            )
            strategy_weight_deltas["execute_native"] = round(
                strategy_weight_deltas.get("execute_native", 0.0) - abs(delta) * 0.5, 6
            )

    return {
        "feedback_path": str(fpath),
        "total_failures": total,
        "by_failure_class": by_failure_class,
        "by_error_code": by_error_code,
        "domain_failure_counts": domain_failure_counts,
        "strategy_weight_deltas": strategy_weight_deltas,
    }


# ---------------------------------------------------------------------------
# 3. Typed Intent Schema Validation & QTT Capability Checking
# ---------------------------------------------------------------------------


def _normalize_linearity(raw: Any) -> Optional[str]:
    if isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        s = str(raw)
    elif isinstance(raw, str):
        s = raw.strip().lower()
    else:
        return None
    return s if s in VALID_LINEARITIES else None


def validate_intent(
    intent: Mapping[str, Any],
    *,
    allowed_effect_caps: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Validate typed intent schema, QTT linearity, effect capabilities, and budget."""
    if not isinstance(intent, Mapping):
        return {
            "ok": False,
            "error_code": E_ILL_TYPED_INTENT,
            "errors": ["intent must be a JSON object"],
        }

    errors: List[str] = []
    escalation_errors: List[str] = []

    goal = intent.get("goal")
    if not isinstance(goal, str) or not goal.strip():
        errors.append("goal must be a non-empty string")
    goal_clean = goal.strip() if isinstance(goal, str) else ""

    domain = intent.get("domain")
    if not isinstance(domain, str) or domain not in VALID_DOMAINS:
        errors.append(f"domain must be one of {sorted(VALID_DOMAINS)}, got {domain!r}")
    domain_clean = domain if isinstance(domain, str) and domain in VALID_DOMAINS else ""

    default_linearity_raw = intent.get("linearity", "affine")
    default_linearity = _normalize_linearity(default_linearity_raw)
    if default_linearity is None:
        errors.append(
            f"linearity must be one of {sorted(VALID_LINEARITIES)}, got {default_linearity_raw!r}"
        )
        default_linearity = "affine"

    # Parse effect_caps: either list of strings or list of {"cap": ..., "linearity": ...}
    raw_caps = intent.get("effect_caps")
    if not isinstance(raw_caps, list) or len(raw_caps) == 0:
        errors.append("effect_caps must be a non-empty list")
        parsed_caps: List[Dict[str, str]] = []
    else:
        parsed_caps = []
        seen_caps: set[str] = set()
        for idx, item in enumerate(raw_caps):
            if isinstance(item, str):
                cap_name = item.strip()
                cap_lin = default_linearity
            elif isinstance(item, Mapping):
                cap_name = str(item.get("cap") or item.get("capability") or "").strip()
                lin_raw = item.get("linearity", default_linearity)
                lin_norm = _normalize_linearity(lin_raw)
                if lin_norm is None:
                    errors.append(f"effect_caps[{idx}].linearity invalid: {lin_raw!r}")
                    continue
                cap_lin = lin_norm
            else:
                errors.append(f"effect_caps[{idx}] must be string or object")
                continue

            if cap_name not in VALID_EFFECT_CAPS:
                errors.append(
                    f"effect_caps[{idx}] unknown capability {cap_name!r}; valid={sorted(VALID_EFFECT_CAPS)}"
                )
                continue
            if cap_name in seen_caps:
                continue
            seen_caps.add(cap_name)
            parsed_caps.append({"cap": cap_name, "linearity": cap_lin})

    # QTT linearity & capability escalation checks
    allowed_set = (
        frozenset(str(c).strip() for c in allowed_effect_caps)
        if allowed_effect_caps is not None
        else None
    )
    domain_caps = _DOMAIN_ALLOWED_CAPS.get(domain_clean, frozenset())

    for entry in parsed_caps:
        cap = entry["cap"]
        lin = entry["linearity"]
        if allowed_set is not None and cap not in allowed_set:
            escalation_errors.append(
                f"capability {cap!r} exceeds caller allowed_effect_caps {sorted(allowed_set)}"
            )
        if domain_clean and cap not in domain_caps:
            escalation_errors.append(
                f"capability {cap!r} is not permitted for domain {domain_clean!r} (allowed={sorted(domain_caps)})"
            )
        if lin == "0" and cap != "read_only":
            escalation_errors.append(
                f"QTT linearity '0' (erased/static) forbids runtime effect capability {cap!r}"
            )
        if cap == "ratchet_admit" and lin not in ("1", "affine"):
            escalation_errors.append(
                f"capability 'ratchet_admit' requires linear ('1') or 'affine' QTT grade, got {lin!r}"
            )

    # Budget validation
    budget = intent.get("budget")
    if not isinstance(budget, Mapping):
        errors.append("budget must be an object with timeout_s and max_memory_mb")
        norm_budget = {"timeout_s": 30.0, "max_memory_mb": 512}
    else:
        t_raw = budget.get("timeout_s")
        m_raw = budget.get("max_memory_mb")
        try:
            t_val = float(t_raw)  # type: ignore[arg-type]
            if t_val <= 0.0 or t_val > DEFAULT_MAX_TIMEOUT_S:
                errors.append(f"budget.timeout_s must be in (0, {DEFAULT_MAX_TIMEOUT_S}], got {t_val}")
        except (TypeError, ValueError):
            errors.append(f"budget.timeout_s must be a positive number, got {t_raw!r}")
            t_val = 30.0
        try:
            m_val = int(m_raw)  # type: ignore[arg-type]
            if m_val <= 0 or m_val > DEFAULT_MAX_MEMORY_MB:
                errors.append(f"budget.max_memory_mb must be in (0, {DEFAULT_MAX_MEMORY_MB}], got {m_val}")
        except (TypeError, ValueError):
            errors.append(f"budget.max_memory_mb must be a positive integer, got {m_raw!r}")
            m_val = 512
        norm_budget = {"timeout_s": round(t_val, 3), "max_memory_mb": m_val}

    # Optional fields validation
    code = intent.get("code")
    if code is not None and not isinstance(code, str):
        errors.append("code must be a string when provided")

    touched_files = intent.get("touched_files")
    norm_files: List[str] = []
    if touched_files is not None:
        if not isinstance(touched_files, list) or not all(isinstance(f, str) for f in touched_files):
            errors.append("touched_files must be a list of strings")
        else:
            norm_files = sorted({f.strip() for f in touched_files if f.strip()})

    pre_conditions = intent.get("pre_conditions")
    norm_pre: List[str] = []
    if pre_conditions is not None:
        if not isinstance(pre_conditions, list) or not all(isinstance(p, str) for p in pre_conditions):
            errors.append("pre_conditions must be a list of strings")
        else:
            norm_pre = [p.strip() for p in pre_conditions if p.strip()]

    post_conditions = intent.get("post_conditions")
    norm_post: List[str] = []
    if post_conditions is not None:
        if not isinstance(post_conditions, list) or not all(isinstance(p, str) for p in post_conditions):
            errors.append("post_conditions must be a list of strings")
        else:
            norm_post = [p.strip() for p in post_conditions if p.strip()]

    if errors:
        return {
            "ok": False,
            "error_code": E_ILL_TYPED_INTENT,
            "errors": errors + escalation_errors,
        }
    if escalation_errors:
        return {
            "ok": False,
            "error_code": E_CAPABILITY_ESCALATION,
            "errors": escalation_errors,
        }

    # Sort caps canonically by privilege rank then name
    parsed_caps.sort(key=lambda e: (_CAP_RANK.get(e["cap"], 99), e["cap"]))
    max_cap = parsed_caps[-1]["cap"]

    return {
        "ok": True,
        "normalized_intent": {
            "goal": goal_clean,
            "domain": domain_clean,
            "effect_caps": parsed_caps,
            "max_effect_cap": max_cap,
            "budget": norm_budget,
            "code": code if isinstance(code, str) and code.strip() else None,
            "touched_files": norm_files,
            "pre_conditions": norm_pre,
            "post_conditions": norm_post,
        },
    }


# ---------------------------------------------------------------------------
# 4. Merkle IR Cache
# ---------------------------------------------------------------------------


def _load_merkle_cache(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        return {"schema": MERKLE_CACHE_SCHEMA, "entries": {}}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("entries"), dict):
            return data
    except (OSError, ValueError):
        pass
    return {"schema": MERKLE_CACHE_SCHEMA, "entries": {}}


def _save_merkle_cache(path: Path, cache: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cache, indent=2, sort_keys=True) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# 5. Canonical EshkolCore IR Builder & Noesis Strategy Selection
# ---------------------------------------------------------------------------


def _build_core_ir(
    norm_intent: Mapping[str, Any],
    abstract_report: Optional[Mapping[str, Any]],
) -> Tuple[Dict[str, Any], str]:
    """Emit canonical typed EshkolCore-style IR plan and its content-addressed SHA-256 digest."""
    domain = norm_intent["domain"]
    max_cap = norm_intent["max_effect_cap"]

    # Determine typed lowering target stages
    stages: List[Dict[str, Any]] = [
        {"stage": "honesty_gate", "effect": "read_only"},
        {"stage": "intent_typecheck", "effect": "read_only"},
    ]
    if norm_intent["code"]:
        stages.append({"stage": "abstract_interpret", "effect": "read_only"})
    if domain == "eval":
        stages.append({"stage": "eval_dispatch", "effect": max_cap})
    elif domain == "compile":
        stages.append({"stage": "llvm_codegen", "effect": max_cap})
    elif domain == "refactor":
        stages.append({"stage": "refactor_slice", "effect": max_cap})
    elif domain == "proof":
        stages.append({"stage": "proof_verify", "effect": max_cap})
    elif domain == "fuzz":
        stages.append({"stage": "emi_fuzz_shrink", "effect": max_cap})
    elif domain == "predict":
        stages.append({"stage": "world_model_predict", "effect": "read_only"})
    elif domain == "ratchet":
        stages.append({"stage": "ratchet_admit_gate", "effect": max_cap})

    ir_body: Dict[str, Any] = {
        "schema": INTENT_IR_SCHEMA,
        "core_form": "EshkolCore.IntentPlan",
        "domain": domain,
        "goal": norm_intent["goal"],
        "effect_caps": norm_intent["effect_caps"],
        "max_effect_cap": max_cap,
        "budget": norm_intent["budget"],
        "code_sha256": _sha256_hex(norm_intent["code"]) if norm_intent["code"] else None,
        "touched_files": norm_intent["touched_files"],
        "pre_conditions": norm_intent["pre_conditions"],
        "post_conditions": norm_intent["post_conditions"],
        "stages": stages,
        "abstract_summary": (
            {
                "risk_tier": abstract_report.get("risk_tier"),
                "finding_count": len(abstract_report.get("findings") or []),
            }
            if abstract_report is not None
            else None
        ),
    }
    ir_digest = _sha256_hex(_canonical_json(ir_body))
    ir_body["ir_digest"] = ir_digest
    return ir_body, ir_digest


def _select_strategy(
    norm_intent: Mapping[str, Any],
    merkle_hit: bool,
    noesis_decision: Mapping[str, Any],
    feedback_weights: Mapping[str, Any],
) -> Tuple[str, Dict[str, float]]:
    """Map Noesis mode arbitration + Merkle cache + meta-weights to a canonical strategy."""
    selected_mode = str(noesis_decision.get("selected_mode") or "execution")
    domain = norm_intent["domain"]
    max_cap = norm_intent["max_effect_cap"]
    touched = norm_intent["touched_files"]
    goal_words = len(norm_intent["goal"].split())

    # Base calibrated strategy scores before normalization
    scores: Dict[str, float] = {
        "retrieve_merkle_cache": 0.05,
        "execute_sandbox": 0.10,
        "execute_native": 0.10,
        "decompose_obligation": 0.10,
        "ask_clarification": 0.05,
        "halt_dirty_substrate": 0.01,
    }

    if merkle_hit:
        strategy = "retrieve_merkle_cache"
        scores["retrieve_merkle_cache"] = 0.85
    elif selected_mode == "waiting" or goal_words < 2:
        strategy = "ask_clarification"
        scores["ask_clarification"] = 0.80
    elif selected_mode in ("reasoning", "coding") or len(touched) > 5:
        strategy = "decompose_obligation"
        scores["decompose_obligation"] = 0.75
    elif max_cap == "sandbox_exec" or domain in ("eval", "fuzz"):
        strategy = "execute_sandbox"
        scores["execute_sandbox"] = 0.80
    else:
        strategy = "execute_native"
        scores["execute_native"] = 0.80

    # Apply bounded meta-optimizer feedback deltas
    deltas = feedback_weights.get("strategy_weight_deltas") or {}
    for k, delta in deltas.items():
        if k in scores:
            scores[k] = max(0.01, scores[k] + max(-0.25, min(0.25, float(delta))))

    total = sum(scores.values())
    dist = {k: round(v / total, 6) for k, v in sorted(scores.items())}
    return strategy, dist


# ---------------------------------------------------------------------------
# 6. Primary Public Compiler Entrypoint
# ---------------------------------------------------------------------------


def compile_intent(
    intent: Mapping[str, Any],
    *,
    repo_root: Optional[Union[str, Path]] = None,
    tcb_manifest_path: Optional[Union[str, Path]] = None,
    expected_tcb_manifest: Optional[Mapping[str, Any]] = None,
    require_pinned_tcb: bool = False,
    ledger_path: Optional[Union[str, Path]] = None,
    merkle_cache_path: Optional[Union[str, Path]] = None,
    feedback_path: Optional[Union[str, Path]] = None,
    tsotchke_bin: Optional[str] = None,
    holds_override: Optional[Mapping[str, Any]] = None,
    check_icc_doctor: bool = False,
    icc_bin: Optional[str] = None,
    noesis_bin: Optional[str] = None,
    allowed_effect_caps: Optional[Sequence[str]] = None,
    bypass_cache: bool = False,
    timeout_s: float = 15.0,
) -> Dict[str, Any]:
    """Compile a typed intent into verifiable EshkolCore IR with Honesty Ledger & Noesis arbitration.

    Pipeline:
      Honesty Ledger -> Typed Intent & QTT Check -> Compile-Time Abstract Interpretation
      -> Canonical EshkolCore IR -> Merkle IR Cache Lookup -> Noesis Mode Arbitration
      -> Proof-DAG Envelope (Invariant I-8) -> Failure Feedback on any rejection.
    """
    root = Path(repo_root).expanduser().resolve() if repo_root is not None else _default_repo_root()
    mcache_path = Path(merkle_cache_path) if merkle_cache_path is not None else _default_merkle_cache_path(root)
    fpath = Path(feedback_path) if feedback_path is not None else _default_feedback_path(root)

    raw_domain = str(intent.get("domain") or "unknown") if isinstance(intent, Mapping) else "unknown"
    dag_nodes: List[Dict[str, Any]] = []

    # Step 1: Hard Fail-Closed Honesty Ledger
    honesty = check_honesty_ledger(
        repo_root=root,
        tcb_manifest_path=tcb_manifest_path,
        expected_tcb_manifest=expected_tcb_manifest,
        require_pinned_tcb=require_pinned_tcb,
        ledger_path=ledger_path,
        tsotchke_bin=tsotchke_bin,
        holds_override=holds_override,
        check_icc_doctor=check_icc_doctor,
        icc_bin=icc_bin,
        timeout_s=min(5.0, timeout_s),
    )
    prev_chain_head = honesty["chain_head_hash"]
    dag_nodes.append(
        {
            "node_id": "honesty_ledger",
            "kind": "substrate_gate",
            "parents": [],
            "input_digest": _sha256_hex(f"honesty:{root}"),
            "output_digest": _sha256_hex(_canonical_json(honesty)),
            "verdict": "pass" if honesty["honest"] else "fail",
            "evidence": {
                "honest": honesty["honest"],
                "verdict": honesty["verdict"],
                "blocking_reasons": honesty["blocking_reasons"],
            },
        }
    )

    if not honesty["honest"]:
        err_code = honesty["error_code"] or E_DIRTY_SUBSTRATE
        fb = record_failure_feedback(
            failure_class="honesty_ledger_refusal",
            error_code=err_code,
            domain=raw_domain,
            counterexample={"blocking_reasons": honesty["blocking_reasons"]},
            suggested_strategy_pivot="halt_dirty_substrate",
            feedback_path=fpath,
            repo_root=root,
        )
        refusal_digest = _sha256_hex(f"refusal:{err_code}:{_canonical_json(honesty['blocking_reasons'])}")
        envelope = ProofDAGEnvelope.build(
            ir_digest=refusal_digest,
            raw_nodes=dag_nodes,
            uncertainty_distribution={"halt_dirty_substrate": 1.0},
            prev_chain_head_hash=prev_chain_head,
        )
        return {
            "ok": False,
            "compiled": False,
            "error_code": err_code,
            "strategy": "halt_dirty_substrate",
            "message": f"Honesty Ledger refused compilation: {'; '.join(honesty['blocking_reasons'])}",
            "honesty_ledger": honesty,
            "ir": None,
            "ir_digest": None,
            "merkle_cache_hit": False,
            "noesis_arbitration": None,
            "proof_dag_envelope": envelope.to_dict(),
            "proof_dag_verified": envelope.verify()["ok"],
            "failure_feedback": fb,
        }

    # Step 2: Typed Intent & QTT Capability Validation
    val = validate_intent(intent, allowed_effect_caps=allowed_effect_caps)
    dag_nodes.append(
        {
            "node_id": "intent_typecheck",
            "kind": "qtt_typecheck",
            "parents": ["honesty_ledger"],
            "input_digest": _sha256_hex(_canonical_json(intent) if isinstance(intent, Mapping) else repr(intent)),
            "output_digest": _sha256_hex(_canonical_json(val)),
            "verdict": "pass" if val["ok"] else "fail",
            "evidence": {"ok": val["ok"], "error_code": val.get("error_code"), "errors": val.get("errors", [])},
        }
    )

    if not val["ok"]:
        err_code = str(val["error_code"])
        fb = record_failure_feedback(
            failure_class="intent_type_or_capability_error",
            error_code=err_code,
            domain=raw_domain,
            counterexample={"errors": val["errors"]},
            feedback_path=fpath,
            repo_root=root,
        )
        refusal_digest = _sha256_hex(f"refusal:{err_code}:{_canonical_json(val['errors'])}")
        pivot = fb["suggested_strategy_pivot"]
        envelope = ProofDAGEnvelope.build(
            ir_digest=refusal_digest,
            raw_nodes=dag_nodes,
            uncertainty_distribution={pivot: 0.9, "halt_dirty_substrate": 0.1},
            prev_chain_head_hash=prev_chain_head,
        )
        return {
            "ok": False,
            "compiled": False,
            "error_code": err_code,
            "strategy": pivot,
            "message": f"Intent rejected at compile time: {'; '.join(val['errors'])}",
            "errors": val["errors"],
            "honesty_ledger": honesty,
            "ir": None,
            "ir_digest": None,
            "merkle_cache_hit": False,
            "noesis_arbitration": None,
            "proof_dag_envelope": envelope.to_dict(),
            "proof_dag_verified": envelope.verify()["ok"],
            "failure_feedback": fb,
        }

    norm_intent = val["normalized_intent"]
    domain = norm_intent["domain"]

    # Step 3: Compile-Time Abstract Interpretation (when .esk code provided)
    abstract_report: Optional[Dict[str, Any]] = None
    hard_findings: List[Dict[str, Any]] = []
    if norm_intent["code"]:
        abstract_report = abstract_interpret(norm_intent["code"])
        for finding in abstract_report.get("findings") or []:
            kind = str(finding.get("kind") or "")
            sev = str(finding.get("severity") or "").lower()
            if kind in HARD_ABSTRACT_FAILURE_KINDS and sev in ("high", "error", "critical"):
                hard_findings.append(finding)

    dag_nodes.append(
        {
            "node_id": "abstract_check",
            "kind": "abstract_interpretation",
            "parents": ["intent_typecheck"],
            "input_digest": _sha256_hex(norm_intent["code"] or "no-code"),
            "output_digest": _sha256_hex(_canonical_json(abstract_report or {"skipped": True})),
            "verdict": "fail" if hard_findings else "pass",
            "evidence": {
                "checked": norm_intent["code"] is not None,
                "hard_failure_count": len(hard_findings),
                "hard_failure_kinds": [f.get("kind") for f in hard_findings],
            },
        }
    )

    if hard_findings:
        fb = record_failure_feedback(
            failure_class="abstract_interpretation_hard_failure",
            error_code=E_ABSTRACT_CHECK_FAILED,
            domain=domain,
            counterexample={
                "code": norm_intent["code"],
                "hard_findings": hard_findings,
            },
            suggested_strategy_pivot="decompose_obligation",
            feedback_path=fpath,
            repo_root=root,
        )
        refusal_digest = _sha256_hex(f"refusal:{E_ABSTRACT_CHECK_FAILED}:{_canonical_json(hard_findings)}")
        envelope = ProofDAGEnvelope.build(
            ir_digest=refusal_digest,
            raw_nodes=dag_nodes,
            uncertainty_distribution={"decompose_obligation": 0.85, "ask_clarification": 0.15},
            prev_chain_head_hash=prev_chain_head,
        )
        return {
            "ok": False,
            "compiled": False,
            "error_code": E_ABSTRACT_CHECK_FAILED,
            "strategy": "decompose_obligation",
            "message": (
                "Abstract interpreter rejected code at compile time: "
                + "; ".join(f"{f.get('kind')}: {f.get('message')}" for f in hard_findings)
            ),
            "abstract_report": abstract_report,
            "hard_findings": hard_findings,
            "honesty_ledger": honesty,
            "ir": None,
            "ir_digest": None,
            "merkle_cache_hit": False,
            "noesis_arbitration": None,
            "proof_dag_envelope": envelope.to_dict(),
            "proof_dag_verified": envelope.verify()["ok"],
            "failure_feedback": fb,
        }

    # Step 4: Emit Canonical EshkolCore IR & Merkle Cache Lookup
    ir_plan, ir_digest = _build_core_ir(norm_intent, abstract_report)
    dag_nodes.append(
        {
            "node_id": "ir_lowering",
            "kind": "core_ir_emit",
            "parents": ["abstract_check"],
            "input_digest": _sha256_hex(_canonical_json(norm_intent)),
            "output_digest": ir_digest,
            "verdict": "pass",
            "evidence": {"ir_digest": ir_digest, "stage_count": len(ir_plan["stages"])},
        }
    )

    cache = _load_merkle_cache(mcache_path)
    entries = cache.setdefault("entries", {})
    merkle_hit = (not bypass_cache) and (ir_digest in entries)

    dag_nodes.append(
        {
            "node_id": "merkle_lookup",
            "kind": "merkle_memoization",
            "parents": ["ir_lowering"],
            "input_digest": ir_digest,
            "output_digest": _sha256_hex(f"merkle:{ir_digest}:{'hit' if merkle_hit else 'miss'}"),
            "verdict": "hit" if merkle_hit else "miss",
            "evidence": {"merkle_cache_hit": merkle_hit, "cache_path": str(mcache_path)},
        }
    )

    # Step 5: Noesis Mode-Decision Arbitration (Always Non-Authoritative)
    feedback_weights = get_failure_feedback_weights(feedback_path=fpath, repo_root=root)
    domain_failures = int((feedback_weights.get("domain_failure_counts") or {}).get(domain, 0))
    clarity_bps = max(3500, min(9800, 9200 - domain_failures * 350))
    readiness_bps = 9500 if (norm_intent["code"] or norm_intent["touched_files"]) else 8500
    if len(norm_intent["goal"].split()) < 2:
        clarity_bps = 2500
        readiness_bps = 1500

    requested_mode = {
        "eval": "execution",
        "compile": "execution",
        "fuzz": "execution",
        "proof": "verification",
        "ratchet": "verification",
        "predict": "reflection",
        "refactor": "coding",
    }.get(domain, "execution")

    noesis_frame = {
        "frame_id": f"intent-{ir_digest[:12]}",
        "epoch": 1,
        "goal": norm_intent["goal"],
        "input_digest": ir_digest,
        "context_digest": prev_chain_head,
        "policy_version": "eshkol-intent-policy-v1",
        "requested_mode": requested_mode,
        "constraints": [e["cap"] for e in norm_intent["effect_caps"]],
    }
    noesis_state = {
        "task_id": f"task-{ir_digest[:12]}",
        "problem_clarity_bps": clarity_bps,
        "evidence_coverage_bps": 9000 if honesty["honest"] else 2000,
        "specification_bps": 9500 if norm_intent["post_conditions"] else 8800,
        "artifact_bps": 10000 if norm_intent["code"] else 7500,
        "execution_readiness_bps": readiness_bps,
        "verification_coverage_bps": 4500 if abstract_report is not None else 2500,
        "reflection_demand_bps": min(9000, 1500 + domain_failures * 500),
        "blockage_bps": 0,
    }
    noesis_arb = run_noesis_mode_decision(
        frame=noesis_frame,
        semantic_state=noesis_state,
        mode_policy=None,
        timeout_s=timeout_s,
        repo_root=root,
        noesis_bin=noesis_bin,
    )
    # Belt-and-suspenders enforcement of non-authority
    noesis_arb["may_execute"] = False
    noesis_arb["authoritative"] = False

    strategy, uncertainty_dist = _select_strategy(
        norm_intent, merkle_hit, noesis_arb, feedback_weights
    )

    dag_nodes.append(
        {
            "node_id": "noesis_arbitration",
            "kind": "noesis_mode_decision",
            "parents": ["merkle_lookup"],
            "input_digest": ir_digest,
            "output_digest": str(noesis_arb.get("decision_digest") or _sha256_hex(strategy)),
            "verdict": strategy,
            "evidence": {
                "producer": noesis_arb.get("producer"),
                "selected_mode": noesis_arb.get("selected_mode"),
                "may_execute": False,
                "authoritative": False,
                "strategy": strategy,
            },
        }
    )

    # Step 6: Seal Proof-DAG Envelope (Invariant I-8)
    envelope = ProofDAGEnvelope.build(
        ir_digest=ir_digest,
        raw_nodes=dag_nodes,
        uncertainty_distribution=uncertainty_dist,
        prev_chain_head_hash=prev_chain_head,
    )
    verification = envelope.verify()

    # Store in Merkle IR cache on miss (or update hit count)
    if merkle_hit:
        cached_entry = entries[ir_digest]
        cached_entry["hit_count"] = int(cached_entry.get("hit_count", 0)) + 1
        cached_entry["last_hit_utc"] = _utc_now()
    else:
        entries[ir_digest] = {
            "ir_digest": ir_digest,
            "domain": domain,
            "goal": norm_intent["goal"],
            "strategy": strategy,
            "envelope_id": envelope.envelope_id,
            "merkle_root": envelope.merkle_root,
            "created_utc": _utc_now(),
            "hit_count": 0,
        }
    _save_merkle_cache(mcache_path, cache)

    return {
        "ok": True,
        "compiled": True,
        "error_code": None,
        "strategy": strategy,
        "ir": ir_plan,
        "ir_digest": ir_digest,
        "merkle_cache_hit": merkle_hit,
        "merkle_cache_path": str(mcache_path),
        "abstract_report": abstract_report,
        "honesty_ledger": honesty,
        "noesis_arbitration": noesis_arb,
        "meta_optimizer_weights": feedback_weights,
        "proof_dag_envelope": envelope.to_dict(),
        "proof_dag_verified": verification["ok"],
        "proof_dag_verification": verification,
    }


def certify_compiled_intent(
    compile_result: Mapping[str, Any],
    *,
    expected_context_id: Optional[str] = None,
    ledger_path: Optional[Union[str, Path]] = None,
    expected_ledger_head: Optional[str] = None,
    seal_to_ledger: bool = False,
    allow_fallback: bool = False,
    ce9_receipt_digest: Optional[str] = None,
    ce9_chain: Optional[Mapping[str, Any]] = None,
    repo_root: Optional[Union[str, Path]] = None,
    timeout_s: float = 15.0,
) -> Dict[str, Any]:
    """Run the Astra-21 4-step certification adapter on a `compile_intent` result."""
    from .noesis_cert_adapter import certify_noesis_envelope

    noesis_arb = compile_result.get("noesis_arbitration") or {}
    carrier = noesis_arb.get("raw_carrier") if isinstance(noesis_arb, Mapping) and noesis_arb.get("raw_carrier") else noesis_arb
    return certify_noesis_envelope(
        noesis_carrier=carrier,
        envelope=compile_result.get("proof_dag_envelope") or {},
        expected_ir_digest=str(compile_result.get("ir_digest") or ""),
        expected_context_id=expected_context_id,
        ledger_path=ledger_path,
        expected_ledger_head=expected_ledger_head,
        seal_to_ledger=seal_to_ledger,
        allow_fallback=allow_fallback,
        ce9_receipt_digest=ce9_receipt_digest,
        ce9_chain=ce9_chain,
        repo_root=repo_root,
        timeout_s=timeout_s,
    )


__all__ = [
    "E_ABSTRACT_CHECK_FAILED",
    "E_CAPABILITY_ESCALATION",
    "E_DIRTY_SUBSTRATE",
    "E_HOLD_VETO",
    "E_ILL_TYPED_INTENT",
    "FAILURE_FEEDBACK_SCHEMA",
    "HARD_ABSTRACT_FAILURE_KINDS",
    "INTENT_IR_SCHEMA",
    "MERKLE_CACHE_SCHEMA",
    "VALID_DOMAINS",
    "VALID_EFFECT_CAPS",
    "VALID_LINEARITIES",
    "VALID_STRATEGIES",
    "certify_compiled_intent",
    "check_honesty_ledger",
    "compile_intent",
    "get_failure_feedback_weights",
    "record_failure_feedback",
    "validate_intent",
]
