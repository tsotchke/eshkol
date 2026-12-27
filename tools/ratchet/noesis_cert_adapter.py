"""Astra-21 4-Step Noesis <-> certcheck <-> CE9 v2 Certification Adapter.

Implements the fail-closed certification bridge between:
  1. Noesis carriers (`tsotchke.noesis.mode-request.v1`,
     `tsotchke.noesis.autonomy-request.v1`, `noesis_mode_arbitrated`,
     and native Noesis autonomy plans),
  2. Separately identified `eshkol.proof_dag_envelope.v1` bridge envelopes,
  3. Independent `eshkol.certificate.v1` verification via
     `tools/certcheck/eshkol_certcheck.py --strict` (prefixed SHA-256 ID over
     first 6 ordered fields + FNV-1a-64 hash over first 7 ordered fields),
  4. Locked `RatchetContinuityLedger` sealing via `oracle_receipt_hashes`
     (keeping envelope chain head strictly distinct from ledger `entry_hash`),
     and optional CE9 v2 receipt attachment (never substituting a DAG root for
     a CE9 predecessor).

Invariant: EVERY outward verdict, receipt, and error ALWAYS enforces
`may_execute: False` and `authoritative: False`.

Copyright (C) tsotchke
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from .continuity_ledger import (
    GENESIS_HASH,
    RatchetContinuityLedger,
    StaleLedgerHeadError,
)
from .noesis_bridge import (
    AUTONOMY_REQUEST_KEYS,
    AUTONOMY_REQUEST_SCHEMA,
    MODE_REQUEST_KEYS,
    MODE_REQUEST_SCHEMA,
    PROOF_DAG_ENVELOPE_SCHEMA,
    ProofDAGEnvelope,
    validate_bounded_datum,
)


NOESIS_CERT_RECEIPT_SCHEMA = "eshkol.noesis_cert_receipt.v1"
CERTCHECK_SCHEMA = "eshkol.certificate.v1"

# Exact ordered fields required by tools/certcheck/eshkol_certcheck.py
CERTCHECK_FIELDS: Tuple[str, ...] = (
    "kind",
    "label",
    "inputs",
    "output",
    "witness",
    "premises",
    "id",
    "hash",
)

# Registered mathematical verification kernels in eshkol_certcheck.py
SUPPORTED_CERTCHECK_KINDS = frozenset(
    {
        "rank",
        "determinant",
        "smith_normal_form",
        "linear_solution",
        "linear_solve_enclosure",
        "psd",
        "integer_gcd",
        "poly_gcd",
        "polynomial_identity",
        "primality",
        "polynomial_range",
        "taylor_model_range",
        "cocycle",
        "cohomology_class",
    }
)

# Premises fixed by certcheck (conditional claims are rejected under --strict)
CONDITIONAL_CERTCHECK_KINDS = frozenset({"taylor_model_range"})

# Envelope node kinds that carry mathematical claims for certcheck projection
MATH_CLAIM_NODE_KINDS = frozenset(
    {
        "math_claim",
        "certificate_claim",
        "proof_claim",
        "certified_kernel",
    }
) | SUPPORTED_CERTCHECK_KINDS

# Non-mathematical routing / pipeline node kinds reported as advisory
ADVISORY_NODE_KINDS = frozenset(
    {
        "intent_validation",
        "abstract_interpretation",
        "ir_lowering",
        "merkle_memoization",
        "noesis_mode_decision",
        "routing",
        "advisory",
        "honesty_gate",
    }
)

# Explicitly permitted evidence_type tags
SUPPORTED_CLAIM_EVIDENCE_TYPES = frozenset(
    {
        "certificate_claim",
        "eshkol.certificate.v1",
        "math_witness",
    }
)
SUPPORTED_ADVISORY_EVIDENCE_TYPES = frozenset(
    {
        "advisory",
        "routing",
        "pipeline_metadata",
    }
)

# Supported Noesis carrier schemas / action tags
SUPPORTED_NOESIS_CARRIER_SCHEMAS = frozenset(
    {
        MODE_REQUEST_SCHEMA,
        AUTONOMY_REQUEST_SCHEMA,
        "noesis_mode_arbitrated",
        "tsotchke.noesis.mode-decision.v1",
        "tsotchke.noesis.autonomy-plan.v1",
        "tsotchke.noesis.autonomy-consumer-plan.v1",
    }
)

BLOCKED_NOESIS_SCHEMAS = frozenset(
    {
        "tsotchke.noesis.autonomy-rpc-error.v1",
        "tsotchke.noesis.mode-rpc-error.v1",
    }
)


# ---------------------------------------------------------------------------
# Exact certcheck.py canonicalization, SHA-256 claim_id, and FNV-1a-64 hash
# ---------------------------------------------------------------------------


def _sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _is_hex64(value: Any) -> bool:
    if not isinstance(value, str) or len(value) != 64:
        return False
    return all(ch in "0123456789abcdefABCDEF" for ch in value)


def _canonical_sorted_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def certcheck_canonical(obj: Any) -> str:
    """Exact mirror of `eshkol_certcheck.canonical`: preserves insertion order."""
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def certcheck_fnv1a_64(text: str) -> str:
    """Exact mirror of `eshkol_certcheck.fnv1a_64` over UTF-8 bytes."""
    h = 0xCBF29CE484222325
    for byte in text.encode("utf-8"):
        h = ((h ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return format(h, "016x")


def compute_certcheck_claim_id(claim: Mapping[str, Any]) -> str:
    """Prefixed SHA-256 of the first 6 ordered fields of an eshkol.certificate.v1 claim."""
    body = {k: claim[k] for k in CERTCHECK_FIELDS[:6]}
    return "sha256:" + hashlib.sha256(certcheck_canonical(body).encode("utf-8")).hexdigest()


def compute_certcheck_claim_hash(claim: Mapping[str, Any]) -> str:
    """FNV-1a-64 hash of the first 7 ordered fields of an eshkol.certificate.v1 claim."""
    body = {k: claim[k] for k in CERTCHECK_FIELDS[:7]}
    return certcheck_fnv1a_64(certcheck_canonical(body))


def build_canonical_certcheck_claim(
    *,
    kind: str,
    label: str,
    inputs: Mapping[str, Any],
    output: Any,
    witness: Mapping[str, Any],
    premises: Optional[Sequence[Any]] = None,
) -> Dict[str, Any]:
    """Construct a canonical ordered `eshkol.certificate.v1` claim with valid id and hash."""
    claim: Dict[str, Any] = {
        "kind": str(kind),
        "label": str(label),
        "inputs": dict(inputs),
        "output": output,
        "witness": dict(witness),
        "premises": list(premises or []),
    }
    claim["id"] = compute_certcheck_claim_id(claim)
    claim["hash"] = compute_certcheck_claim_hash(claim)
    return claim


# ---------------------------------------------------------------------------
# Strict JSON & S-Expression Carrier Parsers (Duplicate Keys + Trailing Records)
# ---------------------------------------------------------------------------


class CarrierParseError(ValueError):
    """Structured parse error carrying a deterministic error code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def _no_duplicate_keys_hook(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    seen: set[str] = set()
    out: Dict[str, Any] = {}
    for k, v in pairs:
        if k in seen:
            raise CarrierParseError("duplicate_keys", f"Duplicate JSON key detected: {k!r}")
        seen.add(k)
        out[k] = v
    return out


def _reject_json_constant(name: str) -> Any:
    raise CarrierParseError("non_finite_json_constant", f"JSON constant {name!r} is not allowed")


def parse_strict_single_json(text: str) -> Dict[str, Any]:
    """Parse exactly one JSON object; reject duplicate keys, NaN/Inf, and trailing records."""
    if not isinstance(text, str) or not text.strip():
        raise CarrierParseError("empty_carrier", "Noesis carrier text is empty")
    stripped = text.lstrip()
    decoder = json.JSONDecoder(
        object_pairs_hook=_no_duplicate_keys_hook,
        parse_constant=_reject_json_constant,
    )
    try:
        obj, end = decoder.raw_decode(stripped, 0)
    except CarrierParseError:
        raise
    except ValueError as exc:
        raise CarrierParseError("invalid_json_carrier", f"Malformed JSON carrier: {exc}") from exc

    trailing = stripped[end:].strip()
    if trailing:
        raise CarrierParseError(
            "trailing_records",
            f"Trailing data after first JSON carrier record ({len(trailing)} extra chars)",
        )
    if not isinstance(obj, dict):
        raise CarrierParseError("carrier_not_object", "JSON Noesis carrier must be a top-level object")
    return obj


def _tokenize_sexpr(text: str) -> List[Tuple[str, Any]]:
    """Tokenize an Eshkol/Scheme S-expression datum for strict single-record parsing."""
    tokens: List[Tuple[str, Any]] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch.isspace():
            i += 1
            continue
        if ch == ";":
            while i < n and text[i] != "\n":
                i += 1
            continue
        if ch == "(":
            tokens.append(("LPAREN", "("))
            i += 1
            continue
        if ch == ")":
            tokens.append(("RPAREN", ")"))
            i += 1
            continue
        if ch == '"':
            i += 1
            buf: List[str] = []
            closed = False
            while i < n:
                c = text[i]
                if c == "\\":
                    i += 1
                    if i >= n:
                        raise CarrierParseError("unterminated_string", "Unterminated escape in string")
                    esc = text[i]
                    buf.append({"n": "\n", "r": "\r", "t": "\t", '"': '"', "\\": "\\"}.get(esc, esc))
                    i += 1
                    continue
                if c == '"':
                    closed = True
                    i += 1
                    break
                buf.append(c)
                i += 1
            if not closed:
                raise CarrierParseError("unterminated_string", "Unterminated string literal in S-expression")
            tokens.append(("STR", "".join(buf)))
            continue
        # Atom / symbol / number / dot / #t / #f
        start = i
        while i < n and (not text[i].isspace()) and text[i] not in '()";':
            i += 1
        atom = text[start:i]
        if atom == ".":
            tokens.append(("DOT", "."))
        elif atom == "#t":
            tokens.append(("BOOL", True))
        elif atom == "#f":
            tokens.append(("BOOL", False))
        else:
            tokens.append(("ATOM", atom))
    return tokens


def _parse_sexpr_datum(tokens: Sequence[Tuple[str, Any]], pos: int) -> Tuple[Any, int]:
    if pos >= len(tokens):
        raise CarrierParseError("unexpected_eof", "Unexpected end of S-expression")
    kind, val = tokens[pos]
    if kind in ("STR", "BOOL"):
        return val, pos + 1
    if kind == "ATOM":
        try:
            return int(val), pos + 1
        except ValueError:
            pass
        try:
            return float(val), pos + 1
        except ValueError:
            return val, pos + 1
    if kind == "LPAREN":
        pos += 1
        items: List[Any] = []
        dotted = False
        cdr: Any = None
        while pos < len(tokens) and tokens[pos][0] != "RPAREN":
            if tokens[pos][0] == "DOT":
                if not items:
                    raise CarrierParseError("malformed_dotted_pair", "Leading dot in S-expression")
                dotted = True
                pos += 1
                cdr, pos = _parse_sexpr_datum(tokens, pos)
                if pos >= len(tokens) or tokens[pos][0] != "RPAREN":
                    raise CarrierParseError("malformed_dotted_pair", "Expected ')' after dotted cdr")
                break
            elem, pos = _parse_sexpr_datum(tokens, pos)
            items.append(elem)
        if pos >= len(tokens) or tokens[pos][0] != "RPAREN":
            raise CarrierParseError("unbalanced_parens", "Unclosed '(' in S-expression")
        pos += 1
        if dotted:
            if len(items) == 1:
                return ("__cons__", items[0], cdr), pos
            return ("__dotted__", items, cdr), pos
        return items, pos
    raise CarrierParseError("unexpected_token", f"Unexpected token in S-expression: {val!r}")


def _sexpr_to_alist_checked(node: Any) -> Any:
    """Convert S-expression alists of `(:key . val)` cons pairs to dicts, rejecting duplicate keys."""
    if isinstance(node, tuple) and len(node) == 3 and node[0] == "__cons__":
        return (node[1], _sexpr_to_alist_checked(node[2]))
    if isinstance(node, list):
        if node and all(
            isinstance(el, tuple) and len(el) == 3 and el[0] == "__cons__" and isinstance(el[1], str) and el[1].startswith(":")
            for el in node
        ):
            out: Dict[str, Any] = {}
            seen: set[str] = set()
            for _, key, raw_val in node:
                if key in seen:
                    raise CarrierParseError("duplicate_keys", f"Duplicate S-expression alist key: {key!r}")
                seen.add(key)
                out[key] = _sexpr_to_alist_checked(raw_val)
            return out
        return [_sexpr_to_alist_checked(el) for el in node]
    return node


def parse_strict_single_sexpr(text: str) -> Dict[str, Any]:
    """Parse exactly one bounded Noesis S-expression alist; reject duplicate keys & trailing records."""
    ok, reason = validate_bounded_datum(text)
    if not ok:
        raise CarrierParseError("bounded_datum_violation", f"Noesis datum violates bounds: {reason}")
    tokens = _tokenize_sexpr(text)
    if not tokens:
        raise CarrierParseError("empty_carrier", "Noesis S-expression carrier is empty")
    datum, next_pos = _parse_sexpr_datum(tokens, 0)
    if next_pos < len(tokens):
        raise CarrierParseError(
            "trailing_records",
            f"Trailing S-expression tokens after first datum ({len(tokens) - next_pos} extra tokens)",
        )
    converted = _sexpr_to_alist_checked(datum)
    if not isinstance(converted, dict):
        raise CarrierParseError("carrier_not_alist", "S-expression Noesis carrier must be a keyword alist")
    return converted


# ---------------------------------------------------------------------------
# Step 1: Noesis Carrier & ProofDAGEnvelope Validation
# ---------------------------------------------------------------------------


def _extract_carrier_context_id(parsed: Mapping[str, Any]) -> Optional[str]:
    """Extract context_id / context_digest from a parsed Noesis carrier if present."""
    for key in ("context_id", "context_digest", ":context-digest"):
        val = parsed.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    frame = parsed.get(":frame") or parsed.get("frame")
    if isinstance(frame, Mapping):
        for key in (":context-digest", "context_digest", "context_id"):
            val = frame.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    nca = parsed.get("next_control_action")
    if isinstance(nca, Mapping):
        for key in ("context_id", "context_digest"):
            val = nca.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
        dec = nca.get("noesis_mode_decision")
        if isinstance(dec, Mapping):
            for key in ("context_id", "context_digest"):
                val = dec.get(key)
                if isinstance(val, str) and val.strip():
                    return val.strip()
    return None


def _extract_carrier_input_digest(parsed: Mapping[str, Any]) -> Optional[str]:
    frame = parsed.get(":frame") or parsed.get("frame")
    if isinstance(frame, Mapping):
        for key in (":input-digest", "input_digest"):
            val = frame.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    for key in ("ir_digest", "input_digest"):
        val = parsed.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


def validate_noesis_carrier(
    noesis_carrier: Union[str, Mapping[str, Any]],
    *,
    allow_fallback: bool = False,
    expected_ir_digest: Optional[str] = None,
    expected_context_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Step 1a: Retain raw carrier + digest; validate schema, status, and native provenance."""
    errors: List[Dict[str, str]] = []

    if isinstance(noesis_carrier, str):
        raw_text = noesis_carrier
        raw_digest = _sha256_hex(raw_text)
        stripped = raw_text.lstrip()
        try:
            if stripped.startswith("("):
                parsed = parse_strict_single_sexpr(raw_text)
                wire_format = "sexpr"
            else:
                parsed = parse_strict_single_json(raw_text)
                wire_format = "json"
        except CarrierParseError as exc:
            return {
                "ok": False,
                "may_execute": False,
                "authoritative": False,
                "error_code": exc.code,
                "errors": [{"code": exc.code, "message": str(exc)}],
                "wire_format": "unknown",
                "carrier_schema": None,
                "producer": None,
                "raw_carrier": raw_text,
                "raw_carrier_digest": raw_digest,
                "parsed": None,
            }
    elif isinstance(noesis_carrier, Mapping):
        parsed = dict(noesis_carrier)
        try:
            raw_text = _canonical_sorted_json(parsed)
        except (TypeError, ValueError) as exc:
            return {
                "ok": False,
                "may_execute": False,
                "authoritative": False,
                "error_code": "non_serializable_carrier",
                "errors": [{"code": "non_serializable_carrier", "message": str(exc)}],
                "wire_format": "dict",
                "carrier_schema": None,
                "producer": None,
                "raw_carrier": "",
                "raw_carrier_digest": "",
                "parsed": None,
            }
        raw_digest = _sha256_hex(raw_text)
        wire_format = "dict"
    else:
        return {
            "ok": False,
            "may_execute": False,
            "authoritative": False,
            "error_code": "invalid_carrier_type",
            "errors": [{"code": "invalid_carrier_type", "message": "Noesis carrier must be a string or mapping"}],
            "wire_format": "unknown",
            "carrier_schema": None,
            "producer": None,
            "raw_carrier": "",
            "raw_carrier_digest": "",
            "parsed": None,
        }

    # Determine carrier schema / action
    nca = parsed.get("next_control_action") if isinstance(parsed.get("next_control_action"), Mapping) else None
    consumer_plan = parsed.get("consumer_plan") if isinstance(parsed.get("consumer_plan"), Mapping) else None

    carrier_schema: Optional[str] = None
    if isinstance(parsed.get(":schema"), str):
        carrier_schema = parsed[":schema"]
    elif isinstance(parsed.get("schema"), str):
        carrier_schema = parsed["schema"]
    elif parsed.get("action") == "noesis_mode_arbitrated":
        carrier_schema = "noesis_mode_arbitrated"
    elif nca is not None and nca.get("action") == "noesis_mode_arbitrated":
        carrier_schema = "noesis_mode_arbitrated"
    elif consumer_plan is not None and isinstance(consumer_plan.get("schema"), str):
        carrier_schema = consumer_plan["schema"]
    elif "plan_id" in parsed and "status" in parsed:
        carrier_schema = "tsotchke.noesis.autonomy-plan.v1"

    producer = str(parsed.get("producer") or "")
    nca_producer = str(nca.get("producer") or "") if nca is not None else ""
    plan_id = str(parsed.get("plan_id") or (consumer_plan.get("plan_id") if consumer_plan else "") or "")
    fallback_reason = parsed.get("fallback_reason")

    # 1. Schema validation
    if carrier_schema in BLOCKED_NOESIS_SCHEMAS:
        errors.append(
            {
                "code": "blocked_autonomy_plan",
                "message": f"Noesis carrier carries blocked/error schema {carrier_schema!r}",
            }
        )
    elif carrier_schema not in SUPPORTED_NOESIS_CARRIER_SCHEMAS:
        errors.append(
            {
                "code": "unsupported_carrier_schema",
                "message": f"Unsupported or missing Noesis carrier schema: {carrier_schema!r}",
            }
        )

    # Exact key checks for S-expression request schemas
    if carrier_schema == MODE_REQUEST_SCHEMA:
        if set(parsed.keys()) != set(MODE_REQUEST_KEYS):
            errors.append(
                {
                    "code": "invalid_mode_request_keys",
                    "message": f"Mode request keys must be exactly {list(MODE_REQUEST_KEYS)}",
                }
            )
    elif carrier_schema == AUTONOMY_REQUEST_SCHEMA:
        if set(parsed.keys()) != set(AUTONOMY_REQUEST_KEYS):
            errors.append(
                {
                    "code": "invalid_autonomy_request_keys",
                    "message": f"Autonomy request keys must be exactly {list(AUTONOMY_REQUEST_KEYS)}",
                }
            )

    # 2. Mode output consistency (control_mode == noesis_mode_decision.selected_mode)
    if nca is not None:
        dec = nca.get("noesis_mode_decision")
        if isinstance(dec, Mapping):
            ctrl_mode = nca.get("control_mode")
            sel_mode = dec.get("selected_mode")
            if ctrl_mode is not None and sel_mode is not None and str(ctrl_mode) != str(sel_mode):
                errors.append(
                    {
                        "code": "mode_decision_mismatch",
                        "message": f"control_mode {ctrl_mode!r} != selected_mode {sel_mode!r}",
                    }
                )

    # 3. Blocked autonomy plan / blocked status rejection
    status_val = str(parsed.get("status") or "").strip().lower()
    cp_status = str(consumer_plan.get("status") or "").strip().lower() if consumer_plan else ""
    if (
        status_val == "blocked"
        or cp_status == "blocked"
        or parsed.get("ok") is False
        or (consumer_plan is not None and consumer_plan.get("schema") in BLOCKED_NOESIS_SCHEMAS)
    ):
        errors.append(
            {
                "code": "blocked_autonomy_plan",
                "message": f"Blocked or failed Noesis plan cannot be certified (status={status_val or cp_status!r})",
            }
        )

    # 4. Fallback masquerading as native decision (and direct local fallback rejection)
    has_fallback_marker = (
        "fallback" in producer.lower()
        or "fallback" in nca_producer.lower()
        or bool(fallback_reason)
        or plan_id.startswith("local-plan-")
    )
    claims_native = producer in ("noesis_cli", "noesis", "native")
    if claims_native and (
        "fallback" in nca_producer.lower()
        or bool(fallback_reason)
        or plan_id.startswith("local-plan-")
    ):
        errors.append(
            {
                "code": "fallback_masquerading_as_native",
                "message": "Local fallback carrier is masquerading as a native Noesis decision",
            }
        )
    elif has_fallback_marker and not allow_fallback:
        errors.append(
            {
                "code": "fallback_carrier_rejected",
                "message": "Non-native local fallback carrier cannot be certified as a native Noesis decision",
            }
        )

    # 5. Carrier-level context & IR digest consistency (if present on carrier)
    carrier_context = _extract_carrier_context_id(parsed)
    if expected_context_id is not None and carrier_context is not None:
        if carrier_context != expected_context_id:
            errors.append(
                {
                    "code": "context_mismatch",
                    "message": (
                        f"Carrier context {carrier_context!r} does not match expected "
                        f"context {expected_context_id!r}"
                    ),
                }
            )

    carrier_ir = _extract_carrier_input_digest(parsed)
    if expected_ir_digest is not None and carrier_ir is not None:
        if carrier_ir != expected_ir_digest:
            errors.append(
                {
                    "code": "ir_digest_mismatch",
                    "message": (
                        f"Carrier input/IR digest {carrier_ir!r} does not match expected "
                        f"ir_digest {expected_ir_digest!r}"
                    ),
                }
            )

    ok = len(errors) == 0
    return {
        "ok": ok,
        "may_execute": False,
        "authoritative": False,
        "error_code": None if ok else errors[0]["code"],
        "errors": errors,
        "wire_format": wire_format,
        "carrier_schema": carrier_schema,
        "producer": producer or ("request" if carrier_schema in (MODE_REQUEST_SCHEMA, AUTONOMY_REQUEST_SCHEMA) else "unknown"),
        "raw_carrier": raw_text,
        "raw_carrier_digest": raw_digest,
        "carrier_context_id": carrier_context,
        "parsed": parsed,
    }


def _detect_dag_topology_errors(nodes: Sequence[Mapping[str, Any]]) -> List[Dict[str, str]]:
    """Explicitly classify missing dependencies, duplicate IDs, and cycles in a ProofDAG."""
    errors: List[Dict[str, str]] = []
    all_ids: List[str] = []
    id_set: set[str] = set()
    adj: Dict[str, List[str]] = {}

    for idx, node in enumerate(nodes):
        nid = str(node.get("node_id") or "")
        if not nid:
            errors.append({"code": "missing_node_id", "message": f"node[{idx}] missing node_id"})
            continue
        if nid in id_set:
            errors.append({"code": "duplicate_node_id", "message": f"Duplicate node_id: {nid!r}"})
        id_set.add(nid)
        all_ids.append(nid)
        adj[nid] = [str(p) for p in (node.get("parents") or [])]

    for nid in all_ids:
        for parent in adj.get(nid, []):
            if parent not in id_set:
                errors.append(
                    {
                        "code": "missing_dependency",
                        "message": f"Node {nid!r} references missing dependency {parent!r}",
                    }
                )
            elif parent == nid:
                errors.append(
                    {
                        "code": "cycle_detected",
                        "message": f"Node {nid!r} has a self-cycle dependency",
                    }
                )

    # Standard 3-color DFS cycle detection over existing nodes
    state: Dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=done

    def _dfs(u: str) -> bool:
        state[u] = 1
        for p in adj.get(u, []):
            if p not in id_set:
                continue
            st = state.get(p, 0)
            if st == 1:
                return True
            if st == 0 and _dfs(p):
                return True
        state[u] = 2
        return False

    for nid in all_ids:
        if state.get(nid, 0) == 0:
            if _dfs(nid):
                errors.append(
                    {
                        "code": "cycle_detected",
                        "message": f"Cycle detected in ProofDAG involving node {nid!r}",
                    }
                )
                break

    return errors


def validate_proof_dag_envelope(
    envelope: Union[ProofDAGEnvelope, Mapping[str, Any]],
    *,
    expected_ir_digest: str,
    observed_ledger_head: Optional[str] = None,
    expected_context_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Step 1b: Verify separately identified `eshkol.proof_dag_envelope.v1` structure & bindings."""
    errors: List[Dict[str, str]] = []

    if isinstance(envelope, ProofDAGEnvelope):
        env_obj = envelope
        env_dict = envelope.to_dict()
    elif isinstance(envelope, Mapping):
        env_dict = dict(envelope)
        if env_dict.get("schema") != PROOF_DAG_ENVELOPE_SCHEMA:
            return {
                "ok": False,
                "may_execute": False,
                "authoritative": False,
                "error_code": "invalid_envelope_schema",
                "errors": [
                    {
                        "code": "invalid_envelope_schema",
                        "message": f"Envelope schema must be {PROOF_DAG_ENVELOPE_SCHEMA!r}, got {env_dict.get('schema')!r}",
                    }
                ],
                "envelope": None,
                "envelope_digest": None,
            }
        try:
            env_obj = ProofDAGEnvelope.from_dict(env_dict)
        except (KeyError, TypeError, ValueError) as exc:
            return {
                "ok": False,
                "may_execute": False,
                "authoritative": False,
                "error_code": "malformed_envelope",
                "errors": [{"code": "malformed_envelope", "message": f"Malformed ProofDAGEnvelope: {exc}"}],
                "envelope": None,
                "envelope_digest": None,
            }
    else:
        return {
            "ok": False,
            "may_execute": False,
            "authoritative": False,
            "error_code": "missing_envelope",
            "errors": [{"code": "missing_envelope", "message": "A separately identified ProofDAGEnvelope is required"}],
            "envelope": None,
            "envelope_digest": None,
        }

    if not env_obj.envelope_id.strip():
        errors.append({"code": "missing_envelope_id", "message": "ProofDAGEnvelope must carry a non-empty envelope_id"})

    # 1. Explicit missing-dependency & cycle checks before cryptographic verify
    errors.extend(_detect_dag_topology_errors(env_obj.nodes))

    # 2. Cryptographic ProofDAGEnvelope.verify() (node digests, Merkle root, chain head, distribution)
    verify_res = env_obj.verify()
    if not verify_res["ok"]:
        for err in verify_res["errors"]:
            errors.append({"code": "envelope_verification_failed", "message": str(err)})

    # 3. Expected IR digest binding
    if env_obj.ir_digest != expected_ir_digest:
        errors.append(
            {
                "code": "ir_digest_mismatch",
                "message": (
                    f"Envelope ir_digest {env_obj.ir_digest!r} does not match expected "
                    f"ir_digest {expected_ir_digest!r}"
                ),
            }
        )

    # 4. Predecessor vs independently observed ledger head
    if observed_ledger_head is not None and env_obj.prev_chain_head_hash != observed_ledger_head:
        errors.append(
            {
                "code": "stale_ledger_predecessor",
                "message": (
                    f"Envelope prev_chain_head_hash {env_obj.prev_chain_head_hash!r} does not match "
                    f"observed ledger head {observed_ledger_head!r}"
                ),
            }
        )

    # 5. Context binding check (envelope-level or node-evidence-level context_id / context_digest)
    if expected_context_id is not None:
        env_ctx = env_dict.get("context_id") or env_dict.get("context_digest")
        if isinstance(env_ctx, str) and env_ctx.strip() and env_ctx.strip() != expected_context_id:
            errors.append(
                {
                    "code": "context_mismatch",
                    "message": f"Envelope context {env_ctx!r} does not match expected context {expected_context_id!r}",
                }
            )
        for node in env_obj.nodes:
            ev = node.get("evidence")
            if isinstance(ev, Mapping):
                node_ctx = ev.get("context_id") or ev.get("context_digest")
                if isinstance(node_ctx, str) and node_ctx.strip() and node_ctx.strip() != expected_context_id:
                    errors.append(
                        {
                            "code": "context_mismatch",
                            "message": (
                                f"Node {node.get('node_id')!r} context {node_ctx!r} does not match "
                                f"expected context {expected_context_id!r}"
                            ),
                        }
                    )

    env_digest = _sha256_hex(_canonical_sorted_json(env_obj.to_dict()))
    ok = len(errors) == 0
    return {
        "ok": ok,
        "may_execute": False,
        "authoritative": False,
        "error_code": None if ok else errors[0]["code"],
        "errors": errors,
        "envelope": env_obj,
        "envelope_digest": env_digest,
        "verification": verify_res,
    }


# ---------------------------------------------------------------------------
# Step 2: Mathematical Claim Projection & `eshkol_certcheck.py --strict`
# ---------------------------------------------------------------------------


def _is_math_claim_node(node: Mapping[str, Any]) -> bool:
    kind = str(node.get("kind") or "")
    ev = node.get("evidence")
    if kind in MATH_CLAIM_NODE_KINDS:
        return True
    if isinstance(ev, Mapping):
        if "claim" in ev or "certificate_claim" in ev:
            return True
        ev_type = str(ev.get("evidence_type") or ev.get("type") or "")
        if ev_type in SUPPORTED_CLAIM_EVIDENCE_TYPES:
            return True
    return False


def project_claims_to_certificate_v1(
    envelope: ProofDAGEnvelope,
    *,
    program: str = "noesis-cert-adapter",
) -> Dict[str, Any]:
    """Step 2a: Project mathematical claim nodes into `eshkol.certificate.v1` + DAG sidecar."""
    errors: List[Dict[str, str]] = []
    projected_claims: List[Dict[str, Any]] = []
    sidecar: List[Dict[str, Any]] = []
    advisory_nodes: List[Dict[str, Any]] = []

    for node in envelope.nodes:
        nid = str(node.get("node_id") or "")
        nkind = str(node.get("kind") or "")
        parents = [str(p) for p in (node.get("parents") or [])]
        ev = node.get("evidence") if isinstance(node.get("evidence"), Mapping) else {}
        ev_type = str(ev.get("evidence_type") or ev.get("type") or "").strip()

        if _is_math_claim_node(node):
            if ev_type and ev_type not in SUPPORTED_CLAIM_EVIDENCE_TYPES:
                errors.append(
                    {
                        "code": "unsupported_evidence_type",
                        "message": f"Node {nid!r} has unsupported claim evidence_type {ev_type!r}",
                    }
                )
                continue

            raw_claim = ev.get("claim") if isinstance(ev.get("claim"), Mapping) else None
            if raw_claim is None and isinstance(ev.get("certificate_claim"), Mapping):
                raw_claim = ev["certificate_claim"]
            if raw_claim is None:
                raw_claim = ev

            claim_kind = str(raw_claim.get("kind") or (nkind if nkind in SUPPORTED_CERTCHECK_KINDS else "")).strip()
            inputs = raw_claim.get("inputs")
            has_output = "output" in raw_claim and raw_claim.get("output") is not None
            witness = raw_claim.get("witness")

            # A valid digest alone NEVER substitutes for a missing witness.
            if not isinstance(witness, Mapping) or len(witness) == 0:
                errors.append(
                    {
                        "code": "missing_witness",
                        "message": (
                            f"Node {nid!r} lacks a mathematical witness; a valid digest alone "
                            "cannot substitute for a witness"
                        ),
                    }
                )
                continue

            if not isinstance(inputs, Mapping) or not has_output:
                errors.append(
                    {
                        "code": "incomplete_mathematical_claim",
                        "message": f"Node {nid!r} must supply both inputs (object) and output",
                    }
                )
                continue

            if not claim_kind:
                errors.append(
                    {
                        "code": "missing_claim_kind",
                        "message": f"Node {nid!r} mathematical claim is missing 'kind'",
                    }
                )
                continue

            premises_raw = raw_claim.get("premises", [])
            if not isinstance(premises_raw, list):
                errors.append(
                    {
                        "code": "invalid_claim_premises",
                        "message": f"Node {nid!r} claim premises must be a list",
                    }
                )
                continue

            label = str(raw_claim.get("label") or nid)
            canonical_claim = build_canonical_certcheck_claim(
                kind=claim_kind,
                label=label,
                inputs=inputs,
                output=raw_claim["output"],
                witness=witness,
                premises=premises_raw,
            )

            # If caller supplied an id or hash, verify it matches the recomputed values
            supplied_id = raw_claim.get("id")
            if supplied_id is not None and str(supplied_id) != canonical_claim["id"]:
                errors.append(
                    {
                        "code": "claim_id_mismatch",
                        "message": f"Node {nid!r} supplied id does not match recomputed SHA-256 claim_id",
                    }
                )
                continue
            supplied_hash = raw_claim.get("hash")
            if supplied_hash is not None and str(supplied_hash) != canonical_claim["hash"]:
                errors.append(
                    {
                        "code": "claim_hash_mismatch",
                        "message": f"Node {nid!r} supplied hash does not match recomputed FNV-1a-64 claim_hash",
                    }
                )
                continue

            projected_claims.append(canonical_claim)
            sidecar.append(
                {
                    "node_id": nid,
                    "parents": parents,
                    "node_digest": str(node.get("node_digest") or ""),
                    "claim_id": canonical_claim["id"],
                    "claim_hash": canonical_claim["hash"],
                    "claim_kind": canonical_claim["kind"],
                    "claim_label": canonical_claim["label"],
                }
            )
            continue

        # Non-claim nodes: must be recognized advisory routing/pipeline nodes with no unsupported evidence_type
        if ev_type and ev_type not in SUPPORTED_ADVISORY_EVIDENCE_TYPES:
            errors.append(
                {
                    "code": "unsupported_evidence_type",
                    "message": f"Node {nid!r} carries unsupported evidence_type {ev_type!r}",
                }
            )
            continue

        if nkind not in ADVISORY_NODE_KINDS:
            errors.append(
                {
                    "code": "unsupported_evidence_type",
                    "message": f"Node {nid!r} has unsupported node kind {nkind!r} for certification",
                }
            )
            continue

        advisory_nodes.append(
            {
                "node_id": nid,
                "kind": nkind,
                "parents": parents,
                "disposition": "advisory",
            }
        )

    if not errors and not projected_claims:
        errors.append(
            {
                "code": "no_mathematical_claims",
                "message": "ProofDAGEnvelope projected zero mathematical claims; eshkol.certificate.v1 requires nonempty claims",
            }
        )

    cert_doc = {
        "schema": CERTCHECK_SCHEMA,
        "program": str(program),
        "claims": projected_claims,
    }
    cert_doc_digest = _sha256_hex(certcheck_canonical(cert_doc))
    ok = len(errors) == 0
    return {
        "ok": ok,
        "may_execute": False,
        "authoritative": False,
        "error_code": None if ok else errors[0]["code"],
        "errors": errors,
        "certificate_document": cert_doc,
        "certificate_document_digest": cert_doc_digest,
        "sidecar": sidecar,
        "advisory_nodes": advisory_nodes,
    }


def _default_certcheck_path(repo_root: Optional[Union[str, Path]] = None) -> Path:
    root = Path(repo_root).resolve() if repo_root is not None else Path(__file__).resolve().parents[2]
    return root / "tools" / "certcheck" / "eshkol_certcheck.py"


def run_certcheck_strict(
    cert_doc: Mapping[str, Any],
    *,
    certcheck_path: Optional[Union[str, Path]] = None,
    repo_root: Optional[Union[str, Path]] = None,
    timeout_s: float = 15.0,
) -> Dict[str, Any]:
    """Step 2b: Execute `tools/certcheck/eshkol_certcheck.py --strict` on the projected document."""
    checker = Path(certcheck_path).resolve() if certcheck_path is not None else _default_certcheck_path(repo_root)
    if not checker.is_file():
        return {
            "ok": False,
            "may_execute": False,
            "authoritative": False,
            "error_code": "certcheck_missing",
            "returncode": -1,
            "strict": True,
            "claim_count": len(cert_doc.get("claims") or []),
            "stdout": "",
            "stderr": f"eshkol_certcheck.py not found at {checker}",
            "checker_path": str(checker),
        }

    serialized = certcheck_canonical(cert_doc)
    with tempfile.NamedTemporaryFile(
        mode="w",
        suffix=".cert.json",
        prefix="eshkol_noesis_cert_",
        encoding="utf-8",
        delete=True,
    ) as tmp:
        tmp.write(serialized)
        tmp.flush()
        try:
            proc = subprocess.run(
                [sys.executable, str(checker), "--strict", tmp.name],
                capture_output=True,
                text=True,
                timeout=max(1.0, float(timeout_s)),
                check=False,
            )
        except (subprocess.TimeoutExpired, OSError) as exc:
            return {
                "ok": False,
                "may_execute": False,
                "authoritative": False,
                "error_code": "certcheck_exec_error",
                "returncode": -1,
                "strict": True,
                "claim_count": len(cert_doc.get("claims") or []),
                "stdout": "",
                "stderr": f"{type(exc).__name__}: {exc}",
                "checker_path": str(checker),
            }

    passed = proc.returncode == 0
    return {
        "ok": passed,
        "may_execute": False,
        "authoritative": False,
        "error_code": None if passed else "certcheck_strict_rejected",
        "returncode": proc.returncode,
        "strict": True,
        "claim_count": len(cert_doc.get("claims") or []),
        "stdout": proc.stdout,
        "stderr": proc.stderr,
        "checker_path": str(checker),
    }


# ---------------------------------------------------------------------------
# Step 4: CE9 v2 Separation & Verification Attachment
# ---------------------------------------------------------------------------


def validate_ce9_v2_attachment(
    envelope: ProofDAGEnvelope,
    *,
    ce9_receipt_digest: Optional[str] = None,
    ce9_chain: Optional[Mapping[str, Any]] = None,
    expected_context_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Step 4: Attach independently verified CE9 v2 receipt; refuse DAG-root substitution."""
    errors: List[Dict[str, str]] = []
    forbidden_dag_hashes = {envelope.merkle_root.lower(), envelope.chain_head_hash.lower()}

    if ce9_receipt_digest is None and ce9_chain is None:
        return {
            "ok": True,
            "attached": False,
            "may_execute": False,
            "authoritative": False,
            "error_code": None,
            "errors": [],
            "ce9_receipt_digest": None,
            "dag_root_separation_verified": True,
        }

    resolved_digest: Optional[str] = None
    if ce9_receipt_digest is not None:
        d = str(ce9_receipt_digest).strip()
        if not _is_hex64(d):
            errors.append(
                {
                    "code": "invalid_ce9_receipt_digest",
                    "message": "ce9_receipt_digest must be a 64-character hex SHA-256 digest",
                }
            )
        elif d.lower() in forbidden_dag_hashes:
            errors.append(
                {
                    "code": "ce9_dag_root_substitution_refused",
                    "message": "ProofDAG merkle_root or chain_head_hash cannot be substituted for a CE9 v2 receipt or predecessor",
                }
            )
        else:
            resolved_digest = d.lower()

    if ce9_chain is not None:
        if not isinstance(ce9_chain, Mapping):
            errors.append({"code": "invalid_ce9_chain", "message": "ce9_chain must be a mapping"})
        else:
            # Check every predecessor field to ensure DAG root / chain head is NEVER substituted
            predecessor_fields = (
                "predecessor",
                "prev_hash",
                "program_link_prev_hash",
                "taylor_link_prev_hash",
                "safety_link_prev_hash",
            )
            for field in predecessor_fields:
                val = ce9_chain.get(field)
                if isinstance(val, str) and val.strip().lower() in forbidden_dag_hashes:
                    errors.append(
                        {
                            "code": "ce9_dag_root_substitution_refused",
                            "message": f"CE9 v2 field {field!r} illegally substitutes the ProofDAG root/head",
                        }
                    )

            # Verify fixed Program -> Taylor -> Safety link continuity when link hashes are provided
            prog_h = ce9_chain.get("program_link_hash")
            tay_prev = ce9_chain.get("taylor_link_prev_hash")
            tay_h = ce9_chain.get("taylor_link_hash")
            safe_prev = ce9_chain.get("safety_link_prev_hash")
            if prog_h is not None and tay_prev is not None and str(tay_prev) != str(prog_h):
                errors.append(
                    {
                        "code": "ce9_link_continuity_broken",
                        "message": "CE9 v2 taylor_link_prev_hash does not equal program_link_hash",
                    }
                )
            if tay_h is not None and safe_prev is not None and str(safe_prev) != str(tay_h):
                errors.append(
                    {
                        "code": "ce9_link_continuity_broken",
                        "message": "CE9 v2 safety_link_prev_hash does not equal taylor_link_hash",
                    }
                )

            # Context binding check
            ce9_ctx = ce9_chain.get("context_id")
            if expected_context_id is not None and isinstance(ce9_ctx, str) and ce9_ctx.strip():
                if ce9_ctx.strip() != expected_context_id:
                    errors.append(
                        {
                            "code": "context_mismatch",
                            "message": (
                                f"CE9 v2 context_id {ce9_ctx!r} does not match expected "
                                f"context {expected_context_id!r}"
                            ),
                        }
                    )

            # Epoch window check
            if all(k in ce9_chain for k in ("issued_epoch", "valid_until_epoch", "eval_epoch")):
                try:
                    issued = int(ce9_chain["issued_epoch"])
                    valid_until = int(ce9_chain["valid_until_epoch"])
                    eval_ep = int(ce9_chain["eval_epoch"])
                    if valid_until < issued or eval_ep < issued or eval_ep > valid_until:
                        errors.append(
                            {
                                "code": "ce9_epoch_out_of_window",
                                "message": f"CE9 v2 eval_epoch {eval_ep} outside [{issued}, {valid_until}]",
                            }
                        )
                except (TypeError, ValueError):
                    errors.append({"code": "invalid_ce9_epoch", "message": "CE9 v2 epoch fields must be integers"})

            # Independent verification flag
            if ce9_chain.get("verified") is not True:
                errors.append(
                    {
                        "code": "ce9_unverified",
                        "message": "Attached CE9 v2 chain must be independently verified (verified=True)",
                    }
                )

            chain_digest = ce9_chain.get("receipt_digest")
            if isinstance(chain_digest, str) and chain_digest.strip():
                if not _is_hex64(chain_digest.strip()):
                    errors.append({"code": "invalid_ce9_receipt_digest", "message": "Invalid CE9 chain receipt_digest"})
                elif chain_digest.strip().lower() in forbidden_dag_hashes:
                    errors.append(
                        {
                            "code": "ce9_dag_root_substitution_refused",
                            "message": "CE9 v2 receipt_digest illegally substitutes the ProofDAG root/head",
                        }
                    )
                elif resolved_digest is not None and resolved_digest != chain_digest.strip().lower():
                    errors.append(
                        {
                            "code": "ce9_receipt_digest_mismatch",
                            "message": "ce9_receipt_digest disagrees with ce9_chain.receipt_digest",
                        }
                    )
                else:
                    resolved_digest = chain_digest.strip().lower()

    ok = len(errors) == 0
    return {
        "ok": ok,
        "attached": True,
        "may_execute": False,
        "authoritative": False,
        "error_code": None if ok else errors[0]["code"],
        "errors": errors,
        "ce9_receipt_digest": resolved_digest,
        "dag_root_separation_verified": ok,
    }


# ---------------------------------------------------------------------------
# Full 4-Step Certification Orchestrator & Locked Ledger Sealing
# ---------------------------------------------------------------------------


def certify_noesis_envelope(
    *,
    noesis_carrier: Union[str, Mapping[str, Any]],
    envelope: Union[ProofDAGEnvelope, Mapping[str, Any]],
    expected_ir_digest: str,
    expected_context_id: Optional[str] = None,
    ledger_path: Optional[Union[str, Path]] = None,
    expected_ledger_head: Optional[str] = None,
    seal_to_ledger: bool = False,
    allow_fallback: bool = False,
    ce9_receipt_digest: Optional[str] = None,
    ce9_chain: Optional[Mapping[str, Any]] = None,
    program: str = "noesis-cert-adapter",
    certcheck_path: Optional[Union[str, Path]] = None,
    repo_root: Optional[Union[str, Path]] = None,
    timeout_s: float = 15.0,
    parent_sha: str = "0" * 40,
    tcb_manifest_sha256: str = GENESIS_HASH,
    candidate_patch_sha256: str = GENESIS_HASH,
    frozen_snapshot_sha256: str = GENESIS_HASH,
    nogood_chain_head: str = GENESIS_HASH,
    new_sha: str = "0" * 40,
    before_seal_hook: Optional[Callable[[], None]] = None,
) -> Dict[str, Any]:
    """Run all 4 Astra-21 steps and return a versioned `eshkol.noesis_cert_receipt.v1`.

    ALWAYS enforces `may_execute: False` and `authoritative: False` on every
    verdict, receipt, and error path.
    """
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    errors: List[Dict[str, str]] = []

    # Independently observe the ledger head if a ledger path is supplied
    ledger: Optional[RatchetContinuityLedger] = (
        RatchetContinuityLedger(ledger_path) if ledger_path is not None else None
    )
    observed_ledger_head: Optional[str] = expected_ledger_head
    if ledger is not None:
        ledger_check = ledger.verify_chain()
        if not ledger_check["ok"]:
            errors.append(
                {
                    "code": "tampered_continuity_ledger",
                    "message": f"Continuity ledger failed verification: {ledger_check['errors'][0]}",
                }
            )
            observed_ledger_head = None
        else:
            _, head_hash = ledger.chain_head()
            if expected_ledger_head is not None and head_hash != expected_ledger_head:
                errors.append(
                    {
                        "code": "stale_ledger_predecessor",
                        "message": (
                            f"Expected ledger head {expected_ledger_head!r} differs from "
                            f"independently observed head {head_hash!r}"
                        ),
                    }
                )
            observed_ledger_head = head_hash

    # Step 1a: Validate Noesis carrier
    carrier_res = validate_noesis_carrier(
        noesis_carrier,
        allow_fallback=allow_fallback,
        expected_ir_digest=expected_ir_digest,
        expected_context_id=expected_context_id,
    )
    if not carrier_res["ok"]:
        errors.extend(carrier_res["errors"])

    # Step 1b: Validate separately identified ProofDAGEnvelope
    env_res = validate_proof_dag_envelope(
        envelope,
        expected_ir_digest=expected_ir_digest,
        observed_ledger_head=observed_ledger_head,
        expected_context_id=expected_context_id,
    )
    if not env_res["ok"]:
        errors.extend(env_res["errors"])

    env_obj: Optional[ProofDAGEnvelope] = env_res.get("envelope")

    # Ensure envelope_id is distinct from any Noesis frame_id / plan_id
    if env_obj is not None and isinstance(carrier_res.get("parsed"), Mapping):
        parsed_c = carrier_res["parsed"]
        carrier_ids = {
            str(parsed_c.get("frame_id") or ""),
            str(parsed_c.get("plan_id") or ""),
        }
        carrier_ids.discard("")
        if env_obj.envelope_id in carrier_ids:
            errors.append(
                {
                    "code": "envelope_not_separately_identified",
                    "message": f"Envelope id {env_obj.envelope_id!r} collides with Noesis carrier id",
                }
            )

    # Step 2: Project mathematical claims & run certcheck --strict (only if envelope parsed)
    proj_res: Optional[Dict[str, Any]] = None
    certcheck_res: Optional[Dict[str, Any]] = None
    if env_obj is not None:
        proj_res = project_claims_to_certificate_v1(env_obj, program=program)
        if not proj_res["ok"]:
            errors.extend(proj_res["errors"])
        else:
            certcheck_res = run_certcheck_strict(
                proj_res["certificate_document"],
                certcheck_path=certcheck_path,
                repo_root=repo_root,
                timeout_s=timeout_s,
            )
            if not certcheck_res["ok"]:
                errors.append(
                    {
                        "code": certcheck_res["error_code"] or "certcheck_strict_rejected",
                        "message": (
                            certcheck_res["stdout"].strip()
                            or certcheck_res["stderr"].strip()
                            or "eshkol_certcheck.py --strict rejected the projected certificate"
                        ),
                    }
                )

    # Step 4: Validate CE9 v2 attachment & enforce DAG-root separation
    ce9_res: Optional[Dict[str, Any]] = None
    if env_obj is not None:
        ce9_res = validate_ce9_v2_attachment(
            env_obj,
            ce9_receipt_digest=ce9_receipt_digest,
            ce9_chain=ce9_chain,
            expected_context_id=expected_context_id,
        )
        if not ce9_res["ok"]:
            errors.extend(ce9_res["errors"])

    # Step 3a: Assemble versioned receipt body and compute deterministic receipt_digest
    pre_seal_ok = len(errors) == 0
    receipt_body: Dict[str, Any] = {
        "schema": NOESIS_CERT_RECEIPT_SCHEMA,
        "timestamp_utc": ts,
        "verdict": "CERTIFIED_NON_AUTHORITATIVE" if pre_seal_ok else "REJECTED",
        "ok": pre_seal_ok,
        "may_execute": False,
        "authoritative": False,
        "error_code": None if pre_seal_ok else errors[0]["code"],
        "errors": list(errors),
        "ir_digest": expected_ir_digest,
        "context_id": expected_context_id,
        "carrier": {
            "schema": carrier_res["carrier_schema"],
            "producer": carrier_res["producer"],
            "wire_format": carrier_res["wire_format"],
            "raw_carrier": carrier_res["raw_carrier"],
            "raw_carrier_digest": carrier_res["raw_carrier_digest"],
        },
        "envelope": (
            {
                "schema": env_obj.schema,
                "envelope_id": env_obj.envelope_id,
                "ir_digest": env_obj.ir_digest,
                "merkle_root": env_obj.merkle_root,
                "prev_chain_head_hash": env_obj.prev_chain_head_hash,
                "chain_head_hash": env_obj.chain_head_hash,
                "envelope_digest": env_res["envelope_digest"],
            }
            if env_obj is not None
            else None
        ),
        "sidecar": proj_res["sidecar"] if proj_res is not None else [],
        "advisory_nodes": proj_res["advisory_nodes"] if proj_res is not None else [],
        "certificate_document": proj_res["certificate_document"] if proj_res is not None else None,
        "certificate_document_digest": proj_res["certificate_document_digest"] if proj_res is not None else None,
        "certcheck_strict": certcheck_res,
        "ce9_v2": ce9_res,
    }
    receipt_digest = _sha256_hex(_canonical_sorted_json(receipt_body))
    receipt_body["receipt_digest"] = receipt_digest

    # Step 3b: Optional locked ledger sealing via oracle_receipt_hashes
    ledger_seal: Dict[str, Any] = {
        "sealed": False,
        "ledger_path": str(ledger.path) if ledger is not None else None,
        "entry_seq": None,
        "ledger_prev_hash": None,
        "ledger_entry_hash": None,
        "envelope_chain_head_hash": env_obj.chain_head_hash if env_obj is not None else None,
        "envelope_head_distinct_from_ledger_entry": None,
    }

    if seal_to_ledger and pre_seal_ok:
        if ledger is None:
            errors.append(
                {
                    "code": "ledger_path_required_for_seal",
                    "message": "seal_to_ledger=True requires ledger_path",
                }
            )
        elif env_obj is not None:
            if before_seal_hook is not None:
                before_seal_hook()
            expected_head_under_lock = env_obj.prev_chain_head_hash
            oracle_hashes: Dict[str, str] = {
                "noesis_cert_receipt": receipt_digest,
                "proof_dag_envelope_head": env_obj.chain_head_hash,
            }
            if proj_res is not None and proj_res.get("certificate_document_digest"):
                oracle_hashes["certificate_document"] = str(proj_res["certificate_document_digest"])
            if ce9_res is not None and ce9_res.get("ce9_receipt_digest"):
                oracle_hashes["ce9_v2_receipt"] = str(ce9_res["ce9_receipt_digest"])

            try:
                entry = ledger.append_if_head_matches(
                    expected_prev_hash=expected_head_under_lock,
                    parent_sha=parent_sha,
                    tcb_manifest_sha256=tcb_manifest_sha256,
                    candidate_patch_sha256=candidate_patch_sha256,
                    frozen_snapshot_sha256=frozen_snapshot_sha256,
                    oracle_receipt_hashes=oracle_hashes,
                    e_process_state={
                        "adapter": NOESIS_CERT_RECEIPT_SCHEMA,
                        "may_execute": False,
                        "authoritative": False,
                        "claim_count": len(proj_res["sidecar"]) if proj_res is not None else 0,
                    },
                    nogood_chain_head=nogood_chain_head,
                    verdict="ADMIT",
                    new_sha=new_sha,
                )
                ledger_seal = {
                    "sealed": True,
                    "ledger_path": str(ledger.path),
                    "entry_seq": entry.seq,
                    "ledger_prev_hash": entry.prev_hash,
                    "ledger_entry_hash": entry.entry_hash,
                    "envelope_chain_head_hash": env_obj.chain_head_hash,
                    "envelope_head_distinct_from_ledger_entry": (
                        entry.entry_hash != env_obj.chain_head_hash
                    ),
                    "oracle_receipt_hashes": dict(entry.oracle_receipt_hashes),
                }
            except StaleLedgerHeadError as exc:
                errors.append(
                    {
                        "code": "stale_ledger_predecessor_under_lock",
                        "message": str(exc),
                    }
                )
            except ValueError as exc:
                errors.append(
                    {
                        "code": "ledger_seal_failed",
                        "message": str(exc),
                    }
                )

    final_ok = len(errors) == 0
    receipt_body["ok"] = final_ok
    receipt_body["verdict"] = "CERTIFIED_NON_AUTHORITATIVE" if final_ok else "REJECTED"
    receipt_body["error_code"] = None if final_ok else errors[0]["code"]
    receipt_body["errors"] = errors
    receipt_body["ledger_seal"] = ledger_seal
    # Unconditional invariant: never grant execution authority on any path.
    receipt_body["may_execute"] = False
    receipt_body["authoritative"] = False
    return receipt_body


__all__ = [
    "ADVISORY_NODE_KINDS",
    "BLOCKED_NOESIS_SCHEMAS",
    "CERTCHECK_FIELDS",
    "CERTCHECK_SCHEMA",
    "CONDITIONAL_CERTCHECK_KINDS",
    "CarrierParseError",
    "MATH_CLAIM_NODE_KINDS",
    "NOESIS_CERT_RECEIPT_SCHEMA",
    "SUPPORTED_ADVISORY_EVIDENCE_TYPES",
    "SUPPORTED_CERTCHECK_KINDS",
    "SUPPORTED_CLAIM_EVIDENCE_TYPES",
    "SUPPORTED_NOESIS_CARRIER_SCHEMAS",
    "build_canonical_certcheck_claim",
    "certcheck_canonical",
    "certcheck_fnv1a_64",
    "certify_noesis_envelope",
    "compute_certcheck_claim_hash",
    "compute_certcheck_claim_id",
    "parse_strict_single_json",
    "parse_strict_single_sexpr",
    "project_claims_to_certificate_v1",
    "run_certcheck_strict",
    "validate_ce9_v2_attachment",
    "validate_noesis_carrier",
    "validate_proof_dag_envelope",
]
