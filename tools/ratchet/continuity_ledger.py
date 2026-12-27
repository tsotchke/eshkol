"""Layer 7b: Append-Only SHA-256 prev_hash-Chained Ratchet Continuity Ledger.

Implements ADR-0071 Layer 7 continuity chain (matching EshkolCE9CertChain /
cert_chain_v2 prev_hash chaining semantics):
  - Append-only JSONL ledger recording every ratchet state transition:
      (parent_sha, tcb_manifest_sha256, candidate_patch_sha256,
       frozen_snapshot_sha256, oracle_receipt_hashes, e_process_state,
       nogood_chain_head, verdict, new_sha)
  - Each record links via prev_hash to the previous record's entry_hash
    (starting from GENESIS_HASH = 64 zeros).
  - verify_chain() replays every entry and detects any tampering, deletion,
    reordering, or hash mismatch.

Copyright (C) tsotchke
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]


LEDGER_SCHEMA = "eshkol.ratchet_continuity_ledger.v1"
GENESIS_HASH = "0" * 64

VALID_VERDICTS = frozenset(
    {
        "ADMIT",
        "ADMIT_GAIN",
        "ADMIT_SIMPLIFICATION",
        "REJECT",
        "REJECT_REGRESSION",
        "REJECT_NO_GAIN",
        "CONTINUE",
        "HALT_DRIFT",
        "BLOCK_TCB_TAMPER",
        "BLOCK_HARNESS_EXPLOIT",
        "BLOCK_HOLD_VETO",
    }
)


class StaleLedgerHeadError(ValueError):
    """Raised when the continuity ledger head changed before an expected-head append."""


def _reject_nonfinite_constant(val: str) -> Any:
    raise ValueError(f"Non-finite JSON constant not allowed: {val}")


@contextmanager
def _advisory_file_lock(lock_path: Path) -> Iterator[None]:
    """Cross-process exclusive advisory file lock (POSIX flock, graceful fallback)."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as lock_fh:
        if fcntl is not None:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
        else:  # pragma: no cover - non-POSIX fallback
            yield


def compute_entry_hash(record_without_hash: Dict[str, Any]) -> str:
    """Compute canonical SHA-256 digest of a ledger entry excluding entry_hash."""
    payload = {k: v for k, v in record_without_hash.items() if k != "entry_hash"}
    canonical = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class RatchetLedgerEntry:
    schema: str
    seq: int
    timestamp_utc: str
    prev_hash: str
    parent_sha: str
    tcb_manifest_sha256: str
    candidate_patch_sha256: str
    frozen_snapshot_sha256: str
    oracle_receipt_hashes: Dict[str, str]
    e_process_state: Dict[str, Any]
    nogood_chain_head: str
    verdict: str
    new_sha: str
    entry_hash: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RatchetLedgerEntry":
        return cls(
            schema=str(data["schema"]),
            seq=int(data["seq"]),
            timestamp_utc=str(data["timestamp_utc"]),
            prev_hash=str(data["prev_hash"]),
            parent_sha=str(data["parent_sha"]),
            tcb_manifest_sha256=str(data["tcb_manifest_sha256"]),
            candidate_patch_sha256=str(data["candidate_patch_sha256"]),
            frozen_snapshot_sha256=str(data["frozen_snapshot_sha256"]),
            oracle_receipt_hashes=dict(data.get("oracle_receipt_hashes") or {}),
            e_process_state=dict(data.get("e_process_state") or {}),
            nogood_chain_head=str(data.get("nogood_chain_head") or ""),
            verdict=str(data["verdict"]),
            new_sha=str(data["new_sha"]),
            entry_hash=str(data["entry_hash"]),
        )


class RatchetContinuityLedger:
    """Append-only prev_hash-chained JSONL Ratchet Continuity Ledger."""

    def __init__(self, path: Union[str, Path]) -> None:
        self.path = Path(path)

    @property
    def _lock_path(self) -> Path:
        return self.path.parent / f".{self.path.name}.lock"

    def read_entries(self) -> List[RatchetLedgerEntry]:
        """Read all entries from the JSONL ledger."""
        if not self.path.is_file():
            return []
        entries: List[RatchetLedgerEntry] = []
        for idx, raw_line in enumerate(self.path.read_text(encoding="utf-8").splitlines()):
            line = raw_line.strip()
            if not line:
                continue
            data = json.loads(line, parse_constant=_reject_nonfinite_constant)
            if not isinstance(data, dict):
                raise ValueError(f"Line {idx + 1}: expected JSON object")
            entries.append(RatchetLedgerEntry.from_dict(data))
        return entries

    def chain_head(self) -> Tuple[int, str]:
        """Return (next_seq, current_head_hash)."""
        entries = self.read_entries()
        if not entries:
            return 0, GENESIS_HASH
        return entries[-1].seq + 1, entries[-1].entry_hash

    def append(
        self,
        *,
        parent_sha: str,
        tcb_manifest_sha256: str,
        candidate_patch_sha256: str,
        frozen_snapshot_sha256: str,
        oracle_receipt_hashes: Dict[str, str],
        e_process_state: Dict[str, Any],
        nogood_chain_head: str,
        verdict: str,
        new_sha: str,
        timestamp_utc: Optional[str] = None,
    ) -> RatchetLedgerEntry:
        """Append a newly hashed transition entry to the continuity ledger."""
        return self._append_locked(
            expected_prev_hash=None,
            parent_sha=parent_sha,
            tcb_manifest_sha256=tcb_manifest_sha256,
            candidate_patch_sha256=candidate_patch_sha256,
            frozen_snapshot_sha256=frozen_snapshot_sha256,
            oracle_receipt_hashes=oracle_receipt_hashes,
            e_process_state=e_process_state,
            nogood_chain_head=nogood_chain_head,
            verdict=verdict,
            new_sha=new_sha,
            timestamp_utc=timestamp_utc,
        )

    def append_if_head_matches(
        self,
        *,
        expected_prev_hash: str,
        parent_sha: str,
        tcb_manifest_sha256: str,
        candidate_patch_sha256: str,
        frozen_snapshot_sha256: str,
        oracle_receipt_hashes: Dict[str, str],
        e_process_state: Dict[str, Any],
        nogood_chain_head: str,
        verdict: str,
        new_sha: str,
        timestamp_utc: Optional[str] = None,
    ) -> RatchetLedgerEntry:
        """Atomically verify expected_prev_hash under the writer lock and append.

        Raises StaleLedgerHeadError (failing closed without writing) if the
        observed ledger head under the lock differs from expected_prev_hash.
        """
        return self._append_locked(
            expected_prev_hash=str(expected_prev_hash),
            parent_sha=parent_sha,
            tcb_manifest_sha256=tcb_manifest_sha256,
            candidate_patch_sha256=candidate_patch_sha256,
            frozen_snapshot_sha256=frozen_snapshot_sha256,
            oracle_receipt_hashes=oracle_receipt_hashes,
            e_process_state=e_process_state,
            nogood_chain_head=nogood_chain_head,
            verdict=verdict,
            new_sha=new_sha,
            timestamp_utc=timestamp_utc,
        )

    def _append_locked(
        self,
        *,
        expected_prev_hash: Optional[str],
        parent_sha: str,
        tcb_manifest_sha256: str,
        candidate_patch_sha256: str,
        frozen_snapshot_sha256: str,
        oracle_receipt_hashes: Dict[str, str],
        e_process_state: Dict[str, Any],
        nogood_chain_head: str,
        verdict: str,
        new_sha: str,
        timestamp_utc: Optional[str] = None,
    ) -> RatchetLedgerEntry:
        if verdict not in VALID_VERDICTS:
            raise ValueError(f"Invalid verdict '{verdict}'. Must be one of {sorted(VALID_VERDICTS)}")

        # Lock the entire verify + head read + append + fsync transaction across processes.
        with _advisory_file_lock(self._lock_path):
            # Verify existing chain integrity before appending so we never extend a tampered ledger
            if self.path.is_file() and self.path.stat().st_size > 0:
                check = self.verify_chain()
                if not check["ok"]:
                    raise ValueError(
                        f"Cannot append to tampered continuity ledger: {check['errors'][0]}"
                    )

            next_seq, prev_hash = self.chain_head()
            if expected_prev_hash is not None and prev_hash != expected_prev_hash:
                raise StaleLedgerHeadError(
                    f"Stale ledger predecessor under lock: expected {expected_prev_hash}, observed {prev_hash}"
                )
            ts = timestamp_utc or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            body: Dict[str, Any] = {
                "schema": LEDGER_SCHEMA,
                "seq": next_seq,
                "timestamp_utc": ts,
                "prev_hash": prev_hash,
                "parent_sha": str(parent_sha),
                "tcb_manifest_sha256": str(tcb_manifest_sha256),
                "candidate_patch_sha256": str(candidate_patch_sha256),
                "frozen_snapshot_sha256": str(frozen_snapshot_sha256),
                "oracle_receipt_hashes": {str(k): str(v) for k, v in oracle_receipt_hashes.items()},
                "e_process_state": dict(e_process_state),
                "nogood_chain_head": str(nogood_chain_head),
                "verdict": str(verdict),
                "new_sha": str(new_sha),
            }
            entry_hash = compute_entry_hash(body)
            body["entry_hash"] = entry_hash
            serialized = json.dumps(
                body,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=True,
                allow_nan=False,
            )
            entry = RatchetLedgerEntry.from_dict(body)

            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(serialized + "\n")
                f.flush()
                os.fsync(f.fileno())
            return entry

    def verify_chain(self) -> Dict[str, Any]:
        """Verify every entry's sequence number, prev_hash link, and SHA-256 entry_hash."""
        if not self.path.is_file():
            return {
                "ok": True,
                "exists": False,
                "length": 0,
                "chain_head": GENESIS_HASH,
                "errors": [],
            }

        errors: List[str] = []
        expected_seq = 0
        expected_prev = GENESIS_HASH
        count = 0

        for line_no, raw_line in enumerate(self.path.read_text(encoding="utf-8").splitlines(), start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                data = json.loads(line, parse_constant=_reject_nonfinite_constant)
            except ValueError as exc:
                errors.append(f"line {line_no}: invalid JSON ({exc})")
                continue

            if not isinstance(data, dict):
                errors.append(f"line {line_no}: expected JSON object")
                continue

            count += 1
            if data.get("schema") != LEDGER_SCHEMA:
                errors.append(f"line {line_no}: unexpected schema {data.get('schema')!r}")
            if data.get("seq") != expected_seq:
                errors.append(f"line {line_no}: seq mismatch (expected {expected_seq}, got {data.get('seq')})")
            if data.get("prev_hash") != expected_prev:
                errors.append(
                    f"line {line_no}: prev_hash mismatch (expected {expected_prev}, got {data.get('prev_hash')})"
                )

            recorded_hash = str(data.get("entry_hash") or "")
            recomputed = compute_entry_hash(data)
            if recorded_hash != recomputed:
                errors.append(
                    f"line {line_no}: entry_hash tamper detected (recorded {recorded_hash}, recomputed {recomputed})"
                )

            expected_seq += 1
            expected_prev = recorded_hash

        return {
            "ok": len(errors) == 0,
            "exists": True,
            "length": count,
            "chain_head": expected_prev,
            "errors": errors,
        }
