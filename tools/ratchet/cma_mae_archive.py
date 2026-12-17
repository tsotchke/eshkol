"""Layer 7a: CMA-MAE Quality-Diversity Archive (Fontaine & Nikolaidis 2023).

Implements ADR-0071 Layer 7 Quality-Diversity archive for compiler/schedule elites:
  - Niche indexing over (subsystem, ir_size_bucket, precision_mode, target_backend).
  - Annealed archive cell thresholds: t_e <- (1 - alpha) * t_e + alpha * f(phi).
  - Strict monotonic elite retention per cell (elite replaced ONLY on strict
    fitness improvement, even when an intermediate candidate crosses t_e).
  - Full JSON persistence (save/load) with schema validation.

Copyright (C) tsotchke
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Optional, Tuple, Union

from .continuity_ledger import _advisory_file_lock


ARCHIVE_SCHEMA = "eshkol.cma_mae_archive.v1"


@dataclass(frozen=True)
class NicheKey:
    subsystem: str
    ir_size_bucket: str
    precision_mode: str
    target_backend: str

    def as_key_str(self) -> str:
        return f"{self.subsystem}|{self.ir_size_bucket}|{self.precision_mode}|{self.target_backend}"

    def to_dict(self) -> Dict[str, str]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "NicheKey":
        return cls(
            subsystem=str(data["subsystem"]),
            ir_size_bucket=str(data["ir_size_bucket"]),
            precision_mode=str(data["precision_mode"]),
            target_backend=str(data["target_backend"]),
        )


@dataclass
class CandidateRecord:
    candidate_id: str
    fitness: float
    patch_sha256: str
    niche: NicheKey
    metrics: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    updated_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "fitness": self.fitness,
            "patch_sha256": self.patch_sha256,
            "niche": self.niche.to_dict(),
            "metrics": self.metrics,
            "metadata": self.metadata,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CandidateRecord":
        return cls(
            candidate_id=str(data["candidate_id"]),
            fitness=float(data["fitness"]),
            patch_sha256=str(data["patch_sha256"]),
            niche=NicheKey.from_dict(data["niche"]),
            metrics=dict(data.get("metrics") or {}),
            metadata=dict(data.get("metadata") or {}),
            updated_at=str(data.get("updated_at") or ""),
        )


@dataclass
class ArchiveCell:
    niche: NicheKey
    threshold: float
    elite: Optional[CandidateRecord] = None
    update_count: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "niche": self.niche.to_dict(),
            "threshold": self.threshold,
            "elite": self.elite.to_dict() if self.elite is not None else None,
            "update_count": self.update_count,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ArchiveCell":
        elite_raw = data.get("elite")
        return cls(
            niche=NicheKey.from_dict(data["niche"]),
            threshold=float(data["threshold"]),
            elite=CandidateRecord.from_dict(elite_raw) if isinstance(elite_raw, dict) else None,
            update_count=int(data.get("update_count", 0)),
        )


class CMAMAEArchive:
    """CMA-MAE Quality-Diversity archive with annealed thresholds & strict elite retention."""

    def __init__(
        self,
        alpha: float = 0.1,
        min_score: float = 0.0,
    ) -> None:
        if not (0.0 < alpha <= 1.0):
            raise ValueError(f"alpha must be in (0, 1], got {alpha}")
        self.alpha = float(alpha)
        self.min_score = float(min_score)
        self._cells: Dict[str, ArchiveCell] = {}

    @property
    def cell_count(self) -> int:
        return len(self._cells)

    @property
    def qd_score(self) -> float:
        return sum(
            cell.elite.fitness
            for cell in self._cells.values()
            if cell.elite is not None
        )

    def get_cell(self, niche: NicheKey) -> Optional[ArchiveCell]:
        return self._cells.get(niche.as_key_str())

    def add(self, candidate: CandidateRecord) -> Dict[str, Any]:
        """Attempt to insert candidate into its niche cell using CMA-MAE rules.

        Rules (Fontaine & Nikolaidis 2023):
          1. If cell does not exist: initialize threshold t_e = min_score.
          2. Improvement delta = f(phi) - t_e.
          3. Candidate is accepted into the cell iff (cell is empty and f(phi) >= min_score)
             OR f(phi) > t_e.
          4. On acceptance, anneal threshold:
               t_e <- (1 - alpha) * t_e + alpha * f(phi).
          5. Strict elite retention: replace cell.elite ONLY if cell.elite is None
             OR f(phi) > cell.elite.fitness.
        """
        key = candidate.niche.as_key_str()
        cell = self._cells.get(key)
        is_new_cell = cell is None
        if cell is None:
            cell = ArchiveCell(niche=candidate.niche, threshold=self.min_score)
            self._cells[key] = cell

        old_threshold = cell.threshold
        improvement = candidate.fitness - old_threshold
        accepted = (cell.elite is None and candidate.fitness >= self.min_score) or (
            candidate.fitness > old_threshold
        )

        elite_replaced = False
        if accepted:
            cell.threshold = (1.0 - self.alpha) * old_threshold + self.alpha * candidate.fitness
            cell.update_count += 1
            if cell.elite is None or candidate.fitness > cell.elite.fitness:
                cell.elite = candidate
                elite_replaced = True

        return {
            "accepted": accepted,
            "elite_replaced": elite_replaced,
            "is_new_cell": is_new_cell,
            "niche_key": key,
            "fitness": candidate.fitness,
            "old_threshold": old_threshold,
            "new_threshold": cell.threshold,
            "improvement": improvement,
            "elite_fitness": cell.elite.fitness if cell.elite is not None else None,
            "elite_id": cell.elite.candidate_id if cell.elite is not None else None,
        }

    def best_elite(self) -> Optional[CandidateRecord]:
        elites = [c.elite for c in self._cells.values() if c.elite is not None]
        if not elites:
            return None
        return max(elites, key=lambda r: r.fitness)

    def list_elites(self) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for key in sorted(self._cells.keys()):
            cell = self._cells[key]
            out.append(cell.to_dict())
        return out

    def summary(self) -> Dict[str, Any]:
        best = self.best_elite()
        return {
            "schema": ARCHIVE_SCHEMA,
            "alpha": self.alpha,
            "min_score": self.min_score,
            "occupied_cells": len(self._cells),
            "qd_score": self.qd_score,
            "best_elite": best.to_dict() if best is not None else None,
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": ARCHIVE_SCHEMA,
            "alpha": self.alpha,
            "min_score": self.min_score,
            "cells": {k: self._cells[k].to_dict() for k in sorted(self._cells.keys())},
        }

    @staticmethod
    def _write_atomic_unlocked(dest: Path, payload: Dict[str, Any]) -> None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        serialized = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
        tmp_path: Optional[Path] = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=str(dest.parent),
                prefix=f".{dest.name}.",
                suffix=".tmp",
                delete=False,
            ) as tmp_fh:
                tmp_path = Path(tmp_fh.name)
                tmp_fh.write(serialized)
                tmp_fh.flush()
                os.fsync(tmp_fh.fileno())
            os.replace(str(tmp_path), str(dest))
            tmp_path = None
        finally:
            if tmp_path is not None and tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass

    def save(self, path: Union[str, Path]) -> Path:
        dest = Path(path)
        lock_path = dest.parent / f".{dest.name}.lock"
        with _advisory_file_lock(lock_path):
            self._write_atomic_unlocked(dest, self.to_dict())
        return dest

    @classmethod
    def add_and_save(
        cls,
        path: Union[str, Path],
        candidate: CandidateRecord,
        alpha: float = 0.1,
        min_score: float = 0.0,
    ) -> Tuple["CMAMAEArchive", Dict[str, Any]]:
        """Atomically lock, load, insert candidate, and persist a shared archive."""
        dest = Path(path)
        lock_path = dest.parent / f".{dest.name}.lock"
        with _advisory_file_lock(lock_path):
            if dest.is_file():
                archive = cls.from_dict(json.loads(dest.read_text(encoding="utf-8")))
            else:
                archive = cls(alpha=alpha, min_score=min_score)
            res = archive.add(candidate)
            cls._write_atomic_unlocked(dest, archive.to_dict())
            return archive, res

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CMAMAEArchive":
        schema = data.get("schema")
        if schema != ARCHIVE_SCHEMA:
            raise ValueError(f"Unsupported CMA-MAE archive schema: {schema!r}")
        archive = cls(
            alpha=float(data.get("alpha", 0.1)),
            min_score=float(data.get("min_score", 0.0)),
        )
        raw_cells = data.get("cells") or {}
        for k, cell_data in raw_cells.items():
            archive._cells[str(k)] = ArchiveCell.from_dict(cell_data)
        return archive

    @classmethod
    def load(cls, path: Union[str, Path]) -> "CMAMAEArchive":
        src = Path(path)
        if not src.is_file():
            return cls()
        data = json.loads(src.read_text(encoding="utf-8"))
        return cls.from_dict(data)
