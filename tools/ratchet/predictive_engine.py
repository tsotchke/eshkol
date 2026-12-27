"""Self-Calibrating Predictive Compiler World Model & Active-Inference Engine.

Provides zero-dependency predictive compiler intelligence for `eshkol-mcp` v2.3:
  1. `predict_impact`: Coupled-artifact & blast-radius causal graph + ICC bridge
     enrichment + pre-emptive repair checklist before pushing.
  2. `predict_perf`: Power-law / polynomial scaling models with split conformal
     prediction intervals + expected e-process sample count N* to clear SAVI/Fishtest.
  3. `predict_sensitivity`: Forward-mode dual numbers & central-difference Hessian
     diagonal curvature with trust-region steepest-descent/Newton step advisor.
  4. `predict_counterfactual`: Causal intervention delta simulator with conformal
     uncertainty bands over the coupled-artifact graph & ratchet history.
  5. `WorldModelCalibrator`: Append-only prediction/outcome ledger computing Brier
     score, empirical coverage, CRPS-style pinball loss, and online Conformal PID
     uncertainty threshold adaptation.
  6. `predict_next_experiment` & `predict_trajectory`: Active-inference Expected
     Information Gain (EIG) / Pareto-per-minute experiment ranker and multi-generation
     metric trajectory forecaster over the Ratchet Continuity Ledger.

Copyright (C) tsotchke
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import fnmatch
import hashlib
import json
import math
from pathlib import Path
import subprocess
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from .cma_mae_archive import CMAMAEArchive, NicheKey
from .conformal_drift_sentinel import ConformalPIDTracker
from .continuity_ledger import RatchetContinuityLedger
from .e_process_gate import elo_to_score


WORLD_MODEL_SCHEMA = "eshkol.world_model_prediction.v1"


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _norm_path(p: str) -> str:
    s = str(p).strip().replace("\\", "/")
    while s.startswith("./"):
        s = s[2:]
    return s


# ---------------------------------------------------------------------------
# 1. Self-Calibrating World-Model Ledger (WorldModelCalibrator)
# ---------------------------------------------------------------------------


def pinball_loss(y_true: float, y_pred: float, quantile: float) -> float:
    """Pinball (quantile) loss at quantile tau in (0, 1)."""
    diff = y_true - y_pred
    return max(quantile * diff, (quantile - 1.0) * diff)


class WorldModelCalibrator:
    """Append-only prediction/outcome ledger with online Conformal PID calibration."""

    def __init__(
        self,
        ledger_path: Union[str, Path],
        alpha: float = 0.1,
        q_init: float = 1.0,
    ) -> None:
        self.path = Path(ledger_path)
        self.alpha = float(alpha)
        self.q_init = float(q_init)

    def _read_records(self) -> List[Dict[str, Any]]:
        if not self.path.is_file():
            return []
        records: List[Dict[str, Any]] = []
        for raw in self.path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    records.append(obj)
            except ValueError:
                continue
        return records

    def _append_record(self, rec: Dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, sort_keys=True, separators=(",", ":")) + "\n")

    def log_prediction(
        self,
        *,
        predictor: str,
        predicted_point: Optional[float] = None,
        predicted_lo: Optional[float] = None,
        predicted_hi: Optional[float] = None,
        predicted_prob: Optional[float] = None,
        alpha: Optional[float] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Log a prediction and return its unique prediction_id."""
        ts = _utc_now()
        existing = len(self._read_records())
        seed = f"{ts}|{predictor}|{existing}|{predicted_point}|{predicted_prob}"
        pid = "pred-" + hashlib.sha256(seed.encode("utf-8")).hexdigest()[:12]
        rec = {
            "schema": WORLD_MODEL_SCHEMA,
            "record_type": "prediction",
            "prediction_id": pid,
            "predictor": str(predictor),
            "timestamp_utc": ts,
            "predicted_point": float(predicted_point) if predicted_point is not None else None,
            "predicted_lo": float(predicted_lo) if predicted_lo is not None else None,
            "predicted_hi": float(predicted_hi) if predicted_hi is not None else None,
            "predicted_prob": float(predicted_prob) if predicted_prob is not None else None,
            "alpha": float(alpha if alpha is not None else self.alpha),
            "metadata": dict(metadata or {}),
        }
        self._append_record(rec)
        return pid

    def record_outcome(
        self,
        prediction_id: str,
        observed_value: Optional[float] = None,
        observed_event: Optional[bool] = None,
        notes: str = "",
    ) -> Dict[str, Any]:
        """Record observed outcome for a logged prediction and compute calibration metrics."""
        records = self._read_records()
        pred: Optional[Dict[str, Any]] = None
        for rec in records:
            if rec.get("record_type") == "prediction" and rec.get("prediction_id") == prediction_id:
                pred = rec
                break
        if pred is None:
            return {
                "ok": False,
                "error": "unknown_prediction_id",
                "message": f"No logged prediction found for prediction_id={prediction_id!r}",
            }

        brier: Optional[float] = None
        covered: Optional[bool] = None
        crps_pinball: Optional[float] = None
        nonconformity: Optional[float] = None

        p_prob = pred.get("predicted_prob")
        if p_prob is not None and (observed_event is not None or observed_value is not None):
            y_bin = (
                (1.0 if observed_event else 0.0)
                if observed_event is not None
                else (1.0 if float(observed_value) >= 0.5 else 0.0)
            )
            brier = (float(p_prob) - y_bin) ** 2

        p_lo = pred.get("predicted_lo")
        p_hi = pred.get("predicted_hi")
        p_pt = pred.get("predicted_point")
        pred_alpha = float(pred.get("alpha", self.alpha))
        if observed_value is not None and p_lo is not None and p_hi is not None:
            obs = float(observed_value)
            lo = float(p_lo)
            hi = float(p_hi)
            covered = (lo <= obs <= hi)
            mid = float(p_pt) if p_pt is not None else 0.5 * (lo + hi)
            half_width = max(0.5 * (hi - lo), 1e-9)
            nonconformity = abs(obs - mid) / half_width
            # 3-quantile CRPS-style average pinball loss at (alpha/2, 0.5, 1-alpha/2)
            q_lo = max(0.01, 0.5 * pred_alpha)
            q_hi = min(0.99, 1.0 - 0.5 * pred_alpha)
            crps_pinball = (
                pinball_loss(obs, lo, q_lo)
                + pinball_loss(obs, mid, 0.5)
                + pinball_loss(obs, hi, q_hi)
            ) / 3.0
        elif observed_value is not None and p_pt is not None:
            obs = float(observed_value)
            mid = float(p_pt)
            crps_pinball = pinball_loss(obs, mid, 0.5)
            nonconformity = abs(obs - mid) / max(abs(mid), 1.0)

        out_rec = {
            "schema": WORLD_MODEL_SCHEMA,
            "record_type": "outcome",
            "prediction_id": prediction_id,
            "predictor": pred.get("predictor", "unknown"),
            "timestamp_utc": _utc_now(),
            "observed_value": float(observed_value) if observed_value is not None else None,
            "observed_event": bool(observed_event) if observed_event is not None else None,
            "brier_score": brier,
            "covered": covered,
            "pinball_loss": crps_pinball,
            "nonconformity_score": nonconformity,
            "notes": str(notes),
        }
        self._append_record(out_rec)

        summary = self.calibration_summary()
        return {
            "ok": True,
            "prediction_id": prediction_id,
            "outcome": out_rec,
            "calibration": summary,
        }

    def calibration_summary(self) -> Dict[str, Any]:
        """Replay all predictions & outcomes through Conformal PID to compute live calibration."""
        records = self._read_records()
        preds: Dict[str, Dict[str, Any]] = {}
        outcomes: List[Dict[str, Any]] = []
        for rec in records:
            rtype = rec.get("record_type")
            if rtype == "prediction":
                preds[str(rec.get("prediction_id"))] = rec
            elif rtype == "outcome":
                outcomes.append(rec)

        pid = ConformalPIDTracker(
            alpha=self.alpha,
            kp=0.20,
            ki=0.01,
            kd=0.05,
            q_init=self.q_init,
            q_min=0.25,
            q_max=5.0,
            integral_drift_limit=4.0,
        )

        briers: List[float] = []
        coverages: List[float] = []
        pinballs: List[float] = []
        by_predictor: Dict[str, Dict[str, Any]] = {}
        last_pid_state: Dict[str, Any] = {
            "step": 0,
            "q_next": pid.q,
            "integral_error": 0.0,
            "empirical_miscoverage_rate": 0.0,
            "target_alpha": self.alpha,
            "drift_alert": False,
        }

        for out in outcomes:
            pname = str(out.get("predictor") or "unknown")
            bucket = by_predictor.setdefault(
                pname,
                {"outcomes": 0, "brier_sum": 0.0, "brier_n": 0, "cov_sum": 0.0, "cov_n": 0, "pinball_sum": 0.0, "pinball_n": 0},
            )
            bucket["outcomes"] += 1

            b = out.get("brier_score")
            if b is not None:
                bf = float(b)
                briers.append(bf)
                bucket["brier_sum"] += bf
                bucket["brier_n"] += 1

            c = out.get("covered")
            if c is not None:
                cf = 1.0 if c else 0.0
                coverages.append(cf)
                bucket["cov_sum"] += cf
                bucket["cov_n"] += 1

            pb = out.get("pinball_loss")
            if pb is not None:
                pbf = float(pb)
                pinballs.append(pbf)
                bucket["pinball_sum"] += pbf
                bucket["pinball_n"] += 1

            nc = out.get("nonconformity_score")
            if nc is not None:
                last_pid_state = pid.step(float(nc))

        per_predictor_clean: Dict[str, Dict[str, Any]] = {}
        for pname, b in by_predictor.items():
            per_predictor_clean[pname] = {
                "outcomes": b["outcomes"],
                "mean_brier": round(b["brier_sum"] / b["brier_n"], 6) if b["brier_n"] else None,
                "empirical_coverage": round(b["cov_sum"] / b["cov_n"], 4) if b["cov_n"] else None,
                "mean_pinball_loss": round(b["pinball_sum"] / b["pinball_n"], 6) if b["pinball_n"] else None,
            }

        return {
            "ok": True,
            "ledger_path": str(self.path),
            "exists": self.path.is_file(),
            "total_predictions": len(preds),
            "resolved_outcomes": len(outcomes),
            "unresolved_predictions": max(0, len(preds) - len(outcomes)),
            "target_coverage": round(1.0 - self.alpha, 4),
            "empirical_coverage": round(sum(coverages) / len(coverages), 4) if coverages else None,
            "mean_brier_score": round(sum(briers) / len(briers), 6) if briers else None,
            "mean_pinball_loss": round(sum(pinballs) / len(pinballs), 6) if pinballs else None,
            "conformal_pid": {
                "q_scale": round(float(pid.q), 4),
                "steps": int(last_pid_state.get("step", 0)),
                "integral_error": round(float(last_pid_state.get("integral_error", 0.0)), 4),
                "empirical_miscoverage_rate": round(float(last_pid_state.get("empirical_miscoverage_rate", 0.0)), 4),
                "target_alpha": self.alpha,
                "drift_alert": bool(last_pid_state.get("drift_alert", False)),
            },
            "by_predictor": per_predictor_clean,
        }

    def current_uncertainty_scale(self) -> float:
        """Return the current online Conformal PID multiplicative interval scale factor."""
        summary = self.calibration_summary()
        return float(summary["conformal_pid"]["q_scale"])


# ---------------------------------------------------------------------------
# 2. Coupled-Artifact & Blast-Radius Causal Graph (predict_impact)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CoupledArtifactRule:
    rule_id: str
    trigger_globs: Tuple[str, ...]
    coupled_artifacts: Tuple[str, ...]
    affected_gates: Tuple[str, ...]
    base_stale_prob: float
    est_memory_mb: int
    est_time_sec: int
    repair_commands: Tuple[str, ...]
    rationale: str


ESHKOL_COUPLED_ARTIFACT_RULES: Tuple[CoupledArtifactRule, ...] = (
    CoupledArtifactRule(
        rule_id="vm_prelude_cache_coupling",
        trigger_globs=(
            "lib/backend/vm_compiler.c",
            "lib/backend/vm_native.c",
            "lib/backend/eshkol_vm.c",
            "lib/backend/vm_*.c",
            "lib/core/*.esk",
        ),
        coupled_artifacts=(
            "lib/backend/vm_prelude_cache.h",
            "lib/backend/vm_binding_origins.h",
        ),
        affected_gates=("vm_parity", "vm_prelude_freshness", "ctest_vm"),
        base_stale_prob=0.88,
        est_memory_mb=1200,
        est_time_sec=45,
        repair_commands=(
            "python3 scripts/generate_vm_prelude_cache.py",
            "cmake --build build --target eshkol-vm-standalone && python3 tests/toolchain/test_eshkol_mcp_server.py -k vm_parity",
        ),
        rationale=(
            "Changes to VM compiler/native dispatch or core stdlib shift prelude opcode "
            "offsets and binding origin tables cached in vm_prelude_cache.h and vm_binding_origins.h."
        ),
    ),
    CoupledArtifactRule(
        rule_id="wasm_core_import_keys_coupling",
        trigger_globs=(
            "site/static/eshkol-runtime.js",
            "web/eshkol-repl.js",
            "lib/backend/wasm_*.cpp",
            "lib/backend/wasm_*.c",
        ),
        coupled_artifacts=("scripts/wasm_core_import_keys.json",),
        affected_gates=("wasm_import_parity", "wasm_browser_runtime", "site_release_verify"),
        base_stale_prob=0.85,
        est_memory_mb=600,
        est_time_sec=25,
        repair_commands=(
            "python3 scripts/check_wasm_core_imports.py --update",
            "python3 scripts/verify_site_release.py",
        ),
        rationale=(
            "JS/WASM host import surface changes must stay synchronized with "
            "scripts/wasm_core_import_keys.json to avoid browser instantiation link errors."
        ),
    ),
    CoupledArtifactRule(
        rule_id="abi_header_baseline_coupling",
        trigger_globs=("inc/eshkol/*.h", "inc/eshkol/**/*.h"),
        coupled_artifacts=(".icc/abi-header-baseline.json",),
        affected_gates=("abi_header_guard", "llvm_codegen_build", "ffi_boundary"),
        base_stale_prob=0.82,
        est_memory_mb=2400,
        est_time_sec=90,
        repair_commands=(
            "python3 scripts/check_abi_headers.py --verify",
            "icc guard-diff",
        ),
        rationale=(
            "Public C/C++ header edits under inc/eshkol/ affect ABI struct layouts and "
            "exported symbol signatures pinned by .icc/abi-header-baseline.json."
        ),
    ),
    CoupledArtifactRule(
        rule_id="site_wasm_bundle_coupling",
        trigger_globs=("site/src/main.esk", "site/src/*.esk", "site/src/**/*.esk"),
        coupled_artifacts=("site/static/eshkol-site.wasm",),
        affected_gates=("site_release_verify", "wasm_bundle_size"),
        base_stale_prob=0.92,
        est_memory_mb=900,
        est_time_sec=35,
        repair_commands=(
            "python3 scripts/build_site_wasm.py",
            "python3 scripts/verify_site_release.py",
        ),
        rationale=(
            "Edits to site/src/*.esk require regenerating site/static/eshkol-site.wasm "
            "and passing scripts/verify_site_release.py."
        ),
    ),
    CoupledArtifactRule(
        rule_id="ctest_release_record_coupling",
        trigger_globs=(
            "CMakeLists.txt",
            "tests/CMakeLists.txt",
            "tests/toolchain/*test*.py",
            "tests/toolchain/*test*.cpp",
        ),
        coupled_artifacts=("tests/coverage/release_record.json",),
        affected_gates=("self_verdict_ctest_inventory", "release_gate_inputs"),
        base_stale_prob=0.72,
        est_memory_mb=512,
        est_time_sec=20,
        repair_commands=(
            "python3 tests/toolchain/test_self_verdict_ctest_inventory.py -v",
            "python3 tests/toolchain/test_release_gate_inputs.py -v",
        ),
        rationale=(
            "Adding or renaming CTest targets in CMakeLists.txt can drift ctest_total "
            "recorded in tests/coverage/release_record.json."
        ),
    ),
    CoupledArtifactRule(
        rule_id="ratchet_tcb_manifest_coupling",
        trigger_globs=(
            "tools/ratchet/*.py",
            "tools/certcheck/*.py",
        ),
        coupled_artifacts=(".icc/ratchet/tcb_manifest.json",),
        affected_gates=("ratchet_tcb_verify", "ratchet_unit_tests"),
        base_stale_prob=0.90,
        est_memory_mb=256,
        est_time_sec=15,
        repair_commands=(
            "python3 tests/toolchain/test_ratchet_engine.py -v",
            "python3 tests/toolchain/test_predictive_engine.py -v",
        ),
        rationale=(
            "Ratchet harness or certcheck verifier changes alter SHA-256 digests pinned "
            "in .icc/ratchet/tcb_manifest.json when a pinned manifest is active."
        ),
    ),
    CoupledArtifactRule(
        rule_id="llvm_codegen_core_coupling",
        trigger_globs=(
            "lib/backend/llvm_codegen*.cpp",
            "lib/backend/*_codegen.cpp",
            "lib/frontend/*.cpp",
        ),
        coupled_artifacts=(),
        affected_gates=("llvm_aot_jit_parity", "vm_parity", "ad_gradcheck", "oalr_memory"),
        base_stale_prob=0.55,
        est_memory_mb=4200,
        est_time_sec=140,
        repair_commands=(
            "cmake --build build --target eshkol-run",
            "python3 tests/toolchain/test_eshkol_mcp_server.py -v",
        ),
        rationale=(
            "Core LLVM codegen or frontend changes require native JIT/AOT rebuild and "
            "cross-engine parity + AD gradcheck verification."
        ),
    ),
    CoupledArtifactRule(
        rule_id="gpu_ulg_backend_coupling",
        trigger_globs=(
            "lib/backend/gpu_*.cpp",
            "lib/backend/ulg_*.cpp",
            "lib/backend/metal_*.mm",
            "lib/backend/cuda_*.cu",
        ),
        coupled_artifacts=(),
        affected_gates=("gpu_ulg_emit", "wgsl_metal_cuda_spirv_parity"),
        base_stale_prob=0.60,
        est_memory_mb=1800,
        est_time_sec=60,
        repair_commands=(
            "cmake --build build --target eshkol-gpu-emit",
            "python3 tests/toolchain/test_eshkol_mcp_server.py -k gpu_emit",
        ),
        rationale=(
            "GPU/ULG 2.0 backend edits require regenerating and validating WGSL, Metal, "
            "CUDA, SPIR-V, and C99 emission parity."
        ),
    ),
)


def _match_any_glob(path: str, globs: Sequence[str]) -> bool:
    for pattern in globs:
        if fnmatch.fnmatch(path, pattern):
            return True
    return False


def _query_icc_json(
    icc_bin: Optional[str],
    repo_root: Path,
    args: List[str],
    timeout_sec: float = 8.0,
) -> Optional[Dict[str, Any]]:
    if not icc_bin:
        return None
    try:
        proc = subprocess.run(
            [icc_bin, *args],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        if proc.returncode != 0:
            return None
        txt = proc.stdout.strip()
        if not txt:
            return None
        parsed = json.loads(txt)
        return parsed if isinstance(parsed, dict) else {"data": parsed}
    except Exception:
        return None


def predict_impact(
    changed_paths: Sequence[str],
    *,
    repo_root: Optional[Path] = None,
    icc_bin: Optional[str] = None,
    query_icc: bool = False,
    calibrator: Optional[WorldModelCalibrator] = None,
) -> Dict[str, Any]:
    """Predict blast radius, stale coupled artifacts, gate failure risk, and repair checklist."""
    normed = [_norm_path(p) for p in changed_paths if str(p).strip()]
    changed_set = set(normed)
    root = repo_root or Path.cwd()

    triggered_rules: List[Dict[str, Any]] = []
    predicted_stale: List[Dict[str, Any]] = []
    co_updated: List[str] = []
    gate_probs: Dict[str, float] = {}
    repair_checklist: List[Dict[str, Any]] = []
    seen_commands: set[str] = set()

    total_mem_mb = 256
    total_time_sec = 5

    for rule in ESHKOL_COUPLED_ARTIFACT_RULES:
        matched_inputs = [p for p in normed if _match_any_glob(p, rule.trigger_globs)]
        if not matched_inputs:
            continue

        stale_for_rule: List[str] = []
        for art in rule.coupled_artifacts:
            if art in changed_set:
                if art not in co_updated:
                    co_updated.append(art)
            else:
                stale_for_rule.append(art)
                predicted_stale.append({
                    "artifact": art,
                    "triggered_by": matched_inputs,
                    "rule_id": rule.rule_id,
                    "stale_probability": rule.base_stale_prob,
                    "exists_in_repo": (root / art).is_file(),
                    "rationale": rule.rationale,
                })

        # Gate failure probability drops if all coupled artifacts were co-updated
        effective_prob = rule.base_stale_prob if (stale_for_rule or not rule.coupled_artifacts) else round(rule.base_stale_prob * 0.25, 4)
        for gate in rule.affected_gates:
            prev = gate_probs.get(gate, 0.0)
            # Independent-failure union: 1 - (1 - p1)(1 - p2)
            gate_probs[gate] = round(1.0 - (1.0 - prev) * (1.0 - effective_prob), 4)

        total_mem_mb = max(total_mem_mb, rule.est_memory_mb)
        total_time_sec += rule.est_time_sec

        for cmd in rule.repair_commands:
            if cmd not in seen_commands:
                seen_commands.add(cmd)
                repair_checklist.append({
                    "command": cmd,
                    "rule_id": rule.rule_id,
                    "priority": "required" if stale_for_rule else "recommended",
                    "reason": rule.rationale,
                })

        triggered_rules.append({
            "rule_id": rule.rule_id,
            "matched_paths": matched_inputs,
            "stale_artifacts": stale_for_rule,
            "affected_gates": list(rule.affected_gates),
        })

    # Optional ICC enrichment (impact-analysis, selective-test-route, nogood-memory)
    icc_signals: Dict[str, Any] = {"queried": False}
    if query_icc and icc_bin:
        icc_signals["queried"] = True
        if normed:
            imp = _query_icc_json(icc_bin, root, ["impact-analysis", normed[0], "--json"])
            if imp is not None:
                icc_signals["impact_analysis"] = imp
            route = _query_icc_json(
                icc_bin,
                root,
                ["selective-test-route", "--changed", ",".join(normed[:8]), "--json"],
            )
            if route is not None:
                icc_signals["selective_test_route"] = route
        nogood = _query_icc_json(icc_bin, root, ["nogood-memory", "list", "--json"])
        if nogood is not None:
            icc_signals["nogood_memory"] = nogood

    # Overall failure probability (union across all predicted gates)
    if gate_probs:
        surv = 1.0
        for p in gate_probs.values():
            surv *= (1.0 - p)
        overall_failure_prob = round(1.0 - surv, 4)
    else:
        overall_failure_prob = 0.05 if normed else 0.0

    # Risk tier
    if predicted_stale or overall_failure_prob >= 0.75:
        risk_tier = "HIGH"
    elif overall_failure_prob >= 0.35:
        risk_tier = "MEDIUM"
    else:
        risk_tier = "LOW"

    prediction_id: Optional[str] = None
    if calibrator is not None:
        prediction_id = calibrator.log_prediction(
            predictor="predict_impact",
            predicted_prob=overall_failure_prob,
            metadata={"changed_paths": normed[:16], "stale_count": len(predicted_stale)},
        )

    return {
        "ok": True,
        "prediction_id": prediction_id,
        "changed_paths": normed,
        "risk_tier": risk_tier,
        "overall_ci_failure_probability": overall_failure_prob,
        "triggered_rules": triggered_rules,
        "predicted_stale_artifacts": predicted_stale,
        "co_updated_artifacts": co_updated,
        "gate_failure_probabilities": gate_probs,
        "host_resource_estimate": {
            "estimated_peak_memory_mb": total_mem_mb,
            "estimated_validation_time_sec": total_time_sec,
        },
        "preemptive_repair_checklist": repair_checklist,
        "icc_signals": icc_signals,
    }


# ---------------------------------------------------------------------------
# 3. Conformal Scaling & Resource Forecaster (predict_perf)
# ---------------------------------------------------------------------------


def _fit_power_law(xs: Sequence[float], ys: Sequence[float]) -> Tuple[str, Callable[[float], float], Dict[str, float]]:
    """Fit power law Y = a * X^b via log-log OLS (fallback to linear OLS if any y <= 0)."""
    n = len(xs)
    if n < 2:
        c = float(ys[0]) if ys else 0.0
        return "constant", (lambda _x, _c=c: _c), {"a": c, "b": 0.0}

    if all(x > 0.0 for x in xs) and all(y > 0.0 for y in ys):
        lx = [math.log(x) for x in xs]
        ly = [math.log(y) for y in ys]
        mx = sum(lx) / n
        my = sum(ly) / n
        sxx = sum((u - mx) ** 2 for u in lx)
        if sxx > 1e-12:
            b = sum((u - mx) * (v - my) for u, v in zip(lx, ly)) / sxx
            ln_a = my - b * mx
            a = math.exp(ln_a)
            return (
                "power_law",
                (lambda x, _a=a, _b=b: _a * (max(float(x), 1e-12) ** _b)),
                {"a": a, "b": b},
            )

    # Fallback: linear OLS Y = c0 + c1 * X
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    c1 = (sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx) if sxx > 1e-12 else 0.0
    c0 = my - c1 * mx
    return "linear", (lambda x, _c0=c0, _c1=c1: max(0.0, _c0 + _c1 * float(x))), {"c0": c0, "c1": c1}


def _conformal_quantile(residuals: Sequence[float], alpha: float) -> float:
    """Finite-sample split conformal quantile at level (1 - alpha)."""
    if not residuals:
        return 0.0
    vals = sorted(abs(float(r)) for r in residuals)
    n = len(vals)
    rank = min(n, max(1, int(math.ceil((n + 1) * (1.0 - alpha)))))
    return vals[rank - 1]


def estimate_e_process_samples(
    *,
    delta_mean: Optional[float] = None,
    elo_delta: Optional[float] = None,
    variance: float = 0.04,
    alpha: float = 0.01,
    power: float = 0.90,
) -> Dict[str, Any]:
    """Estimate expected sample count N* to clear the hedged-capital e-process / Fishtest gate."""
    if delta_mean is None:
        if elo_delta is not None:
            delta_mean = abs(elo_to_score(float(elo_delta)) - 0.5)
        else:
            delta_mean = 0.05
    delta = abs(float(delta_mean))
    var = max(float(variance), 1e-6)
    a = min(max(float(alpha), 1e-6), 0.5)
    pwr = min(max(float(power), 0.5), 0.999)
    beta = 1.0 - pwr

    if delta < 1e-6:
        return {
            "delta_mean": delta,
            "variance": var,
            "alpha": a,
            "power": pwr,
            "expected_samples_n_star": None,
            "feasible": False,
            "note": "Effect size delta_mean is near zero; gate cannot reject null in finite samples.",
        }

    # Wald SPRT / sub-Gaussian e-process expected stopping time:
    # KL(P1 || P0) ~= delta^2 / (2 * var)
    # E[N*] ~= log((1 - beta) / alpha) / KL_per_sample, with 1.25x finite-sample martingale overhead
    kl_per_sample = (delta * delta) / (2.0 * var)
    log_thresh = math.log((1.0 - beta) / a)
    n_sprt = log_thresh / max(kl_per_sample, 1e-12)
    n_eproc = int(math.ceil(1.25 * n_sprt))
    n_fixed = int(math.ceil(2.0 * var * ((1.96 + 1.28) ** 2) / (delta * delta)))

    return {
        "delta_mean": round(delta, 6),
        "variance": round(var, 6),
        "alpha": a,
        "power": pwr,
        "kl_nats_per_sample": round(kl_per_sample, 6),
        "expected_samples_n_star": max(1, n_eproc),
        "fixed_horizon_reference_n": max(1, n_fixed),
        "feasible": True,
    }


def predict_perf(
    probes: Sequence[Mapping[str, Any]],
    target_ns: Sequence[float],
    *,
    alpha: float = 0.1,
    delta_mean: Optional[float] = None,
    elo_delta: Optional[float] = None,
    variance: float = 0.04,
    gate_alpha: float = 0.01,
    calibrator: Optional[WorldModelCalibrator] = None,
) -> Dict[str, Any]:
    """Fit conformal scaling models from small-N probes and forecast runtime, RSS, OALR, and N*."""
    if len(probes) < 2:
        return {
            "ok": False,
            "error": "insufficient_probes",
            "message": "At least 2 probe points with 'n' and 'runtime_ms' are required.",
        }

    xs: List[float] = []
    runtimes: List[float] = []
    rss_vals: List[float] = []
    oalr_vals: List[float] = []
    for p in probes:
        if "n" not in p or "runtime_ms" not in p:
            return {
                "ok": False,
                "error": "invalid_probe",
                "message": "Each probe must contain 'n' and 'runtime_ms'.",
            }
        xs.append(float(p["n"]))
        runtimes.append(float(p["runtime_ms"]))
        if "rss_mb" in p and p["rss_mb"] is not None:
            rss_vals.append(float(p["rss_mb"]))
        if "oalr_kb" in p and p["oalr_kb"] is not None:
            oalr_vals.append(float(p["oalr_kb"]))

    scale_mult = calibrator.current_uncertainty_scale() if calibrator is not None else 1.0

    def _fit_and_forecast(ys: Sequence[float]) -> Dict[str, Any]:
        model_kind, fn, params = _fit_power_law(xs[: len(ys)], ys)
        # Relative residuals for scale-invariant split conformal bands
        rel_res: List[float] = []
        for x, y in zip(xs[: len(ys)], ys):
            yhat = fn(x)
            rel_res.append(abs(y - yhat) / max(abs(yhat), 1e-6))
        q_rel = max(_conformal_quantile(rel_res, alpha), 0.05) * scale_mult
        forecasts = []
        for tn in target_ns:
            pt = fn(float(tn))
            half = max(pt * q_rel, 1e-6)
            forecasts.append({
                "n": float(tn),
                "predicted": round(pt, 4),
                "conformal_lo": round(max(0.0, pt - half), 4),
                "conformal_hi": round(pt + half, 4),
            })
        return {
            "model": model_kind,
            "params": {k: round(v, 6) for k, v in params.items()},
            "conformal_rel_halfwidth": round(q_rel, 4),
            "forecasts": forecasts,
        }

    runtime_model = _fit_and_forecast(runtimes)
    rss_model = _fit_and_forecast(rss_vals) if len(rss_vals) == len(xs) else None
    oalr_model = _fit_and_forecast(oalr_vals) if len(oalr_vals) == len(xs) else None
    eproc_plan = estimate_e_process_samples(
        delta_mean=delta_mean,
        elo_delta=elo_delta,
        variance=variance,
        alpha=gate_alpha,
    )

    prediction_id: Optional[str] = None
    if calibrator is not None and runtime_model["forecasts"]:
        first_f = runtime_model["forecasts"][0]
        prediction_id = calibrator.log_prediction(
            predictor="predict_perf",
            predicted_point=first_f["predicted"],
            predicted_lo=first_f["conformal_lo"],
            predicted_hi=first_f["conformal_hi"],
            alpha=alpha,
            metadata={"target_n": first_f["n"], "exponent_b": runtime_model["params"].get("b")},
        )

    return {
        "ok": True,
        "prediction_id": prediction_id,
        "alpha": alpha,
        "conformal_pid_scale": round(scale_mult, 4),
        "runtime_ms": runtime_model,
        "peak_rss_mb": rss_model,
        "oalr_watermark_kb": oalr_model,
        "e_process_sample_forecast": eproc_plan,
    }


# ---------------------------------------------------------------------------
# 4. Differentiable Sensitivity & Gradient Advisor (predict_sensitivity)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Dual:
    """Forward-mode dual number (val + deriv * eps, eps^2 = 0) for exact derivatives."""

    val: float
    deriv: float = 0.0

    def __add__(self, other: Union["Dual", float, int]) -> "Dual":
        o = other if isinstance(other, Dual) else Dual(float(other), 0.0)
        return Dual(self.val + o.val, self.deriv + o.deriv)

    def __radd__(self, other: Union[float, int]) -> "Dual":
        return self.__add__(other)

    def __sub__(self, other: Union["Dual", float, int]) -> "Dual":
        o = other if isinstance(other, Dual) else Dual(float(other), 0.0)
        return Dual(self.val - o.val, self.deriv - o.deriv)

    def __rsub__(self, other: Union[float, int]) -> "Dual":
        o = Dual(float(other), 0.0)
        return o - self

    def __mul__(self, other: Union["Dual", float, int]) -> "Dual":
        o = other if isinstance(other, Dual) else Dual(float(other), 0.0)
        return Dual(self.val * o.val, self.deriv * o.val + self.val * o.deriv)

    def __rmul__(self, other: Union[float, int]) -> "Dual":
        return self.__mul__(other)

    def __truediv__(self, other: Union["Dual", float, int]) -> "Dual":
        o = other if isinstance(other, Dual) else Dual(float(other), 0.0)
        return Dual(self.val / o.val, (self.deriv * o.val - self.val * o.deriv) / (o.val * o.val))

    def __rtruediv__(self, other: Union[float, int]) -> "Dual":
        return Dual(float(other), 0.0) / self

    def __pow__(self, p: float) -> "Dual":
        pf = float(p)
        return Dual(self.val ** pf, pf * (self.val ** (pf - 1.0)) * self.deriv)

    def log(self) -> "Dual":
        return Dual(math.log(self.val), self.deriv / self.val)

    def exp(self) -> "Dual":
        ev = math.exp(self.val)
        return Dual(ev, ev * self.deriv)


def _default_compiler_cost_surface(
    params: Mapping[str, Dual],
    weights: Mapping[str, float],
) -> Dual:
    """Differentiable analytical compiler schedule & precision cost surface.

    Models trade-offs across:
      - `tile_size`: cache miss penalty (1/tile) + shared-memory/register pressure (tile^1.5)
      - `unroll_factor`: loop-overhead reduction (1/unroll) + icache/code-size pressure (unroll^1.4)
      - `precision_bits`: ULP error penalty (2^(-0.25*bits)) + compute bandwidth cost (bits/32)
      - `region_depth`: arena churn (1/depth) + peak retention watermark (depth^1.2)
    """
    w_lat = float(weights.get("latency", 1.0))
    w_mem = float(weights.get("memory", 0.4))
    w_ulp = float(weights.get("ulp_error", 0.8))

    total = Dual(0.0, 0.0)
    if "tile_size" in params:
        t = params["tile_size"]
        # Minimum around tile_size ~= 32..64
        total = total + w_lat * (48.0 / t) + w_mem * (0.008 * (t ** 1.5))
    if "unroll_factor" in params:
        u = params["unroll_factor"]
        # Minimum around unroll_factor ~= 4..8
        total = total + w_lat * (6.0 / u) + w_mem * (0.18 * (u ** 1.4))
    if "precision_bits" in params:
        b = params["precision_bits"]
        # Trade-off between ULP error (decays with bits) and bandwidth cost (grows with bits)
        total = total + w_ulp * ((Dual(64.0) / b) ** 2.0) + w_lat * (0.03 * b)
    if "region_depth" in params:
        d = params["region_depth"]
        total = total + w_lat * (3.0 / d) + w_mem * (0.25 * (d ** 1.2))

    # Any extra user-supplied quadratic parameters centered near target 1.0
    known = {"tile_size", "unroll_factor", "precision_bits", "region_depth"}
    for k, v in params.items():
        if k not in known:
            total = total + (v - 1.0) * (v - 1.0)

    return total


def predict_sensitivity(
    params: Mapping[str, float],
    *,
    bounds: Optional[Mapping[str, Tuple[float, float]]] = None,
    weights: Optional[Mapping[str, float]] = None,
    trust_radius: float = 0.25,
    custom_objective: Optional[Callable[[Mapping[str, Dual]], Dual]] = None,
) -> Dict[str, Any]:
    """Compute exact dual-number gradient, Hessian diagonal, and trust-region step."""
    if not params:
        return {
            "ok": False,
            "error": "empty_params",
            "message": "At least one numeric parameter must be provided.",
        }

    w = dict(weights or {"latency": 1.0, "memory": 0.4, "ulp_error": 0.8})
    obj_fn = custom_objective or (lambda p: _default_compiler_cost_surface(p, w))

    clean_params = {str(k): max(float(v), 1e-4) for k, v in params.items()}
    base_dual = {k: Dual(v, 0.0) for k, v in clean_params.items()}
    base_cost = obj_fn(base_dual).val

    gradients: Dict[str, float] = {}
    hessian_diag: Dict[str, float] = {}
    step_delta: Dict[str, float] = {}
    recommended: Dict[str, float] = {}

    for k, x0 in clean_params.items():
        # 1. Exact first derivative via forward-mode Dual number
        seeded = {kk: Dual(vv, 1.0 if kk == k else 0.0) for kk, vv in clean_params.items()}
        g = obj_fn(seeded).deriv
        gradients[k] = round(g, 6)

        # 2. Second derivative (Hessian diagonal) via central difference on exact dual gradient
        h = max(abs(x0) * 1e-4, 1e-5)
        p_plus = {kk: Dual(vv + h if kk == k else vv, 1.0 if kk == k else 0.0) for kk, vv in clean_params.items()}
        p_minus = {kk: Dual(max(vv - h, 1e-6) if kk == k else vv, 1.0 if kk == k else 0.0) for kk, vv in clean_params.items()}
        actual_span = (x0 + h) - max(x0 - h, 1e-6)
        h_ii = (obj_fn(p_plus).deriv - obj_fn(p_minus).deriv) / max(actual_span, 1e-12)
        hessian_diag[k] = round(h_ii, 6)

        # 3. Damped Newton / steepest-descent step clipped to trust region
        if h_ii > 1e-6:
            raw_step = -g / h_ii
        else:
            raw_step = -math.copysign(abs(x0) * trust_radius, g) if abs(g) > 1e-12 else 0.0

        max_step = max(abs(x0) * float(trust_radius), 1e-3)
        clamped_step = max(-max_step, min(max_step, raw_step))
        new_val = x0 + clamped_step
        if bounds and k in bounds:
            lo_b, hi_b = float(bounds[k][0]), float(bounds[k][1])
            new_val = max(lo_b, min(hi_b, new_val))
            clamped_step = new_val - x0
        elif new_val <= 1e-4:
            new_val = max(1e-4, x0 * 0.5)
            clamped_step = new_val - x0

        step_delta[k] = round(clamped_step, 6)
        recommended[k] = round(new_val, 6)

    new_cost = obj_fn({k: Dual(v, 0.0) for k, v in recommended.items()}).val
    grad_norm = math.sqrt(sum(g * g for g in gradients.values()))
    pos_curvs = [abs(h) for h in hessian_diag.values() if abs(h) > 1e-9]
    cond_number = (max(pos_curvs) / min(pos_curvs)) if len(pos_curvs) >= 2 else 1.0

    # Rank parameters by sensitivity magnitude |g_i * x_i| (elasticity)
    ranked = sorted(
        (
            {
                "param": k,
                "current": clean_params[k],
                "gradient": gradients[k],
                "hessian_diag": hessian_diag[k],
                "elasticity": round(abs(gradients[k] * clean_params[k]), 6),
                "recommended_delta": step_delta[k],
                "recommended_value": recommended[k],
            }
            for k in clean_params
        ),
        key=lambda item: item["elasticity"],
        reverse=True,
    )

    return {
        "ok": True,
        "current_cost": round(base_cost, 6),
        "predicted_next_cost": round(new_cost, 6),
        "predicted_cost_improvement": round(base_cost - new_cost, 6),
        "gradient_norm": round(grad_norm, 6),
        "curvature_condition_number": round(cond_number, 4),
        "trust_radius": float(trust_radius),
        "gradients": gradients,
        "hessian_diagonal": hessian_diag,
        "recommended_step": step_delta,
        "recommended_params": recommended,
        "sensitivity_ranking": ranked,
    }


# ---------------------------------------------------------------------------
# 5. Counterfactual Intervention Simulator (predict_counterfactual)
# ---------------------------------------------------------------------------

_INTERVENTION_PRIORS: Dict[str, Dict[str, Tuple[float, float]]] = {
    # metric: (mean_delta_pct, half_width_pct)
    "pass_substitution": {
        "runtime_delta_pct": (-8.5, 4.5),
        "memory_delta_pct": (-2.0, 3.0),
        "compile_time_delta_pct": (3.0, 2.5),
        "risk_delta": (0.08, 0.05),
    },
    "monolith_slice": {
        "runtime_delta_pct": (0.0, 1.0),
        "memory_delta_pct": (-1.5, 1.5),
        "compile_time_delta_pct": (-12.0, 5.0),
        "risk_delta": (-0.06, 0.04),
    },
    "backend_switch": {
        "runtime_delta_pct": (-22.0, 12.0),
        "memory_delta_pct": (6.0, 8.0),
        "compile_time_delta_pct": (15.0, 9.0),
        "risk_delta": (0.14, 0.08),
    },
    "precision_change": {
        "runtime_delta_pct": (-14.0, 6.0),
        "memory_delta_pct": (-18.0, 7.0),
        "compile_time_delta_pct": (1.0, 2.0),
        "risk_delta": (0.11, 0.06),
    },
    "schedule_change": {
        "runtime_delta_pct": (-11.0, 5.5),
        "memory_delta_pct": (4.0, 5.0),
        "compile_time_delta_pct": (2.0, 2.0),
        "risk_delta": (0.04, 0.03),
    },
}


def predict_counterfactual(
    intervention_kind: str,
    *,
    baseline_paths: Sequence[str] = (),
    intervention_paths: Sequence[str] = (),
    baseline_metrics: Optional[Mapping[str, float]] = None,
    historical_nogood_count: int = 0,
    repo_root: Optional[Path] = None,
    calibrator: Optional[WorldModelCalibrator] = None,
) -> Dict[str, Any]:
    """Compare baseline vs counterfactual intervention over the causal dependency graph."""
    kind = str(intervention_kind).strip().lower()
    if kind not in _INTERVENTION_PRIORS:
        return {
            "ok": False,
            "error": "invalid_intervention_kind",
            "message": f"Unsupported intervention_kind={intervention_kind!r}. Allowed: {sorted(_INTERVENTION_PRIORS)}",
        }

    base_imp = predict_impact(baseline_paths, repo_root=repo_root)
    int_imp = predict_impact(intervention_paths, repo_root=repo_root)

    scale = calibrator.current_uncertainty_scale() if calibrator is not None else 1.0
    priors = _INTERVENTION_PRIORS[kind]

    # Nogood history increases risk delta and widens uncertainty band
    nogood_penalty = min(0.25, 0.04 * max(0, int(historical_nogood_count)))
    blast_risk_delta = (
        int_imp["overall_ci_failure_probability"] - base_imp["overall_ci_failure_probability"]
    )

    deltas: Dict[str, Dict[str, float]] = {}
    for metric, (mean_d, half_w) in priors.items():
        adj_mean = mean_d
        if metric == "risk_delta":
            adj_mean = mean_d + 0.5 * blast_risk_delta + nogood_penalty
        adj_hw = half_w * scale * (1.0 + 0.15 * max(0, int(historical_nogood_count)))
        deltas[metric] = {
            "expected": round(adj_mean, 4),
            "conformal_lo": round(adj_mean - adj_hw, 4),
            "conformal_hi": round(adj_mean + adj_hw, 4),
        }

    # Project absolute metrics if baseline_metrics provided
    projected_metrics: Dict[str, Dict[str, float]] = {}
    if baseline_metrics:
        if "runtime_ms" in baseline_metrics:
            b = float(baseline_metrics["runtime_ms"])
            d = deltas["runtime_delta_pct"]
            projected_metrics["runtime_ms"] = {
                "baseline": b,
                "expected": round(b * (1.0 + d["expected"] / 100.0), 4),
                "conformal_lo": round(max(0.0, b * (1.0 + d["conformal_lo"] / 100.0)), 4),
                "conformal_hi": round(max(0.0, b * (1.0 + d["conformal_hi"] / 100.0)), 4),
            }
        if "memory_mb" in baseline_metrics:
            b = float(baseline_metrics["memory_mb"])
            d = deltas["memory_delta_pct"]
            projected_metrics["memory_mb"] = {
                "baseline": b,
                "expected": round(b * (1.0 + d["expected"] / 100.0), 4),
                "conformal_lo": round(max(0.0, b * (1.0 + d["conformal_lo"] / 100.0)), 4),
                "conformal_hi": round(max(0.0, b * (1.0 + d["conformal_hi"] / 100.0)), 4),
            }

    exp_risk = deltas["risk_delta"]["expected"]
    exp_rt = deltas["runtime_delta_pct"]["expected"]
    if exp_risk > 0.25 or len(int_imp["predicted_stale_artifacts"]) >= 3:
        recommendation = "reject_high_risk"
    elif exp_rt < -5.0 or (kind == "monolith_slice" and exp_risk <= 0.05):
        recommendation = "adopt_via_ratchet_gate"
    else:
        recommendation = "test_with_e_process"

    prediction_id: Optional[str] = None
    if calibrator is not None:
        rt_d = deltas["runtime_delta_pct"]
        prediction_id = calibrator.log_prediction(
            predictor="predict_counterfactual",
            predicted_point=rt_d["expected"],
            predicted_lo=rt_d["conformal_lo"],
            predicted_hi=rt_d["conformal_hi"],
            metadata={"intervention_kind": kind, "recommendation": recommendation},
        )

    return {
        "ok": True,
        "prediction_id": prediction_id,
        "intervention_kind": kind,
        "conformal_pid_scale": round(scale, 4),
        "causal_deltas": deltas,
        "projected_metrics": projected_metrics,
        "blast_radius_comparison": {
            "baseline_failure_prob": base_imp["overall_ci_failure_probability"],
            "intervention_failure_prob": int_imp["overall_ci_failure_probability"],
            "baseline_stale_count": len(base_imp["predicted_stale_artifacts"]),
            "intervention_stale_count": len(int_imp["predicted_stale_artifacts"]),
            "new_repair_steps": int_imp["preemptive_repair_checklist"],
        },
        "recommendation": recommendation,
    }


# ---------------------------------------------------------------------------
# 6. Active-Inference Next-Experiment Planner & Multi-Generation Forecaster
# ---------------------------------------------------------------------------


def predict_next_experiment(
    candidates: Sequence[Mapping[str, Any]],
    *,
    archive: Optional[CMAMAEArchive] = None,
    calibrator: Optional[WorldModelCalibrator] = None,
    weakness_scores: Optional[Mapping[str, float]] = None,
    nogood_subsystems: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Rank candidate experiments by Expected Information Gain (EIG) & Pareto gain per compute-minute."""
    if not candidates:
        return {
            "ok": False,
            "error": "empty_candidates",
            "message": "Provide at least one candidate experiment to rank.",
        }

    q_scale = calibrator.current_uncertainty_scale() if calibrator is not None else 1.0
    weak_map = {str(k): float(v) for k, v in (weakness_scores or {}).items()}
    nogood_set = set(str(s) for s in (nogood_subsystems or ()))

    ranked: List[Dict[str, Any]] = []
    for idx, cand in enumerate(candidates):
        cid = str(cand.get("id") or f"exp-{idx + 1}")
        subsystem = str(cand.get("subsystem") or "codegen")
        ir_bucket = str(cand.get("ir_size_bucket") or "medium")
        prec = str(cand.get("precision_mode") or "f64")
        backend = str(cand.get("target_backend") or "llvm")
        compute_min = max(float(cand.get("estimated_compute_min", 2.0)), 0.1)
        expected_gain = float(cand.get("expected_fitness_gain", 0.1))
        prior_unc = max(float(cand.get("uncertainty", 0.35)), 0.01)

        # 1. CMA-MAE archive novelty / coverage-gap bonus
        archive_gap = 1.0
        existing_fitness = None
        if archive is not None:
            niche = NicheKey(subsystem, ir_bucket, prec, backend)
            cell = archive.get_cell(niche)
            if cell is None or cell.elite is None:
                archive_gap = 1.5  # unexplored niche -> high EIG
            else:
                existing_fitness = cell.elite.fitness
                # Higher gap when candidate is expected to beat current elite
                archive_gap = 0.6 + max(0.0, expected_gain)

        # 2. Expected Information Gain (entropy reduction proxy: 0.5 * log2(1 + (sigma * q)^2 / noise))
        eff_unc = prior_unc * q_scale * archive_gap
        eig_bits = 0.5 * math.log2(1.0 + (eff_unc ** 2) / 0.04)

        # 3. ICC weakness + nogood priority multiplier
        weak_bonus = 1.0 + 0.5 * max(0.0, weak_map.get(subsystem, 0.0))
        nogood_bonus = 1.35 if subsystem in nogood_set else 1.0

        pareto_utility = (eig_bits + max(0.0, expected_gain) * 2.0) * weak_bonus * nogood_bonus
        utility_per_min = pareto_utility / compute_min

        ranked.append({
            "id": cid,
            "subsystem": subsystem,
            "niche": f"{subsystem}|{ir_bucket}|{prec}|{backend}",
            "estimated_compute_min": round(compute_min, 3),
            "eig_bits": round(eig_bits, 4),
            "archive_gap_factor": round(archive_gap, 4),
            "existing_elite_fitness": existing_fitness,
            "weakness_multiplier": round(weak_bonus * nogood_bonus, 4),
            "pareto_utility": round(pareto_utility, 4),
            "utility_per_compute_min": round(utility_per_min, 4),
            "description": str(cand.get("description") or ""),
        })

    ranked.sort(key=lambda r: r["utility_per_compute_min"], reverse=True)
    for rank_idx, item in enumerate(ranked, start=1):
        item["rank"] = rank_idx

    return {
        "ok": True,
        "conformal_pid_scale": round(q_scale, 4),
        "recommended_experiment": ranked[0],
        "ranked_candidates": ranked,
    }


def predict_trajectory(
    metric_history: Optional[Mapping[str, Sequence[float]]] = None,
    *,
    ledger_path: Optional[Union[str, Path]] = None,
    horizon: int = 5,
    thresholds: Optional[Mapping[str, float]] = None,
    alpha: float = 0.1,
) -> Dict[str, Any]:
    """Forecast multi-generation metric trajectories and generations-to-breach."""
    series: Dict[str, List[float]] = {}
    if metric_history:
        for k, vals in metric_history.items():
            series[str(k)] = [float(v) for v in vals]

    # Also extract numeric metrics from RatchetContinuityLedger e_process_state if provided
    ledger_entries_read = 0
    if ledger_path is not None:
        lp = Path(ledger_path)
        if lp.is_file():
            ledger = RatchetContinuityLedger(lp)
            entries = ledger.read_entries()
            ledger_entries_read = len(entries)
            for entry in entries:
                state = entry.e_process_state or {}
                for k, v in state.items():
                    if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
                        series.setdefault(str(k), []).append(float(v))

    if not series:
        return {
            "ok": True,
            "ledger_entries_read": ledger_entries_read,
            "horizon": int(horizon),
            "metrics": {},
            "alerts": [],
            "note": "No numeric metric history available yet.",
        }

    default_thresholds = {
        "compile_time_sec": 180.0,
        "wasm_size_kb": 4096.0,
        "held_out_risk": 0.10,
    }
    thresh_map = dict(default_thresholds)
    if thresholds:
        for k, v in thresholds.items():
            thresh_map[str(k)] = float(v)

    h = max(1, int(horizon))
    forecasts: Dict[str, Any] = {}
    alerts: List[Dict[str, Any]] = []

    for metric_name, vals in series.items():
        n = len(vals)
        if n == 0:
            continue
        xs = [float(i) for i in range(n)]
        if n == 1:
            slope = 0.0
            intercept = vals[0]
            q_err = max(abs(vals[0]) * 0.05, 1e-4)
        else:
            mx = sum(xs) / n
            my = sum(vals) / n
            sxx = sum((x - mx) ** 2 for x in xs)
            slope = (sum((x - mx) * (y - my) for x, y in zip(xs, vals)) / sxx) if sxx > 1e-12 else 0.0
            intercept = my - slope * mx
            res = [abs(y - (intercept + slope * x)) for x, y in zip(xs, vals)]
            q_err = max(_conformal_quantile(res, alpha), abs(my) * 0.02, 1e-4)

        steps: List[Dict[str, Any]] = []
        for g in range(1, h + 1):
            t_future = float(n - 1 + g)
            pt = intercept + slope * t_future
            band = q_err * math.sqrt(float(g))
            steps.append({
                "generation_offset": g,
                "predicted": round(pt, 6),
                "conformal_lo": round(pt - band, 6),
                "conformal_hi": round(pt + band, 6),
            })

        thresh = thresh_map.get(metric_name)
        gens_to_breach: Optional[float] = None
        breach_within_horizon = False
        if thresh is not None:
            current_val = vals[-1]
            if current_val >= thresh:
                gens_to_breach = 0.0
                breach_within_horizon = True
            elif slope > 1e-12:
                gens_to_breach = round((thresh - current_val) / slope, 2)
                breach_within_horizon = gens_to_breach <= float(h)

            if breach_within_horizon:
                alerts.append({
                    "metric": metric_name,
                    "current": round(current_val, 6),
                    "threshold": thresh,
                    "slope_per_generation": round(slope, 6),
                    "generations_to_breach": gens_to_breach,
                })

        forecasts[metric_name] = {
            "observations": n,
            "latest": round(vals[-1], 6),
            "slope_per_generation": round(slope, 6),
            "threshold": thresh,
            "generations_to_breach": gens_to_breach,
            "breach_within_horizon": breach_within_horizon,
            "forecast": steps,
        }

    return {
        "ok": True,
        "ledger_entries_read": ledger_entries_read,
        "horizon": h,
        "metrics": forecasts,
        "alerts": alerts,
    }
