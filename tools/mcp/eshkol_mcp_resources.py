#!/usr/bin/env python3
"""MCP Resources and Workflow Prompts for the Eshkol MCP Server (v3.0).

Provides 8 live MCP resources (`resources/list`, `resources/read`) and
6 structured workflow prompts (`prompts/list`, `prompts/get`) with zero
third-party dependencies.

Copyright (C) tsotchke
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from tools.ratchet import (
    CMAMAEArchive,
    RatchetContinuityLedger,
    WorldModelCalibrator,
    build_tcb_manifest,
    check_honesty_ledger,
    get_failure_feedback_weights,
    verify_tcb_manifest,
)


RESOURCE_DEFINITIONS: List[Dict[str, Any]] = [
    {
        "uri": "eshkol://status/toolchain",
        "name": "Eshkol Toolchain Status",
        "description": (
            "Live JSON snapshot of discovered Eshkol binaries, repository layout, "
            "stdlibs, and ICC/Tsotchke-chan/certcheck bridge availability."
        ),
        "mimeType": "application/json",
    },
    {
        "uri": "eshkol://ratchet/tcb-manifest",
        "name": "Ratchet TCB SHA-256 Manifest",
        "description": (
            "Live verification status of the ADR-0071 Trusted Computing Base "
            "SHA-256 manifest pinning oracle, verifier, and ratchet harness files."
        ),
        "mimeType": "application/json",
    },
    {
        "uri": "eshkol://ratchet/ledger",
        "name": "Ratchet Continuity Ledger",
        "description": (
            "Live head hash, entry count, and hash-chain verification status of "
            "the append-only Ratchet Continuity Ledger."
        ),
        "mimeType": "application/json",
    },
    {
        "uri": "eshkol://ratchet/qd-archive",
        "name": "CMA-MAE Quality-Diversity Archive",
        "description": (
            "Live summary of the CMA-MAE Quality-Diversity archive across "
            "compiler subsystems, IR size buckets, precision modes, and backends."
        ),
        "mimeType": "application/json",
    },
    {
        "uri": "eshkol://ratchet/world-model",
        "name": "Predictive World-Model Calibration",
        "description": (
            "Live Brier score, empirical coverage, pinball loss, and online "
            "Conformal PID uncertainty state of the predictive compiler world model."
        ),
        "mimeType": "application/json",
    },
    {
        "uri": "eshkol://noesis/honesty-ledger",
        "name": "Noesis Honesty Ledger & Meta-Optimizer Weights",
        "description": (
            "Live fail-closed Honesty Ledger status (TCB manifest, active holds, "
            "continuity ledger chain, Noesis bridge availability) plus aggregated "
            "compilation-failure meta-optimizer heuristic weight deltas."
        ),
        "mimeType": "application/json",
    },
    {
        "uri": "eshkol://docs/llms",
        "name": "Eshkol llms.txt Reference",
        "description": (
            "Live contents of site/static/llms.txt if present in the repository, "
            "or a structured fallback reference summary of Eshkol and eshkol-mcp."
        ),
        "mimeType": "text/markdown",
    },
    {
        "uri": "eshkol://docs/skill",
        "name": "Eshkol Agent Skill Guide",
        "description": (
            "Live contents of site/static/SKILL.md if present in the repository, "
            "or a structured fallback workflow guide for Eshkol MCP tooling."
        ),
        "mimeType": "text/markdown",
    },
]

_RESOURCE_BY_URI: Dict[str, Dict[str, Any]] = {r["uri"]: r for r in RESOURCE_DEFINITIONS}


PROMPT_DEFINITIONS: List[Dict[str, Any]] = [
    {
        "name": "ratchet-verify-patch",
        "description": (
            "Guide an agent through full Tier 0/1/2 ADR-0071 monotonic ratchet "
            "verification before admitting a compiler or runtime patch."
        ),
        "arguments": [
            {
                "name": "patch_summary",
                "description": "Short summary of the candidate patch under verification.",
                "required": False,
            },
            {
                "name": "changed_paths",
                "description": "Comma-separated list of modified repository paths.",
                "required": False,
            },
            {
                "name": "loc_delta",
                "description": "Net lines-of-code delta (negative for simplifications).",
                "required": False,
            },
        ],
    },
    {
        "name": "monolith-slice-plan",
        "description": (
            "Guide an agent through planning a safe monolith refactor slice using "
            "eshkol_refactor_slice, ICC impact analysis, and the asymmetric simplification gate."
        ),
        "arguments": [
            {
                "name": "target_file",
                "description": "Repository-relative path of the monolith file to slice.",
                "required": True,
            },
            {
                "name": "goal",
                "description": "Specific decomposition or simplification objective.",
                "required": False,
            },
        ],
    },
    {
        "name": "emi-hunt-miscompilation",
        "description": (
            "Guide an agent through pass-targeted miscompilation hunting: "
            "eshkol_frontier_propose -> eshkol_emi_fuzz -> eshkol_fuzz_shrink -> icc nogood-memory."
        ),
        "arguments": [
            {
                "name": "target_domain",
                "description": (
                    "Target frontier domain (ad_higher_order, oalr_closures, "
                    "r7rs_continuations, tensor_broadcast, sf64_numerics, vm_tail_calls)."
                ),
                "required": False,
            },
            {
                "name": "pass_file",
                "description": "Optional compiler pass file under lib/backend/ to inspect.",
                "required": False,
            },
            {
                "name": "export_dir",
                "description": "Optional directory to export minimal .esk regression fixtures.",
                "required": False,
            },
        ],
    },
    {
        "name": "r7rs-parity-sprint",
        "description": (
            "Guide an agent through implementing an R7RS procedure with full "
            "native JIT/AOT <-> bytecode VM parity and oracle verification."
        ),
        "arguments": [
            {
                "name": "procedure_name",
                "description": "Name of the R7RS procedure or syntax form to implement.",
                "required": True,
            },
            {
                "name": "library",
                "description": "Target R7RS library (e.g. (scheme base), (scheme cxr)).",
                "required": False,
            },
        ],
    },
    {
        "name": "predict-and-preempt-push",
        "description": (
            "Guide an agent through pre-push blast-radius prediction, abstract "
            "interpretation, and pre-emptive coupled-artifact repair so CI passes on the first try."
        ),
        "arguments": [
            {
                "name": "changed_paths",
                "description": "Comma-separated list of modified repository paths.",
                "required": False,
            },
            {
                "name": "esk_source",
                "description": "Optional .esk snippet or file path to pre-flight with abstract interpretation.",
                "required": False,
            },
        ],
    },
    {
        "name": "compile-intent-with-noesis",
        "description": (
            "Compile a typed intent through the v3.0 Cognitive-Compiler Front Door: "
            "Honesty Ledger -> QTT effect/linearity check -> compile-time abstract "
            "interpretation -> Merkle IR memoization -> non-authoritative Noesis "
            "arbitration -> Invariant I-8 Proof-DAG envelope."
        ),
        "arguments": [
            {
                "name": "goal",
                "description": "Concise statement of the intent goal to compile.",
                "required": False,
            },
            {
                "name": "domain",
                "description": "Intent domain (eval|compile|refactor|proof|fuzz|predict|ratchet).",
                "required": False,
            },
            {
                "name": "effect_caps",
                "description": "Comma-separated effect capabilities (read_only, sandbox_exec, mesh_exec, ratchet_admit).",
                "required": False,
            },
        ],
    },
]

_PROMPT_BY_NAME: Dict[str, Dict[str, Any]] = {p["name"]: p for p in PROMPT_DEFINITIONS}


def list_resources() -> List[Dict[str, Any]]:
    """Return MCP resources/list entries."""
    return [dict(item) for item in RESOURCE_DEFINITIONS]


def list_prompts() -> List[Dict[str, Any]]:
    """Return MCP prompts/list entries."""
    return [dict(item) for item in PROMPT_DEFINITIONS]


def _fallback_llms_doc(server: Any) -> str:
    tools = server.tool_definitions()
    tool_names = ", ".join(t["name"] for t in tools)
    return (
        "# Eshkol Language & Toolchain Reference (Fallback Summary)\n\n"
        f"- Repository root: `{server.repo_root}`\n"
        f"- MCP Server: `{server.server_name}` v`{server.server_version}`\n"
        f"- Surface: {len(tools)} tools | {len(RESOURCE_DEFINITIONS)} resources | "
        f"{len(PROMPT_DEFINITIONS)} prompts\n\n"
        "## Core Subsystems\n"
        "- Native LLVM JIT/AOT compiler (`eshkol-run`) with OALR arena memory management\n"
        "- Bytecode virtual machine (`eshkol-vm-standalone`) and WebAssembly targets\n"
        "- Higher-order automatic differentiation (forward dual numbers + reverse tape)\n"
        "- ULG 2.0 GPU kernel emitter (`eshkol-gpu-emit`: WGSL, Metal, CUDA, Vulkan, SPIR-V, C99)\n"
        "- Formal verification & proof certificates (`tools/certcheck`, `proofs/lean/`, SAT/SymPy/Rosette)\n"
        "- ADR-0071 monotonic ratchet engine (`tools/ratchet/`)\n\n"
        f"## Registered MCP Tools ({len(tools)})\n"
        f"{tool_names}\n\n"
        f"## Live MCP Resources ({len(RESOURCE_DEFINITIONS)})\n"
        + "\n".join(f"- `{r['uri']}` — {r['name']}" for r in RESOURCE_DEFINITIONS)
        + "\n"
    )


def _fallback_skill_doc(server: Any) -> str:
    return (
        "# Eshkol MCP Agent Skill Guide (Fallback Summary)\n\n"
        "Use `eshkol-mcp` tools directly instead of ad-hoc shell wrappers:\n\n"
        "1. **Evaluate & Verify Parity**: `eshkol_eval`, `eshkol_compile`, `eshkol_vm_parity`, "
        "`eshkol_repl_session`\n"
        "2. **Differentiation & GPU**: `eshkol_ad_gradcheck`, `eshkol_gpu_emit`, "
        "`eshkol_render_visual`, `eshkol_ir_inspect`, `eshkol_benchmark`\n"
        "3. **Oracles & Formal Gates**: `eshkol_proof_check`, `eshkol_oracle_suite`, "
        "`eshkol_ratchet_gate`, `eshkol_ratchet_ledger`, `eshkol_qd_archive`\n"
        "4. **Fuzzing & Frontier Synthesis**: `eshkol_frontier_propose`, `eshkol_emi_fuzz`, "
        "`eshkol_fuzz_shrink` (with `record_nogood=true` and `export_regression_dir`)\n"
        "5. **Coordination & Mesh**: `eshkol_icc_bridge`, `eshkol_tsotchke_sync`, "
        "`eshkol_refactor_slice`, `eshkol_mesh_exec`, `eshkol_stdlib_search`, `eshkol_toolchain_info`\n\n"
        "## Structured Workflow Prompts\n"
        + "\n".join(f"- `{p['name']}` — {p['description']}" for p in PROMPT_DEFINITIONS)
        + "\n"
    )


def read_resource(server: Any, uri: str) -> Optional[Dict[str, Any]]:
    """Read one live MCP resource by URI. Returns None if URI is unknown."""
    meta = _RESOURCE_BY_URI.get(uri)
    if meta is None:
        return None
    mime_type = meta["mimeType"]

    if uri == "eshkol://status/toolchain":
        info = server.tool_eshkol_toolchain_info({})
        info["server_capabilities"] = {
            "tools": len(server.tool_definitions()),
            "resources": len(RESOURCE_DEFINITIONS),
            "prompts": len(PROMPT_DEFINITIONS),
        }
        return {
            "uri": uri,
            "mimeType": mime_type,
            "text": json.dumps(info, indent=2, sort_keys=True),
        }

    if uri == "eshkol://ratchet/tcb-manifest":
        pinned_path = server.repo_root / ".icc" / "ratchet" / "tcb_manifest.json"
        if pinned_path.is_file():
            res = verify_tcb_manifest(server.repo_root, pinned_path)
            source_mode = "pinned_file"
            manifest_path = str(pinned_path)
        else:
            live_manifest = build_tcb_manifest(server.repo_root)
            res = verify_tcb_manifest(server.repo_root, live_manifest)
            source_mode = "live_computed"
            manifest_path = None
        payload = {
            "ok": bool(res.get("ok", False)),
            "source": source_mode,
            "manifest_path": manifest_path,
            "tcb": res,
        }
        return {
            "uri": uri,
            "mimeType": mime_type,
            "text": json.dumps(payload, indent=2, sort_keys=True),
        }

    if uri == "eshkol://ratchet/ledger":
        ledger_path = server.repo_root / ".icc" / "ratchet" / "continuity_ledger.jsonl"
        ledger = RatchetContinuityLedger(ledger_path)
        next_seq, head_hash = ledger.chain_head()
        verify_res = ledger.verify_chain()
        payload = {
            "ok": bool(verify_res.get("ok", False)),
            "ledger_path": str(ledger_path),
            "exists": ledger_path.is_file(),
            "length": next_seq,
            "chain_head": head_hash,
            "verification": verify_res,
        }
        return {
            "uri": uri,
            "mimeType": mime_type,
            "text": json.dumps(payload, indent=2, sort_keys=True),
        }

    if uri == "eshkol://ratchet/qd-archive":
        archive_path = server.repo_root / ".icc" / "ratchet" / "cma_mae_archive.json"
        if archive_path.is_file():
            archive = CMAMAEArchive.load(archive_path)
            exists = True
        else:
            archive = CMAMAEArchive()
            exists = False
        best = archive.best_elite()
        payload = {
            "ok": True,
            "archive_path": str(archive_path),
            "exists": exists,
            **archive.summary(),
            "best_elite": best.to_dict() if best is not None else None,
        }
        return {
            "uri": uri,
            "mimeType": mime_type,
            "text": json.dumps(payload, indent=2, sort_keys=True),
        }

    if uri == "eshkol://ratchet/world-model":
        wm_path = server.repo_root / ".icc" / "ratchet" / "world_model_predictions.jsonl"
        calibrator = WorldModelCalibrator(wm_path)
        payload = calibrator.calibration_summary()
        return {
            "uri": uri,
            "mimeType": mime_type,
            "text": json.dumps(payload, indent=2, sort_keys=True),
        }

    if uri == "eshkol://noesis/honesty-ledger":
        honesty = check_honesty_ledger(repo_root=server.repo_root)
        weights = get_failure_feedback_weights(repo_root=server.repo_root)
        payload = {
            "honesty_ledger": honesty,
            "meta_optimizer_weights": weights,
        }
        return {
            "uri": uri,
            "mimeType": mime_type,
            "text": json.dumps(payload, indent=2, sort_keys=True),
        }

    if uri == "eshkol://docs/llms":
        llms_path = server.repo_root / "site" / "static" / "llms.txt"
        if llms_path.is_file():
            text = llms_path.read_text(encoding="utf-8", errors="replace")
        else:
            text = _fallback_llms_doc(server)
        return {
            "uri": uri,
            "mimeType": mime_type,
            "text": text,
        }

    if uri == "eshkol://docs/skill":
        skill_path = server.repo_root / "site" / "static" / "SKILL.md"
        if skill_path.is_file():
            text = skill_path.read_text(encoding="utf-8", errors="replace")
        else:
            text = _fallback_skill_doc(server)
        return {
            "uri": uri,
            "mimeType": mime_type,
            "text": text,
        }

    return None


def get_prompt(name: str, arguments: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    """Render one structured MCP workflow prompt. Returns None if name is unknown."""
    meta = _PROMPT_BY_NAME.get(name)
    if meta is None:
        return None
    args = arguments if isinstance(arguments, dict) else {}

    if name == "ratchet-verify-patch":
        patch_summary = str(args.get("patch_summary") or "<describe candidate patch>")
        changed_paths = str(args.get("changed_paths") or "<comma-separated changed paths>")
        loc_delta = str(args.get("loc_delta") if args.get("loc_delta") is not None else "0")
        text = (
            "Execute full ADR-0071 Tier 0 / Tier 1 / Tier 2 monotonic ratchet verification.\n\n"
            f"Candidate patch: {patch_summary}\n"
            f"Changed paths: {changed_paths}\n"
            f"Net LOC delta: {loc_delta}\n\n"
            "Step-by-step protocol:\n"
            "1. **Tier 0 (TCB Integrity & Hold Veto)**:\n"
            "   - Read `eshkol://ratchet/tcb-manifest` and `eshkol://ratchet/ledger`.\n"
            "   - Run `eshkol_ratchet_gate` with `mode='tcb_check'` and `mode='canaries'`.\n"
            "   - Run `eshkol_tsotchke_sync` with `action='active_holds'` to confirm zero active holds.\n"
            "2. **Tier 1 (Deterministic & Multi-Oracle Verification)**:\n"
            "   - Run `eshkol_icc_bridge` with `action='selective_test_route'` on the changed paths.\n"
            "   - Run `eshkol_oracle_suite` on relevant oracles (`certcheck`, `sat`, `sympy`, `rosette`, `lean`).\n"
            "   - Run `eshkol_vm_parity` and `eshkol_ad_gradcheck` on affected language/AD surfaces.\n"
            "3. **Tier 2 (Statistical Gate & Ledger Continuity)**:\n"
            "   - Run `eshkol_ratchet_gate` with `mode='full'`, passing `observations` (and `loc_delta` / `pentanomial` when available) to enforce the asymmetric simplification gate and e-process/GSPRT criteria.\n"
            "   - If admitted, record the elite in `eshkol_qd_archive` (`action='add'`) and append the receipt chain entry via `eshkol_ratchet_ledger` (`action='append'`).\n"
            "   - If rejected, halt immediately and report the exact blocking tier and error code."
        )
        return {
            "description": meta["description"],
            "messages": [{"role": "user", "content": {"type": "text", "text": text}}],
        }

    if name == "monolith-slice-plan":
        target_file = str(args.get("target_file") or "lib/backend/llvm_codegen.cpp")
        goal = str(args.get("goal") or "Extract a cohesive helper slice with zero ABI or behavioral regressions")
        text = (
            "Plan and verify a safe monolith decomposition slice.\n\n"
            f"Target file: `{target_file}`\n"
            f"Objective: {goal}\n\n"
            "Step-by-step protocol:\n"
            "1. **Structural & ABI Analysis**:\n"
            f"   - Call `eshkol_refactor_slice` with `path='{target_file}'` to obtain line counts, "
            "function boundaries, ICC impact/dependency routing, and ABI surface baseline.\n"
            "   - Call `eshkol_icc_bridge` with `action='invariants'` and `action='nogood_memory'` "
            "to inspect existing architectural invariants and prior causal nogoods.\n"
            "2. **Slice Design**:\n"
            "   - Identify a self-contained boundary with minimal cross-unit state coupling.\n"
            "   - Preserve all public C/C++ linkage symbols and header contracts verbatim.\n"
            "   - Verify net LOC/complexity reduction before editing.\n"
            "3. **Asymmetric Simplification Gate**:\n"
            "   - Run `eshkol_ratchet_gate` with `mode='asymmetric'` and negative `loc_delta` / "
            "`complexity_delta` to verify non-inferiority within tolerance.\n"
            "   - Confirm zero parity regressions via `eshkol_vm_parity` and `eshkol_oracle_suite`."
        )
        return {
            "description": meta["description"],
            "messages": [{"role": "user", "content": {"type": "text", "text": text}}],
        }

    if name == "emi-hunt-miscompilation":
        target_domain = str(args.get("target_domain") or "ad_higher_order")
        pass_file = str(args.get("pass_file") or "")
        export_dir = str(args.get("export_dir") or "tests/regressions/emi")
        pass_clause = f"Pass file to inspect: `{pass_file}`\n" if pass_file else ""
        text = (
            "Run a closed-loop miscompilation hunt across Eshkol compiler passes and engines.\n\n"
            f"Target domain: `{target_domain}`\n"
            f"{pass_clause}"
            f"Regression export directory: `{export_dir}`\n\n"
            "Step-by-step protocol:\n"
            "1. **Frontier Synthesis**:\n"
            f"   - Call `eshkol_frontier_propose` with `domain='{target_domain}'`"
            + (f", `pass_file='{pass_file}'`" if pass_file else "")
            + ", `run_emi=true`, and `verify='vm_parity'` to generate pass-targeted stress programs.\n"
            "2. **Metamorphic & EMI Differential Fuzzing**:\n"
            "   - For promising seeds, call `eshkol_emi_fuzz` with strategies `orion`, `athena`, "
            "and `hermes` (plus metamorphic AD/symplectic oracles when applicable).\n"
            "3. **Delta-Debugging Minimization & Closed-Loop Recording**:\n"
            "   - On any divergence (native vs VM, or AOT -O0 vs -O2), call `eshkol_fuzz_shrink` "
            f"with `record_nogood=true` and `export_regression_dir='{export_dir}'`.\n"
            "4. **Causal Nogood Verification**:\n"
            "   - Inspect the returned `nogood_receipt` and `regression_export` `.esk` + `.receipt.json`.\n"
            "   - Query `eshkol_icc_bridge` with `action='nogood_memory'` to verify the failure "
            "signature is tracked before writing the compiler fix."
        )
        return {
            "description": meta["description"],
            "messages": [{"role": "user", "content": {"type": "text", "text": text}}],
        }

    if name == "r7rs-parity-sprint":
        procedure_name = str(args.get("procedure_name") or "<procedure-name>")
        library = str(args.get("library") or "(scheme base)")
        text = (
            "Implement an R7RS procedure with strict native JIT/AOT <-> bytecode VM parity.\n\n"
            f"Procedure: `{procedure_name}`\n"
            f"Library: `{library}`\n\n"
            "Step-by-step protocol:\n"
            "1. **Discovery**:\n"
            f"   - Call `eshkol_stdlib_search` for `{procedure_name}` to check existing definitions, "
            "exports, and related procedures across `lib/core/`.\n"
            "   - Call `eshkol_icc_bridge` with `action='selective_test_route'` on candidate implementation files.\n"
            "2. **Implementation**:\n"
            "   - Implement exact R7RS semantics in both the native compiler/runtime path and the "
            "bytecode VM (`lib/backend/eshkol_vm.c` or shared `lib/core/` stdlib module).\n"
            "   - Enforce exact/inexact numeric tower rules and proper error reporting on invalid arity/types.\n"
            "3. **Parity & Edge-Case Verification**:\n"
            "   - Run `eshkol_vm_parity` across normal cases, boundary values, empty/nested inputs, "
            "and tail-call contexts.\n"
            "   - Run `eshkol_proof_check` (`mode='types_strict'`) and `eshkol_ir_inspect` to verify "
            "clean lowering and zero unintended fallback stubs.\n"
            "   - Run `eshkol_benchmark` to confirm no performance regression across engines."
        )
        return {
            "description": meta["description"],
            "messages": [{"role": "user", "content": {"type": "text", "text": text}}],
        }

    if name == "predict-and-preempt-push":
        changed_paths = str(args.get("changed_paths") or "<comma-separated modified paths>")
        esk_source = str(args.get("esk_source") or "")
        esk_clause = f"Target `.esk` pre-flight snippet/path: `{esk_source}`\n" if esk_source else ""
        text = (
            "Predict CI blast radius, stale coupled artifacts, and numerical hazards BEFORE pushing.\n\n"
            f"Changed paths: {changed_paths}\n"
            f"{esk_clause}\n"
            "Step-by-step protocol:\n"
            "1. **Coupled-Artifact & Blast-Radius Prediction**:\n"
            "   - Call `eshkol_predict_impact` with `changed_paths` (and `query_icc=true` when ICC is available).\n"
            "   - Inspect `predicted_stale_artifacts`, `gate_failure_probabilities`, and `preemptive_repair_checklist`.\n"
            "2. **Fast Pre-Execution Abstract Interpretation**:\n"
            "   - For any new or modified `.esk` expressions, call `eshkol_predict_abstract` to check "
            "interval bounds, catastrophic cancellation, ULP loss (`f32`/`sf64`/`f64`), division-by-zero/domain errors, "
            "recursion guards, reverse-AD tape growth, and OALR region escapes in milliseconds.\n"
            "3. **Pre-Emptive Repair & Verification**:\n"
            "   - Execute every `required` command from `preemptive_repair_checklist` (e.g., regenerating "
            "`vm_prelude_cache.h`, updating `wasm_core_import_keys.json`, or verifying `release_record.json`).\n"
            "   - Re-run `eshkol_predict_impact` after co-updating coupled artifacts to confirm `risk_tier` drops.\n"
            "4. **Close the Self-Calibration Loop**:\n"
            "   - After local/CI verification completes, call `eshkol_world_model` with `action='record_outcome'` "
            "and the returned `prediction_id` so the world model's Brier score and Conformal PID tracker self-calibrate."
        )
        return {
            "description": meta["description"],
            "messages": [{"role": "user", "content": {"type": "text", "text": text}}],
        }

    if name == "compile-intent-with-noesis":
        goal = str(args.get("goal") or "<describe typed intent goal>")
        domain = str(args.get("domain") or "eval")
        effect_caps = str(args.get("effect_caps") or "sandbox_exec")
        text = (
            "Compile and verify a typed intent through the Eshkol MCP v3.0 Cognitive-Compiler Front Door.\n\n"
            f"Goal: {goal}\n"
            f"Domain: `{domain}`\n"
            f"Effect capabilities: `{effect_caps}`\n\n"
            "Step-by-step protocol:\n"
            "1. **Honesty Ledger Pre-Flight**:\n"
            "   - Read `eshkol://noesis/honesty-ledger` or call `eshkol_honesty_gate`.\n"
            "   - Confirm `honest=true` (intact TCB manifest, zero active holds, valid continuity chain).\n"
            "   - If `honest=false`, STOP immediately (`E_DIRTY_SUBSTRATE` / `E_HOLD_VETO`).\n"
            "2. **Typed Intent Compilation & Noesis Arbitration**:\n"
            "   - Call `eshkol_compile_intent` with `goal`, `domain`, QTT-graded `effect_caps`, `budget`, "
            "and optional `.esk` `code` / `touched_files` / `pre_conditions` / `post_conditions`.\n"
            "   - Inspect `ir_digest`, `merkle_cache_hit`, `strategy`, `noesis_arbitration` "
            "(verifying `may_execute=false`, `authoritative=false`), and `proof_dag_verified=true`.\n"
            "3. **Strategy Execution or Pivot**:\n"
            "   - Follow the selected strategy (`retrieve_merkle_cache`, `execute_sandbox`, `execute_native`, "
            "`decompose_obligation`, `ask_clarification`, or `halt_dirty_substrate`).\n"
            "   - On any compile-time rejection, inspect `failure_feedback` and the updated "
            "`meta_optimizer_weights` before refining the intent."
        )
        return {
            "description": meta["description"],
            "messages": [{"role": "user", "content": {"type": "text", "text": text}}],
        }

    return None
