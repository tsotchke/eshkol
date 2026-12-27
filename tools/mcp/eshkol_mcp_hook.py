#!/usr/bin/env python3
"""Lightweight SessionStart / PreInvocation hook for the Eshkol MCP server.

Emits a concise advisory status line advertising all 34 live Eshkol MCP tools
(`eshkol_eval`, `eshkol_compile`, `eshkol_vm_parity`, `eshkol_gpu_emit`,
`eshkol_stdlib_search`, `eshkol_toolchain_info`, `eshkol_repl_session`,
`eshkol_ad_gradcheck`, `eshkol_proof_check`, `eshkol_render_visual`,
`eshkol_ir_inspect`, `eshkol_benchmark`, `eshkol_icc_bridge`,
`eshkol_tsotchke_sync`, `eshkol_fuzz_shrink`, `eshkol_refactor_slice`,
`eshkol_ratchet_gate`, `eshkol_emi_fuzz`, `eshkol_qd_archive`,
`eshkol_ratchet_ledger`, `eshkol_oracle_suite`, `eshkol_mesh_exec`,
`eshkol_frontier_propose`, `eshkol_predict_impact`, `eshkol_predict_abstract`,
`eshkol_predict_perf`, `eshkol_predict_sensitivity`, `eshkol_predict_counterfactual`,
`eshkol_predict_next_experiment`, `eshkol_world_model`, `eshkol_compile_intent`,
`eshkol_noesis_arbitrate`, `eshkol_honesty_gate`, `eshkol_noesis_certify`), 8 live MCP resources,
and 6 workflow prompts along with detected local binaries and ICC /
Tsotchke-chan / certcheck / Noesis bridge availability. Always exits 0 so it
never blocks an agent turn.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, Optional

_ESHKOL_TOOLS_ROOT = Path(__file__).resolve().parents[2]
if str(_ESHKOL_TOOLS_ROOT) not in sys.path:
    sys.path.insert(0, str(_ESHKOL_TOOLS_ROOT))

from tools.mcp.eshkol_mcp_discovery import (  # noqa: E402
    DEFAULT_ICC_BIN_PATH as DEFAULT_ICC_BIN,
    ToolchainDiscovery,
    default_repo_root as _find_repo_root,
)


def build_banner(
    repo_root: Path,
    *,
    env: Optional[Dict[str, str]] = None,
    probe: bool = True,
    probe_timeout_sec: float = 1.5,
) -> str:
    discovery = ToolchainDiscovery(repo_root=repo_root, env=env)
    tc = discovery.describe_toolchain()
    exes = tc["executables"]
    stdlib = tc["stdlib"]
    sdk = tc["sdk"]
    mixed_build = bool(tc["mixed_build"])
    mixed_details = tc["mixed_build_details"]

    present = [k for k, meta in exes.items() if meta.get("path")]
    missing = [k for k, meta in exes.items() if not meta.get("path")]

    if probe:
        readiness = discovery.probe_readiness(timeout_sec=probe_timeout_sec, toolchain=tc)
        probe_status = readiness["status"]
        probes = readiness["probes"]
        tested_parts = []
        for backend_name in ("native", "vm"):
            p = probes[backend_name]
            if not p["discovered"]:
                tested_parts.append(f"{backend_name}=missing")
            elif p["ok"]:
                tested_parts.append(f"{backend_name}=ok")
            else:
                tested_parts.append(f"{backend_name}={p['diagnostic'] or 'failed'}")
        tested_str = ", ".join(tested_parts)
        if not present:
            status = "stdlib-only (no compiled binaries on PATH/ESHKOL_SDK_ROOT/ESHKOL_BIN_DIR)"
        else:
            status = f"{probe_status} (tested: {tested_str}; discovered: {', '.join(present)})"
            if readiness["reasons"]:
                status += "; issues: " + "; ".join(readiness["reasons"])
    else:
        if not present:
            status = "stdlib-only (no compiled binaries on PATH/ESHKOL_SDK_ROOT/ESHKOL_BIN_DIR)"
        else:
            status = f"unprobed (discovered: {', '.join(present)})"
            if missing:
                status += "; missing: " + ", ".join(missing)

    run_version = exes["eshkol-run"].get("version")
    paths_summary = " | ".join(
        f"{k}={meta['path']} [{meta['provenance']}"
        + (f", {meta['version_tag']}" if meta.get("version_tag") else "")
        + "]"
        for k, meta in exes.items()
        if meta.get("path")
    )
    version_line = (
        f"selected: {paths_summary}" + (f" | version={run_version}" if run_version else "")
        if paths_summary
        else "selected: none"
    )

    stdlib_summary = (
        f"stdlib={stdlib['path']} [{stdlib['provenance']}]"
        if stdlib.get("path")
        else f"stdlib=missing [{stdlib['provenance']}]"
    )
    sdk_parts = []
    if sdk.get("root"):
        sdk_parts.append(f"sdk_root={sdk['root']}")
    if sdk.get("revision"):
        sdk_parts.append(f"rev={sdk['revision']}")
    if sdk.get("manifest_sha256"):
        sdk_parts.append(f"manifest_sha256={sdk['manifest_sha256'][:12]}")
    sdk_summary = (" | " + " ".join(sdk_parts)) if sdk_parts else ""
    mixed_summary = (
        f"mixed_build=true ({'; '.join(mixed_details)})"
        if mixed_build
        else "mixed_build=false"
    )
    provenance_line = f"toolchain: {stdlib_summary}{sdk_summary} | {mixed_summary}"

    icc_bin, _ = discovery.find_icc()
    tsotchke_bin, _ = discovery.find_tsotchke()
    certcheck_ok = (repo_root / "tools" / "certcheck" / "eshkol_certcheck.py").is_file()
    noesis_bin, _ = discovery.find_noesis()
    bridges_line = (
        f"bridges: icc={'live' if icc_bin else 'absent'} | "
        f"tsotchke-chan={'live' if tsotchke_bin else 'absent'} | "
        f"certcheck={'live' if certcheck_ok else 'absent'} | "
        f"noesis={'live' if noesis_bin else 'missing'}"
    )

    return (
        f"[eshkol-mcp v3.1] {status} | 34 tools | 8 resources | 6 prompts\n"
        f"{version_line}\n"
        f"{provenance_line}\n"
        f"{bridges_line}\n"
        "tools (34): eshkol_eval | eshkol_compile | eshkol_vm_parity | eshkol_gpu_emit | "
        "eshkol_stdlib_search | eshkol_toolchain_info | eshkol_repl_session | "
        "eshkol_ad_gradcheck | eshkol_proof_check | eshkol_render_visual | "
        "eshkol_ir_inspect | eshkol_benchmark | eshkol_icc_bridge | eshkol_tsotchke_sync | "
        "eshkol_fuzz_shrink | eshkol_refactor_slice | eshkol_ratchet_gate | "
        "eshkol_emi_fuzz | eshkol_qd_archive | eshkol_ratchet_ledger | "
        "eshkol_oracle_suite | eshkol_mesh_exec | eshkol_frontier_propose | "
        "eshkol_predict_impact | eshkol_predict_abstract | eshkol_predict_perf | "
        "eshkol_predict_sensitivity | eshkol_predict_counterfactual | "
        "eshkol_predict_next_experiment | eshkol_world_model | eshkol_compile_intent | "
        "eshkol_noesis_arbitrate | eshkol_honesty_gate | eshkol_noesis_certify\n"
        "resources (8): eshkol://status/toolchain | eshkol://ratchet/tcb-manifest | "
        "eshkol://ratchet/ledger | eshkol://ratchet/qd-archive | "
        "eshkol://ratchet/world-model | eshkol://noesis/honesty-ledger | "
        "eshkol://docs/llms | eshkol://docs/skill\n"
        "prompts (6): ratchet-verify-patch | monolith-slice-plan | "
        "emi-hunt-miscompilation | r7rs-parity-sprint | predict-and-preempt-push | "
        "compile-intent-with-noesis\n"
        "guidance: prefer `eshkol` MCP tools over ad-hoc shell wrappers for typed-intent "
        "compilation (`eshkol_compile_intent`, `eshkol_honesty_gate`, `eshkol_noesis_arbitrate`, "
        "`eshkol_noesis_certify`), "
        "Eshkol eval, compile, persistent REPL, AD gradcheck, strict types/certcheck, "
        "multi-oracle suite, visual rendering, IR/ESKB inspection, multi-engine benchmarks, "
        "VM parity, ULG 2.0 GPU emission, pass-targeted frontier synthesis, EMI/metamorphic "
        "fuzzing, delta-debugging fuzz shrink with nogood/regression export, safe computer_mesh "
        "execution, compiler refactor slicing, ADR-0071 ratchet gating, CMA-MAE QD archive, "
        "continuity ledger, predictive blast-radius/abstract-interpretation/conformal-scaling/"
        "sensitivity/counterfactual/active-inference world-model planning, lib/core/ symbol "
        "lookup, and Eshkol<->ICC<->Tsotchke-chan<->Noesis coordination."
    )


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Eshkol MCP SessionStart/PreInvocation advisory hook")
    parser.add_argument(
        "--format",
        choices=("text", "claude-hook-json"),
        default="text",
        help="Output format (plain text or Claude Code hookSpecificOutput JSON)",
    )
    parser.add_argument(
        "--event",
        default="SessionStart",
        help="Claude Code hookEventName when --format=claude-hook-json",
    )
    parser.add_argument(
        "--probe",
        dest="probe",
        action="store_true",
        default=True,
        help="Run bounded (display 42) execution readiness probe (default: enabled)",
    )
    parser.add_argument(
        "--no-probe",
        dest="probe",
        action="store_false",
        help="Skip execution readiness probe and report discovery only (never claims ready)",
    )
    args = parser.parse_args(argv)

    try:
        repo_root = _find_repo_root(Path(__file__))
        banner = build_banner(repo_root, probe=args.probe)
        if args.format == "claude-hook-json":
            payload = {
                "hookSpecificOutput": {
                    "hookEventName": args.event,
                    "additionalContext": banner,
                }
            }
            sys.stdout.write(json.dumps(payload) + "\n")
        else:
            sys.stdout.write(banner + "\n")
    except Exception:
        # Advisory hook must never fail closed and block an agent session.
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
