"""Modular mixin extracted from tools/mcp/eshkol_mcp_server.py."""

from __future__ import annotations

from ._mcp_runtime import *  # noqa: F401,F403
from ._mcp_runtime import (
    _attach_error_code,
    _binary_not_found_error,
    _clamp_timeout,
    _decode_bounded,
    _default_repo_root,
    _extract_esk_symbols,
    _make_sandbox_preexec,
    _normalize_newlines,
    _run_subprocess,
    _run_subprocess_raw,
    _split_top_level_forms,
    _strip_scheme_line_comment,
    _validate_json_schema,
)

class _McpToolSchemasMixin:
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

