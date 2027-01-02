---
kind: guide
status: current
owner-area: agent
since: v1.4.1
sources:
  - tools/mcp/eshkol_mcp_server.py
  - tools/mcp/_mcp_runtime.py
  - tools/mcp/_mcp_tool_schemas.py
  - tools/mcp/_mcp_tools_core.py
  - tools/mcp/_mcp_tools_ratchet.py
  - tools/mcp/_mcp_tools_noesis.py
  - tools/mcp/eshkol_mcp_discovery.py
  - tools/mcp/eshkol_mcp_resources.py
  - tools/mcp/eshkol_mcp_hook.py
  - tools/mcp/install_eshkol_mcp.py
---
# Eshkol MCP Server Guide (`eshkol-mcp` v3.1.0)

`eshkol-mcp` is a zero-dependency Python 3 Model Context Protocol (MCP) server
that exposes the Eshkol compiler, persistent REPL, bytecode VM parity harness,
automatic differentiation gradient checker, independent certificate verifier,
ADR-0071 monotonic perfection ratchet, predictive compiler world model, and
advisory **Eshkol ↔ ICC ↔ Tsotchke-chan** coordination triad over stdio.

## 1. Protocol & Discovery Contract

Read the wire protocol and discovery rules before calling individual tools:
every guarantee of `eshkol-mcp` rests on fail-closed discovery, strict output
bounds, and explicit separation of execution receipts from advisory bridges.

### Transport and Framing

- **JSON-RPC 2.0 over stdio:** Supports `initialize`, `notifications/initialized`,
  `ping`, `tools/list`, `tools/call`, `resources/list`, `resources/read`,
  `prompts/list`, `prompts/get`, and `notifications/cancelled`.
- **Dual framing:** Auto-detects newline-delimited JSON and `Content-Length:`
  HTTP-style headers and replies in the caller's framing mode.
- **No third-party packages:** Runs on the Python 3 standard library alone.

### Fail-Closed Toolchain & SDK Discovery

`ToolchainDiscovery` resolves `eshkol-run`, `eshkol-vm-standalone` (or
`eshkol-vm-standalone-test`), `eshkol-gpu-emit`, and `eshkol-repl` in strict
precedence order and records each binary's provenance:

1. Per-binary environment overrides (`ESHKOL_RUN`, `ESHKOL_VM` /
   `ESHKOL_VM_STANDALONE`, `ESHKOL_GPU_EMIT`, `ESHKOL_REPL`) → `env_override`
2. Explicit SDK root (`ESHKOL_SDK_ROOT` or `ESHKOL_HOME`, probing `bin/`,
   `build/`, `build/bin/`, and multi-config subdirectories) → `sdk_root`
3. Build directory (`ESHKOL_BIN_DIR`) → `bin_dir`
4. System `$PATH` → `system_path`
5. Repository build tree (`<repo>/build/`, `<repo>/build/bin/`) → `repo_build`

Standard library resolution checks explicit `ESHKOL_PATH` (failing closed if
pointed at a missing directory), `<sdk_root>/lib`, `<bin_dir>/../lib`, and
`<repo>/lib`. Every standalone VM subprocess forces `ESHKOL_VM_NO_DISASM=1` so
program stdout is never contaminated by disassembly output.

When `<sdk_root>/manifest.json` is present, `eshkol_toolchain_info` reports
`manifest_path`, `revision`, and `manifest_sha256`. Mixed toolchains (binaries
resolved from mismatched build roots or versions) are flagged explicitly via
`mixed_build` and `mixed_build_details`.

### Safety Bounds

- Every subprocess call clamps timeout to `[0.05s, 120s]` (default `30s`).
- Stdout and stderr are each bounded to 256 KiB per invocation.
- All external invocations use `shell=False` with strictly allowlisted
  arguments.
- Persistent `eshkol-repl` sessions are bounded to `<= 8` concurrent sessions,
  use nonce sentinel framing, restart automatically on timeout, and register
  `atexit` cleanup.
- Visual renders (`eshkol_render_visual`) validate SVG/PPM headers fail-closed
  and restrict output paths to allowed directories.

## 2. The Eshkol ↔ ICC ↔ Tsotchke-chan Triad & Honesty Boundary

`eshkol-mcp` connects three local systems through one auditable interface,
while enforcing a strict **honesty boundary**: *verified access to a bridge is
never equivalent to write authority or technical proof.*

| Subsystem | Role in the Triad | Authoritative For | Never Authoritative For |
| --- | --- | --- | --- |
| **Eshkol** (`eshkol-run`, VM, `certcheck`, ratchet) | Compiles, executes, differentiates, checks parity, verifies certificates, evaluates ratchet gates | Execution outputs, exit codes, AD error bounds, strict type checks, SHA-256 receipts | Publishing releases or modifying external branches without explicit user approval |
| **ICC** (`eshkol_icc_bridge`) | Routes changed paths to tests (`selective_test_route`), queries `.icc/research-engine/methods`, inspects/posts on the agent bus | Dependency graphs, test routing, doc-claim auditing, advisory bus transport | Overriding failing compiler/test gates or granting merge/push permission |
| **Tsotchke-chan & Noesis** (`eshkol_tsotchke_sync`, `eshkol_noesis_arbitrate`) | Reports presence status and holds, receives verified receipts (`tell`), provides bounded advisory mode/plan arbitration | Active hold visibility (`eshkol_honesty_gate`), advisory architectural/cognitive feedback | Bypassing `certcheck --strict`, failing tests, or human authorization |

`eshkol_honesty_gate` verifies this substrate fail-closed before high-impact
operations by checking the ADR-0071 TCB SHA-256 manifest, active holds from
`tsotchke-presence`, and hash-chain continuity of the Ratchet Continuity Ledger.

## 3. Helper Command to Subsystem Verification Map

Each operational claim about an Eshkol checkout maps to a specific executable
command rather than prose inspection:

| Claim to Verify | Authoritative Command |
| --- | --- |
| Toolchain binaries, versions, SDK manifest & mixed-build check | `python3 tools/mcp/eshkol_mcp_hook.py --format text` or MCP `eshkol_toolchain_info` |
| Embedded offline language docs & active Object ABI fingerprint | `eshkol-run --describe`, `eshkol-run --abi-fingerprint`, `eshkol-run --features` |
| Language surface manifest matches compiler source | `python3 scripts/gen_language_surface.py --check` |
| Embedded CLI doc pack matches manifest & REPL overlays | `python3 scripts/gen_cli_doc_pack.py --check` |
| Public C/C++ header API docs (`docs/api/`) match `inc/eshkol/` | `python3 scripts/gen_api_docs.py --check` |
| Release record & surface counts match across all registered docs | `python3 scripts/check_surface_counts.py` |
| ADR-0019 front matter & unmarked baseline ratchet | `python3 scripts/check_doc_front_matter.py` |
| Website claims, mirrors, and committed WASM currency | `python3 scripts/verify_site_release.py` |
| Cross-engine native vs bytecode VM parity | `bash scripts/run_vm_parity.sh` or MCP `eshkol_vm_parity` |
| Independent ADR-0047 / ADR-0068 certificate & evidence replay | `python3 tools/certcheck/eshkol_certcheck.py --strict` / `eshkol_evidence_check.py` or MCP `eshkol_oracle_suite` |
| MCP server syntax & discovery verification | `python3 -m py_compile tools/mcp/eshkol_mcp_server.py tools/mcp/eshkol_mcp_hook.py && python3 tools/mcp/eshkol_mcp_hook.py --format text` |

### Machine-Sourced Regeneration Commands & Gate Coverage Scope

Never hand-edit generated files or release-record spans; regenerate them from
source:

- `python3 scripts/gen_language_surface.py`: regenerates `tests/coverage/language_surface.json` from `lib/backend/eshkol_vm.c`, `lib/backend/llvm_codegen.cpp`, `lib/frontend/parser.cpp`, and `lib/*.esk`.
- `python3 scripts/gen_cli_doc_pack.py`: regenerates `inc/eshkol/core/embedded_doc_pack.h` from `tests/coverage/language_surface.json` and `lib/repl/repl_utils.h`.
- `python3 scripts/gen_api_docs.py`: regenerates all per-header reference pages under `docs/api/` from `inc/eshkol/**/*.h`.
- `python3 scripts/check_surface_counts.py --sync`: syncs all `<!-- release-record:* -->` spans from `tests/coverage/release_record.json`.
- `bash scripts/build-site-content.sh`: regenerates `site/static/content/*.html`, navigation fragments, and `sitemap.xml` from `site/pages.json`.

**Gate coverage honesty:** The 8 repository doc gates check the 16 registered surface-count docs, 15 release-facing docs, 90 published site pages, 533 ADR-0019 front-matter-scoped docs, 142 public header symbols, 227 Eshkol exports, and all PRs in the changelog range. Dated historical campaign reports and forward-looking strategy/vision memos (`docs/vision/`, `docs/future/`, `docs/strategy/`, and `docs/reports/`) are archived for traceability and are not rewritten to present-day release counts unless explicitly amended.

## 4. Tool Surface (34 Tools)

### Core Execution, Parity, AD, Proofs & Introspection (16)

1. `eshkol_eval`: Evaluate Eshkol source via `jit` (`-r`), `aot` (`-o`), or `vm`.
2. `eshkol_compile`: Emit a native binary, LLVM IR (`.ll`), or `.eskb` bytecode.
3. `eshkol_vm_parity`: Compare native JIT vs bytecode VM stdout and exit status with unified diff on divergence.
4. `eshkol_gpu_emit`: Emit WGSL, SSE1 WGSL, Metal, CUDA, Vulkan GLSL, SPIR-V, or C99 law kernels via `eshkol-gpu-emit`.
5. `eshkol_stdlib_search`: Offline search over `lib/core/**/*.esk` for `define`, `define-syntax`, and `provide`.
6. `eshkol_toolchain_info`: Inspect discovered binaries, `--version`, `--features`, SDK manifest SHA-256, and bridges.
7. `eshkol_repl_session`: Manage persistent warm `eshkol-repl` sessions (`eval`, `reset`, `close`, `list`).
8. `eshkol_ad_gradcheck`: Verify `derivative` and `gradient` against central finite differences.
9. `eshkol_proof_check`: Run `eshkol-run --types=strict` or `tools/certcheck/eshkol_certcheck.py`.
10. `eshkol_render_visual`: Render and header-validate SVG or PPM visual outputs.
11. `eshkol_ir_inspect`: Inspect LLVM IR (`@fn` symbols, SHA-256), `.eskb` bytecode header/SHA-256, or `--features`.
12. `eshkol_benchmark`: Multi-iteration timing and peak RSS across `jit`, `aot_o0`, `aot_o2`, and `vm`.
13. `eshkol_icc_bridge`: Allowlisted ICC actions (`selective_test_route`, `research_methods`, `bus_status`, advisory `bus_send`).
14. `eshkol_tsotchke_sync`: Allowlisted `tsotchke-presence` actions (`status`, advisory `tell`).
15. `eshkol_fuzz_shrink`: Automated delta-debugging reducer for cross-engine divergences.
16. `eshkol_refactor_slice`: Monolith slicing planner combining ICC extraction/routing and `abi_header_inventory.py`.

### ADR-0071 Monotonic Ratchet, EMI Fuzzing & Frontier Exploration (7)

17. `eshkol_ratchet_gate`: Evaluate TCB manifest, ImpossibleBench canaries, and asymmetric simplification admission gates.
18. `eshkol_emi_fuzz`: Equivalence Modulo Inputs S-expression mutations (`orion`, `athena`, `hermes`) across engines.
19. `eshkol_qd_archive`: CMA-MAE Quality-Diversity archive across compiler subsystems, IR sizes, precisions, and backends.
20. `eshkol_ratchet_ledger`: SHA-256 hash-chained Ratchet Continuity Ledger (`verify`, `append`, `head`).
21. `eshkol_oracle_suite`: Unified verifier invoking `certcheck --strict`, `run_sat_proof_gate.py`, and `sympy_exact_ad_oracle.py`.
22. `eshkol_mesh_exec`: Allowlisted multi-host execution router (`local` plus configured `ESHKOL_MESH_HOSTS`).
23. `eshkol_frontier_propose`: Pass-targeted stress-program synthesizer inspecting `lib/backend/` passes.

### Predictive Compiler World Model (7)

24. `eshkol_predict_impact`: Predict coupled-artifact drift and test blast radius from modified paths.
25. `eshkol_predict_abstract`: Pre-execution symbolic and interval abstract interpreter for Eshkol S-expressions.
26. `eshkol_predict_perf`: Conformal scaling and resource forecaster (`runtime_ms`, `rss_mb`, `oalr_kb`).
27. `eshkol_predict_sensitivity`: Exact dual-number and central-difference sensitivity advisor.
28. `eshkol_predict_counterfactual`: Counterfactual simulator comparing baseline vs compiler intervention.
29. `eshkol_predict_next_experiment`: Active-inference next-experiment ranker.
30. `eshkol_world_model`: Calibrated world-model ledger (`status`, Brier score, coverage, pinball loss, Conformal PID).

### Cognitive-Compiler & Noesis Front Door (4)

31. `eshkol_compile_intent`: Typed-intent compilation: Honesty Ledger → QTT effect/linearity check → abstract interpretation → Merkle IR memoization → advisory Noesis arbitration → Proof-DAG envelope.
32. `eshkol_noesis_arbitrate`: Direct bounded S-expression alist bridge to Noesis `mode-decision` or `autonomy-plan`.
33. `eshkol_honesty_gate`: Live fail-closed Honesty Ledger substrate verification.
34. `eshkol_noesis_certify`: 4-step Noesis ↔ `certcheck --strict` ↔ CE9 v2 certification adapter.

## 5. Live Resources (8) and Workflow Prompts (6)

The server exposes 8 live resources via `resources/list` and `resources/read`:

- `eshkol://status/toolchain`
- `eshkol://ratchet/tcb-manifest`
- `eshkol://ratchet/ledger`
- `eshkol://ratchet/qd-archive`
- `eshkol://ratchet/world-model`
- `eshkol://noesis/honesty-ledger`
- `eshkol://docs/llms` (live contents of [`site/static/llms.txt`](../../site/static/llms.txt))
- `eshkol://docs/skill` (live contents of [`site/static/SKILL.md`](../../site/static/SKILL.md))

And 6 reusable workflow prompts via `prompts/list` and `prompts/get`:
`ratchet-verify-patch`, `monolith-slice-plan`, `emi-hunt-miscompilation`,
`r7rs-parity-sprint`, `predict-and-preempt-push`, and
`compile-intent-with-noesis`.

## 6. Quick Setup

```json
{
  "mcpServers": {
    "eshkol": {
      "command": "python3",
      "args": ["/path/to/eshkol/tools/mcp/eshkol_mcp_server.py"],
      "env": {
        "ESHKOL_SDK_ROOT": "/path/to/eshkol-sdk"
      }
    }
  }
}
```

See [`tools/mcp/README.md`](../../tools/mcp/README.md) for direct CLI examples
and hook integration (`eshkol_mcp_hook.py --format claude-hook-json`).
