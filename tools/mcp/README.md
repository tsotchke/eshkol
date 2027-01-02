# Eshkol MCP Server (v3.1.0)

Zero-dependency Python 3 Model Context Protocol (MCP) server over stdio for the
Eshkol compiler, persistent REPL, automatic differentiation verification,
proof/certificate checking, visual rendering, IR/ESKB inspection, multi-engine
benchmarking, bytecode VM parity, ULG 2.0 GPU law emission, ADR-0071 monotonic
ratchet/EMI/QD gates, predictive compiler world modelling, the typed-intent
Cognitive-Compiler Front Door, and the **Eshkol ↔ ICC ↔ Tsotchke-chan**
coordination triad.

For the full evergreen guide covering protocol semantics, build provenance,
honesty boundaries, and helper command mappings, see
[`docs/guide/ESHKOL_MCP.md`](../../docs/guide/ESHKOL_MCP.md).

## Protocol & Framing

- **Transport & Methods:** JSON-RPC 2.0 over stdio supporting `initialize`,
  `notifications/initialized`, `ping`, `tools/list`, `tools/call`,
  `resources/list`, `resources/read`, `prompts/list`, `prompts/get`, and
  request cancellation tracking (`notifications/cancelled`).
- **Dual Framing:** Auto-detects both newline-delimited JSON and
  `Content-Length:` header framing and replies in the matching framing mode.
- **Modular Implementation:** `eshkol_mcp_server.py` composes `_mcp_runtime.py`,
  `_mcp_tool_schemas.py`, `_mcp_tools_core.py`, `_mcp_tools_ratchet.py`,
  `_mcp_tools_noesis.py`, `eshkol_mcp_discovery.py`, and
  `eshkol_mcp_resources.py` (which provides both resources and workflow prompts).
- **Fail-Closed Binary & SDK Discovery:** Resolves `eshkol-run`,
  `eshkol-vm-standalone` (or `eshkol-vm-standalone-test`), `eshkol-gpu-emit`,
  and `eshkol-repl` in order:
  1. Explicit per-binary env (`ESHKOL_RUN`, `ESHKOL_VM` / `ESHKOL_VM_STANDALONE`, `ESHKOL_GPU_EMIT`, `ESHKOL_REPL`): provenance `env_override`
  2. Explicit SDK root (`ESHKOL_SDK_ROOT` or `ESHKOL_HOME`, probing `bin/`, `build/`, `build/bin/`, and multi-config subdirs): provenance `sdk_root`
  3. `ESHKOL_BIN_DIR`: provenance `bin_dir`
  4. `$PATH`: provenance `system_path`
  5. `<repo>/build/` and `<repo>/build/bin/`: provenance `repo_build`

  Standard library `lib/` (`stdlib.esk`) resolves via explicit `ESHKOL_PATH`
  (fail-closed if set), `<sdk_root>/lib`, `<bin_dir>/../lib`, or `<repo>/lib`,
  and every standalone VM invocation forces `ESHKOL_VM_NO_DISASM=1`. Mixed
  builds are surfaced explicitly via `mixed_build` and `mixed_build_details`.
  Missing binaries, missing stdlib (`stdlib_not_found`), VM execution failures
  (`vm_execution_failed`), and output divergences (`result_mismatch`) return
  distinct structured diagnostics and never fabricate `ok=true`.
- **Safety Bounds:** Every subprocess call enforces a clamped timeout (`0.05s`
  to `120s`, default `30s`), caps captured stdout/stderr at 256 KiB per stream,
  uses `shell=False` with strictly allowlisted subcommands, bounds REPL
  sessions (`<= 8`) with `atexit` cleanup, and restricts visual render outputs
  to allowed directories.

## Honesty Boundary: Eshkol ↔ ICC ↔ Tsotchke-chan Triad

`eshkol-mcp` connects three local systems without third-party dependencies or
arbitrary shell execution:

1. **Eshkol** executes code, parity checks, AD gradchecks, certificate replay,
   EMI fuzzing, and ratchet gates to produce verifiable execution receipts.
2. **ICC** (`eshkol_icc_bridge`) routes changed paths to targeted tests,
   queries research methods, and checks/posts advisory messages on the agent bus.
3. **Tsotchke-chan** (`eshkol_tsotchke_sync`) checks presence status and shares
   verified Eshkol receipts into her cycle.

**Verified access is not write authority.** `eshkol_icc_bridge` (`bus_send`), `eshkol_tsotchke_sync` (`tell`), and `eshkol_noesis_arbitrate` are strictly advisory. Only deterministic compiler, test, and `certcheck --strict` oracles establish technical truth, and only explicit human authorisation grants merge, tag, or publication authority.

## Tools (34)

### Execution, Parity, AD, Proofs & Tooling (16)

| Tool | Purpose |
| --- | --- |
| `eshkol_eval` | Evaluate an Eshkol program via `jit` (`eshkol-run -r`), `aot` (`-o` + execute), or `vm` (`eshkol-vm-standalone`). |
| `eshkol_compile` | Compile source to a `native` binary (`-o`), `llvm-ir` (`-i -o`), or `.eskb` bytecode (`--profile hosted-vm --emit-eskb`). |
| `eshkol_vm_parity` | Run a program across native (`-r`) and VM (`--emit-eskb` + `eshkol-vm-standalone`) and diff normalized stdout and exit codes. |
| `eshkol_gpu_emit` | Invoke `eshkol-gpu-emit` (ULG 2.0) to emit `wgsl`, `sse1-wgsl`, `metal`, `cuda`, `vulkan`, `spirv`, or `c99` law kernels (`--gpu-sf64`). |
| `eshkol_stdlib_search` | Offline search across `lib/core/**/*.esk` for `(define ...)`, `(define-syntax ...)`, and `(provide ...)` with file paths and line numbers. |
| `eshkol_toolchain_info` | Report discovered binaries, `--version`, `--features`, repo root, SDK manifest SHA-256, `mixed_build` flags, and bridge status. |
| `eshkol_repl_session` | Persistent warm `eshkol-repl` session manager (`eval`, `reset`, `close`, `list`, `<= 8` sessions, nonce framing, `atexit` cleanup). |
| `eshkol_ad_gradcheck` | Compare `(derivative ...)` / `(gradient ...)` against central finite differences across scalar or vector points. |
| `eshkol_proof_check` | Run strict static typing (`eshkol-run --types=strict`) or ADR-0047 certificate verification (`tools/certcheck/eshkol_certcheck.py`). |
| `eshkol_render_visual` | Execute an Eshkol program emitting SVG or PPM (`P3`/`P6`), validate its header fail-closed, and save to an allowed path. |
| `eshkol_ir_inspect` | Inspect LLVM IR (`-i -o`, SHA-256, `@fn` list), `.eskb` header/size/SHA-256, or compiler `--features`. |
| `eshkol_benchmark` | Benchmark across `jit`, `aot_o0`, `aot_o2`, `vm` (1..20 iterations) with `compile_ms`, `run_ms_{min,median,max}`, `max_rss_kb`, and consistency checks. |
| `eshkol_icc_bridge` | Allowlisted local ICC bridge (`selective_test_route`, `research_methods`, `bus_status`, advisory `bus_send`). |
| `eshkol_tsotchke_sync` | Allowlisted `tsotchke-presence` bridge (`status`, advisory `tell`). |
| `eshkol_fuzz_shrink` | Delta-debugging reducer minimizing cross-engine (`native`, `vm`, `aot_o0`, `aot_o2`) divergences while preserving the failure signature. |
| `eshkol_refactor_slice` | Monolith slicing planner combining ICC `extraction-plan`, `selective-test-route`, and `scripts/abi_header_inventory.py check`. |

### ADR-0071 Monotonic Ratchet, EMI Fuzzing & Frontier Synthesis (7)

| Tool | Purpose |
| --- | --- |
| `eshkol_ratchet_gate` | Evaluate ADR-0071 Tier 0/1/2 admission gates (TCB SHA-256 manifest, ImpossibleBench canaries, asymmetric simplification gate). |
| `eshkol_emi_fuzz` | Run ADR-0071 Layer 4 S-expression EMI mutations (`orion`, `athena`, `hermes`) across engines to hunt miscompilations. |
| `eshkol_qd_archive` | Query/update the ADR-0071 Layer 7 CMA-MAE Quality-Diversity archive across subsystems, IR size buckets, precision modes, and backends. |
| `eshkol_ratchet_ledger` | Inspect, verify, and append to the SHA-256 `prev_hash`-chained Ratchet Continuity Ledger. |
| `eshkol_oracle_suite` | Unified multi-oracle verifier invoking `certcheck --strict`, `run_sat_proof_gate.py`, and `sympy_exact_ad_oracle.py`. |
| `eshkol_mesh_exec` | Allowlisted multi-host execution router across `computer_mesh` (`local` plus configured `ESHKOL_MESH_HOSTS`). |
| `eshkol_frontier_propose` | Pass-targeted frontier stress-program synthesizer inspecting `lib/backend/` passes to propose EMI/parity stress cases. |

### Predictive Compiler World Model (7)

| Tool | Purpose |
| --- | --- |
| `eshkol_predict_impact` | Predict coupled-artifact drift (docs, manifests, ABI pins, tests) and blast radius for changed paths. |
| `eshkol_predict_abstract` | Millisecond pre-execution symbolic & interval abstract interpreter for Eshkol S-expressions. |
| `eshkol_predict_perf` | Conformal scaling and resource forecaster (`runtime_ms`, `rss_mb`, `oalr_kb`) with calibrated uncertainty intervals. |
| `eshkol_predict_sensitivity` | Forward-mode dual-number gradient and central-difference sensitivity advisor. |
| `eshkol_predict_counterfactual` | Counterfactual intervention simulator comparing baseline vs pass substitution, monolith slice, or backend choice. |
| `eshkol_predict_next_experiment` | Active-inference next-experiment planner ranking candidate compiler experiments by expected information gain. |
| `eshkol_world_model` | Self-calibrating world-model ledger (`status`, Brier score, empirical coverage, pinball loss, Conformal PID state). |

### Cognitive-Compiler & Noesis Front Door (4)

| Tool | Purpose |
| --- | --- |
| `eshkol_compile_intent` | Typed-intent front door: Honesty Ledger → QTT effect/linearity check → abstract interpretation → Merkle IR memo → non-authoritative Noesis arbitration → Proof-DAG envelope. |
| `eshkol_noesis_arbitrate` | Bounded S-expression alist bridge to Noesis `mode-decision` or `autonomy-plan` (advisory only). |
| `eshkol_honesty_gate` | Live fail-closed Honesty Ledger substrate check (TCB manifest integrity, Tsotchke-chan active holds, continuity ledger chain). |
| `eshkol_noesis_certify` | 4-step Noesis ↔ `certcheck --strict` ↔ CE9 v2 certification adapter. |

## Live Resources (8)

| URI | MIME Type | Contents |
| --- | --- | --- |
| `eshkol://status/toolchain` | `application/json` | Discovered binaries, versions, SDK manifest hash, stdlib layout, bridge availability. |
| `eshkol://ratchet/tcb-manifest` | `application/json` | Live verification status of the ADR-0071 TCB SHA-256 manifest. |
| `eshkol://ratchet/ledger` | `application/json` | Head hash, entry count, and hash-chain integrity of the Ratchet Continuity Ledger. |
| `eshkol://ratchet/qd-archive` | `application/json` | Summary of the CMA-MAE Quality-Diversity archive. |
| `eshkol://ratchet/world-model` | `application/json` | Live Brier score, empirical coverage, pinball loss, and Conformal PID state. |
| `eshkol://noesis/honesty-ledger` | `application/json` | Fail-closed Honesty Ledger status and meta-optimizer heuristic weight deltas. |
| `eshkol://docs/llms` | `text/markdown` | Live contents of `site/static/llms.txt`. |
| `eshkol://docs/skill` | `text/markdown` | Live contents of `site/static/SKILL.md`. |

## Structured Workflow Prompts (6)

- `ratchet-verify-patch`: Tier 0/1/2 ADR-0071 verification before admitting a compiler/runtime patch.
- `monolith-slice-plan`: Safe monolith refactor slicing via `eshkol_refactor_slice` and ICC impact analysis.
- `emi-hunt-miscompilation`: `eshkol_frontier_propose` → `eshkol_emi_fuzz` → `eshkol_fuzz_shrink` → ICC nogood-memory workflow.
- `r7rs-parity-sprint`: Implementing an R7RS procedure with native JIT/AOT ↔ bytecode VM parity and oracle verification.
- `predict-and-preempt-push`: Pre-push blast-radius prediction, abstract interpretation, and coupled-artefact sync.
- `compile-intent-with-noesis`: End-to-end typed intent compilation with Honesty Ledger and Proof-DAG envelope.

## Usage

```bash
# Direct stdio invocation
python3 tools/mcp/eshkol_mcp_server.py

# With an explicit SDK root (recommended)
ESHKOL_SDK_ROOT=/path/to/eshkol-sdk python3 tools/mcp/eshkol_mcp_server.py
ESHKOL_SDK_ROOT=/path/to/eshkol-sdk python3 tools/mcp/eshkol_mcp_hook.py --format text

# With a local CMake build directory
ESHKOL_BIN_DIR=/path/to/eshkol/build ESHKOL_PATH=/path/to/eshkol/lib python3 tools/mcp/eshkol_mcp_server.py
```

## Verification

```bash
python3 -m py_compile tools/mcp/eshkol_mcp_server.py tools/mcp/eshkol_mcp_hook.py tools/mcp/install_eshkol_mcp.py tools/mcp/eshkol_mcp_discovery.py tools/mcp/eshkol_mcp_resources.py
python3 tools/mcp/eshkol_mcp_hook.py --format text
```
