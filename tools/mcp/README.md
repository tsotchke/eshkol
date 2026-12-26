# Eshkol MCP Server (v2)

Zero-dependency Python 3 Model Context Protocol (MCP) server over stdio for the Eshkol compiler, persistent REPL, automatic differentiation verification, proof/certificate checking, visual rendering, IR/ESKB inspection, multi-engine benchmarking, bytecode VM parity, ULG 2.0 GPU law emission, offline standard library search, and the **Eshkol ↔ ICC ↔ Tsotchke-chan** coordination triad.

## Features

- **Protocol:** JSON-RPC 2.0 over stdio supporting `initialize`, `notifications/initialized`, `ping`, `tools/list`, and `tools/call`.
- **Dual Framing:** Auto-detects both newline-delimited JSON and `Content-Length:` header framing and replies in the matching framing mode.
- **Fail-Closed Binary & SDK Discovery:** Resolves `eshkol-run`, `eshkol-vm-standalone` (or `eshkol-vm-standalone-test`), `eshkol-gpu-emit`, and `eshkol-repl` in order:
  1. Explicit per-binary env (`ESHKOL_RUN`, `ESHKOL_VM` / `ESHKOL_VM_STANDALONE`, `ESHKOL_GPU_EMIT`, `ESHKOL_REPL`) — provenance `env_override`
  2. Explicit SDK root (`ESHKOL_SDK_ROOT` or `ESHKOL_HOME`, probing `bin/`, `build/`, `build/bin/`, and multi-config subdirs) — provenance `sdk_root`
  3. `ESHKOL_BIN_DIR` — provenance `bin_dir`
  4. `$PATH` — provenance `system_path`
  5. `<repo>/build/` and `<repo>/build/bin/` — provenance `repo_build`
  Standard library `lib/` (`stdlib.esk`) resolves via explicit `ESHKOL_PATH` (fail-closed if set), `<sdk_root>/lib`, `<bin_dir>/../lib`, or `<repo>/lib`, and is passed as `ESHKOL_PATH` to runner/VM subprocesses. Every standalone VM invocation forces `ESHKOL_VM_NO_DISASM=1` so program stdout stays unpolluted while compiler/runtime diagnostics stay on stderr.
  If `<sdk_root>/manifest.json` exists, `eshkol_toolchain_info` and `eshkol_mcp_hook.py` report its `manifest_path`, `revision`, and `manifest_sha256`. Mixed builds (mismatched binary versions, installation roots, or provenances) are surfaced explicitly via `mixed_build` and `mixed_build_details`.
  `eshkol_mcp_hook.py` runs a bounded `(display 42)` readiness probe by default (disable with `--no-probe`) and distinguishes executable discovery from tested readiness (`ready`, `degraded`, `broken`, `stdlib-only`, or `unprobed`).
  Bridge binaries resolve via `ESHKOL_ICC_BIN` (fallback `/Users/tyr/Desktop/infinite_context_coder/bin/icc`, `$PATH`) and `ESHKOL_TSOTCHKE_BIN` (fallback `~/.tsotchke/bin/tsotchke-presence`, `$PATH`).
  Missing binaries, missing stdlib (`stdlib_not_found`), VM execution failures (`vm_execution_failed`), and genuine output divergences (`result_mismatch`) return distinct structured diagnostics and never fabricate `ok=true` on failure.
- **Safety Bounds:** Every subprocess call enforces a clamped timeout (`0.05s` to `120s`, default `30s`), caps captured stdout/stderr at 256 KiB per stream, uses `shell=False` with strictly allowlisted subcommands for ICC and Tsotchke-chan, bounds REPL sessions (`<= 8`) with `atexit` cleanup, and restricts visual render outputs to allowed directories.

## Tools (16)

| Tool | Description |
| --- | --- |
| `eshkol_eval` | Evaluate an Eshkol program via `jit` (`eshkol-run -r`), `aot` (`eshkol-run -o` + execute), or `vm` (`eshkol-vm-standalone`). |
| `eshkol_compile` | Compile Eshkol source to a `native` binary (`-o`), `llvm-ir` (`-i -o`), or `.eskb` bytecode (`--profile hosted-vm --emit-eskb`). |
| `eshkol_vm_parity` | Run the same Eshkol program across native (`eshkol-run -r`) and VM (`--emit-eskb` + `eshkol-vm-standalone`, or direct `.esk`) and compare normalized stdout and exit status byte-for-byte with unified diff output on mismatch. |
| `eshkol_gpu_emit` | Invoke `eshkol-gpu-emit` (ULG 2.0) to emit `wgsl`, `sse1-wgsl`, `metal`, `cuda`, `vulkan`, `spirv`, or `c99` law kernels, with optional `--gpu-sf64`. |
| `eshkol_stdlib_search` | Pure-Python offline search across `lib/core/**/*.esk` for `(define ...)`, `(define-syntax ...)`, and `(provide ...)` symbols with exact file paths and 1-based line numbers. |
| `eshkol_toolchain_info` | Report detected binary paths (`eshkol-run`, `eshkol-vm-standalone`, `eshkol-gpu-emit`, `eshkol-repl`, `icc`, `tsotchke-presence`), `eshkol-run --version`, `eshkol-run --features`, repository root, stdlib file count, available backends, and bridge status. |
| `eshkol_repl_session` | Persistent warm `eshkol-repl` subprocess manager keyed by `session_id` (`eval`, `reset`, `close`, `list`) with nonce sentinel framing, bounded max sessions (`<= 8`), automatic restart on timeout, and `atexit` cleanup. |
| `eshkol_ad_gradcheck` | Synthesize and run a self-contained Eshkol harness comparing `(derivative ...)` / `(gradient ...)` against central finite differences `(f(x+h)-f(x-h))/(2h)` across scalar or vector points, returning `passed`, `max_abs_err`, `max_rel_err`, and per-point breakdown. |
| `eshkol_proof_check` | Run strict static type verification (`mode="types_strict"` via `eshkol-run --types=strict`) or independent ADR-0047 mathematical certificate verification (`mode="certcheck"` via `tools/certcheck/eshkol_certcheck.py`, with optional `strict_certs`). |
| `eshkol_render_visual` | Execute an Eshkol program emitting SVG (`<svg...>`) or PPM (`P3`/`P6`) to stdout, validate the visual header (fail-closed on empty/invalid output), and save to an allowed `output_path` or safe temp render path. |
| `eshkol_ir_inspect` | Inspect compiler internals: `llvm_ir` (`eshkol-run -i -o`, returning IR, line/byte counts, SHA-256, defined `@fn` names), `eskb_info` (`--profile hosted-vm --emit-eskb`, returning byte size, magic header hex/ASCII, SHA-256), or `features` (`--features`). |
| `eshkol_benchmark` | Benchmark `source` across selected engines (`jit`, `aot_o0`, `aot_o2`, `vm`) for `1..20` iterations, reporting `compile_ms`, `run_ms_min`, `run_ms_median`, `run_ms_max`, per-child `max_rss_kb`, and cross-engine `stdout_consistent`. |
| `eshkol_icc_bridge` | Strictly allowlisted bridge to local ICC (`selective_test_route`, `research_methods`, `bus_status`, advisory `bus_send`). Fails closed (`binary_not_found`) if `icc` is absent. |
| `eshkol_tsotchke_sync` | Strictly allowlisted bridge to `tsotchke-presence` (`status`, advisory `tell` with optional `reply` and `session`) so verified Eshkol receipts can be shared with Tsotchke-chan. Fails closed (`binary_not_found`) if absent. |
| `eshkol_fuzz_shrink` | Automated delta-debugging reducer for cross-engine divergences (`native`, `vm`, `aot_o0`, `aot_o2`). Verifies divergence, iteratively shrinks top-level S-expression forms and lines while preserving the exact divergence signature, and returns `original_lines`, `shrunk_lines`, `shrunk_source`, `reduction_ratio`, and engine diffs. |
| `eshkol_refactor_slice` | Compiler-restructuring planner combining ICC `extraction-plan`, ICC `selective-test-route`, and `scripts/abi_header_inventory.py check` for a given `path` and optional `functions` list in one structured call. |

## Eshkol ↔ ICC ↔ Tsotchke-chan Triad

`eshkol-mcp` connects three local systems without any third-party dependencies or arbitrary shell execution:

1. **Eshkol** (`eshkol_eval`, `eshkol_compile`, `eshkol_repl_session`, `eshkol_ad_gradcheck`, `eshkol_proof_check`, `eshkol_vm_parity`, `eshkol_gpu_emit`, `eshkol_render_visual`, `eshkol_ir_inspect`, `eshkol_benchmark`) produces verified execution, parity, AD, and certificate receipts.
2. **ICC** (`eshkol_icc_bridge`) routes changed Eshkol paths to targeted tests (`selective_test_route`), enumerates `.icc/research-engine/methods` (`research_methods`), and coordinates with active peer agents over the advisory agent bus (`bus_status`, `bus_send`).
3. **Tsotchke-chan** (`eshkol_tsotchke_sync`) checks presence status (`status`) and shares verified Eshkol receipts into her cycle (`tell`).

Both `eshkol_icc_bridge` (`bus_send`) and `eshkol_tsotchke_sync` (`tell`) are strictly advisory and never delegate write or merge authority.

## Usage

### Direct stdio invocation

```bash
python3 tools/mcp/eshkol_mcp_server.py
```

With an explicit canonical SDK root (recommended — no config edits required):

```bash
ESHKOL_SDK_ROOT=/path/to/eshkol-sdk python3 tools/mcp/eshkol_mcp_server.py
ESHKOL_SDK_ROOT=/path/to/eshkol-sdk python3 tools/mcp/eshkol_mcp_hook.py --format text
```

Or with an explicit build/bin directory (and optional `ESHKOL_PATH` for relocated stdlib):

```bash
ESHKOL_BIN_DIR=/path/to/eshkol/build ESHKOL_PATH=/path/to/eshkol/lib python3 tools/mcp/eshkol_mcp_server.py
```

### SessionStart / PreInvocation Hook

```bash
python3 tools/mcp/eshkol_mcp_hook.py --format text
python3 tools/mcp/eshkol_mcp_hook.py --format claude-hook-json
```

### MCP client configuration (Claude Code / Codex / Cursor / Antigravity)

```json
{
  "mcpServers": {
    "eshkol": {
      "command": "python3",
      "args": ["/path/to/eshkol/tools/mcp/eshkol_mcp_server.py"],
      "env": {
        "ESHKOL_BIN_DIR": "/path/to/eshkol/build"
      }
    }
  }
}
```

## Verification

```bash
python3 -m py_compile tools/mcp/eshkol_mcp_server.py tools/mcp/eshkol_mcp_hook.py tools/mcp/install_eshkol_mcp.py tests/toolchain/test_eshkol_mcp_server.py
python3 -m unittest discover -s tests/toolchain -p "test_eshkol_mcp_server.py" -v
```
