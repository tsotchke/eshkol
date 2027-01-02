---
kind: project
status: current
owner-area: runtime
since: v1.2.0
sources:
  - tests/security/v140_redteam_regression_test.py
  - lib/agent/c/agent_subprocess.c
  - lib/backend/eshkol_vm.c
---
# Eshkol Hardening Status

Per-module hardening audit and mitigation record, current as of v1.4.0-connection. Updated when a task from the `#178` to `#195` hardening epics closes. Sanitiser coverage for each item is implied by "ASan-clean" / "UBSan-clean" etc. The dated sections below are the historical audit log for the release each heading names, kept verbatim as the record of what was hardened when. The standing gate at the end of this document applies to every release, including the current one.

## Legend

- **HARDENED**: closed with a code change plus a guard test.
- **DOC**: documented as risky; caller is responsible.
- **TODO**: known risk, no mitigation yet.

---

## v1.2-scale shipped

### Input validation (`#179`)

| Module                             | Status | Notes                                                         |
| ---------------------------------- | ------ | ------------------------------------------------------------- |
| `agent_subprocess.c` shell inject  | HARDENED | `process-spawn-argv` / `run-argv` use `execvp` directly. `#190`. |
| `eshkol_module.cpp` AST inject     | HARDENED | `validate_lambda_source` guards derivative/gradient. `#191`.  |
| `bindings/python` `eval_file` path | HARDENED | rejects empty, NUL-containing, >4 KiB. `#195`.                |
| `agent/http.esk` URL/header CRLF   | HARDENED | `http-safe-string?` check on URL + every header. `#195`.      |

### Memory safety (`#178`)

| Module                                  | Status | Notes                                                                  |
| --------------------------------------- | ------ | ---------------------------------------------------------------------- |
| `arena_memory.cpp` overflow             | HARDENED | `data_size` capped at `SIZE_MAX - header - 8` and `UINT32_MAX`. `#192`. |
| `kb_persistence.cpp` arity overflow     | HARDENED | arity ≤ 4096 + explicit multiply bound. `#192`.                        |
| `kb_persistence.cpp` string length bomb | HARDENED | 16 MiB cap on serialized strings/symbols/bignums. `#192`.              |
| `image_io.c` dimension overflow         | HARDENED | `w`,`h` ≤ 65535; `channels` ≤ 16; explicit product bounds. `#192`.      |
| `system_builtins.c` `path_normalize`    | HARDENED | rejects inputs ≥ PATH_MAX; bounded concatenation. `#193`.              |
| `system_builtins.c` `file_copy` TOCTOU  | HARDENED | `O_NOFOLLOW` + `O_CLOEXEC` on both fds. `#193`.                        |
| `agent_subprocess.c` Win cmdline buf    | HARDENED | heap-allocate sized exactly, reject ≥ 32768-char cmdlines. `#193`.      |

### Denial of service (`#195`)

| Module                          | Status | Notes                                                                      |
| ------------------------------- | ------ | -------------------------------------------------------------------------- |
| `agent_regex.c` ReDoS           | HARDENED | 10M-step match_limit + 100K depth_limit via process-global match_context. |
| `agent/sqlite.esk` injection    | DOC    | `sqlite-exec-safe` blocks `;`, `--`, `/*`; prefer bind-* for user input.   |

### Linker / build

| Module                   | Status | Notes                                                                       |
| ------------------------ | ------ | --------------------------------------------------------------------------- |
| Sanitizer CMake options  | HARDENED | ASan / UBSan / TSan / MSan / LSan wired. `#188`. `scripts/build-sanitizer.sh`. |
| Eval bridge (compile)    | HARDENED | Function-pointer indirection; user binaries link cleanly without REPL lib. `#134`. |
| Testing framework        | HARDENED | `core.testing`: function-based, works JIT + compile. `#142`.                |

### R7RS compliance

| Module                              | Status | Notes                                                                    |
| ----------------------------------- | ------ | ------------------------------------------------------------------------ |
| `read-bytevector` k=0 semantics     | HARDENED | Returns empty bytevector (not eof-object) per R7RS §6.13.2. `#144`.       |
| Symbol interning across modules     | HARDENED | `eshkol_intern_symbol_lookup` in `symbol_intern.cpp`. `#196`.             |
| First-class codegen builtins        | HARDENED | Sret wrapper registry for AD ops. `#197`.                                 |

### Architectural audit follow-ups (landed 2026-04-18)

| Item                                       | Status | Notes                                                                           |
| ------------------------------------------ | ------ | ------------------------------------------------------------------------------- |
| Missing tensor backward (6 ops)            | HARDENED | TRANSPOSE, SUM, BROADCAST_{ADD,MUL}, EMBEDDING, ATTENTION — previously produced a silently incorrect gradient. `tensor_backward.cpp`. |
| `sexp_to_ast` call-arg uninit slots        | HARDENED | Matches the earlier `#194` pattern for sequence-op loops. Logs + marks ESHKOL_INVALID. |
| Symbol interning arena coupling            | HARDENED | `symbol_intern.cpp` now uses process-lifetime malloc blocks. Dual-instance embedding safe. |
| `reset-tests!` leaks logic/predicate state | HARDENED | `eshkol_logic_registry_reset` added, wired into `core/testing.esk`.              |
| Agent `shell-escape` copy-paste            | HARDENED | fs-watch/glob/git-ffi/keychain alias `shell-quote` from stdlib. Single source of truth. |
| ESHKOL_PATH accepts garbage                | HARDENED | Empty segments, nonexistent dirs, files-posing-as-dirs now rejected with debug log. |
| Precompiled stdlib detection silent-fail   | HARDENED | `eshkol-run.cpp` errors clearly if stdlib.o is linked but `lib/*.esk` tree is missing. |
| tensor_backward NULL-dispatch warning      | HARDENED | Default case now stderr-warns once per AD_NODE type instead of silently returning NULL. |
| Version string (was "1.1.0-accelerate")    | HARDENED | Bumped to 1.2.0-scale to match the shipping branch.                              |
| Embedding constraints doc                  | DOC    | `SECURITY.md` § Embedding Constraints — now states what's safe, not what's banned. |

### Noesis residual audit (2026-04-18 v2) — landed 2026-04-18

| Item                                                  | Status | Notes                                                                                           |
| ----------------------------------------------------- | ------ | ----------------------------------------------------------------------------------------------- |
| ITEM 1 — `call-with-values` can't resolve stdlib list  | HARDENED | Synthesized `builtin_list_varargs` / `builtin_values_varargs` in codegenVariable so the bare symbol has a first-class value with CLOSURE_FLAG_VARIADIC set. |
| ITEM 2 — `(define (f . args) args)` bound first arg only | HARDENED | REPL hot-reload + forward-ref call paths now look up `g_repl_variadic_functions` and build the slot with (fixed_params+1) ABI + cons the tail into a Scheme list. |
| ITEM 3a — agent FFI symbols stripped under `-e`        | HARDENED | `-force_load` / `--whole-archive` on `libeshkol-agent-ffi.a` + PUBLIC transitive deps (sqlite3, pcre2, Security framework, OpenSSL) + agent target-link moved after target definition. |
| ITEM 3b — PCRE2 pkg-config name mismatch (Homebrew)    | HARDENED | CMake tries `libpcre2-8` first, falls back to `pcre2-8` for Debian-style distros. Uses PCRE2_AGENT_LINK_LIBRARIES (full paths) instead of short `-l` names. |
| ITEM 3c — regex.esk used nonexistent `char-set` in trim | HARDENED | Replaced with explicit NUL-scan loop; PCRE2 match output is NUL-terminated anyway. |

### Noesis residual audit (2026-04-18 v3) — landed 2026-04-18

| Item                                                  | Status | Notes                                                                                           |
| ----------------------------------------------------- | ------ | ----------------------------------------------------------------------------------------------- |
| ITEM A — `':key` / `:foo` colon-keyword parse error    | HARDENED | Tokenizer now disambiguates: `:` glued to identifier-start emits a single TOKEN_SYMBOL (`:foo`); whitespace-separated `:` keeps TOKEN_COLON for type annotations. Extern parser updated to accept both `:real` shapes. |
| ITEM B — bare `eshkol-run file.esk` silently no-op     | HARDENED | Prints a one-line stderr notice in default-output (a.out) case telling the user the file compiled and how to JIT-execute. Skipped when -o is given. |
| ITEM C — user define doesn't shadow builtin arity check | HARDENED | codegenCall shadowing check now consults `g_repl_user_function_names` for cross-batch REPL user functions; promotes them to the user-defined dispatch path so the hard-coded `if (func_name == "outer") …` table is bypassed. |
| ITEM D — verifier "Terminator in middle of BB" / cascading undef vars | HARDENED | TCO codegen at codegenTailCallFromContext was emitting `br loop_header` for any name-matching self-recursive call inside the function body — including ones in arg position. R5RS §3.5: args are never in tail position. The inner branch terminated the block mid-arg-evaluation; the outer call's subsequent stores then landed after the terminator. The hardening saves and clears the TCO context across arg evaluation. Sigma discover.esk now loads cleanly. |
| String-length cluster                                 | HARDENED | `eshkol_utf8_strlen` honours object header `size` instead of strlen, so NUL-filled make-string buffers report correct length. Corrected 4 callers (rational.cpp, bignum.cpp, runtime.cpp, makeString codegen) that were over-allocating by `+1`. R7RS §6.7. |
| `(command-line)` returned garbage in compiled binaries | HARDENED | SystemCodegen::commandLine now uses `arena_allocate_string_with_header` so each argv string carries the header that display/string-length need. |
| eshkol-run main publishes argc/argv globals           | HARDENED | Sets `__eshkol_argc`/`__eshkol_argv` from main(argc, argv) so user scripts under -e/-r can read the CLI; standalone-binary path already populated them via codegen-emitted main. |
| forward-ref non-variadic path double-emitted args     | HARDENED | The non-variadic else branch added for v2 ITEM 2 re-emitted args after the positional-parameter loop had already pushed them; LLVM module verifier rejected with "Incorrect number of arguments". Removed the redundant else branch. |

---

## v1.2.0-scale closeout audits (2026-04-19)

### `#178` memory-safety — ASan + UBSan clean PASS

Built with `scripts/build-sanitizer.sh asan+ubsan`, then ran every
suite in `tests/v1_2_edge_cases/` plus `tests/features/data_encoding_test.esk`
under `ASAN_OPTIONS=detect_leaks=0:halt_on_error=0` +
`UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=0`:

| Suite | errors | checks |
|---|---|---|
| `bug_regression_test.esk` | 0 | 57 pass |
| `agent_ffi_jit_test.esk` | 0 | 10 pass |
| `first_class_builtins_test.esk` | 0 | 21 pass |
| `collections_test.esk` | 0 | 17 pass |
| `boundary_values_test.esk` | 0 | 36 pass |
| `image_io_test.esk` | 0 | 9 pass |
| `hash_table_test.esk` | 0 | 27 pass |
| `binary_io_test.esk` | 0 | 8 pass |
| `data_encoding_test.esk` | 0 | 11 pass |

Zero AddressSanitizer / UndefinedBehaviorSanitizer reports across
**196 checks / 9 suites**. The hardening tracked in `#192` / `#193` /
`#194` under v1.2-scale shipped (arena overflow, integer overflow
in kb_persistence, path-traversal, Windows cmdline buffer, error-
propagation, ReDoS / SQLi / URL-encoding validation) hold under
sanitiser instrumentation.

### `#180` concurrency — TSan clean PASS

Built with `scripts/build-sanitizer.sh tsan`, run under
`TSAN_OPTIONS=halt_on_error=0:report_thread_leaks=0:report_signal_unsafe=0`:

| Suite | races |
|---|---|
| `bug_regression_test.esk` | 0 |
| `parallel/parallel_execute_test.esk` | 0 |
| `parallel/parallel_filter_test.esk` | 0 |
| `parallel/parallel_fold_test.esk` | 0 |
| `parallel/parallel_for_each_test.esk` | 0 |
| `parallel/futures_test.esk` | 0 |
| `v1_2_edge_cases/parallel_ad_worker_init_test.esk` | 0 |

Zero data races across the parallel-map, parallel-fold, parallel-
filter, parallel-for-each, futures, and parallel-AD-with-worker-
init paths. The per-thread arena, worker registration, and
tensor_backward thread hygiene added during v1.2 hold under TSan.

### `#181` error-propagation audit — 37/37 silent-swallow sites eliminated

The 36 sites enumerated in `#194` plus one follow-up: `runtime.cpp`
parameter-stack realloc(NULL) path in `eshkol_param_push` was
silently discarding the new binding when realloc returned NULL,
making a `parameterize` form *look* like it had taken effect while
actually retaining the old value. Now emits an explicit
`eshkol_warn` so OOM on parameter growth is observable.

### `#182` resource-management audit — subprocess pipe-leak on partial creation

`agent_subprocess.c` qllm_process_spawn / qllm_process_spawn_argv
used `||` short-circuit to create three pipes in one expression:

```c
if (pipe(stdin_pipe) != 0 || pipe(stdout_pipe) != 0 || pipe(stderr_pipe) != 0)
    return NULL;
```

When the first pipe succeeded but the second failed, the two stdin-pipe fds never got closed. This was a classical partial-success fd leak. Gated each pipe creation separately so cleanup closes exactly the fds that actually opened. This applies to both the shell-form and argv-form spawn paths.

No other file/handle sites found in the leak audit. Arena-based
allocations (cons, string, vector, tensor) are released in bulk
when the owning arena resets, so the usual C heap-leak patterns
don't apply. File-opening runtime paths already route through
qllm_process_destroy and the port-close machinery that was
hardened in #131 (tagged_value padding init).

### `#183` security surface — consolidated

The four hardening commits `#190` / `#192` / `#193` / `#195` closed
every security item surfaced by the v1.2 audits:

- Subprocess shell-string injection (`#190`).
- Python FFI derivative-method AST injection (`#191`).
- Memory-safety integer overflows across arena, KB persistence,
  image I/O (`#192`).
- Path-traversal + TOCTOU + Windows subprocess cmdline buffer
  overflow (`#193`).
- ReDoS + SQLi + URL/header CRLF injection (`#195`).

Each is retested under the ASan+UBSan run above with no new
sanitiser reports. No new security-surface items surfaced in this audit.

### `#184` deterministic execution — binary reproducibility verified

Two back-to-back full builds of the v1.2 tree produce byte-
identical `build/stdlib.bc` AND `build/eshkol-run`:

```
958f97fb0efcb3e6b6525d9b035af3ad0a1c0cad4802d5b8cf148c83b7e9a612  stdlib.bc (build 1)
958f97fb0efcb3e6b6525d9b035af3ad0a1c0cad4802d5b8cf148c83b7e9a612  stdlib.bc (build 2)
aa671c3463dd57048423b0a3ea9d4ca18b06ac65b85a9bcbcd6c17db5406a8e7  eshkol-run (build 1)
aa671c3463dd57048423b0a3ea9d4ca18b06ac65b85a9bcbcd6c17db5406a8e7  eshkol-run (build 2)
```

CMake's LLVM toolchain pipeline doesn't inject timestamps, build
paths, or uninitialised bytes into the output. `__DATE__` /
`__TIME__` / `__FILE__` macros are not used in shipping code
(only in test-harness diagnostics). Hash-map iteration orders
that affect codegen are keyed by stable strings (function names
from the AST) so `unordered_map` iteration variance does not
reach the emitted IR.

Non-determinism in *runtime* execution (`current-time`, `jiffies-per-second`, `process-id`, `random`) is user-facing and intentional. Callers that want reproducible runs can seed their own PRNG (`#173` adds explicit PRNG seeding primitives in v1.3).

## Still pending

### HIGH

- `#187`: libfuzzer harnesses per ingest point. Prerequisite for
  finding the next wave of issues that targeted audits miss.
- `#186`: 24h stress test: long-running agent + parallel-at-scale
  under ASan; verifies the overflow guards hold under sustained
  load.

### MEDIUM

- `system_builtins.c` `getenv` (USER/HOME/PATH) unchecked before
  path construction — `#193` MEDIUM.
- `system_builtins.c` `path_join` does not normalise: `../` passes
  through unchanged.
- `system_builtins.c` `mkdir_recursive` / `rmdir_recursive`: `stat`
  then operation is a classic TOCTOU; pending.

### LOW

- `system_builtins.c:880` `fcntl` file-lock non-blocking fallback
  silently proceeds on failure. Should log or return distinct sentinel.
- `system_builtins.c:236` `snprintf` strlen sum can hypothetically
  exceed PATH_MAX on malformed input. Belt-and-suspenders guard.

---

## v1.4.0-connection security hardening

Pre-release red-team hardening verified by
`tests/security/v140_redteam_regression_test.py` (`v140_redteam_regression_test`
in CTest) across native LLVM (JIT `-r` and AOT `-O2`), the bytecode VM,
`eshkol-lsp`, and `eshkol-pkg`:

| Surface | Status | Notes |
| --- | --- | --- |
| VM `is_heap_type` handle forgery & null guards | HARDENED | Rejects forged integer handles masquerading as heap pointers and guards null-pointer dereferences in `as_number_vm` (`vm_core.c`, `#839`). |
| VM bytecode, stack, heap & capability bounds | HARDENED | Enforces allocation size caps, non-integer indexing refusals, truncated UTF-8 safety, and unified capability policy enforcement across JIT, AOT, and VM (`#923`). |
| Bignum shift & type validation | HARDENED | Refuses excessive shift counts and invalid operand types without overflow or crash. |
| Built-in image codec caps (BMP/PNG/etc.) | HARDENED | Caps decoded images at 64 MP and 256 MiB; rejects crafted 54-byte `65535×65535` BMP bombs without OOM. |
| FFI hardening (PCRE2, SQLite, HTTP) | HARDENED | Hardens PCRE2 `\K` / ReDoS limits, SQLite safety boundaries, and HTTP request-target / WebSocket / header validation (`#927`). |
| Subprocess sandboxing (Linux & macOS) | HARDENED | Blocks non-native architecture syscalls in Linux seccomp + Landlock filters and tightens macOS Seatbelt confinement (`#956`). |
| Frontend macro & include DoS | HARDENED | Refuses macro billion-laughs exponential expansion and self-include cycles rapidly with deterministic diagnostics. |
| `eshkol-lsp` & `eshkol-pkg` containment | HARDENED | Fuzz-resilient JSON-RPC framing/depth/escape/URI handling in `eshkol-lsp` and manifest path-traversal rejection in `eshkol-pkg`. |

---

## Standing sanitizer gate

Any change that touches code listed in this file MUST pass
`scripts/build-sanitizer.sh asan` + the v1.2 edge-case suites before
merge. The sanitiser infrastructure was added in `#188` precisely so that any
weakening of these guards is caught early.

```
bash scripts/build-sanitizer.sh asan
(cd build-asan && ./eshkol-run -r ../tests/v1_2_edge_cases/hardening_path_test.esk)
(cd build-asan && ./eshkol-run -r ../tests/v1_2_edge_cases/testing_framework_test.esk)
(cd build-asan && ./eshkol-run -r ../tests/v1_2_edge_cases/argparse_test.esk)
(cd build-asan && ./eshkol-run -r ../tests/v1_2_edge_cases/time_api_test.esk)
(cd build-asan && ./eshkol-run -r ../tests/v1_2_edge_cases/binary_io_test.esk)
```

All five suites must report `RESULT: OK` (with `testing_framework_
test.esk`'s META self-check printing the intentional-failure diff).
