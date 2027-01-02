# Eshkol Development Roadmap

> **Release update, 2027-01-01:** `v1.4.0-connection` **SHIPPED** on
> `2026-12-16` (`c0a9b9933`). `v1.4.1-connection` is **PREPARED FOR PUBLICATION**
> (release date: Wednesday, December 23, 2026, per `tests/coverage/release_record.json`).
> See [RELEASE_NOTES.md](RELEASE_NOTES.md) and [docs/RELEASE_LADDER.md](docs/RELEASE_LADDER.md).
>
> **Historical publication note, 2026-10-19:** [v1.3.6-evolve](https://github.com/tsotchke/eshkol/releases/tag/v1.3.6-evolve)
> was published at 11:53:31 UTC from source
> `341ac812ed600fd9d27c28e9509d66ab71363947`. The dated historical snapshot
> passages below retain their archival meaning; the v1.4 integration record is
> in [the development plan](docs/design/V1_4_CONNECTION_START_2026_10_19.md).


> **This is the canonical roadmap.** It is the single source of truth for
> Eshkol's release plan. Other roadmap-shaped documents are derived
> views — they exist to answer specific questions and should not
> contradict this file:
>
> - [`docs/COMPILER_ROADMAP.md`](docs/COMPILER_ROADMAP.md) — engineering
>   detail by release line (M0–M4 task tiers), including the per-release
>   work breakdown for compiler engineers.
> - [`docs/breakdown/ROADMAP.md`](docs/breakdown/ROADMAP.md) — short
>   summary for readers in the breakdown / per-subsystem documentation
>   set.
> - [`docs/vision/FUTURE_ROADMAP.md`](docs/vision/FUTURE_ROADMAP.md) —
>   forward-looking vision and long-horizon research items.
> - [`docs/NOESIS_TRAJECTORY.md`](docs/NOESIS_TRAJECTORY.md) — the
>   Noesis-readiness view, tracked separately because Noesis has a
>   distinct downstream cadence.
> - [`docs/RELEASE_LADDER.md`](docs/RELEASE_LADDER.md) — the reconciled
>   v1.3.6 → v1.4.0 → v1.4.1 → v1.4.2 → v1.4.3 → v1.4.4 → v1.4.5 → v1.5.0
>   scope, dependency, ownership, producer, acceptance, blocker, and snapshot-status table.
> - [`docs/V14_BRANCH_PORTFOLIO.md`](docs/V14_BRANCH_PORTFOLIO.md) — the
>   searchable index of 19 audited v1.4 branch candidates, exact heads,
>   caveats, and admission gates.
> - [`docs/design/adr/0000-unified-trajectory.md`](docs/design/adr/0000-unified-trajectory.md) —
>   the 14-stage architectural ladder (v1.3.3a through v2.0) that sequences
>   the load-bearing rewrites (binding/type identity, OALR ABI v2, staged AD
>   kernels, DBSP, resident sessions) underneath the release-line features
>   tracked here. This roadmap's release lines and that ladder's stages are
>   two views of the same plan and must not diverge; see "ADR-0000 stage
>   attainment" below for the honest current-attainment reconciliation
>   between them.
> - [`docs/design/adr/0067-executable-mir-llvm-independence-and-lisp-unification.md`](docs/design/adr/0067-executable-mir-llvm-independence-and-lisp-unification.md) —
>   the canonical post-`v1.4.1-connection` architecture program uniting
>   **Executable MIR**, **LLVM Independence** (Option E: LLVM-free core/VM →
>   C11 AOT → Quickened VM + Copy-and-Patch Baseline JIT → optional out-of-process
>   LLVM `-O3` plugin), **Lisp-Family Unification** (`#lang cl`, `#lang clj`,
>   Racket `syntax-case`, Conditions & Restarts, CLOS, hybrid `region`/`shared`/`managed`
>   memory with `no-gc` guarantee), **ADR-0066** split into three parallel programs,
>   and the cross-ecosystem requirements matrix for **Noesis**, **Selene**,
>   **Eshkol Utilities** (`eshkol-pkg`, `eshkol-lsp`, SWANK/nREPL, Fieldbook,
>   PAIP/SICP/`eshkol-blc`), and **the Bridge** (`.eski`, `Eshkol::ffi`,
>   C11/Fortran/Python/WASM/ICC), sequenced across **Phases 0–11**.
>
> When any of those docs disagrees with this one, this one is correct
> and the others should be updated.

This roadmap tracks Eshkol's evolution from the **completed v1.0-foundation release** through upcoming versions that will establish Eshkol as the definitive platform for gradient-based computing and integrated AI.

### ADR-0000 stage attainment

The checked source snapshot is `34fb71417df7273aba11889091a2c2542c8eedff` (2026-09-28). ADR-0000's detailed attainment record supports **2 of 14 stages SATISFIED, 1 PARTIAL (Stage 5), and 11 NOT STARTED**. This corrects the stale `0/14, 3 partial` tally previously repeated here. The corresponding stale compiler-roadmap tally is corrected as well. See the [release ladder](docs/RELEASE_LADDER.md) for scope, gate availability, and the boundary between the v1.4.0 interface spike, the parallel v1.4.5 device runtime, and v1.5.0 native mesh work. The underlying stage evidence and limitations remain in [ADR-0000](docs/design/adr/0000-unified-trajectory.md). This reconciliation does not claim a fresh execution of its gate scripts.

> **Parallel platform program**: The internal freestanding / kernel / embedded architecture work begins during `v1.2-scale` as a mergeable infrastructure program and converges publicly at `v1.8-platform`. See [docs/platform/README.md](docs/platform/README.md) and [docs/platform/ROADMAP_ALIGNMENT.md](docs/platform/ROADMAP_ALIGNMENT.md).

---

## v1.0-foundation (2025) - COMPLETED

**Production Release Delivered**

### Completed Core Implementation
- [x] LLVM-based modular backend with 21 specialised codegen modules
- [x] Recursive descent parser with HoTT type expression support
- [x] Bidirectional type checker with gradual typing
- [x] Ownership and escape analysis for memory optimisation
- [x] Module system with dependency resolution and cycle detection
- [x] Hygienic macro system (syntax-rules)
- [x] R7RS Scheme compatibility (subset)

### Completed Automatic Differentiation
- [x] Forward-mode AD (dual numbers)
- [x] Reverse-mode AD (computational graphs)
- [x] Nested gradients (32-level tape stack)
- [x] Vector calculus operators (8 total): derivative, gradient, jacobian, hessian, divergence, curl, laplacian, directional-derivative
- [x] Polymorphic arithmetic (int64/double/dual/tensor/AD-node)

### Completed Memory Management
- [x] Arena allocation with OALR (Ownership-Aware Lexical Regions)
- [x] Escape analysis (stack/region/shared allocation decisions)
- [x] with-region syntax for lexical memory scopes
- [x] Ownership tracking (owned, moved, borrowed states)
- [x] Zero garbage collection - fully deterministic

### Completed Data Structures
- [x] 16-byte tagged values with consolidated types
- [x] 32-byte cons cells supporting mixed-type lists
- [x] N-dimensional tensors with autodiff integration
- [x] Hash tables (FNV-1a hashing, open addressing)
- [x] Heterogeneous vectors
- [x] Exception handling (guard/raise)

### Completed Standard Library
- [x] 60+ list operations
- [x] 30+ string utilities
- [x] Functional programming (compose, curry, flip)
- [x] JSON/CSV/Base64 support
- [x] Math library (linear algebra, numerical methods, statistics)

### Completed Development Tools
- [x] Interactive REPL with LLVM ORC JIT
- [x] Standalone compiler (eshkol-run)
- [x] Library compilation mode
- [x] Comprehensive test suite (430+ files)
- [x] CMake build system
- [x] Docker containers

---

## v1.1-accelerate (Q1 2026) - COMPLETED

**Focus:** Performance acceleration through XLA, SIMD, and parallelism

### XLA Backend Integration
Earned in full by **v1.4.5-accelerate**, whose device runtime carries these items onto accelerator silicon through PJRT. The compile pipeline below is what that stage builds on.

- [x] XLA type system and codegen infrastructure
- [x] XLA fusion for tensor operation chains
- [x] Automatic kernel generation
- [x] CPU/GPU code generation from single source
- [x] JIT compilation for dynamic shapes

### SIMD Vectorization
- [x] SSE/AVX/NEON instruction generation
- [x] Loop vectorisation for tensor operations
- [x] Memory alignment optimisation
- [x] Platform-specific tuning

### Concurrency Primitives
- [x] `parallel-map` for data parallelism
- [x] `parallel-fold` for parallel reduction
- [x] `future` for asynchronous computation
- [x] Work-stealing thread pool scheduler
- [x] Thread-safe memory management

### Extended Math Library
- [x] Complex numbers with autodiff
- [x] FFT/IFFT operations
- [x] Signal processing filters
- [x] Statistical distributions
- [x] Optimisation algorithms (L-BFGS, conjugate gradient)

### Arbitrary-Precision Arithmetic (Added)
- [x] Bignum (arbitrary-precision integers) — full R7RS compliance
- [x] Rational numbers (exact fractions)
- [x] Overflow detection and automatic promotion (int64 → bignum)
- [x] Bignum demotion (normalise back to int64 when possible)
- [x] Bitwise operations on bignums (two's complement semantics)
- [x] All arithmetic, comparison, predicate, equality ops for bignums

### Consciousness Engine (Added)
- [x] Logic programming primitives (unification, substitutions, knowledge base)
- [x] Active inference engine (factor graphs, belief propagation, free energy)
- [x] Global workspace theory implementation (modules, softmax competition)
- [x] 22 builtin operations for logic, inference, and workspace

### R7RS Compliance Extensions (Added)
- [x] call/cc and dynamic-wind
- [x] guard/raise exception handling
- [x] Bytevectors
- [x] let-syntax / syntax-rules hygienic macros
- [x] Tail call optimisation validation
- [x] Symbol operations
- [x] `(load "path")` R7RS file loading support

### Dual Backend Architecture (Added)
- [x] Bytecode VM — 63-opcode register+stack interpreter with 250+ native call IDs
- [x] ESKB binary format — section-based bytecode container with CRC32
- [x] `-B` flag for bytecode emission from eshkol-run
- [x] VM compiler integration — eshkol_vm.c linked into compiler build
- [x] Weight matrix transformer — programs as neural network weights (126/126 inline, 123/123 traced, 3-way verified)
- [x] qLLM bridge — Eshkol↔qLLM tensor conversion with AD integration *(design-era claim; the implementation landed in v1.3.4-evolve, #386/#392 — see below)*

### GPU Acceleration (Added)
- [x] Metal SF64/DF64/F32/FP24/FP53 precision tiers
- [x] Ozaki-II CRT-based exact matrix multiplication
- [x] CUDA backend with cuBLAS
- [x] Cost-model dispatch (SIMD → cBLAS → GPU)
- [x] Occupancy-aware kernel configuration

### Signal Processing (Added)
- [x] FFT/IFFT (Cooley-Tukey radix-2)
- [x] Window functions (Hamming, Hann, Blackman, Kaiser)
- [x] FIR/IIR filters
- [x] Butterworth filter design (lowpass, highpass, bandpass)

### Web Platform (Added)
- [x] WebAssembly compilation target
- [x] Browser-based REPL (web/)
- [x] JavaScript interop

### v1.1.12 Additions (April 2026)
- [x] Production bytecode VM (555+ builtins, 176/176 tests)
- [x] Forward-mode AD in bytecode VM (dual number propagation through all opcodes)
- [x] eshkol.ai website written in Eshkol, compiled to WASM (8 pages, browser REPL)
- [x] Interactive documentation with runnable code examples
- [x] GitHub Pages deployment workflow
- [x] R7RS control flow in VM: call/cc, guard/raise, dynamic-wind, values
- [x] Exact arithmetic in VM: rational literals, +nan.0/+inf.0/-inf.0

### v1.1.13 Additions (April 2026)
- [x] Native Windows ARM64 build path (VS 2022 + ClangCL + LLVM 21 aarch64 SDK)
- [x] 16-lane release matrix (linux/macos/windows × x64/arm64 × lite/xla/cuda)
- [x] Per-arch LLVM SDK caching on Windows runners
- [x] Two critical VM closure bug fixes (named-let nested closure PC offset, native 252 upvalue relay)
- [x] Windows setjmp hardening: x64 frameaddress, ARM64 sponentry, dynamic jmp_buf sizing
- [x] Runtime symbol renames (eshkol_fopen, eshkol_access, eshkol_remove, etc.) for MSVC POSIX shim disambiguation
- [x] Codegen fatal error flag — fail hard on undefined functions instead of generating runtime stubs
- [x] Mobile-responsive website (hamburger nav, internal scroll for code blocks, table responsiveness)
- [x] Browser REPL error display for invalid input
- [x] Consciousness engine in VM: KB pattern matching, factor graphs, workspace
- [x] Top-level mutual recursion via letrec-style group compilation

### Windows Platform Support (Added)
- [x] Native Windows build via MSYS2/MinGW64 (PR #9, mattneel)
- [x] UTF-8-safe REPL console output
- [x] Platform runtime abstraction layer

---

## Architecture Dependency Chain

```
v1.1 (COMPLETE)
 ├─ Consciousness engine (logic + inference + workspace)
 ├─ XLA/GPU backend
 ├─ Bytecode VM (production)
 ├─ Continuations + exact arithmetic
 └─ Web platform (WASM)
       │
v1.2 ──┤ Model serialization (requires tensors from v1.1)
       ├ Python bindings (requires stable API from v1.1)
       └ Per-thread arenas (requires OALR from v1.0)
             │
v1.3 ────────┤ R7RS library system (requires module system from v1.0)
             ├ String interpolation (parser extension)
             └ PGO (requires stable codegen from v1.1+)
                   │
v1.4 ──────────────┤ TCP/UDP + TLS (requires per-thread arenas from v1.2)
                   ├ Event loop (requires non-blocking I/O)
                   └ Linear resource types (requires HoTT from v1.0)
                         │
v1.5 ────────────────────┤ Symbol embeddings (requires tensors + KB from v1.1)
                         ├ Differentiable logic (requires AD + logic from v1.1)
                         └ LSTM/GRU (requires tensor backprop from v1.1)
                               │
v1.6 ──────────────────────────┤ Backward chaining (requires logic from v1.1)
                               ├ Knowledge graphs (requires KB + embeddings from v1.5)
                               └ Constraint solving (requires logic engine)
                                     │
v1.7 ────────────────────────────────┤ Neural-guided search (requires v1.5 bridge)
                                     ├ GNN (requires graph + tensor ops)
                                     └ Program synthesis (requires type system)
                                           │
v1.8 ──────────────────────────────────────┤ Windowing + event system (requires v1.4 I/O)
                                           ├ Real-time audio (requires signal from v1.1)
                                           └ Embedded targets (requires bare-metal LLVM)
                                                 │
v1.9 ────────────────────────────────────────────┤ Linear dependent types (requires HoTT)
                                                 ├ Effect types (requires type checker)
                                                 └ Algebraic effects (requires continuations)
                                                       │
v2.0 ──────────────────────────────────────────────────┤ Quantum types (requires linear dep types)
                                                       ├ Quantum gates + measurement
                                                       ├ Hybrid VQE/QAOA (requires AD + quantum)
                                                       └ Formal verification (requires dep types)
```

**Arbitrary-order AD (Taylor-tower) track — SHIPPED ahead of schedule:** the
campaign was originally planned to be threaded through the version themes
above as enabling substrate spread from v1.3.1 through v2.0 (P1 in v1.3.1,
P2/P3 in v1.3.2, P4/P6/P11 in v1.4, P5/P7/P9 in v1.5, P10 bridging v1.5-v1.7,
P12 in v1.6, P8 in v2.0). Instead, **all 13 phases (P0-P12) shipped complete
on the LLVM backend in v1.3.0-evolve** — see [CHANGELOG.md](CHANGELOG.md) and
[`docs/AD_CAMPAIGN.md`](docs/AD_CAMPAIGN.md) for the as-shipped detail. The
version rows below still show the original staging plan for historical
context; treat the AD line item in each as already delivered on LLVM.
**Engine qualifier added 2026-08-25 (conformity audit item a5):** of the ten
named operators, only two (`taylor`, `derivative-n`) are compiler builtins;
the other eight (`mixed-partial`, `gradient-n`, `taylor-model`, `tm-range`,
`tm-eval`, `taylor-ode-solve`, `taylor-root`, `sparse-hessian`) are Eshkol
library code in `lib/core/ad/*.esk` bottoming out in `derivative-n` — real,
but not compiler-level. *(Closed in v1.4.0-connection: both `op:DERIVATIVE_N`
and `op:TAYLOR` are now `vm-supported` in `tests/vm_parity/PARITY.tsv`.)*

---

## v1.2-scale (May 2026) - SHIPPED

**Focus:** Get models into production. Save them, load them, deploy them, and stop being surprised by edge cases.

- [x] Model serialisation (`.eshkol-model` ESKB-extended binary format)
- [x] Stable C FFI header + Python bindings (pybind11; numpy zero-copy)
- [x] Per-thread arenas (safe concurrent memory allocation)
- [x] Deep recursion: 512 MB main-thread stack on Darwin/Linux/Windows
      (linker flags wired into both single-step and compiled-files
      link paths); 100K-frame recursion-depth check with typed
      exception
- [x] Image I/O (PNG/JPEG/WebP/BMP read/write/resize) — backed by
      native platform/system codec APIs (ImageIO/CoreGraphics on
      macOS, system libpng/libjpeg/libwebp on Linux, GDI+ on
      Windows) so the active backend no longer depends on vendored
      third-party media decoders
- [x] CSV/DataFrame (tabular data loading for ML pipelines)
- [x] Improved error messages with file:line:col + caret underlines
      (preserves newlines in stripped comments + cumulative file-line
      tracking across `parse_next_ast` calls; 5-case regression suite)
- [x] Terminal plotting (`sparkline`, `bar-chart` in pure Eshkol stdlib)
- [x] Codegen modularisation: the v1.2 split reduced the tensor codegen monolith by 94% across 13 focused per-domain files. `tensor_codegen.cpp` is 2,111 lines in the current source tree. The file grew with subsequent feature work. The 94% reduction was a point-in-time measurement, not an invariant. The remaining `llvm_codegen.cpp` extractions are complete. The `EshkolLLVMCodeGen` class contract is exposed in `inc/eshkol/backend/llvm_codegen.h`. Module initialisation, builtin-factory, and REPL-resolution implementations are in `module_init_codegen.cpp`, `builtin_factory_codegen.cpp`, and `repl_resolution_codegen.cpp`.
- [x] v1.2 edge-case + security regression suite (62 tests) wired into
      `run_all_tests.sh` and a new `linux-x64-asan-ubsan` CI lane.
      Includes 3 shell-style tests for compile-time diagnostics.
- [x] Tagged release artefact contract: the GitHub release workflow
      validates the full 16-asset platform matrix before publishing
      (Linux x64/ARM64 lite/XLA/CUDA, macOS arm64/x64 lite/XLA,
      Windows x64/ARM64 lite/XLA/CUDA) and emits `SHA256SUMS.txt`;
      published as the `v1.2.3-scale` packaging closeout.
- [x] Stdlib correctness: user `(define (foo …))` after `(require
      stdlib)` cleanly shadows stdlib's `foo` at link time
      (LinkOnceODR linkage on stdlib functions) and at call-site
      lowering (variadic-info hygiene clears stale entries on
      redefine).
- [x] `--wasm` is self-contained: WASM emit no longer falls through
      to native clang++ link.
- [x] AD scalar derivative on inline lambdas: `(derivative
      (lambda (x) …) point)` inside a wrapper function correctly
      flows through the runtime closure dispatch.  AD value-typed
      captures pass LLVM IR verification when capturing
      function-parameter `tagged_value` Arguments.
- [x] M1 stdlib finalised: `core.json_schema` (Draft 7 subset),
      reflection (`procedure-arity`, `record-fields`, `describe`),
      memoisation/LRU, PRNG seeding + deterministic replay, lazy
      streams (SRFI 41), time API (ISO-8601), regex capture groups,
      CLI argument parser, structured logging (JSON-L),
      Prometheus metrics, extra AD ops
      (atan2 / asin / acos / softmax / gelu / silu / sinh / cosh),
      priority queues / sets / deques.
- [x] Hardening: subprocess shell-injection fix (CRITICAL), Python
      FFI AST-injection fix (CRITICAL), 3 integer-overflow guards
      (HIGH), 4 path-traversal/TOCTOU/Windows-buffer fixes (HIGH),
      36 silent-swallow sites surfaced (HIGH), ReDoS protection +
      SQL-injection guards + URL validator (MEDIUM).

---

## v1.3.0-evolve (July 2026) - SHIPPED

**Focus:** Make the language a joy to use day-to-day, and it grew into much more: a full arbitrary-order automatic-differentiation system.

- [x] Full R7RS library system: `define-library` exports work end-to-end;
      `(rename (m) (a b))` import works. `(prefix (m) p-)` also works as
      bare prefix over the module's whole export list, via a deferred
      alias-emission path in `lib/frontend/parser.cpp` (and its extracted
      `parser_*.inc` modules) and `exe/eshkol-run.cpp` — corrected 2026-08-25
      from "requires an explicit `only`/`rename` clause" (conformity audit item
      a4; the doc was stale in the safe direction — the capability had already
      shipped).
- [x] String interpolation (`~{expr}` within strings)
- [x] Named keyword arguments (`(f #:key value)`)
- [x] Pattern matching in `let` bindings (destructuring `let-match`)
- [~] Profile-guided optimisation: the build-time scaffold landed. `cmake -DESHKOL_PGO=generate` instruments, `-DESHKOL_PGO=use -DESHKOL_PGO_PROFILE=<merged.profdata>` consumes. Workload selection + canonical merge step (the "what do we train on?" side) is the remaining gap; the codegen-side machinery is ready.
- [ ] Whole-program optimisation (cross-module inlining and dead code elimination)
- [x] **Native media handling, no vendoring**: image I/O uses native
      platform/system codec APIs (ImageIO/CoreGraphics on macOS,
      system libpng/libjpeg/libwebp on Linux, GDI+ on Windows).
      Going forward the project does not vendor third-party media
      decoders.
- [x] AD second-operand (`input2`) gradient plumbing covers every tensor op: `tensor-matmul`, `conv2d`, `batch-norm`, `layer-norm`, and `scaled-dot-attention`. Each op's AD forward path unrolls into the scalar reverse-mode graph (`recordADNodeBinary`). Gradients flow to the second differentiable operand (matmul kernel, conv2d kernel, norm gamma, attention K/V) with no monolithic tape node left with a null `input2`. The finite-difference AD oracle `tests/v1_3_edge_cases/ad_input2_test.esk` and smoke probes `ad_input2_conv2d_grad_works` / `ad_input2_batchnorm_grad_works` / `ad_input2_layernorm_grad_works` / `ad_input2_attention_grad_works` (JIT `-r` and AOT) verify this end-to-end. They compare the AD gradient to central finite differences at tight tolerance.
- [x] **Arbitrary-order AD Taylor-tower campaign — fully delivered, all 13 phases (P0-P12), well ahead of the original P1-only-in-v1.3 plan below**: runtime tower + `taylor`/`derivative-n` (P1); no-heap compile-time-K monomorphisation (P2); JET8-subsumption analysis (P3); GUW arbitrary-order multivariate mixed partials, `mixed-partial`/`gradient-n` (P4); reverse-over-Taylor (P5); exact bignum/rational coefficient towers (P6); tensor-valued towers through `matmul`/`conv2d` (P7); validated Taylor models with interval-remainder bounds, `taylor-model` (P8); differentiable control flow (P9); checkpointed high-order reverse-mode (P10); tower-based user numerics, `taylor-ode-solve`/`taylor-root` (P11); sparse high-order tensors, `sparse-hessian` (P12). See [CHANGELOG.md](CHANGELOG.md), the [Automatic Differentiation guide](docs/guide/AUTOMATIC_DIFFERENTIATION.md), and `docs/AD_CAMPAIGN.md`. This closes ESH-0118 and supersedes the P1-v1.3.1 / P2-P3-v1.3.2 staging plan below. P4 through P12, originally spread across v1.4 through v2.0 in the Architecture Dependency Chain, shipped complete in this release instead.
- [x] **Full R7RS conformance on the portable corpus**: a new
      reference-Scheme differential oracle (P7a) reached 34/34 (100%) AGREE
      vs. chibi-scheme 0.12.0 on its 34-program corpus, fixing `apply` with
      leading arguments, multi-vector `vector-map`, quasiquoted vectors,
      `cond`/`case` `=>`, allocating `vector-copy` (incl. `#(...)` literals),
      the `error-object` family, `write` escaping, nested `syntax-rules`
      ellipsis, and 2-arg `substring` along the way.
- [x] **Robustness hardening**: proper mutual-tail-call TCO (AArch64),
      named-let TCO in every tail position (incl. through `guard`), the
      closure-capture ceiling raised 16→64, automatic per-iteration arena
      reclamation for bounded-RSS long-running loops, a shutdown-teardown
      race fix, a deep-recursion `SIGILL`-with-no-diagnostic fix, and
      transitive-dependency AOT/JIT cache invalidation.
- [x] **Permanent adversarial-testing infrastructure**: differential
      harness+fuzzer (P1), feature-pair edge matrix (P2), AD
      finite-difference oracle (P3), stress harness (P4), VM parity ratchet
      (P5), six depth-parametric sweep families (P6), and external oracles —
      reference-Scheme differential, sanitizer fuzzing, metamorphic-law
      checking (P7) — all wired into the ICC readiness oracle. See
      `docs/TESTING.md`.

The original v1.3.1/v1.3.2 staging plan for reference (superseded — all landed in v1.3.0-evolve) defines P1 runtime `derivative^n` as closing ESH-0118. P2 compile-time-K monomorphisation and P3 JET8 subsumption are gated by `ad-depth` and `mono-equiv`.

---

## Development workstreams (v1.3.5 → v2.0)

**Re-dated 2026-08-24 (maintainer ruling R1, executed), re-staged 2026-09-10.** Every date from v1.4 onward in the roadmap published before 2026-08-24 was stale. Some had already slipped, and the rest were not going to be hit at measured velocity (the v1.3.1→v1.3.4 line averaged roughly five weeks per point release, including hardening waves). The ladder below is dated to what the shipped velocity supports, with v2.0 at **~Q4 2028**.

The 2026-09-10 re-staging set **v1.4.0-connection to 2026-10-15**, **v1.4.1 to 2026-11-06**, and **v1.5.0-intelligence to 2026-12-05**. The owner has since required publication order v1.4.0 → v1.4.1 → v1.4.5 → v1.5.0. Accelerator development may run in parallel, but v1.4.5 must publish before v1.5.0. The old v1.4.5 Q1 2027 target conflicts with the old v1.5.0 Dec 5, 2026 target. Both release windows therefore require a joint rebaseline. Do not treat either date as current. If v1.4.5 device gates are not ready, v1.5.0 slides. The per-version sections and Release Timeline table follow that mandatory publication sequence. The DBSP incremental-dataflow spine (W1) continues from v1.5 to v2.0 as one milestone per release.

Every release from v1.3.5 forward ships work from some mix of six standing
workstreams rather than a single theme:

- **W1 — Resident/DBSP spine.** `core.dbsp` incremental dataflow (shipped as
  a first slice in v1.3.3-evolve) is the spine that runs continuously from
  v1.5.0 to v2.0, one milestone per release rather than a single drop:
  `core.dbsp` GA at v1.5.0; circuits plus resident A/B sessions with a hard
  steady-state bound at v1.5.1; traces and the staged scratch plan at v1.6.1;
  recursive IVM and the staged optimizer at v1.7.0; `core.memory` as a Z-set
  with resident recurrent AD at v1.8.0; the resident-agent circuit pilot at
  v1.8.1; `IncrementalizePass` as a compiler pass at v1.9.0; and the unified
  `differentiate` primitive (`numeric` and `incremental` interpretations over
  the closed world) at v2.0.
- **W2 — Assurance.** The ADR-0010 gap ledger (A1-A13) closes on a
  per-version schedule, plus the adversarial-capability ramp: harness CI
  lanes, oracle/ledger schema checks, a documentation-truth ratchet, a SymPy
  external oracle, and a machine-checked-invariants track that begins with a
  Taylor-tower semantics proof sketch.
- **W3 — Performance.** Public, third-party-runnable benchmarks on Eshkol's
  own axes (exact-AD cost curves, flat-RSS resident loops) from v1.3.5
  onward, building toward native PGO (v1.5.0), a staged dense graph
  (v1.6.x), closed-world whole-program optimisation (v1.8.1), and
  training-grade performance gates at v2.0 (>=80% of vendor-BLAS on
  GEMM-dominated staged throughput, 10k steps with no recompile, zero
  post-warmup allocations).
- **W4 — Codebase health.** One monolithic file decomposed per release
  behind a parity gate (`vm_run.c`, then `runtime_regions.cpp`, then
  `bignum.cpp`, then `vm_geometric.c`), shell-hardening, dead-code
  liveness sweeps, and a single semantic-tooling core underneath the
  compiler's own dev tools.
- **W5 — Interop & adoption.** The locked 2026-08-20 interop-first sequence covers boundary exactness across the Python/NumPy edge, a silent-demotion CI gate, benchmarks on Eshkol's own axes, and a definition-of-done rule for every new AD/quantum feature (an external-oracle case plus a Python one-liner). ONNX/StableHLO export ships only once there is a training win worth exporting, not on a fixed date. **Amended negatives:** no chasing SciPy API parity, no ResNet/float64-training gates as an adoption bar; distributed computing is explicitly *not* one of these negatives (see W6).
- **W6 — Distributed computing (maintainer ruling 2026-08-20; two tiers).**
  Promoted to a first-class workstream, not an on-demand item. Eshkol
  already emits StableHLO and compiles/executes through XLA
  (`lib/backend/xla/`), but only single-device today — no PJRT, no
  sharding, no replicas in-tree. The thesis is differentiated, not
  parity-chasing: deterministic, exact, bitwise-reproducible distributed
  computing, with raw throughput kept honest by delegating to vendor
  collectives and vendor GEMM rather than rebuilding them.
  - **Tier 1 — scale (ride XLA).** The work is to become a PJRT client. Sharding annotations are added to the staged dense graph. This lets XLA's GSPMD partitioning, collectives, and multi-host machinery carry Eshkol at XLA-class distributed throughput on GPU/TPU clusters. It is bridge work, not runtime build-out.
  - **Tier 2 — truth (native mesh).** Exact-accumulation deterministic allreduce (i128/fixed-point), multi-node bit-identity as a mesh-CI parity gate (node count as a 4th parity axis), typed communication over the v1.4.0 sockets, no-GC tail latency. These features are structurally unavailable to a pure-XLA client, since XLA re-associates reductions by design.
  - One workload dials between the two tiers (fast vs. exact) — "exactness
    is an axis," applied to distribution. Staging: v1.4.0 PJRT client spike
    + XLA multi-device single-host; native collectives over v1.4.0 sockets
    remain provisionally in v1.4.0 pending owner R7 ruling. v1.5.0 separately
    carries Tier-1 data-parallel + Tier-2 native-mesh bit-identity gate; v1.6.x
    sharding annotations on the staged dense graph -> GSPMD multi-host +
    distributed DBSP; v1.8.x fault tolerance/elasticity; v2.0 gates per
    tier (Tier 1 >=85% scaling efficiency at 8 devices; Tier 2
    bit-identical gradients at any node count, zero post-warmup
    allocations per rank).

---

## v1.3.6-evolve — runtime updates - SHIPPED (2026-10-19)

Shipped Monday, October 19, 2026 ([v1.3.6-evolve](https://github.com/tsotchke/eshkol/releases/tag/v1.3.6-evolve), source `341ac812ed600fd9d27c28e9509d66ab71363947`). Its [source-bound preparation](https://github.com/tsotchke/eshkol/actions/runs/38161249190) passed all 819 configured CTest cases and all 411 VM parity cases. The release includes shared native REPL input across line-editing backends, required native image I/O in release builds, certified mixed exact/inexact interval conversion, and the confirmed AOT loop memory updates. Experimental features remained in the separate integration build. The per-change record is the `[1.3.6-evolve]` section of [CHANGELOG.md](CHANGELOG.md). The conditional scope it started from is in the [release ladder](docs/RELEASE_LADDER.md).

**Flagship: the mathematics examples are documented as what they establish —
SHIPPED (#742).** `docs/examples/catalogue.json` covers all 67 example programs,
46 of them mathematics programs, with algorithm, arithmetic, executable checks,
prerequisites and limits, and generates [docs/EXAMPLES.md](docs/EXAMPLES.md) and
[docs/MATHEMATICS_EXAMPLES.md](docs/MATHEMATICS_EXAMPLES.md). Each entry states
whether its verdict is an exact finite construction, a bilinear or polynomial
identity certificate, a finite formal expansion or a numerical comparison. The
public AI-derived witnesses (the Jacobian-conjecture counterexample, AlphaTensor
rank-23 and rank-47 over F₂, the FunSearch 512-cap in AG(8,3)) are narrated in
[docs/AI_MATHEMATICS_EXAMPLES.md](docs/AI_MATHEMATICS_EXAMPLES.md), and the
twelve Navier–Stokes programs (14 criteria, 28 native JIT/AOT CTest entries) in
[docs/NAVIER_STOKES_EXAMPLES.md](docs/NAVIER_STOKES_EXAMPLES.md). The advanced
mathematics press copy (#726) states the limits of each example.

- [x] Mixed exact/inexact rigorous interval arithmetic preserves containment;
      indeterminate non-finite endpoints fail closed (#727)
- [x] AOT per-iteration RSS bounded for named-let exit, a discarded numeric
      tensor and direct literal `tensor-dot`, with the original million-iteration
      report as a regression fixture (#729, #735)
- [x] Package contract documented: binary packages support generated-program
      runtime linkage; compiler embedding requires a source build, and the
      packaged embedding SDK stays a v1.4.1 deliverable (#729)
- [x] Constructor and handler allocation failures checked, with scoped
      failure injection and IR controls (#721)
- [x] Hosted ESKM v2 available as a doubly gated experiment; ESKM v1 remains
      the validated default (#722)
- [x] Native executable `main` signature checked; nullary file-JIT entries keep
      their identity (#724)
- [x] Shared native REPL input across line-editing backends; native image I/O
      required for release builds (#737)
- [x] cuBLAS loaded only when GPU GEMM needs it (#740)
- [x] Exact numeric browser runtime; site startup restored (#744)
- [x] SHA-256/HMAC over complete UTF-8 inputs; closed output-string ports
      release their buffers and registry slots (#748)
- [x] Outside-contributor ARM64 CUDA tooling integrated; AOT linking keeps the
      configured C++ driver name (#732, #750)
- [x] Publication bound to complete source-bound measurements; coverage and
      full measurements run as separate bounded steps (#742, #743, #746, #749)

## v1.3.5-evolve — the consolidation release - SHIPPED

Shipped on September 22, 2026. The release includes the integrated callee-identity, type-precision and ICC-invariant hardening. Its platform matrix, test suites, VM and engine parity, language-surface coverage, package checks and ICC readiness are regenerated by the Release workflow at the tagged commit. The measured record is the "Final verification" section of [RELEASE_NOTES.md](RELEASE_NOTES.md).

**Flagship: the parser has no recursion budget — SHIPPED.** Recursive descent
is replaced by an explicit continuation stack: a child parse suspends into a
heap-allocated coroutine frame and is resumed through a linked list, so native
stack consumption is independent of grammar nesting and stays independent in an
unoptimized build. The type checker's `synthesize` and the code generator's
`codegenAST -> codegenOperation -> codegenCall -> codegenArithmetic` chain run
on the same driver. Two gates hold the line on Linux x64 and macOS ARM64:
16,000 levels of nesting on an 8 MiB pthread stack under an 8 MiB process
resource limit, and 16,000 nested additions through JIT and AOT with both the
soft and hard process stack limits fixed at 8 MiB.

**Also flagship: the VM OALR Stage-1 evacuator port (SW-14 ruling), SHIPPED
(#461).** The full heap-tag space is deep-walked on the bytecode VM (a
compile-time-checked 33-wide table over the 28 `HeapType` members plus the
manifold-tag macros and unassigned slots), with poison and flat-RSS validation,
so `with-region` reclaims on the VM the way it already does on native codegen.
Measured on this release cut: peak RSS **33 MB at 1,000 iterations, 34 MB at
4,000 and 34 MB at 16,000**, against **304 MB** for the identical program on
the identical binary with the evacuator disabled and **125 MB** for the
unwrapped control — see
[docs/breakdown/RUNTIME_CONFIGURATION.md](docs/breakdown/RUNTIME_CONFIGURATION.md#bytecode-vm-region-reclamation).
The user-reachable region **handle** surface (`region-open`/`region-close`)
remains bookkeeping-only on the VM (Stage-2, not yet scheduled to a
release).

- Interop wave 1: **H1 NumPy capsule-lifetime fix, SHIPPED (#458).** The Python bindings' zero-copy tensor array now holds a strong reference to its owning `Context` via its NumPy capsule, so the array stays valid past the `Context` object's own lifetime (closed `.icc/silent-wrong-ledger.yaml` SW-44). See [docs/reference/bindings/python.md](docs/reference/bindings/python.md). The separate exactness-across-the-Python-boundary design doc remains a v1.4.0-connection item (implementation, not this fix).
- AD: SW-05 forward-over-reverse; ESH-0101 (native stack guard coverage for
  top-level `define`d self-recursive functions, closed by the hard gate in
  `scripts/run_stack_overflow_diagnostic.sh` — see KNOWN_ISSUES.md); **The P6/P11 re-verification is DONE**
  and no longer carried: the exact-coefficient tier (P6) and the
  reverse-over-Taylor seed tangent (P5) — the two waves that rewrote the same
  tower-extraction point from opposite directions and so had to be layered by
  hand rather than union-merged — now pass **together, in one run**, along
  with the base tower (P1), the monomorphized tower held bit-identical to it
  (P2), the tower user-numerics (P11) and the exact tower's region-escape
  deep-walk, in **both** the JIT and the AOT lane. The pass found that the
  jointness had never been *gated*: four of the twelve registrations did not
  exist — `taylor_tower` and `taylor_tower_mono` were executed by nothing at
  all, and `reverse_over_taylor` and `taylor_numerics` had a JIT lane only,
  though both files' headers assert they run identically under `-r` and AOT.
  They are now one CTest group, `taylor_tower_exactness_gate`, with a member
  floor so the group cannot shrink back to a subset and stay green, and every
  suite in it carries a count ratchet rather than a bare "0 failed" — which a
  run that executed nothing satisfies.
- Correctness debt: the `(or X null)` miscompile lineage (#229), the REPL
  no-return verifier (#244), and an `ArithmeticCodegen::mod` srem-vs-modulo
  audit.
- Assurance (W2, ADR-0010 v1.3.5 set): CI lanes for previously-unwired
  harnesses, oracle/ledger schema checks in CI (`completion-oracles.yaml`
  parse + ID-uniqueness), a self-verdict scanner, build fingerprints, and
  ICC adversarial eval scenarios (dirty worktrees, stale artefacts,
  model-server outage, disk pressure, failed gates).
- Performance (W3): benchmarks-on-our-axes wave 1, published and
  reproducible (exact-AD cost curves; flat-RSS resident loops).
- Codebase (W4) applies a docs-only CI-context fix and re-pins KNOWN_ISSUES version targets. This ROADMAP re-dated the schedule. The `vm_run.c` decomposition did NOT ship and carries to v1.4.0. The file grew from 2,002 lines at the v1.3.4 cut to 2,163 at the v1.3.5 cut.

Also shipped in this release, beyond the plan above:

- **Dense tensor autodifferentiation executes (ledger SW-48, COMPLETE).** `matmul`, `tensor-sum` and `tensor-mean` each record exactly one dense AD node. The reverse pass discriminates on `tensor_value` *or* `tensor_gradient`. A registry row bridges scalarised operands by identity scatter, which is why the scalar and dense lowerings agree byte-for-byte rather than closely.
- **`(tensor-apply tensor callable)` calls the callable, not the name** is gated across four engines (LLVM JIT at O0, LLVM AOT at O2, VM source execution, emitted ESKB) and each reports all 31 ordered assertions.
- **Continuations are multi-shot on all three engines** (#491), safe across a
  resumed `with-region`, with `dynamic-wind` rerooting per R7RS 6.10.
- **Certified enclosures**: `core.ad.rigorous_interval` and
  `core.ad.rigorous_taylor_models` under an explicit `rigorous?` flag, with
  `fl-next-up` / `fl-next-down` carrying `nextafter` into both engines.
- **One constant-curvature geometry implementation**: the qLLM bridge calls
  the shared `riemannian_core.h` primitives, with reverse rules derived from
  the shared scaled forward, witnessed against binary128 across a 1,067-binade
  sweep (#498, #499, SW-65).
- **ESKM v1 is the validated default for public tensor and model saves**, with
  atomic same-directory-rename publication, a deterministic fuzz gate, a
  compatibility corpus and a four-engine cross-reader matrix.
- **Compiler assurance measured against deliberate mutations**: the closed-enum
  gate run twelve times in an isolated source projection at three mutation
  doses, plus a public-API linkage gate covering 104 exported prototypes, each
  run writing an evidence receipt.
- **The exact tower closes several remaining gaps**: exact `sqrt` and `expt`
  over the rationals, exact elements preserved in flat numeric vector
  literals, and `core.exact_linalg` (multiply, transpose, fraction-free
  determinant, solve, inverse, rank, nullspace) over the scalar exact tower.
- **Every callable builtin is a first-class value on both engines** across 586
  more names, and a variadic builtin used as a value answers what the name
  answers in operator position.
- **A machine-consumable REPL protocol**: EREPL v1 JSON requests answered with
  `EREPL/1 {...}` response lines, with `tools/erepl_client.py` wired into CTest.
- **The same binary64 arithmetic on every engine**: floating-point contraction
  is off in every translation unit and in the WASM differential's Emscripten
  invocation.
- **Compiles against LLVM 18 through 24** through one compatibility layer.
- **Exact-coefficient Taylor (P6) and tower user-numerics (P11) are gated
  together** in one CTest group, `taylor_tower_exactness_gate`, in both the JIT
  and AOT lanes, with a member floor and per-suite count ratchets.
- Compile-time-fatal linear `Qubit` enforcement on both engines (#471); exact
  VM `divergence`/`curl` behind a structural carrier gate (#487); mutual tail
  recursion in every tail-position spelling plus the tail-transfer dispatcher
  for differing arities and non-AArch64 targets (#478, #483); R7RS 7.1.1
  vertical-line symbols (#462); `gensym` on every engine (#491); ADR-0000
  Stage 1 phase A NodeId/SourceSpan substrate (#476) and OALR ABI v2 phase A
  (#478); object-ABI stages 0-2 — inventory, layout pin, mixed-link guard and
  the ratchet over 1,303 scanned sites (#488, ADR-0012); a canonical
  `FindEshkol.cmake` and the packaged link contract (#496); the GPU
  correctness gate made falsifiable (#501); and the Navier-Stokes
  mechanisation design note with its four executable companion programs and
  the `core.pde.ns-residual` / `core.symbolic` residual oracle.

Carried to v1.4.0, NOT SHIPPED in v1.3.5: the `vm_run.c` decomposition, SW-05
forward-over-reverse, and the ESH-0101 recursion-depth guard coverage for
top-level `define`d functions.

### v1.3.5 follow-ups — the first items after the tag

Ordered. These are v1.3.5-line items, not v1.4 features:

1. **CUDA 13 default GPU configure (#606).** A default GPU configure against
   CUDA 13 fails on the removed `compute_72` architecture. This is the first
   follow-up after the tag.
2. **CI runner capacity: sanitizer build parallelism.** The sanitizer lanes exceed their runner's build budget at the current link width. The build parallelism has to be bounded for the lane rather than the lane dropped.
3. **CI runner capacity: Windows per-suite compile budgets.** The larger standard library pushes individual Windows suites past their per-suite compile budget. These budgets are re-derived against the shipped stdlib size.

---

## v1.4.0-connection — the systems profile (target: 2026-10-15) - PREPARED FOR PUBLICATION

Intended release date: Wednesday, December 23, 2026.

**Focus:** A resource-sound systems profile: connect to the outside world under the same discipline that made `Qubit` linear.

- [x] Signed-curvature stereographic geometry (ADR-0018): one κ-stereographic
      chart for all curvature signs in the canonical-flat `alpha = 1` gauge,
      analytic through `K = 0` with curvature jets, squared-distance geodesic
      attention, versioned coordinate migration (`x_v2 = 2 x_v1`), and the
      binary128 reference-grid gates across every `K` binade
- [x] Stochastic Binary Lambda Calculus, first slice (ADR-0017): `core.sblc`
      with the four-form `sblc-v1` prefix code, fair choice, seeded sampling,
      exact rational distribution semantics under a step bound, the exact
      `2^-length` prior, bounded enumeration and conditioning, and the SBLC gate
      (codec oracle, exact mass conservation, coin-trace oracle, JIT/AOT parity)
- [x] Sheaf theory as a library (ADR-0033): `core.sheaf` provides finite
      sites with Grothendieck topologies given by covering sieves and checked
      against the three axioms, finite spaces, presheaves of sets and of
      Z-modules / Q-vector spaces, the sheaf condition as gluing that returns
      the global section or the overlaps where it fails (also for data split
      over shards, devices or time windows), sheafification by the plus
      construction, and Cech and derived cohomology with torsion and cocycle
      generators, over `core.integer_linalg` (Smith normal form). The
      finite-site and finite-space sheaf examples run on it
- [x] Kripke-Joyal semantics as a library (ADR-0035): `core.topos` gives the
      topos of a finite site its internal language (higher-order: Omega,
      products, exponentials, power objects, comprehension) and decides
      formulas by Kripke-Joyal forcing and, independently, by the
      Omega-valued interpretation, with the forcing theorem checked on an
      enumerated corpus over five sites, the Kripke and Beth reductions, the
      Lawvere-Tierney bijection, the `locally` modality as the j-translation,
      and the internally local structure sheaf of Spec(Z/n). The presheaf-topos
      example runs on it. Language adoption is staged in ADR-0035 (v1.4.1 to v1.5.0)
- [x] Content-addressed transcripts of certified quantities: `core.transcript`
      records a determinant, Smith normal form, rank mod p or polynomial gcd
      together with the exact inputs that produced it, as one fnv1a-64-hashed
      JSON claim (reusing `core.merkle`'s hash), off by default and never
      changing a program's output. `scripts/math_crosscheck/replay_check.py`
      independently recomputes every known claim kind from a pure-Python
      implementation (CTest-runnable, no third-party package);
      `crosscheck_pari_sympy.py`, for a host with PARI/GP and SymPy
      installed, additionally checks against PARI/GP and SymPy. Wired
      into `mathematics_group_cohomology_order_eight`,
      `mathematics_cohomology_rings_cup_products`,
      `mathematics_fermat_hodge_classes_sweep` and `multimodular_test`
- [x] Simplicial and homological algebra as libraries (ADR-0037):
      `core.simplicial` gives simplicial sets in Eilenberg-Zilber normal
      form with products, joins, cones and suspensions, nerves of finite
      categories, posets, groups (BG) and crossed modules, McCord finite
      models, the Kan and quasi-category conditions over every compatible
      horn, Kan's homotopy groups and mapping spaces `Map(X, Y)`;
      `core.homological` gives complexes over `core.ring` carriers (Z with
      torsion through `core.integer_linalg`, Q, F_p), cones and long exact
      sequences, Ext and Tor over Z, spectral sequences of filtered and double
      complexes checked page by page and in the limit, cup and cup-i products,
      Steenrod squares and group cohomology with twisted coefficients. Eight
      algebraic-topology examples run on them
- [x] Finite category theory as a library (ADR-0036): `core.category` gives
      functors and natural transformations checked by their laws, functor,
      comma and slice categories, limits, colimits, ends and coends, the
      Yoneda lemma, categories of elements and Grothendieck constructions,
      Kan extensions by the pointwise and the (co)end formulas with
      Lan -| F^* -| Ran, adjunctions with both triangle identities and
      adjoints found through comma categories, monads, nerves, derived
      limits, and descent and sheafification as category theory (a -| i, the
      sheafification monad, Cech descent, cohomological descent through
      Grothendieck constructions), all on core.sheaf's finite categories.
      The finite-categories, sheafification and homotopy-colimit examples run
      on it, and the S6.2 suite reproduces the numbers of the sheaf and
      descent examples categorically
- [x] Monoidal categories, string diagrams and the ZX-calculus as a library
      (ADR-0041): `core.monoidal` gives monoidal, braided, symmetric, compact
      closed and dagger structure and monoidal functors as data, with the
      pentagon, triangle, hexagons, snake equations and functor coherence
      checked exactly on core.category's finite categories (including the
      skeletal categories of 3-cocycles) and on FinVect over Z, Q and
      Q(zeta_n); string diagrams evaluated compositionally and as tensor
      networks, with a normal form deciding equality in the free symmetric
      compact closed setting; and the ZX-calculus evaluated exactly over
      Q(zeta_8), with every rewrite rule sound on every instance over the
      phases k pi/4, Clifford+T circuits, graph-like simplification, and a
      cross-check against Moonlab's simulator in quantum builds
- [x] Algebraic theories as data (ADR-0039): `core.theory` gives signatures,
      terms, equational theories and their models, with the catalogue of
      semigroups, monoids, groups, abelian groups, rings, commutative rings,
      R-modules, lattices, Boolean and Heyting algebras; laws checked
      exhaustively on finite models and on seeded samples otherwise;
      homomorphisms, products, congruences and quotients; free models with the
      word problem decided for every catalogue theory; and the Lawvere theory
      as a category with finite products. `core.ring` carriers are models of
      the theory of commutative rings, and `core.topos`'s truth values are
      Heyting algebras. Theories in the type system are Planned for v1.5.0
- [x] Infinite categories (ADR-0054): `core.category.effective` gives
      effectively given categories (objects and hom-sets produced on demand,
      finite categories as a special case), functors, transformations and
      adjunctions with exact checks on generators; `core.category.presented`
      decides finitely presented categories, monoids and groups by
      Knuth-Bendix completion under a budget ('undecided' rather than a
      guess); `core.category.standard` gives (N, <=), (Z, <=), (Q, <=),
      (N, +), Delta, FinOrd, FinSet and Mat_R with their computable
      (co)limits and named refusals; `core.category.effective_kan` gives Kan
      extensions with finite comma categories, skeleta and coskeleta.
      Newman's lemma and rewriting soundness are checked in Rocq
- [x] Effective homology as a library (ADR-0038): `core.effective` gives
      reductions and the basic perturbation lemma with every identity and
      the nilpotency hypothesis checked on the cells a computation uses,
      reductions from discrete vector fields (Eilenberg-Zilber, twisted
      Eilenberg-Zilber, K(Z,1), W-bar G onto the bar construction), K(Z,n)
      and K(Z/m,n) with effective homology, the Whitehead tower computing
      pi_3(S^2) = Z, pi_4(S^2) = pi_4(S^3) = pi_5(S^2) = pi_5(S^3) = Z/2 and
      pi_6(S^3) = Z/12, and hypercovers of finite spaces restoring descent
      where the Cech nerve does not (stage S6.3)
- [x] Differentiable optimisation: blackbox solvers, perturbed optimisers,
      Fenchel-Young losses, implicit differentiation (ADR-0031):
      `core.ml.diffopt` puts each rule on the reverse-mode tape as one
      pullback — blackbox ranking and shortest-path solvers, Gumbel/Normal
      perturbed argmax and top-k with a seeded Monte Carlo Jacobian,
      perturbed/softmax/sparsemax Fenchel-Young losses, and implicit
      root/fixed-point/argmin layers whose adjoint system is solved exactly on
      exact data — gated on JIT and AOT by `tests/ml/diffopt_test.esk`
- [x] Manifolds glued from charts (ADR-0018 amendment): `core.manifold.atlas`
      represents atlases as gluing data on `core.sheaf` — charts, transition
      maps, the cocycle condition on triple overlaps and the chain rule of
      transition Jacobians (forward-mode AD) checked exactly on exact atlases
      and to a stated tolerance on float ones, with core.sheaf obstructions
      as witnesses; the stereographic sphere atlas and the ball/half-space
      atlas, of which the ADR-0018 chart is one chart, with the `K = 0`
      contract preserved; transport of points, vectors, covectors and
      metrics; and the nerve of the cover as a finite space, with `w1`
      (orientation-reversing loops as witnesses) and Cech and derived
      cohomology with constant and orientation coefficients
- [x] TCP/UDP sockets with linear resource types (guaranteed close) - SHIPPED in
      v1.4.0-connection on Linux and macOS (native JIT and AOT): SOCKET-kind
      resource leases with one acquire and one close site per kind, byte-counted
      I/O, one monotonic deadline per operation, event-loop waits, cancellation,
      and scoped forms that close on return, exception and continuation escape
      (ADR-0055). Compile-time tracking is the separate row below; Windows
      sockets are Planned for v1.4.1; the bytecode VM refuses `core.net`
- [x] TLS/SSL via system libraries - SHIPPED in v1.4.0-connection through
      OpenSSL on Linux and macOS: client and server handshakes on owned TCP
      streams, verification on by default with SNI and hostname checks, and an
      explicit option for unverified peers. Windows Schannel is Planned for v1.4.1
- [x] Non-blocking I/O with event loop (kqueue / epoll / IOCP) - SHIPPED in v1.3.4-evolve
- [x] Unix domain sockets for local IPC — SHIPPED in v1.4.0-connection (#916, #922, #926)
- [x] HTTP client/server and WebSocket, on the shipped event loop — SHIPPED in v1.4.0-connection (O(1) event-loop server, 10K-connection gate, RFC-validated framing, #845, #956)
- [x] Linear types for all handles: `open → borrowed → closed` with compile-time tracking -
      SHIPPED in v1.4.0-connection under `--strict-resources` (ADR-0056): sockets, TLS, file
      ports, the event loop, threads, mutexes, condition variables and processes, tracked
      across branches, loops, calls, closures, `guard`, `dynamic-wind` and `call/cc`;
      Unix-domain socket handles join the contract table with the local IPC core
- [x] Borrow pattern for temporary resource access - SHIPPED in v1.4.0-connection:
      `borrow`, `call-with-input-file`, `call-with-output-file`, `call-with-port` and
      `with-mutex` lend a handle that cannot be closed or escape; the `call-with-*` scopes
      close their port on return, on a raise and on a continuation escape
- [x] Agent runtime unblocked: SSE streaming (#954), subprocess pipe contract (#914),
      durable WAL session persistence, and Darwin Seatbelt / Linux seccomp + Landlock sandboxing (#956)
- [x] WebGPU backend for the WASM target (#562), inside the ordinary GPU
      dispatch, with an explicit CPU fallback and an explicit refusal rather
      than a silent demotion — SHIPPED in v1.4.0-connection (#956)
- [ ] The self-hosted mesh becomes the primary CI executor (#529):
      `ESHKOL_MESH_PRIMARY` routes the Linux contexts to self-hosted runners,
      with the hosted lanes as the declared fallback
- [x] Nested-differentiation carrier rewrite. The v1.3.5
      carrier holds exactly one first-order companion, so two enclosing
      differentiation levels over an order-2 inner pass raise a diagnostic
      rather than answer; the rewrite is what lifts that restriction and
      retires the guard. Shipped in v1.4.0-connection: every pass is a level
      with a 64-bit perturbation tag, forward and reverse passes nest to any
      depth in every combination, and the guard is retired (ADR-0027,
      ADR-0057; `tests/ad/nested_depth_matrix_test.esk` on JIT, AOT and VM)
- [x] W5 interop wave 2: exactness across the Python/NumPy boundary and a
      silent-demotion CI gate — `tools/python/eshkol_cabi.py` +
      `tests/interop/python_cabi_interop_test.py` (`python_cabi_interop_test`,
      6/6 PASS on ABI v1 & v2, enforcing `ExactnessDemotionError` on silent
      demotion and SHA-256 + ABI shared-library caching)
- [x] qLLM backward completion: `input2` wiring for conv2d/batchnorm/
      layernorm/attention tape nodes — verified in `lib/backend/tensor_backward.cpp`
      (`AD_NODE_CONV2D`, `AD_NODE_BATCHNORM`, `AD_NODE_LAYERNORM`, `AD_NODE_ATTENTION`)
      and `tests/v1_3_edge_cases/ad_input2_test.esk` (11/11 PASS)
- [x] SDNC control fine-tuning with an exact forward pass (ADR-0032): the
      constructed interpreter's gate thresholds are fine-tuned while every
      forward step stays exact — a smoothed backward (logistic-perturbed gate,
      one shared rule with `qllm_backward.c`) ranks one-unit threshold moves
      over tied construction gates, the exact forward accepts them; `core.sdnc`
      gains `sdnc-load-weights!`, `sdnc-mismatches`, `sdnc-repair!` and a
      smoothing argument to `sdnc-weight-grad`; a switched-off ADD dispatch is
      repaired to 127/127 battery programs with every recorded transition
      byte-identical (`ctest -R sdnc_control_finetune`)
- [x] Symbolic multivariate polynomial and truncated-series values (sparse
      ring over `Q` and `GF(p)`, series values carrying a coefficient norm),
      and polynomial-valued duals — the AD operators applied to a symbolic
      ansatz so a residual comes back as a graded value whose coefficients can
      be collected and solved, rather than as a number. `core.symbolic`
      polynomials and truncated power series over the exact rationals shipped
      in v1.3.5-evolve. **SHIPPED in v1.4.0-connection:** a coefficient field
      on every value (`coefficient-field-gf`, `poly->field`, `series->field`;
      GF(p) on the exact integer tower with a deterministic primality check),
      the B_rho weighted l1 norm `series-norm`, and polynomial-valued duals:
      `series-of` applies a procedure that uses the built-in AD operators to a
      symbolic point and returns the graded value, which `poly-collect` /
      `series-collect` group by a grading variable and `poly-solve-linear`
      solves over Q or GF(p). Taylor-tower nesting depth is one process-wide
      counter, so a pass opened in the precompiled stdlib and a pass opened in
      user code nest as levels of one carrier. Gated JIT and AOT by
      `scripts/run_symbolic_fields_gate.sh`
- [x] Exact linear algebra: an exact tensor element type - SHIPPED in
      v1.4.0-connection (ADR-0058). Tensors of dtype `exact` carry exact
      rationals of the scalar tower in tensor storage (`(tensor-cast X 'exact)`,
      `(make-tensor shape fill :dtype 'exact)`); element access, elementwise
      arithmetic, `matmul`, `transpose`, `tensor-sum`, `tensor-det`,
      `tensor-inverse`, `tensor-solve` and `linear-solve` stay exact when every
      operand is exact (fraction-free elimination; singularity decided exactly),
      mixed exact/inexact operands follow R7RS contagion by operand dtype, and
      the f64 kernels (BLAS, the f64 LU family, `linear_solve.cpp`) are never
      handed an exact tensor: linear algebra dispatches it to the exact path and
      every other f64-only kernel refuses it by name. `lib/math.esk`'s `det`/`inv`/`solve`
      seed exact constants, and `core.exact_linalg` (v1.3.5) accepts exact
      tensors and cross-checks the native kernels. The Navier-Stokes steps of
      [docs/design/NAVIER_STOKES_RESIDUAL_MECHANIZATION.md](docs/design/NAVIER_STOKES_RESIDUAL_MECHANIZATION.md)
      that solve exact systems run on exact tensors. Exact tensors are also
      implemented on the bytecode VM (`lib/backend/vm_tensor.c`,
      `lib/backend/vm_tensor_ops.c`).
- [x] Ring carriers, the functor-of-points evaluation model (ADR-0034):
      `core.ring` and `core.multimodular` shipped in v1.4.0-connection (#845) alongside
      `examples/mathematics_functor_of_points.esk` (29 checks, CTest
      `rings_functor_of_points` JIT and AOT); carriers in the type system remain planned for v1.5.0
- [ ] Assurance: ADR-0010 v1.4 set (A10 shipped in #956; `concurrency-tsan` runs in `.github/workflows/adversarial-nightly.yml`, per-PR TSan deferred on hosted runners)
- [x] Assurance: SymPy oracle pilot on the exact-AD surface. **SHIPPED in
      v1.4.0-connection:** `scripts/sympy_exact_ad_oracle.py` runs a fixed
      corpus (`tests/sympy_oracle/exact_ad_corpus.json`) of `derivative-n`,
      `taylor`, `derivative`, `gradient`, `hessian` and `jacobian` cases on
      exact inputs under JIT and AOT, compares each with SymPy (exact
      equality where the documented contract promises an exact result, f64
      rounding where it promises a double), and emits one ICC trace per case
      plus `sympy_exact_ad_oracle_pilot`. CTest `sympy_exact_ad_oracle`
- [x] Performance: benchmarks wave 2 — SHIPPED in v1.4.0-connection (`benchmarks/competitive_suite.py`, #956)
- [x] Codebase: native image I/O dependency removal; decompose
      `runtime_regions.cpp`; doc-truth ratchet phase 1 (rank + quota, not
      yet release-blocking). Image I/O uses built-in PNG/JPEG/BMP/WebP
      codecs on every platform; the region runtime is
      four translation units; `doc_truth_ratchet_phase1` ranks `docs/`
      claims against `docs/reports/doc_truth/quota.json`
- [x] W6 interface spike: the StableHLO/PJRT CPU plugin client (`lib/backend/xla/pjrt_client.cpp`) and deterministic native socket collectives (`lib/core/collectives.c`), SHIPPED in v1.4.0-connection (#845, #956). Accelerator execution is delivered by v1.4.5.

---

## v1.4.1-connection — the ABI, SDK, and Executable MIR release (2026-12-23) - PREPARED FOR PUBLICATION

- [x] Higher-order differentiation through tensor operations on the VM (ADR-0057):
      nested `VmDual` series carriers wired through `tensor-add`/`sub`/`mul`/`div`,
      `tensor-pow`/`max`/`min`, `tensor-scale` (`vm_dual_operand` unwrap fix),
      `tensor-dot`, `matmul`, `softmax`, and full + axis `tensor-sum`/`tensor-mean`;
      verified by `tests/ad/vm_nested_tensor_ad_test.esk` (`vm_nested_tensor_ad_vm`,
      8/8 PASS on VM ABI v1 & v2)
- [x] OALR ABI v2 Phase B: migrated the allocator, codegen sites and runtime
      consumers to the 32-byte header (layout descriptors in `layout_registry.c`,
      `eshkol_layout_verify_startup()`, 16-byte payload alignment, escape ledgers,
      transfer capsules) and flipped `ESHKOL_MEMORY_ABI_V2` default to `ON` in
      `cmake/EshkolOptionsAndSanitizers.cmake` (with `-DESHKOL_MEMORY_ABI_V2=OFF`
      rollback verified). Portable tail transfer verified on native (`musttail` +
      `aot-xfer`) AND bytecode VM (`vm_portable_tail_transfer_vm`, 7/7 PASS at
      300,000 mutual tail hops, CPS chains, and `call/cc` on ABI v1 & v2).
- [x] ADR-0012 object-ABI migration Stages 3–6: Stage 3 funnel
      (`CodegenContext::headerFieldOffset` + `ESHKOL_GET_HEADER`/`ESHKOL_GET_SUBTYPE`),
      Stage 4 `VmObjectHeader` reconciliation (`vm_arena.h` static pin +
      `vm_subtype_to_heap_subtype`/`heap_subtype_to_vm_subtype`), Stage 5
      persisted-format ABI tagging (`kb_persistence.cpp` cross-ABI rejection
      falsifier in `abi_layout_pin_test`, `model_io.cpp` ESKM independence pin),
      and Stage 6 default flip + dual-ABI WASM JS geometry (`wasmAbiGeometry` v1 +
      `wasmAbiGeometryV2` v2). Packaged Embedding SDK complete: `Eshkol::ffi` +
      `EshkolFfiLink.cmake` + `sdk-deps` install + `cold_embedding_sdk_install_test`
      (isolated `cmake --install` -> `find_package(Eshkol REQUIRED)` consumer).
- [x] Codebase: decompose `vm_run.c` — decomposed to 1,147 lines
- [x] PGO: canonical training workload + one-shot `llvm-profdata` merge —
      `benchmarks/pgo_workload.esk` + `scripts/run_pgo_build.sh` (`PASS`)
- [x] Codebase: decompose `bignum.cpp` (1,509 lines); shell-hardening waves 1–5
      landed (all 64 remaining ICC `shell-hardening` findings cleared → `0`);
      VM/LLVM/stdlib build warnings cleared (`0` source warnings); 20,948-line
      `CMakeLists.txt` modularised into 52-line root + 11 `cmake/Eshkol*.cmake`
      modules (dual-ABI verified)
- [x] `Eshkol-Core` compiler architecture & Fortran/APL parity (ADR-0066):
      Polarized Quantitative Sequent HIR (`λ̄μ̃μ_Q`), 2LTT (`Exo`/`Fibrant`),
      QTT `0/1/ω`, cohesive `♭`, representation-preserving `HirEraser`,
      cut-elimination + FMA/dot/involution fusion, unboxed `noalias`/`readonly`
      LLVM 21 IR (`hir_fortran_parity_ir_test`), unified DiLL/CRDC `hir_diff_net`
      (JVP/VJP/Taylor/DBSP + Danos–Regnier verifier), zero-copy Fortran/DLPack
      `eshkol_tensor_view_t`, rank-polymorphic `core.array.apl`, `.eski` binary
      module interface + C11/Fortran `ISO_C_BINDING` CLI emission
      (`--emit-interface`, `--emit-c-header`, `--emit-fortran-mod`),
      `core.logic.sequent` (`LJF`/`LKF`), `core.logic.dill`, TCB
      `witness_reflection` (Gröbner/Farkas/Interval), Directed interval `2` &
      Miller pattern unification (`post_cubical.h`), and Lean 4 machine-checked
      `verification/lean-kernel/EshkolCoreSoundness.lean` (`LEAN4_CHECK: PASS`)
- [x] Ring carriers as a library (ADR-0034, library rung): `core.ring` gives
      versioned carrier descriptors with stable family ids for Z, Q, the IEEE
      binary64 tier, the native tower, Z/m, K[e]/e^n, K[x], Z[G] over
      `core.dbsp` Z-sets and (through `core.algebraic_domain`) Q(alpha) and its
      exact AD lifts; generic operations, the coercion lattice with explicit
      admission and named refusals, ring maps and elimination over a carrier.
      `core.multimodular` computes exact determinants, solves over Q and gcds
      in Z[x] in fibres F_p below 2^31 with CRT and rational reconstruction
      under Hadamard and Mignotte bounds. Gates: the ring-law gate, the IEEE
      specification check with a pinned bit-pattern digest, and the
      multimodular cross-checks, each in JIT and AOT; the functor-of-points
      example runs on the libraries
- [x] `core.symbolic` coefficient fields and `core.dbsp` weights taking a
      `core.ring` carrier (ADR-0034, library rung) — `lib/core/ring_bridge.esk`
      (`rset-*`, `rstream-*`, `rdbsp-incrementalize`, `rpoly-eval-over`,
      `rpoly-from-symbolic`, `rpoly-base-change-symbolic`) +
      `tests/stdlib/ring_bridge_test.esk` (`ring_bridge_{jit,aot}`, 6/6 PASS on
      ABI v1 & v2)
- [x] nLab conformance suite: `tests/nlab/` quotes claims from nLab pages and
      decides each one exactly on `core.sheaf`, `core.topos`, `core.ring`,
      `core.multimodular`, `core.integer_linalg`, `core.category`,
      `core.simplicial` and `core.homological` (151 computed claims on 57 pages
      in JIT and AOT, `scripts/run_nlab_conformance.sh`, including the Zariski
      site, localisation carrier `R[1/f]`, and glued non-affine `P^1` in
      `tests/stdlib/scheme_grothendieck_test.esk`);
      [docs/reports/NLAB_CONFORMANCE.md](docs/reports/NLAB_CONFORMANCE.md) lists
      the coverage page by page and 4 remaining infinite/homotopy claims
- [x] Machine-checked theorems behind the nLab conformance claims: Agda
      (`--safe`) proofs of Lan/Ran along C -> * and by the coend/end formulas,
      sieves, the Heyting algebra Omega and Kripke-Joyal forcing, and the
      simplicial identities of the nerve; Rocq proofs of what Smith normal form
      determines, with the six suite matrices and H_*(RP^2; Z) certified
      (`scripts/run_formal_agda_gate.sh`,
      [docs/reference/math/formal-crosschecks.md](docs/reference/math/formal-crosschecks.md))
- [x] Groebner bases on ring carriers (ADR-0040): `core.ring` gains K[x1..xn] under lex, grlex, grevlex, block, elimination and weight orders. `core.groebner` provides division, Buchberger with the Gebauer-Moeller criteria, reduced bases over Q, F_p and other field carriers, the multimodular method over Q with an exact check over Q, membership, elimination, intersection, quotient, saturation, radical membership, dimension, Hilbert polynomials and zero-dimensional triangular form and solutions. Gates: `groebner_jit`/`groebner_aot` and the 180-case SymPy cross-check (criterion `v14_groebner`). v1.4.1 additions landed in `lib/core/groebner.esk`: F4 Macaulay-matrix reduction (`groebner-f4-reduce`, `groebner-basis-f4`), FGLM (`groebner-fglm`), general triangular decomposition (`groebner-triangular-decompose`), syzygies (`ideal-syzygies`), affine schemes, and projective coherent sheaf cohomology.

---

## v1.4.2 — parser, language & runtime correctness + non-finite mathematics foundation - IN PROGRESS

Follows `docs/RELEASE_LADDER.md` publication order (`v1.4.1 → v1.4.2 → v1.4.3 → v1.4.4 → v1.4.5`).
Scope: direct JIT/AOT/VM/WASM agreement, precise conditions/diagnostics, and
**P0/P1** of the *Structure and Interpretation of Geometry and Topology*
(`Geometry-Topology-Topos-book-architecture-2026-12-30`) non-finite mathematics
substrate, extending existing `core.ring`, `core.groebner`, `core.zariski_scheme`,
`core.category.presented`, `core.effective`, `core.topos.morphism`, and
`core.certificate` without forking them.

### Correctness & Diagnostics (Opening Batch)
- [x] R7RS §6.1 coinductive cyclic `equal?` across native LLVM runtime
      (`lib/core/runtime_deep_equal.cpp`) and bytecode/WASM VM
      (`lib/backend/vm_native_ad_io.c`) via pointer-identity shortcut +
      fast-path budget + Union-Find cycle/DAG equivalence
- [x] Lexical and top-level shadowing of unary ownership forms (`owned`, `move`)
      at 0/1/2+ arity across parser, hygienic macro expander, LLVM codegen, and
      bytecode/WASM VM while preserving unshadowed OALR `(owned expr)` / `(move var)`
- [x] Rich runtime & parser diagnostics: multiline source-snippet base-line
      tracking (no blank `4 | `), honest standalone-VM parse-error wording,
      unclosed `'('` opener line/column notes on EOF (native + VM/WASM), and
      `vector-ref`/`vector-set!` exact `(index, length)` + native `file:line`
- [x] R7RS §6.2.6 optional-radix `string->number` and `number->string` (1- or
      2-arg direct calls AND first-class `map`/`apply` closures) across all
      four engines (JIT, AOT, Standalone VM, WASM VM) with synchronised
      `vm_prelude_cache.h` and `language_surface.json`
- [x] R7RS §6.4 first-class `values` and `call-with-values` across all four
      engines (`eshkol_values_from_list` + `builtin_values_varargs` on LLVM,
      native `657` + prelude `values`/`call-with-values` on VM/WASM, and
      lexical shadowing in `macro_expander.cpp`), fixing `(apply values '(2 1))`
      extra-list wrapping on LLVM and undefined first-class `values` on VM/WASM
      (`v142_first_class_values_{jit,aot,vm}`, `vm_prelude_cache_is_current`)

### Geometry, Topology & Non-Finite Topos Substrate — P0–P10 Foundation (2026-12-30)
- [x] **P0 — Representation Ladder & Evidence Contract (`core.site_protocol`, `core.certificate`):**
      Four compatible layers (`'finite`, `'finitely-presented`, `'localic-symbolic`,
      `'proof-bearing`) with independent capability tags (`site-size`, `object-size`,
      `coverage-mode`, `decision-caps`) and explicit 4-valued external status
      (`proven` with witness, `refuted` with counterexample, `unknown`, `exhausted`)
      strictly separated from internal topos truth values (sieves).
- [x] **P1 — Witness-Producing Zariski & Laurent Čech Pilot (extending `core.groebner`, `core.zariski_scheme` & `core.category.presented`):** Adds certificate-producing Buchberger routines (`groebner-basis-with-cofactors`, `ideal-member-witness`, `ideal-radical-witness`), plus `zariski-cover-certificate` / `verify-zariski-cover-certificate`, which emit independently verified radical-cover identities ($f^N = \sum c_j h_j + \sum a_i g_i$) with forged-witness rejection. The generalised $\mathbb{P}^1$ Laurent Čech engine (`cech-p1-extension-cohomology` / `verify-cech-p1-witness`) runs over arbitrary `core.ring` carriers ($\mathbb{Z}, \mathbb{Q}, \mathbb{F}_p$). It returns actual cocycle and kernel bases alongside unimodular Smith Normal Form witnesses. This distinguishes $E_0 = \mathcal{O}(-1) \oplus \mathcal{O}(1)$ from $E_1 = \mathcal{O} \oplus \mathcal{O}$ via $E_c(-1)$ $\mathbb{Z}/2\mathbb{Z}$ torsion and $\mathbb{F}_2/\mathbb{F}_3$ base change while refusing composite moduli. Verification runs across JIT, AOT, and VM in `tests/stdlib/v142_geometry_topos_pilot_test.esk`.
- [x] **P2 (Core Delivered) — Certified Module Algebra & Kähler Differentials (`core.module_algebra`):**
      Original-generator syzygies for non-GB inputs (`ideal-syzygies-for-generators`),
      POT module Gröbner bases over $K[x_1,\dots,x_n]/I$ (`make-module-presentation`,
      `module-minimal-generators`), module morphisms (`module-morphism-valid?`) and
      zero-divisor localisation $M_f$ (`module-localize-equal?`), and exact Kähler
      differentials $\Omega_{A/K}$ proving Spine C nodal ($y\,dx$) and cusp
      ($3y\,dx - 2x\,dy$ killed by $y, x^2$ but not $x$) torsion vs smooth parabola.
- [x] **P3 (Core Delivered) — Point-Free Locales & Symbolic Kripke–Joyal Forcing (`core.locale`):**
      Point-free rational-interval locale $\mathcal{O}(\mathbb{R})$ with Heine–Borel
      strict-overlap cover certificates and forged-chain rejection, symbolic infinite
      joins, non-Boolean double-negation nuclei, and symbolic Kripke–Joyal forcing on
      infinite $\operatorname{Spec}(\mathbb{Q}[x])$.
- [x] **P4/P5/P8 (Core Delivered) — Arithmetic Geometry, Étale/Stacks, Cubic Surface 27 Lines & Modular Forms (`core.arithmetic_geometry`):**
      Elliptic curves over arbitrary field carriers (`char != 2,3`), group law,
      Frobenius trace and Weil zeta recurrence verified directly against $\#E(\mathbb{F}_{p^2})$;
      smooth cubic surface $\operatorname{Bl}_6(\mathbb{P}^2)$ 27 $(-1)$-lines and
      Schläfli $(10,16)$ verifier; certified standard étale covers (Spine A $u^2-t$
      on $\mathbb{G}_m$ vs ramified $\mathbb{A}^1$), quotient stacks $BG$, modular
      forms $E_2, E_4, E_6$, Ramanujan $\Delta$ ($\tau(1..5)$), and Kodaira–Tate
      singular fiber classifier.
- [x] **P6/P9 (Core Delivered) — Derived Geometry, Cotangent Complex, 2D TQFT & Kähler–Jet–AD Bridge (`core.derived_geometry`):**
      Koszul derived intersections $\operatorname{Tor}_*^P(P/(f), P/(g))$, 2-term
      cotangent complex $L_{A/K}$ detecting doubled-origin $H_1$ obstruction, 2D
      Frobenius / Dijkgraaf–Witten TQFT ($Z(\Sigma_g) = n^{2g-1}$), and exact
      Kähler-to-Jet-to-AD differential agreement bridge.
- [x] **P7/P10 (Core Delivered) — Cohomology Geometry, Independent Certcheck & Lean 4 Kernel Replay (`core.cohomology_geometry`, `tools/certcheck/`):**
      Spectral-sequence hidden extension recovery ($\mathbb{Z}/4$ vs $\mathbb{Z}/2 \oplus \mathbb{Z}/2$
      with identical $E_\infty$), two-chart blowup $\operatorname{Bl}_0(\mathbb{A}^2)$
      resolving node and cusp, exact Serre duality residue pairing on $\mathbb{P}^1$,
      elliptic Riemann–Roch $L(n\cdot\infty)$, twisted cubic minimal free resolution
      (Betti $(1,3,2)$, $P(t)=3t+1$), actual derived-vs-Euler detector, and new
      `polynomial_ideal_identity` & `cubic_surface_27_lines` certificate kinds
      independently checked by `tools/certcheck/eshkol_certcheck.py` (with tamper
      rejection) AND kernel-checked in real Lean 4 (`by decide`) via
      `tools/certcheck/lean_export.py` (`v142_p7_certcheck_lean_gate`).
- [x] **P11 (Core Delivered) — Constructive Non-Finite Topos Gluing, Glued Affine Schemes & Classifying Topos (`core.topos_nonfinite`):**
      Constructive Zariski sheaf gluing (`zariski-sheaf-glue-sections`, Hartshorne
      Prop. II.2.2 / Stacks 01HR) over infinite $\operatorname{Spec}(\mathbb{Q}[x])$
      and dual-number $\operatorname{Spec}(\mathbb{Q}[x,\varepsilon]/(\varepsilon^2))$
      with overlap refutation and restriction verification; glued affine schemes
      ($\mathbb{P}^1$, $\mathbb{P}^2$ with all 27 triple-overlap cocycles, and
      non-separated doubled origin distinguished via exact diagonal surjectivity
      $\Delta^*$); functorial pullback of Zariski covers along ring homomorphisms;
      and internal local-ring theory ($\top \vdash \operatorname{inv}(x)\vee\operatorname{inv}(1-x)$)
      on $\operatorname{Sh}(\operatorname{Spec}(\mathbb{Q}[x]))$.
- [x] **P12 (Core Delivered) — Profinite/Condensed $\mathbb{Z}_p$ Hensel Lifting, Simplicial Čech Hypercovers, Kan Horns & Certified Hasse–Weil Conjecture Families (`core.higher_topos_condensed`, `tools/certcheck/`):**
      Profinite $\mathbb{Z}_p = \varprojlim \mathbb{Z}/p^n\mathbb{Z}$ Hensel lifting
      of $\sqrt{2}\in\mathbb{Z}_7$ to $7^8$ (and refutation in $\mathbb{Z}_5$);
      2-truncated simplicial Čech nerve identities and Kan horn filling $\Lambda^2_k$
      separating $\infty$-groupoids (Kan complexes) from directed quasicategories;
      Hasse–Weil bound family $a_p^2 \le 4p$ across $\mathbb{F}_5\text{–}\mathbb{F}_{17}$;
      and new `hensel_padic_root` & `elliptic_hasse_bound` certificates independently
      checked in Python `certcheck` (with tamper rejection) AND kernel-verified in
      real Lean 4 (`by decide`, 6/6 theorems in `v142_p7_certcheck_lean_gate`).
- [x] **P13/P14 — Hartshorne Ch. IV Curves & Ch. V Surfaces + Hodge/CY4 Lean 4 Replay (`core.algebraic_curves`, `core.algebraic_surfaces`):** Constructive divisor arithmetic, exact Riemann–Roch and Riemann–Hurwitz genus verification, and the exact cleared-denominator rational elliptic curve group law over $\mathbb{Q}$ (order-6 torsion on $y^2=x^3+1$ and infinite-order Mordell–Weil generator on $y^2=x^3-2$). Del Pezzo blowup Picard lattices $\operatorname{Bl}_r(\mathbb{P}^2)$ ($r=0..8$) with Noether's formula, adjunction, Surface Riemann–Roch, all 27 $(-1)$-lines and all 45 tritangent planes (5 per line), Hirzebruch surfaces $\mathbb{F}_0\text{–}\mathbb{F}_5$, and a full $(n+1)\times(n+1)$ Hodge diamond engine (K3, Abelian surface, Quintic CY3, Sextic CY4, and Smooth Elliptic CY4 over $\mathbb{P}^3$ verifying the Sethi–Vafa–Witten / Klemm–Lian–Roan–Yau $h^{2,2}$ and $\chi_{\text{top}}$ identities). The `elliptic_group_order_q` and `hodge_cy4_euler_noether` certificates are independently verified by Python `certcheck` (with tamper rejection) AND real Lean 4 (`by decide`, 8/8 kernel theorems in `v142_p7_certcheck_lean_gate`).
- [x] **P15 — Chow Rings, Chern Classes, Hirzebruch–Riemann–Roch & Schubert Calculus (`core.schubert_intersection`):**
      Truncated Chow ring $\mathbb{Z}[H]/(H^m)$ adjunction Chern classes and
      Hirzebruch–Riemann–Roch $\chi(\mathcal{O}_{X_d})$ for smooth hypersurfaces
      (cubic surface, quartic K3, quintic CY3, and sextic CY4 independently
      matching P14 Hodge $\chi_{\text{top}}=2610, \chi(\mathcal{O})=2$); exact
      Grassmannian Pieri calculus on $A^*(\operatorname{Gr}(2, n))$ proving
      $\sigma_1^4 = 2$ (2 lines meeting 4 lines in $\mathbb{P}^3$), Catalan
      degrees $2, 5, 14$, $c_4(\operatorname{Sym}^3 \mathcal{S}^\vee) = 27$ lines
      on a cubic surface, $c_6(\operatorname{Sym}^5 \mathcal{S}^\vee) = 2{,}875$
      lines on a quintic CY3, and $c_8(\operatorname{Sym}^7 \mathcal{S}^\vee) =
      698{,}005$ lines on a septic 4-fold; plus `chern_hrr_hypersurface` and
      `schubert_enumerative_lines` certificates verified in Python `certcheck`
      (10/10 tamper rejections) AND real Lean 4 (`by decide`, 10/10 kernel
      theorems in `v142_p7_certcheck_lean_gate`).
- [x] **P16 — Hatcher Ch. 3–4 Cohomology Rings, UCT, Künneth, Lefschetz & Serre Spectral Sequence (`core.algebraic_topology_cohomology`):**
      Constructive graded-commutative cohomology ring $(H^*(X;\mathbb{Z}), \smile)$
      verifying graded-commutativity, associativity, and cup-square separation of
      $\mathbb{C}P^2$ from $S^2 \vee S^4$ (identical homology, non-isomorphic cup
      ring); exact Universal Coefficient Theorem & Künneth $\operatorname{Tor}_1$;
      Poincaré duality & Lefschetz fixed-point theorem proving every self-map of
      $\mathbb{C}P^{2m}$ has a fixed point; Serre spectral sequence convergence for
      the complex/quaternionic/octonionic Hopf fibrations ($S^1\to S^3\to S^2$,
      $S^3\to S^7\to S^4$, $S^7\to S^{15}\to S^8$) and Gysin sequence of
      $\mathbb{C}P^n$; plus `cup_product_distinguish` and `serre_ss_hopf_fibration`
      certificates verified in Python `certcheck` (12/12 tamper rejections) AND real
      Lean 4 (`by decide`, 12/12 kernel theorems in
      `v142_p7_certcheck_lean_gate`).
- [x] **P17 — Derived Categories $D^b(\mathrm{Coh}(\mathbb{P}^n))$, Beilinson Exceptional Collection, GRR & Atiyah–Singer / Hirzebruch Index (`core.derived_ktheory_genus`):**
      Constructive Beilinson full strong exceptional collection
      $\langle\mathcal{O},\dots,\mathcal{O}(n)\rangle$ with unipotent Euler-form
      Gram matrix and Serre functor check, $K_0$ exact-triangle additivity,
      Grothendieck–Riemann–Roch on $\mathbb{P}^1\text{–}\mathbb{P}^3$, exact
      Pontryagin classes $p_1, p_2$, Atiyah–Singer Dirac $\hat{A}$-genus
      ($\hat{A}(\mathrm{K3})=2, \hat{A}(X_6)=2$), and Hirzebruch $L$-genus
      signature ($\sigma(\mathrm{K3})=-16, \sigma(X_6)=902$ matching P14 Hodge
      diamond signature!); plus `beilinson_exceptional_gram` and
      `atiyah_singer_ahat_signature` certificates verified in Python `certcheck`
      (14/14 tamper rejections) AND real Lean 4 (`by decide`, **14/14** kernel
      theorems in `v142_p7_certcheck_lean_gate`).
- [x] **P18 — Hatcher Ch. 1 & 4.L Covering Spaces, Monodromy, Seifert–van Kampen & Mod-2 Steenrod Algebra (`core.homotopy_covering_steenrod`):**
      Constructive finite-sheeted permutation monodromy $\rho:\pi_1(B)\to S_d$
      with orbit connectivity, centralizer deck-transformation group
      $\operatorname{Deck}(E/B)$, and Galois vs non-Galois separation (3-sheeted
      cyclic cover of $S^1$ vs $S_3$-monodromy cover of $S^1\vee S^1$ with
      $|\operatorname{Deck}|=1$); Seifert–van Kampen amalgamated presentations
      and exact $H_1$ abelianization (Klein bottle $\mathbb{Z}\oplus\mathbb{Z}/2$,
      trefoil knot $\langle x,y\mid x^2=y^3\rangle$, $\Sigma_2$); Mod-2 Steenrod
      algebra $\mathcal{A}_2$ Adem normal-form reducer to the unique
      Serre–Cartan admissible basis ($\operatorname{Sq}^2\operatorname{Sq}^2\operatorname{Sq}^2=\operatorname{Sq}^5\operatorname{Sq}^1$,
      $\operatorname{Sq}^6$ decomposability), Cartan action on
      $H^*(\mathbb{R}P^n;\mathbb{F}_2)$, and Adams Hopf-invariant-one
      indecomposability detector; plus `steenrod_adem_reduction` and
      `vankampen_monodromy_cover` certificates verified in Python `certcheck`
      (16/16 tamper rejections) AND real Lean 4 (`by decide`, **16/16** kernel
      theorems in `v142_p7_certcheck_lean_gate`).
- [x] **P19 — Hartshorne Ch. I–III Primary Decomposition, Embedded Points, Curve Normalisation, Koszul Cohomology & Formal Completion (`core.schemes_primary_graded`):**
      Constructive colon-stabilisation & irredundant primary decomposition
      verification over $\mathbb{Q}[x,y]$ separating minimal from embedded primes
      ($\langle x^2, xy\rangle = \langle x\rangle \cap \langle x^2, y\rangle$
      and non-unique $\langle x\rangle \cap \langle x^2, xy, y^2\rangle$), plus
      exact Sturmfels monomial primary decomposition in $\mathbb{Q}[x,y,z]$;
      parametric curve normalisation & conductor $\delta$-invariant ($p_a = p_g + \delta$)
      for nodal cubic, cuspidal cubic, and ramphoid cusp; graded Koszul complete
      intersection cohomology $h^*(\mathcal{O}_X(m))$, Hilbert polynomial
      $P_X(m)$, and exact Serre duality (plane cubic, genus-4 $(2,3)\subset\mathbb{P}^3$,
      $(2,2,2)$ K3 in $\mathbb{P}^5$, $(2,4)$ CY3 in $\mathbb{P}^5$); exact
      formal completion $\mathbb{Q}[[x]]/(x^8)$ splitting the Zariski-irreducible
      nodal cubic into two analytic branches $y = \pm x\sqrt{1+x}$; plus
      `primary_decomp_embedded_point` and `graded_koszul_hilbert_cohomology`
      certificates verified in Python `certcheck` (18/18 tamper rejections) AND
      real Lean 4 (`by decide`, **18/18** kernel theorems in
      `v142_p7_certcheck_lean_gate`).
- [x] **P20 — Non-Finite Topos Sheafification, Lawvere–Tierney Modalities, Étale Kummer vs Zariski & Galois Descent (`core.topos_classifying_etale`):**
      Constructive two-step Grothendieck sheafification $P \to P^+ \to P^{++}$
      (collapsing non-separated phantom empty-cover sections then gluing locally
      constant matching families with idempotence $(P^{++})^+ = P^{++}$); exact
      Heyting frame adjunction & all 3 Lawvere–Tierney modality axioms on
      non-Boolean frames (Sierpiński $\Omega_3$ and split-line
      $\Omega(\mathbb{R}\setminus\{0\})$), proving double-negation Booleanization
      $\Omega_{\neg\neg}$ alongside open/closed modalities; exact Laurent ring
      $\mathbb{Q}[x,x^{-1}]$ & étale Kummer cover $B=A[t]/(t^2-x)$ proving
      Zariski non-existence ($2\deg f \neq 2\deg g+1$) vs standard-étale
      Jacobian invertibility $(2t)(\frac{1}{2}x^{-1}t)=1$ and faithfully flat
      $\mathbb{Z}/2\mathbb{Z}$ Galois descent $B^{\mathbb{Z}/2}=A$; geometric
      morphism $f^* \dashv f_*$ finite-limit & adjunction verifier; plus
      `etale_kummer_vs_zariski_descent` and `lawvere_tierney_heyting_axioms`
      certificates verified in Python `certcheck` (20/20 tamper rejections) AND
      real Lean 4 (`by decide`, **20/20** kernel theorems in
      `v142_p7_certcheck_lean_gate`).
- [x] **P21 — Higher Topoi Gerbe 3-Cocycles, Classifying Stack $BG$ & $R(S_3)$, Serre Tor Intersection, 2D TQFT Frobenius Algebras & Elliptic CY4 F-Theory Laboratory (`core.higher_tqft_elliptic_cy4`):**
      Constructive group 3-cocycle / Postnikov 2-type $k$-invariant $\alpha(a,b,c)=abc\bmod 2$
      with exhaustive proof $\delta^3\alpha=0$ and $\alpha \neq \delta^2\beta$
      for all 16 2-cochains ($[\alpha]\neq 0\in H^3(B\mathbb{Z}/2;\mathbb{Z}/2)$);
      classifying stack $BG$ vs coarse point via groupoid cardinality $\chi_{\text{orb}}(BG)=1/|G|$
      and exact $R(S_3)$ Schur orthogonality / Burnside / Clebsch–Gordan
      $V\otimes V=1\oplus\varepsilon\oplus V$; Serre Tor derived self-intersection
      & excess-intersection cancellation; 2D TQFT commutative Frobenius algebras
      with exact handle operator $H=\mu\circ\Delta$ and genus-$g$ partition
      functions (Khovanov $H^*(\mathbb{C}P^1)$, abelian Dijkgraaf–Witten
      $\mathbb{Z}/3$, non-abelian Dijkgraaf–Witten centre $Z(\mathbb{Q}[S_3])$
      matching Mednykh $Z=(1/6, 3, 81, 2673)$); complete Kodaira–Tate ADE
      singular fiber table ($I_0..II^*$, $SU(5)/SO(8)/E_6/E_7/E_8$, non-minimal
      $(4,6,12)$ rejection) and smooth elliptic CY4 F-theory invariants
      $\chi_{\text{top}}=12 c_1 c_2 + 360 c_1^3$, $D3$-tadpole $\chi/24$, and
      Hodge numbers across $\mathbb{P}^3$, $(\mathbb{P}^1)^3$, $\mathbb{P}^2\times\mathbb{P}^1$,
      and cubic 3-fold $V_3$; plus `tqft_frobenius_partition` and
      `elliptic_cy4_kodaira_tadpole` certificates verified in Python `certcheck`
      (22/22 tamper rejections) AND real Lean 4 (`by decide`, **22/22** kernel
      theorems in `v142_p7_certcheck_lean_gate`).
- [x] **ADR-0067 Phase 2/4 Executable MIR Expansion (Zero-LLVM ISO C11 AOT + ESKB VM Parity):**
      Extended `inc/eshkol/mir/{mir.h,mir_abi.h}`, `lib/hir/hir_elaborator.cpp`,
      `lib/mir/{hir_lower_mir,mir_verifier,mir_lower_c11,mir_lower_eskb}.cpp`,
      and `exe/eshkol-portable.cpp` with cons-pairs/lists (`cons`, `car`, `cdr`,
      `list`, `null?`, `pair?`), optional-radix `(string->number s [radix])`
      (fixing trailing-NUL string elaboration in `hir_elaborator.cpp`), first-class
      closures with O(1)-stack `TailCallIndirect` trampoline (100k-deep indirect
      tail-call ping-pong in zero-LLVM ISO C11 and ESKB VM), **compile-time
      source-to-source reverse-mode AD (tape-free VJP)** for `gradient`
      ($O(|E|)$ single forward + single backward sweep in unboxed `F64` SSA with
      `let`-DAG sharing and zero runtime tape), the complete 8-operator vector
      calculus suite (`derivative`, `gradient`, `directional-derivative`,
      `jacobian`, `hessian`, `laplacian`, `divergence`, `curl` — including exact
      2nd-order hyper-dual AD and differentiable `tanh`/`expt`), neural
      `MirOp::TensorKernel` ops (`vdot`, `softmax`, `matmul`, `rmsnorm`, `silu`,
      `vadd`, `vmul`, `vscale`), ESKB VM vector opcodes
      (`OP_VEC_CREATE`/`REF`/`SET`/`LEN` + `kNativeMakeVector`), first-class
      `eshkol-run --emit-mir` / `--emit-c11` and `eshkol-portable --compile-c11`
      / `--mir-run`, full ESKB VM bytecode parity for all 8 neural
      `MirOp::TensorKernel` ops with zero new VM opcodes, and both a 200-step
      gradient-descent optimizer and a 9-parameter 2-layer XOR neural network
      trained end-to-end via O(1)-sweep reverse-mode AD running identically to
      `< 1e-11` in zero-LLVM ISO C11 AOT and ESKB VM (`mir_c11_differential_test`).

---

## v1.4.3 — exact numerics, certified commutative algebra & non-finite topos core - PLANNED

Scope (`docs/RELEASE_LADDER.md` + Geometry/Topology/Topos **P2/P3**): exact-value
and enclosure oracles, directed rounding, bignum/rational lifetime, certified
module/scheme algebra over arbitrary quotient rings, and the non-finite topos
and locale engine.

- [ ] Exact numeric-tower coverage, directed rounding, independently checked
      enclosures, and bignum/rational lifetime verification across all engines
- [ ] **P2 — Certified Commutative Algebra & Schemes (`core.module`, `core.scheme`, `core.groebner`):**
      Module presentations and morphisms over polynomial quotient rings
      $k[x_1,\dots,x_n]/I$ (extending `core.homological.complex` beyond
      $\mathbb{Z}/\mathbb{Q}/\mathbb{F}_p$); syzygies for arbitrary input
      presentations with change-of-generators transformation witnesses; module
      localisation $M_f$ with explicit zero-divisor witnesses $f^k(f^b m - f^a n)=0$;
      Kähler differentials $\Omega_{A/k}$ capturing nodal/cusp torsion; affine
      scheme gluing with triple-overlap cocycle verification; relative `Proj`,
      graded modules, and optional independent Macaulay2/Singular validation
      oracles (never runtime dependencies).
- [ ] **P3 — Non-Finite Topos & Locale Engine (`core.topos`, `core.locale`):** Generalise `core.sheaf.site`, `core.topos`, and `core.topos.morphism` onto the P0 site protocol (retaining finite `core.topos` as exact regression oracle). Implement coherent locales / frame presentations (`core.locale`: finite meets, symbolic infinite joins, nuclei, locale morphisms without point enumeration), constructive sheafification/gluing witnesses, and non-Boolean symbolic Kripke–Joyal forcing distinguishing unresolved search (`'unknown`) from internal falsity ($\neg\varphi$).

---

## v1.4.4 — portable execution, coherent cohomology & deep sites - PLANNED

Scope (`docs/RELEASE_LADDER.md` + Geometry/Topology/Topos **P4/P5**): cross-engine
parity, checkpoint round trips & atomic recovery, reproducible packages, coherent
sheaf cohomology, étale/fppf sites, classifying toposes, and stacks.

- [ ] Cross-engine parity, checkpoint round trips and atomic recovery,
      reproducible package/install/upgrade qualification, and resource-ownership baselines
- [ ] **P4 — Coherent Sheaf Cohomology, Curves & Surfaces:** Graded free resolutions and Čech-vs-resolution cross-checks for $\mathbb{P}^n$, plane cubics, and quartic K3 surfaces. Serre duality residue pairings. $\operatorname{Ext}/\operatorname{Tor}$ sheaves. Higher direct images $R^i f_*$, flat base change and semicontinuity witnesses. Hidden-extension recovery in spectral sequences ($\mathbb{Z}/4$ vs $\mathbb{Z}/2 \oplus \mathbb{Z}/2$). Curve Riemann–Roch $L(D)$, Hurwitz ramification, elliptic curves and isogenies, surface intersection lattices, blowups ($E^2 = -1$), cubic-surface 27 lines, and Chow rings.
- [ ] **P5 — Étale/fppf Sites, Classifying Toposes, Stacks & Arithmetic:**
      Certified standard étale covers (e.g. $\mathbb{Q}[t,t^{-1},u]/(u^2-t)$
      contrasted with Zariski non-existence of $\sqrt{t}$ over $\mathbb{Q}(t)$),
      faithfully flat descent, syntactic sites for coherent/regular geometric
      theories, quotient groupoids and stacks $BG$ preserving inertia, and
      finite-field arithmetic / Frobenius zeta counts.
- [ ] **P6/P7 (staged across v1.4.5+ / v1.5+):** higher categories, truncated
      $\infty$-topoi & hypercovers (extending `core.effective`, `core.simplicial`,
      and `core.higher_algebra`), derived fiber products & cotangent complexes
      ($L_{A/K}$ degree $0$ + degree $-1$ obstruction homology), $K_0$ vs actual
      derived sheaf detectors, 2D Frobenius / Dijkgraaf–Witten finite TQFTs,
      and independent formal kernel replay (`core.certificate` + ADR-0047 Lean 4 / Agda / Rocq).
- [ ] **P8–P10+ (Beyond the Blueprint — Research-Grade Self-Verifying Mathematics & Differentiable Unification):**
      - **P8 — Elliptic Calabi–Yau & Modular Arithmetic Lab:** exact quasi-modular
        forms ($E_2, E_4, E_6, \Delta$, $\sigma_1/\sigma_3$ divisor counts),
        Tate's algorithm for Kodaira singular fibers ($I_n, II, III, IV, I_n^*, IV^*, III^*, II^*$),
        elliptic fibration discriminant/j-invariant classification, and actual
        derived torsion-sheaf vs numerical Hodge detectors.
      - **P9 — Condensed/Solid Algebra & Synthetic Differential Geometry Unification:**
        locally effective profinite/solid module presentations extending
        `core.sheaf.condensed`, exact Kähler-to-Taylor-tower AD bridges uniting
        scheme-theoretic jet functors (`make-jets`) with native arbitrary-order AD
        and covariant geometric chart transformations.
      - **P10+ — Self-Checking Mathematical Discovery & Post-LLVM Silicon Engine:**
        ADR-0067 Executable MIR + LLVM-free core/quickened VM + C11 AOT +
        `v1.4.5-accelerate` XLA/TPU lattice kernels powering `Noesis` conjecture
        synthesis whose proposals are 100% independently verified by pure-Eshkol
        certificate checkers and Lean 4 kernel replay (`tools/certcheck/`).

---

## v1.4.5-accelerate — the device runtime (date: joint rebaseline required) - PLANNED

Accelerator development may proceed in parallel with other work, but **publication order is mandatory: v1.4.0 → v1.4.1 → v1.4.5 → v1.5.0**. The previous Q1 2027 v1.4.5 target conflicts with the previous Dec 5, 2026 v1.5.0 target. Both release windows need a joint rebaseline. v1.5.0 slides if v1.4.5's device gates are not ready. v1.4.5 does not publish after v1.5.0.

**Focus:** The XLA backend reaches real accelerator silicon. Training as well
as inference for the geometric language model runs on TPU through Eshkol's own
PJRT client, and the whole language, not a tensor subset, compiles against it.

This is the build item that earns the v1.1-accelerate XLA claims on an accelerator: the compile pipeline existed, the device runtime did not. The program is nine planned gated stages. `scripts/run_xla_gate.sh` and the named `xla-tpu-ready` oracle are not present at the checked snapshot. Implement and bind a producer/trace for every stage before claiming gate coverage. ICC must grade the stages in dependency order. The prior v1.4.5 and v1.5.0 dates are under joint rebaseline.

- [ ] S0 build baseline: `ESHKOL_XLA_ENABLED` build against StableHLO's pinned
      LLVM, verifier-clean standard library, baseline recorded
      (`xla_backend_builds_and_baseline_recorded`)
- [ ] S1 PJRT round trip: compile a StableHLO module and execute it through
      the PJRT client on the CPU plugin, then on TPU (`xla_pjrt_cpu_roundtrip`)
- [ ] S2 Eshkol-S fragment and op-surface parity: every builtin classified
      device, host, or host-with-device-inner; the device-eligible fragment
      lowers to StableHLO with parity against the host runtime
      (`xla_op_surface_parity`; `stablehlo-fragment-coverage` oracle)
- [ ] S3 gradients on device against the exact-AD golden vectors
- [ ] S4 geometric decompositions: the hyperbolic, spherical and Euclidean
      primitives of the mixed-curvature model on device
      (`xla_geometric_parity`)
- [ ] S5 region formation: whole-language programs partitioned into device
      regions and host glue, so the rest of the language rides the fragment
      (`xla-region-formation` oracle)
- [ ] S6 multi-device sharding (`xla_multidevice_step`); advances from the
      v1.4.0 CPU-plugin PJRT interface spike to device sharding
- [ ] S7 bf16 numerics bounded (`xla_bf16_numerics_bounded`)
- [ ] S8 production ready: an end-to-end training run and inference for the
      geometric language model on TPU (`xla_tpu_production_ready`)
- [ ] Dynamic shapes through a shape-specialisation cache: compile per
      concrete shape, keyed by shape and dtype, bounded LRU; bounded dynamism
      only where padding beats recompilation
- [ ] LLVM compatibility stays version-guarded: the XLA build rides
      StableHLO's pinned LLVM while the ordinary lanes keep their range, one
      compatibility layer, never a migration

### GeoRefine Focal v1/v2, Swarms & MARL Accelerator Requirements (2026-12-29)

Integrated from the GeoRefine / Selenite-Focal (`attention`) hardware spec so
Selenite-Focal 27B (`v1` 7.74 GiB / `v2` ~5.0–5.5 GiB) executes whole-chip on
TPU `v6e` (32 GB HBM) and XLA GPUs for offline evolutionary swarms, GRPO/RLOO
MARL, and qLLM distillation without PyTorch/JAX glue:

- [ ] **P0 — Tile-fused lattice-quantised matmul (forward + frozen-weight transpose backward):**
      StableHLO / XLA (and TPU Mosaic/Pallas custom-call) lowering for Focal v1
      ($E_8$ 12/13/14-bit + 2-stage residuals) and Focal v2 ($\Lambda_{24}$ Leech /
      LLVQ 24-D + sparse salient residual) feeding the MXU (`BF16`/`FP8` with FP32
      accumulation) with **zero** dense `(M, K)` HBM weight materialisation
      (`rel_l2 < 1e-3` vs FP32 reference), including tiled transpose unpack-GEMM
      (`dL/dX = dL/dY @ W_packed`) for frozen-backbone LoRA training.
- [ ] **P0 — Fused Kronecker FWHT, static-bucketed GDN scan/step & chunked vocab log-prob:**
      Native $O(N \log N)$ Kronecker Walsh-Hadamard lowering ($N \in \{256, 512, 5120, 17408\}$),
      AOT-cached static batch/context buckets (`B ∈ {1, 8, 16, 32, 64, 128}`,
      `2k..64k`), fused Gated DeltaNet chunkwise prefill scan + recurrent decode
      step, compressed `embed_tokens` row-gather, and chunked `lm_head`
      selected-token log-prob reduction (fitting 1× `v6e` 32 GB chip at `B=32, 16k`).
- [ ] **P1 — Heterogeneous Multi-LoRA & zero-VRAM reference KL toggle:**
      Single compiled XLA graph applying one shared `W_packed` base GEMM across a
      batch plus segmented unrotated-input LoRA (`Y_i = W_packed(R X_i) + B_{r_i}(A_{r_i} X_i)`)
      indexed by `role_id[B]`, with `role_scale = 0.0` toggle for zero-VRAM
      `π_ref = π_Focal` KL computation.
- [ ] **P1 — Shared-prefix GQA, GDN state fork/rollback & ICI LoRA AllReduce:**
      Two-stage log-sum-exp shared-prefix GQA attention, explicit GDN recurrent
      state snapshot/fork/rollback buffers (`S_fork -> S_child[0..k-1]`), exact
      post-temperature/top-p behaviour-policy log-prob capture, and zero-TP
      data-parallel replicas with optical ICI `all_reduce`/`all_gather` strictly
      over the 25–80 MB LoRA adapters across `v6e-8`/`v6e-32`/`v6e-64` slices.


---

## v1.5.0-intelligence (date: conditional on v1.4.5 publication) - PLANNED

**Focus:** The full neuro-symbolic logic system: neural and symbolic computation flow bidirectionally, and the DBSP incremental-dataflow spine starts here and runs to v2.0.

Informed by the [Neuro-Symbolic Architecture](docs/future/NEURO_SYMBOLIC_COMPLETE_ARCHITECTURE.md).

**Flagship:** `core.dbsp` GA (W1) + native-product PGO in the release
workflow (ADR-0007 Phase 1).

- [ ] Symbol embeddings (learnable vector representations of KB symbols) —
      delivered by Noesis (term embeddings); upstreaming per ADR-0049
- [ ] Soft unification (differentiable similarity — gradients flow through matching) —
      delivered by Noesis (soft unification with gradients); upstreaming per ADR-0049
- [x] LSTM and GRU cells (standard recurrent neural architectures) —
      `core.ml.recurrent`, BPTT by the built-in reverse mode (ADR-0049)
- [ ] Differentiable logic programs (gradients flow through rule application) —
      delivered by Noesis (differentiable belief propagation); upstreaming per ADR-0049
- [ ] Attention over knowledge base (neural query mechanism over symbolic facts) —
      delivered by Noesis (attention unification); upstreaming per ADR-0049
- [x] Gradient estimators for discrete operations (Gumbel-Softmax, straight-through) —
      `stop-gradient` builtin; Gumbel-Softmax, straight-through, score-function
      estimators with their bias/variance properties tested (ADR-0049)
- [ ] Noesis M2 surface: HNSW, BPE, sparse tensors, int/complex tensors —
      HNSW (`core.ml.hnsw`), BPE (`core.ml.bpe`) and CSR sparse matrices
      (`core.ml.sparse`) delivered; int/complex tensor storage planned for
      v1.5.0 (ADR-0049)
- [x] Periodic (torus) averaging as a builtin: `T1`/`T2`-valued fields, Haar and
      angular means, evaluation at a phase map with full chain-rule
      propagation, support-disjointness bookkeeping, and the inverse of a
      directional derivative on the zero-mean subspace. `core.torus`
      (ADR-0050): exact on trigonometric polynomials, enclosure-bounded
      means for other fields; see
      [rigorous numerics](docs/reference/stdlib/rigorous_numerics.md)
- [x] Directed-rounding interval arithmetic becomes the default under
      `core.ad.interval`. **Partially SHIPPED in v1.3.5-evolve:** `fl-next-up`
      and `fl-next-down` carry `nextafter` into both engines, and
      `core.ad.rigorous_interval` / `core.ad.rigorous_taylor_models` are sound
      by construction behind an explicit `rigorous?` flag. In v1.5.0 (ADR-0050)
      that is the default path: every `core.ad.interval` operation is
      directed-rounding with no flag (the `rigorous?` argument is accepted and
      has no further effect), the relative-epsilon widening is retired, and
      `taylor-model` rounds its remainder upward from exact arithmetic
- [x] Rigorous compact-set bounds: supremum/infimum over a parameter box with
      adaptive subdivision on top of directed rounding and the Taylor models, so
      a compactness constant is produced rather than asserted. All three items
      are used step by step in
      [docs/design/NAVIER_STOKES_RESIDUAL_MECHANIZATION.md](docs/design/NAVIER_STOKES_RESIDUAL_MECHANIZATION.md).
      `core.ad.compact_bounds` (ADR-0050): `box-sup`, `box-inf`,
      `box-certify-bound` by branch and bound with mean-value enclosures and
      monotonicity pruning from interval gradients
- [ ] Assurance: A6 + A8 full race matrix; SymPy oracle becomes a release
      gate; machine-checked-invariants ramp begins (Taylor-tower semantics
      proof sketch)
- [ ] Codebase: decompose `vm_geometric.c`; ADR-0008 tooling core lands
      (`eshkol check` + LSP on a shared workspace-analysis core)
- [ ] W6 distributed: Tier-1 data-parallel + Tier-2 mesh bit-identity gate

v1.5.0 cannot publish before v1.4.5. Its former Dec 5, 2026 target is subject
to joint rebaseline with the former Q1 2027 v1.4.5 window; the v1.5.0 date
slides if v1.4.5 device gates are incomplete. ADR-0017 assigns the first
SBLC slice to v1.4.0; `scripts/run_sblc_gate.sh` is its gate.

Note: the arbitrary-order AD substrate this section used to stage here (P5/P7/P9/P10) shipped complete in v1.3.0-evolve, ahead of this plan. See
[Completed Automatic Differentiation](#completed-automatic-differentiation)
above.

---

## v1.5.1 (target: Q1 2027) - PLANNED

- [ ] DBSP circuits + resident A/B sessions with a hard steady-state bound
- [ ] Doc-truth gate becomes release-blocking (ratchet reaches zero
      unsupported claims in release-critical docs)

---

## v1.6.0-reasoning (target: Q2 2027) - PLANNED

**Focus:** Make the logic engine production-grade.

- [x] Backward chaining inference (Prolog-style goal-directed proof search with backtracking): `core.reasoning.prolog`, SLD resolution with cut, negation as failure and linear tabling (ADR-0051)
- [x] Forward chaining inference (production rules with fixed-point derivation): `core.reasoning.datalog`, stratified Datalog on recursive DBSP circuits
- [x] Constraint solving (finite domain constraints, SAT solver integration): `core.reasoning.fd` and the CDCL solver `core.reasoning.sat` with DRAT proofs
- [x] Knowledge graphs (RDF-style triple store with SPO/POS/OSP indexing): `core.reasoning.kg`
- [x] Knowledge graph embeddings (entity-relation-entity triples as learnable vectors): `core.reasoning.kge` (TransE, DistMult, ComplEx, RotatE)
- [ ] Staged AD ABI (ADR-0002 Phase G, ADR-0016 grafts): the dense primitive registry as a
      real table, cotangent-layout and error ABI first-class, strict-mode
      kernel flag
- [ ] W6 distributed: sharding annotations on the staged dense graph ->
      GSPMD multi-host + distributed DBSP
- [ ] Interval and Taylor-model tensor element types differentiable by the same
      operators (composing the shipped tensor towers with the shipped Taylor
      models), plus graded coefficient classes whose product and derivative
      rules hold by construction. **Element types built ahead of this rung
      (ADR-0050):** `core.ad.interval_tensor` tensors with interval, interval-jet
      and Taylor-model entries, differentiated by the native AD operators and
      by interval jets. Graded coefficient classes are planned for v1.6.0
- [x] Incremental knowledge-base evaluation for search over ansatz families (`core.reasoning.ansatz`):
      an ansatz family as a query whose answer updates incrementally as
      constraints are added, on the DBSP spine. Both items are used step by
      step in
      [docs/design/NAVIER_STOKES_RESIDUAL_MECHANIZATION.md](docs/design/NAVIER_STOKES_RESIDUAL_MECHANIZATION.md)

Note: sparse high-order AD tensors (P12), originally staged here, shipped
complete in v1.3.0-evolve.

---

## v1.6.1 (target: Q3 2027) - PLANNED

- [ ] DBSP traces + staged scratch plan (ADR-0007 Phase 2: staged dense
      graph + static memory plan)
- [ ] Region-safety machine-checked-invariant work begins

---

## v1.7.0-synthesis (target: Q3-Q4 2027) - PLANNED

**Focus:** Programs that write and improve programs.

- [ ] Neural-guided program search (beam search with neural scoring for candidate ranking).
      Substrate shipped: cost-ordered enumeration in `core.synthesis` whose
      component costs are the hook for a learned scorer; the learned search
      engines are in Noesis and their upstreaming is proposed in ADR-0052
- [x] Type-directed synthesis holes (`??` syntax — compiler searches for well-typed completions;
      [synthesis-holes.md](docs/reference/language/synthesis-holes.md), ADR-0052)
- [x] Graph Neural Networks (message passing, neighbourhood aggregation, graph attention;
      `ml.gnn` on `ml.autograd`, exact reverse-mode gradients, [gnn.md](docs/reference/stdlib/gnn.md))
- [x] Synthesis from input-output examples (inductive programming; `core.synthesis`: enumeration
      with observational equivalence, FlashFill and map/filter deduction, 42/42 benchmark tasks
      verified on held-out examples, [synthesis.md](docs/reference/stdlib/synthesis.md))
- [ ] Neural theorem provers (neural heuristic guides symbolic proof search, using v1.5 embeddings + v1.6 chaining).
      The learned prover is in Noesis; its upstreaming onto the v1.6 chainer is proposed in ADR-0052
- [ ] Recursive IVM; staged optimizer; program-capsule foundations (ADR-0005)
- [ ] Certificate emission and an independent checker (W2): a certified step
      emits its witnesses, interval endpoints, rounding direction and
      derivation chain, and a checker outside Eshkol re-verifies the
      certificate without trusting the compiler — the transferable-trust
      endpoint for
      [docs/design/NAVIER_STOKES_RESIDUAL_MECHANIZATION.md](docs/design/NAVIER_STOKES_RESIDUAL_MECHANIZATION.md)
  - [x] Certificates and the independent checker (ADR-0047): `core.certificate`
        emits fourteen kinds of certificate (rank, determinant, Smith normal
        form, linear solution and solve enclosure, PSD, integer and Q[x] gcd,
        polynomial identity, Pratt primality, polynomial and Taylor-model
        ranges with exact interval endpoints and the rounding direction,
        cocycle, cohomology class) as `eshkol.certificate.v1` claims extending
        `core.transcript`; `tools/certcheck/eshkol_certcheck.py` re-verifies
        each from its witness with the Python standard library alone and a
        stated trusted base; a tamper suite shows every resealed false claim
        rejected; `(certify (f ...))` emits a certificate at run time on the
        native and VM paths
  - [ ] Derivation chains linking certificates by id, and a validated
        Taylor-model remainder in place of the sampled-bound premise (Planned
        for v1.7.0)

---

## v1.8.0-platform (target: Q4 2027) - PLANNED

**Focus:** Eshkol runs on everything, controls everything.

Informed by the [Multimedia System Architecture](docs/future/MULTIMEDIA_SYSTEM_ARCHITECTURE.md).

- [x] Cross-platform windowing: X11, Cocoa and offscreen backends with pixel surfaces ([PLATFORM_LAYER.md](docs/platform/PLATFORM_LAYER.md), ADR-0053); Wayland and Win32 Planned for v1.8.1
- [x] Event system (keyboard, mouse, touch, window events): per-window thread-safe queues, platform-independent key codes
- [x] Real-time audio with callback-based I/O: CoreAudio, ALSA and a null real-time clock; lock-free queue mode, underrun/overrun/latency counters; WASAPI Planned for v1.8.1
- [x] MIDI input/output: CoreMIDI, ALSA sequencer and in-process loopback
- [x] Vulkan compute inside the ordinary GPU dispatch on Linux (`libvulkan.so.1`), cross-checked bit for bit against the CPU path ([VULKAN_COMPUTE.md](docs/platform/VULKAN_COMPUTE.md))
- [ ] Vulkan compute loader bindings for Windows (`vulkan-1.dll`) and Apple (`MoltenVK`), extending `lib/backend/gpu/gpu_vulkan.c` with zero link-time dependency
- [ ] OpenCL compute backend (`ESHKOL_GPU_OPENCL`) inside the ordinary `eshkol_gpu_*` dispatch: runtime-loaded (`libOpenCL.so.1` / `OpenCL.dll`), zero link-time dependency, bitwise per-device `cl_khr_fp64` admission probe, and automatic CPU fallback for legacy/non-Vulkan hardware
- [x] Embedded cross-compilation: Cortex-M4, AArch64, RV32IMAC and RV64GC bare metal with a freestanding runtime subset ([EMBEDDED_TARGETS.md](docs/platform/EMBEDDED_TARGETS.md))
- [ ] `core.memory` as a Z-set; resident recurrent AD

Multi-GPU and multi-node dispatch is no longer gated behind "demonstrated demand" here. It is W6's ladder. Tier 1 PJRT/XLA multi-device lands at v1.4.0, and GSPMD multi-host at v1.6.x. This section keeps only the single-machine platform surface.

---

## v1.8.1 (target: Q1 2028) - PLANNED

- [ ] Resident-agent circuit pilot
- [ ] Closed-world whole-program optimisation (ADR-0007 Phase 3)
- [ ] W6 distributed: fault tolerance / elasticity (checkpoint/restart
      pulled forward from what was v1.9.1 below)

---

## v1.9.0-types (target: Q1-Q2 2028) - PLANNED

**Focus:** The type system becomes a proof system.

- [x] Full dependent type enforcement (compile-time errors, not just warnings) — ADR-0042:
      the checking direction of bidirectional checking (lambdas, applications, `let`, `define`,
      `(: name type)` declarations, `the`), Pi and Sigma types, universe levels, length-indexed
      vectors and `define-type` families, definitional equality by normalisation; a failed
      dependent obligation is a compile-time error in every mode, `--types=strict` makes every
      type error one; the bytecode VM refuses the same programs. Runtime checks of indices not
      known statically: Planned for v1.9.1
- [x] Refinement types (`(Refine Integer (> x 0))` with SMT solver integration): built-in decision procedure (Omega test, exact simplex, congruence closure) and optional z3 backend, ADR-0044
- [x] Effect types (tracking `Pure`, `IO`, `State`, `Exception` at the type level) — inferred effect rows with effect polymorphism, `declare-effects` enforced under `--strict-types` (ADR-0045)
- [x] Algebraic effects and handlers (structured side-effect management) — `define-effect`, deep and shallow `handle`, multi-shot resumptions, `core.effects` (state, reader, writer, exceptions, choice, generators, async) on native JIT, AOT and the VM (ADR-0045)
- [x] Row polymorphism for records (structural subtyping) (ADR-0046)
- [x] Higher-rank types (rank-2 polymorphism for combinators) (ADR-0046)
- [x] Session types for communication protocols (ADR-0046)
- [ ] `IncrementalizePass` (DBSP incrementalization as a compiler pass)
- [x] HoTT identity types, univalence and higher inductive types: a cubical kernel with path induction, transport, function extensionality, computing univalence, the circle, suspensions and truncations; the fundamental group of the circle computed by encode-decode (ADR-0043, `(hott ...)` / `(hott-eval ...)`, all engines)

---

## v1.9.1 (target: Q2 2028) - PLANNED

- [ ] Checkpoint/restart; session protocol
- [ ] AD-aware debugger/profiler (inspect dual numbers, reverse tape,
      Taylor coefficients, region lifetimes) on the ADR-0008 execution core

---

## v1.9.2 (target: Q3 2028) - PLANNED

- [ ] Spill tier
- [ ] Reflective self-modification (capsule `psi_program` updates)

---

## v2.0-starlight (target: Q4 2028) - RESEARCH

**Focus:** Quantum computing meets formal verification, and the AD/DBSP
lines converge into one primitive.

Leverages OALR linear types (no-cloning theorem) and AD (variational circuits).

### Unified differentiation
- [ ] Unified `differentiate` primitive: `numeric` and `incremental`
      interpretations over the closed world (W1 endpoint)
- [ ] Typed-static-reverse (#216) north-star work begins only after the
      resident tape (#214) has a public training win

### Quantum Type System
- [x] Qubit type with linear resource tracking - SHIPPED in v1.3.4-evolve.
      Shipped as a **warning-level type annotation** (conformity audit item a7,
      corrected 2026-08-25 from "no-cloning enforced at compile time": a clone
      printed `[WARN]`, exited 0 and wrote a runnable binary). **Made a real
      compile-time error in v1.3.5:** a linearity violation now stops code
      generation, exits nonzero and writes no artefact in the DEFAULT mode, not
      only under `--strict-types`; `--unsafe` remains the documented bypass.
      Enforcement is a worst-case-path analysis of the binder's own body
      (`TypeChecker::analyzeLinearUses`), covering `define`/`lambda` parameters
      and `let` bindings, `if` branch-exclusivity, sequences and short-circuit
      forms, and `let` alias chains. **Extended in the same release** to the
      remaining control-flow forms — `cond`, `case`, `when`, `unless`, `do`,
      `guard`, `match` and `set!` are all walked, clause ladders by their exact
      worst path — to alias laundering through an immediately applied `lambda`
      and through a `set!` move, and to rejecting a bare linear reference stored
      into an untyped container. **VM engine parity closed**: the bytecode VM
      runs the same judgment (not a second implementation), so source execution
      and `--emit-eskb` both refuse a violating program and write no bytecode.
      **Remaining BUILD ITEMS**, each announced per binding on stderr rather
      than silently assumed, and specified in
      `docs/COMPLETE_LANGUAGE_SPECIFICATION.md` 3.6.8: loop-carried accounting,
      so a named `let` or `do` whose body names the qubit can be ruled on rather
      than reported undecidable; a `guard` whose handler names the binding;
      `call/cc` re-entry; once-closures / affine closure typing for dynamic
      duplication; and the last name-keyed residue — a qubit returned from a
      function with an unannotated return type, which needs interprocedural
      inference and is what ADR-0004's **place-keyed** PlaceId/FlowEnv closes,
      for linear types and ownership `move` alike (ADR-0004, ADR-0000
      Stage 12).
- [x] Quantum register types `qreg<n>` with compile-time dimension - BUILT for
      v2.0-starlight (ADR-0048, `core.quantum`): `qreg<e>` / `qidx<e>` with linear
      index expressions unified at every call, value-dependent sizes
      (`(qalloc qr 3) : qreg<3>`), linear on the `Qubit` judgment (no-cloning,
      no-discard, measurement consumes); mismatches fatal on both engines
- [x] `define-quantum-region` scoping for qubit allocation and deallocation -
      BUILT for v2.0-starlight (ADR-0048): region capability `qregion`, compile-time
      unconsumed-qubit, discard and escape checks, run-time guards for untyped code
- [ ] Quantum region compilation, QAOA — on the quantitative types from v1.9.
      BUILT for v2.0-starlight on today's linear judgment (ADR-0048): regions
      compile (optimise, route) each block before measuring; QAOA in
      `core.quantum.qaoa`. Moving the register rules onto the v1.9
      quantitative type theory follows ADR-0048's interface section

### Quantum Operations
- [x] Gate primitives: H, CNOT, Rz, T, S, SWAP, Toffoli, arbitrary unitaries - SHIPPED in v1.3.3-evolve
- [x] Measurement with classical outcome - SHIPPED in v1.3.3-evolve
- [x] Circuit compilation and optimisation (gate fusion, qubit mapping) - BUILT
      for v2.0-starlight (ADR-0048): fusion, commutation cancellation, phase
      folding, ZX resynthesis through `core.monoidal.zx`, SABRE routing, exact
      equivalence over Q(zeta_m), lowering to Moonlab
- [x] AD integration for variational algorithms - SHIPPED in v1.3.3-evolve (custom-VJP tape nodes carry Moonlab's exact adjoint)

### Hybrid Classical-Quantum
- [x] Variational Quantum Eigensolver (VQE) - SHIPPED in v1.3.3-evolve
- [x] Quantum Approximate Optimization Algorithm (QAOA) - BUILT for
      v2.0-starlight (ADR-0048): MaxCut and weighted MaxCut, exact AD gradients,
      p=1 closed forms, Moonlab evaluation with Moonlab's exact adjoint gradient
- [x] Quantum machine learning (parameterised circuits with AD) - SHIPPED in v1.3.3-evolve
- [x] Integration with Moonlab quantum simulator - SHIPPED in v1.3.3-evolve; pinned to Moonlab v1.2.0 in v1.3.4-evolve

### Performance gates (W3 endpoint)
- [ ] >=10k steps with no recompile, 1 primal + 1 reverse pass, zero
      post-warmup allocations, GEMM-dominated staged throughput >=80% of
      native vendor-BLAS; application/kernel IR PGO (ADR-0007 Phase 4)

### Distributed gates (W6 endpoint)
- [ ] Tier 1: >=85% scaling efficiency at 8 devices
- [ ] Tier 2: bit-identical gradients at any node count, zero post-warmup
      allocations per rank

### Formal Verification
- [ ] Integration with proof assistants (Lean) for certified compilation —
      the Lean kernel export re-checks the compiler on the normative
      corpus, and "HoTT-inspired" is retired as a claim in favour of this
      concrete, checkable one (ADR-0004)
  - [x] First stage on the data side (ADR-0047): the decidable finite facts
        of certificates (determinants, ranks, Smith forms with unimodular
        transforms, Bezout gcds, Pratt trees, cocycle and coboundary
        identities) export to Lean 4 theorems proved by `decide` in the
        kernel, on Lean core alone
- [ ] Quantitative type theory for unified linear/quantum resource tracking
- [ ] Lean-certified formal verification of the validated-AD Taylor models
      (P8) already shipped in v1.3.0-evolve (`taylor-model`, `tm-range`,
      `tm-eval`) — proving the interval-remainder enclosures sound and
      order-tightening, beyond the current dense-sampling remainder
      estimate

---

## Release Timeline

| Version | Date | Theme | Key Deliverables |
|---------|------|-------|-----------------|
| **v1.1.13** | Apr 2026 | Accelerate | Windows ARM64, 16-lane release matrix, VM closure fixes, mobile site |
| **v1.2** | May 2026 | Scale | Model serialization, Python bindings, image I/O |
| **v1.3.0-evolve** | Jul 2026 | Evolve | **SHIPPED.** R7RS libraries, string interpolation; arbitrary-order AD **P0–P12 complete** (Taylor towers, exact coefficients, GUW multivariate, reverse-over-Taylor, tensor towers, Taylor models, sparse tensors — closes ESH-0118, delivered ahead of the original P1-only plan); full R7RS conformance (34/34 vs. chibi-scheme); TCO/closure/memory robustness hardening; permanent adversarial-testing infrastructure |
| **v1.3.1 → v1.3.4-evolve** | Jul-Aug 2026 | Evolve | **SHIPPED 2026-08-19** (tag `v1.3.4-evolve`, commit `694c3179`). v1.3.1: flat memory for resident/daemon loops, iterative reader. v1.3.2: thread-safe regions, deeper evacuation. v1.3.3: opt-in differentiable quantum computing (Moonlab VQE/CHSH), ML-KEM post-quantum crypto, `core.dbsp` incremental dataflow, 100% executable language coverage. v1.3.4: automatic per-iteration reclamation matching explicit regions (ESH-0214e), race-free `parallel-map`, exact gradients through every callable form on the LLVM backend (the bytecode VM's `divergence`/`curl` were still central-difference FD at the v1.3.4 cut; converted to exact forward duals in v1.3.5-evolve by #487), shortest-round-trip float printing, checked `(the <type> expr)` ascription + predicate narrowing, linear `Qubit`, high-precision numerics (Ozaki-II exact/fast GEMM, mixed-precision `linear-solve`, `i128`), Moonlab v1.2.0 (QGT/QNG), full hosted-VM tensor-matmul parity. Plus the consumer-hardening correctness wave: fatal compile diagnostics, tag-decided exactness on both engines, exact-point differentiation, same-unit `define-library` on all three back ends, a real `--shared-lib` (#377), the portable event loop, the fixed-point/`i128` accumulation engine, region handles, **the qLLM bridge implementation (#386/#392 — the completion the v1.1 line above claimed early)**, and embedding/Fréchet-mean backward passes. **Release gates** (RELEASE_NOTES.md, measured on the release cut): aggregate suite 45/45 suites / 770 tests; CTest 190/190 (remeasured 2026-08-25 against `4bf871a0`, `evidence/audit/07_ctest.log`; corrects the stale 183/183 figure); executable language coverage 1,106/1,106 (100.0%, canonical count — corrects the stale 1,091/1,091 figure, conformity audit item d3); SICP full-book gate 88/88; reference-Scheme differential 34/34 AGREE vs. chibi-scheme 0.12.0; VM parity differential 188/188 (remeasured 2026-08-25, `evidence/audit/06_vm_parity.log`; corrects "184/184", the corpus-differential count, not the full manifest) over a 956-row manifest (581/331/44) plus 328 further names in `tests/vm_parity/SURFACE_BASELINE.tsv` outside that ledger; qLLM oracle gate 10/10; ICC readiness 100, verdict `ready` |
| **v1.3.5-evolve** | 2026-09-22 | Consolidation | **SHIPPED 2026-09-22** (tag `v1.3.5-evolve`). A parser with no recursion budget (16,000 levels on an 8 MiB stack, explicit continuation stack through parse, type check and codegen); dense tensor autodiff executing end to end (SW-48); `tensor-apply` calling the callable rather than a builtin name; the bytecode VM reclaiming memory under `with-region` (VM OALR Stage-1 evacuator, #461); multi-shot continuations on all three engines (#491); certified enclosures; one constant-curvature geometry implementation (#498, #499); validated ESKM v1 model I/O with atomic publication; compiler assurance measured against deliberate mutations; the exact tower and `core.exact_linalg`; every callable builtin first-class on both engines; EREPL v1; LLVM 18-24. CTest, parity and coverage are measured at the tagged commit and recorded in the release notes. |
| **v1.3.6-evolve** | 2026-10-19 | Evolve | **SHIPPED 2026-10-19** (tag `v1.3.6-evolve`). The 46 mathematics examples documented with the scope of each result (#742); certified mixed exact/inexact intervals (#727); AOT loop RSS for the confirmed shapes (#729); the package contract documented (embedding SDK stays v1.4.1); checked allocation failures (#721); ESKM v2 as a gated experiment (#722); exact browser numerics (#744); UTF-8-complete hashing and reusable output-string ports (#748); on-demand cuBLAS (#740); measurement-bound publication. See [the reconciled release ladder](docs/RELEASE_LADDER.md). |
| **v1.4.0-connection** | 2026-12-16 | Systems profile | **SHIPPED 2026-12-16** (`c0a9b9933`). O(1) event-loop scaling, TCP/UDP/TLS resource leases, Unix sockets, HTTP/WebSocket, bounded native HTTP SSE streaming, linear resource types (`--strict-resources`), Darwin Seatbelt and Linux seccomp/Landlock subprocess sandboxing, deterministic socket collectives, arbitrary-depth nested differentiation (ADR-0057), unified curvature chart (ADR-0018), finite decidable mathematics (`core.sheaf`/`topos`/`ring`/`category`), Verificatum ADR-0061 proof replay, Metal FP64 crossover dispatch, zero-waiver VM parity (`1,007/1,007 vm-supported`), lazy-bitcode JIT optimization, adversarial security hardening, and shared-library tail-transfer export ordering (#845, #956). |
| **v1.4.1-connection** | 2026-12-23 | ABI, SDK & MIR | **PREPARED FOR PUBLICATION 2026-12-23** (`tests/coverage/release_record.json`). OALR ABI v2 default (`ADR-0012` Stages 0–6), packaged Embedding SDK (`Eshkol::ffi`), 300k-hop VM portable tail transfer, `Eshkol-Core` HIR (`ADR-0066`), Executable MIR & zero-LLVM ISO C11 AOT (`ADR-0067`), introspective offline CLI/REPL documentation, `vm_run.c`/`bignum.cpp`/`CMakeLists.txt` modularization, PGO training harness, and F4/FGLM Gröbner extensions. |
| **v1.4.5-accelerate** | Joint rebaseline required (old target Q1 2027) | Device runtime | Nine XLA stages through accelerator training/inference; publish before v1.5.0; not shipped |
| **v1.5.0-intelligence** | Conditional; joint rebaseline required (old target 2026-12-05) | Intelligence | `core.dbsp` GA, native PGO, Noesis M2 surface, symbol embeddings, differentiable logic, LSTM/GRU; W6 Tier-1 data-parallel + Tier-2 native-mesh bit-identity gate *(high-order AD P5/P7/P9/P10 already delivered in v1.3.0-evolve, ahead of schedule)* |
| **v1.5.1** | Q1 2027 (prior target) | — | DBSP circuits, resident A/B sessions, doc-truth gate becomes release-blocking |
| **v1.6.0-reasoning** | Q2 2027 | Reasoning | Backward/forward chaining, constraint solving, knowledge graphs, staged AD ABI; W6 GSPMD multi-host *(sparse high-order AD tensors P12 already delivered in v1.3.0-evolve, ahead of schedule)* |
| **v1.6.1** | Q3 2027 | — | DBSP traces + staged scratch plan, region-safety machine-checked-invariant work begins |
| **v1.7.0-synthesis** | Q3-Q4 2027 | Synthesis | Neural-guided search, program synthesis, GNN, recursive IVM |
| **v1.8.0-platform** | Q4 2027 | Platform | Windowing, audio, Vulkan, embedded targets, `core.memory` as Z-set |
| **v1.8.1** | Q1 2028 | — | Resident-agent circuit pilot, closed-world WPO, W6 fault tolerance/elasticity |
| **v1.9.0-types** | Q1-Q2 2028 | Types | Dependent types, effects, algebraic effects, session types, `IncrementalizePass` |
| **v1.9.1** | Q2 2028 | — | Checkpoint/restart, session protocol, AD-aware debugger/profiler |
| **v1.9.2** | Q3 2028 | — | Spill tier, reflective self-modification |
| **v2.0-starlight** | Q4 2028 | Starlight | Unified `differentiate` primitive, quantum region compilation, QAOA, formal verification (Lean kernel export); training-grade performance gates; W6 gates per tier |

> **Re-dating note (historical):** the maintainer ruling R1 was executed
> 2026-08-24 and the ladder was re-staged 2026-09-10. The 2026-09-10 target
> dates and ordering are now superseded by the 2026-09-28 owner ruling:
> publication must follow v1.4.0 → v1.4.1 → v1.4.5 → v1.5.0, and the old
> v1.4.5 Q1 2027 / v1.5.0 Dec 5, 2026 windows require joint rebaseline.
> v1.5.0 slides if v1.4.5 device gates are not ready. See
> the "Development workstreams" section above for the
> six workstreams every release now draws from, and the point-release rows
> (v1.4.1, v1.5.1, v1.6.1, v1.8.1, v1.9.1, v1.9.2) for the finer-grained
> staging.

> **Arbitrary-order AD (Taylor-tower) track — SHIPPED.** Phases P0–P12 were
> originally planned to thread through the version themes above as enabling
> substrate; instead all 13 phases landed complete in v1.3.0-evolve. See
> [`docs/AD_CAMPAIGN.md`](docs/AD_CAMPAIGN.md) for the as-planned phase →
> version → ICC-gate map and [CHANGELOG.md](CHANGELOG.md) for the as-shipped
> detail. Each phase was gated by an `ad-*` ICC oracle criterion.

---

## Component Status

### Core Compiler
- [x] Parser - Complete
- [x] Type Checker - Complete
- [x] LLVM Backend - Complete (61 `*codegen*.cpp` modules totalling 114,699 lines; `lib/backend/llvm_codegen.cpp` decomposed to 1,096 lines from its historical v1.3.5 monolith)
- [x] Zero-LLVM HIR & Executable MIR - Complete (`lib/hir/` 42,792 lines across 17 files; `lib/mir/` 4,888 lines across 5 files lowering to ISO C11 AOT and ESKB bytecode)
- [x] Module System - Complete
- [x] Macro System - Complete

### Automatic Differentiation
- [x] Forward Mode - Complete
- [x] Reverse Mode - Complete
- [x] Nested Gradients - Complete (32-level tape stack)
- [x] Vector Calculus - Complete (8 operators)
- [x] Arbitrary-Order Taylor Towers (v1.3.0-evolve) - Complete (P0-P12: exact
      coefficients, GUW multivariate, reverse-over-Taylor, tensor towers,
      validated Taylor models, sparse tensors, differentiable control flow,
      checkpointed reverse, tower-based numerics)

### Memory Management
- [x] Arena Allocation - Complete
- [x] OALR System - Complete
- [x] Ownership Tracking - Complete
- [x] Escape Analysis - Complete

### Standard Library (v1.1)
- [x] Core Functions (60+ list ops, 30+ string utils) - Complete
- [x] Math Library (linear algebra, statistics, ODE solvers) - Complete
- [x] Signal Processing (FFT, filters, window functions) - Complete
- [x] ML Library (optimisers, activations, normalisation) - Complete
- [x] Web Platform (80+ DOM API functions, WASM target) - Complete
- [x] JSON/CSV/Base64 Support - Complete

### Development Tools
- [x] REPL with JIT (stdlib preloading, cross-eval persistence) - Complete
- [x] Compiler (eshkol-run, AOT + script mode) - Complete
- [x] Package Manager (eshkol-pkg, TOML manifest) - Complete
- [x] LSP Server (diagnostics, completion, hover) - Complete
- [x] VSCode Extension (syntax highlighting, LSP client) - Complete
- [x] Test Suite (46 suites, 1,667 CTests) - Complete

### v1.1-accelerate (Complete)
- [x] XLA Backend (StableHLO/MLIR + LLVM-direct) - Complete
- [x] GPU Acceleration (Metal SF64 + CUDA cuBLAS) - Complete
- [x] SIMD Vectorisation (SSE/AVX/NEON) - Complete
- [x] Parallel Primitives (work-stealing thread pool) - Complete
- [x] Exact Arithmetic (bignums + rationals + complex) - Complete
- [x] Consciousness Engine (logic, inference, workspace — 22 builtins) - Complete
- [x] ML Framework (75+ builtins: activations, losses, optimizers, CNN, transformers) - Complete
- [x] Signal Processing (FFT, filters, window functions) - Complete
- [x] R7RS Extensions (call/cc, dynamic-wind, bytevectors) - Complete

### v1.1.12 Additions
- [x] Production Bytecode VM (555+ builtins, 176/176 tests, dual number AD) - Complete
- [x] eshkol.ai Website (Eshkol→WASM, browser REPL, interactive tutorials) - Complete
- [x] GitHub Pages Deployment - Complete

### v1.1.13 Additions
- [x] Native Windows ARM64 (VS 2022 + ClangCL + LLVM 21 aarch64) - Complete
- [x] 16-lane release matrix with per-arch LLVM SDK caching - Complete
- [x] VM closure bug fixes (named-let nested closure PC + native 252 upvalue relay) - Complete
- [x] Windows setjmp hardening (x64 frameaddress, ARM64 sponentry) - Complete
- [x] Mobile-responsive website + browser REPL error display - Complete

### Planned (v1.3.5+)
- [x] Model Serialisation + Python Bindings — v1.2 (shipped)
- [x] R7RS Library System + String Interpolation + arbitrary-order AD — v1.3.0-evolve (shipped)
- [x] VM region evacuator (with-region reclaims on the bytecode VM) — v1.3.5 (shipped, #461)
- [x] Networking + Linear Resource Types — v1.4.0-connection (shipped)
- [ ] Distributed computing, two-tier (W6: PJRT/XLA scale + native-mesh exact
      allreduce) — PJRT CPU spike and socket collectives shipped in v1.4.0,
      multi-node gates at v2.0 (see the "Development workstreams" section above)
- [ ] Neuro-Symbolic Bridge — v1.5.0-intelligence
- [ ] Backward Chaining + Knowledge Graphs — v1.6.0-reasoning
- [ ] Program Synthesis + Neural Search — v1.7.0-synthesis
- [ ] Platform Abstraction (windows, audio, embedded) — v1.8.0-platform
- [ ] Advanced Type Theory (dependent, effects, algebraic) — v1.9.0-types
- [ ] Quantum Computing + Formal Verification — v2.0-starlight

---

## Research Directions

**Active Research:**
- Polyhedral optimisation for nested tensor loops
- Linear type systems for hardware resources — shipped for `Qubit` in
  v1.3.4-evolve and generalised to sockets/TLS/file handles (`--strict-resources`)
  in v1.4.0-connection
- Neuro-symbolic bridging — differentiable symbolic operations (v1.5.0)
- Effect systems for purity tracking and algebraic effects (v1.9.0/v2.0)
- Exact, bitwise-reproducible distributed computing (W6 Tier 2: i128/
  fixed-point deterministic allreduce, multi-node bit-identity as a mesh-CI
  parity gate) — differentiated from throughput-only distributed ML, not a
  parity chase against it

**Exploratory Research:**
- Quantum machine learning — AD through parameterised quantum circuits
- Probabilistic programming with exact inference via factor graphs
- Formal verification of automatic differentiation correctness
- Hardware-software co-design for quantum-classical hybrid systems
- Self-improving programs via gradient descent on code embeddings

---

## Community Engagement

**Open Source Development:**
- GitHub repository with MIT license
- Active issue tracking and PR reviews
- Quarterly release cycle
- Community contribution guidelines

**Academic Partnerships:**
- University curriculum integration
- Research collaborations
- Conference presentations
- Student project sponsorship

**Enterprise Support:**
- Professional consulting
- Custom feature development
- Training and workshops
- Priority support

---

## How to Contribute

We welcome contributions in all areas:

**Core Development:**
- Implement planned features
- Optimise existing code
- Fix bugs and issues
- Improve test coverage

**Research:**
- Explore new AD techniques
- Investigate type system extensions
- Study memory management innovations
- Publish findings

**Documentation:**
- Improve user guides
- Write tutorials
- Create examples
- Update specifications

**Ecosystem:**
- Develop libraries
- Create tools
- Build integrations
- Share use cases

See [CONTRIBUTING.md](CONTRIBUTING.md) for detailed contribution guidelines.

---

*Last Updated: 2027-01-01 (v1.4.1-connection PREPARED FOR PUBLICATION documentation pass. v1.4.0-connection recorded as SHIPPED 2026-12-16. v1.4.1-connection PREPARED FOR PUBLICATION 2026-12-23 with OALR ABI v2 default, packaged Embedding SDK, Executable MIR / zero-LLVM C11 AOT, `Eshkol-Core` HIR, introspective CLI docs, and the Open Mathematical Type System Programme `N01–N33` / `ADR-0068` / `ADR-0069` recorded alongside `ROADMAP.md` and `docs/design/MATH_TYPE_SYSTEM_PROGRAMME.md`. Previously 2026-12-02, v1.4.0-connection documentation pass, and 2026-10-09, v1.3.6-evolve documentation pass. The v1.3.6 section records what the release contains, each item with its pull request, and its timeline row replaces the conditional scope. The README headline view follows the publication order v1.4.0 → v1.4.1 → v1.4.5 → v1.5.0. Previously 2026-09-28, release ladder reconciliation. v1.3.6 conditional scope, ADR-0000 attainment corrected to 2/14 + 1 partial, ADR-0012 remaining Stages 3-6, v1.4.5 publication before v1.5.0 with joint rebaseline, branch portfolio findings and gate/ICC gaps recorded. The v1.3.5 source was internally released 2026-09-22 and publicly published 2026-09-27. Its frozen verification record remains bound to its tagged commit. Previously 2026-09-22 (v1.3.5-evolve release. The v1.3.5 section rewritten against what the cut contains, its follow-up queue added, SW-48 recorded COMPLETE, and the 2026-09-10 ladder staging recorded. That staging put v1.4.5 after v1.5.0; it is superseded by the required publication order and joint rebaseline above. The DBSP spine was threaded v1.5 to v2.0. Previously 2026-08-28, v1.3.5-evolve release documentation audit. Carried items named, ADR-0000 attainment remeasured against the tree, ADR-0012 staged migration added to v1.4.1. Previously 2026-08-25, v1.3.5 documentation wave. Re-dated ladder, six standing workstreams, distributed computing promoted to W6; plus the 2026-08-25 conformity-audit resolution pass layered on top. ADR-0000 cross-reference, engine-qualified AD/parity claims, remeasured gate numbers)*

*The arbitrary-order automatic-differentiation (Taylor-tower) campaign — phases
P0–P12, spanning core high-order AD, exact-coefficient and tensor-valued towers,
GUW multivariate recovery, differentiable control flow, and validated Taylor
models — shipped complete in v1.3.0-evolve rather than being threaded through
the version themes above as originally planned. It is the
differentiable-programming substrate for the neuro-symbolic (v1.5.0–v1.7.0) and
quantum/formal-verification (v2.0) arc, and its successor, the unified
`differentiate` primitive (W1), is the v2.0 endpoint. See
[`docs/AD_CAMPAIGN.md`](docs/AD_CAMPAIGN.md).*

*Eshkol v1.1-accelerate is complete with 47/47 roadmap items delivered plus the v1.1.12 and v1.1.13 additions (production VM, web platform, browser AD, Windows ARM64, mobile site). The v1.3 line shipped through v1.3.5-evolve (2026-09-22) and v1.3.6-evolve (2026-10-19), and v1.4.0-connection is scheduled for 2026-12-11. Each release requires verification bound to its tagged commit. The roadmap progresses through data & deployment (v1.2-scale), language maturity (v1.3-evolve), consolidation (v1.3.5), networking & resources (v1.4.0-connection), the ABI & embedding SDK release (v1.4.1), accelerator device runtime (v1.4.5-accelerate), neuro-symbolic intelligence (v1.5.0-intelligence), symbolic reasoning (v1.6.0-reasoning), program synthesis (v1.7.0-synthesis), platform & hardware (v1.8.0-platform), advanced type theory (v1.9.0-types), and quantum computing with formal verification (v2.0-starlight). v1.4.5 must publish before v1.5.0. W6's development work proceeds in parallel, and publication order is fixed.*
