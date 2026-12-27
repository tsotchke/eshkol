---
kind: explanation
status: current
owner-area: language
since: v1.4.1-connection
sources:
  - ROADMAP.md
  - docs/design/adr/0066-eshkol-core-sequent-dill-hir.md
  - lib/hir/hir_lower_vm.cpp
  - lib/hir/hir_lower_llvm.cpp
  - lib/core/os_self_host_native.inc
  - lib/backend/eskb_reader.c
---

# ADR-0067: Executable MIR, LLVM Independence, Lisp-Family Unification, and Ecosystem Bridge

**Status:** Accepted (Post-`v1.4.1-connection` Canonical Architecture Program)
**Date:** 2026-12-27
**Authors:** Eshkol Architecture Team (synthesizing Antigravity + Astra `gpt-6.3-astra` `xhigh` codebase audit at `dd0c14d17`)
**Amends:** `ADR-0001` (adds opt-in `managed` allocation domain alongside deterministic OALR `region` and `shared` domains), `ADR-0066` (splits delivery into three parallel programs and moves production HIR/MIR convergence to Phase 0)
**Related:** `ADR-0000`, `ADR-0006`, `ADR-0012`, `ADR-0026`, `ADR-0045`, `ADR-0066`, `ROADMAP.md`, `docs/RELEASE_LADDER.md`, `docs/NOESIS_TRAJECTORY.md`

---

## 1. Context & Unified Architectural Thesis

Lisp-family unification (Scheme/R7RS, Common Lisp, Clojure, Racket) and breaking Eshkol's mandatory dependence on LLVM are **one single architectural project**, not two competing roadmaps. Both share the exact same prerequisite: **a complete, verified, backend-independent Executable MIR** below `Eshkol-Core` HIR, paired with a single production frontend and a versioned runtime ABI.

Today (as of `v1.4.1-connection`), Eshkol has three parallel compilation paths (`C++ AST -> LLVM`, `C VM parser/compiler -> ESKB -> VM/WASM`, and `Freestanding OS -> ELF64`), with `Eshkol-Core` HIR (`ADR-0066`) running alongside the production compiler rather than driving it. Meanwhile, mandatory LLVM coupling imposes heavy SDK/binary footprints, ~70-minute cold macOS Intel CI builds, LLVM major-version churn (`18 -> 21 -> 23`), ORC/LLJIT complexity, and AArch64 `MachineScheduler` blowups on wide dispatchers.

This ADR establishes the durable, dependency-ordered architecture that serves **Eshkol core, Noesis, Selene, Eshkol utilities (`eshkol-pkg`, `eshkol-lsp`, Fieldbook, PAIP/SICP/Little Schemer/`eshkol-blc`), and our cross-language/cross-repo Bridge** across the lifespan of the project.

---

## 2. Splitting ADR-0066 into Three Parallel Programs

To ensure deep type-theory research never blocks shipping an LLVM-free SDK, fast native compilation, or `#lang cl`, `ADR-0066` is reorganized into three independently advancing programs:

1. **Program I — Executable Eshkol-Core (Release-Critical):**
   Binding-resolved elaboration, representation-preserving erasure, complete **Executable MIR**, universal calling convention & logical activation records, single production frontend, genuinely LLVM-free compiler/VM/runtime build, C11 AOT, baseline copy-and-patch JIT, and optional out-of-process LLVM `-O3` plugin.
2. **Program II — Quantitative & Differential Compilation:**
   QTT/linear/affine evidence, verified aliasing/layout attributes (separating `Ownership`, `Mutability`, `Lifetime`, `Alignment`, `NonNull`, `Disjointness`, `AccessRange`, `Escape`), static AD (JVP/VJP/Taylor) moved above machine codegen into MIR, tensor fusion, specialized unboxed workers, and DiLL proof-net optimizations where proven applicable.
3. **Program III — Mathematical Foundations:**
   Post-cubical 2LTT, HoTT, proof synthesis, mechanized Lean 4 soundness, and higher categorical extensions. Advances continuously with independent gates without blocking Program I.

---

## 3. Unified Compiler & Runtime Architecture (Option E — Tiered, LLVM Optional)

```text
 #lang eshkol    #lang r7rs    #lang cl    #lang clj
       |              |             |           |
       +--------------+-------------+-----------+
                          |
           Syntax & Phase System
     (read -> expand -> resolve -> instantiate -> execute)
                          |
              Binding-Resolved Core
                          |
            Typed Eshkol-Core HIR
         (QTT, Effects, AD, Evidence)
                          |
         Executable MIR + MIR Verifier
   (CFG, block args, explicit control, alloc/promote,
    tailcall, return_values, push_handler/perform/resume,
    safepoint, runtime_call, tensor_kernel)
                          |
        +-----------------+-----------------+
        |                 |                 |
     ESKB             C11 AOT         Optional LLVM
        |                 |            (-O3 plugin,
   Portable VM        System CC        out-of-proc)
   (Native/WASM)    (GCC/Clang/MSVC)        |
        |                 |                 |
  Quickened VM +          +--------+--------+
  Copy-and-Patch                   |
   Baseline JIT                    |
        |                          |
        +------------+-------------+
                     |
           Versioned Runtime ABI (v2+)
    (OALR region | shared | opt-in managed | Control | FFI)
                     |
           Shared Numerical Kernels
         (BLAS | Metal | CUDA | optional XLA)
```

### Key Architectural Decisions

1. **Executable MIR as the single backend boundary:**
   No backend ever parses `syntax-rules`, HoTT transport, CL packages, CLOS method syntax, or Clojure reader macros. Every unsupported construct produces either a correct lowering, an explicit runtime operation, or a source-located compilation refusal — **zero silent fabricated values**.
2. **Genuinely LLVM-free portable build (Phase 1):**
   Split CMake targets into mandatory portable components (`eshkol-runtime`, `eshkol-kernels`, `eshkol-frontend`, `eshkol-hir`, `eshkol-mir`, `eshkol-bytecode`, `eshkol-vm`, `eshkol-driver`) and optional backends (`eshkol-codegen-c`, `eshkol-jit-baseline`, `eshkol-codegen-llvm`, `eshkol-accelerator-{xla,metal,cuda}`). Port the hosted VM to Windows (removing the Windows VM stub) and gate the portable build in CI with **zero LLVM development packages installed**.
3. **C11 AOT as the first new native backend (Phase 4):**
   Emit C11 from verified MIR with specialized unboxed C workers (`static double f_worker(double x)`) paired with generic tagged entrypoints (`EshStatus f_entry(EshContext*, const EshValue*, size_t, EshResults*)`), loop-lowered self-tail-calls + trampolined general tail calls, explicit evaluation order, and split translation units. Gives immediate LLVM-free native binaries via GCC/Clang/MSVC and clean self-hosting bootstrap.
4. **Bytecode VM -> Quickening/ICs -> Copy-and-Patch Baseline JIT (Phase 6):**
   Replaces ORC/LLJIT in ordinary interactive workflows. Generate interpreter, verifier metadata, disassembler, and JIT templates from one opcode spec (using pre-generated templates or encoders extracted from Eshkol's existing 3-ISA native emitter in `lib/core/os_self_host_native.inc` — never reintroducing a mandatory LLVM build dependency).
5. **LLVM retained strictly as an optional out-of-process `-O3` plugin:**
   Consumes versioned serialized MIR and emits native objects + metadata. Never expose `llvm::Value*`, `llvm::Module*`, or LLVM C++ types across the permanent Eshkol backend ABI.
6. **Packed dynamic call convention ending `MachineScheduler` blowups:**
   Use specialized direct calls for small static signatures and a packed `invoke(ctx, callable, argc, argv, results)` convention for wide/dynamic calls, with explicit compiler budgets on MIR expansion and dispatcher size.
7. **AD & Accelerators decoupled from LLVM:**
   Move static AD (activity analysis + JVP/VJP/Taylor lowering) into MIR above all backends, with shared runtime primitives for dynamic AD. Keep BLAS/Metal/CUDA behind the versioned tensor-kernel interface (extending `vm_gpu_dispatch.h`) and keep XLA as an optional accelerator compiler with explicit graph-break boundaries (`region_formation.cpp`).

---

## 4. Lisp-Family Unification & Hybrid Memory Contracts

1. **Three Allocation Domains (amending `ADR-0001`):**
   - `region` (default): Deterministic zero-GC OALR arenas + automatic per-iteration nursery.
   - `shared`: Explicit strong/weak ownership for resources, immutable buffers, and cross-task values.
   - `managed` (opt-in, Phase 7): Runtime-instance-scoped precise nonmoving mark-sweep collector for long-lived cyclic Common Lisp graphs, CLOS class graphs, and persistent Clojure HAMT churn.
   - **Boundary invariants:** Managed objects cannot hold unpromoted pointers into shorter-lived regions; region-to-managed references register as roots; tensor payloads remain external buffers; **`no-gc` functions carry a statically checkable guarantee** against managed allocation and collector participation.
2. **Cross-Dialect Boundary Contract (before `#lang cl` / `#lang clj`):**
   Never collapse `CL:NIL`, `#f`, `'()`, missing value, and null pointer into one tag. Lower truthiness explicitly per dialect (`scheme.truth(x) = x != #f`, `cl.truth(x) = x != CL:NIL`, `clj.truth(x) = x != false && x != nil`), preserve symbol case and string mutability rules, and declare calling conventions, result-count projection, ownership, and exception policies in verified `.eski` interfaces.
3. **Interactive Runtime, Conditions/Restarts & Logical Frames (Phase 5):**
   - Introduce **logical activation records** (`FunctionId`, code generation, resume PC, live locals/captures, multiple-value dest, dynamic bindings, handler/restart chain, `dynamic-wind` chain, region/ownership obligations, source span) stored directly by the VM and reconstructed via safepoint maps in native code.
   - Model Conditions & Restarts explicitly (`signal`, `search_handler`, `invoke_handler`, `find_restart`, `transfer_to_restart`, `unwind_cleanup`, `resume`, revisiting `ADR-0045`).
   - Use versioned `BindingId` dispatch cells supporting **Interactive** mode (guarded specialization + invalidation on hot redefinition and CLOS class updates) and **Sealed** mode (closed-world direct calls, inlining, vectorization).
   - Image persistence proceeds incrementally: globals/modules/heap -> quiescent sessions -> suspended VM frames -> reconstructed native frames (never serializing raw pointers, `jmp_buf`, OS handles, or capability authority).
4. **Phased Self-Hosting:**
   Move primitive tables -> macro expansion -> MIR verifier/optimizer -> ESKB & C11 emitters -> module/type elaboration -> native instruction selection incrementally into Eshkol itself, keeping a small auditable bootstrap seed with deterministic stage comparison.

---

## 5. Ecosystem Requirements Matrix (Noesis, Selene, Utilities & Bridge)

| Ecosystem Pillar | Concrete Requirements Delivered by This Architecture | Target Phases |
|---|---|---|
| **Noesis** | Deterministic `no-gc` OALR resident loops, logical activation records + quiescent/session image snapshots, non-unwinding Conditions & Restarts, structured concurrency + capability-gated `VmHostOps`, live hot redefinition (`BindingId` cells), and device-accelerated AD (`v1.4.5-accelerate` + MIR AD). | Phases 0–5, 7 + `v1.4.5` |
| **Selene** | Versioned tensor-kernel boundary (`BLAS`/`Metal`/`CUDA`/optional `XLA`), zero-copy `eshkol_tensor_view_t` / DLPack / Python / C11 bridge, verified aliasing & buffer reuse (closing immutable DAXPY allocation gap), and lightweight LLVM-free SDK deployment. | Phases 1–4 + `v1.4.5` |
| **Eshkol Utilities** | Single incremental compiler service backing Cargo-grade CLI (`eshkol build/run/test/check/fmt/lint/doc/pkg/expand/explain/bench`), `eshkol-lsp`, SWANK + nREPL protocol adapters, embedded zero-drift CLI/REPL docs, Fieldbook native+WASM apps, and PAIP/SICP/Little Schemer/`eshkol-blc` validation suites. | Continuous from Phase 0; Phase 5 |
| **The Bridge** | Verified `.eski` module interfaces (effects, ownership, dialect, calling convention, boundary coercions), packaged `Eshkol::eshkol` / `Eshkol::ffi` CMake + `pkg-config` SDK, C11/Fortran/Python/WASM interop, out-of-process LLVM plugin ABI, and ICC readiness/parity gates. | Phases 1–4, 8–9 |

---

## 6. Dependency-Ordered Delivery Sequence

| Phase | Milestone | Required Exit Gate |
|---|---|---|
| **0** | **Repair HIR correctness & ESKB interop** | Production VM (`eskb_reader.c`) executes HIR-generated ESKB directly (replacing miniature test interpreter); remove all silent fallbacks (`hir_lower_llvm.cpp`, `hir_lower_vm.cpp`, `hir_diff_net.cpp`, `(if 0 42 99)` truthiness, over-broad borrow `noalias`/`nonnull`). |
| **1** | **Split build dependencies (LLVM-free core)** | Portable compiler, runtime, and hosted VM (including Windows) build and pass tests in CI with zero LLVM dev packages installed. |
| **2** | **Executable MIR & universal runtime ABI** | Verified MIR IR, calling convention (packed `invoke` + unboxed workers), logical activation records, and capability-aware `VmHostOps`. |
| **3** | **Single production frontend** | Hosted VM, browser WASM (preserving offline `eval`), and native paths share one binding-resolved frontend -> MIR pipeline. |
| **4** | **C11 AOT native backend** | Self-contained LLVM-free native binaries with proper tail calls, FFI, and full differential parity against VM & LLVM. |
| **5** | **Interactive runtime & compiler service** | Persistent sessions, logical-frame debugger, Conditions & Restarts, `BindingId` hot redefinition, and shared LSP/SWANK/nREPL service. |
| **6** | **Quickened VM + Copy-and-Patch Baseline JIT** | Measured interactive speedup over interpreter with exact deopt/stack maps and zero mandatory LLVM build dependency; LLVM extracted as optional out-of-process `-O3` plugin. |
| **7** | **Opt-in `managed` memory domain** | Multi-hour persistent HAMT & cyclic graph stress tests stay bounded while `no-gc` OALR workloads prove zero collector participation. |
| **8** | **`#lang cl` (Common Lisp frontend)** | Packages, Lisp-2, readtables, macros, Conditions & Restarts, core CLOS, and measured compatibility on PAIP `.lisp` + real CL package corpus. |
| **9** | **`#lang clj` (Clojure frontend)** | Persistent HAMTs, Vars, protocols, transducers, structured concurrency, and explicit host-interop scope. |
| **10** | **Broader Racket compatibility** | Phase-aware modules, syntax objects (`syntax-case`/`syntax-parse`), `#lang` extensibility. |
| **11** | **Custom optimizing native backend** | Selective expansion of `os_self_host_native.inc` encoders where workload benchmarks justify independence from optional LLVM `-O3`. |

---

## 7. Calibration & Parity Gates

Extend `tests/vm_parity/` into a full **6-backend × 12-dimension behavioral matrix** (`Native LLVM`, `ORC`, `VM`, `WASM`, `C11`, `Baseline JIT` × Scheme conformance, macro hygiene, exact arithmetic, tail calls, continuations, conditions/restarts, OALR/regions, nested AD, tensor ops, FFI, capability refusals, package compat) using independent expected answers, plus performance gates:

- **Zero** unapproved observable divergences or silent fabricated results.
- **Zero** implicit managed-collector participation in `no-gc` / OALR code.
- **<= 5% regression** on designated optimized numerical & BLAS/tensor workloads (with reversible backend selection and optional LLVM `-O3` retained).
- **Within 20%** of LLVM on representative scalar workloads for portable C11/baseline tiers initially, with separate cold-startup and p50/p95 REPL latency tracking.
- **Reproducible** multi-stage self-hosting bootstrap with zero undeclared toolchain dependencies.
