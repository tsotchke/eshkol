# Eshkol Design Document

## v1.4.0-connection

Eshkol is a compiled programming language for scientific computing, machine learning, and cognitive architectures. It compiles Scheme (R7RS) source through LLVM to native binaries, combining Lisp's homoiconicity with deterministic arena-based memory, compiler-integrated automatic differentiation, a consciousness engine built on unification, active inference and global workspace theory, a networked systems profile with linearly tracked connections, and a mathematics programme whose libraries are backed by machine-checked proofs.

---

## Language Architecture

### Compilation Pipeline

The compiler executes five phases from source to native binary:

```
Source (.esk)
     |
     v
 Macro Expansion        syntax-rules, hygienic renaming, ellipsis patterns
     |                  case-lambda, parameterize, cond-expand, define-record-type
     v
 S-Expression Parsing   Explicit continuation stack, 113 operation types
     |                  Internal define -> letrec* transformation
     v                  HoTT type annotation attachment, line/column tracking
                        (a child parse suspends into a heap coroutine frame, so
                        native stack use is independent of grammar nesting)
 Annotated AST
     |
     v
 HoTT Type Checking     Bidirectional inference (synthesis + checking)
     |                  Constraint generation, Robinson unification
     v                  Gradual: a type mismatch warns and does not block.
                        Linearity is the exception - a `Qubit` violation is a
                        compile-time error on both engines, and any emitted
                        error diagnostic prevents emission and execution
 Typed AST
     |
     v
 LLVM IR Generation     61 specialised codegen modules (114,594 lines)
     |                  Tagged value lowering, closure compilation, AD dispatch
     v
 LLVM Optimization      Inlining, LICM, GVN, loop unrolling, auto-vectorization
     |
     v
 Native Code            x86-64, ARM64, WebAssembly via LLVM backends
     |
     v
 Linking                Runtime library, stdlib, BLAS, Metal/CUDA (optional)
     |
     v
 Executable / Shared Library / WASM
```

Compilation command: `eshkol-run file.esk -o binary`

### Modular Code Generation

The LLVM backend delegates to roughly thirty specialised modules via `std::function` callbacks. This inverts the typical dependency graph: modules call into main codegen rather than vice versa. This arrangement supports parallel development and incremental testing. Line counts below were measured with `wc -l` on the v1.3.6-evolve tree (`60f345def`).

| Module | Lines | Responsibility |
|:---|---:|:---|
| llvm_codegen.cpp | 47,407 | Main codegen, dispatch, builtins |
| autodiff_codegen.cpp | 15,515 | Forward/reverse mode AD |
| arithmetic_codegen.cpp | 4,830 | Numeric ops, bignum, rational, complex |
| string_io_codegen.cpp | 3,973 | String, I/O, JSON, CSV operations |
| collection_codegen.cpp | 3,069 | Vector, list, hash table operations |
| parallel_llvm_codegen.cpp | 2,323 | Work-stealing parallelism codegen |
| system_codegen.cpp | 2,151 | System, environment, time, process |
| tensor_codegen.cpp | 2,066 | Tensor ops dispatch shell (post v1.2 split) |
| binding_codegen.cpp | 1,831 | let/let\*/letrec/letrec\* with TCO |
| thread_pool.cpp | 1,530 | Work-stealing thread pool |
| tensor_backward.cpp | 1,896 | Backward-mode AD gradients |
| blas_backend.cpp | 1,316 | BLAS dispatch, GPU cost model |
| call_apply_codegen.cpp | 1,238 | Function calls, apply, partial application |
| control_flow_codegen.cpp | 1,180 | if/cond/case/match/call-cc |
| map_codegen.cpp | 1,302 | map/for-each/fold with closures |
| parallel_codegen.cpp | 1,225 | parallel-map/fold/filter/for-each |
| tagged_value_codegen.cpp | 1,052 | Tagged value pack/unpack |
| tail_call_codegen.cpp | 815 | TCO transformation |
| homoiconic_codegen.cpp | 759 | Code-as-data, eval |
| hash_codegen.cpp | 743 | Hash operations |
| complex_codegen.cpp | 701 | Complex number ops (Smith's formula) |

In v1.2 the tensor code generator was split into thirteen per-domain modules, totalling 23,413 lines, which are re-exported through the original dispatcher: `tensor_activation_codegen.cpp`, `tensor_arith_codegen.cpp`, `tensor_conv_codegen.cpp`, `tensor_creation_codegen.cpp`, `tensor_dataloader_codegen.cpp`, `tensor_extras_codegen.cpp`, `tensor_linalg_codegen.cpp`, `tensor_loss_codegen.cpp`, `tensor_reduce_codegen.cpp`, `tensor_shape_codegen.cpp`, `tensor_training_codegen.cpp`, `tensor_transformer_codegen.cpp` and `tensorcore_codegen.cpp`, with `tensor_codegen.cpp` as that dispatcher.

Additional backends (XLA/StableHLO, Metal, CUDA, Vulkan, WebGPU, the bytecode VM, and weight-matrix transformer artefacts) live alongside these modules in `lib/backend/`. The directory totals 287,845 lines indexed across 194 files.

---

## Core Design

### Tagged Values

Every Eshkol value is a 16-byte structure:

```
{type:u8, flags:u8, reserved:u16, padding:u32, data:u64}
```

LLVM type: `{i8, i8, i16, i32, i64}` -- five fields, with data at index 4.

Immediate types (0-7) store data inline for int64, double, bool, char, symbol, nil, and complex. Pointer types (8-9) consolidate all heap references into two supertypes (HEAP_PTR and CALLABLE) with an 8-byte object header at offset -8 storing the specific subtype. This consolidation freed type tag space for the 7 new heap subtypes added in v1.1 (substitution, fact, knowledge base, factor graph, workspace, promise, continuation), bringing the total to 19 heap-subtype slots and 5 callable subtypes. Slot 14 is reserved for the v1.3 RULE.

When the type is known at compile time, the compiler generates untagged LLVM IR, eliminating tagging overhead entirely.

### Memory Management (OALR)

Ownership-Aware Lexical Regions provide deterministic memory without garbage collection:

- **Arena allocator**: Single global arena, 8KB minimum blocks, O(1) bump-pointer allocation, batch deallocation via arena reset
- **Object headers**: 8 bytes prepended to all heap data -- `{subtype:u8, flags:u8, ref_count:u16, size:u32}`
- **Closures**: 40-byte structures -- `{func_ptr:u64, env:ptr, sexpr_ptr:u64, return_type:u8, input_arity:u8, flags:u8, reserved:u8, hott_type_id:u32}`. Captures store pointers (not values) enabling mutable state
- **Escape analysis**: Compiler determines stack/region/shared allocation automatically
- **Linear types**: `(owned ...)` marks resources for exactly-once consumption; `(borrow value body)` for temporary read-only access; `(shared ...)` activates reference counting
- **Stack**: 512MB via linker flags for deep recursion, configurable via `ESHKOL_STACK_SIZE`

### HoTT Type System

Homotopy Type Theory foundations with bidirectional checking:

**Runtime level**: The 16-byte tagged values contain an 8-bit type field. Types 0-7 are immediate, while types 8-9 are consolidated pointers which require header inspection.

**HoTT level**: Primitives, compounds (list, vector, tensor, arrow), polymorphic types (forall quantification), universe hierarchy (U_0 for values, U_1 for types, U_2 for type operators). Constraint generation + Robinson unification; failure produces warnings, not errors.

**Dependent level**: Tensor dimensions and array bounds tracked as compile-time values when statically known. Dimension compatibility validated for tensor operations.

### Homoiconicity

Lambda S-expressions are preserved in 40-byte closure structures. The lambda registry maps function pointers to their source representations. Full R7RS `eval` with three environment constructors (`interaction-environment`, `scheme-report-environment`, `null-environment`) lets code be built and run at runtime. Programs can introspect, transform, and compile code at native speed.

### Automatic Differentiation

Three modes integrated into the compiler, not bolted on as a library:

**Symbolic mode**: AST rewriting at compile time using 12 differentiation rules. Zero runtime overhead when the function is syntactically known.

**Forward mode**: 16-byte dual numbers `{value, derivative}` propagated through operators. Efficient for functions R -> R^n.

**Reverse mode**: Computational graph with 16 AD node types. The tape records all operations during forward pass; backward pass computes gradients via topological sort. 32-level tape stack enables nested gradients for Hessians, natural gradient descent, and meta-learning.

The `vref` operator is AD-aware. During gradient computation it creates computational graph nodes. Otherwise it is a simple pointer dereference.

---

## v1.1-accelerate Features

### Machine Learning Framework (75+ Builtins)

A complete ML framework as compiler-level builtins in tensor_codegen.cpp with SIMD acceleration and automatic GPU dispatch:

- **Activations** (16): relu, relu6, sigmoid, tanh, gelu, swish, mish, softmax, log-softmax, softplus, softsign, leaky-relu, prelu, elu, selu, celu
- **Loss functions** (14): mse-loss, mae-loss, cross-entropy-loss, bce-loss, huber-loss, kl-div-loss, hinge-loss, smooth-l1-loss, focal-loss, triplet-loss, contrastive-loss, label-smoothing-loss, cosine-embedding-loss
- **Optimizers** (5+3): sgd-step, adam-step, adamw-step, rmsprop-step, adagrad-step + zero-grad!, clip-grad-norm!, check-grad-health
- **Weight initializers** (5): xavier-uniform!, xavier-normal!, kaiming-uniform!, kaiming-normal!, lecun-normal!
- **LR schedulers** (4): linear-warmup-lr, step-decay-lr, exponential-decay-lr, cosine-annealing-lr
- **CNN layers** (7): conv1d, conv2d, conv3d, max-pool2d, avg-pool2d, batch-norm, layer-norm
- **Transformer operations** (8): scaled-dot-attention, multi-head-attention, positional-encoding, rotary-embedding, causal-mask, padding-mask, feed-forward, embedding
- **Data loading** (6): make-dataloader, dataloader-next, dataloader-reset!, dataloader-length, dataloader-has-next?, train-test-split

All ML builtins integrate with reverse-mode AD, and `gradient` on any composition of these functions produces exact gradients.

### Consciousness Engine (22 Builtins)

Three theoretical frameworks unified as compiler primitives:

**Logic Programming** (Robinson's unification, 1965): `unify`, `walk`, `make-substitution`, `make-fact`, `make-kb`, `kb-assert!`, `kb-query`, `logic-var?`, `substitution?`, `kb?`, `fact?`

**Active Inference** (Friston's Free Energy Principle, 2010): `make-factor-graph`, `fg-add-factor!`, `fg-infer!`, `fg-update-cpt!`, `free-energy`, `expected-free-energy`, `factor-graph?`

**Global Workspace Theory** (Baars, 1988): `make-workspace`, `ws-register!`, `ws-step!`, `workspace?`

The runtime is built in logic.cpp (1,973 lines), inference.cpp (1,528 lines), and workspace.cpp (382 lines). LLVM codegen dispatches through tagged value calling conventions. Heap subtypes are SUBSTITUTION=12, FACT=13, KNOWLEDGE_BASE=15, FACTOR_GRAPH=16, and WORKSPACE=17. The parser supports `?x` syntax for logic variables (R7RS compatible -- `?` is a valid identifier start character).

### GPU Acceleration

Adaptive dispatch with cost model calibration:

| Backend | Peak Performance | Overhead | Dispatch Range |
|:---|---:|---:|:---|
| SIMD (vectorized) | 25 GFLOPS | ~0 | <=16 elements |
| cBLAS (Apple Accelerate AMX) | 1,100 GFLOPS | 5 us | 17 to ~1B elements |
| Metal GPU (SF64 software float64) | 200 GFLOPS | 200 us | >1B elements |

**SF64 (Software Float64)**: Metal GPUs lack native float64. SF64 emulates double precision using double-double arithmetic (two 32-bit mantissas for ~100-bit effective precision). CUDA stubs enable NVIDIA GPU support.

Cost model in blas_backend.cpp selects the optimal backend by tensor size and compute intensity. Configurable via `ESHKOL_GPU_PRECISION`, `ESHKOL_BLAS_PEAK_GFLOPS`, `ESHKOL_GPU_PEAK_GFLOPS`.

### Parallel Computing

Work-stealing thread pool with parallel higher-order functions:

- `parallel-map` -- function application across vector elements in parallel
- `parallel-fold` -- associative reduction with automatic work distribution
- `parallel-filter` -- parallel predicate-based selection
- `parallel-for-each` -- parallel side-effecting iteration

Worker functions use `LinkOnceODRLinkage` for safe parallel compilation.

### Exact Arithmetic (Full Numeric Tower)

R7RS-compliant numeric tower with automatic precision promotion:

- **int64**: 64-bit signed integers (exact, immediate in tagged value)
- **bignum**: Arbitrary-precision integers (exact, heap-allocated, automatic overflow promotion)
- **rational**: Exact fractions as bignum pairs (always reduced via GCD)
- **double**: IEEE 754 64-bit floats (inexact)
- **complex**: Heap-allocated `{real:f64, imag:f64}` with Smith's formula division

Exactness tracked via `ESHKOL_VALUE_EXACT_FLAG` in the tagged value flags byte. R7RS semantics: exact + exact = exact, exact + inexact = inexact.

### Signal Processing

FFT-based spectral analysis and digital filtering:

- FFT/IFFT (Cooley-Tukey radix-2 DIT, O(N log N))
- Window functions: Hamming, Hann, Blackman, Kaiser
- Filter design: Butterworth low-pass, high-pass, band-pass
- FIR/IIR direct-form implementation
- Linear and fast (FFT-based) convolution

### First-Class Continuations

- `call/cc` -- multi-shot re-entrant continuations; escape-only captures keep the zero-overhead setjmp/longjmp path
- `dynamic-wind` -- before/after thunks with proper unwinding on non-local exit
- `guard`/`raise` -- R7RS exception handling with cond-style clauses
- `with-exception-handler` -- low-level exception handler installation
- `delay`/`force`/`make-promise`/`delay-force` -- full R7RS promise system with memoisation

### XLA Backend

StableHLO tensor compilation via MLIR (4,003 lines across 5 files). Enables accelerated tensor operations through XLA's optimisation and dispatch infrastructure.

### Web Platform (WASM)

Compile to WebAssembly with 73 DOM/Canvas/Event API bindings:

```bash
eshkol-run --wasm app.esk
```

Provides DOM manipulation, event handling, Canvas 2D drawing, Fetch API, LocalStorage, and window management via an integer handle system.

### REPL JIT

Interactive development runs on LLVM OrcJIT (4,679 lines), which preloads 237 stdlib functions and 305 globals from precompiled `.o` + `.bc` metadata. The optimisation level matches the precompiled objects to avoid ABI mismatches on struct argument passing.

### Package Manager

`eshkol-pkg` (876 lines) with TOML manifests and git-based registry. Commands: init, build, run, add, clean. 35 auto-loaded stdlib modules (plus ~22 opt-in modules) organised under core, math, signal, ml, web, random, and types namespaces with automatic recursive module discovery.

### Dual Backend Architecture

Eshkol has two production execution backends serving different purposes:

**LLVM Backend** (primary): Compiles to native ARM64/x86 binaries via LLVM IR. It uses 16-byte tagged values (and OALR ABI v2 32-byte object headers since v1.4.1) with 61 specialised `*codegen*.cpp` modules totalling 114,594 lines (`lib/backend/llvm_codegen.cpp` driver at 1,096 lines). This is the default path for `eshkol-run`, complemented by zero-LLVM Executable MIR (`lib/mir/`, 2,786 lines) for portable ISO C11 AOT builds (`-DESHKOL_ENABLE_LLVM=OFF`).

**Bytecode VM** (complementary): 73-opcode register+stack interpreter (`eshkol_vm.c`, 4,466 lines) with a canonical VM surface of 1,097 registered builtin names and aliases (`tests/coverage/language_surface.json`) — arithmetic, closures, continuations, exception handling, tensors, complex/rational/bignum numbers, logic/inference/workspace, hash tables, bytevectors, parameters, and I/O. Compiles to ESKB binary format (section-based with LEB128 encoding, CRC32 checksums). Invoked via `eshkol-run input.esk -B output.eskb`. The component-size table below includes the full VM module family.

**Weight Matrix Transformer**: Programs encoded as neural network weights (`weight_matrices.c`, ~7,400 lines). Architecture: d_model=256, 6 layers, FFN_DIM=2304, 12.22M parameters. 83 of the 84 enum opcodes in weights (82 of the paper's 83, plus `OP_SWAP=83`); `OP_NATIVE_CALL` remains the external dispatch boundary. 3-way verification: reference interpreter = simulated transformer = matrix-based forward pass (127/127 inline, 124/124 traced, `scripts/paper/run_paper_suite.sh` at `60f345def`). Exports QLMW binary format for qLLM loading.

The LLVM and VM backends share the same language semantics but use independent value representations. The VM exists for the qLLM/transformer weight pipeline and portable bytecode execution, not as a replacement for native compilation.

---

## Key Design Decisions

**LLVM IR instead of C.** Direct LLVM IR generation provides control over optimisation, eliminates C compiler dependency, enables JIT compilation for the REPL, and gives access to LLVM's backend support for multiple architectures.

**Arena memory instead of GC.** Deterministic performance is critical for real-time systems, finance, and control loops. O(1) allocation, zero GC pauses, and cache-friendly sequential allocation. Provably safe through ownership analysis. The commitment is scoped to Eshkol's own semantics — hosting a garbage-collected guest language, whose heap becomes a region with the guest's own collector inside it, is a Planned capability ([ADR-0011](design/adr/0011-guest-collector-adapter.md)).

**Compiler-integrated AD instead of library.** Operates on AST, runtime, and LLVM IR simultaneously. No framework boundaries or tracing overhead. Works on any Eshkol function automatically with natural Scheme syntax.

**HoTT for type foundations.** Mathematical rigour via universe hierarchy. Gradual enforcement preserves Scheme's exploratory model while enabling aggressive optimisation when types are known. Compile-time dimension checking for tensors.

**Homoiconicity as optimisation target.** S-expressions preserved in closures enable runtime introspection, self-modifying systems, metaprogramming at native speed, and program synthesis.

**Resources are linear, not managed.** A socket, TLS session, file or region is a tracked handle rather than something a collector eventually reclaims. Under `--strict-resources` (ADR-0056) the compiler requires each one to be used exactly once, with scoped `call-with-…` forms as the borrow pattern, so a leaked or doubly-closed connection is a compile-time error instead of a production incident. This is the same accounting discipline the arena applies to memory, extended to the outside world.

**Determinism across machines, not just within one.** Socket collectives reduce in rank order, so the same ranks and the same inputs produce the same bits on every run, which means a distributed result is reproducible rather than merely close. Durable writes go through a write-ahead log and commit atomically: a checkpoint lands whole or leaves the previous state intact.

**Mathematics decided, not sampled.** The mathematics programme libraries answer by enumeration and exact linear algebra over finite structures, and their key theorems are machine-checked in Lean rather than argued in prose. A claim the system cannot decide exactly is refused rather than approximated silently.

**Pointer consolidation via headers.** The reduction of 8 pointer types to 2 supertypes (HEAP_PTR, CALLABLE) with subtype headers traded one pointer dereference for extensible type space. This lets v1.1's 7 new heap subtypes exist without exhausting the 8-bit type tag.

---

## Implementation Scale

| Component | Lines | Files |
|:---|---:|---:|
| LLVM backend (main + modules) | ~114,600 | 61 |
| Bytecode VM + runtime libs | ~57,650 | 39 |
| XLA/StableHLO backend | ~3,960 | 6 |
| GPU/Metal backend | ~11,800 | 5 |
| Frontend (parser, macro, types) | ~18,000 | 3 |
| Runtime (arena, logic, inference, workspace) | ~8,800 | 13 |
| REPL JIT | ~4,435 | 1 |
| Tools (LSP, package manager, VS Code) | ~2,200 | 4+ |
| Headers | ~29,000 | 82 |
| Weight matrix transformer | ~7,400 | 1 |
| **Total compiler infrastructure** | **~336,300** | **335** |
| Standard library (.esk, auto-loaded) | ~4,580 | 37 modules |
| Standard library (.esk, full tree including opt-in modules) | ~17,470 | 96 modules |
| Test code (.esk) | ~116,600 | 1,812 files |

At v1.2: 37 automated test suites, 528 self-reported tests + 87 v1.2 edge cases, 0 failures; bytecode VM 331/332 tests (99.7%). At v1.4.0-connection the aggregate runner has 46 suites, publication is bound to the full CTest suite and the VM parity differential qualifying at the exact release commit (the totals are recorded in `tests/coverage/release_record.json` once that run completes), and the weight matrices verify 127/127 inline + 124/124 traced (3-way).

---

## Roadmap

**v1.1.13-accelerate** -- COMPLETE. Provides GPU acceleration, parallel primitives, consciousness engine, exact arithmetic, signal processing, continuations, XLA backend, web platform, REPL JIT, package manager, Windows ARM64, and browser AD.

**v1.2.0-scale** -- COMPLETE. Production-readiness: model serialisation, stable C ABI + Python bindings, per-thread arenas, 512 MB main-thread stack, image I/O, plotting stdlib, actionable error markers, JSON Schema validator, R7RS-compliant stdlib redefines, --wasm self-contained emit, AD scalar derivative on inline lambdas, 62-test edge-case suite, ASan/UBSan CI lane, 7 hardening items.

**v1.3-evolve** -- COMPLETE through v1.3.5-evolve. Supports native media (ImageIO/CoreGraphics, system libpng/libjpeg/libwebp, GDI+), AD `input2` plumbing for non-matmul tensor ops, true module-private internals, TSan/MSan CI lanes, spec-doc generator (`eshkol-doc`), R7RS `define-library` / `import` with renaming + prefixing, string interpolation, named keyword arguments, and profile-guided optimisation. v1.3.5-evolve adds multi-shot re-entrant continuations on every engine, VM region reclamation, compile-time-fatal linear `Qubit` enforcement, exact VM automatic differentiation behind a structural carrier gate, and mutual tail recursion in every tail-position spelling. v1.3.6-evolve (2026-10-19) documents the 46 mathematics examples with the scope of each result, certifies mixed exact/inexact interval conversion, gives the browser host the exact numeric tower, and binds publication to complete source-bound measurements.

**v1.4.0-connection** (2026-12-04) turns the local production surface into a networked one. The connection track adds TCP/UDP and Unix domain sockets, TLS client and server sessions, a non-blocking HTTP/1.1 client and server on the portable event loop, WebSocket with RFC-validated framing, bounded Server-Sent Events streaming, write-ahead logging with atomic checkpoint commit, deterministic rank-ordered socket collectives, confined subprocesses, shared-library tail transfer, WebGPU browser VM dispatch (ADR-0029) and exact-rational tensors (ADR-0058). Every connection is a tracked handle, use-exactly-once under `--strict-resources` (ADR-0056). Alongside it the full mathematics programme lands (sheaves, topoi, rings as values, finite category theory, simplicial and homological algebra, measure theory and probability sheaves, operator algebras, integrable systems, geometry and gauge theory, exact linear algebra and Gröbner bases), with the Stochastic Binary Lambda Calculus slice of ADR-0017 and 395 top-level machine-checked Lean 4.12.0 theorems across 12 standalone proof files, 0 `sorry` and 0 custom axioms, replayed independently (ADR-0061, ADR-0063). Consciousness Engine v2 (CE-12) and the Eshkol OS track (K1-K6) remain later work, and backend parity remains a documented subset.

The forward ladder is [ROADMAP.md](../ROADMAP.md).

---

*Eshkol v1.4.1-connection is a production compiler that integrates automatic differentiation, deterministic memory management, homoiconic native code, GPU acceleration, cognitive computing primitives, a linearly tracked connection layer, a machine-checked mathematics programme, and a dual backend architecture of LLVM and a bytecode VM. The codebase ships with 1,144 built-in functions across an 1,840-construct declared language surface, an ASan/UBSan CI lane with a proved-armed leak detector, and 46 test sub-suites passing end-to-end.*
