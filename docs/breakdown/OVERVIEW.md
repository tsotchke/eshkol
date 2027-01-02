# Eshkol Language Overview

## Table of Contents

- [Core Philosophy and Design Principles](#core-philosophy-and-design-principles)
- [High-Level Architecture](#high-level-architecture)
- [Key Features](#key-features)
- [v1.1-accelerate Feature Summary](#v11-accelerate-feature-summary)
- [v1.2.0-scale Feature Summary](#v120-scale-feature-summary)
- [v1.4.0-connection Feature Summary](#v140-connection-feature-summary)
- [When to Use Eshkol](#when-to-use-eshkol)
- [Comparison with Other Languages](#comparison-with-other-languages)
- [Production Readiness](#production-readiness)

---

## Core Philosophy and Design Principles

Eshkol is a **compiled programming language** for scientific computing, machine learning, and cognitive architectures. It reconciles three goals that are traditionally incompatible. These are Lisp's homoiconicity and functional purity, systems programming's deterministic memory management, and numerical computing's automatic differentiation requirements. The shipped lines build on each other. v1.1-accelerate added GPU acceleration, parallel primitives, a consciousness engine, exact arithmetic, signal processing, first-class continuations, and the ML builtin framework. v1.2-scale added persistence, the stable C FFI, and per-thread arenas. The v1.3-evolve series hardened exactness and the release infrastructure. v1.4.0-connection (shipped 2026-12-16) added the networked systems profile, linear resources, exact-rational tensors, and WebGPU browser VM dispatch. v1.4.1-connection (2026-12-23, prepared for publication) makes OALR Object Memory ABI v2 the default. It ships the packaged Embedding SDK (`Eshkol::ffi`). It adds Executable MIR / zero-LLVM ISO C11 AOT compilation (`ADR-0067`). It embeds offline introspective CLI/REPL docs. This gives a canonical surface of 1,840 declared constructs and 1,144 builtins (`1,097` VM-table builtins).

### Architectural Constraints

The language design emerged from hard constraints:

**Memory determinism without garbage collection.** Scientific computing and real-time systems cannot tolerate GC pauses. Rather than adopting Rust's ownership system (which conflicts with Lisp's data-as-code philosophy), Eshkol implements OALR, a region-based system where heap objects carry 32-byte, 16-byte-aligned Object Memory ABI v2 headers encoding subtype, layout descriptors, and lifecycle metadata (default since v1.4.1; legacy 8-byte v1 headers remain selectable via `-DESHKOL_MEMORY_ABI_V2=OFF`). All allocations flow through arena blocks with O(1) amortised allocation and batch deallocation. The consolidation of 8 pointer types into 2 supertype categories (HEAP_PTR, CALLABLE) with subtype headers freed type tag space for the heap subtypes introduced in v1.1 and later releases.

**Automatic differentiation as a first-class language feature.** Most AD systems bolt onto existing languages via operator overloading (C++) or metaprogramming (Python). Eshkol integrates AD into the type system and compiler:
- **Symbolic mode**: AST rewriting at compile-time using 12 differentiation rules
- **Forward mode**: 16-byte dual numbers `{value, derivative}` propagated through operators
- **Reverse mode**: Computational graph spanning more than twenty AD node types (elementary arithmetic, transcendentals, scalar utilities, and neural-network activations), with a 32-level tape stack for nested gradients

The `vref` operator is AD-aware: when extracting from tensors during gradient computation, it creates AD nodes; otherwise it's a simple pointer dereference. This context-sensitivity is achieved through runtime type inspection of closure arguments.

**Gradual typing without compromising performance.** The HoTT-inspired type checker performs inference via constraint generation and unification, but type mismatches emit warnings rather than errors. This preserves Scheme's exploratory programming model while enabling aggressive optimisation when types are statically known. The 16-byte tagged values store an 8-bit type field. When the type is known at compile time, the compiler generates untagged LLVM IR, eliminating tagging overhead entirely.

**Cognitive computing as a compiler primitive.** v1.1 introduces a consciousness engine combining Robinson's unification (1965), Friston's Free Energy Principle (2010), and Baars' Global Workspace Theory (1988) as 22 compiler-level builtins. This enables agent-based reasoning systems where logic programming, probabilistic inference, and attention-based module competition are first-class language operations, not library add-ons.

### Design Principles

1. **Homoiconicity as a compiler optimisation target**: Lambda S-expressions are preserved in 40-byte closure structures. These structures enable runtime introspection and compilation. The lambda registry maps function pointers to their source representations. With `eval` support, programs can construct, transform, and execute code at runtime.

2. **Tagged values as the universal representation**: Every value is a 16-byte `{type:u8, flags:u8, reserved:u16, padding:u32, data:u64}` structure. Immediate values such as integers, floats, and booleans store data inline. Pointers store 64-bit addresses to objects with prepended headers. This uniformity simplifies the compiler but requires careful attention to alignment and cache behaviour.

3. **Type consolidation via object headers**: The consolidation removes specific pointer types (CONS_PTR, STRING_PTR, etc.) in favour of polymorphic HEAP_PTR and CALLABLE types. The 8-byte header at offset -8 from the data pointer stores the specific subtype. There are 25 declared heap-subtype slots through slot 25 as of v1.4.0. Slot 14 remains reserved for RULE. This trades one pointer dereference for extensible type space.

4. **Modular code generation through callbacks**: The LLVM backend delegates to roughly thirty specialised modules via `std::function` callbacks. This inverts the typical dependency graph, where modules call into main codegen rather than vice versa, and enables parallel development and incremental testing.

5. **Compilation to LLVM IR, not C**: The implementation targets LLVM IR directly. This lets it use LLVM's optimisation infrastructure, such as function inlining, loop vectorisation, and dead code elimination. LLVM also gives it backend support for x86-64, ARM64, WebAssembly, and other architectures.

---

## High-Level Architecture

### Compilation Pipeline

The compiler executes a 5-phase pipeline:

**Phase 1: Macro Expansion** (1,820 lines in [macro_expander.cpp](../../lib/frontend/macro_expander.cpp))

Hygienic macro expansion via `syntax-rules` pattern matching. The system supports ellipsis (`...`) for repetition, nested patterns, and scope-safe renaming. Several R7RS derived forms (such as `case-lambda`, `parameterize`, `cond-expand`, `define-record-type`) are transformed during this phase or the subsequent parse phase.

```scheme
;; Input: (when (> x 0) (display x))
;; Pattern: (when test body ...)
;; Template: (if test (begin body ...) #f)
;; Output: (if (> x 0) (begin (display x)) #f)
```

**Phase 2: S-Expression Parsing** (11,691 lines in [parser.cpp](../../lib/frontend/parser.cpp))

Builds an AST from S-expressions. The parser drives an explicit continuation stack rather than the native stack, so nesting depth costs heap rather than stack. It handles:
- 113 operation types (see `eshkol_op_t` enum in [eshkol.h](../../inc/eshkol/eshkol.h))
- Variadic parameter encoding in lambda/define
- HoTT type annotation attachment to AST nodes
- Internal define → `letrec*` transformation (all define names, wherever they appear in the body; a value define's initializer stays at its source position)
- `delay`/`delay-force` → promise constructor desugaring
- `define-record-type` → vector operation transformation
- Line/column tracking for error messages

Each AST node includes a `uint32_t inferred_hott_type` field packed as `[TypeId:16][universe:8][flags:8]`, set by the type checker.

**Phase 3: HoTT Type Checking** (6,061 lines in [type_checker.cpp](../../lib/types/type_checker.cpp))

Hindley-Milner-style inference with universe hierarchy extensions. The algorithm:

1. Generate constraints from AST traversal
2. Unify constraints using Robinson's algorithm
3. Apply type substitutions to AST
4. Emit warnings for unresolved constraints

Unlike traditional type checkers, Eshkol's is **non-blocking**: type errors don't prevent compilation. This enables rapid prototyping but requires runtime type guards for safety (via tagged values).

**Phase 4: LLVM IR & Executable MIR Generation** (1,096 lines in [llvm_codegen.cpp](../../lib/backend/llvm_codegen.cpp) coordinating 61 `*codegen*.cpp` modules totalling 114,699 lines, alongside zero-LLVM `Eshkol-Core` HIR in `lib/hir/` (42,792 lines) and Executable MIR in `lib/mir/` (4,888 lines); `inc/` holds 75,279 lines of indexed headers)

Translates ASTs to LLVM IR. The modular architecture distributes code generation across specialised modules:

| Module | Lines | Responsibility |
|:---|---:|:---|
| [llvm_codegen.cpp](../../lib/backend/llvm_codegen.cpp) | 44,003 | Main codegen, dispatch, builtins |
| [autodiff_codegen.cpp](../../lib/backend/autodiff_codegen.cpp) | 14,545 | Forward/reverse mode AD |
| [arithmetic_codegen.cpp](../../lib/backend/arithmetic_codegen.cpp) | 4,012 | Numeric ops, bignum, rational, complex |
| [string_io_codegen.cpp](../../lib/backend/string_io_codegen.cpp) | 3,860 | String, I/O, JSON, CSV operations |
| [collection_codegen.cpp](../../lib/backend/collection_codegen.cpp) | 3,173 | Vector, list, hash table operations |
| [parallel_llvm_codegen.cpp](../../lib/backend/parallel_llvm_codegen.cpp) | 2,626 | Work-stealing parallelism codegen |
| [system_codegen.cpp](../../lib/backend/system_codegen.cpp) | 2,039 | System, environment, time, process |
| [tensor_codegen.cpp](../../lib/backend/tensor_codegen.cpp) | 2,066 | Tensor-op dispatch shell; per-domain ops live in thirteen `tensor_*_codegen.cpp` siblings (23,413 lines combined) |
| [binding_codegen.cpp](../../lib/backend/binding_codegen.cpp) | 1,662 | let/let\*/letrec/letrec\* with TCO |
| [thread_pool.cpp](../../lib/backend/thread_pool.cpp) | 1,524 | Work-stealing thread pool |
| [tensor_backward.cpp](../../lib/backend/tensor_backward.cpp) | 1,572 | Backward-mode AD gradients |
| [blas_backend.cpp](../../lib/backend/blas_backend.cpp) | 1,281 | BLAS dispatch, GPU cost model |
| [call_apply_codegen.cpp](../../lib/backend/call_apply_codegen.cpp) | 1,270 | Function calls, apply, partial application |
| [control_flow_codegen.cpp](../../lib/backend/control_flow_codegen.cpp) | 1,107 | if/cond/case/match/call-cc |
| [map_codegen.cpp](../../lib/backend/map_codegen.cpp) | 1,142 | map/for-each/fold with closures |
| [parallel_codegen.cpp](../../lib/backend/parallel_codegen.cpp) | 1,008 | parallel-map/fold/filter/for-each |
| [tagged_value_codegen.cpp](../../lib/backend/tagged_value_codegen.cpp) | 807 | Tagged value pack/unpack |
| [tail_call_codegen.cpp](../../lib/backend/tail_call_codegen.cpp) | 748 | TCO transformation |
| [homoiconic_codegen.cpp](../../lib/backend/homoiconic_codegen.cpp) | 706 | Code-as-data, eval |
| [hash_codegen.cpp](../../lib/backend/hash_codegen.cpp) | 734 | Hash operations |
| [complex_codegen.cpp](../../lib/backend/complex_codegen.cpp) | 640 | Complex number ops (Smith's formula) |

Additional backend components:
- **XLA/StableHLO**: 3,960 lines across 6 files — tensor compilation via MLIR
- **GPU/Metal**: 11,779 lines across 5 files — Metal compute, SF64 software float64, CUDA stubs

Key code generation challenges:
- **Tagged value representation**: Map Eshkol's 16-byte tagged values to LLVM's `{i8, i8, i16, i32, i64}` struct type (5 fields — type, flags, reserved, padding, data at index 4)
- **Type dispatch**: Generate runtime type switches for polymorphic operations
- **Closure compilation**: Pack captured variables into arena-allocated environment structures
- **AD mode switching**: Generate different IR paths depending on whether AD is active
- **PHI node avoidance**: Loops calling `codegenClosureCall` use alloca+store/load instead of PHI nodes (closure calls create 15+ basic blocks, breaking PHI semantics)

**Phase 5: LLVM Optimisation + Native Codegen**

Eshkol applies LLVM's standard optimisation pipeline:
- Instruction combining and reassociation
- LICM (Loop-Invariant Code Motion)
- GVN (Global Value Numbering)
- Function inlining (threshold: 275 instructions)
- Loop unrolling and auto-vectorisation
- Target-specific code generation (x86-64, ARM64, WebAssembly)

### Runtime Architecture

**Global Arena** ([runtime_arena_core.cpp](../../lib/core/runtime_arena_core.cpp) and its `runtime_arena_*` / `runtime_regions` / `runtime_*_alloc` siblings, 4,259 lines total):
- Single allocator for all heap objects
- 8KB minimum block size, doubling growth strategy
- No individual `free()`; memory reclaimed via arena reset
- Allocation is O(1) bump-pointer until block exhaustion
- 512MB stack via linker flags for deep recursion

**Object Header System** (8 bytes prepended to all heap data):
```c
struct {
    uint8_t subtype;     // 25 declared subtypes: cons, string, vector, tensor,
                         //   continuation, promise, substitution, fact, KB,
                         //   factor graph, workspace, ...
    uint8_t flags;       // Linear, borrowed, shared, marked, exact
    uint16_t ref_count;  // For shared objects (0 = not ref-counted)
    uint32_t size;       // Object size excluding header
};
```

**Closure Environment Encoding** (40-byte closure structures):

Closures capture variables by storing **pointers** (not values) to the captured bindings, which allows for mutable captures:

```scheme
(let ((counter 0))
  (define inc (lambda () (set! counter (+ counter 1)) counter))
  (inc)  ; Returns 1
  (inc)) ; Returns 2 (mutates same counter)
```

**Consciousness Engine Runtime** ([logic.cpp](../../lib/core/logic.cpp) 1,973 lines, [inference.cpp](../../lib/core/inference.cpp) 1,528 lines, [workspace.cpp](../../lib/core/workspace.cpp) 382 lines):

Three C runtime libraries implementing unification with substitutions, factor graph belief propagation, and global workspace softmax competition. LLVM codegen dispatches to these via tagged value calling conventions.

**Computational Tape (for reverse-mode AD)**:

A dynamic array of AD nodes is allocated during the forward pass and topologically sorted for the backward pass. The tape stack depth of 32 enables computing derivatives-of-derivatives for meta-learning and Hessian calculations.

---

## Key Features

### Arena-Based Memory Management (OALR)

OALR (Ownership-Aware Lexical Regions) reconciles functional programming's desire for immutability with systems programming's need for explicit resource management:

- **Default mode:** Objects are arena-allocated with no lifetime tracking. Sound because arenas have well-defined lexical scope.
- **Linear types:** `(owned ...)` marks resources for exactly-once consumption via `(move ...)`. Prevents resource leaks at compile time.
- **Borrowing:** `(borrow value body)` provides temporary read-only access with compile-time safety checks.
- **Shared references:** `(shared ...)` activates reference counting via the header's 16-bit ref_count field.

### Type System

The type system operates on three levels:

**Runtime level:** 16-byte tagged values with an 8-bit type field. Types 0-7 store data directly (int64, double, bool, char, symbol, nil, complex). Types 8-9 are consolidated pointers requiring header inspection for subtype. There are 25 declared heap-subtype slots (through slot 25) and 5 callable subtypes as of v1.4.0. Slot 14 remains reserved for RULE.

**HoTT level:** Type expressions cover primitives, compounds (list, vector, tensor, arrow), polymorphic types with forall quantification, and a universe hierarchy (U_0 for values, U_1 for types, U_2 for type operators). The type checker generates constraints and solves them through unification. A failure produces warnings rather than errors.

**Dependent level:** Tensor dimensions and array bounds are tracked as compile-time values when statically known. The dependent type checker validates dimension compatibility for tensor operations.

### Automatic Differentiation

Three modes integrated into the compiler:

**Symbolic mode** transforms the AST at compile time using Leibniz's chain rule. Produces optimal code with zero runtime overhead when the function is syntactically known.

**Forward mode** uses dual numbers encoding `x + x'ε` where `ε² = 0`. Efficient for functions R → R^n (one input, many outputs).

**Reverse mode** separates the forward pass (compute values) from the backward pass (compute gradients). The tape records all operations as AD nodes. It is efficient for functions R^n → R (many inputs, one output), which is the dominant pattern in machine learning. The 32-level tape stack supports second-order optimisation methods (Hessians, natural gradient descent, K-FAC).

### Closure Implementation

40-byte structures: `{func_ptr:u64, env:ptr, sexpr_ptr:u64, return_type:u8, input_arity:u8, flags:u8, reserved:u8, hott_type_id:u32}`. Captures store pointers to variables (not values), enabling mutable state across invocations.

### Vector vs. Tensor Distinction

**Scheme vectors** (`HEAP_SUBTYPE_VECTOR`): heterogeneous, 16 bytes per element, any type. Operations: `vector`, `vector-ref`, `vector-set!`, `vector-length`, `vector-for-each`, `vector-map`.

**Tensors** (`HEAP_SUBTYPE_TENSOR`): homogeneous doubles stored as int64 bit patterns (8 bytes each). These are multidimensional with shape metadata. The system supports 30+ operations including `tensor-dot`, `tensor-add`, `tensor-transpose`, `reshape`, `conv2d`, `matmul`. It is AD-aware. `vref` creates computational graph nodes during gradient computation.

---

## v1.1-accelerate Feature Summary

v1.1-accelerate adds eight major feature systems to the v1.0-foundation core:

### Machine Learning Framework (75+ Builtins)

A complete ML framework implemented as compiler-level builtins. The dispatch entry point is [tensor_codegen.cpp](../../lib/backend/tensor_codegen.cpp) (2,111 lines); per-domain implementations live in thirteen sibling `tensor_*_codegen.cpp` modules (including `tensorcore_codegen.cpp`, 231 lines) with SIMD acceleration and automatic GPU dispatch:

- **Activations** (16): relu, relu6, sigmoid, tanh, gelu, swish, mish, softmax, log-softmax, softplus, softsign, leaky-relu, prelu, elu, selu, celu
- **Loss functions** (14): mse-loss, mae-loss, cross-entropy-loss, bce-loss, huber-loss, kl-div-loss, hinge-loss, smooth-l1-loss, focal-loss, triplet-loss, contrastive-loss, label-smoothing-loss, cosine-embedding-loss
- **Optimizers** (5+3): sgd-step, adam-step, adamw-step, rmsprop-step, adagrad-step + zero-grad!, clip-grad-norm!, check-grad-health
- **Weight initializers** (5): xavier-uniform!, xavier-normal!, kaiming-uniform!, kaiming-normal!, lecun-normal!
- **LR schedulers** (4): linear-warmup-lr, step-decay-lr, exponential-decay-lr, cosine-annealing-lr
- **CNN layers** (7): conv1d, conv2d, conv3d, max-pool2d, avg-pool2d, batch-norm, layer-norm
- **Transformer operations** (8): scaled-dot-attention, multi-head-attention, positional-encoding, rotary-embedding, causal-mask, padding-mask, feed-forward, embedding
- **Data loading** (6): make-dataloader, dataloader-next, dataloader-reset!, dataloader-length, dataloader-has-next?, train-test-split

All ML builtins integrate with reverse-mode AD. Calling `gradient` on any composition of these functions produces exact gradients.

### Consciousness Engine (22 Builtins)

Three theoretical frameworks unified as compiler primitives:

**Logic Programming** (Robinson's unification, 1965): `unify`, `walk`, `make-substitution`, `make-fact`, `make-kb`, `kb-assert!`, `kb-query`, `logic-var?`, `substitution?`, `kb?`, `fact?`

**Active Inference** (Friston's Free Energy Principle, 2010): `make-factor-graph`, `fg-add-factor!`, `fg-infer!`, `fg-update-cpt!`, `free-energy`, `expected-free-energy`, `factor-graph?`

**Global Workspace Theory** (Baars, 1988): `make-workspace`, `ws-register!`, `ws-step!`, `workspace?`

Implementation: [logic.cpp](../../lib/core/logic.cpp), [inference.cpp](../../lib/core/inference.cpp), [workspace.cpp](../../lib/core/workspace.cpp) (runtime); [llvm_codegen.cpp](../../lib/backend/llvm_codegen.cpp) (codegen dispatch).

### GPU Acceleration

Adaptive dispatch system with cost model calibration:

| Backend | Peak Performance | Overhead | Dispatch Range |
|:---|---:|---:|:---|
| SIMD (vectorized) | 25 GFLOPS | ~0 | ≤16 elements |
| cBLAS (Apple Accelerate AMX) | 1,100 GFLOPS | 5 us | 17 to ~1B elements |
| Metal GPU (SF64 software float64) | 200 GFLOPS | 200 us | >1B elements |

**SF64 (Software Float64):** Metal GPUs lack native float64. The exact tier implements binary64 operations on integer words in [metal_softfloat.h](../../lib/backend/gpu/metal_softfloat.h) and [gpu_memory.mm](../../lib/backend/gpu/gpu_memory.mm). The browser WebGPU backend uses the same representation in WGSL as described in [GPU acceleration](GPU_ACCELERATION.md).

**Cost model dispatch** ([blas_backend.cpp](../../lib/backend/blas_backend.cpp)): Automatically selects the optimal backend based on tensor size and compute intensity. Configurable via environment variables (`ESHKOL_GPU_PRECISION`, `ESHKOL_BLAS_PEAK_GFLOPS`, `ESHKOL_GPU_PEAK_GFLOPS`).

### Parallel Computing

Work-stealing thread pool with parallel higher-order functions:

- `parallel-map`: applies function across vector elements in parallel
- `parallel-fold`: associative reduction with automatic work distribution
- `parallel-filter`: parallel predicate-based selection
- `parallel-for-each`: parallel side-effecting iteration

Implementation: [parallel_codegen.cpp](../../lib/backend/parallel_codegen.cpp) (1,305 lines), [parallel_llvm_codegen.cpp](../../lib/backend/parallel_llvm_codegen.cpp) (2,324 lines), [thread_pool.cpp](../../lib/backend/thread_pool.cpp) (1,602 lines). Worker functions use `LinkOnceODRLinkage` for safe parallel compilation.

### Signal Processing

FFT-based spectral analysis and digital filtering:

- **FFT/IFFT**: Cooley-Tukey radix-2 DIT algorithm, O(N log N)
- **Window functions**: Hamming, Hann, Blackman, Kaiser
- **Filter design**: Butterworth low-pass, high-pass, band-pass
- **FIR/IIR filters**: Direct-form implementation
- **Convolution**: Linear and fast (FFT-based) convolution

Implementation: [lib/signal/fft.esk](../../lib/signal/fft.esk), [lib/signal/filters.esk](../../lib/signal/filters.esk).

### Exact Arithmetic (Full Numeric Tower)

R7RS-compliant numeric tower with automatic precision promotion:

- **int64**: 64-bit signed integers (exact, immediate in tagged value)
- **bignum**: Arbitrary-precision integers (exact, heap-allocated, automatic overflow promotion)
- **rational**: Exact fractions as bignum pairs (always reduced via GCD)
- **double**: IEEE 754 64-bit floats (inexact)
- **complex**: Heap-allocated `{real:f64, imag:f64}` with Smith's formula division

Exactness tracking via `ESHKOL_VALUE_EXACT_FLAG` in the tagged value flags byte. R7RS semantics: exact + exact = exact, exact + inexact = inexact.

### First-Class Continuations

- `call/cc` / `call-with-current-continuation`: multi-shot re-entrant continuations; escape-only captures keep the zero-overhead setjmp/longjmp path
- `dynamic-wind`: before/after thunks with proper unwinding on non-local exit
- `guard`/`raise`: R7RS exception handling with cond-style clauses
- `with-exception-handler`: low-level exception handler installation
- `delay`/`force`/`make-promise`/`delay-force`: full R7RS promise system with memoisation

### Web Platform (WASM)

Compile Eshkol programs to WebAssembly with 73 DOM/Canvas/Event API bindings:

```bash
eshkol-run --wasm app.esk            # compile to WASM
```

The [lib/web/web.esk](../../lib/web/web.esk) module provides browser interop via an integer handle system:
- DOM element creation, tree manipulation, attributes, CSS classes
- Event handling (click, keyboard, mouse, timer events)
- Canvas 2D drawing API (rectangles, paths, arcs, text, transforms)
- Fetch API for HTTP requests
- LocalStorage for client-side persistence
- Window dimensions, scroll position, navigation

### Eval and Environments

Full R7RS `eval` with environment support ([llvm_codegen.cpp](../../lib/backend/llvm_codegen.cpp)):

```scheme
(eval '(+ 1 2))                       ; => 3
(eval '(map car '((1 2) (3 4)))
      (scheme-report-environment 7))   ; => (1 3)
```

Three R7RS environment constructors: `interaction-environment`, `scheme-report-environment`, `null-environment`.

---

## v1.2.0-scale Feature Summary

v1.2.0-scale builds on v1.1-accelerate by closing the *deployment* loop (trained models persist, Python interop is first-class, and the build pipeline produces clean binaries across the full 16-lane CI matrix).

### Model and Knowledge-Base Persistence

Tensors and knowledge bases serialise to disk as compact ESKB-extended
binary files, round-tripping cleanly across processes and platforms:

- **`(model-save path alist)` / `(model-load path)`**: named tensor
  checkpoint format with little-endian header, per-tensor metadata
  (shape, dtype, name), contiguous double data. Inspired by safetensors.
- **`(tensor-save path tensor)` / `(tensor-load path)`**: single
  tensor.
- **`(kb-save path kb)` / `(kb-load path)`**: knowledge base with
  fact and rule serialisation (pointer-safe, superseding v1.1's raw
  HEAP_PTR format that dangled across save/load).

### Stable C FFI + Python Bindings

`inc/eshkol/eshkol_ffi.h` exposes a frozen C ABI: parse, compile-to-IR,
JIT-call, tensor create/read/write, arena lifecycle. `bindings/python/`
wraps it via pybind11 with NumPy zero-copy interop. `pip install` works.

### Per-Thread Arenas

The arena allocator is now thread-aware: each worker thread holds its
own region stack, with results merged back to the parent on join. This
formalises the v1.1 ad-hoc per-task allocation that powered
`parallel-map` and underpins the v1.4.0-connection networking stack.

### Self-Differentiating Neural Computer Artifact

`artifacts/paper/` ships the reproducibility package for the Tsotchke *Self-Differentiating Neural Computer* paper. This package contains a 6-layer transformer with 2.8M analytically-constructed weights that bit-identically simulates an 83-instruction bytecode VM with native reverse-mode AD. 71/71 test programs agree at every step on every field. See [SDNC.md](../SDNC.md).

### v1.2 Toolchain and Stdlib

- **JSON Schema validation** (Draft 7 subset): `(json-schema-valid? schema value)` for experiment-manifest enforcement.
- **Image I/O** (built-in PNG, JPEG, BMP and WebP codecs, identical on every platform): `(image-read)`, `(image-write)`, `(image-resize)`, `(image-to-grayscale)` returning tensors of shape `(H W C)`.
- **CSV/DataFrame extensions**: `(csv-parse-typed str)` with type inference,
  `(csv-select df names)` for column selection, `(csv-filter df pred)` for row
  filtering. Group-by is not yet implemented.
- **Terminal plotting** (pure stdlib): `(sparkline list)`, `(bar-chart pairs)` via Unicode block characters — zero dependencies.
- **Source-located error messages**: `file.esk:line:col: error: …` with caret + underline for the failing span.
- **AArch64 Linux**: codegen now uses `CodeModel::Large` and `-fuse-ld=lld` to handle the runtime's >128 MiB text section without `R_AARCH64_CALL26` overflows.
- **R7RS-compliant scoping**: user redefines of stdlib functions cleanly shadow the stdlib version (LinkOnceODR linkage; variadic-info hygiene).

### v1.2 Hardening

Seven critical/high security hardening items landed, closing exposure
to subprocess shell-string injection (agent_subprocess.c), Python-FFI
AST injection, integer overflows in arena/KB-persistence/image-IO,
path traversal + TOCTOU, Windows-subprocess buffer overflow,
error-propagation patterns (36 silent-swallow sites), ReDoS,
SQL injection, and unvalidated URLs. See
[SECURITY.md](../../SECURITY.md) and [HARDENING.md](../HARDENING.md).

---

## v1.4.0-connection & v1.4.1-connection Feature Summary

`v1.4.0-connection` (shipped 2026-12-16) delivered the *systems profile* connecting Eshkol programs to the network, persistent storage, and each other, and `v1.4.1-connection` (2026-12-23, prepared for publication) layers OALR ABI v2 default, the packaged Embedding SDK (`Eshkol::ffi`), Executable MIR / zero-LLVM C11 AOT (`ADR-0067`), `Eshkol-Core` HIR (`ADR-0066`), and offline introspective CLI/REPL documentation on top. The v1.3-evolve series that preceded them closed the exactness programme (exact nested AD, region evacuation contracts, the Ozaki exact GPU tier) and hardened the release infrastructure.

### Connection and Systems

- **Linear networking**: sockets as linear resources with TLS via system
  libraries, HTTP/1.1 client and server, WebSocket, and Server-Sent Events
  (SSE) on an O(1) event loop
- **Write-ahead log (WAL) and atomic persistence**: durable state that
  recovers consistently after interrupted execution
- **Collective parallel operations**: deterministic native socket collectives
  layered on the work-stealing runtime
- **Subprocess sandboxing** and **shared-library tail transfer**
- **WebGPU browser VM dispatch** (ADR-0029): the bytecode VM dispatches tensor
  work to WebGPU in the browser; Site WASM is 457KB, VM WASM is 1927KB
- **Exact-rational tensors** (ADR-0058): tensors of dtype `exact` carry exact
  rational elements through arithmetic and AD

### Mathematics, AD, ML and SBLC

- **Full Mathematics Programme**: Grothendieck-era foundations (three eras),
  measure/Markov/disintegration, operator and C*-algebras, modal logic,
  geometry/DEC/gauge/schemes, the Hodge/Weil fourfold, algebraic groups,
  integrable systems, quantitative finance/SDE/Malliavin, physics (AQFT,
  electromagnetism, lattice QFT), HEP/Lie theory/amplitudes, set
  theory/forcing/ordinals, higher algebra/DG/operads, and cellular/condensed
  sheaves, with work-stealing arena two-cell semantics, costed contracts, and
  stochastic BLC confluence
- **`core.sblc.relax`** (ADR-0017 item 5): exact finite-logit oracle verified
  against native AD; Rao-Blackwellized REINFORCE with exact rational inner
  coins and variance-reduction confidence diagnostics; depth-masked
  Gumbel-Softmax/Concrete grammar proposals with strict closed-term projection
  and loud projection-error refusal — built on `core.sblc` and
  `core.ml.gradient_estimators`

### Formal Verification

- **395 top-level machine-checked Lean 4.12.0 theorems** across 12 standalone
  proof files (287 for the mathematics programme plus 108 in
  `EshkolSBLCRelaxation.lean`), with 0 `sorry` and 0 custom axioms, verified in
  Lean 4.12.0 CI
- **Verificatum Lean proof replay** (ADR-0061, ADR-0063)
- **86 verified examples**

### Surface Counts

- **1,840 declared language constructs** and **1,144 builtins** (`1,097` VM-table builtins)
- **1,007-row VM parity manifest**: 1,007 vm-supported, 0 native-only-justified,
  0 gap

---

## When to Use Eshkol

### Ideal Use Cases

**Numerical optimisation and scientific simulation:** The combination of automatic differentiation, efficient tensor operations, and deterministic memory makes Eshkol suitable for iterative algorithms such as gradient descent, Newton's method, and MCMC sampling, where garbage collection pauses would disrupt convergence.

**Neural network training and inference:** The 75+ ML builtins with reverse-mode AD provide a complete training framework. Integration at the compiler level removes the overhead of the Python interpreter. The SIMD → cBLAS → GPU dispatch chain optimises tensor operations across hardware.

**Cognitive architectures and agent systems:** The 22 builtins of the consciousness engine enable logic-based reasoning (unification, knowledge bases), probabilistic inference (factor graphs, belief propagation, free energy minimisation), and attention-based module competition (global workspace). These constitute first-class language operations rather than library calls.

**Real-time signal processing:** FFT, window functions, and digital filters operate on tensors with zero GC pauses. Combined with parallel primitives for multi-channel processing.

**Embedded machine learning:** The absence of garbage collector, deterministic memory footprint, and native compilation make Eshkol viable for deploying ML models on resource-constrained devices where Python/TensorFlow are infeasible.

**Mathematical research and symbolic computing:** Homoiconicity enables symbolic manipulation of mathematical expressions. `eval` enables runtime code construction and execution. The lambda registry preserves source S-expressions in closures for introspection.

**Web applications:** WASM compilation with 73 DOM/Canvas bindings enables interactive browser applications. Combined with the ML framework for client-side inference.

### Limitations

**Not ideal for:**
- Mobile applications (compilation targets desktop/server/WASM, no mobile SDK)
- Native GUI applications (no desktop GUI toolkit; graphics limited to WASM Canvas)
- Enterprise data processing at warehouse scale (SQLite is integrated via the agent FFI; client/server RDBMS drivers are not)

Networked services are in scope as of v1.4.0-connection: the release ships a
native HTTP/1.1 client and server, TLS, WebSocket, and SSE on an O(1) event
loop, with WAL-backed atomic persistence.

**Ecosystem maturity:**
- Package ecosystem is growing (40 stdlib modules, eshkol-pkg package manager, git-based registry)
- IDE support includes LSP server (1,019 lines) with completions, hover, go-to-definition, and a VSCode extension
- Debugging support via `--dump-ir` and `--dump-ast` flags, plus REPL JIT for interactive development
- Multi-shot continuations supported on native JIT, native AOT and the bytecode VM (escape-only captures still compile to plain setjmp/longjmp)

---

## Comparison with Other Languages

### Eshkol vs. Julia

Julia targets numerical computing with JIT compilation and multiple dispatch. Eshkol compiles ahead-of-time with single dispatch.

**Memory:** Julia's GC causes unpredictable pauses (problematic for real-time systems). Eshkol's arena system provides deterministic allocation/deallocation.

**AD Integration:** Julia's Zygote operates via source-to-source transformation at the Julia IR level. Eshkol's AD is integrated into the compiler, operating at AST, dual number, and computational graph levels simultaneously.

**ML framework:** Julia relies on Flux.jl (library-level). Eshkol has 75+ compiler-level ML builtins with SIMD acceleration and automatic GPU dispatch.

**Type system:** Julia's dynamic types with JIT specialisation contrast with Eshkol's gradual types with AOT compilation. Julia optimises for interactive performance. Eshkol optimises for production deployment.

**Syntax:** Julia's mathematical notation `A * B` vs. Eshkol's S-expressions `(tensor-dot A B)`. Syntax preference is subjective, but S-expressions enable true homoiconicity and `eval`.

### Eshkol vs. Python + JAX/PyTorch

Python with JAX/PyTorch provides automatic differentiation via program transformation or operator overloading.

**Performance:** Python is interpreted; JAX JIT-compiles traced functions. Eshkol compiles to native code ahead-of-time. For cold-start performance (first execution), Eshkol is faster. For iterative workloads (training loops), JAX's XLA compilation may match Eshkol after warmup.

**ML framework:** PyTorch/JAX provide extensive model libraries and pretrained weights. Eshkol's 75+ ML builtins cover the core operations (activations, losses, optimizers, CNN, transformer) but lack the breadth of PyTorch's ecosystem.

**Cognitive computing:** Neither JAX nor PyTorch offer built-in logic programming, probabilistic inference, or attention-based competition. Eshkol's consciousness engine is unique.

**Memory model:** Python's GC can trigger at any time. JAX's device arrays are manually managed but host-side allocations are GC'd. Eshkol provides full control over allocations.

**Composability:** JAX transforms work on pure functions only, which means that side effects break tracing. Eshkol's AD handles mutable state via pointers in closure environments.

**Ecosystem:** Python/JAX/PyTorch has vastly more libraries and community support.

### Eshkol vs. Scheme (Racket/Guile/Chez)

Eshkol is Scheme with different trade-offs:

**R7RS compliance:** Eshkol implements ~95% of R7RS-small (232 of 244 procedures). Full numeric tower, continuations, exceptions, promises, eval, records, bytevectors, and macros.

**Compilation:** Racket compiles to bytecode or uses a JIT. Guile interprets or JITs. Chez Scheme compiles to native code. Eshkol compiles to native via LLVM with access to LLVM's full optimisation suite.

**Continuations:** Racket/Chez provide full multi-shot continuations. Eshkol provides them too (stack copying on native, operand-stack snapshotting on the bytecode VM) while keeping escape-only captures on the zero-overhead setjmp/longjmp path, so coroutines, generators and backtracking are supported.

**Memory:** Both Racket and Guile use precise garbage collectors. Eshkol uses arenas. For programs with predictable lifetimes, such as scientific simulations, arenas are faster. For programs with complex object graphs, such as symbolic algebra, GC may be easier.

**Unique to Eshkol:** Three-mode automatic differentiation, 75+ ML builtins, consciousness engine, GPU acceleration, tensor operations, parallel primitives, signal processing, WASM compilation.

### Eshkol vs. Rust

Both pursue memory safety without garbage collection:

**Ownership:** Rust's borrow checker enforces exclusive mutability at compile time via affine types and lifetime annotations (strong guarantees, steep learning curve). Eshkol's OALR uses arena regions with optional linear types (simpler mental model, weaker guarantees).

**Performance:** Both compile to native code. Rust's zero-cost abstractions guarantee no runtime overhead. Eshkol's tagged values add overhead unless eliminated via type inference.

**Numerical computing:** Rust has no built-in AD, tensors, or ML framework (relies on libraries like Candle, Burn). Eshkol integrates all of these at the compiler level.

**Use case alignment:** Rust targets systems programming (operating systems, browsers, databases). Eshkol targets scientific computing (simulations, machine learning, cognitive architectures).

---

## Production Readiness

Eshkol v1.4.1-connection represents a **mature, production-ready implementation** for scientific computing, machine learning, networked systems, and cognitive architecture deployment. The implementation-scale figures below were measured on the v1.2.1-scale tree and have since grown. `lib/backend/` alone is 287,845 lines indexed and `inc/` is 75,279 lines indexed. The canonical language surface counts 1,840 declared constructs and 1,144 builtins (`1,097` VM-table builtins).

### Implementation Scale

| Component | Lines | Files |
|:---|---:|---:|
| LLVM backend (main + modules) | ~87,300 | 21 |
| XLA/StableHLO backend | ~3,960 | 6 |
| GPU/Metal backend | ~11,779 | 5 |
| Frontend (parser, macro, types) | ~16,400 | 3 |
| Runtime (arena, logic, inference, workspace) | ~7,200 | 12 |
| REPL JIT | ~4,679 | 1 |
| Tools (LSP, package manager, VS Code) | ~2,200 | 4+ |
| Headers | ~26,200 | 75 |
| Weight matrix transformer | ~7,400 | 1 |
| **Total C/C++ compiler infrastructure** | **~329,100** | **322** |
| Standard library (.esk) | ~17,400 | 96 modules |
| Test code (.esk) | ~113,400 | 1,729 files |

### Test Coverage

- **38 test directories** organised by feature: autodiff, bignum, closures, collections, complex, control_flow, error_handling, features, gpu, integration, io, json, lists, logic, macros, memory, migration, ml, modules, neural, numeric, parallel, parser, rational, repl, signal, stdlib, string, system, tco, types, typesystem, web, xla, benchmark, codegen
- **528 self-reported tests** across 37 automated test suites via shell scripts (plus the 87-test v1.2 edge-case gate) at the v1.2.1 measurement; the suite has grown with each release since
- **~113,400 lines** of test code at the v1.2.1 measurement
- **v1.4.0-connection formal layer**: 395 top-level machine-checked Lean 4.12.0 theorems across 12 standalone proof files (0 `sorry`, 0 custom axioms), 86 verified examples, and a 1,007-row VM parity manifest (1,007 vm-supported, 0 native-only-justified, 0 gap)

### Tooling

- **REPL JIT** ([repl_jit.cpp](../../lib/repl/repl_jit.cpp), 2,823 lines): LLVM OrcJIT with stdlib preloading, 237 precompiled functions, 305 globals
- **LSP server** ([eshkol_lsp.cpp](../../tools/lsp/eshkol_lsp.cpp), 1,112 lines): Completions, hover, go-to-definition, diagnostics, formatting
- **VSCode extension** ([tools/vscode-eshkol/](../../tools/vscode-eshkol/)): Syntax highlighting, LSP integration, build tasks
- **Package manager** ([eshkol_pkg.cpp](../../tools/pkg/eshkol_pkg.cpp), 941 lines): eshkol-pkg init/build/run/add/clean, TOML manifests, git-based registry
- **Docker images**: Debian debug/release, Ubuntu release, CUDA, XLA
- **CI/CD**: GitHub Actions for continuous integration and release automation
- **Homebrew**: `brew install eshkol` via tap

### Competitive Technical Advantages

**For gradient-based optimisation and machine learning:** Three-mode AD with arbitrary-depth nested differentiation (`ADR-0027`, `ADR-0057`). 1,144 builtins including compiler-level ML operations covering the complete training pipeline (init → forward → loss → backward → clip → optimize → schedule). SIMD → cBLAS → GPU automatic dispatch.

**For cognitive and agent-based systems:** 22 consciousness engine builtins implementing logic programming, active inference, and global workspace theory. No other compiled language provides these as first-class operations.

**For real-time scientific applications:** Arena allocation gives microsecond latency predictability that garbage collectors cannot match. Applications needing bounded worst-case execution time, such as robotics control loops, real-time signal processing, and edge AI inference, can run Eshkol code where Python, Julia, and JVM languages fail determinism requirements.

**For production deployment:** Ahead-of-time compilation to native binaries eliminates Python interpreter overhead (~10-100x for control flow), JIT warmup time, and runtime dependencies.

---

## See Also

- [Getting Started](GETTING_STARTED.md): Installation, first programs
- [Scheme Compatibility](SCHEME_COMPATIBILITY.md): R7RS compliance deep dive
- [Compiler Architecture](COMPILER_ARCHITECTURE.md): LLVM backend, compilation phases
- [Type System](TYPE_SYSTEM.md): Tagged values, HoTT types, gradual typing
- [Memory Management](MEMORY_MANAGEMENT.md): OALR system, object headers
- [Automatic Differentiation](AUTODIFF.md): Three AD modes, tape architecture
- [Machine Learning](MACHINE_LEARNING.md): 75+ ML builtins deep dive
- [Consciousness Engine](CONSCIOUSNESS_ENGINE.md): Logic, active inference, global workspace
- [GPU Acceleration](GPU_ACCELERATION.md): Metal, SF64, cost model
- [Parallel Computing](PARALLEL_COMPUTING.md): Work-stealing, parallel primitives
- [Signal Processing](SIGNAL_PROCESSING.md): FFT, filters, windows
- [Exact Arithmetic](EXACT_ARITHMETIC.md): Numeric tower, bignum, rational
- [Continuations](CONTINUATIONS.md): call/cc, dynamic-wind, guard/raise
- [Web Platform](WEB_PLATFORM.md): WASM, DOM API, Canvas
- [Module System](MODULE_SYSTEM.md): require/provide, precompiled stdlib
- [REPL JIT](REPL_JIT.md): Interactive development
- [API Reference](../API_REFERENCE.md): Complete function reference
