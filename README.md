<div align="center">

<br>

# Eshkol

## A Programming Language for Mathematical Computing

Eshkol is a Scheme-based programming language that unifies functional programming with native automatic differentiation, providing a mathematically rigorous foundation for gradient-based optimisation, numerical simulation, and machine learning. Built on Homotopy Type Theory foundations and compiled to native code via LLVM, Eshkol delivers mathematical correctness and deterministic performance without sacrificing the elegance of homoiconic Lisp syntax.

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE) [![Version](https://img.shields.io/badge/version-v1.4.1--connection-blue.svg)](RELEASE_NOTES.md)

**Prepared for publication** v1.4.1-connection
**Release date:** Wednesday, December 23, 2026.

The release profile registers <!-- release-record:ctest -->CTest **1,936/1,936**<!-- /release-record --> cases and <!-- release-record:vm-parity -->VM parity differential **520/520**<!-- /release-record -->. Publication requires the full
test suite, cross-engine parity and platform checks to pass on the same commit.
See the [latest published release](https://github.com/tsotchke/eshkol/releases/latest),
[release notes](RELEASE_NOTES.md) and [upgrading guide](docs/UPGRADING.md).

**[Full documentation index](docs/README.md)** — every guide, reference, and design doc in one place.

<br>

<img alt="Eshkol" src="./site/static/img/eshkol-logo-light-transparent.png" width="320">

<br>

</div>

---

### Why Eshkol?

**One unified calculus — not a pile of bolted-on features.**

Everything in Eshkol is built around a single three-axis architecture (**`Eshkol-Core`**, [ADR-0066](docs/design/adr/0066-eshkol-core-sequent-dill-hir.md), with model-level invariants checked in [Lean 4](verification/lean-kernel/EshkolCoreSoundness.lean)):

1. **One Polarized Quantitative Sequent IR ($\bar\lambda\mu\tilde\mu_Q$ + 2LTT):** QTT multiplicities (`0` erased / `1` linear / `ω` unrestricted) drive type erasure and `noalias nonnull align 16` LLVM 21 emission on the HIR pipeline (`--hir-verify`, `--hir-lower-ll`, `--hir-lower-eskb`), while 2-level type theory separates strict compile-time shapes/proofs from fibrant HoTT paths.
2. **One Deterministic Memory Model (OALR ABI v2):** 32-byte 16-byte-aligned object headers with runtime-verified layout descriptors, synchronous lexical regions, and zero background GC pauses; objects interoperate zero-copy with C11 and Fortran 2008 `ISO_C_BINDING` via `eshkol_tensor_view_t`. On Apple M2 Ultra (`gfortran 15.2.0 -O3 -march=native` vs Eshkol ABI v2, see [benchmarks/fortran_vs_eshkol/RESULTS.md](benchmarks/fortran_vs_eshkol/RESULTS.md)):
   - Zero-copy `eshkol_view_daxpy_1d` C/SDK view kernel ($10^6$, 50 iters): `12.69 ms` vs `gfortran` `15.21 ms` (**1.20× faster**); immutable functional `.esk` tensor DAXPY: `55.0 ms` (allocates per step).
   - $512\times 512$ DGEMM (5 iters): Eshkol `matmul` (Accelerate BLAS dispatch) `3.0 ms` vs `gfortran` built-in `MATMUL` `35.82 ms` (**11.9× faster**).
3. **One Differentiation Engine (DiLL / CRDC):** Forward JVP, arbitrary-order Taylor jets, static zero-tape reverse VJP, and DBSP incremental change-actions all arise from Differential Linear Logic co-dereliction, backed by a unit-verified Danos–Regnier proof-net checker (`lib/hir/hir_diff_net.cpp`).

Everything else (exact algebra, algebraic geometry, active inference, networking, and WebAssembly) is layered cleanly as stdlib modules on top of that core.

**Because calculus should be a compiler primitive, not a library.**

```scheme
;; Train a linear model: learn y = 2x from data
;; The compiler differentiates the loss function automatically.

(define training-data '((1.0 2.0) (2.0 4.0) (3.0 6.0) (4.0 8.0) (5.0 10.0)))

(define (predict w x) (* w x))

(define (loss w)
  (fold-left (lambda (total pair)
    (let ((error (- (predict w (car pair)) (cadr pair))))
      (+ total (* error error))))
    0.0 training-data))

;; Gradient descent — the compiler computes d(loss)/dw
(define (train w lr steps)
  (if (= steps 0) w
    (train (- w (* lr (derivative loss w))) lr (- steps 1))))

(display (train 0.0 0.01 200))  ;; => 2 (learned w = 2)
```

Eshkol brings **mathematical computing to Lisp** and delivers what other languages promise:

- **True automatic differentiation** - Not numerical approximation. Exact symbolic, forward-mode, and reverse-mode AD with full vector calculus (∇, ∇·, ∇×, ∇²) on both the LLVM backend and the bytecode VM, composing to arbitrary nesting depth across forward, reverse, and mixed passes with unique 64-bit perturbation epochs (ADR-0057). `divergence`/`curl` seed one forward dual per input variable and read the tangent of each output component, so a gradient field's curl is exactly `#(0 0 0)` and `(ad-finite-difference-evals)` reads 0. Cross-engine agreement is measured, not asserted: `tests/vm_parity/corpus/72_curl_field_shapes.esk`
- **Systems profile, networking, and linear handles** - O(1) event-loop scaling (`kqueue`/`epoll`), managed-resource TCP/UDP/TLS leases (ADR-0055), Unix domain sockets, non-blocking HTTP/WebSocket server, bounded native HTTP SSE streaming, fibres/coroutines, and deterministic socket collectives. Under `--strict-resources` (ADR-0056), sockets, TLS, file ports, event loops, threads, mutexes, condition variables, and subprocesses enforce `open -> borrowed -> open -> closed` typestate at compile time.
- **Capability policies & OS sandboxing** - A single narrow-only store for capability policies covers shell, subprocess, socket, network, and FFI sinks across LLVM JIT, AOT, and the bytecode VM. This store is backed by Darwin Seatbelt and Linux seccomp/Landlock subprocess sandboxing, as well as a native in-process Keychain bridge.
- **Ownership and type annotations** - The native compiler, JIT, REPL and hosted bytecode compiler check moves, borrows, and every alias, closure and stored reference to an owned value before execution. Legacy programs can use `--unsafe` to skip static checks. A successful `(the <type> expr)` returns the evaluated operand. A runtime tag mismatch raises a catchable condition.
- **Exact mathematics & verified execution** - Exact-rational tensor elements (ADR-0058), exact linear algebra and PSD certificates, unified signed-curvature stereographic geometry (`core.curvature`, ADR-0018), finite decidable mathematics (`core.sheaf`, `core.topos`, `core.ring`, `core.category`, `core.simplicial`, `core.homological`, `core.monoidal`, `core.theory`, `core.effective`), and Verificatum independent proof replay (ADR-0061).
- **Explicit reclamation points** - Region teardown runs synchronously, including escape traversal and promotion. Eshkol does not run an independently scheduled heap collector; region-exit cost still depends on the objects and graph being processed.
- **Native compilation & zero-dependency codecs** - LLVM backend generates native code across macOS, Linux, and Windows with built-in PNG/JPEG/BMP/WebP codecs (no system libpng/libjpeg/libwebp dependency).
- **Web platform** - Compiles to WebAssembly with a 97-binding `web-*` browser API (`lib/web/web.esk`) and WebGPU tensor dispatch with explicit CPU fallback. The project website is itself written in Eshkol. AD works in the browser via dual number propagation through the 73-opcode core bytecode VM.
- **Consciousness engine** - 22 compiled primitives: logic programming (unification, knowledge bases), active inference (factor graphs, belief propagation, free energy), and global workspace theory (softmax competition, content broadcasting).
- **Mathematical rigor** - HoTT type foundations: a cubical type theory in the compiler checks proofs about identity types, univalence and higher inductive types at compile time and computes with them (ADR-0043, [HoTT guide](docs/guide/HOTT.md)); dependent, refinement, row-polymorphic, higher-rank, and session types build toward the v2.0 target.

---

## Try It Now

**No installation required.** Visit **[eshkol.ai](https://eshkol.ai)** to try Eshkol in your browser:

- **Playground**: Full REPL running the 73-opcode core bytecode VM in WebAssembly
- **Learn**: interactive textbook with runnable code examples, plus 27 in-depth tutorials
- **Examples**: 10 complete programs you can run instantly (AD, neural networks, ODE solving, logic programming)

The website itself is written in Eshkol and compiles to WebAssembly. Automatic differentiation works in the browser:

```scheme
(derivative (lambda (x) (* x x x)) 2.0)  ;; => 12.0 (3x² at x=2)
```

---

## Automatic Differentiation

Eshkol's AD is a compiler primitive: exact forward-mode, reverse-mode, and
symbolic differentiation out of the box, plus (new in v1.3.0-evolve) an
**arbitrary-order Taylor-tower engine**. `(derivative-n f x k)` and
`(taylor f x k)` give you the `k`-th derivative or the full coefficient
series for any `k`, exactly (arbitrary-precision bignum/rational, not
floating-point) when the math supports it, with validated interval-remainder
bounds (`taylor-model`) and sparse multivariate recovery
(`sparse-hessian`, `mixed-partial`, `gradient-n`) on top:

```scheme
(derivative-n (lambda (y) (* y y y)) 3.0 1)  ;; => 27  (f'(x) = 3x^2 at x=3)
(taylor (lambda (x) (exp x)) 0.5 4)          ;; => the first 5 Taylor coefficients of exp at x=0.5
```

`gradient` is exact reverse-mode AD **however the callable is reached** (named directly, passed through a function parameter, wrapped, or applied in curried form). `(gradient f pt)` through a wrapper and the curried `((gradient f) pt)` are byte-identical to the direct call, with no finite-difference fallback anywhere in the gradient path.

See the [Automatic Differentiation guide](docs/guide/AUTOMATIC_DIFFERENTIATION.md)
for the full walkthrough, or [CHANGELOG.md](CHANGELOG.md) for the phase-by-phase
(P0-P12) engineering detail.

---

## Quick Start

### Installation

Once `v1.4.0-connection` is published, use the command for your platform to
install the `lite` SDK in `.eshkol` under your home directory. The installer
selects the archive for your processor, checks its SHA-256 digest against
`SHA256SUMS.txt`, and verifies the installed compiler version.

**macOS and Linux**

```sh
curl -fsSL https://eshkol.ai/install.sh | sh
```

Run the printed `export` command to add Eshkol to your current shell's `PATH`.
To choose a different build and directory, replace the final `sh` with
`sh -s -- --variant xla --prefix "$HOME/tools/eshkol"`.
Linux also supports `--variant cuda`.

**Windows PowerShell**

```powershell
irm https://eshkol.ai/install.ps1 | iex
```

The installer adds Eshkol to your user `PATH`. For a custom installation,
save [install.ps1](https://eshkol.ai/install.ps1) and run
`.\install.ps1 -Variant xla -Prefix "$HOME\Tools\Eshkol"`.
Windows x64 also supports `-Variant cuda`.

**Build from source**

```bash
# Prerequisites: CMake 3.14+, LLVM, C17/C++20 compiler
git clone https://github.com/tsotchke/eshkol.git
cd eshkol

# Build
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build

# Optional: Build REPL
cmake --build build --target eshkol-repl

# Add to PATH
export PATH=$PATH:$(pwd)/build
```

### Hello, World!

```scheme
;; hello.esk
(display "Hello, Eshkol!")
(newline)
```

```bash
eshkol-run -r hello.esk                  # JIT-run the file
eshkol-run hello.esk -o hello && ./hello # or compile a native binary, then run it
```

Run `eshkol-run` from the repository root or an installed prefix so that `(require ...)` finds the standard library sources. With no `-o`, it writes `a.out` and prints how to run it.

---

## Design Philosophy

The language embodies three fundamental principles that distinguish it from existing mathematical computing environments:

### **1. Differentiation as a Language Primitive**

Automatic differentiation is intrinsic to the language semantics rather than a library feature. Eshkol provides three distinct AD modes (symbolic, forward-mode, reverse-mode) with native support for vector calculus operators (∇, ∇·, ∇×, ∇²) and exact nested higher-order differentiation through a computational tape-stack architecture.

```scheme
;; Define any differentiable function
(define (loss-function params data)
  (let ((predictions (neural-network params data)))
    (mean-squared-error predictions (data-labels data))))

;; Compute exact gradients - no frameworks, no approximations.
;; `gradient` takes (function vector); close over the data inside a
;; one-vector-argument lambda so the gradient is taken w.r.t. params only.
(define gradients
  (gradient (lambda (p) (loss-function p training-data))
            initial-params))

;; Exact higher-order derivatives by nesting the scalar `derivative` operator.
;; f(x) = x^3  ->  f''(2) = 6*2 = 12
(derivative (lambda (x)
              (derivative (lambda (y) (* y y y)) x))
            2.0)   ;; => 12
```

### **2. Deterministic Memory Management**

Arena-based allocation with Ownership-Aware Lexical Regions (OALR) eliminates garbage collection entirely, providing O(1) allocation and deterministic deallocation. This architecture ensures predictable performance characteristics essential for real-time systems and production machine learning deployments. As of v1.3.4, **automatic per-iteration reclamation matches explicit `with-region`** even in a resident tick/daemon loop that mutates persistent state every iteration: such a loop is lowered with a per-loop nursery whose write barriers promote escapees and whose back edge resets the nursery, so RSS stays flat without any explicit region annotation. `with-region` remains available for scratch regions but is no longer *required* to get flat RSS in a long-running loop.

**What "flat" covers.** Exactly zero bytes per tick, indefinitely, for a loop whose per-tick allocation is transient and whose stores into persistent state publish immediates or already-persistent objects. The five barriered structural mutation channels admitted into the automatic per-iteration nursery (`vector-set!`, `vector-fill!`, `hash-table-set!`, `set-car!`, `set-cdr!`) measure byte-identical arena totals at 200 000 and 1 600 000 ticks. Variable `set!`, `tensor-set!`, and AD ops conservatively opt out of the automatic nursery and use explicit `with-region` or `region-open`/`region-close` for the same flat reclamation. A tick that allocates a **fresh** heap object and publishes it into a persistent slot retains that object's bytes, 48 per cons cell, because the value it supersedes is dead but unprovably so without a tracing collector. This is the no-GC design boundary, the one shape that is not flat, and how to write around it (plus the open build item to remove it) is set out in [docs/reference/runtime/memory-model.md](docs/reference/runtime/memory-model.md#what-is-flat-and-what-is-not).

**Which engine reclaims.** The *automatic* per-iteration nursery above is a **native-engine** capability (`eshkol-run`, JIT and AOT). The **bytecode VM** (`eshkol-vm-standalone-test`) has no nursery, but `with-region` reclaims there too as of the Stage-1 region evacuator: measured on the v1.3.5-evolve release cut at 33 MB, 34 MB and 34 MB across 1 000/4 000/16 000 iterations of the same fixture, against 304 MB with the evacuator disabled and 125 MB for the unwrapped control. A resident VM loop therefore needs an explicit `with-region` where a native one does not. Handle-scoped VM reclamation (`region-open` / `region-close`, Stage-2) is also implemented in v1.4.0-connection. See [docs/reference/runtime/memory-model.md](docs/reference/runtime/memory-model.md#which-engine-reclaims).

```scheme
;; Automatic scope-based memory management (native engine)
(with-region 'computation
  (let ((large-dataset (load-training-data)))
    (train-model large-dataset)))
;; All memory automatically freed - no GC pauses, ever
;; (bytecode VM: same value, and — wrapped in `with-region` — the same flat RSS)

;; Explicit ownership semantics when needed
(define resource (owned (acquire-expensive-resource)))
(transfer-to-subsystem (move resource))  ; Compile-time ownership tracking
```

### **3. Mathematical Rigor Through Type Theory**

The gradual type system, grounded in Homotopy Type Theory, enables compile-time verification of dimensional correctness, resource linearity, and functional purity while preserving Scheme's dynamic flexibility. A type mismatch produces a warning without preventing compilation, so prototyping stays fast. Linearity is the deliberate exception: a `Qubit` linearity violation is a compile-time error in the default mode on both engines, stops code generation and writes no artefact, and any emitted error diagnostic prevents emission and execution.

```scheme
;; Types provide compile-time guarantees without runtime overhead
(define (matrix-multiply (A : Matrix<Float64, m, n>) 
                        (B : Matrix<Float64, n, p>)) : Matrix<Float64, m, p>
  (matmul A B))  ; Dimensions verified at compile-time

;; Linear resources with compile-time consumption tracking
(define quantum-state : (Linear (Superposition 8))
  (prepare-quantum-register))
(define measurement (measure quantum-state))  ; quantum-state consumed
```

---

## Technical Implementation

### Compiler Architecture

Eshkol is implemented as a **production compiler** written in C17/C++20, utilising LLVM for native code generation. The implementation comprises:

- **Parser driven by an explicit continuation stack** (a child parse suspends into a heap-allocated coroutine frame, so native stack consumption is independent of grammar nesting), with full macro expansion (syntax-rules)
- **HoTT type checker** with bidirectional checking: synthesis, and the checking direction for lambdas, applications, `let`, `define`, declarations and `(the T e)`, judged tail by tail; dependent types (Pi, Sigma, universe levels, length-indexed vectors, `define-type` families) with definitional equality by normalisation, enforced at compile time (ADR-0042)
- **LLVM & Executable MIR backends**: modular LLVM code generator (`61` `*codegen*.cpp` modules totalling 114,699 lines, with the core driver `lib/backend/llvm_codegen.cpp` decomposed to 1,096 lines), paired with the zero-LLVM `Eshkol-Core` HIR (`lib/hir/`, 42,792 lines across 17 files) and Executable MIR (`lib/mir/`, 4,888 lines across 5 files, lowering to ISO C11 AOT under `-DESHKOL_ENABLE_LLVM=OFF` and ESKB bytecode VM)
- **Arena memory allocator** with optimised allocation primitives
- **Production JIT REPL** enabling interactive development with persistent state

### Runtime Representation

All values are represented as **16-byte tagged structures** with 8-bit type tags and efficient union-based storage. Heap objects use **8-byte headers** with subtype information. This lets the system consolidate types while preserving fine-grained semantic distinctions:

```c
typedef struct eshkol_tagged_value {
    uint8_t type;        // Primary type classification
    uint8_t flags;       // Exactness, linearity, ownership flags  
    uint16_t reserved;   // Future extensibility
    union {
        int64_t int_val;     // Exact integers, symbols, characters
        double double_val;   // Inexact real numbers
        uint64_t ptr_val;    // Heap object pointers
    } data;
} eshkol_tagged_value_t;  // Exactly 16 bytes for cache efficiency
```

### Memory Architecture

The arena allocator implements **bump-pointer allocation** with lexical scope tracking, delivering O(1) allocation performance and deterministic cleanup:

- **64KB default block size** optimised for CPU cache behaviour
- **Scope stack management** for nested region tracking
- **Header-prefixed objects** enabling type introspection and metadata
- **Zero fragmentation** through sequential allocation patterns

### Automatic Differentiation System

#### Forward-Mode (Dual Numbers)
Utilises **dual number arithmetic** for efficient first-derivative computation:

```c
typedef struct eshkol_dual_number {
    double value;       // f(x)
    double derivative;  // f'(x)
} eshkol_dual_number_t;  // 16 bytes, perfect for SIMD
```

#### Reverse-Mode (Computational Graphs)
Implements **tape-based automatic differentiation** with support for arbitrary nesting:

```c
typedef struct ad_tape {
    ad_node_t** nodes;       // Nodes in evaluation order
    size_t num_nodes;        // Current node count
    ad_node_t** variables;   // Input variable references
    size_t num_variables;    // Variable count
} ad_tape_t;

// Global tape stack for nested gradient computation
extern ad_tape_t* __ad_tape_stack[32];
extern int __ad_tape_depth;
```

#### Symbolic Mode
Performs **compile-time AST transformation** for symbolic differentiation with algebraic simplification.

---

## Language Capabilities

### Core Scheme Compatibility

Eshkol implements **R7RS-compatible Scheme** with modern extensions:

- **122 special forms**: `define`, `lambda`, `let`/`let*`/`letrec`, `if`/`cond`/`case`/`match`, `quote`/`quasiquote`, `guard`/`raise`, `call/cc`, `dynamic-wind`, and more
- **1,144 built-in functions** (1,840-construct canonical language surface with special forms/AST ops/prelude, see [docs/FEATURE_MATRIX.md](docs/FEATURE_MATRIX.md)): Complete numeric tower (int64/bignum/rational/double/complex), list operations, string manipulation, I/O, ML builtins — reconciled against the generated language-surface manifest
- **Hygienic macros**: Full `syntax-rules` implementation with pattern matching
- **Lexical closures**: First-class functions with captured environment support
- **Tail call optimisation**: Direct elimination and trampoline-based constant-stack recursion

### Extended Capabilities

#### Automatic Differentiation (8 Operators)
```scheme
(derivative f x)                    ; Forward-mode: ℝ → ℝ
(gradient f point)                  ; Reverse-mode: ℝⁿ → ℝⁿ  
(jacobian F point)                  ; Vector function: ℝⁿ → ℝᵐˣⁿ
(hessian f point)                   ; Second derivatives: ℝⁿ → ℝⁿˣⁿ
(divergence F point)                ; ∇·F: ℝⁿ → ℝ
(curl F point)                      ; ∇×F: ℝ³ → ℝ³
(laplacian f point)                 ; ∇²f: ℝⁿ → ℝ
(directional-derivative f p dir)    ; D_v f: directional derivative
```

**New in v1.3.0-evolve — the Taylor-tower AD matrix.** Beyond the classic
operators, Eshkol now differentiates to *arbitrary order*, returns *exact*
(bignum/rational) derivatives, and provides validated (Taylor-model),
multivariate, tensor, sparse, and checkpointed-reverse AD:

```scheme
(taylor f x k)                      ; K+1 Taylor coefficients of f at x
(derivative-n f x k)                ; k-th derivative, any order, exact when possible
(mixed-partial f xs idxs)           ; arbitrary-order mixed partial derivative
(gradient-n f xs order)             ; full order>=3 symmetric derivative tensor
(taylor-model f x0 r k)             ; validated AD: polynomial + interval remainder
(sparse-hessian f xs)               ; sparse Hessian via colored recovery
```

```scheme
(derivative-n (lambda (x) (* x x x x x)) 2.0 3)   ; => 240   (d³/dx³ x⁵, any order)
(derivative-n (lambda (x) (expt x 30)) 7 1)       ; => 96597172674395391805128210  (EXACT bignum)
(taylor (lambda (x) (exp x)) 0.0 4)               ; => (1 1 0.5 0.16666666666666666 0.041666666666666664)
```

See the **[Automatic Differentiation user guide](docs/guide/AUTOMATIC_DIFFERENTIATION.md)**
for the full surface — arbitrary order, exact coefficients, mixed partials,
tensor towers, Taylor models, sparse Hessians, checkpointed reverse,
differentiable control flow, and tower numerics — every example runnable.


#### N-Dimensional Tensors (30+ Operations)
```scheme
;; Tensor creation and manipulation
(zeros 100)                         ; 1D zero vector
(ones 10 10)                        ; 2D identity preparation
(eye 4)                             ; 4×4 identity matrix
(arange 0 100 0.1)                  ; 1000-element range
(linspace -1 1 1000)                ; Linearly-spaced values

;; Linear algebra operations
(matmul A B)                        ; Matrix multiplication
(tensor-dot u v)                    ; Dot product / contraction
(transpose M)                       ; Matrix transposition
(solve A b)                         ; Linear system solution (LU decomposition)
(det M)                             ; Determinant (Gaussian elimination)
(inv M)                             ; Matrix inverse (Gauss-Jordan)
```

#### Advanced Memory Management
```scheme
;; Arena-based regions with automatic cleanup (native engine)
(with-region 'training-session
  (let ((model (initialize-large-model))
        (data (load-training-batch)))
    (gradient-descent-step model data)))
;; Memory deterministically freed
;; (bytecode VM: same value, and — wrapped in `with-region` — the same flat RSS)

;; Ownership and borrowing semantics
(define resource (owned (acquire-gpu-buffer)))
(define processed (move resource))              ; Transfer ownership
(borrow processed (lambda (r) (analyze r)))    ; Temporary access
(define shared-ref (shared processed))          ; Reference counting
```

#### Advanced Type System
```scheme
;; HoTT-based gradual typing with dependent types
(define (safe-array-access (arr : Vector<Float64, n>) 
                          (idx : Nat) {idx < n}) : Float64
  (vector-ref arr idx))  ; Bounds verified statically

;; Polymorphic function types
(define map : (∀ (A B) (-> (-> A B) (List A) (List B)))
  (lambda (f lst) ...))

;; Linear resource tracking
(define quantum-state : (Linear Superposition)
  (prepare-quantum-bits 8))
(measure quantum-state)  ; Consumption verified at compile-time
```

---

## Demonstrated Applications

### Neural Network Training

Complete multi-layer perceptron with automatic differentiation:

```scheme
(require stdlib)

;; Define network architecture
(define (neural-network weights inputs)
  (fold (lambda (layer input)
          (relu (tensor-add (matmul layer input) 
                           (layer-bias layer))))
        inputs
        weights))

;; Loss function with L2 regularization
(define (total-loss weights data targets lambda-reg)
  (+ (mse (neural-network weights data) targets)
     (* lambda-reg (sum-squares weights))))

;; Training step with exact gradients
(define (train-step weights data targets learning-rate)
  (let ((grad (gradient (lambda (w) (total-loss w data targets 0.01)) weights)))
    (tensor-sub weights (tensor-mul grad (vector learning-rate)))))

;; Training loop
(define final-weights
  (fold train-step initial-weights training-batches))
```

### Scientific Computing

Linear algebra and numerical methods implemented in pure Eshkol:

```scheme
(require math)  ; lib/math.esk

;; Solve system of equations: Ax = b
(define A (reshape (vector 4.0 1.0 2.0 3.0) 2 2))
(define b (vector 7.0 10.0))
(define x (solve A b 2))  ; Uses LU decomposition with partial pivoting

;; Numerical integration (Simpson's rule)
(define area (integrate (lambda (x) (* x x x)) 0.0 2.0 1000))

;; Root finding (Newton-Raphson method)
(define sqrt-2 
  (newton (lambda (x) (- (* x x) 2.0))     ; f(x) = x² - 2
          (lambda (x) (* 2.0 x))           ; f'(x) = 2x  
          1.0 1e-10 100))

;; Eigenvalue estimation (power iteration) over your own n×n matrix
(define dominant-eigenvalue
  (power-iteration covariance-matrix n 1000 1e-12))
```

The first three definitions run as written: `x` is `#(1.1 2.6)`, `area` is
`4.000000000000001` and `sqrt-2` is `1.4142135623730951`.

### Vector Calculus

Physical field analysis with native differential operators:

```scheme
;; Electric field: E = ∇V (gradient of potential)
(define (electric-field potential point)
  (gradient potential point))

;; Divergence theorem verification: ∇·E  
(define (field-divergence E-field region-points)
  (map (lambda (p) (divergence E-field p)) region-points))

;; Curl for magnetic fields: B = ∇×A
(define (magnetic-field vector-potential point)
  (curl vector-potential point))

;; Wave equation: ∇²φ - (1/c²)(∂²φ/∂t²) = 0
(define (laplacian-operator scalar-field point)
  (laplacian scalar-field point))
```

---

## Performance Characteristics

### Compilation Performance

| Component | Compile Time | Generated IR | Native Perf |
|-----------|-------------|--------------|-------------|
| Simple expression | ~50ms | Optimized | C-performance |
| Neural network | ~800ms | SIMD-enabled | parity with NumPy |
| Tensor operations | ~200ms | Vectorized | Hand-tuned speed |

### Memory Performance

- **Arena allocation**: O(1) bump-pointer, zero fragmentation
- **Cache efficiency**: 16-byte tagged values, 32-byte cons cells
- **Deterministic cleanup**: No GC pauses, predictable latency
- **Memory usage**: Competitive with manually managed C++

### Autodiff Overhead

- **Forward-mode**: 2-3x slowdown (industry standard)
- **Reverse-mode**: 3-5x slowdown with O(n) memory (optimal)
- **Symbolic**: Zero runtime overhead (compile-time transformation)
- **Nested gradients**: Logarithmic space complexity via tape stack

---

## Unique Technical Achievements

### 1. True Homoiconicity with Native Compilation

Unlike interpreted Lisps, Eshkol **preserves code-as-data semantics** while generating native machine code. Lambda functions maintain their S-expression representations through a runtime registry for full introspection of compiled code.

### 2. Mixed-Type Lists with Complete Type Preservation

Each cons cell stores **complete type information** in both car and cdr positions, enabling heterogeneous lists with zero type erasure:

```scheme
;; Each element retains full type information
(define mixed-list (list 42 "hello" (lambda (x) x) #(1.0 2.0 3.0)))
(map type-of mixed-list)  ; => (1 8 9 8)
```

`type-of` returns the runtime type tag (`inc/eshkol/eshkol.h`, `eshkol_value_type_t`):
`1` is `ESHKOL_VALUE_INT64`, `8` is `ESHKOL_VALUE_HEAP_PTR` (the string and the
`#(...)` literal, told apart by the object header's subtype) and `9` is
`ESHKOL_VALUE_CALLABLE`. `type-name` gives the readable name as a symbol:
`(map type-name mixed-list)` is `(integer string procedure tensor)`.

### 3. Region Memory Management and Compile-Time Ownership Safety

Arena allocation with **compile-time ownership tracking** provides memory safety for owned values. Linear ownership and borrow checking prevent use-after-free and double-free of owned values at compilation time, on the JIT, AOT, the REPL and the bytecode VM alike. Before any code is generated, the checker refuses every read or move of an owned value after it has been moved, whether through its owner, another binding, a data structure, a closure, a loop variable or a procedure that keeps its argument. Region exits reclaim arena memory deterministically and promote the values that escape. See [ownership](docs/reference/language/ownership.md) for the exact rules and the [memory model](docs/reference/runtime/memory-model.md) for reclamation triggers.

### 4. Three-Mode Automatic Differentiation

The only language providing **symbolic**, **forward-mode**, and **reverse-mode** AD with seamless interoperability:

```scheme
;; Symbolic (compile-time, zero overhead)
(diff (* x x) x)  ; → (* 2 x)

;; Forward-mode (dual numbers, exact derivatives)  
(derivative (lambda (x) (* x x x)) 2.0)  ; → 12.0

;; Reverse-mode (computational graphs, scalable to large functions)
(gradient (lambda (v) (complex-loss-function v)) parameter-vector)
```

### 5. HoTT-Based Type System

Dependent types enable **compile-time verification** of array bounds, matrix dimensions, and resource consumption:

```scheme
;; Matrix multiplication with dimension checking
(define (safe-matmul (A : Matrix<Float64, m, k>) 
                    (B : Matrix<Float64, k, n>)) : Matrix<Float64, m, n>
  (matmul A B))  ; k dimensions must match - verified statically
```

Identity types, univalence and higher inductive types are checked and computed by the compiler's cubical kernel (ADR-0043). The fundamental group of the circle, by encode-decode, with the winding number computed at compile time:

```scheme
(hott (import circle))
(display (hott-eval (winding (trans 0 S1 base base base loop loop))))  ; => (pos 2)
```

---

## Installation and Quick Start

For a prebuilt SDK, use the [one-line installers](#installation). The
prerequisites below apply to source builds.

### Prerequisites

- **CMake** 3.14+ (build system)
- **LLVM** (backend and JIT). The source compiles against LLVM 18 through 24; a build pins one major version (21 by default, overridable with `ESHKOL_REQUIRED_LLVM_MAJOR`) and aborts if the toolchain's major does not match
- **C17/C++20 compiler** (GCC 11+, Clang 14+). This release is built and verified with GCC 13 and with Clang/LLVM 21; GCC 15 is not a supported host compiler for building Eshkol itself ([build notes](docs/platform/BUILD_NOTES.md#supported-host-compilers))
- **Ninja** (recommended build tool)
- **Readline** (optional, for REPL enhancements)

### Build from Source

```bash
git clone https://github.com/tsotchke/eshkol.git
cd eshkol

# Configure build
cmake -B build -DCMAKE_BUILD_TYPE=Release

# Compile (parallel build recommended)
cmake --build build -j$(nproc)

# Optional: Build interactive REPL
cmake --build build --target eshkol-repl

# Add to path
export PATH=$PATH:$(pwd)/build
```

### Verification

```bash
# Test basic functionality
eshkol-run -e '(display (+ 1 2 3))'  # Should output: 6

# Test automatic differentiation  
eshkol-run -e '(display (derivative (lambda (x) (* x x)) 5.0))'  # Should output: 10

# Test neural network capability
eshkol-run -r tests/neural/nn_working.esk

# Interactive REPL
eshkol-repl
```

### First Program

Create `gradient.esk`:

```scheme
;; gradient.esk - Gradient computation demonstration
(require stdlib)

(define (quadratic x) (+ (* x x) (* 2 x) 1))
(define point 3.0)

(display "f(x) = x² + 2x + 1")
(newline)
(display "f(3) = ") (display (quadratic point)) (newline)
(display "f'(3) = ") (display (derivative quadratic point)) (newline)

;; Expected output:
;; f(x) = x² + 2x + 1
;; f(3) = 16
;; f'(3) = 8
```

Execute: `eshkol-run gradient.esk -o gradient && ./gradient` (or `eshkol-run -r gradient.esk`)

---

## Language Features

### Complete Scheme Foundation

- **Lexical scoping** with proper closures and captured environments
- **Proper tail calls** with direct elimination and trampoline support  
- **Hygienic macros** via syntax-rules with pattern matching
- **First-class continuations** (`call/cc`, `dynamic-wind`)
- **R7RS compatibility** for core semantics and standard procedures

### Mathematical Computing Extensions

- **N-dimensional tensors** with element-wise operations and broadcasting
- **Linear algebra**: LU decomposition, QR, SVD, Cholesky, eigenvalue estimation
- **Numerical methods**: Simpson's integration, Newton-Raphson root finding, ODE solvers (Euler, RK4)
- **Vector field analysis**: divergence, curl, Laplacian operators
- **Statistical functions**: variance, covariance, correlation, distributions
- **Signal processing**: FFT/IFFT, window functions (Hamming, Hann, Blackman, Kaiser), FIR/IIR filters, Butterworth design

### Machine Learning (v1.1)

- **75+ ML builtins**: activations, losses, optimizers, CNN layers, transformer ops, training utilities
- **Weight initialisation**: Xavier, Kaiming, LeCun (uniform and normal variants)
- **Training utilities**: learning rate schedulers, gradient clipping, dataloader
- **Optimisation algorithms**: gradient descent, Adam, L-BFGS, conjugate gradient

### v1.1-accelerate Features

- **GPU acceleration**: Metal (Apple Silicon) with SF64 software float64, CUDA (NVIDIA)
- **Parallel primitives**: `parallel-map`, `parallel-fold`, `parallel-filter`, `future`/`force`
- **Exact arithmetic**: Arbitrary-precision integers (bignums), rational numbers, R7RS numeric tower
- **Consciousness engine**: Logic programming, factor graphs with belief propagation, global workspace
- **First-class continuations**: `call/cc`, `dynamic-wind`, `guard`/`raise`
- **Dual backend**: Bytecode VM (64 core opcodes, ESKB format) alongside LLVM native compiler
- **Windows support**: Native Visual Studio 2022 + ClangCL/LLVM 21 build with UTF-8 REPL and DLL bundling

### v1.2-scale Features

**Get models into production.** Save them, load them, deploy them — and stop being surprised by edge cases.

- **Model serialisation**: `.eshkol-model` ESKB-extended binary format for round-tripping trained networks
- **Stable C FFI**: pybind11 Python bindings with NumPy zero-copy interop
- **Per-thread arenas**: Safe concurrent memory allocation; deep recursion (100K stack frames) on a 512 MB thread stack
- **Image I/O**: PNG/JPEG/WebP/BMP read/write/resize for vision pipelines through codecs built into the runtime (no external library on any platform)
- **Plotting stdlib**: Inline matplotlib-style charts via PNG output
- **Actionable error messages**: Compile errors point at the exact source line and column with caret underline
- **JSON Schema validation**: Draft 7 subset for experiment-manifest / preregistration enforcement (`json-schema-valid?`, `json-schema-validate`)
- **R7RS-compliant scoping**: User redefines of stdlib functions cleanly shadow the stdlib version (LinkOnceODR linkage; variadic-info hygiene)
- **WASM library mode**: `--wasm` produces self-contained module without falling through to native link
- **Hardening**: subprocess shell-injection hardening, Python FFI AST-injection hardening, integer-overflow guards (arena/KB/image), path-traversal defence, ReDoS protection, sanitizer-clean ASan/UBSan CI lane
- **87-test edge/security suite**: durable coverage for symbol consistency, AD tape state, parser line tracking, stdlib symbol resolution, HTTP/server smoke behaviour, and every hardening change in this release

### v1.4.1-connection Release (Prepared for Publication — December 23, 2026)

**Make OALR ABI v2 the default, ship the packaged Embedding SDK, and introduce
LLVM-independent Executable MIR / ISO C11 AOT compilation.**

- **OALR Object Memory ABI v2 default (`ADR-0012` Stages 0–6):** 32-byte,
  16-byte-aligned object headers (`ESHKOL_MEMORY_ABI_V2=ON`, with verified
  `-DESHKOL_MEMORY_ABI_V2=OFF` rollback), startup-verified layout descriptors,
  `VmObjectHeader` subtype reconciliation, fail-closed cross-ABI `.eskb`
  rejection, and dual-ABI WebAssembly JS geometry.
- **Packaged Embedding SDK (`Eshkol::ffi` & `Eshkol::eshkol`):** Installed
  headers, `EshkolConfig.cmake` + `EshkolFfiLink.cmake`, static archive closure,
  and isolated `cmake --install` → `find_package(Eshkol REQUIRED)` consumer
  verification (`cold_embedding_sdk_install_test`).
- **Executable MIR & zero-LLVM ISO C11 AOT (`ADR-0067`):** `-DESHKOL_ENABLE_LLVM=OFF`
  portable builds (`eshkol-portable --compile-c11`, `--mir-run`) and
  `eshkol-run --emit-mir` / `--emit-c11` with O(1)-stack tail-call trampolines,
  compile-time reverse-mode AD, 8-operator vector calculus, and ESKB VM parity.
- **`Eshkol-Core` HIR (`ADR-0066`) & Introspective CLI Docs:** Polarized
  quantitative sequent HIR (`--hir-verify`, `--hir-lower-ll`, `--hir-lower-eskb`),
  zero-copy Fortran/C11 `eshkol_tensor_view_t`, `.eski` interfaces, and offline
  self-documenting CLI/REPL queries (`--describe`, `--doc`, `--doc-search`,
  `--spec`, `--doc-pack-hash`, `--json`).
- **Eshkol MCP Server `v3.1.0` (`tools/mcp/`):** Zero-dependency stdio MCP
  server with 34 tools, 8 live resources, and 6 workflow prompts uniting
  compiler evaluation, VM parity, AD gradcheck, certificate verification,
  ratchet/EMI/QD gates, and Eshkol↔ICC↔Tsotchke-chan coordination (see
  [docs/guide/ESHKOL_MCP.md](docs/guide/ESHKOL_MCP.md)).

### v1.4.0-connection Release (Shipped December 16, 2026)

**Connect Eshkol to the outside world under the same linear resource discipline that made `Qubit` safe, while extending the mathematics, autodiff, and browser runtime foundations.**

- **Linear systems & networking (`core.net`, `core.io.event_loop`, `core.http`, `core.ws`)**: TCP and UDP sockets, Unix domain sockets, OpenSSL TLS on Linux and macOS, and HTTP or WebSocket clients and servers on the shipped event loop, with linear resource handles enforced statically and closed deterministically at region boundaries.
- **Agent runtime & persistence**:
  Streaming SSE client/server, structured subprocess execution with ownership
  cleanup, and durable write-ahead-logged (WAL) agent memory.
- **Exact-rational tensors & recursive AD**: Exact-rational tensor dtype (`'exact`, ADR-0058) on native JIT/AOT and the bytecode VM, plus arbitrary-depth nested differentiation over recursive Taylor-level carriers (ADR-0027, ADR-0057) and ring/polynomial/matrix carriers.
- **Browser WebGPU dispatch**:
  Browser VM tensor operations dispatch through the shared GPU seam via WebGPU
  (ADR-0029), alongside exact browser numerics.
- **Full Mathematics Programme & formal verification**: Grothendieck three-era libraries (finite sites, `core.sheaf`, Cech/derived cohomology, `core.topos` Kripke-Joyal forcing, schemes, derived categories, six-functor formalism, `core.cat.*` Kan extensions), Beyond Frontiers (Hodge theory, Lie and algebraic groups, integrable systems, representation theory, K-theory), Probability Sheaves (`arXiv:2611.30692`), signed-curvature stereographic geometry (`core.geom`, ADR-0018), Stochastic Binary Lambda Calculus (`core.sblc`, ADR-0017) with differentiable search proposals (`core.sblc.relax`, ADR-0017 item 5: an exact finite-logit oracle on enumerated domains, Rao-Blackwellized REINFORCE with exact rational inner coins and variance-reduction confidence diagnostics, and strict-projected Gumbel-Softmax/Concrete grammar proposals (every relaxed candidate is projected to a strict closed program and re-verified exactly)), content-addressed certified transcripts (`core.transcript`), independent Lean proof replay (ADR-0061, ADR-0063) checked with pinned Lean 4.35.0 across standalone proof suites (`verification/`), and 90 tracked examples (50 mathematics).
- **Accelerator & distributed foundations (W6)**:
  PJRT CPU plugin execution path and socket-backed collective communication
  primitives laying the foundation for v1.4.5-accelerate.
- **Language surface**:
  **1,840** canonical constructs across overlapping surface views (**1,144**
  builtins (**1,097** VM-table builtins), 122 special forms, 114 internal AST
  ops, 880 prelude records; several symbols appear in more than one view) at
  100% execution-backed coverage (0 deficit), and a **1,007-row** VM parity
  manifest (1,007 `vm-supported`, 0 `native-only-justified`, 0 `gap`).

### v1.3.6-evolve Release

**Hand the compiler a published mathematical claim (a counterexample to the Jacobian conjecture, a rank-23 recipe for multiplying 3×3 matrices over F₂, a 512-point cap in eight-dimensional affine space over F₃) and it checks the claim in its own exact arithmetic.** This is not a plotting demo and not a floating-point approximation: the witness is reconstructed as integers, rationals and bit masks, every required identity is evaluated (with negative controls, where a program carries them, showing the check is not vacuous), and the program prints one `PASS:`/`FAIL:` line per check and a closing `RESULT:` verdict. Every program is now documented with what it computes, the arithmetic it uses, the checks it prints and the limits of what it establishes. **46.**

- **AI-discovered witnesses, verified rather than rediscovered.**
  `examples/mathematics_jacobian_counterexample.esk` recovers the three rational
  preimages of `(-1/4, 0, 0)`, the discriminant's fibre counts, a Jacobian
  determinant of `-2` by reverse-mode AD at double and exact-rational points,
  and the exact determinant identity on a `9 × 8 × 3` grid that exceeds the
  polynomial's degree bound in every variable — **12** checks. The AlphaTensor
  rank-23 and rank-47 factorisations over F₂ are contracted on every pair of
  matrix units (**81** and **256** pairs, a complete check because the map is
  bilinear), and the FunSearch cap in AG(8,3) passes **130,816** exact pair
  checks. See [AI-driven mathematics examples](docs/AI_MATHEMATICS_EXAMPLES.md).
- **Exact algebraic topology and geometry, computed rather than quoted.** Finite
  group cohomology rings with cup products and Bocksteins, Dijkgraaf–Witten,
  Yetter and cyclotomic Turaev–Viro state sums, Reidemeister torsion and linking
  data of lens complexes, sheaf cohomology, sheafification and nonabelian descent
  on finite sites, Kan complexes and homotopy colimits, and algebraic cycles and
  Hodge classes on Fermat hypersurfaces. Each verdict is exact for the finite
  model the program builds; none is presented as a general theorem.
- **The leading structure of a Navier–Stokes construction, mechanised.** Twelve programs work through an external reference construction for the three-dimensional equations. The residual operator is assembled from AD partials, similarity coordinates are differentiated through their own implicit definition, scale exponents are solved as an exact rational linear system, and the viscosity-rescaling identity holds as an exact rational equality at ν = 1/4, 1, 9/16, 25/9 and 4. Negative controls omit one rescaling factor. These programs compute leading structure but do not reproduce the source's full argument. See [Navier–Stokes examples](docs/NAVIER_STOKES_EXAMPLES.md).
- **The catalogue is the source.** `docs/examples/catalogue.json` describes all 67 example programs (algorithm, arithmetic, executable checks, prerequisites and limits) and generates [EXAMPLES.md](docs/EXAMPLES.md) and the per-program pages of [MATHEMATICS_EXAMPLES.md](docs/MATHEMATICS_EXAMPLES.md). The 41 programs registered with CTest (29 exact-verdict and 12 Navier–Stokes) each run under native JIT and native AOT.
- **Mixed exact and inexact interval arithmetic keeps containment.** Exact
  rational endpoints are rounded outward until exact comparisons certify the
  bounds, and an indeterminate non-finite endpoint fails closed.
- **The browser speaks the exact tower.** The LLVM/WebAssembly host keeps a finite double's exact integer or rational value in a checked shared arena. Arithmetic, comparison, rounding, roots and `number->string` work on that exact value, with signed zero and non-finite forms printing readably. Unsupported complex and exact Taylor paths refuse explicitly.
- **Bytes are bytes.** SHA-256 and HMAC hash every byte of a UTF-8 input and
  key, and a closed output-string port returns its buffer and registry slot so
  a new port never inherits an old snapshot.
- **Hardware is loaded when it is used.** The CUDA build loads cuBLAS when GPU GEMM first requires it, after validating its ABI and typed API, and retains CPU matrix multiplication if admission fails. CPU-only native, JIT and VM paths never pay its memory footprint.
- **Allocation failure is a checked outcome.** Generated cons, vector and closure construction, and selected collection, parallel and FFT paths, test their allocations. A failed capture environment or handler frame refuses to publish an incomplete object.
- **A native `main` has a checked signature.** An unsupported parameter list is
  a diagnostic rather than an LLVM verifier failure, and a nullary file-JIT
  entry keeps its own identity across internal renaming.
- **Flat RSS, for the confirmed loop shapes.** AOT per-iteration memory is bounded for named-let exit, a discarded numeric tensor, and a direct literal `tensor-dot`. The original million-iteration report is kept as a permanent guard fixture. This does not claim flat RSS for every loop on every platform.
- **One REPL input path.** Pipes and `--machine` mode are prompt-free whether or not readline is present, while interactive sessions keep their prompts. Release builds require a native image I/O backend.
- **Publication is bound to its measurements.** The release gate validates the
  full configured <!-- release-record:ctest -->CTest **1,936/1,936**<!-- /release-record -->
  and <!-- release-record:vm-parity -->VM parity differential **520/520**<!-- /release-record -->
  against the exact source, workflow run and build cohort; coverage and
  measurement run as separate bounded steps. Hosted ESKM v2 model I/O remains
  explicitly experimental behind build- and run-time opt-in; ESKM v1 stays the
  validated default.

See [RELEASE_NOTES.md](RELEASE_NOTES.md) for the gate matrix and what this
release does not claim, and [CHANGELOG.md](CHANGELOG.md) for the per-change
record.

### v1.3.5-evolve Release

**Feed the compiler a source file sixteen thousand parentheses deep, on a thread with an eight-megabyte stack, and it compiles it.** Recursive descent was replaced by an explicit continuation stack (a child parse suspends into a heap-allocated coroutine frame and resumes through a linked list), so native stack consumption is independent of grammar nesting, and the type checker's `synthesize` and the code generator's `codegenAST -> codegenOperation -> codegenCall -> codegenArithmetic` chain run on the same driver. Two gates hold the line on Linux x64 and macOS ARM64, one at an 8 MiB pthread stack under an 8 MiB process limit, the other through JIT and AOT. **16,000.**

- **Dense tensor autodifferentiation executes end to end.** `matmul`, `tensor-sum` and `tensor-mean` each record exactly one dense AD node, the reverse pass discriminates on `tensor_value` *or* `tensor_gradient`, and a registry row bridges scalarized operands by identity scatter (which is why the scalar and dense lowerings agree byte-for-byte rather than closely). Dense elementwise arithmetic shares the shape-aware dispatcher and accumulates repeated indices for broadcast operands (ledger SW-48).
- **`tensor-apply` calls the callable, not the name.** Both operands are
  evaluated once and the resolved callable runs on each scalar in row-major
  order, through the same `codegenClosureCall` an ordinary lambda application
  uses natively and the single `vm_enter_call` entry on the VM. Reverse-mode
  node pointers and complete forward jets survive the call, so gradients,
  differentiable captures and Hessians work through user procedure forms.
  Gated across four engines — LLVM JIT at O0, LLVM AOT at O2, VM source
  execution and emitted ESKB — each reporting all **31** ordered assertions.
- **The bytecode VM reclaims memory.** `(with-region ...)` now returns bytes on
  the VM: swept by iteration count on Apple Silicon, peak RSS is **33 MB at
  1,000 iterations, 34 MB at 4,000, and 34 MB at 16,000** against **304 MB**
  for the identical program on the identical binary with the evacuator
  disabled. The VM marks from its root set and sweeps at arena-block
  granularity, because a VM value addresses the heap by a small integer index;
  every uncertain case pins the region and degrades toward a leak, never toward
  a dangling index.
- **Continuations are multi-shot on all three engines.** A captured
  continuation can be invoked any number of times, from any dynamic extent,
  including after the capturing procedure has returned — generators,
  coroutines and `amb`-style backtracking run on first attempt. Native gives a
  capture that may outlive its frame a durable copy of the live C stack
  restored to the same addresses; the VM excludes top-level bindings from the
  control snapshot, so `set!` and `define` effects survive re-entry.
  `dynamic-wind` reroots on both engines per R7RS 6.10.
- **Certified enclosures.** Outward-rounded interval arithmetic and
  Makino-Berz Taylor models whose remainders are derived from a proven bound
  rather than sampled, behind an explicit `rigorous?` flag with the validated
  modules' defaults unchanged. `fl-next-up` and `fl-next-down` carry
  `nextafter` into the native backend and the VM, and are what the outward
  rounding is built on.
- **The exact tower closes.** `(sqrt 4/9)` answers `2/3` and it is `exact?`;
  `(expt 2/3 -3)` is `27/8` with the reciprocal taken exactly; a flat numeric
  vector literal keeps an exact rational or bignum element as the value it is;
  and `core.exact_linalg` adds exact rational linear algebra and torus
  averaging — multiply, transpose, fraction-free determinant, solve, inverse,
  rank, nullspace — over the scalar exact tower.
- **Every callable builtin is a first-class value on both engines**, across 586
  more names audited mechanically against the full builtin surface manifest,
  and a variadic builtin used as a value answers what the name answers in
  operator position.
- **Model I/O: ESKM v1 is the validated default.** Public tensor and model saves go through validated readers and writers on both engines. Publication writes a complete temporary checkpoint in the destination directory and commits it by same-directory rename. This is an atomic-replacement contract, not a power-loss durability guarantee.
- **Assurance gates measured against deliberate mutations.** The compiler-assurance runner executes the production closed-enum gate **twelve** times in an isolated source projection (four repeats each at zero, one and two removed dispatcher case labels) and requires every baseline to pass, every treatment to be rejected, and finding counts to rise with dose. A public-API linkage gate generates a volatile function-pointer relocation per exported prototype and requires the result to compile, link and execute. It covers **104** prototypes.
- **A machine-consumable REPL protocol.** The `eshkol-repl --machine` tool retains its `EREPL READY` / `EREPL DONE` / `EREPL FAIL` framing and now also speaks EREPL v1. It processes JSON requests on stdin and answers with `EREPL/1 {...}` lines on stderr. Each failure carries a structured `error.kind` from a small closed set. The `tools/erepl_client.py` module is a stdlib-only reference driver wired into CTest.
- **The same binary64 arithmetic on every engine.** Floating-point contraction is off in every translation unit and in the WebAssembly differential's Emscripten invocation, so both engines evaluate binary64 exactly as written. A kernel that wants a fused, singly-rounded product asks for it with an explicit `fma()`.
- **Compiles against LLVM 18 through 24**, with the intrinsic-signature check,
  block terminator queries and the loop-vectorize hint routed through the
  compatibility layer.
- **Engine-parity floors are measured ratchets.** The differential covers
  **321 of 1,139 constructs (28.18%)** and **155 of 473 high-risk constructs
  (32.77%)**, with five dispositioned divergences and no new one; the
  high-risk surface the corpus does not yet reach is filed as a v1.4
  corpus-growth item. [`docs/VM_PARITY.md`](docs/VM_PARITY.md) carries both
  measurements and that inventory.
- **Mathematics that verifies published finite witnesses in pure Eshkol**: The 2026 Jacobian-conjecture counterexample and its fibre geometry (11 checks), AlphaTensor rank-23 and rank-47 matrix-multiplication factorisations over F2 (256 basis pairs), the FunSearch 512-cap in AG(8,3) (130,816 exact pair checks), and exact-mathematics programs spanning finite group cohomology, Dijkgraaf-Witten and Yetter invariants, sheaf cohomology on finite spaces, homotopy colimits, and Hodge classes on Fermat hypersurfaces each provide a closed-form or exactly-computed verdict, negative controls, and independent cross-checks.

See [RELEASE_NOTES.md](RELEASE_NOTES.md) for the full gate matrix, the
migration contracts, and what this release explicitly does not claim.

### v1.3.4-evolve Release

- **Consumer-hardening correctness wave**: An emitted compile-time error now prevents artefact emission and execution, so a diagnosed program fails the build instead of producing a wrong answer. Exactness is decided from an operand's runtime tag rather than a result's value shape, on the native flonum integer-division family and across the bytecode VM's numeric surface. Automatic differentiation answers exactly at exact (rational/bignum) points, survives per-iteration nursery reclamation, and no longer returns zeros above gradient arity 16. `define-library`/`import` resolve same-unit libraries on all three back ends, and `--shared-lib` links a real, C-ABI-correct shared library.
- **New capability**: a portable event loop (kqueue / epoll / IOCP, fail-closed
  on WASM), a fixed-point and `i128` exact-accumulation engine with
  order-independent bit-exact reductions, the qLLM bridge implementation, and
  embedding / Fréchet-mean backward passes.
- **Portable 16-file release payload**: The release consists of 15 platform archives plus `SHA256SUMS.txt`. Linux x64/ARM64 ship Lite, XLA, and CUDA. macOS x64/ARM64 ship Lite and XLA. Windows x64 ships Lite, XLA, and CUDA. Windows ARM64 ships Lite and XLA. Windows ARM64 CUDA is not advertised because NVIDIA does not provide the required supported toolkit.
- **Clean-host package execution**: relocated core/agent JITs, persistent AOT
  cache links, image-codec dependencies, generic ARM64 stdlib code,
  architecture-matched compiler-rt, and CUDA consumer paths are verified by
  the release workflow rather than inferred from builder-local success.
- **Execution-backed evidence**: The aggregate suite 46/46 suites, the SICP full-book gate 88/88 probes across all five chapters under both `-r` and AOT, and the reference-Scheme differential oracle 34/34 AGREE against chibi-scheme 0.12.0. The language-surface gate enforces a monotonic floor of declared constructs at 100% execution-backed coverage. A construct earns its row by dispatching or executing in a passing run, and lexical name-presence is a diagnostic only, earning no release credit. CTest results are completion-oracle evidence in their own right, so a red suite turns the release gate red. Both the CTest count and the construct floor have grown since that cut. This release's graded figures are in [Technical Specifications](#technical-specifications) below.
- **Explicit VM scope**: This is not a claim of complete backend parity. On this release cut the ratchet classifies 961 rows (604 VM-supported entries, 46 justified native-only entries, and 311 explicit gaps) in [`tests/vm_parity/PARITY.tsv`](tests/vm_parity/PARITY.tsv). See [VM Parity](docs/VM_PARITY.md) for the enforced contract.

See [RELEASE_NOTES.md](RELEASE_NOTES.md) for the gate matrix and
[ANNOUNCEMENT.md](ANNOUNCEMENT.md) for the release narrative.

### v1.3.0-evolve Features

**Evolve.** An arbitrary-order automatic-differentiation system (Taylor
towers, phases P0-P12), full R7RS conformance on the portable differential
corpus, closure/TCO/memory robustness hardening, and a permanent
multi-pillar adversarial-testing infrastructure.

- **Arbitrary-order AD (Taylor towers)**: `(taylor f x k)` / `(derivative-n f x k)` compute every derivative up to any order `k` in one pass, exactly (bignum/rational coefficients) when the arithmetic supports it, with no-heap compile-time-`k` monomorphization, arbitrary-order mixed partials (`mixed-partial`, `gradient-n`) via a Griewank-Utke-Walther layer, reverse-over-Taylor and checkpointed high-order reverse-mode, tensor-valued towers through `matmul`/`conv2d`, validated Taylor models with interval-remainder bounds (`taylor-model`), sparse high-order tensors (`sparse-hessian`), differentiable control flow, and tower-based numerics (`taylor-ode-solve`, `taylor-root`). See the [Automatic Differentiation guide](docs/guide/AUTOMATIC_DIFFERENTIATION.md).
- **Full R7RS conformance**: The reference-Scheme differential oracle now agrees with chibi-scheme 34/34 (100%) on the portable corpus. `apply` with leading arguments, multi-vector `vector-map`, quasiquoted vector literals, `cond`/`case` `=>` clauses, allocating `vector-copy` (including on `#(...)` literals), the `error-object?`/`error-object-message`/ `error-object-irritants` family, R7RS `write` escaping, nested ellipsis in `syntax-rules`, and 2-argument `substring` all match the reference behaviour.
- **Full SICP support**: The 88-probe full-book gate (`tests/sicp/`, `scripts/run_sicp_smoke.sh`) covers chapters 1-5. This includes the metacircular, analyzing, lazy, and `amb` nondeterministic evaluators, the query system, and the register-machine simulators. It passes under both `-r` (JIT) and AOT.
- **Robustness**: Mutual tail calls are proper O(1)-stack R7RS tail calls on AArch64. Named-let TCO covers every tail position including through `guard`. The closure-capture ceiling is raised 16 → 64. A class of unbounded RSS growth in long-running loops is eliminated on the native engine by automatic per-iteration arena reclamation. A shutdown-teardown race and a deep-recursion `SIGILL`-with-no-diagnostic failure mode are both resolved. `eshkol-run -r`/AOT caching now invalidates correctly on transitive `(load ...)`/`(require ...)` dependency changes.
- **Build**: `--emit-depfile` plus a canonical `cmake/EshkolCompile.cmake` for
  embedding the Eshkol compiler in a consumer's CMake build.
- **VM/Web**: every example on [eshkol.ai](https://eshkol.ai) runs (browser
  VM builtin table reconciled with the native compiler; WASM JS glue checked
  in CI against every symbol the backend can emit).
- **Adversarial testing infrastructure** (new, permanent): a multi-path differential harness + fuzzer, a feature-pair edge matrix, an AD finite-difference oracle, a stress harness with RSS/time budgets, a VM parity ratchet, six depth-parametric sweep families, and external oracles (reference-Scheme differential, sanitizer fuzzing, metamorphic-law checking), all wired into the ICC readiness oracle. See [`docs/TESTING.md`](docs/TESTING.md).

Some deep-edge findings surfaced by the new harnesses remain open and are
tracked in [docs/KNOWN_ISSUES.md](docs/KNOWN_ISSUES.md) and the changelog's
Known Issues section (e.g. order-≤2 vector gradient-of-gradient,
`hessian`/`laplacian` on tensor points, deep non-tail recursion in stdlib
`sort`/`filter`). See [CHANGELOG.md](CHANGELOG.md).

### Modern Language Features

- **String interpolation** via `~{expr}` inside strings, with `~~{` for a literal opener
- **Named keyword arguments** in function and lambda formals, e.g.
  `(define (scale x #:factor factor) (* x factor))`
- **Pattern matching** with algebraic data type support
- **Module system** with dependency resolution, package manager (`eshkol-pkg`),
  and R7RS `(import ...)` / `(define-library ...)` forms. R7RS import-set
  modifiers (`only`, `except`, `rename`, and explicit prefixes) lower through
  the existing module loader and alias machinery.
- **Exception handling** via `guard`/`raise` with typed exception hierarchies
- **Multiple return values** with destructuring assignment
- **Hash tables** with generic key/value types and O(1) average access
- **Records** via `define-record-type` (R7RS)
- **Bytevectors** for binary data (R7RS 6.9)

---

## Ecosystem and Tooling

### Interactive Development

The **REPL** provides full compilation and execution via LLVM JIT:

```
$ eshkol-repl
  (banner)
  Version 1.4.0-connection | Type :help for commands | Type :examples for demos
  Press Ctrl+D or type (exit) to quit

eshkol> (define (f v) (let ((x (vref v 0))) (* x x x)))
eshkol> (gradient f (vector 2.0))
#(12)

eshkol> :type f
Type: (-> Value Value)

eshkol> :type (+ 1 2.0)
Type: Float64

eshkol> :ast (lambda (x) (* x x))
AST Structure:
AST Node [OP]:
  Operation: LAMBDA_OP
    (No detailed printer for this operation)

eshkol> :load my-program.esk
Loaded 15 expressions from my-program.esk
```

`:type` prints the type the HoTT type checker infers for the form, with the session's own definitions in scope. A form the checker leaves gradual is `Value`, and one it cannot type at all (a builtin named as a value, an unbound name) is described by its syntactic kind. Planned: element- and shape-precise types through `gradient` (`Vector<Float64, 1>` for `(gradient f (vector 2.0))`), and `:ast` printing the form back as an S-expression (`(λ (x) (* x x))`). Piped input and `eshkol-repl --machine` are prompt-free, so the same session can be scripted.

### Standard Library

**Comprehensive libraries** implemented in pure Eshkol:

- `core.functional.*`: composition, currying, combinators
- `core.list.*`: higher-order functions, transformations, queries
- `core.data.*`: JSON, CSV, Base64 parsing and serialisation
- `core.strings.*`: 30+ string manipulation utilities
- `math.*`: special functions (Bessel, Gamma, Beta), constants, ODE solvers
- `signal.*`: FFT/IFFT, window functions, FIR/IIR filters, Butterworth design
- `ml.*`: optimisation algorithms (Adam, L-BFGS), activations, normalisation
- `random.*`: PRNG, distributions, quantum-inspired RNG
- `web.*`: WASM/DOM browser API (97 `web-*` bindings), HTTP
- `tensor.*`: shape manipulation, stacking utilities

### Build System Integration

```bash
# Compile to native executable
eshkol-run program.esk -o program

# Compile to object file for linking
eshkol-run library.esk -c -o library.o

# Link with external libraries
eshkol-run main.esk -l linear-algebra -l graphics -o app

# Generate LLVM IR for analysis
eshkol-run --dump-ir program.esk  # Produces program.ll
```

---

## Research Context and Comparisons

### Positioning in the Language Landscape

Eshkol occupies a unique position combining the **mathematical rigor of Julia**, the **functional elegance of Racket**, the **memory safety of Rust**, and the **AD capabilities of JAX**, while maintaining **true Lisp homoiconicity**.

| Feature | Eshkol | Julia | JAX | Racket | Rust |
|---------|--------|-------|-----|--------|------|
| Native AD | Yes (3 modes) | No | Yes (reverse) | No | No |
| Memory Safety | Yes (arena+linear) | No | No | Yes (GC) | Yes (ownership) |
| Homoiconicity | Yes (native) | Partial | No | Yes | No |
| Native Compilation | Yes (LLVM) | Yes | Yes (XLA) | No | Yes |
| Deterministic Perf | Yes (no GC) | No | No | No | Yes |
| Dependent Types | Yes (HoTT) | No | No | No | No |

### Research Contributions

1. **OALR Memory Model**: First practical implementation of ownership-aware lexical regions in a functional language
2. **Native AD Integration**: Language-level integration of three AD modes with nested computation support
3. **HoTT Gradual Typing**: Practical application of Homotopy Type Theory principles to gradual type checking
4. **Homoiconic Compilation**: Preservation of code-as-data semantics through native compilation

---

## Documentation

### Tutorials
- **[First 5 Minutes](docs/tutorials/00_FIRST_5_MINUTES.md)**: Install, hello world, 5 wow moments
- **[Why Eshkol?](docs/tutorials/WHY_ESHKOL.md)**: Side-by-side comparison vs Python and JavaScript
- **[Cookbook](docs/tutorials/COOKBOOK.md)**: 30 copy-paste recipes for common tasks
- **[All 27 Tutorials](docs/tutorials/README.md)**: Feature guides + complete project tutorials (neural networks, expert systems, self-improving programs)

### For Users
- **[Automatic Differentiation](docs/guide/AUTOMATIC_DIFFERENTIATION.md)**: Arbitrary-order Taylor-tower AD guide, new in v1.3.0-evolve
- **[Language Guide](docs/ESHKOL_LANGUAGE_GUIDE.md)**: Tutorial-style introduction to the language
- **[Language Reference](docs/reference/language/INDEX.md)**: Complete, example-verified function and syntax reference
- **[Complete Language Specification](docs/COMPLETE_LANGUAGE_SPECIFICATION.md)**: Full technical specification
- **[Quick Reference](docs/ESHKOL_QUICK_REFERENCE.md)**: One-page cheat sheet
- **[Quickstart](docs/QUICKSTART.md)**: Hands-on introduction with examples
- **[API Reference](docs/API_REFERENCE.md)**: Comprehensive function documentation
- **[Automatic Differentiation Guide](docs/guide/AUTOMATIC_DIFFERENTIATION.md)**: The full v1.3 AD surface — arbitrary order, exact, validated, tensor, sparse, checkpointed — example-driven

### For Researchers
- **[Mathematics Examples](docs/MATHEMATICS_EXAMPLES.md)**: The 50 mathematics programs — what each computes, its arithmetic, its checks, and the scope of its verdict (exact, certified or numerical)
- **[AI-Driven Mathematics](docs/AI_MATHEMATICS_EXAMPLES.md)**: The Jacobian-conjecture counterexample, AlphaTensor factorisations and the FunSearch cap set, verified in exact arithmetic
- **[Navier–Stokes Examples](docs/NAVIER_STOKES_EXAMPLES.md)**: Residuals, scaling laws and similarity profiles of a reference construction, computed by AD and exact linear algebra
- **[Automatic Differentiation](docs/breakdown/AUTODIFF.md)**: Mathematical foundations and implementation
- **[Type System](docs/breakdown/TYPE_SYSTEM.md)**: HoTT theory and practical realisation
- **[Memory Architecture](docs/breakdown/MEMORY_MANAGEMENT.md)**: Arena allocation and OALR semantics
- **[Compiler Design](docs/breakdown/COMPILER_ARCHITECTURE.md)**: LLVM backend and optimisation strategies

### For Developers
- **[Contributing Guide](CONTRIBUTING.md)**: Architecture overview and development workflow
- **[Test Coverage](docs/TEST_COVERAGE.md)**: Comprehensive test documentation
- **[Overview](docs/breakdown/OVERVIEW.md)**: Start Here
- **[Platform Program](docs/platform/README.md)**: Freestanding / kernel / embedded architecture plan aligned to the roadmap
---

## Future Directions

[ROADMAP.md](ROADMAP.md) is the canonical release plan; the lines below are
its headline view.

### v1.1-accelerate (Q1 2026) — COMPLETE
- XLA backend, SIMD vectorisation, GPU acceleration (Metal/CUDA)
- Parallel primitives, arbitrary-precision arithmetic, consciousness engine
- Full R7RS extensions (call/cc, dynamic-wind, bytevectors)

### v1.2-scale (May 2026) — COMPLETE
- Model serialisation, stable C FFI with Python/NumPy bindings, image I/O
- Per-thread arenas, actionable error messages, WASM library mode

### v1.3-evolve (July–October 2026) — SHIPPED (v1.3.0 through v1.3.6)
- Arbitrary-order exact AD, full R7RS conformance, flat memory for resident
  loops, a parser with no recursion budget, multi-shot continuations, certified
  enclosures and the exact tower (v1.3.0 → v1.3.5)
- v1.3.6 (shipped 2026-10-19): the documented mathematics examples, exact
  browser numerics, and measurement-bound publication

### v1.4.0-connection (Shipped 2026-12-16)
- TCP/UDP sockets, OpenSSL TLS (Linux & macOS), Unix domain sockets, and
  HTTP/WebSocket on the shipped event loop, with linear resource types for
  every handle; agent runtime SSE, subprocess, and WAL persistence
- WebGPU dispatch for the WASM target; exact-rational tensors (`'exact`);
  the nested-differentiation recursive Taylor carrier and ring carriers;
  `core.sheaf`, `core.topos`, `core.cat.*`, `core.geom`, `core.sblc` with
  differentiable `core.sblc.relax` proposals, and `core.transcript`; PJRT CPU
  spike and socket collectives

### v1.4.1-connection (2026-12-23) — PREPARED FOR PUBLICATION
- OALR ABI v2 default (`ADR-0012` Stages 0–6), packaged Embedding SDK
  (`Eshkol::ffi`), 300k-hop VM portable tail transfer, `Eshkol-Core` HIR
  (`ADR-0066`), Executable MIR & zero-LLVM ISO C11 AOT (`ADR-0067`), and
  introspective offline CLI/REPL documentation

### v1.4.2–v1.4.5 (Planned)
- Language/runtime hardening, non-finite sites and constructive algebra
  extensions, and accelerator execution through PJRT/StableHLO
  (`v1.4.5-accelerate`, which publishes before `v1.5.0`)

### v1.5.0-intelligence (Planned)
- Open mathematical type system (`Eshkol-Core` HIR type classes, instances,
  parent-indexed ring carriers, effects, and `define-ring-carrier`)
- Neuro-symbolic logic system (`core.dbsp` GA, symbol embeddings, soft
  unification, differentiable logic programs, attention over the knowledge base)

### v2.0-starlight (Research)
- Quantum circuit compilation and hybrid algorithms
- Full dependent type enforcement, native constructive proof kernel, and
  synthetic differential geometry / cohesive modal types
- Unified `differentiate` primitive over the closed world

---

## Community and Contributions

### Contributing

Eshkol welcomes contributions from researchers and practitioners. The codebase is architected for extensibility:

- **Modular codegen**: Add new backends by implementing CodegenModule interface
- **Type system**: Extend HoTT types through TypeFamily registration
- **Standard library**: Pure Eshkol implementations in `lib/core/`
- **Testing**: v1.4.1-connection qualification requires the aggregate suites, <!-- release-record:ctest -->CTest **1,936/1,936**<!-- /release-record -->, executable language coverage and <!-- release-record:vm-parity -->VM parity differential **520/520**<!-- /release-record --> at the final release SHA. [docs/TEST_COVERAGE.md](docs/TEST_COVERAGE.md) distinguishes measurement preparation, final-source qualification and historical evidence.

See **[CONTRIBUTING.md](CONTRIBUTING.md)** for development setup and coding standards.

### Documentation Map

| Document | Purpose |
|---|---|
| **[QUICKSTART](docs/QUICKSTART.md)** | 15-minute getting-started guide |
| **[Tutorials](docs/tutorials/README.md)** | 27 step-by-step tutorials |
| **[API Reference](docs/API_REFERENCE.md)** | Comprehensive function documentation over the 1,144-builtin canonical surface |
| **[Language Guide](docs/ESHKOL_LANGUAGE_GUIDE.md)** | Conceptual user guide |
| **[Quick Reference](docs/ESHKOL_QUICK_REFERENCE.md)** | One-page cheat sheet |
| **[Automatic Differentiation Guide](docs/guide/AUTOMATIC_DIFFERENTIATION.md)** | Arbitrary-order Taylor-tower AD walkthrough |
| **[Complete Language Specification](docs/COMPLETE_LANGUAGE_SPECIFICATION.md)** | Full technical specification |
| **[Examples](docs/EXAMPLES.md)** | All tracked example programs, generated from `docs/examples/catalogue.json` |
| **[Mathematics Examples](docs/MATHEMATICS_EXAMPLES.md)** | The 50 mathematics programs and the scope of each result |
| **[Standard Library API](docs/STDLIB_V1_2_API.md)** | Stdlib module surfaces, including infrastructure modules (Appendix B) |
| **[Architecture deep-dives](docs/breakdown/README.md)** | Per-subsystem technical breakdowns (36 subsystem docs plus the index) |
| **[FAQ](docs/FAQ.md)** | Installation, troubleshooting, common questions |
| **[Test Coverage](docs/TEST_COVERAGE.md)** | What the release qualification gate verifies |
| **[Known Issues](docs/KNOWN_ISSUES.md)** | Current limitations and tracked open items |
| **[Upgrading Guide](docs/UPGRADING.md)** | Version-by-version migration guide through v1.4.1-connection |
| **[Eshkol MCP Guide](docs/guide/ESHKOL_MCP.md)** | Zero-dependency MCP v3.1.0 server (34 tools, 8 resources, 6 prompts) and protocol |
| **[Testing & Adversarial Harnesses](docs/TESTING.md)** | SICP gate + the five adversarial harnesses and how to run them |
| **[VM Parity](docs/VM_PARITY.md)** | Bytecode-VM vs native-codegen parity ratchet |
| **[ROADMAP](ROADMAP.md)** | Canonical release plan |
| **[Release Notes](RELEASE_NOTES.md)** | Per-release changelog |
| **[SDNC Paper Artefact](docs/SDNC.md)** | Self-Differentiating Neural Computer |

### Research Applications

Eshkol is designed for:
- **Integrated AI systems programming**: Platform native self-improving, long-running agents and robotics
- **Machine learning research**: Native AD, deterministic performance, mathematical correctness
- **Numerical analysis**: High-precision computing, algorithm development, performance optimisation
- **Programming language research**: Type theory, memory management, compilation techniques
- **Computer graphics**: Differentiable rendering, optimisation-based animation

### License and Citation

Eshkol is released under the **MIT License**. For academic use, please cite:

```bibtex
@software{eshkol2026,
  title = {Eshkol: A Programming Language for Mathematical Computing},
  author = {tsotchke},
  version = {1.4.1-connection},
  year = {2026},
  url = {https://github.com/tsotchke/eshkol},
  note = {Scheme-based language with native automatic differentiation}
}
```

---

## Technical Specifications

- **Language**: C17 runtime, C++20 compiler implementation
- **Backend**: LLVM with native code generation and JIT support. The source compiles against LLVM 18 through 24; a build pins one major version (21 by default) and aborts on a mismatch
- **Memory**: Arena-based allocation with deterministic cleanup
- **Types**: HoTT-based gradual typing with dependent type support
- **AD**: Forward/reverse/symbolic modes with nested computation
- **Testing**: v1.4.1-connection publication verifies the aggregate suites, <!-- release-record:ctest -->CTest **1,936/1,936**<!-- /release-record -->, execution-backed coverage of 1,840 constructs at the tagged source (0 deficit) and <!-- release-record:vm-parity -->VM parity differential **520/520**<!-- /release-record --> over a 1,007-row manifest (1,007 `vm-supported`, 0 `native-only-justified`, 0 `gap`), regenerated by the Release workflow at the tagged commit. [docs/TEST_COVERAGE.md](docs/TEST_COVERAGE.md) distinguishes required final-source qualification from historical measurements.
- **Platform**: macOS x64/ARM64, Linux x64/ARM64, and Windows x64/ARM64. CUDA 12.4 packages target Linux x64/ARM64 and Windows x64; Windows ARM64 CUDA is not advertised.

---

**Eshkol** is a blend of functional programming elegance, mathematical rigour, and systems programming performance. It is built for researchers, engineers, and practitioners who need expressive power and computational efficiency in their mathematical computing workflows.

*Where Lisp meets differential geometry, and performance meets mathematical correctness.*

*Engineered for researchers and engineers building machine learning systems, numerical simulations, and differentiable algorithms where mathematical correctness and performance are non-negotiable.*
