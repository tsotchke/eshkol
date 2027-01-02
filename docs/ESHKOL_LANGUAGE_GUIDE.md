# Eshkol: A Scientific Computing Language with First-Class Automatic Differentiation

<p align="center">
<em>Scheme-like syntax meets LLVM performance with built-in calculus, GPU acceleration, and a consciousness engine</em>
</p>

---

## Executive Summary

**Eshkol** is a functional programming language built for scientific computing and machine learning. It pairs the elegance of Scheme with native code compiled through LLVM. Three things set it apart: **automatic differentiation as a first-class language primitive**, **GPU-accelerated tensor operations**, and an **active inference consciousness engine**.

### Key Differentiators

| Feature | Eshkol | Python/NumPy | Julia | Scheme |
|---------|--------|--------------|-------|--------|
| Native Compilation | LLVM | Interpreted | JIT | Varies |
| Built-in Autodiff | **First-class** | Library (JAX) | Library | None |
| Vector Calculus | **Built-in operators** | Library | Library | None |
| Garbage Collection | **None (Arena)** | Yes | Yes | Yes |
| Homoiconicity | **Yes** | No | No | Yes |
| REPL + JIT | **Yes** | Yes | Yes | Yes |
| GPU Acceleration | **Auto-dispatch** | Library (CuPy) | Library | None |
| Exact Arithmetic | **Full numeric tower** | No | Partial | Yes |
| Consciousness Engine | **Built-in** | No | No | No |
| Parallel Primitives | **Built-in** | Library | Built-in | None |
| Signal Processing | **Built-in** | Library (SciPy) | Library | None |
| Networking & TLS | **Built-in, linearly tracked** | Library | Library | None |
| Formal proofs of the libraries | **Machine-checked (Lean 4.12.0)** | No | No | No |
| WebAssembly | **Native compilation** | Pyodide | No | No |

---

## Table of Contents

1. [Getting Started](#getting-started)
2. [Language Overview](#language-overview)
3. [Core Features](#core-features)
4. [Automatic Differentiation](#automatic-differentiation)
5. [Tensor & Matrix Operations](#tensor--matrix-operations)
6. [Exact Arithmetic](#exact-arithmetic)
7. [Complex Numbers](#complex-numbers)
8. [Continuations & Exception Handling](#continuations--exception-handling)
9. [Parallel Primitives](#parallel-primitives)
10. [GPU Acceleration](#gpu-acceleration)
11. [Consciousness Engine](#consciousness-engine)
12. [Signal Processing](#signal-processing)
13. [Web Platform](#web-platform)
14. [Higher-Order Functions](#higher-order-functions)
15. [Memory Model](#memory-model)
16. [C Interoperability](#c-interoperability)
17. [Interactive REPL](#interactive-repl)
18. [Examples](#examples)
19. [Technical Architecture](#technical-architecture)
20. [Networking & Connections](#networking--connections)
21. [Mathematics Programme](#mathematics-programme)
22. [Why Eshkol?](#why-eshkol)

---

## Getting Started

### Installation

```bash
# Clone and build
git clone https://github.com/tsotchke/eshkol.git
cd eshkol
mkdir build && cd build
cmake .. && make -j8

# Run a program
./eshkol-run examples/fibonacci.esk

# Compile to binary
./eshkol-run program.esk -o program
./program

# Start interactive REPL
./eshkol-repl
```

### Optimization Levels (AOT and JIT)

Optimisation flags `-O0`, `-O1`, `-O2`, and `-O3` apply to both ahead-of-time compilation (`-o`) and in-memory JIT execution (`-r` / `-e`), running LLVM's `PassBuilder` optimisation pipeline directly in `ReplJITContext`:

```bash
# Ahead-of-time build at -O3
./eshkol-run -O3 program.esk -o program

# In-memory JIT execution at -O2 (with cached stdlib object & symbol manifest)
./eshkol-run -O2 -r program.esk
./eshkol-run -O2 -e '(+ 1 2)'
```

### Hello World

```scheme
;; hello.esk
(display "Hello, Eshkol!")
(newline)
```

### First Derivative

```scheme
;; Compute derivative of f(x) = x^2 at x = 3
(define f (lambda (x) (* x x)))
(display (derivative f 3.0))  ;; -> 6.0
```

---

## Language Overview

Eshkol uses **S-expression syntax** familiar to Lisp/Scheme programmers:

```scheme
;; Variables
(define x 42)
(define pi 3.14159)
(define name "Eshkol")

;; Functions
(define (square x) (* x x))
(define (add a b) (+ a b))

;; Lambda expressions
(define double (lambda (x) (* 2 x)))

;; Lists
(define nums (list 1 2 3 4 5))
(car nums)   ;; -> 1
(cdr nums)   ;; -> (2 3 4 5)

;; Conditionals
(if (> x 0) "positive" "non-positive")

(cond ((< x 0) "negative")
      ((= x 0) "zero")
      (else "positive"))

;; Let bindings
(let ((x 10) (y 20))
  (+ x y))  ;; -> 30

;; Iteration
(do ((i 0 (+ i 1)))
    ((= i 10) 'done)
  (display i))
```

---

## Core Features

### Data Types

| Type | Example | Description |
|------|---------|-------------|
| Integer | `42`, `-17` | 64-bit signed (exact) |
| Bignum | `99999999999999999999` | Arbitrary precision (exact) |
| Rational | `1/3`, `355/113` | Exact fractions |
| Float | `3.14`, `2.5e-10` | IEEE 754 double (inexact) |
| Complex | `3+4i` | Complex numbers |
| Boolean | `#t`, `#f` | True/False |
| Character | `#\a`, `#\newline` | Unicode |
| String | `"hello"` | UTF-8 |
| Symbol | `'foo`, `'\|weird sym\|` | Interned identifier. R7RS 7.1.1 vertical-line syntax (`\|...\|`) reads a symbol verbatim between bars — the one spelling that can contain whitespace, start with a digit, or reuse punctuation another token claims. `write` emits bars only when a name cannot be spelled bare; `display` never bars. |
| List | `(list 1 2 3)` | Linked cons cells |
| Vector | `(vector 1 2 3)` | Indexed array (heterogeneous) |
| Tensor | `#(1.0 2.0 3.0)` | N-dimensional array (homogeneous doubles) |
| Lambda | `(lambda (x) x)` | First-class function |
| Closure | Captured lambda | Function + environment |
| Port | `(open-input-file ...)` | I/O channel |
| Logic Variable | `?x` | Unification variable |
| Substitution | `(make-substitution)` | Logic binding map |
| Knowledge Base | `(make-kb)` | Fact store |
| Factor Graph | `(make-factor-graph n dims)` | Probabilistic graphical model |
| Workspace | `(make-workspace dim max-modules)` | Global workspace (consciousness) |

### 1,144 Built-in Functions

Eshkol provides 1,144 built-in functions. They span arithmetic, math, strings, lists, vectors, tensors, automatic differentiation, vector calculus, exact arithmetic, complex numbers, continuations, parallel primitives, GPU operations, signal processing, logic programming, active inference, and web platform APIs.

**Arithmetic:** `+`, `-`, `*`, `/`, `abs`, `floor`, `ceiling`, `round`, `truncate`, `modulo`, `remainder`, `quotient`, `gcd`, `lcm`, `min`, `max`, `expt`, `exact->inexact`, `inexact->exact`

**Math:** `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `sinh`, `cosh`, `tanh`, `exp`, `log`, `log10`, `sqrt`, `pow`, `fl-next-up`, `fl-next-down` (directed rounding, the next representable double above or below its argument, the primitive beneath certified enclosures)

**Comparison:** `<`, `>`, `=`, `<=`, `>=`, `eq?`, `eqv?`, `equal?`

**Lists:** `cons`, `car`, `cdr`, `list`, `append`, `reverse`, `length`, `map`, `filter`, `fold`, `member`, `assoc`, + 30 compound accessors (`caar`, `cadr`, `caddr`, ...)

**Strings:** `string-append`, `substring` (2-arg `(substring s start)` or 3-arg `(substring s start end)`), `string-length`, `string-byte-length` (UTF-8 byte count, vs. `string-length`'s codepoint count), `string->list`, `number->string`, `string->number`, `string-for-each`, `string-map`, `string-fill!`

**Vectors:** `vector`, `make-vector`, `vector-ref`, `vector-set!`, `vector-length`, `vector-for-each`, `vector-map` (multi-vector: `(vector-map f v1 v2 ...)`), `vector-copy` (`(vector-copy v)`/`(vector-copy v start)`/`(vector-copy v start end)`, also accepts `#(...)` tensor literals), `vector-copy!`

**I/O:** `display`, `newline`, `printf`, `open-input-file`, `open-output-file`, `read-line`, `write-string`, `read-char`, `peek-char`, `close-port`

**Exact Arithmetic:** `exact?`, `inexact?`, `exact->inexact`, `inexact->exact`, `numerator`, `denominator`, `rationalize`, and exact `sqrt`/`expt` wherever an exact result exists

**Complex:** `make-rectangular`, `make-polar`, `real-part`, `imag-part`, `magnitude`, `angle`

**Continuations:** `call/cc`, `call-with-current-continuation`, `dynamic-wind`, `guard`, `raise`, `with-exception-handler`, `values`, `call-with-values`

**Parallel:** `parallel-map`, `parallel-fold`, `parallel-filter`, `parallel-for-each`, `future`, `force`, `parallel-execute`

**GPU:** `gpu-matmul`, `gpu-elementwise`, `gpu-reduce`, `gpu-softmax`, `gpu-transpose`

**Signal Processing:** `fft`, `ifft`, `convolve`, `fir-filter`, `iir-filter`, `butterworth-lowpass`, `hamming-window`, `hann-window`

**Consciousness Engine:** `unify`, `walk`, `make-substitution`, `make-fact`, `make-kb`, `kb-assert!`, `kb-query`, `make-factor-graph`, `fg-add-factor!`, `fg-infer!`, `fg-update-cpt!`, `free-energy`, `expected-free-energy`, `make-workspace`, `ws-register!`, `ws-step!`

**Web Platform:** `web-create-element`, `web-set-text-content`, `web-add-event-listener`, `web-canvas-*`

---

## Automatic Differentiation

### The Killer Feature

Eshkol provides **three modes of automatic differentiation** as built-in language primitives:

#### 1. Symbolic Differentiation (`diff`)

Compile-time expression transformation:

```scheme
(diff (* x x) x)           ;; -> (* 2 x)
(diff (sin (* x x)) x)     ;; -> (* (cos (* x x)) (* 2 x))
(diff (+ (* x x) (* 3 x)) x)  ;; -> (+ (* 2 x) 3)
```

#### 2. Forward-Mode AD (`derivative`)

Numerical derivatives using dual numbers:

```scheme
(define f (lambda (x) (* x x x)))  ;; f(x) = x^3
(derivative f 2.0)                  ;; -> 12.0 (f'(x) = 3x^2)

(define g (lambda (x) (sin (* x x))))
(derivative g 1.0)                  ;; -> 1.0806046117362795 (2x*cos(x^2))
```

#### 3. Reverse-Mode AD (`gradient`, `jacobian`, `hessian`)

Computation graph-based differentiation for multivariate functions:

```scheme
;; Gradient of f(x,y) = x^2 + y^2
(define f (lambda (v)
  (+ (* (vref v 0) (vref v 0))
     (* (vref v 1) (vref v 1)))))

(gradient f (vector 3.0 4.0))  ;; -> #(6.0 8.0)

;; Jacobian matrix for vector-valued functions
(define polar->cartesian (lambda (v)
  (let ((r (vref v 0)) (theta (vref v 1)))
    (vector (* r (cos theta))
            (* r (sin theta))))))

(jacobian polar->cartesian (vector 1.0 0.0))
;; -> #((1.0 0.0) (0.0 1.0))

;; Hessian matrix (second derivatives)
(hessian f (vector 1.0 1.0))  ;; -> #((2.0 0.0) (0.0 2.0))
```

An inexact result that has no fractional part prints with its decimal point. The derivatives above are taken at inexact points and they appear as `6.0`, `8.0` and `2.0`. See [the numeric tower reference](reference/language/numeric-tower.md).

### Vector Calculus Operators

Built-in operators for physics and engineering:

```scheme
;; Divergence: div(F)
(define F (lambda (v) (vector (* 2 (vref v 0)) (* 3 (vref v 1)))))
(divergence F (vector 1.0 1.0))  ;; -> 5.0

;; Curl: curl(F) (3D only)
(define rotating (lambda (v)
  (vector (- 0 (vref v 1)) (vref v 0) 0.0)))
(curl rotating (vector 1.0 1.0 0.0))  ;; -> #(0.0 0.0 2.0)

;; Laplacian: laplacian(f)
(define harmonic (lambda (v)
  (- (* (vref v 0) (vref v 0))
     (* (vref v 1) (vref v 1)))))
(laplacian harmonic (vector 1.0 1.0))  ;; -> 0.0 (it's harmonic!)

;; Directional derivative: D_u f
(directional-derivative harmonic (vector 3.0 4.0) (vector 1.0 0.0))  ;; -> 6.0
```

### Arbitrary-Order AD: Taylor Towers

Everything above differentiates once (or, with nesting, a small bounded number
of times). The Taylor-tower engine computes **every** derivative up to an
arbitrary order `k` in a single pass, exactly where the arithmetic allows
it. See the [Automatic Differentiation guide](guide/AUTOMATIC_DIFFERENTIATION.md)
for the full walkthrough of all 13 phases (P0-P12: no-heap monomorphization,
multivariate mixed partials, reverse-over-Taylor, exact bignum/rational
coefficients, tensor towers, validated Taylor models, sparse tensors,
differentiable control flow, checkpointed reverse-mode, and tower-based
numerics).

```scheme
;; The k-th derivative of f at x, for any order k -- no require needed
(derivative-n (lambda (y) (* y y y)) 3.0 1)   ;; -> 27.0 (f'(x) = 3x^2 at x=3)

;; All K+1 Taylor coefficients c[0..K] where c[n] = f^(n)(x)/n!
(taylor (lambda (x) (exp x)) 0.5 4)
;; -> (1.64872 1.64872 0.824361 0.274787 0.0686967)
```

Coefficients come back **exact** (arbitrary-precision integer/rational, not `double`) when `x` is exact and `f` only uses exact-preserving arithmetic (`+ - * /`, non-negative-integer `expt`). Most autodiff systems only ever produce floating-point derivatives.

Beyond order and exactness, `core.ad.guw` recovers arbitrary-order mixed
partial derivatives of a multivariate function:

```scheme
(require core.ad.guw)
(define (f xs) (* (vref xs 0) (* (vref xs 1) (vref xs 1))))  ;; f(x,y) = x*y^2

;; d^3f/dx dy^2 at (2.0, 3.0) -- idxs is a multi-index with repetition
(mixed-partial f (vector 2.0 3.0) (list 0 1 1))  ;; -> 2.0

;; The full order->=3 symmetric derivative tensor, as (multi-index . value) pairs
(gradient-n f (vector 2.0 3.0) 3)
```

And `core.ad.taylor_models` gives **validated** AD (a Taylor polynomial paired with an interval remainder) so `tm-range`/`tm-eval` return an enclosure rather than a point estimate:

```scheme
(require core.ad.taylor_models)
(define tm (taylor-model (lambda (x) (sin x)) 0.0 0.1 4))
(tm-range tm)      ;; -> (-0.10016700000000073 . 0.10016700000000073)
(tm-eval tm 0.05)  ;; -> (0.04997883333333298 . 0.049979500000000364)
```

That family's remainder is **sampled**, so its enclosure is validated rather than proved. Beneath it sits a proof-backed layer reached from the same require: `core.ad.rigorous_interval` and `core.ad.rigorous_taylor_models`, built on the directed-rounding builtins `fl-next-up` / `fl-next-down`, where every remainder is derived with an a-priori bound at each step and `tm-prove-bound` / `tm-prove-nonzero` answer `#t` only when the enclosure proves the claim. Use `tm-rigorous?` to tell which kind of model you are holding. See [reference/stdlib/certified-enclosures.md](reference/stdlib/certified-enclosures.md).

---

## Tensor & Matrix Operations

### Creation

```scheme
(vector 1.0 2.0 3.0)           ;; 1D vector
#(1.0 2.0 3.0)                 ;; tensor literal
(zeros 3 4)                     ;; 3x4 matrix of zeros
(ones 2 3)                      ;; 2x3 matrix of ones
(eye 3)                         ;; 3x3 identity matrix
(arange 10)                     ;; #(0 1 2 3 4 5 6 7 8 9)
(linspace 0 1 5)                ;; #(0.0 0.25 0.5 0.75 1.0)
(reshape (arange 6) 2 3)        ;; 2x3 matrix
(make-tensor (list 4096 4096) 0.0)  ;; 4096x4096 matrix filled with 0.0
(rand 100 100)                  ;; 100x100 random matrix
```

### Operations

<!-- doc-example: skip fragment: v1/v2/A/B/M/signal/u/windowed-signal/kernel are assumed tensors from elsewhere on the page -->
```scheme
;; Element-wise arithmetic
(tensor-add v1 v2)
(tensor-sub v1 v2)
(tensor-mul v1 v2)
(tensor-div v1 v2)

;; Linear algebra
(tensor-dot v1 v2)              ;; Dot product
(matmul A B)                    ;; Matrix multiplication (auto-dispatches SIMD/BLAS/GPU)
(transpose M)                   ;; Transpose
(norm v)                        ;; L2 norm
(trace M)                       ;; Sum of diagonal
(outer u v)                     ;; Outer product

;; Reductions
(tensor-sum v)                  ;; Sum all elements
(tensor-mean v)                 ;; Mean value
(tensor-reduce v + 0)           ;; Custom reduction
(tensor-reduce-all M * 1)       ;; Reduce entire tensor

;; Shape manipulation
(flatten M)                     ;; Flatten to 1D
(reshape v 2 3)                 ;; Reshape to 2x3
(tensor-shape M)                ;; Get dimensions
```

### Example: Neural Network Layer

```scheme
(define input (vector 1.0 0.5 -0.5))
(define weights (vector 0.5 0.3 0.2))
(define bias 0.1)

;; Linear layer: y = Wx + b
(define output (+ (tensor-dot input weights) bias))
(display output)  ;; -> 0.65
```

---

## Exact Arithmetic

Eshkol implements the full R7RS numeric tower with arbitrary-precision integers (bignums) and exact rational numbers. Exact arithmetic preserves precision through all operations (no floating-point rounding errors) and the native engine and the bytecode VM answer identically across the whole tower, bignum-backed rationals included.

### Bignums (Arbitrary Precision Integers)

```scheme
;; Bignums are created automatically when values exceed 64-bit range
(define huge (expt 2 256))
;; -> 115792089237316195423570985008687907853269984665640564039457584007913129639936

(define factorial-100
  (fold * 1 (iota-from 100 1)))  ;; exact 100!

;; All arithmetic works seamlessly
(+ (expt 10 50) 1)
(* (expt 2 128) (expt 3 80))
(gcd (expt 2 100) (expt 6 50))

;; Comparisons are exact
(> (expt 2 256) (expt 10 77))  ;; -> #t  (2^256 is about 1.158e77)
```

### Rational Numbers

```scheme
;; Rational literals with / syntax
(define half 1/2)
(define third 1/3)

;; Arithmetic preserves exactness
(+ 1/3 1/6)           ;; -> 1/2 (exact)
(* 2/3 3/4)           ;; -> 1/2 (exact)
(- 7/8 3/8)           ;; -> 1/2 (exact)

;; Rationals auto-reduce
(+ 1/4 1/4)           ;; -> 1/2 (not 2/4)

;; Access components
(numerator 3/7)        ;; -> 3
(denominator 3/7)      ;; -> 7

;; Mixed exact/inexact: result is inexact (R7RS rule)
(+ 1/3 0.5)           ;; -> 0.8333... (inexact)
```

### Exactness Predicates and Conversion

```scheme
;; Predicates
(exact? 42)            ;; -> #t
(exact? 1/3)           ;; -> #t
(exact? 3.14)          ;; -> #f
(inexact? 3.14)        ;; -> #t

;; Conversion
(exact->inexact 1/3)   ;; -> 0.3333333333333333
(inexact->exact 0.5)   ;; -> 1/2
(inexact->exact 0.1)   ;; -> 3602879701896397/36028797018963968

;; number->string / string->number with bignums
(number->string (expt 2 128))
(string->number "99999999999999999999999")  ;; -> bignum
```

### Exact Roots and Exact `expt`

Exactness is decided by the **value**, not by which operator was called. When an exact result exists over the rationals it is the answer. The inexact path is used only when it does not.

```scheme
(sqrt 4/9)             ;; -> 2/3   exact
(sqrt 16)              ;; -> 4     exact
(expt 8 1/3)           ;; -> 2     exact rational exponent with an exact root
(expt 2/3 -3)          ;; -> 27/8  rational base, negative exponent
(expt 1/3 50)          ;; -> 1/717897987691852588770249
(sqrt 2)               ;; -> 1.4142135623730951   (no exact root)
```

### Exactness Survives Literals, Quotes and Vectors

```scheme
#(1/2 3 1.5 123456789012345678901234567890)   ;; every element keeps its kind
'123456789012345678901234567890               ;; exact, quoted or evaluated
`(x ,(/ 1 3))                                 ;; -> (x 1/3)
(tensor 1/2 2/3)                              ;; -> #(0.5 0.6666666666666666)
```

A **tensor** is a dense `f64` carrier by construction, so an exact element is
converted once, explicitly, at construction. A Scheme `#(...)` vector keeps it
exact.

### Exactness Under Differentiation

The AD exactness tier reads the **runtime** value which the carrier holds, not the shape of the source, so the same arithmetic stays exact whether the constant is an inline literal, a top-level `define`, or the value of an expression:

```scheme
(define c 1/5)
(derivative (lambda (x) (* x x)) 1/3)       ;; -> 2/3   exact
(derivative (lambda (x) (* c x x)) 1/3)     ;; -> 2/15  exact
```

See [reference/language/numeric-tower.md](reference/language/numeric-tower.md)
for the whole tower and [reference/ad/INDEX.md](reference/ad/INDEX.md) for the
exactness tier and nested differentiation.

---

## Complex Numbers

Eshkol supports complex numbers as a first-class numeric type, with heap-allocated `{real:f64, imag:f64}` representation and Smith's formula for numerically stable division.

### Creation

```scheme
;; Rectangular form
(make-rectangular 3.0 4.0)     ;; -> 3.0+4.0i

;; Polar form
(make-polar 5.0 0.9273)        ;; -> 2.9999808719721477+4.000014345949428i
                               ;;    (3.0+4.0i, up to the rounding of the angle)
```

An inexact component with no fractional part prints with its decimal point, so the pair of doubles 3.0 and 4.0 above shows as `3.0+4.0i`. A zero real part or a unit imaginary part is elided.

### Accessors

```scheme
(define z (make-rectangular 3.0 4.0))

(real-part z)      ;; -> 3.0
(imag-part z)      ;; -> 4.0
(magnitude z)      ;; -> 5.0
(angle z)          ;; -> 0.9272952180016122 (radians)
```

### Arithmetic

```scheme
;; All standard arithmetic works on complex numbers
(+ (make-rectangular 1.0 2.0)
   (make-rectangular 3.0 4.0))     ;; -> 4.0+6.0i

(* (make-rectangular 1.0 2.0)
   (make-rectangular 3.0 4.0))     ;; -> -5.0+10.0i

;; Division uses Smith's formula (overflow-safe)
(/ (make-rectangular 1.0 0.0)
   (make-rectangular 0.0 1.0))     ;; -> -i  (zero real part is elided)

;; Math functions extend to complex domain
(sqrt (make-rectangular -1.0 0.0)) ;; -> +i   (zero real part elided; +/-1 imaginary prints as +i/-i)
(exp (make-rectangular 0.0 3.14159)) ;; -> -0.9999999999964793+2.65358979335273e-06i
```

---

## Continuations & Exception Handling

Eshkol implements first-class continuations (`call/cc`), dynamic wind guards, and structured exception handling following R7RS semantics. Continuations are multi-shot and re-entrant on every engine (native JIT, native AOT, bytecode VM): a captured continuation may be invoked any number of times, including after the capturing procedure has returned, which is what generators, coroutines and `amb`-style backtracking need. Escape-only captures keep the zero-overhead `setjmp`/`longjmp` path.

### First-Class Continuations

```scheme
;; call/cc captures the current continuation
(call/cc (lambda (k)
  (+ 1 (k 42))))  ;; -> 42 (k aborts and returns 42)

;; Non-local exit from a loop
(define (find-first pred lst)
  (call/cc (lambda (return)
    (for-each (lambda (x)
      (when (pred x) (return x)))
      lst)
    #f)))

(find-first even? (list 1 3 5 4 7))  ;; -> 4
```

Re-entering a continuation while the frame that captured it is still live runs today. Planned for a later v1.4.x release on the JIT is re-entering it after the capturing procedure has returned, as below.

<!-- doc-example: skip pseudo-code: planned capability for a later v1.4.x release on the JIT; re-entry after the capturing procedure has returned -->
```scheme
;; Re-entrant: the continuation outlives the frame that captured it.
;; In a program file it includes the later top-level forms, so the
;; counter stops the re-entry.
(define k #f)
(define count 0)
(define (f) (+ 1 (call/cc (lambda (c) (set! k c) 1))))
(display (f)) (newline)            ;; prints 2, then 11 and 21 on re-entry
(set! count (+ count 1))
(if (< count 3) (k (* count 10)))  ;; re-enter f after it returned
```

### Dynamic Wind

```scheme
;; dynamic-wind guarantees before/after thunks execute
;; even across continuation invocations
(dynamic-wind
  (lambda () (display "entering\n"))
  (lambda () (+ 1 2))
  (lambda () (display "leaving\n")))
;; prints: entering
;; prints: leaving
;; -> 3

;; Resource management
(define (with-file path thunk)
  (let ((port (open-input-file path)))
    (dynamic-wind
      (lambda () #t)
      (lambda () (thunk port))
      (lambda () (close-port port)))))
```

### Structured Exception Handling

<!-- doc-example: skip fragment: several independent illustrations in one fence; the with-exception-handler form, in particular, correctly terminates per R7RS (a handler for non-continuable `raise` must not return normally), so later lines in the fence never execute as one program -->
```scheme
;; guard provides try/catch-like exception handling
(guard (exn
        ((string? exn) (string-append "caught: " exn))
        (#t "unknown error"))
  (raise "something went wrong"))
;; -> "caught: something went wrong"

;; with-exception-handler for low-level handling
(with-exception-handler
  (lambda (exn) (display "Error!\n"))
  (lambda () (raise "boom")))

;; Raise errors
(raise "division by zero")
(raise (list 'error 'file-not-found "/tmp/missing.txt"))

;; R7RS error objects: (error message irritant ...) plus the condition
;; accessors error-object?/error-object-message/error-object-irritants
(guard (e (#t (list (error-object-message e) (error-object-irritants e))))
  (error "boom" 1 2))
;; -> ("boom" (1 2))

(guard (e (#t (error-object? e))) (error "x"))    ;; -> #t
(guard (e (#t (error-object? e))) (raise "plain")) ;; -> #f: a raised non-error value
```

---

## Parallel Primitives

Eshkol provides built-in parallel execution primitives (since v1.1) that automatically distribute work across available CPU cores. No threading libraries or manual synchronisation required.

### Parallel Map, Filter, Fold

<!-- doc-example: skip fragment: file-list is an assumed binding for parallel-for-each -->
```scheme
;; parallel-map: apply function to list elements in parallel
(parallel-map (lambda (x) (* x x)) (list 1 2 3 4 5 6 7 8))
;; -> (1 4 9 16 25 36 49 64)

;; parallel-filter: filter elements in parallel
(parallel-filter prime? (iota 1000000))

;; parallel-fold: parallel reduction
(parallel-fold + 0 (iota 1000000))  ;; -> 499999500000

;; parallel-for-each: side effects in parallel
(parallel-for-each
  (lambda (file) (process-data file))
  file-list)
```

### Futures

<!-- doc-example: skip fragment: heavy-computation-a/b are assumed functions -->
```scheme
;; future: spawn computation, force: wait for result
(define f1 (future (lambda () (heavy-computation-a))))
(define f2 (future (lambda () (heavy-computation-b))))

;; Both computations run concurrently
(define result (+ (force f1) (force f2)))
```

### Parallel Execute

<!-- doc-example: skip fragment: train-model-a/b/c and data are assumed bindings -->
```scheme
;; Run multiple thunks concurrently
(parallel-execute
  (lambda () (train-model-a data))
  (lambda () (train-model-b data))
  (lambda () (train-model-c data)))
```

### Coroutines and Fibers

Threads run work in parallel, and fibers interleave many lightweight tasks on one thread. A fiber is a procedure on a stackful coroutine scheduled by [`core.fibers`](reference/stdlib/fibers.md) over the event loop. It runs until it yields, sleeps, waits for a descriptor, a future, a channel or another fiber, or finishes. Each fiber keeps its own `dynamic-wind` extent, handlers and `parameterize` bindings. Switching between fibers runs no thunks. Cancelling a fiber unwinds it like a raise, and its `after` thunks run exactly once.

```scheme
(require core.fibers)
(require core.channels)

(define ch (make-channel 1))
(define producer
  (spawn (lambda ()
           (let loop ((i 1))
             (if (<= i 3)
                 (begin (channel-send! ch i) (loop (+ i 1)))
                 (channel-close! ch))))))
(define consumer
  (spawn (lambda ()
           (let loop ((sum 0))
             (let ((v (channel-recv! ch)))
               (if (eq? v (channel-closed-sentinel))
                   sum
                   (loop (+ sum v))))))))
(display (fiber-join consumer)) (newline)
```
```
6
```

The coroutine builtins underneath (`make-coroutine`, `coroutine-resume`, `coroutine-yield`, `coroutine-raise`) are documented in [the coroutines reference](reference/runtime/coroutines.md). Fibers run on native JIT and AOT. The bytecode VM is Planned for v1.4.1.

### Performance

Parallel primitives use work-stealing thread pools and are optimised for scientific computing workloads. For small collections, they automatically fall back to sequential execution to avoid overhead.

---

## GPU Acceleration

Eshkol features automatic hardware dispatch (since v1.1) for tensor operations. The runtime measures actual hardware throughput and routes computations to the fastest available backend: SIMD, Apple Accelerate/BLAS, Metal (macOS), or CUDA (Linux/Windows).

### Automatic Dispatch

```scheme
;; matmul automatically selects the fastest backend
;; SIMD for small matrices, BLAS for medium, GPU for large
(define A (rand 4096 4096))
(define B (rand 4096 4096))
(define C (matmul A B))  ;; dispatches to BLAS (~1.2 TFLOPS on Apple Silicon AMX)
```

The cost model uses measured peak throughput:
- **SIMD**: Small matrices, low overhead
- **Apple Accelerate (AMX)**: ~1.1 TFLOPS measured, best for most matrix sizes
- **Metal (macOS)**: ~200 GFLOPS in simulated float64, used when GPU genuinely outperforms
- **CUDA (Linux)**: Native float64 on NVIDIA GPUs

### Explicit GPU Operations

<!-- doc-example: skip fragment: A/B/M/v are assumed tensors from elsewhere on the page -->
```scheme
;; Force GPU execution for specific operations
(gpu-matmul A B)                    ;; GPU matrix multiply
(gpu-elementwise * A B)             ;; Element-wise GPU op: + - * /
(gpu-reduce + M)                    ;; Full-tensor GPU reduction: + mean max min
(gpu-softmax v)                     ;; Softmax on GPU
(gpu-transpose M)                   ;; Transpose on GPU
```

Explicit GPU operations are aliases over the tensor runtime dispatch path.
They return the same shapes as the corresponding tensor operations and fall
back to CPU when the selected GPU backend is unavailable.

### Metal Backend (macOS)

The Metal backend uses simulated float64 via double-single arithmetic with correctly rounded intermediate results. Key implementation details:

- Software float64 on GPU with 0x3FF rounding mask (IEEE 754 compliant)
- Fused multiply-add support for numerical stability
- Automatic memory management bridging arena allocator to Metal buffers

### CUDA Backend (Linux)

Native float64 support on NVIDIA GPUs with automatic kernel generation for element-wise, reduction, and matrix operations.

### Generalized Ozaki Scheme II (`math.ozaki`)

For high-precision float64 matrix multiplication on low-precision hardware (CPU, Apple Metal, and NVIDIA CUDA including Blackwell SM120), Eshkol implements Generalized Ozaki Scheme II (`arXiv:2609.37693`). This is portable 256-bit fractional Chinese Remainder Theorem (CRT) reconstruction across pairwise-coprime moduli with $K$-adaptive mixed 1-limb and Toom-2 ($R \triangleright C$) tables for `INT8`, `FP8 E4M3`, `FP6 E2M3`, `FP4 E2M1`, and `INT4`. Apple Metal supports `df64` and `N > 16` scaling (`#969`), and GPU dispatch handles odd strides and NaN propagation safely.

The `math.ozaki` library exposes the combinatorial verifier and channel selector directly in Eshkol:

```scheme
(require math.ozaki)

(define scheme (ozaki-select-scheme 'int8 1024))
(display (ozaki-scheme-gemm-count scheme)) (newline)  ;; -> 15
```

---

## Consciousness Engine

Eshkol has a built-in **active inference consciousness engine** (since v1.1) which implements the Global Workspace Theory using probabilistic factor graphs and free energy minimisation. It provides logic programming, probabilistic reasoning, and cognitive modelling as native language features.

### Logic Variables and Unification

```scheme
;; Logic variables use ?name syntax (R7RS compatible)
(define s (make-substitution))

;; Unify binds logic variables
(define s1 (unify ?x 42 s))
(walk ?x s1)               ;; -> 42

;; Structural unification
(define s2 (unify (list ?x ?y) (list 1 2) s))
(walk ?x s2)               ;; -> 1
(walk ?y s2)               ;; -> 2

;; Unification failure returns #f
(unify 1 2 s)              ;; -> #f
(unify ?x (list ?x) s)     ;; -> #f  (occurs check)
```

### Knowledge Bases

<!-- doc-example: skip fragment: `s` (last line, `(substitution? s)`) is an assumed substitution from elsewhere on the page -->
```scheme
;; Create a knowledge base and assert facts
(define kb (make-kb))
(kb-assert! kb (make-fact 'parent 'alice 'bob))
(kb-assert! kb (make-fact '(parent bob charlie)))   ;; same shape, one datum list

;; Query it with a pattern. A ?-prefixed token is a logic variable, bare or
;; quoted, and kb-query returns one substitution per matching fact, in
;; insertion order (the empty list means no match).
(kb-query kb '(parent alice ?child))               ;; -> ({?child -> bob})
(kb-query kb (make-fact 'parent 'alice ?child))    ;; -> the same
(walk ?child (car (kb-query kb '(parent alice ?child))))  ;; -> bob

;; Type predicates
(logic-var? ?x)             ;; -> #t
(logic-var? '?x)            ;; -> #t  (quoted spelling, same variable)
(logic-var? "?x")           ;; -> #f  (a string is a string)
(substitution? s)           ;; -> #t
(kb? kb)                    ;; -> #t
```

### Factor Graphs and Probabilistic Inference

<!-- doc-example: skip fragment: cpt-matrix, new-cpt and observations are assumed bindings -->
```scheme
;; Create a factor graph: 3 binary variables.
;; Signature: (make-factor-graph num-vars dims-tensor)
(define fg (make-factor-graph 3 #(2 2 2)))

;; Add factors connecting variables with conditional probability tables.
;; var-indices is a tensor of variable ids; cpt is a flat tensor of probs.
(fg-add-factor! fg #(0 1) cpt-matrix)

;; Run belief propagation inference (10 iterations)
(fg-infer! fg 10)

;; Update factor 0's CPT for learning
(fg-update-cpt! fg 0 new-cpt)

;; Compute free energy (surprise).
;; observations are #(var_idx observed_state) pairs, e.g. #(0 1).
(free-energy fg observations)

;; Expected free energy for action selection.
;; Signature: (expected-free-energy fg action-var action-state)
(expected-free-energy fg 0 0)

;; Type predicates
(fact? f)                   ;; -> #t
(factor-graph? fg)          ;; -> #t
```

### Global Workspace

<!-- doc-example: skip fragment: perception-module, memory-module and planning-module are assumed closures of the shape described in the comments -->
```scheme
;; Create a workspace (Global Workspace Theory).
;; Signature: (make-workspace dim max-modules).
;; dim is the content-vector dimensionality; max-modules is the capacity.
(define ws (make-workspace 3 4))

;; Register cognitive modules. Each is (workspace, name, closure).
;; The closure takes the current content vector and must return a
;; `(cons salience proposal-tensor)` pair: the salience is a scalar
;; used in softmax competition, the proposal-tensor is a tensor of
;; length `dim` that becomes the broadcast content if this module
;; wins. Example shape (where each module is something like
;;   (lambda (content) (cons 0.7 #(1.0 0.0 0.0)))):
(ws-register! ws "perception" perception-module)
(ws-register! ws "memory" memory-module)
(ws-register! ws "planning" planning-module)

;; Step the workspace: modules compete via softmax, winner broadcasts.
;; ws-step! takes exactly one argument (the workspace itself).
(ws-step! ws)

;; Type predicate
(workspace? ws)             ;; -> #t
```

### Example: Bayesian Sensor Fusion

```scheme
;; Two noisy sensors observing the same binary state.
;; 3 binary variables: latent state + 2 sensor readings.
(define fg (make-factor-graph 3 #(2 2 2)))

;; Prior on the latent state: uniform.
(fg-add-factor! fg #(0) #(0.5 0.5))

;; Sensor 1: 90% accurate (P(s1 | state)).
(fg-add-factor! fg #(0 1) #(0.9 0.1 0.1 0.9))

;; Sensor 2: 80% accurate.
(fg-add-factor! fg #(0 2) #(0.8 0.2 0.2 0.8))

;; Observe both sensors reporting state 0
(fg-infer! fg 20)
;; Posterior belief in state 0 is much higher than either sensor alone
```

---

## Signal Processing

Eshkol includes a built-in signal processing library (since v1.1) for spectral analysis, filtering, and windowing, compiled to native code with no interpreter overhead.

### FFT and Spectral Analysis

```scheme
;; Fast Fourier Transform
(define signal #(1.0 0.0 -1.0 0.0 1.0 0.0 -1.0 0.0))
(define spectrum (fft signal))
(define recovered (ifft spectrum))

;; Power spectrum
(define power (tensor-mul spectrum spectrum))
```

### Windowing Functions

<!-- doc-example: skip fragment: signal is an assumed tensor from elsewhere on the page -->
```scheme
;; Apply window functions before FFT to reduce spectral leakage
(define n 1024)
(define hamming-win (hamming-window n))
(define hann-win (hann-window n))

(define windowed-signal (tensor-mul signal hamming-win))
(define spectrum (fft windowed-signal))
```

### Digital Filters

<!-- doc-example: skip fragment: signal is an assumed tensor from elsewhere on the page -->
```scheme
;; FIR filter (finite impulse response)
(define coefficients #(0.1 0.2 0.4 0.2 0.1))
(define filtered (fir-filter coefficients signal))

;; IIR filter (infinite impulse response)
(define b-coeffs #(0.0675 0.1349 0.0675))   ;; numerator
(define a-coeffs #(1.0 -1.1430 0.4128))     ;; denominator
(define filtered (iir-filter b-coeffs a-coeffs signal))

;; Butterworth lowpass filter design
(define cutoff 0.1)    ;; normalized frequency
(define order 4)
(define lp-filter (butterworth-lowpass order cutoff))
```

### Convolution

<!-- doc-example: skip fragment: signal is an assumed tensor from elsewhere on the page -->
```scheme
;; Linear convolution
(define kernel #(1.0 2.0 1.0))
(define result (convolve signal kernel))
```

---

## Web Platform

Eshkol can compile to WebAssembly for browser deployment, with a DOM API for building interactive web applications.

### WASM Compilation

```bash
# Compile to WebAssembly
eshkol-run program.esk --wasm -o program.wasm

# Generates: program.wasm + program.js (loader)
```

### DOM API

<!-- doc-example: skip platform-specific: compiles only under --wasm with a browser DOM; the native JIT/AOT engines have no window object -->
```scheme
;; Create and manipulate DOM elements
(define heading (web-create-element "h1"))
(web-set-text-content heading "Hello from Eshkol!")

(define button (web-create-element "button"))
(web-set-text-content button "Click me")
(web-add-event-listener button "click"
  (lambda (event)
    (web-set-text-content heading "Clicked!")))
```

### Canvas API

<!-- doc-example: skip platform-specific: compiles only under --wasm with a browser DOM; the native JIT/AOT engines have no window object -->
```scheme
;; 2D canvas drawing
(define canvas (web-canvas-create 800 600))
(web-canvas-fill-rect canvas 10 10 100 50 "blue")
(web-canvas-stroke-circle canvas 400 300 100 "red")
(web-canvas-draw-text canvas "Eshkol Graphics" 300 50 "white")

;; Animation loop
(define (render timestamp)
  (web-canvas-clear canvas)
  (web-canvas-fill-rect canvas
    (* 200 (sin (* timestamp 0.001))) 300 50 50 "green")
  (web-request-animation-frame render))

(web-request-animation-frame render)
```

---

## Higher-Order Functions

### Map, Filter, Fold

```scheme
;; Map: apply function to each element
(map (lambda (x) (* x 2)) (list 1 2 3 4))  ;; -> (2 4 6 8)

;; Multi-list map
(map + (list 1 2 3) (list 10 20 30))  ;; -> (11 22 33)

;; Filter: select matching elements
(filter (lambda (x) (> x 2)) (list 1 2 3 4 5))  ;; -> (3 4 5)

;; Fold: reduce to single value
(fold + 0 (list 1 2 3 4 5))    ;; -> 15
(fold * 1 (list 1 2 3 4 5))    ;; -> 120

;; Apply: call a function on an argument list, with optional leading args
(apply + '(1 2 3))             ;; -> 6
(apply + 1 2 '(3 4 5))         ;; -> 15 (leading args are consed onto the list;
                               ;;    NATIVE ONLY — the bytecode VM rejects the
                               ;;    leading-args form for any operator)

;; Builtins are first-class values, in apply as everywhere else
(apply vector-copy (list (vector 7 8 9)))   ;; -> #(7 8 9)
(map list '(1 2 3))                          ;; -> ((1) (2) (3))
(define f string-append) (f "a" "b" "c")     ;; -> "abc"
```

### Closures

```scheme
;; Factory pattern
(define (make-adder n)
  (lambda (x) (+ x n)))

(define add5 (make-adder 5))
(define add10 (make-adder 10))

(add5 3)   ;; -> 8
(add10 3)  ;; -> 13

;; Counter with mutable state
(define (make-counter)
  (let ((count 0))
    (lambda ()
      (set! count (+ count 1))
      count)))
```

### Function Composition

```scheme
(define (compose f g)
  (lambda (x) (f (g x))))

(define (square x) (* x x))
(define (double x) (* 2 x))

(define square-then-double (compose double square))
(define double-then-square (compose square double))

(square-then-double 3)  ;; -> 18 (3^2 * 2)
(double-then-square 3)  ;; -> 36 ((3 * 2)^2)
```

### Standard Library Combinators

<!-- doc-example: skip fragment: `path/to/file.esk` is a placeholder path, and x/pred/f are assumed bindings for identity/negate/curry2 -->
```scheme
;; From stdlib (two equivalent forms)
(require stdlib)
(load "path/to/file.esk")  ;; R7RS-compatible file loading (alias for require)

(identity x)           ;; Return x unchanged
(constantly 5)         ;; Returns (lambda (x) 5)
(flip f)               ;; Swap arguments: (flip -) -> (lambda (a b) (- b a))
(negate pred)          ;; (negate even?) -> odd?

;; Currying
(define curried-add (curry2 +))
((curried-add 5) 10)   ;; -> 15

;; Partial application
(define add5 (partial2 + 5))
(add5 10)              ;; -> 15
```

---

## Macros and Quoting

### Quote and Quasiquote

```scheme
'(1 2 3)                   ;; quote: data, not evaluated -> (1 2 3)
(quote (1 2 3))             ;; long form, same thing

`(1 ,(+ 1 1) 3)              ;; quasiquote + unquote -> (1 2 3)
`(1 ,@(list 2 3) 4)          ;; unquote-splicing -> (1 2 3 4)

;; Quasiquoted vector literals work the same way
`#(1 ,(+ 1 1) 3)              ;; -> #(1 2 3)
`#(1 ,@(list 2 3) 4)          ;; -> #(1 2 3 4)
```

### Hygienic Macros (`syntax-rules`)

```scheme
;; A simple macro
(define-syntax my-when
  (syntax-rules ()
    ((_ test body ...) (if test (begin body ...) #f))))

(my-when (> 3 2) (display "yes") (newline))  ;; -> prints "yes"

;; Ellipsis patterns can nest: a pattern variable bound at ellipsis depth N
;; is followed by N ellipses in the template to flatten one level per ellipsis
(define-syntax my-flatten
  (syntax-rules ()
    ((_ (a ...) ...) (list a ... ...))))

(my-flatten (1 2) (3 4 5))    ;; -> (1 2 3 4 5)
```

---

## Memory Model

### Arena Allocation (No Garbage Collection)

Eshkol uses **arena-based memory management** for deterministic, low-latency performance:

```
+------------------------------------------+
|              Arena Allocator              |
+------------------------------------------+
|  Block 1 (8KB)  ->  Block 2  ->  Block 3 |
|  [cons cells]      [closures]  [tensors]  |
+------------------------------------------+
|  Scope Stack: [scope1] -> [scope2] -> ... |
|  (Push on function entry, pop on exit)    |
+------------------------------------------+
```

**Benefits:**
- **No GC pauses** - Critical for real-time applications
- **Cache-friendly** - Sequential allocation
- **Deterministic cleanup** - Memory freed when scope exits, on both engines;
  the bytecode VM has no automatic per-loop nursery, so a resident VM loop needs
  an explicit `with-region` — see
  [memory model](reference/runtime/memory-model.md#which-engine-reclaims)
- **Fast allocation** - O(1) bump-pointer allocation

### Tagged Value System

Every runtime value is a 16-byte tagged structure:

```c
struct eshkol_tagged_value {
    uint8_t type;        // INT64, DOUBLE, CONS_PTR, CLOSURE_PTR, LOGIC_VAR, etc.
    uint8_t flags;       // Exactness, port direction bits
    uint16_t reserved;
    uint32_t padding;
    union {
        int64_t int_val;
        double double_val;
        void* ptr_val;
    } data;              // Field index {4} in LLVM IR
};
```

This enables **polymorphic operations** with runtime type dispatch:

```scheme
(list 1 2.5 "hello" (lambda (x) x) 1/3 ?x)  ;; Mixed-type list supported!
```

### Stack Configuration

Deep recursion is supported via configurable stack sizes:
- Default: 512MB stack via linker flags
- Maximum recursion depth: 100,000 frames
- Override via `ESHKOL_STACK_SIZE` environment variable

### Low-Level Memory & Hardware Layouts

For systems and kernel code (`#960`), Eshkol provides declarative C-ABI struct and bitfield layouts (`define-layout` with `:repr-c`, `:packed`, `:align N`), compile-time layout queries (`sizeof`, `alignof`, `offsetof`, `bit-offset`), typed field access (`field-ref`, `field-set!`, `field-addr`, `volatile-field-ref`, `volatile-field-set!`), raw pointer arithmetic (`addr-of`, `ptr-add`, `null-ptr`, `usize->ptr`, `ptr->usize`), volatile and atomic memory operations (`volatile-load`, `volatile-store!`, `atomic-load`, `atomic-store!`, `atomic-fetch-add!`, `atomic-compare-exchange!`, `compiler-fence`, `memory-fence`), and inline assembly (`unsafe-asm`). All 33 low-level operations have full parity across native LLVM, the bytecode VM, and browser WASM.

```scheme
(define-layout packet-hdr
  :repr-c
  (magic u32)
  (flags u16)
  (len   u16))

(define buf (make-bytevector (sizeof packet-hdr) 0))
(define base (addr-of buf))
(field-set! packet-hdr base magic 305419896)
(field-set! packet-hdr base len 64)
(display (list (sizeof packet-hdr)
               (offsetof packet-hdr len)
               (field-ref packet-hdr base len)))
(newline)  ;; -> (8 6 64)
```

---

## C Interoperability

### Foreign Function Interface

Call C functions directly:

```scheme
;; Declare external C functions
(extern void printf char* ...)
(extern ptr malloc int)          ;; `ptr`, not `void*`, is the pointer type
(extern double sin double)

;; Use them in Eshkol
(printf "The sine of %f is %f\n" 1.0 (sin 1.0))
```

### Function Aliasing

Map Eshkol names to C names:

```scheme
;; Map friendly names to C functions
;; The parser accepts `:real <c-name>` either after the Eshkol name or last after the argument types;
;; placing `:real <c-name>` last is the recommended style.
(extern void log-message char* ... :real printf)
(extern ptr allocate-memory int :real malloc)

(log-message "Allocating %d bytes\n" 1024)
```

---

## Interactive REPL

### Features

- **Tab completion** for all 1,144 builtins
- **Syntax highlighting** with ANSI colours
- **Command history** (persistent across sessions)
- **Multi-line input** with balanced parenthesis detection
- **JIT compilation** via LLVM ORC
- **Full stdlib access** (precompiled .o + .bc metadata, 237 functions, 305 globals)

### REPL Commands

```
:help      Show help
:quit      Exit REPL
:env       Show defined symbols
:load FILE Load and execute file
:reload    Reload last file
:time EXPR Time expression execution
:ast EXPR  Show AST for expression
:clear     Clear screen
:history   Show command history
```

### Example Session

```
$ ./eshkol-repl
Type :help for assistance, :quit to exit

eshkol> (define (square x) (* x x))
square

eshkol> (square 5)
25

eshkol> (map square (list 1 2 3 4 5))
(1 4 9 16 25)

eshkol> (expt 2 256)
115792089237316195423570985008687907853269984665640564039457584007913129639936

eshkol> (+ 1/3 1/6)
1/2

eshkol> (parallel-map square (iota 8))
(0 1 4 9 16 25 36 49)

eshkol> (derivative (lambda (x) (* x x x)) 2.0)
12.0

eshkol> :quit
Goodbye!
```

---

## Examples

### Fibonacci Sequence

```scheme
(define (fibonacci n)
  (if (< n 2)
      n
      (+ (fibonacci (- n 1))
         (fibonacci (- n 2)))))

;; Print first 10 Fibonacci numbers
(do ((i 0 (+ i 1)))
    ((= i 10) 'done)
  (display "fib(")
  (display i)
  (display ") = ")
  (display (fibonacci i))
  (newline))
```

### Gradient Descent Optimization

```scheme
;; Minimize f(x,y) = (x-3)^2 + (y-4)^2
(define (loss v)
  (+ (* (- (vref v 0) 3.0) (- (vref v 0) 3.0))
     (* (- (vref v 1) 4.0) (- (vref v 1) 4.0))))

(define (gradient-step point lr)
  (let ((grad (gradient loss point)))
    (vector (- (vref point 0) (* lr (vref grad 0)))
            (- (vref point 1) (* lr (vref grad 1))))))

;; Optimize
(define start (vector 0.0 0.0))
(define lr 0.1)

(display "Start: ") (display start) (newline)
(display "Loss: ") (display (loss start)) (newline)

(define step1 (gradient-step start lr))
(display "After step 1: ") (display step1) (newline)
(display "Loss: ") (display (loss step1)) (newline)
;; Converges toward (3, 4)
```

### Neural Network Training

```scheme
;; Model: y = w*x + b (least-squares line fit)
(define (model w b x) (+ (* w x) b))

;; Loss: Mean Squared Error
(define (mse w b x target)
  (let ((pred (model w b x)))
    (* (- pred target) (- pred target))))

;; Training step using autodiff
(define (train-step w b lr x y)
  (let ((grad-w (derivative (lambda (w-val) (mse w-val b x y)) w))
        (grad-b (derivative (lambda (b-val) (mse w b-val x y)) b)))
    (list (- w (* lr grad-w))
          (- b (* lr grad-b)))))

;; Train to learn y = 2x
(define training-x (list 1.0 2.0 3.0 4.0 5.0))
(define training-y (list 2.0 4.0 6.0 8.0 10.0))

;; After training: w ~ 2.0, b ~ 0.0
```

### Parallel Monte Carlo Pi Estimation

```scheme
;; Estimate pi using parallel random sampling
(require stdlib)

(define (in-circle? _)
  (let ((x (random))
        (y (random)))
    (if (<= (+ (* x x) (* y y)) 1.0) 1 0)))

(define samples 1000000)
(define hits (parallel-fold + 0
  (parallel-map in-circle? (iota samples))))

(define pi-estimate (* 4.0 (/ hits samples)))
(display "Pi ~ ") (display pi-estimate) (newline)
```

### Active Inference Agent

```scheme
;; Simple agent using consciousness engine for decision making.
;; Four binary variables: state + 3 candidate actions.
;; Signature: (make-factor-graph num-vars dims-tensor)
(define fg (make-factor-graph 4 #(2 2 2 2)))

;; Prior beliefs about state
;; Signature: (fg-add-factor! fg var-indices-tensor cpt-tensor)
(fg-add-factor! fg #(0) #(0.5 0.5))

;; Action-outcome models
(fg-add-factor! fg #(0 1) #(0.8 0.2 0.3 0.7))
(fg-add-factor! fg #(0 2) #(0.4 0.6 0.6 0.4))
(fg-add-factor! fg #(0 3) #(0.5 0.5 0.5 0.5))

;; Observe current state
(fg-infer! fg 20)

;; Select action minimising expected free energy.
;; Signature: (expected-free-energy fg action-var action-state).
;; We pick the most-favoured outcome state (state 0 = "good" here).
(define efe-1 (expected-free-energy fg 1 0))
(define efe-2 (expected-free-energy fg 2 0))
(define efe-3 (expected-free-energy fg 3 0))

(display "Action EFEs: ")
(display (list efe-1 efe-2 efe-3))
(newline)
```

### Merge Sort

```scheme
(define (sort lst less?)
  (define (merge l1 l2)
    (cond ((null? l1) l2)
          ((null? l2) l1)
          ((less? (car l1) (car l2))
           (cons (car l1) (merge (cdr l1) l2)))
          (else
           (cons (car l2) (merge l1 (cdr l2))))))

  (if (or (null? lst) (null? (cdr lst)))
      lst
      (let ((mid (quotient (length lst) 2)))
        ;; take/drop follow SRFI-1 argument order: the list first, the count second
        (merge (sort (take lst mid) less?)
               (sort (drop lst mid) less?)))))

(sort (list 3 1 4 1 5 9 2 6) <)  ;; -> (1 1 2 3 4 5 6 9)
```

---

## Technical Architecture

### Codebase Statistics

*(The historical v1.1-era component breakdown sits below. At v1.4.1-connection, `lib/backend/llvm_codegen.cpp` has been modularised to a 1,096-line driver across 61 `*codegen*.cpp` modules totalling 114,699 lines. `lib/hir/` spans 42,792 lines, and `lib/mir/` spans 4,888 lines. `exe/` totals 10,450 lines across 10 files, while `lib/` ships 383 `.esk` library modules.)*

| Component | Lines of Code | Purpose |
|-----------|--------------|---------|
| LLVM Codegen | ~29,000 | IR generation, compilation |
| Tensor Codegen | ~2,500 | Tensor/matrix ops, GPU dispatch |
| System Codegen | ~1,800 | Parallel primitives, system ops |
| Arithmetic Codegen | ~3,000 | Exact arithmetic, bignums, rationals |
| String/IO Codegen | ~2,200 | String ops, port I/O |
| Binding Codegen | ~1,500 | let/letrec, closures, TCO |
| Parser | ~4,000 | Tokenizer, AST construction |
| Logic Engine | ~1,200 | Unification, substitutions, KB |
| Active Inference | ~1,500 | Factor graphs, BP, free energy |
| Global Workspace | ~800 | Softmax competition, broadcast |
| BLAS Backend | ~600 | Accelerate/BLAS integration |
| GPU Backend | ~1,200 | Metal/CUDA code generation |
| XLA Runtime | ~500 | XLA compilation target |
| Arena Memory | ~934 | Memory management |
| REPL JIT | ~630 | Interactive execution, ORC |
| Standard Library | ~2,000 | Higher-order utilities, math, ML |
| Signal Processing | ~800 | FFT, filters, windows |
| LSP Server | ~500 | IDE integration |
| **Total** | **~55,000+** | Complete implementation |

### Compilation Pipeline

```
+----------+   +----------+   +----------+   +----------+
|  Source   |-->|  Parser  |-->|   LLVM   |-->|  Native  |
|  (.esk)  |   |   (AST)  |   |   (IR)   |   |  Binary  |
+----------+   +----------+   +----------+   +----------+
                                   |    \
                                   v     \
                              +--------+  +--------+
                              | ORC JIT|  |  WASM  |
                              | (REPL) |  | Target |
                              +--------+  +--------+
```

### Hardware Dispatch

```
+--------------------+
|   Tensor Operation |
+--------------------+
         |
    +----+----+
    | Cost    |
    | Model   |
    +----+----+
    /    |     \
   v     v      v
+------+------+------+
| SIMD | BLAS | GPU  |
|      | AMX  | Metal|
|      |      | CUDA |
+------+------+------+
```

### Type System

Eshkol uses a **polymorphic tagged value system** at runtime:

- **18+ value types**: NULL, INT64, DOUBLE, CONS_PTR, DUAL_NUMBER, AD_NODE_PTR, TENSOR_PTR, LAMBDA_SEXPR, STRING_PTR, CHAR, VECTOR_PTR, SYMBOL, CLOSURE_PTR, COMPLEX, HEAP_PTR (bignum/rational/port), LOGIC_VAR, and heap subtypes for SUBSTITUTION, FACT, KNOWLEDGE_BASE, FACTOR_GRAPH, WORKSPACE
- **Full numeric tower**: Integer -> Bignum -> Rational -> Real -> Complex
- **Exactness tracking**: R7RS-compatible exact/inexact number distinction
- **Mixed-type lists**: Heterogeneous data fully supported
- **Homoiconicity**: Lambda S-expressions preserved for metaprogramming

#### Static type checking (strict mode)

On top of the runtime tagged-value system, Eshkol has an optional static type checker (gradual typing: warnings, not errors; programs run regardless). Strict mode accepts idiomatic dynamic-but-validated code without escape hatches. The full account, with runnable examples and a guide to reading a diagnostic, is [the gradual typing guide](guide/GRADUAL_TYPING.md):

- **Checked ascription `(the <type> expr)`.** Asserts that `expr` has type
  `<type>` as a **trusted assertion to the checker** — it narrows the checker's
  view of `expr` to `<type>`. It is a pure **runtime no-op**: the emitted IR is
  byte-identical to `expr` alone (no runtime tag check, no cost), so `(the <type>
  expr)` and `expr` compute exactly the same value.

  Trusted is not unexamined. The checker still derives the type of `expr`, and if it is **provably disjoint** from `<type>` (no value inhabits both), it reports the ascription instead of adopting it. This is a warning under gradual typing, fatal under `--strict-types`, and nothing extra in the emitted code either way. Narrowing, widening, and moving between members of the numeric tower are all accepted.

<!-- doc-example: skip fragment: mixed-list is an assumed binding illustrating the ascription rules -->
  ```scheme
  (the number (car mixed-list))   ; tell the checker this element is a number
  (the real 1)                    ; fine — the numeric tower is flat
  (the string (+ 1 2))            ; reported: no value is both Int64 and String
  ```

- **Predicate-guarded narrowing.** Inside a branch guarded by one of eight type
  predicates, the checker narrows the tested value to that type. The eight
  predicates are `number?`, `integer?`, `string?`, `symbol?`, `pair?`, `null?`,
  `vector?`, and `procedure?`. Narrowing is honored across both `if` and `and`,
  and is **cancelled** at a `set!` of the narrowed variable.

<!-- doc-example: skip fragment: x and p are assumed bindings illustrating narrowing -->
  ```scheme
  (if (number? x) (+ x 1) 0)      ; x is number in the then-branch
  (and (pair? p) (car p))         ; p is a pair for (car p)
  ```

- **Checking reaches every control form.** A call is checked against its callee's annotations wherever it is written, such as in a `cond` or `case` clause, a `match` body, a `when` or `unless`, every part of a `do`, a `guard` body or handler, an `and`/`or` operand, a `set!` value, a quasiquote escape, the thunks of `dynamic-wind`, the producer and consumer of `call-with-values`, a `with-region` body, a computed callee, and every non-final expression of a body. The diagnostic is the one the same call gets at top level.

  ```scheme
  (define (area (w : number) (h : number)) (* w h))
  (define (describe flag)
    (cond (flag (area "wide" 3))   ; reported: expected Number, got String
          (else 0)))
  ```

- **One rule for fitting types.** Arguments, return annotations and annotated bindings accept a *consistent subtype*, which is a static subtype where anything the checker does not know is acceptable. A body the checker types as `Value` satisfies any return annotation, while `String` where `Number` is expected is reported.
- **Function types.** `(-> number number)` is a type. Function types are
  contravariant in their parameters and covariant in their result, and they
  print as arrows in diagnostics: `expected (-> Number Number), got (-> Int64
  Number)`.
- **Branches join.** The type of an `if`, `cond`, `case`, `match`, `when`, `unless`, `and` or `or` is the join of its branches. This means that an `if` and the equivalent `cond` have the same type.
- **Sum-type annotations on named-let parameters** are honored, so a `named-let`
  accumulator declared as a sum type keeps that type across iterations.
- **Loops are typed by what they carry.** An unannotated named-`let` parameter
  has the join of its seed and of every argument the loop passes back to it, so
  an accumulator seeded with `(cons 0.0 0)` and fed the result of arithmetic is
  accepted, as is an integer accumulator that later takes a rational or a real.
  A join that would reach `Value` is refused and the argument is reported:
  `(loop "three")` for a parameter seeded with `0` warns. A `#f` seed means
  "nothing yet" and widens. A recursive procedure's result type is inferred the
  same way, from its base cases.

- **Linear `Qubit` type.** A first-class linear type whose values must be used exactly once. `define`/`lambda` parameters and `let` bindings may declare a linear type, and double-use (a clone) and drop are both **compile-time type errors** (the compile exits nonzero and writes no artefact, in the default mode and not only under `--strict-types`), giving quantum-register operations a no-cloning guarantee at the type level rather than by convention. `--unsafe` remains the documented escape hatch. The judgment is a static worst-case-path analysis: it accepts a qubit consumed once in each mutually exclusive branch of an `if`, `cond`, `case` or `match`, walks `when`, `unless`, `do`, `guard` and `set!`, follows aliases through `let`, through an immediately applied `lambda` and through a `set!` move, and rejects a bare linear reference stored into an untyped container. For a body it cannot decide (a loop whose body names the qubit, a `guard` whose handler does, `call/cc`), it says so on stderr, naming the form, and rules neither way. The same rule is enforced on the bytecode VM, which runs the same judgment rather than a second implementation of it. See [the specification, 3.6.8](COMPLETE_LANGUAGE_SPECIFICATION.md) for the exact enforced and unenforced sets.

---

## Networking & Connections

*(v1.4.0-connection)* A connection in Eshkol is a tracked handle. It reports its own failures as a typed condition, and under `--strict-resources` (ADR-0056) the compiler requires it to be used exactly once. A leaked or twice-closed socket is therefore a compile-time error, not a production incident.

```scheme
(require core.net)

;; Scoped: the connection closes on normal return AND on a raise.
(call-with-tcp-connection "example.org" 80
  (lambda (sock)
    (tcp-write sock "GET / HTTP/1.1\r\nHost: example.org\r\n\r\n")
    (display (tcp-read sock 4096))))

;; A listener, accepting one connection at a time.
(call-with-tcp-listener "127.0.0.1" 0
  (lambda (listener)
    (display (net-local-port listener)) (newline)
    (call-with-tcp-accept listener
      (lambda (conn) (tcp-write conn "hello\n")))))
```

Failures arrive structured, never as a bare errno:

```scheme
(guard (e ((network-error? e)
           (display (network-error-operation e)) (newline)
           (display (network-error-reason e)) (newline)))
  (tcp-connect "127.0.0.1" 1))
```

TLS is the same shape with its own module and condition type:

```scheme
(require core.tls)
(if (tls-available?)
    (call-with-tls-client "example.org" 443
      (lambda (session)
        (tls-write-all! session (string->utf8 "GET / HTTP/1.1\r\n\r\n"))
        (display (tls-read session 4096))))
    (error "this build carries no TLS"))
```

On top of sockets: an HTTP/1.1 client (`http-request`) and a non-blocking
HTTP/1.1 server on the portable event loop (`http-server-create`,
`http-server-accept`, `http-server-respond`), with the pure-Scheme request
parser and router in `core.http_server`; WebSocket with RFC-validated framing
(`websocket-connect`, `websocket-send`, `websocket-receive`); and bounded
Server-Sent Events streaming where every stream takes an admission ticket and
carries its own deadline (`call-with-http-sse-stream`, `sse-admit!`,
`sse-send!`, `sse-finish!`).

Durability and distribution come with it: `core.memory_store` writes through a
write-ahead log and commits a checkpoint atomically (a commit lands whole or
not at all), socket collectives reduce in rank order so the same inputs give
the same bits on every run, and subprocesses run confined under Darwin
Seatbelt or Linux seccomp with Landlock.

See [API_REFERENCE.md](API_REFERENCE.md) for the full procedure tables.

---

## Mathematics Programme

*(v1.4.0-connection)* Eshkol states mathematics the way a mathematician states it (a site, a sheaf, a topos, a ring) and decides each claim exactly through enumeration and exact linear algebra rather than sampling.

- `core.sheaf`: sites, sieves, Grothendieck topologies, sheaf cohomology by
  Cech descent, cellular and condensed sheaves, probability sheaves
- `core.topos`: the internal language of a presheaf topos, decided by
  Kripke–Joyal forcing and cross-checked against the subobject classifier
- `core.ring`: a ring is a value, so one program evaluated over integers,
  rationals, binary64, modular arithmetic, Taylor jets, polynomial rings or
  group rings is the same proof run at different points
- `core.category`, `core.simplicial`, `core.homological`: finite category
  theory, Kan extensions, simplicial sets, chain complexes, homology with
  torsion
- `core.theory`: functional analysis, motives and Grothendieck–Riemann–Roch,
  stacks and derivators, six operations, Hodge theory, Lie and algebraic
  groups, integrable systems, measure theory and Markov disintegration,
  operator algebras, stochastic calculus
- `core.exact_linalg` and friends: exact-rational affine solution families
  and Gröbner bases, so a linear answer is a family, not a rounded point
- `core.sblc`: Stochastic Binary Lambda Calculus: an exact prior over
  programs, with every term's weight exactly `1/2^length`
- `core.blc_link`: Verified Binary Lambda Calculus module linking and packed
  byte framing (`blc-closed?`, `blc-link`, `blc8-pack`, `blc8-read-frame`,
  `blc8-artifact`, `blc8-link`), matching the Lean 4 specification in
  `verification/blc-link`:

```scheme
(require core.blc)
(require core.blc_link)

(define id (blc-lam (blc-var 1)))
(define packed (blc8-pack id))
(define linked (blc8-link packed packed))
(display (blc-closed? (blc8-artifact linked))) (newline)  ;; -> #t
```

A reader's guide is in [guide/MATHEMATICS.md](guide/MATHEMATICS.md). The 395 top-level theorems across 12 standalone proof files are machine-checked in Lean 4.12.0 in CI with 0 `sorry` and 0 custom axioms. These are replayed independently (ADR-0061, ADR-0063).

---

## Why Eshkol?

### For Machine Learning Researchers

- **First-class autodiff**: No library imports, no tape management
- **Vector calculus operators**: Built-in gradient, jacobian, hessian, divergence, curl, laplacian
- **Native performance**: LLVM compilation, no interpreter overhead
- **GPU acceleration**: Automatic dispatch to fastest available hardware
- **Active inference**: Built-in consciousness engine for cognitive modelling

### For Scientific Computing

- **Exact arithmetic**: Full numeric tower -- bignums, rationals, complex numbers
- **Matrix operations**: Comprehensive linear algebra with hardware acceleration
- **Signal processing**: Built-in FFT, filters, windowing
- **Math library**: Integration, root finding, eigenvalues, ODE solvers

### For Real-Time Systems

- **No GC pauses**: Arena allocation with deterministic cleanup
- **Predictable latency**: No stop-the-world garbage collection
- **Efficient memory**: 16-byte aligned tagged values
- **Parallel primitives**: Built-in concurrent execution

### For Functional Programming Enthusiasts

- **Scheme heritage**: Familiar S-expression syntax, R7RS compatible
- **First-class functions**: Closures with proper lexical scoping
- **First-class continuations**: call/cc, dynamic-wind, guard/raise
- **Homoiconicity**: Code as data, metaprogramming ready
- **Interactive development**: Full-featured REPL with JIT

### For Systems Programmers

- **C FFI**: Direct foreign function calls
- **LLVM backend**: Native code generation
- **Library mode**: Compile as shared libraries
- **Low-level control**: Arena memory, no hidden allocations
- **WebAssembly**: Compile to WASM for browser deployment

### For AI Researchers

- **Logic programming**: Unification, knowledge bases, query
- **Probabilistic reasoning**: Factor graphs, belief propagation
- **Active inference**: Free energy minimisation, expected free energy for action selection
- **Global workspace**: Cognitive architecture with softmax competition

---

## Comparison with Alternatives

| Feature | Eshkol | PyTorch | JAX | Julia | TensorFlow |
|---------|--------|---------|-----|-------|------------|
| **Syntax** | Scheme | Python | Python | Julia | Python |
| **Compilation** | AOT/JIT/WASM | JIT | JIT | JIT | Graph |
| **Autodiff** | Built-in | Library | Library | Library | Library |
| **Vector Calculus** | Built-in | Manual | Manual | Manual | Manual |
| **GC** | None | Yes | Yes | Yes | Yes |
| **Homoiconicity** | Yes | No | No | No | No |
| **Closures** | Native | Limited | Limited | Native | No |
| **Exact Arithmetic** | Full tower | No | No | Partial | No |
| **GPU Auto-dispatch** | Yes | Manual | Manual | Manual | Manual |
| **Logic Programming** | Built-in | No | No | No | No |
| **Continuations** | First-class | No | No | No | No |
| **Signal Processing** | Built-in | torchaudio | No | Library | tf.signal |

---

## Roadmap

- [x] Core language implementation
- [x] LLVM code generation
- [x] Automatic differentiation (3 modes)
- [x] Vector calculus operators
- [x] Interactive REPL with JIT
- [x] Standard library
- [x] Math library
- [x] Exact arithmetic (bignums, rationals)
- [x] Complex numbers
- [x] First-class continuations (call/cc, dynamic-wind, guard/raise)
- [x] GPU acceleration (Metal/CUDA) -- automatic hardware dispatch
- [x] Logic programming and knowledge bases
- [x] Active inference consciousness engine
- [x] Signal processing (FFT, filters, windows)
- [x] Parallel primitives (parallel-map, future/force)
- [x] WebAssembly compilation target
- [x] LSP server for IDE integration
- [x] Package manager (eshkol-pkg)
- [x] Networking: TCP/UDP and Unix domain sockets, TLS, HTTP/1.1 client and
      server, WebSocket, Server-Sent Events (v1.4.0-connection)
- [x] Durable persistence: write-ahead log with atomic checkpoint commit
      (v1.4.0-connection)
- [x] Linear resource accounting under `--strict-resources` (v1.4.0-connection)
- [x] Deterministic socket collectives and sandboxed subprocesses
      (v1.4.0-connection)
- [x] Mathematics programme with machine-checked proofs (v1.4.0-connection)
- [ ] Distributed computing (multi-node, beyond single-host collectives)
- [ ] Debugger (step/break/inspect)

---

## Getting Involved

- **Repository**: https://github.com/tsotchke/eshkol
- **Issues**: Report problems, request features
- **Pull Requests**: Contributions welcome

---

## License

MIT License - Copyright (C) tsotchke

---
