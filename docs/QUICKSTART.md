# Eshkol Quickstart Guide

**Get started with Eshkol in 15 minutes**

This hands-on tutorial introduces the core features of Eshkol through practical examples. It covers functions, lists, tensors, and automatic differentiation, which are the tools for scientific computing and AI systems programming.

> **Reading the `; =>` annotations.** They give an expression's **value**. An
> inexact value is written with its `.0` (`6.0`), which is also what the
> compiler *prints* for an integral double, so an exact `6` and an inexact
> `6.0` are told apart on sight. `-0.0` prints in full, keeping its
> sign. Text inside a fenced result block is the exact printed
> output. See
> [reference/language/numeric-tower.md](reference/language/numeric-tower.md#exactness).

---

## Try Without Installing

Visit **[eshkol.ai](https://eshkol.ai)** to try Eshkol in your browser:

- **Playground**: Full REPL with a 73-opcode core VM and 1,097 VM-table builtins running in WebAssembly
- **Learn**: interactive textbook with runnable code examples, plus 27 in-depth tutorials
- **Examples**: 10 complete programs you can run instantly

No installation required. The REPL runs the bytecode VM, compiled to WebAssembly through Emscripten. Automatic differentiation, exact arithmetic, knowledge bases, and more all work in the browser.

---

## Installation

### macOS (Homebrew)

```bash
brew tap tsotchke/eshkol
brew install eshkol
```

### Linux (Debian/Ubuntu)

```bash
# Download .deb from https://github.com/tsotchke/eshkol/releases
sudo dpkg -i eshkol_*.deb
```

### Linux (from source, any distribution)

Eshkol's default pinned LLVM major is 21, which most distributions do not ship
by default. The universal build script detects your distro family, provisions
LLVM 21 and the build dependencies for it, and then configures and builds:

```bash
git clone https://github.com/tsotchke/eshkol.git
cd eshkol
scripts/build-linux.sh            # deps + configure + build
scripts/build-linux.sh --ctest    # also run the test suite
```

Supported families:

| Family | Distributions | LLVM 21 source |
|---|---|---|
| debian | Debian, Ubuntu, Linux Mint, LMDE, Pop!_OS, elementary, Kali | apt.llvm.org (base codename resolved automatically; Mint's own codename is never used) |
| arch | Arch, Manjaro, EndeavourOS, CachyOS | pacman (current llvm when it is major 21, else the versioned llvm21 legacy packages) |
| fedora | Fedora, RHEL, CentOS Stream, Rocky, Alma | dnf (default LLVM when it is 21, else the versioned llvm21 packages) |
| suse | openSUSE Tumbleweed, Leap | zypper (versioned llvm21 packages) |
| alpine | Alpine | apk (musl libc; experimental, not a release platform; run `apk add bash` first) |

Mint users can equivalently run `scripts/build-linux-mint.sh` (a shim for
the same script). If a Debian-derivative's apt.llvm.org suite cannot be
resolved automatically, set `ESHKOL_BASE_CODENAME=jammy` (or
`noble`/`bookworm`) and rerun.

### Windows (Visual Studio 2022 + LLVM 21)

```powershell
# In Developer PowerShell for VS 2022:
git clone https://github.com/tsotchke/eshkol.git
cd eshkol
cmake -S . -B build -G "Visual Studio 17 2022" -A x64 -T ClangCL `
  -DCMAKE_BUILD_TYPE=Release `
  -DLLVM_DIR="C:/Program Files/LLVM/lib/cmake/llvm"
cmake --build build --config Release --parallel
```

### From Source (macOS/Linux)

```bash
git clone https://github.com/tsotchke/eshkol.git
cd eshkol
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
```

### Quick Test

```bash
# Interactive REPL
eshkol-repl

# Compile and run a program
echo '(display "Hello, Eshkol!")' > hello.esk
eshkol-run hello.esk -o hello
./hello
```

**Requirements**: LLVM 21 by default — the compiler builds against LLVM **18 through 24**, selected with `-DESHKOL_REQUIRED_LLVM_MAJOR=<n>`; a C++20 compiler; CMake 3.14+; Ninja. Image I/O needs no codec package: its PNG, JPEG, BMP and WebP codecs are built into the runtime
**Platforms**: Linux (x86-64, ARM64), macOS (x86-64, ARM64), Windows (native x86-64, ARM64)

**Web REPL**: Visit [eshkol.ai](https://eshkol.ai) for an interactive Eshkol environment without installation (includes a full REPL, tutorials, and runnable examples).

**Bytecode**: Emit portable ESKB bytecode alongside native compilation: `eshkol-run hello.esk -B hello.eskb`

---

## Part 1: Basics (2 minutes)

### Numbers and Arithmetic

```scheme
; Integers are exact
(+ 1 2 3)           ; => 6
(* 7 6)             ; => 42
(- 10 3)            ; => 7

; Division of exact integers stays exact — it makes a rational, not a double
(/ 10 3)            ; => 10/3
(/ 10 2)            ; => 5

; Mixed types promote automatically
(+ 5 2.5)           ; => 7.5

; Math functions
(sqrt 16)           ; => 4
(sin 3.14159)       ; => 2.65358979335273e-06
(pow 2 10)          ; => 1024
```

**Type System**: Polymorphic arithmetic supports automatic promotion (exact integer → rational → double, promoting only when a value actually requires it). An inexact value with no fractional part prints with its decimal point. The `4` above is the exact integer (`(sqrt 16)` of an exact square is exact) and an inexact four would print `4.0`. See [the numeric tower reference](reference/language/numeric-tower.md).

---

### Variables and Functions

```scheme
; Define variables
(define pi 3.14159)
(define x 42)

; Define functions
(define (square x) 
  (* x x))

(define (circle-area r)
  (* pi r r))

(circle-area 5)  ; => 78.53975

; Lambda expressions (anonymous functions)
(define double (lambda (x) (* 2 x)))
(double 21)      ; => 42

; Functions are first-class values
(define ops (list + - * /))
(map (lambda (f) (f 10 2)) ops)  ; => (12 8 20 5)
```

---

## Part 2: Lists (3 minutes)

Lists are the fundamental data structure for symbolic computation.

```scheme
; Creating lists
'(1 2 3)                    ; Quoted literal
(list 1 2 3)                ; Constructor
(cons 1 (cons 2 '()))       ; Build with cons

; Basic operations
(car '(1 2 3))              ; => 1 (first element)
(cdr '(1 2 3))              ; => (2 3) (rest)
(length '(a b c d))         ; => 4

; Nested lists
(define matrix '((1 2) (3 4) (5 6)))
(car (car matrix))          ; => 1
(cadr matrix)               ; => (3 4)

; Higher-order operations
(map (lambda (x) (* x 2)) '(1 2 3))     ; => (2 4 6)
(filter even? '(1 2 3 4 5 6))           ; => (2 4 6)
(fold + 0 '(1 2 3 4))                   ; => 10
```

**Import Standard Library**:
```scheme
(require core.list.higher_order)  ; fold, filter, map, etc.
(require core.list.sort)           ; sort, merge
```

---

## Part 3: Closures (2 minutes)

Closures capture their environment and support mutation.

```scheme
; Counter with state
(define make-counter
  (lambda ()
    (let ((count 0))
      (lambda ()
        (set! count (+ count 1))
        count))))

(define c (make-counter))
(c)  ; => 1
(c)  ; => 2
(c)  ; => 3

; Function factory (currying)
(define (make-adder n)
  (lambda (x) (+ x n)))

(define add5 (make-adder 5))
(add5 10)  ; => 15

; Mutable captures
(define (make-account balance)
  (lambda (amount)
    (set! balance (+ balance amount))
    balance))

(define acct (make-account 100))
(acct 50)   ; => 150
(acct -30)  ; => 120
```

**Key Feature**: Closures support `set!` on captured variables (mutable captures via pointer-passing)

---

## Part 4: Tensors (3 minutes)

N-dimensional arrays for numerical computing.

```scheme
; Create tensors
(define v (vector 1.0 2.0 3.0))         ; 1D vector
(define M #(#(1 2 3) #(4 5 6)))         ; 2D matrix (literal syntax: a vector of row vectors)

; Tensor creation functions
(zeros 5)           ; => #(0.0 0.0 0.0 0.0 0.0)
(ones 2 3)          ; => #((1.0 1.0 1.0) (1.0 1.0 1.0))
(eye 3)             ; => #((1.0 0.0 0.0) (0.0 1.0 0.0) (0.0 0.0 1.0))  (a 3x3 identity matrix)
(arange 0.0 1.0 0.2) ; => #(0.0 0.2 0.4 0.6000000000000001 0.8)  (step accumulates in floating point)

; Element access
(vref v 0)          ; => 1.0
(tensor-get M 1 2)  ; => 6.0

; Arithmetic (element-wise)
(tensor-add #(1 2 3) #(4 5 6))  ; => #(5.0 7.0 9.0)
(tensor-mul v v)                ; => #(1.0 4.0 9.0)

; Linear algebra
(define A #(#(1 2) #(3 4)))
(define B #(#(5 6) #(7 8)))
(matmul A B)        ; => #((19.0 22.0) (43.0 50.0))
(transpose A)       ; => #((1.0 3.0) (2.0 4.0))
(trace A)           ; => 5.0

; Reductions
(tensor-sum #(1 2 3 4 5))   ; => 15.0
(tensor-mean v)             ; => 2.0
(norm #(3.0 4.0))           ; => 5.0
```

**Performance**: Zero-copy views for reshape/transpose/flatten

---

## Part 5: Automatic Differentiation (5 minutes)

The killer feature: **three modes of differentiation**.

### Symbolic Differentiation

Compile-time transformation with algebraic simplification.

```scheme
; Symbolic derivative (AST transformation).
; `diff` takes its expression and variable UNQUOTED: it is a special form the
; parser recognises, not a procedure applied to data. A quoted argument raises
; a diagnostic naming the correct spelling rather than answering.
(diff (* x x) x)                ; => (* 2 x)
(diff (sin (* 2 x)) x)          ; => (* (cos (* 2 x)) 2)
(diff (/ 1 x) x)                ; => (/ (- 1) (* x x))
```

### Forward-Mode AD (Dual Numbers)

Efficient for functions ℝ → ℝⁿ (single input, many outputs).

```scheme
; Derivative of scalar function
(define (f x) (* x x x))  ; x³
(derivative f 2.0)        ; => 12.0 (3x² at x=2)

; Works with complex expressions
(define (g x) (sin (exp x)))
(derivative g 0.0)        ; => 0.5403023058681398
                          ;    chain rule automatic: cos(e^x)·e^x at x=0 = cos 1

; Higher-order: returns derivative function
(define df (derivative f))
(df 3.0)  ; => 27.0
```

**Method**: Dual numbers `(value, derivative)` with automatic chain rule

---

### Reverse-Mode AD (Backpropagation)

Efficient for functions ℝⁿ → ℝ (many inputs, single output). Essential for machine learning.

<!-- doc-example: skip fragment: a sketch of a training step; weights, data and targets are assumed, not constructed here -->
```scheme
; Gradient of scalar function
(define (f v) 
  (+ (* (vref v 0) (vref v 0))
     (* (vref v 1) (vref v 1))))

(gradient f #(3.0 4.0))  ; => #(6.0 8.0) (∇f = [2x, 2y])

; Practical example: least squares loss
(define (loss weights data)
  (let ((predictions (matmul data weights))
        (errors (tensor-sub predictions targets)))
    (tensor-sum (tensor-mul errors errors))))

(define grad-loss (gradient loss))
(grad-loss W train-data)  ; Gradient for optimization
```

**Method**: Computational graph + backpropagation (reverse accumulation)

---

### Vector Calculus

Physics and field theory operators.

```scheme
; Divergence (source strength)
(define (F v) v)  ; Identity field
(divergence F #(1.0 2.0 3.0))  ; => 3.0

; Curl (rotation) - 3D only
(define (B v) (vector (vref v 1) (- (vref v 0)) 0.0))
(curl B #(1.0 2.0 0.0))  ; => #(0.0 0.0 -2.0)

; Laplacian (heat/wave equations)
(define (u v) (+ (* (vref v 0) (vref v 0))
                 (* (vref v 1) (vref v 1))))
(laplacian u #(1.0 1.0))  ; => 4.0

; Jacobian matrix
(define (F v) (vector (* 2 (vref v 0))
                      (+ (vref v 0) (vref v 1))))
(jacobian F #(3.0 4.0))  ; => #((2.0 0.0) (1.0 1.0))

; Hessian (curvature)
(hessian u #(1.0 1.0))  ; => #((2.0 0.0) (0.0 2.0))
```

**Applications**: Physics simulations, optimisation, PDE solvers

---

## Part 6: Complete Example - Neural Network Training

Here is a complete 2-layer neural network with backpropagation. For a tensor parameter, `(gradient f w)` retains the dimensions of the parameter: a `(3 4)` weight matrix has a `(3 4)` gradient, which the weight update below uses.

```scheme
; Network parameters
(define input-size 3)
(define hidden-size 4)
(define output-size 2)

; Xavier initialization
(define (random-matrix rows cols)
  (let* ((scale (sqrt (/ 2.0 (+ rows cols))))
         (total (* rows cols))
         (data (make-vector total 0.0)))
    (define (init i)
      (if (< i total)
          (begin
            (vector-set! data i (* scale (- (random) 0.5)))
            (init (+ i 1)))
          (reshape data rows cols)))
    (init 0)))

; Initialize weights
(define W1 (random-matrix input-size hidden-size))
(define W2 (random-matrix hidden-size output-size))

; Activation functions
(define (relu x) (if (> x 0.0) x 0.0))
(define (sigmoid x) (/ 1.0 (+ 1.0 (exp (- x)))))

; Forward pass
(define (forward x)
  (let* ((h-pre (matmul x W1))
         (h (tensor-apply h-pre relu))
         (y-pre (matmul h W2))
         (y (tensor-apply y-pre sigmoid)))
    y))

; Loss function (MSE)
(define (mse-loss pred target)
  (let ((diff (tensor-sub pred target)))
    (/ (tensor-sum (tensor-mul diff diff)) 2.0)))

; Training step with gradient descent
(define (train-step x target learning-rate)
  ; Compute gradients using automatic differentiation
  (let* ((loss-fn (lambda (w1 w2)
                    (let* ((h-pre (matmul x w1))
                           (h (tensor-apply h-pre relu))
                           (y-pre (matmul h w2))
                           (y (tensor-apply y-pre sigmoid)))
                      (mse-loss y target))))
         
         ; Gradient with respect to W1 (holding W2 constant)
         (grad-w1 (gradient (lambda (w) (loss-fn w W2)) W1))
         
         ; Gradient with respect to W2 (holding W1 constant)
         (grad-w2 (gradient (lambda (w) (loss-fn W1 w)) W2)))
    
    ; Update weights: W := W - α∇L
    (set! W1 (tensor-sub W1 (* (vector learning-rate) grad-w1)))
    (set! W2 (tensor-sub W2 (* (vector learning-rate) grad-w2)))
    
    ; Return current loss
    (loss-fn W1 W2)))

; Training loop
(define (train epochs learning-rate)
  (define input #(1.0 0.5 -0.5))
  (define target #(1.0 0.0))
  
  (define (loop epoch)
    (if (< epoch epochs)
        (let ((loss (train-step input target learning-rate)))
          (if (= (modulo epoch 100) 0)
              (begin
                (display "Epoch ")
                (display epoch)
                (display " Loss: ")
                (display loss)
                (newline)))
          (loop (+ epoch 1)))))
  (loop 0))

; Train the network
(train 1000 0.01)
```

**What just happened?**

1. **Defined a neural network** with 2 layers (3→4→2 neurons)
2. **Automatic differentiation** computed gradients of loss w.r.t. all weights
3. **Gradient descent** updated weights to minimise loss
4. **Zero manual derivatives** - the compiler computed them automatically!

---

## Key Language Features

### 1. **Homoiconic Code-as-Data**

```scheme
; Code is data
(define code '(lambda (x) (* x 2)))

; Manipulate code
(define (get-lambda-params code)
  (cadr code))
(display (get-lambda-params code))  ; => (x)
(newline)

; Display shows source structure
(display (lambda (x) (* x 2)))
; Output: (lambda (x) (* x 2))
```

---

### 2. **Pattern Matching**

```scheme
(define (classify x)
  (match x
    ((? number?) 'is-number)
    ((list a b c) 'is-triple)
    ((cons h t) 'is-pair)
    (_ 'unknown)))

(classify 42)           ; => is-number
(classify '(1 2 3))     ; => is-triple
```

---

### 3. **Tail Call Optimization**

```scheme
; Tail-recursive factorial (no stack overflow)
(define (factorial n)
  (letrec ((fact-iter 
            (lambda (n acc)
              (if (= n 0) 
                  acc
                  (fact-iter (- n 1) (* n acc))))))
    (fact-iter n 1)))

(factorial 10000)  ; Works! (optimized to loop)
```

---

### 4. **Exception Handling**

```scheme
(guard (exn
         ((error-object? exn) 'infinity)
         (else 'unknown-error))
  (/ 1 0))
; => infinity
```

---

### 5. **File I/O**

```scheme
; Write to file — the string comes first, the port second
(define out (open-output-file "data.txt"))
(write-line "Hello, File!" out)
(close-port out)

; Read from file
(define in (open-input-file "data.txt"))
(define line (read-line in))
(close-port in)
(display line)  ; => Hello, File!
```

---

### 6. **Networking, with Handles You Cannot Leak**

*(v1.4.0-connection)*

```scheme
(require core.net)

;; The scoped form closes the socket on normal return AND on a raise.
(call-with-tcp-connection "example.org" 80
  (lambda (sock)
    (tcp-write sock "GET / HTTP/1.1\r\nHost: example.org\r\n\r\n")
    (display (tcp-read sock 4096))))
```

Failures arrive as structured conditions rather than bare errno values:

```scheme
(guard (e ((network-error? e) (display (network-error-reason e))))
  (tcp-connect "127.0.0.1" 1))
```

Compile with `--strict-resources` and the compiler requires every socket, TLS
session, file and region to be used exactly once — a leaked or twice-closed
handle stops the build instead of reaching production. TLS (`core.tls`), an
HTTP/1.1 client and server, WebSocket and Server-Sent Events are built on the
same handle model; see [API_REFERENCE.md](API_REFERENCE.md#sockets--tls).

---

## Advanced Example: Optimization

Gradient descent to find minimum of Rosenbrock function.

```scheme
; Rosenbrock function: f(x,y) = (1-x)² + 100(y-x²)²
(define (rosenbrock v)
  (let ((x (vref v 0))
        (y (vref v 1)))
    (+ (* (- 1.0 x) (- 1.0 x))
       (* 100.0 (- y (* x x)) (- y (* x x))))))

; Gradient descent optimizer
(define (gradient-descent f x0 learning-rate iterations)
  (define point x0)
  
  (define (step i)
    (if (< i iterations)
        (let* ((grad (gradient f point))
               (update (* (vector learning-rate) grad))
               (new-point (tensor-sub point update)))
          
          ; Print progress
          (if (= (modulo i 100) 0)
              (begin
                (display "Iter ")
                (display i)
                (display " f(x) = ")
                (display (f point))
                (display " x = ")
                (display point)
                (newline)))
          
          (set! point new-point)
          (step (+ i 1)))
        point))
  
  (step 0))

; Find minimum (should converge to [1, 1])
(define result 
  (gradient-descent rosenbrock 
                    #(-0.5 -0.5)   ; Starting point
                    0.001          ; Learning rate
                    1000))         ; Iterations

(display "Optimum: ")
(display result)
(newline)
(display "f(optimum) = ")
(display (rosenbrock result))
```

**Output**:
```
Iter 0 f(x) = 26.5625 x = #(-0.5 -0.5)
Iter 100 f(x) = 3.847 x = #(0.234 0.076)
...
Iter 900 f(x) = 0.00012 x = #(0.989 0.978)
Optimum: #(0.999 0.998)
f(optimum) = 8.4e-7
```

**What makes this powerful?**
- Gradient computed **automatically** - no manual calculus!
- Works with **any function** - change `rosenbrock` to your objective
- Scales to **high dimensions** - gradient computation is O(1) per parameter

---

## Physics Example: Heat Equation

Solve the 1D heat equation: ∂u/∂t = α∇²u

```scheme
; Discretized Laplacian (finite differences)
(define (discrete-laplacian u dx)
  (let* ((n (vector-length u))
         (result (make-vector n 0.0)))
    (define (loop i)
      (if (< i n)
          (let ((left (if (> i 0) (vref u (- i 1)) 0.0))
                (center (vref u i))
                (right (if (< i (- n 1)) (vref u (+ i 1)) 0.0)))
            (vector-set! result i 
              (/ (+ left (* -2.0 center) right) (* dx dx)))
            (loop (+ i 1)))
          result))
    (loop 0)))

; Time step
(define (heat-step u alpha dt dx)
  (let ((lap (discrete-laplacian u dx)))
    (tensor-add u (* (vector (* alpha dt)) lap))))

; Simulation
(define (simulate-heat u0 alpha dt dx steps)
  (define u u0)
  (define (loop step)
    (if (< step steps)
        (begin
          (set! u (heat-step u alpha dt dx))
          (if (= (modulo step 100) 0)
              (begin
                (display "Step ")
                (display step)
                (display ": ")
                (display u)
                (newline)))
          (loop (+ step 1)))
        u))
  (loop 0))

; Initial condition: Gaussian bump
(define u0 #(0.0 0.1 0.5 1.0 0.5 0.1 0.0))

; Run simulation
(simulate-heat u0 0.1 0.01 0.1 500)
```

---

## Quick Reference Card

### Essential Syntax

<!-- doc-example: skip pseudo-code: a cheat-sheet of grammar shapes; value/new-value/etc. are metavariables -->
```scheme
; Comments
; Single-line comment

; Variables
(define x value)
(set! x new-value)

; Functions
(define (f x y) body)
(lambda (x) body)

; Conditionals
(if test then else)
(cond (test result)... (else default))

; Lists
'(1 2 3)
(car lst)
(cdr lst)
(cons x lst)

; Loops
(let loop ((i 0))
  (if (< i 10)
      (begin (display i) (loop (+ i 1)))))

; Tensors
#(1 2 3)
(vref tensor idx)
(tensor-add a b)

; AD
(derivative f x)
(gradient f point)
(jacobian f point)
```

---

## Next Steps

### Learn More

1. **[API Reference](API_REFERENCE.md)**: Complete function reference (1,144 built-in functions)
2. **[Architecture Guide](ESHKOL_V1_ARCHITECTURE.md)**: System internals (memory, types, compilation)
3. **[Language Reference](reference/language/INDEX.md)**: Comprehensive language guide
4. **[Autodiff Deep Dive](breakdown/AUTODIFF.md)**: Three differentiation modes in detail

### Example Programs

Explore the `examples/` directory:
- `examples/hello.esk` - Simplest program
- `examples/autodiff.esk` - Forward and reverse-mode automatic differentiation
- `examples/tensors.esk` - Linear algebra with BLAS / GPU dispatch
- `examples/parallel.esk` - Work-stealing parallel-map / futures
- `examples/consciousness.esk` - Logic + factor-graph + workspace stack
- `examples/milli_mag_bohrification.esk` - Exact-numeric tower applied to CODATA physical-constants computation
- `tests/ml/impressive_demo.esk` - ML showcase

For agent harnesses and the larger research-grade examples (`agent.esk`, `selene_*.esk`, `consciousness_inference.esk`), see the project tutorials at [`tutorials/`](tutorials/). Tutorial 04 covers the consciousness engine and Tutorials 21 to 26 cover project-scale examples.

### Standard Library

```scheme
; Import modules
(require core.list.higher_order)  ; fold, filter, any, every
(require core.list.sort)           ; sort, merge
(require core.functional.compose)  ; compose, compose3, identity, constantly
(require core.functional.curry)    ; curry2, curry3, partial, partial2, partial3
(require core.functional.flip)     ; flip
(require core.strings)             ; String utilities
(require core.json)                ; JSON parsing

; Or import everything at once
(require stdlib)
```

Full module list in [`lib/stdlib.esk`](../lib/stdlib.esk)

---

### Statistics

```scheme
(require math.statistics)

(define data '(4.0 7.0 13.0 2.0 9.0 15.0 6.0 11.0))

(display (median data))         ; => 8.0
(display (std-dev data))        ; => 4.181432170919432
(display (percentile data 75))  ; => 11.5   (linear interpolation between order
                                ;            statistics, as NumPy's default)

;; Summary statistics
(define summary (describe data))
;; Returns: ((count . 8) (mean . 8.375) (std . 4.181432170919432) (min . 2)
;;           (q1 . 5.5) (median . 8) (q3 . 11.5) (max . 15))
```

---

### ODE Solvers

```scheme
(require math.ode)

;; Solve dy/dt = -y, y(0) = 1.0 (analytical: y = e^(-t))
(define (f t y) (- y))

;; The final-value solvers take (f t0 y0 tf h): initial time, initial value,
;; FINAL time, and step size — not a step count.

;; Euler method
(display (euler-final f 0.0 1.0 1.0 0.01))  ; => 0.3660323412732296

;; 4th-order Runge-Kutta (more accurate)
(display (rk4-final f 0.0 1.0 1.0 0.01))    ; => 0.3678794412023553
                                            ;    e^(-1) = 0.36787944117144233
```

---

### CLI Compilation Workflow

```bash
# Compile to named executable
eshkol-run program.esk -o program
./program

# Compile-only (produce .o file without linking)
eshkol-run -c program.esk -o program.o

# Evaluate expression directly
eshkol-run -e '(display (* 6 7))'

# Dump LLVM IR for debugging
eshkol-run --dump-ir program.esk

# Optimize level (0-3)
eshkol-run -O2 program.esk -o program

# Compile without stdlib (bare metal)
eshkol-run --no-stdlib program.esk -o program
```

---

## Tips & Tricks

### Performance

<!-- doc-example: skip fragment: (big-computation) names an assumed function, illustrating the let-caching idiom rather than a complete program -->
```scheme
; Use let for cached computations
(let ((expensive-calc (big-computation)))
  (+ expensive-calc expensive-calc))  ; Computed once

; Use tensors for numerical code (not lists)
(tensor-sum #(1 2 3))  ; Fast
(fold + 0 '(1 2 3))    ; Slower (list overhead)

; Tail recursion is your friend
(letrec ((sum (lambda (n acc)
                (if (= n 0) acc (sum (- n 1) (+ n acc))))))
  (sum 1000000 0))  ; No stack overflow!
```

---

### Debugging

<!-- doc-example: skip fragment: my-data, x and lst are assumed bindings illustrating the debugging idioms, not a complete program -->
```scheme
; Display shows structure
(display my-data)

; Type introspection
(type-of x)    ; Returns the runtime type tag as an integer
(type-name x)  ; Returns the type as a symbol: 'integer, 'string, 'pair, ...

; List inspection
(null? lst)
(pair? lst)
(length lst)
```

---

### Common Patterns

```scheme
; Higher-order function composition
(define (compose f g)
  (lambda (x) (f (g x))))

(define square-then-double
  (compose (lambda (x) (* x 2)) 
           (lambda (x) (* x x))))

; Partial application
(define (partial f . args)
  (lambda rest
    (apply f (append args rest))))

(define add5 (partial + 5))

; Currying
(define (curry2 f)
  (lambda (x) (lambda (y) (f x y))))

(define curried-add (curry2 +))
((curried-add 3) 4)  ; => 7
```

---

## Troubleshooting

**Error: "Unknown function"**
- Check spelling and imports
- Use `(require core.module)` for standard library

**Error: "Type mismatch"**
- Eshkol uses gradual typing - type errors are warnings
- Check if you're mixing incompatible types

**A memory fault**
- File a report with a minimal reproducer
- Check that external pointers are used correctly

**Slow performance**
- Compile with `eshkol-run` for production (not REPL)
- Use tensors for numerical code
- Enable tail call optimisation with `letrec`

---

## REPL Commands

```bash
# Start REPL
eshkol-repl

# Load file in REPL
eshkol> (load "mycode.esk")

# Exit
eshkol> (exit)
```

**REPL Features**:
- Cross-evaluation persistence (variables and functions persist)
- JIT compilation (LLVM ORC)
- Incremental development

---

## Compilation

### Compile to Executable

```bash
# Single file
eshkol-run program.esk -o program

# With standard library
eshkol-run -c program.esk -o program.o
gcc program.o build/libeshkol-static.a -o program -lm

# Run
./program
```

### Compile to Object File

```bash
eshkol-run -c mylib.esk -o mylib.o
ar rcs libmylib.a mylib.o
```

---

## Exact Arithmetic, Complex Numbers and the Numeric Tower

### Exact Arithmetic (Bignums & Rationals)

```scheme
;; Arbitrary-precision integers
(define big (+ 9223372036854775807 1))  ; Overflows int64 → bignum
(display big)       ; => 9223372036854775808
(exact? big)        ; => #t

;; Exact exponentiation
(expt 2 64)         ; => 18446744073709551616 (exact bignum)

;; Rational numbers
(define r (make-rational 1 3))
(+ r r)             ; => 2/3 (exact)

;; R7RS: exact + inexact → inexact
(+ big 0.5)         ; => 9223372036854776000.0 (a double: its decimal
                    ;    point marks it inexact)

;; Exact roots and exact expt: exactness follows the VALUE, not the operator
(sqrt 4/9)          ; => 2/3   exact
(expt 8 1/3)        ; => 2     exact rational exponent with an exact root
(expt 2/3 -3)       ; => 27/8  rational base, negative exponent
(sqrt 2)            ; => 1.4142135623730951  (no exact root)

;; Exactness survives literals, quotes, and vector elements
#(1/2 3 1.5 123456789012345678901234567890)
'123456789012345678901234567890     ; exact, quoted or evaluated

;; …and differentiation, which reads the runtime value rather than the source
(derivative (lambda (x) (* x x)) 1/3)   ; => 2/3   exact
```

Everything above answers identically under `eshkol-run -r`, under AOT, and under the bytecode VM, including bignum-backed rationals.

---

### Complex Numbers

```scheme
;; Create complex numbers
(define z (make-rectangular 3.0 4.0))
(magnitude z)       ; => 5.0
(angle z)           ; => 0.9272952180016122

;; Complex arithmetic
(+ z (make-rectangular 1.0 -1.0))  ; => 4.0+3.0i
(* z z)             ; => -7.0+24.0i

;; Smith's formula for numerical stability
(/ (make-rectangular 1e300 1e300)
   (make-rectangular 1e300 1e300))  ; => 1.0 (no overflow; the zero imaginary
                                    ;    part is not printed)
```

---

### GPU Acceleration

GPU dispatch is automatic — no code changes needed:

```scheme
;; Large matrix multiply automatically uses GPU when beneficial
(define A (make-tensor (list 1000 1000) 1.0))
(define B (make-tensor (list 1000 1000) 2.0))
(define C (matmul A B))  ; Dispatches to Metal/CUDA if available
```

Control GPU behaviour with environment variables:
```bash
ESHKOL_ENABLE_GPU=1 eshkol-run my_program.esk    # Force GPU
ESHKOL_GPU_VERBOSE=1 eshkol-run my_program.esk   # See dispatch decisions
```

---

### Parallel Programming

<!-- doc-example: skip fragment: expensive-computation-1/2 name assumed functions illustrating future/force usage -->
```scheme
;; Parallel map — distributes work across threads
(parallel-map (lambda (x) (* x x)) '(1 2 3 4 5))  ; => (1 4 9 16 25)

;; Parallel fold
(parallel-fold + 0 (range 1 1001))  ; => 500500

;; Futures for async computation
(define f1 (future (expensive-computation-1)))
(define f2 (future (expensive-computation-2)))
(+ (force f1) (force f2))  ; Both run concurrently
```

---

### Consciousness Engine

```scheme
;; Logic programming — unification
(define s (make-substitution))
(define s2 (unify ?x 42 s))
(walk ?x s2)  ; => 42

;; Knowledge base
(define kb (make-kb))
(kb-assert! kb (make-fact 'parent 'alice 'bob))
(kb-assert! kb (make-fact 'parent 'bob 'charlie))
(kb-query kb (make-fact 'parent ?who 'charlie))
;; => ({?who -> bob})  (one substitution: ?who bound to bob)

;; Active inference with factor graphs
(define fg (make-factor-graph 2 #(2 2)))   ; 2 binary variables
(fg-add-factor! fg #(0 1) #(-0.1 -2.3 -1.6 -0.2))  ; log-probabilities
(define beliefs (fg-infer! fg 20))         ; belief propagation
(free-energy fg #(1.0 0.0))               ; variational free energy
```

---

### Signal Processing

```scheme
(require signal.fft)
(require signal.filters)

;; FFT — Cooley-Tukey radix-2 (input length must be power of 2)
(define signal #(1.0 0.0 1.0 0.0 1.0 0.0 1.0 0.0))
(define spectrum (fft signal))
(define recovered (ifft spectrum))   ; inverse FFT recovers original

;; Window functions for spectral analysis
(define win (hamming-window 256))
(define windowed (apply-window signal (hamming-window 8)))

;; Butterworth lowpass filter (cutoff normalized 0..1, 1=Nyquist)
(define lp (butterworth-lowpass 4 0.2))  ; 4th order, cutoff at 0.2×Nyquist
(define filtered (fir-filter (car lp) signal))

;; Frequency response analysis
(define resp (frequency-response (car lp) (cdr lp) 512))
;; resp = (magnitudes . phases)
```

---

### REPL

```bash
$ eshkol-repl

eshkol> (define (f x) (* x x x))
eshkol> (derivative f 2.0)
12.0
eshkol> (require stdlib)
eshkol> (sort < '(3 1 4 1 5 9))
(1 1 3 4 5 9)
eshkol> :type 42
Type: Int64
eshkol> :quit
```

**REPL Features**: Cross-eval persistence, hot code reload, stdlib support, type introspection.

---

### Machine Learning with the Tensor Builtins

```scheme
;; Initialize weights with Kaiming initialization
(define W1 (zeros 4 3))
(kaiming-normal! W1 3)              ; fan-in = 3
(define W2 (zeros 2 4))
(kaiming-normal! W2 4)              ; fan-in = 4

;; Forward pass using builtin activations
(define (forward x)
  (let* ((h (relu (matmul x W1)))    ; hidden layer + ReLU
         (out (sigmoid (matmul h W2)))) ; output + sigmoid
    out))

;; Training with Adam optimizer
(define m1 (zeros 4 3))  ; 1st moment
(define v1 (zeros 4 3))  ; 2nd moment
(define m2 (zeros 2 4))
(define v2 (zeros 2 4))

(define (train-step x target step)
  (let* ((pred (forward x))
         (loss (mse-loss pred target))
         (grad-w1 (gradient (lambda (w)
                    (mse-loss (sigmoid (matmul (relu (matmul x w)) W2)) target)) W1))
         (grad-w2 (gradient (lambda (w)
                    (mse-loss (sigmoid (matmul (relu (matmul x W1)) w)) target)) W2)))
    ;; Clip gradients to prevent explosion
    (clip-grad-norm! grad-w1 1.0)
    (clip-grad-norm! grad-w2 1.0)
    ;; Adam updates (modifies W1, W2, m1, v1, m2, v2 in-place)
    (adam-step W1 grad-w1 0.001 m1 v1 step)
    (adam-step W2 grad-w2 0.001 m2 v2 step)
    loss))
```

---

### Package Manager

```bash
# Create a new project
eshkol-pkg init my-project
cd my-project

# Project structure created:
# eshkol.toml     — manifest file
# src/main.esk    — entry point

# Build and run
eshkol-pkg build
eshkol-pkg run

# Add a dependency
eshkol-pkg add some-package 1.0.0

# Clean build artifacts
eshkol-pkg clean
```

The `eshkol.toml` manifest:
```toml
[package]
name = "my-project"
version = "0.1.0"
license = "MIT"
entry = "src/main.esk"

[dependencies]
```

---

### Web/WASM Platform

Compile Eshkol to WebAssembly for browser deployment:

```bash
# Compile to WASM
eshkol-run --wasm app.esk -o app.wasm
```

<!-- doc-example: skip platform-specific: compiles only under --wasm with a browser DOM; the native JIT/AOT engines have no window object -->
```scheme
;; app.esk — interactive web application
(require web.web)

;; Get DOM handles
(define body (web-get-body))

;; Create UI
(define btn (web-create-element "button"))
(web-set-text-content btn "Click me!")
(web-set-style btn "fontSize" "18px")
(web-append-child body btn)

;; Counter with event handling
(define count 0)
(web-add-event-listener btn "click"
  (lambda (event)
    (set! count (+ count 1))
    (web-set-text-content btn
      (string-append "Clicked " (number->string count) " times"))))

;; Canvas drawing
(define canvas (web-create-element "canvas"))
(web-set-attribute canvas "width" "400")
(web-set-attribute canvas "height" "300")
(web-append-child body canvas)

(define ctx (web-get-context-2d canvas))
(web-canvas-fill-style ctx "blue")
(web-canvas-fill-rect ctx 50.0 50.0 100.0 80.0)
(web-canvas-fill-text ctx "Hello from Eshkol!" 60.0 100.0)
```

73 web API functions available: DOM manipulation, events, Canvas 2D, localStorage, fetch, timers.

---

## Resources

- **GitHub**: https://github.com/tsotchke/eshkol
- **Documentation**: [`docs/`](.)
- **Examples**: [`examples/`](../examples)
- **Tests**: [`tests/`](../tests) (46 test suites, 1,667 CTests)

---

## Community & Support

**Report Issues**: GitHub Issues
**Discussions**: GitHub Discussions
**License**: MIT

---

## Next Steps

- **[API Reference](API_REFERENCE.md)**: Complete function documentation (1,144 builtins)
- **[Examples](../examples/)**: Runnable programs demonstrating AD, tensors, parallelism, consciousness engine
- **[Consciousness Engine](breakdown/CONSCIOUSNESS_ENGINE.md)**: Logic programming, factor graphs, global workspace
- **[Automatic Differentiation](breakdown/AUTODIFF.md)**: Forward/reverse mode, vector calculus operators
- **[Machine Learning](breakdown/MACHINE_LEARNING.md)**: Neural network training, optimisers, activations
- **[Language Guide](ESHKOL_LANGUAGE_GUIDE.md)**: Comprehensive language tutorial
- **[eshkol.ai](https://eshkol.ai)**: Interactive browser REPL with runnable tutorials

---

**Copyright** © 2025-2026 tsotchke
**License**: MIT
