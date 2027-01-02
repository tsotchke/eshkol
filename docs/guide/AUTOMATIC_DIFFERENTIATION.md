# Automatic Differentiation in Eshkol

*A user guide to Taylor-tower automatic differentiation.*

Eshkol differentiates programs rather than formulas. `derivative`, `gradient`, `jacobian` and friends are **compiler primitives** (you write ordinary Scheme and the compiler emits the exact derivative alongside the value). There is no tracer, no graph-building DSL, and no separate "differentiable" dialect. The same `(* x x)` you evaluate is the one that gets differentiated.

What makes Eshkol's AD unusual:

- **Arbitrary order.** Not just first and second derivatives — the *n*-th
  derivative for any *n*, computed by truncated-Taylor recurrences that cost
  O(*n*²), never the 2ⁿ growth of nested dual numbers.
- **Exact when it can be.** Differentiate a polynomial or rational function at an exact point and the derivative returns as an exact `bignum` or `rational` with zero floating-point error. No double-only framework such as JAX, PyTorch, or Zygote provides this.
- **Validated when you need a guarantee.** Taylor models return a Taylor polynomial *plus an interval remainder* to give an enclosure of a function over a whole domain rather than a point estimate. Beneath the validated family of sampled remainders lies a **proof-backed** one, `core.ad.rigorous_interval` / `core.ad.rigorous_taylor_models`, whose every enclosure is derived rather than sampled. See [certified enclosures](../reference/stdlib/certified-enclosures.md).
- **A property of the language.** Derivatives flow through `if`/`cond`, loops, recursion, closures, and `map`/`fold`. They also pass through tensors (matmul/conv2d/activations) and the reverse tape. These derivatives nest without perturbation confusion.

This guide is example-driven. **Every snippet below was run with `./build/eshkol-run -r <file>` and the output shown is the real output** (no invented numbers). Snippets that `(require core.ad.*)` a library module were run with a library search path (`-L build`); this is noted where it applies. Nothing here needs the JIT run cache turned off. The cached (`-r`, AOT) and uncached (in-process JIT) routes are gated byte-identical. The design and proofs behind all of this live in [`docs/design/AD_TAYLOR_TOWER.md`](../design/AD_TAYLOR_TOWER.md).

---

## Table of contents

1. [The classic operators](#1-the-classic-operators)
2. [Arbitrary order — the tower](#2-arbitrary-order--the-tower)
3. [Exact coefficients (bignum & rational)](#3-exact-coefficients-bignum--rational)
4. [Multivariate mixed partials (GUW)](#4-multivariate-mixed-partials-guw)
5. [Tensor AD — towers of tensors](#5-tensor-ad--towers-of-tensors)
6. [Validated AD — Taylor models](#6-validated-ad--taylor-models)
7. [Sparse high-order — sparse Hessians](#7-sparse-high-order--sparse-hessians)
8. [Reverse mode & checkpointing](#8-reverse-mode--checkpointing)
9. [Differentiable control flow](#9-differentiable-control-flow)
10. [Tower numerics — ODEs, roots, inversion](#10-tower-numerics--odes-roots-inversion)
11. [Perturbation safety & how it works](#11-perturbation-safety--how-it-works)
12. [Differentiating through optimization and discrete solvers](#12-differentiating-through-optimization-and-discrete-solvers)
13. [API quick reference](#13-api-quick-reference)

---

## 1. The classic operators

These are the first-class AD builtins which are always available and need no `require`. They cover scalar derivatives, gradients, and the standard vector-calculus operators.

### `derivative` — ℝ → ℝ

```scheme
(display (derivative (lambda (x) (* x x)) 3.0)) (newline)

;; Called with just the function, it returns the derivative *function*:
(define df (derivative (lambda (x) (sin x))))
(display (df 0.0)) (newline)
```

Output:

```
6
1
```

`(derivative f x)` gives `f'(x)` directly; `(derivative f)` gives a new function
you can apply at many points.

### `gradient` — ℝⁿ → ℝ

```scheme
(define (f v) (+ (* (vector-ref v 0) (vector-ref v 0))
                 (* (vector-ref v 1) (vector-ref v 1))))
(display (gradient f #(2.0 3.0))) (newline)
```

Output:

```
#(4 6)
```

∇(x²+y²) = (2x, 2y) = (4, 6). `gradient` uses reverse mode, so the whole gradient costs one backward pass regardless of the input dimension. It is the right tool for scalar loss functions of many parameters.

### `jacobian` — ℝⁿ → ℝᵐ

```scheme
(define (f v) (vector (* 2 (vector-ref v 0))
                      (+ (vector-ref v 0) (vector-ref v 1))))
(display (jacobian f #(3.0 4.0))) (newline)
```

Output:

```
#((2 0) (1 1))
```

Row *i* is ∇fᵢ. Here f = (2x, x+y) so J = [[2,0],[1,1]].

### `hessian` — second derivatives, ℝⁿ → ℝ

```scheme
(define (f v) (+ (* (vector-ref v 0) (vector-ref v 0))
                 (* (vector-ref v 1) (vector-ref v 1))))
(display (hessian f #(1.0 1.0))) (newline)
```

Output:

```
#((2 0) (0 2))
```

### `divergence` and `curl`

```scheme
(define (F v) v)                                  ; identity field
(display (divergence F #(1.0 2.0 3.0))) (newline) ; ∇·F = 3

(define (G v) (vector (vector-ref v 1) (- (vector-ref v 0)) 0.0))
(display (curl G #(1.0 2.0 0.0))) (newline)       ; ∇×G
```

Output:

```
3
#(0 0 -2)
```

### `laplacian` and `directional-derivative`

```scheme
(define (f v) (+ (* (vector-ref v 0) (vector-ref v 0))
                 (* (vector-ref v 1) (vector-ref v 1))))
(display (laplacian f #(1.0 2.0))) (newline)             ; ∇²f = 2+2 = 4

(define (g v) (* (vector-ref v 0) (vector-ref v 1)))
(display (directional-derivative g #(2.0 3.0) #(1.0 0.0))) (newline) ; ∂/∂x = y = 3
```

Output:

```
4
3
```

**When to use:** These are the everyday operators, such as optimisation gradients, Jacobians of vector maps, Hessians for Newton steps, and the vector-calculus trio (`divergence`/`curl`/`laplacian`) for physics/PDE work.

---

## 2. Arbitrary order — the tower

The headline capability exposes `(derivative-n f x k)` which returns the exact *k*-th derivative `f⁽ᵏ⁾(x)` for **any** `k`. It also provides `(taylor f x k)` which returns the whole truncated Taylor series as the coefficients `c[0..k]` of `f(x + t) = Σ cₖ·tᵏ`. These two functions are linked by `f⁽ⁿ⁾(x) = n!·cₙ`.

Under the hood this is Taylor-mode AD: a coefficient array propagated by closed recurrences (Cauchy convolution for `*`, coupled recurrences for `sin`/`cos`, etc.). Cost is O(k²) in the order, never the 2ᵏ explosion of stacked dual numbers.

### `derivative-n` — the *n*-th derivative

```scheme
(define (f x) (* x x x x x))          ; x^5

(display (derivative-n f 2.0 3)) (newline)   ; f'''(2)
(display (derivative-n f 2.0 5)) (newline)   ; f'''''(2)
(display (derivative-n (lambda (x) (sin x)) 0.0 8)) (newline)   ; d^8/dx^8 sin, at 0
(display (derivative-n (lambda (x) (exp x)) 0.5 8)) (newline)   ; d^8/dx^8 exp, at 0.5
```

Output:

```
240
120
0
1.6487212707001282
```

For x⁵, f‴ equals 60x² which is 240 at x=2, while f⁽⁵⁾ is the constant 120 and f⁽⁶⁾ onwards are 0. The 8th derivative of sin at 0 cycles back to 0, and every derivative of exp is exp, so d⁸exp(0.5) is e^{0.5} at roughly 1.64872. Note `derivative-n` reaches order 8 and beyond, where the old fixed 4-component jet returned a flat 0.

### `taylor` — the coefficient series

```scheme
(define e05 (exp 0.5))
(define cs (taylor (lambda (x) (exp x)) 0.5 4))   ; c[0..4]
(display cs) (newline)

;; f^(n) = n! . c_n
(display (* (list-ref cs 4) 24.0)) (newline)      ; 4! . c4 = f''''(0.5)
(display e05) (newline)
```

Output:

```
(1.6487212707001282 1.6487212707001282 0.8243606353500641 0.27478687845002137 0.06869671961250534)
1.6487212707001282
1.6487212707001282
```

The coefficients of exp about 0.5 are `e^{0.5}/n!`: `1.64872, 1.64872,
0.824361, 0.274787, 0.0686967`. Multiplying c₄ by 4! recovers the 4th
derivative, confirming `f⁽ⁿ⁾ = n!·cₙ`.

**Call form:** both are `(derivative-n f x k)` and `(taylor f x k)` — plain
positional arguments, `k` an integer order, `x` the evaluation point. (There is
no `#:order` keyword form; the design sketch's keyword syntax was dropped for
implementation reasons — see the `taylor_numerics` module header.)

**When to use:** any high-order derivative (series expansions, stiff-ODE coefficients, higher-order optimisation, physics requiring `f⁗` and beyond).

---

## 3. Exact coefficients (bignum & rational)

If you seed the tower at an **exact** point (an integer or rational, not a double) and the function uses only exact-preserving operations (`+ - * /` and non-negative integer `expt`), the derivatives come back **exact** (arbitrary precision, zero floating error). This is a capability JAX and PyTorch simply do not have.

```scheme
(define (x30 x) (expt x 30))
(display (derivative-n x30 7 0)) (newline)    ; 7^30 -- exact bignum
(display (exact? (derivative-n x30 7 0))) (newline)
(display (derivative-n x30 7 1)) (newline)    ; 30 . 7^29 -- exact bignum

(define (geom x) (/ 1 (- 1 x)))
(define half (/ 1 2))
(display (derivative-n geom half 5)) (newline) ; 5! . 2^6 via exact rational algebra
(display (exact? (derivative-n geom half 5))) (newline)
```

Output:

```
22539340290692258087863249
#t
96597172674395391805128210
7680
#t
```

`7³⁰` is a 26-digit integer, far past `INT64_MAX` — this genuinely exercises the
bignum substrate, not just int64. `1/(1-x)` at `x = 1/2` differentiates through
exact **rational** division (`w₀ = 1 - 1/2 = 1/2`) and lands on the exact
integer `5!·2⁶ = 7680`. `(exact? …)` confirms the result carries the exact tag.

The moment a transcendental (`exp`/`log`/`sin`/`cos`/…) enters, the tower
gracefully demotes to the ordinary double series — R7RS exactness contagion,
applied to arbitrary-order AD.

**When to use:** The exact high-order derivatives of polynomials and rational functions can be computed as symbolic-quality coefficients (combinatorial generating functions, exact Taylor tables, verified numerics) without a computer-algebra system.

---

## 4. Multivariate mixed partials (GUW)

For mixed partials of order ≥ 3 in several variables, load `core.ad.guw`. It implements the Griewank-Utke-Walther directional-interpolation method. It propagates univariate Taylor towers along a set of directions and solves a small linear system to recover the full symmetric derivative tensor. This requires no new AD primitive. It is just orchestration over `taylor`.

```scheme
(require core.ad.guw)

(define (f v)
  (let ((x (vector-ref v 0)) (y (vector-ref v 1)))
    (+ (* x x x y y) (sin (* x y)))))

(define xs (vector 1.0 0.5))

;; order-3 mixed partial: d^3f / dx^2 dy
(display (mixed-partial f xs (list 0 0 1))) (newline)

;; order-3 mixed partial: d^3f / dx dy^2
(display (mixed-partial f xs (list 0 1 1))) (newline)

;; the full symmetric order-3 tensor, as (multi-index . value) pairs
(display (gradient-n f xs 3)) (newline)
```

Run with `./build/eshkol-run -r ex.esk -L build`. Output:

```
5.301178820923195
4.602357641846413
(((0 3) . -0.8775825618903729) ((1 2) . 4.602357641846413) ((2 1) . 5.301178820923195) ((3 0) . 1.390302179763711))
```

`mixed-partial` takes a list of variable indices *with repetition*: `(0 0 1)` is
∂³f/∂x²∂y. `gradient-n f xs 3` returns the whole order-3 tensor as
`(β . value)` pairs, where β is the multi-index `(dx dy)`: `(3 0)` is ∂³/∂x³,
`(2 1)` is ∂³/∂x²∂y (matching the `mixed-partial` call above), and so on.

Both `mixed-partial` and `gradient-n` require order ≥ 3. Use `gradient`/`hessian` for orders 1 and 2, which stay on the fast jet path.

**When to use:** third- and higher-order sensitivities across multiple variables, such as higher-order optimisation, moment expansions, and sensitivity analysis.

---

## 5. Tensor AD — towers of tensors

High-order AD is not just for scalars. `core.ad.tensor_tower` generalises the
Taylor coefficients from scalars to **tensors**, so you can take high-order
derivatives of tensor computations (elementwise chains, matmul, conv2d,
sigmoid/tanh activations). The series index and the tensor axes are orthogonal
and compose cleanly.

```scheme
(require stdlib)
(require core.ad.tensor_tower)

;; f(t) = sum(A .* t^3)  =>  h(t) = sum(A)*t^3
(define A (tensor 2 2 2.0 3.0 -1.5 4.0))
(define t0 1.7)
(define sc (tt-sum (tt-from-scalar-series A (taylor (lambda (t) (* t t t)) t0 4))))

(display (tt-nth-derivative sc 0)) (newline)   ; h(t0)  = sum(A)*t0^3
(display (tt-nth-derivative sc 1)) (newline)   ; h'(t0) = 3*sum(A)*t0^2
(display (tensor-sum A)) (newline)             ; sum(A)
```

Run with `./build/eshkol-run -r ex.esk -L build`. Output:

```
36.84749999999999
65.025
7.5
```

sum(A) = 2+3−1.5+4 = 7.5. h(t) = 7.5·t³ so h(1.7) = 7.5·4.913 = 36.8475 and h′(1.7) = 22.5·1.7² = 65.025, values which match the tensor-tower results exactly. The module provides `tt-matmul-cauchy` and `tt-conv2d-cauchy` for bilinear ops (matmul, conv2d) and `tt-sigmoid`/`tt-tanh` for activations, so the same machinery differentiates the ML path to arbitrary order.

**When to use:** high-order derivatives through tensor/neural-network
computations — curvature of losses over conv/attention layers, higher-order
tensor sensitivities.

---

## 6. Validated AD — Taylor models

A **Taylor model** is a Taylor polynomial plus an interval remainder bounding the truncation error over a whole domain box. Instead of the value at a point, you get an enclosure of the function over an interval (the foundation of validated numerics and verified global optimisation). Load `core.ad.taylor_models`.

Eshkol ships **two** layers under that one require, and they differ in where
the remainder comes from:

| Layer | Remainder | Use it for |
|---|---|---|
| `core.ad.taylor_models` (`taylor-model`, `tm-range`, `tm-eval`) | epsilon-widened / sampled | validated numerics, error budgets, tightening a search |
| `core.ad.rigorous_taylor_models` (`tm-var`, `tm+`, `tm*`, `tm-exp`, `tm-bound`, `tm-prove-bound`) | **derived**, with an a-priori bound at every step | a claim you intend to stand on as a proof |

This section is the validated layer. For the proof-backed one (directed rounding, outward-rounded interval arithmetic, and Makino-Berz rigorous Taylor models) see [certified enclosures](../reference/stdlib/certified-enclosures.md), and use `tm-rigorous?` to tell which kind of model a value is.

```scheme
(require core.ad.taylor_models)

;; a guaranteed enclosure of exp(x) over x in [-0.5, 0.5]
(define tm (taylor-model (lambda (x) (exp x)) 0.0 0.5 6))
(define rng (tm-range tm))
(display (interval-lo rng)) (newline)
(display (interval-hi rng)) (newline)

;; the enclosure at a point always contains the true value
(display (interval-contains? (tm-eval tm 0.25) (exp 0.25))) (newline)
```

Run with `./build/eshkol-run -r ex.esk -L build`. Output:

```
0.35127015921830285
1.648729840781697
#t
```

`(taylor-model f center radius k)` builds an order-`k` model over
`[center−radius, center+radius]`. `tm-range` returns a guaranteed
`[lo, hi]` enclosing every value of exp on `[-0.5, 0.5]` — and indeed
`0.35127 ≤ e^{-0.5}=0.6065` and `e^{0.5}=1.6487 ≤ 1.64873`, with the enclosure
sound (it contains the true range). `tm-eval` gives a point enclosure that
provably contains the true value. Enclosures tighten as the order `k` grows and
as the radius shrinks.

**When to use:** when you need an enclosure rather than a point estimate (error budgets, verified global optimisation, ODE enclosures, robust handling of catastrophic cancellation).

When the claim has to be a *proof*, take the same shape through the rigorous
family instead, where every remainder is derived rather than sampled:

```scheme
(require core.ad.taylor_models)

(define rtm (tm-exp (tm-var 0 1/4 6) 6))   ; exp on [-1/4, 1/4], order 6
(display (tm-rigorous? rtm)) (newline)
(display (tm-bound rtm)) (newline)
(display (tm-prove-bound rtm 0 2)) (newline)
(display (tm-prove-bound rtm 0 1)) (newline)
```

Run with `./build/eshkol-run -r ex.esk -L build`. Output:

```
#t
(0.7159745469364677 . 1.2840254530635327)
#t
#f
```

`tm-bound` is the certified enclosure. `tm-prove-bound` answers `#t` only when that enclosure *proves* the containment. The second query asks whether exp stays inside `[0,1]` on that domain. It does not. Therefore it correctly refuses. A refusal is never a claim that the bound is false. It is a claim that this model does not prove it.

---

## 7. Sparse high-order — sparse Hessians

Many functions are *partially separable* and their Hessian is mostly zero with banded, block, or stencil structure. `core.ad.sparse_guw` recovers such a Hessian using distance-2 graph colouring, so the number of AD passes tracks the *bandwidth*, not the dimension. This approach recovers an m×m Hessian in a handful of passes instead of m of them.

```scheme
(require core.ad.sparse_guw)

;; banded f = sum(x_i^2) + sum(x_i * x_{i+1}): only 3 AD passes needed, not m
(define (fq v)
  (let ((m (vector-length v)))
    (let loop ((i 0) (acc 0.0))
      (if (< i m)
          (let ((x (vector-ref v i)))
            (loop (+ i 1)
                  (+ acc (* x x)
                     (if (< i (- m 1)) (* x (vector-ref v (+ i 1))) 0.0))))
          acc))))

(define xs (vector 0.3 0.5 0.7 0.9 1.1))
(define sp (sparse-hessian fq xs))

(display (sparse-hessian-ref sp 0 0)) (newline)   ; H_00 = 2
(display (sparse-hessian-ref sp 0 1)) (newline)   ; H_01 = 1
(display (sparse-hessian-ref sp 0 2)) (newline)   ; H_02 = 0 (structural zero)
(display (sparse-hessian-colors sp)) (newline)    ; AD passes used
```

Run with `./build/eshkol-run -r ex.esk -L build`. Output:

```
2
1
0
3
```

The Hessian is `H_ii = 2`, `H_{i,i+1} = 1`, everything else 0. `sparse-hessian`
probes the structure automatically, recovers it in **3 colours (AD passes)** —
independent of the dimension `m` — and gives CSR accessors
(`sparse-hessian-row-ptr`/`-col-idx`/`-values`). A fully-dense function is
detected and falls back to the dense path. (An explicit
`sparse-hessian-pat` lets you supply a known sparsity pattern instead of
probing.)

**When to use:** Large partially-separable Hessians, such as banded or block problems, finite-element stencils, and structured ML second-order methods, are cases where a dense Hessian would be prohibitively expensive.

For exact algebraic coefficients, `core.ad.algebraic_sparse` accepts a certified owner domain and an explicit, complete structural pattern. Its scalar mode uses hyperdual probes, while callers can instead supply a whole-column `H*v` callback, whose outputs are copied before caching. The summary reports actual callback invocations, which describe performed work but establish no runtime speedup. `core.ad.sparsity` owns the deterministic distance-two colouring shared with numeric sparse-Hessian recovery. See the
[exact sparse curvature reference](../reference/stdlib/ad_algebraic_sparse.md)
and [shared colouring reference](../reference/stdlib/ad_sparsity.md).

---

## 8. Reverse mode & checkpointing

### Reverse-over-Taylor: high-order gradients

`gradient` (reverse mode) composes with `derivative-n` (the high-order forward
tower): you can take the gradient, with respect to outer parameters, of a
quantity that is itself a high-order derivative.

```scheme
;; d/dv [ d^3/dt^3 sin(v*t) ]  at t0 = 0.4, then differentiated in v at v0 = 0.6
(define (g v) (derivative-n (lambda (t) (sin (* v t))) 0.4 3))
(display (g 0.6)) (newline)          ; f'''(t) = -v^3 cos(v t)
(display (gradient g 0.6)) (newline) ; d/dv of that
```

Output:

```
-0.20980900256803836
-1.0285075059168876
```

`g(v)` is the 3rd `t`-derivative of `sin(v·t)`, which analytically is `−v³cos(v·t)`, and at v=0.6, t=0.4 that is `−0.209809`. Wrapping it in `gradient` differentiates *that* with respect to `v`, giving `−1.02851`. The seed-tangent dual tower retains the dependence through the reverse pass. This is exact, not finite-difference.

### Checkpointed reverse for deep graphs

A naive reverse pass over a deep, high-order graph stores O(N·K) tape data. `core.ad.checkpoint` implements Griewank binomial checkpointing over tower-valued tapes, so peak memory scales like O(√N·K) instead (rematerializing segments during the backward sweep rather than storing them all).

```scheme
(require core.ad.checkpoint)

(define t0 0.3) (define v0 0.8)
(define order 3) (define korder 3) (define n 100)

;; dense: one tape spans all N layers -- O(N) peak tape memory
(define dv-dense (dense-gradient t0 v0 n order korder))

;; checkpointed: Griewank sqrt(N) schedule -- O(sqrt(N)) peak memory
(define dv-ckpt  (checkpointed-gradient t0 v0 n order korder))

(display dv-dense) (newline)
(display dv-ckpt) (newline)
(display (checkpoint-block-size n)) (newline)   ; ~sqrt(100)
```

Run with `./build/eshkol-run -r ex.esk -L build`. Output:

```
-3.3100685786916897e-08
-3.310068578691689e-08
10
```

The checkpointed gradient is **identical** to the dense one, but its block size is √100 = 10. As the module's own test measures, peak tape memory grows sub-linearly. For an N=200 chain, dense peaks at ~9600 tape nodes while checkpointed peaks at ~740.

**When to use:** high-order gradients through deep chains / long loops / ML-scale
graphs where storing the full tape is too expensive.

---

## 9. Differentiable control flow

Towers flow through ordinary Scheme control flow, such as `if`/`cond`/`case` branches, named-let loops, recursion (including mutual tail recursion), and `map`/`fold` over closures. This occurs because a tower is just a tagged heap value that the control-flow machinery threads through unchanged.

```scheme
;; f(x) = x^3 for x > 0, -x otherwise (a kink at x=0)
(define (branch-f x) (if (> x 0) (* x x x) (- x)))

;; x0=2.0 selects the (* x x x) arm -- AD differentiates the executed branch
(display (derivative-n branch-f 2.0 0)) (newline)  ; f    = 8
(display (derivative-n branch-f 2.0 1)) (newline)  ; f'   = 3x^2 = 12
(display (derivative-n branch-f 2.0 2)) (newline)  ; f''  = 6x   = 12
(display (derivative-n branch-f 2.0 3)) (newline)  ; f''' = 6
```

Output:

```
8
12
12
6
```

The predicate `(> x 0)` works on a tower-valued `x` (branching on its primal
coefficient), and AD differentiates whichever arm the primal actually selects.

**The kink policy:** At a branch point, Eshkol differentiates *the arm the primal predicate selects* (the standard forward-mode subderivative convention used by JAX, PyTorch autograd, Stan, and Julia's ForwardDiff). At an exact kink (a predicate boundary) this yields one of the one-sided derivatives deterministically. It is never an average and never the wrong arm's derivative smuggled in. Differentiate strictly away from kinks and you get the true derivative of the locally smooth piece.

**When to use:** differentiating real programs — data-dependent branches, loops,
recursive definitions — not just straight-line kernels.

### 9a. Comparisons and branch selection act on the carrier's primal

Every numeric comparison (`<`, `>`, `<=`, `>=`, `=`) and every branch-relevant builtin (`min`, `max`, `abs`, and the numeric predicates `zero?`/`positive?`/`negative?`/`even?`/`odd?`) dispatches on the primal of the CARRIER, whether that carrier is a forward-mode dual (`derivative`), an arbitrary-order Taylor tower (`derivative-n`/`taylor`), or a reverse-mode AD node (`gradient`), regardless of what the exactness of the OTHER operand happens to be. This behaviour persists even when the other operand is an exact rational or bignum:

```scheme
(define w 2/5)
(define (bump t) (if (< t w) (* t t t) 0))   ; a compactly-supported kink

(derivative-n bump 1/10 1)   ; => 3/100  (the (* t t t) arm; 3*(1/10)^2)
(taylor bump 1/10 1)         ; => (1/1000 3/100)
```

`min`, `max`, and `abs` compose the same way: differentiating whichever operand's primal is selected, or propagating the `|x|` kink (`d|x|/dx = sign(x)`) through every coefficient of a tower, even when compared or combined against an exact rational or bignum literal:

```scheme
(derivative-n (lambda (t) (abs (- t 1/2))) 1/10 1)         ; => -1  (t < 1/2 arm)
(derivative-n (lambda (t) (min t 3/10)) 1/10 1)             ; => 1   (t < 3/10 arm)
```

**The failure mode this closes (SW-158):** Comparing a live carrier against an exact operand used to allow the exact operand's representation (rational or bignum) to steal the dispatch and read the carrier's raw heap-pointer bits as if they were an exact number, instead of extracting its primal. This would silently send the branch down the wrong side and answer a flat 0 from `derivative`/`derivative-n`/`taylor`, indistinguishable from a genuine stationary point. The fix tests every AD carrier kind (dual, tower, AD node) *before* the exact-number tower in `<`/`>`/`<=`/`>=`/`=`, `min`, `max`, `abs`, and the numeric predicates, on both the native backend and the bytecode VM's first-order dual comparisons. It matches the priority order `+`/`-`/`*`/`/`/`expt` already used. See `tests/ad/conditional_differentiand_test.esk` for the full matrix, which includes `if`/`cond`/`case`/`when`/`unless`, every comparison predicate, exact and inexact seeds, and negative controls confirming a genuinely constant branch still differentiates to exact `0`.

---

## 10. Tower numerics — ODEs, roots, inversion

Once the tower is first-class, the same kernel powers general numerical methods.
`core.ad.taylor_numerics` exposes three: a Taylor-series ODE integrator,
Householder-family root finding, and local functional inversion — all built
purely on `taylor`.

```scheme
(require core.ad.taylor_numerics)

;; ODE: y' = -y, y(0) = 1  =>  y(1) = exp(-1)
(display (taylor-ode-solve (lambda (t y) (* -1.0 y)) 1.0 0.0 1.0 8 10)) (newline)
(display (exp -1.0)) (newline)

;; root-finding: solve x^2 - 2 = 0 (order 1 = Newton's method)
(display (taylor-root (lambda (x) (- (* x x) 2.0)) 1.0 1)) (newline)
(display (sqrt 2.0)) (newline)

;; local functional inverse of f(x) = x + x^2 around x0 = 0
(display (taylor-inverse-series (lambda (x) (+ x (* x x))) 0.0 5)) (newline)
```

Run with `./build/eshkol-run -r ex.esk -L build`. Output:

```
0.3678794411714533
0.36787944117144233
1.4142135623730951
1.4142135623730951
(0 1 -1 2 -5 14)
```

- **`taylor-ode-solve f y0 t0 t1 k n`** integrates `y' = f(t,y)` from `t0` to
  `t1` in `n` steps of Taylor order `k`. For `y' = -y, y(0)=1` it matches
  `exp(-1) = 0.367879` at order 8 / 10 steps.
- **`taylor-root f x0 k`** refines a root by series reversion: `k=1` is Newton
  (quadratic), `k=2` is Halley (cubic), general `k` gives order-(k+1)
  convergence. Solving `x²−2=0` from `x0=1` lands on `√2 = 1.41421`.
- **`taylor-inverse-series f x0 k`** returns the Taylor coefficients of the local
  inverse `f⁻¹` about `f(x0)`. For `f(x)=x+x²` the inverse series coefficients
  are `(0 1 -1 2 -5 14)` — the Catalan-number-flavored reversion of `x+x²`.

**When to use:** High-accuracy ODE stepping, fast high-order root polishing, and series inversion or analytic continuation all reuse the AD kernel.

---

## 11. Perturbation safety & how it works

### Nested differentiation is safe from perturbation confusion

Nested `derivative`/`derivative-n` is the classic *perturbation-confusion* trap
(Siskind–Pearlmutter): a naive implementation lets an inner differentiation leak
into an outer one, silently producing the wrong answer. Eshkol tags each
differentiation context with a distinct epoch, so this cannot happen.

```scheme
;; The inner derivative (w.r.t. y, at y=3) is a CONSTANT wrt the outer x.
;; Perturbation confusion would let the inner epoch leak into the outer one.
(display
  (derivative-n
    (lambda (x) (+ (* x x)
                   (derivative-n (lambda (y) (* y y y)) 3.0 1)))
    4.0 1))
(newline)
```

Output:

```
8
```

The inner `(derivative-n (lambda (y) (* y y y)) 3.0 1)` is `3y²|_{y=3} = 27`, a constant with respect to `x`. The outer function is `x² + 27` and its derivative at `x=4` is `2·4 = 8` (exactly what comes back). A confusion bug would corrupt this to something else.

### The outer variable may be captured, and any operator may be either pass

Safety is not limited to the case where the outer variable arrives as the inner
pass's evaluation *point*. It may equally be **captured** by the inner
differentiand, and any of `derivative`, `derivative-n` and `taylor` may be the
outer or the inner pass. All nine pairings agree:

```scheme
;; d/da d/db (a·b) = 1, with `a` captured by the inner lambda.
(derivative   (lambda (a) (derivative   (lambda (b) (* a b)) 1.0))       2.0)
(derivative-n (lambda (a) (derivative-n (lambda (b) (* a b)) 1.0 1)) 2.0 1)
(derivative   (lambda (a) (list-ref (taylor (lambda (b) (* a b)) 1.0 1) 1)) 2.0)
;; all three forms above independently evaluate to 1; the last one => 1
```

Nesting has no ceiling. A pass opened inside another live pass runs as a
**level**: a truncated Taylor series in its own perturbation whose coefficients
are numbers of the enclosing levels, so every enclosing perturbation is kept,
at any depth and any order, through the evaluation point or a captured variable
([ADR-0027](../design/adr/0027-recursive-taylor-level-carrier.md)):

```scheme
;; depth 3, all first order: d/dx d/dy d/dz (x^2 y^2 z^2) at (2,3,4)
(display (derivative (lambda (x) (derivative (lambda (y) (derivative (lambda (z) (* x x y y z z)) 4.0)) 3.0)) 2.0)) (newline)
;; both passes of order 2: d2/da2 d2/db2 (a^3 b^3) at a=2, b=3
(display (derivative-n (lambda (a) (derivative-n (lambda (b) (* a a a b b b)) 3.0 2)) 2.0 2)) (newline)
;; two enclosing levels over an order-2 pass: d/da d/db d2/dc2 (a b c^2)
(display (derivative (lambda (a)
           (derivative (lambda (b)
             (derivative-n (lambda (c) (* a b c c)) 1.0 2)) 1.0)) 1.0)) (newline)
;; nesting through the point: g(t) = d2/dr2 [r^4] at r = 1+t = 12 (1+t)^2
(define (h r) (* r r r r))
(display (taylor (lambda (t) (* t (derivative-n h (+ 1 t) 2))) 0 2)) (newline)
```
```
192.0
216.0
2.0
(0 12 24)
```

Exactness follows the numeric tower through every level: an exact point gives
an exact answer while every operation is exactness-preserving.

```scheme
(display (derivative (lambda (x) (derivative   (lambda (y) (* x x y y))   1/2))   1/3)) (newline)
(display (derivative (lambda (a) (derivative-n (lambda (b) (* a a b b b)) 1/2 2)) 1/3)) (newline)
```
```
2/3
2
```

Forward and reverse passes nest in every combination too. A vector-point
`gradient`, `jacobian` or `hessian` inside a live pass is computed as forward
columns, each a level of the enclosing passes, and an inner pass that meets an
enclosing reverse pass's values records its exact linearisation against them
([ADR-0057](../design/adr/0057-nested-differentiation-in-every-mode.md)):

```scheme
(define (w4 w) (* (vref w 0) (vref w 0) (vref w 0) (vref w 0)))
;; reverse over reverse over reverse: d3/dw3 w^4 = 24 w at w = 2
(display (vref (gradient (lambda (u) (vref (gradient (lambda (v) (vref (gradient w4 v) 0)) u) 0))
               (vector 2.0)) 0)) (newline)
;; forward over forward over reverse: d/ds d/dt [2 s t v] at v = 3
(display (derivative (lambda (s)
           (derivative (lambda (t)
             (vref (gradient (lambda (v) (* s t (vref v 0) (vref v 0))) (vector 3.0)) 0)) 2.0)) 1.0)) (newline)
;; reverse over forward, the inner pass capturing a value the outer pass computed
(display (gradient (lambda (v) (let ((p (* 2.0 (vref v 0))))
                                 (derivative (lambda (x) (* p x x)) 2.0)))
                   #(3.0))) (newline)
```
```
48.0
6.0
#(8.0)
```

Perturbation tags are 64-bit and never reused, so these hold however many
passes a program has already run.

Gated by `tests/ad/nested_towers_matrix_test.esk` (every operator and order
pairing, the depth-3 order sweep, nesting through the point, exact seeds, and
the perturbation-confusion controls), `tests/ad/nested_operator_matrix_test.esk`
(the captured-variable matrix), `tests/ad/ad_carrier_nesting_test.esk`, and
`tests/ad/nested_depth_matrix_test.esk` (depth 4 in every mode, exact Taylor
coefficients, and more than 65536 passes in one process, on JIT, AOT and the
VM). The table, with the verified output of every row, is in
[the AD support matrix](../reference/ad/support-matrix.md#nesting).


### How it works (in one paragraph)

The single computational kernel is **truncated-Taylor arithmetic**. A function's behaviour near `x₀` is represented by its Taylor coefficients `c[0..K]`. Each primitive operation has a closed recurrence that maps input coefficient arrays to output ones. These include Cauchy convolution for multiplication, coupled recurrences for `sin`/`cos`, divided recurrences for `/` and `log`, and so on. Because these recurrences are O(K²), high-order AD is *polynomial* in the order, not the 2ᴷ growth of stacking dual numbers. When the order `K` is a literal at the call site (the common case in a compiler), an un-nested tower can be emitted as unrolled, stack-allocated IR. A nested pass uses a recursive level carrier. Each level has its own **epoch tag**, and its coefficients can themselves carry enclosing levels. Un-nested first-order passes retain the fast jet path.

For the full design (the recurrence table, the compile-time monomorphization, the FP-contraction policy that makes `mono ≡ runtime` bit-exact, the exact and tensor coefficient layouts, and the Taylor-model remainder arithmetic) see [`docs/design/AD_TAYLOR_TOWER.md`](../design/AD_TAYLOR_TOWER.md).

---

## 12. Differentiating through optimization and discrete solvers

Some layers return the *solution* to an optimisation problem, such as a ranking, a shortest path, a top-k set, a ridge fit, a fixed point, or a projection onto the simplex. Differentiating the solver's instructions gives zero almost everywhere for a combinatorial solver and an unrolled, unstable chain for an iterative one. [`core.ml.diffopt`](../reference/stdlib/ml_diffopt.md) instead installs the pullback the *problem* defines, as one custom op on the [reverse-mode tape](../reference/stdlib/ad_tape.md) per rule ([ADR-0031](../design/adr/0031-differentiable-optimization.md)):

| Rule | Pullback of `g = dL/dy` | Layer |
|---|---|---|
| Blackbox solver, `y = argmin_{y in Y} <w, y>` | `-(y(w) - y(w + λg)) / λ` | `blackbox-solve` |
| Perturbed optimizer, `y_ε = E[argmax <y, θ + εZ>]` | `(1/ε) E[<y*(θ+εZ), g> ∇ν(Z)]` | `perturbed-solve`, `perturbed-argmax`, `perturbed-top-k` |
| Fenchel-Young loss | `g (ŷ − y)` | `perturbed-fenchel-young`, `fenchel-young-softmax`, `fenchel-young-sparsemax` |
| Implicit function theorem, `F(x*, θ) = 0` | `−(∂_θF)ᵀ u`, `(∂_xF)ᵀ u = g` | `implicit-root`, `implicit-fixed-point`, `implicit-argmin` |
| Simplex projection | `softmax-vjp`, `sparsemax-vjp` | `tape-softmax`, `tape-sparsemax` |

The implicit rule solves its adjoint system with `exact-solve` when every entry
is exact, so a ridge least-squares sensitivity comes back as an exact rational:

```scheme
(require core.exact_linalg)
(require core.ml.diffopt)
;; d_w F = X^T X + lambda I and d_lambda F = w* for ridge least squares
;; with X = ((1 2) (3 -1) (0 1/2)), y = (1 2/3 -1), lambda = 1/3
(define A (vector (vector 31/3 -1) (vector -1 67/12)))
(define w* (exact-solve A (vector 3 5/6)))
(display w*) (newline)
(display (implicit-root-vjp A (vector (vector (vector-ref w* 0)) (vector (vector-ref w* 1)))
                            (vector 2 -3/7)))
(newline)
```

Output:

```
#(633/2041 418/2041)
#(-1457082/29159767)
```

That is `gᵀ dw*/dλ = −gᵀ (XᵀX + λI)⁻¹ w*` exactly. Passing no partial Jacobians makes `implicit-root` take them from the compiled `jacobian` (and `implicit-argmin` from `hessian` and the Jacobian of `gradient`), in f64. Perturbed optimizers draw their noise once, from a seeded generator, and use the same draws in the forward value and the pullback. With Gumbel noise the perturbed argmax is `softmax(θ/ε)` in expectation, which the tests check together with its Jacobian. No pullback in the module evaluates a finite difference.

**When to use:** training through a combinatorial solver (blackbox or
perturbed), a structured-prediction loss (Fenchel-Young), or a layer defined by
an equation or an inner optimisation (implicit), without unrolling the solver.
The reference page has a runnable example for every rule.

---

## 13. API quick reference

### Built-in operators (no `require`)

| Operator | Field | Signature | Notes |
|---|---|---|---|
| `derivative` | ℝ→ℝ | `(derivative f x)` / `(derivative f)` | forward mode; 2nd form returns a function |
| `derivative-n` | ℝ→ℝ | `(derivative-n f x k)` | *k*-th derivative, any `k` (Taylor tower) |
| `taylor` | ℝ→ℝ | `(taylor f x k)` | coefficient list `c[0..k]`; `f⁽ⁿ⁾ = n!·cₙ` |
| `gradient` | ℝⁿ→ℝ | `(gradient f pt)` / `(gradient f)` | reverse mode |
| `jacobian` | ℝⁿ→ℝᵐ | `(jacobian f pt)` | rows are ∇fᵢ |
| `hessian` | ℝⁿ→ℝ | `(hessian f pt)` | matrix of 2nd partials |
| `divergence` | ℝⁿ→ℝⁿ | `(divergence F pt)` | ∇·F |
| `curl` | ℝ³→ℝ³ | `(curl F pt)` | ∇×F |
| `laplacian` | ℝⁿ→ℝ | `(laplacian f pt)` | ∇²f |
| `directional-derivative` | ℝⁿ→ℝ | `(directional-derivative f pt dir)` | ∇f·dir |
| `stop-gradient` | any | `(stop-gradient x)` | `x`'s value as a constant to every enclosing pass (ADR-0049) |

Points are vectors (`#(…)` or `(vector …)`). Exact seeds (integer/rational)
yield exact `derivative-n`/`taylor` results for polynomial/rational functions,
and exact `derivative`/`gradient`/`hessian` results at a scalar point.

### Exact vs inexact seeds, per operator

`derivative-n` and `taylor` carry exact coefficients (section 3), and
`derivative`, `gradient` and `hessian` reach the **same exact tier** at an exact
point by running the same tower pass:

```scheme
(derivative (lambda (x) (* x x)) 1/3)       ;; => 2/3     (exact? => #t)
(gradient   (lambda (x) (* x x x)) 2/5)     ;; => 12/25   (exact? => #t)
(hessian    (lambda (x) (expt x 4)) 1/3)    ;; => 4/3     (exact? => #t)
(derivative (lambda (x) (exp x)) 1/3)       ;; => 1.3956… (exact? => #f, demoted)
```

| Seed | `derivative-n` / `taylor` | `derivative`, `gradient`, `hessian` (scalar point) | the remaining operators above |
|---|---|---|---|
| exact integer `3` | exact | **exact** | `3.0`, coerced once → inexact |
| exact rational `1/3` | exact (`2/3`) | **exact** (`2/3`) | `0.333…`, coerced once → inexact |
| bignum | exact | **exact** | nearest double, coerced once → inexact |
| double | f64 tower | unchanged | unchanged |
| non-numeric | catchable type error | catchable type error | catchable type error |

The exact tier is an **identity with the tower** (where `(derivative f x)` equals `(derivative-n f x 1)` and `(hessian f x)` equals `(derivative-n f x 2)` at an exact scalar `x` in value and in exactness). Where an operator still coerces, the contract remains that **an exact seed never disagrees with the same operator applied at `(exact->inexact point)`**. An inexact point is never promoted. This is gated by `tests/ad/exact_point_ad_test.esk` (JIT + AOT) and the `exactpoint` adversarial family.

**Exactness is a property of the carrier at run time, not of the differentiand's source text.** Earlier builds decided the route with a static whitelist over the body and the point expression, and fell back to the always inexact jet path the moment either one merely *looked* unprovable, such as a composed call a few frames deep, a reference to a top-level `define`d constant instead of an inline literal, or a point expression built from anything but a bare literal, a variable, or a small arithmetic-primitive set, even when the computation was in fact exact. None of that changes whether a value is exact; only the point's tag at run time does. The route is now to evaluate the point once, and if it is exact, such as an int64, bignum, or rational, take the tower pass, whatever the differentiand's shape. Ordinary R7RS exact/inexact contagion through the tower's own arithmetic, including `+ - * /`, non-negative-integer `expt`, and any top-level define reached through them, does the rest, demoting to `f64` only where a value ITSELF turns inexact, such as a transcendental, or an inexact operand actually participating. A composed call several frames deep, such as `(derivative Q x)` where `Q` calls a helper that itself calls another, a top-level constant referenced instead of inlined, a point built from `(car …)`, `(vector-ref …)`, `(hash-ref …)`, a loop variable, or a function call, and a differentiand given as a bare lambda, a variable, a function-call expression that computes a closure (`(derivative (mk 3) x)`), a let-bound closure, or a composition (`(derivative (compose f g) x)`) are all exactly as exact as the same computation inlined by hand. The exact route defers to the unchanged jet path when the function cannot be resolved to a callable. When another differentiation is live, the nested pass uses a recursive level carrier whose coefficients retain enclosing perturbations and exact values. Depth and order are limited by available memory. A body that only calls other top-level definitions is accepted, such as `(derivative (lambda (s) (h 1/5 s)) 1/3)` where `(define (h a b) (* a b b))` is exactly `2/15`, the same answer `(derivative-n … 1)` gives. Vector-point operators seed a pass for each component. See
[../reference/ad/operators.md](../reference/ad/operators.md#exact-vs-inexact-seeds)
for the per-point-form detail, including why `(tensor 1/3)` cannot express an
exact seed (its storage is homogeneous `double`) while `#(1/3)` now does.

`gradient` is exact reverse-mode AD **however the callable is reached** (named directly, passed in through a function parameter, wrapped, or applied in curried form). `(gradient f point)` where `f` arrives through a parameter, and the curried `((gradient f) point)`, are byte-identical to the direct call for scalar multi-argument, vector, and non-polynomial losses (JIT and AOT). There is no finite-difference fallback anywhere in the gradient path.

```scheme
(define (loss x y) (+ (* x x) (* y y)))
(define (apply-grad f pt) (gradient f pt))
(apply-grad loss (vector 3.0 4.0))   ; through a wrapper
((gradient loss) (vector 3.0 4.0))   ; curried
;; => #(6.0 8.0) — identical to (gradient loss (vector 3.0 4.0))
```

See [../reference/ad/architecture.md](../reference/ad/architecture.md#callable-arity-recovery--gradient-through-wrappers-and-curried-forms)
for the arity-recovery mechanism.

### Library modules (`(require core.ad.<name>)`)

| Module | Public API | Purpose |
|---|---|---|
| `core.ad.guw` | `taylor-propagate`, `mixed-partial`, `gradient-n` | multivariate mixed partials, order ≥ 3 |
| `core.ad.tensor_tower` | `tt-from-scalar-series`, `tt-matmul-cauchy`, `tt-conv2d-cauchy`, `tt-sigmoid`, `tt-tanh`, `tt-sum`, `tt-nth-derivative`, … | high-order AD through tensor computations |
| `core.ad.taylor_models` | `taylor-model`, `tm-range`, `tm-eval`, `tm-coeffs`, `tm-remainder`, … | validated AD (rigorous enclosures) |
| `core.ad.interval` | `interval-of`, `interval-lo/-hi`, `interval-contains?`, `interval-width`, … | outward-rounded interval arithmetic (used by Taylor models) |
| `core.ad.sparse_guw` | `sparse-hessian`, `sparse-hessian-pat`, `sparse-hessian-ref`, `sparse-hessian-colors`, `sparse-hessian-row-ptr/-col-idx/-values`, `sparse-hessian-dense?` | colored sparse-Hessian recovery |
| `core.ad.algebraic_sparse` | `algebraic-sparse-hessian`, `algebraic-sparse-hessian-ref`, `algebraic-sparse-hessian-dense`, `algebraic-sparse-hessian-summary` | exact algebraic sparse-Hessian recovery |
| `core.ad.sparsity` | `hessian-color-graph` | shared deterministic Hessian coloring |
| `core.ad.checkpoint` | `dense-gradient`, `checkpointed-gradient`, `dense-tower-reverse`, `checkpointed-tower-reverse`, `checkpoint-block-size` | Griewank-checkpointed high-order reverse |
| `core.ad.taylor_numerics` | `taylor-ode-solve`, `taylor-root`, `taylor-inverse-series`, `taylor-eval` | series-based ODE / root / inversion |
| `core.ad.tape` | `make-tape`, `tape-input`, `tape-mul`/`-add`/…, `tape-gradient`, `tape-node-count`, … | explicit reverse-mode tape (Scheme level) |
| `core.ad.algebraic_reverse` | `algebraic-value-and-pullback`, `algebraic-hvp`, `algebraic-reverse-*` | exact reverse-mode pullbacks and Hessian-vector products over algebraic coefficient domains |
| `core.ml.diffopt` | `blackbox-solve`, `perturbed-solve`, `perturbed-fenchel-young`, `implicit-root`, `implicit-argmin`, `sparsemax`, … | differentiating through optimization and discrete solvers (§12) |

Example: [`algebraic_reverse.esk`](../../examples/algebraic_reverse.esk) checks the exact value, gradient, and HVP against closed-form formulas.

**Running module examples:** because these modules are loaded via `require`,
run them with the build directory on the library path:

```
./build/eshkol-run -r your-file.esk -L build
```

The built-in-operator examples in §1–§2 need only `./build/eshkol-run -r
your-file.esk`.

### Further reading

- [`docs/design/AD_TAYLOR_TOWER.md`](../design/AD_TAYLOR_TOWER.md): the full
  Taylor-tower design (P0–P12): representation, recurrences, monomorphization,
  exact/tensor/validated coefficient tiers, and every phase's correctness gate.
- [`docs/API_REFERENCE.md`](../API_REFERENCE.md): the built-in AD operators in
  the context of the whole language surface.
- [`docs/reference/ad/INDEX.md`](../reference/ad/INDEX.md): the machine-verified
  AD operator reference and support matrix.
- [`docs/reference/ad/tape.md`](../reference/ad/tape.md): the **explicit
  reverse-mode tape builtins** (`ad-tape-new`, `ad-var`, `ad-mul`, `ad-backward`,
  `ad-gradient`, …) and the AD instrumentation counters. These are the low-level
  counterpart to the operators in §1: you record the graph by hand and run one
  reverse sweep yourself. The same page documents
  `(ad-finite-difference-evals)` and `(ad-note-finite-difference!)`, which are what
  make "no finite-difference fallback anywhere in the gradient path" a measurement
  a program can perform on itself rather than a claim it has to take on trust.
- [`docs/reference/stdlib/ad_algebraic_reverse.md`](../reference/stdlib/ad_algebraic_reverse.md): exact whole-vector pullbacks and Hessian-vector products over bounded algebraic coefficient domains.
- [`docs/reference/stdlib/ad_tape.md`](../reference/stdlib/ad_tape.md): The pure-Scheme `core.ad.tape` module listed in the table above provides a separate tape that records an explicit backward closure per operation. This allows custom ops and vector-valued nodes to differentiate alongside the builtin ones.
