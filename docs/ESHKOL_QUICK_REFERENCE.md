# Eshkol Quick Reference Card

**1,144 built-in functions** on a 1,702-construct declared surface — `v1.4.0-connection` (2026-12-04)

## Basics

```scheme
;; Variables
(define x 42)
(define pi 3.14159)

;; Functions
(define (square x) (* x x))
(define (add a b) (+ a b))

;; Top-level begin splices definitions into the program
(begin (define answer 42) (define doubled (* answer 2)))

;; Lambdas
(lambda (x) (* x 2))

;; Let bindings
(let ((x 5) (y 10)) (+ x y))
(let* ((x 5) (y (* x 2))) y)    ;; sequential binding
(letrec ((even? (lambda (n) (if (= n 0) #t (odd? (- n 1)))))
         (odd? (lambda (n) (if (= n 0) #f (even? (- n 1))))))
  (even? 10))

;; Module system
(require stdlib)
(require core.list.transform)
(require signal.fft)
```

## Control Flow

<!-- doc-example: skip fragment: cheat-sheet entries using assumed bindings (condition, test1, result1) -->
```scheme
(if condition then-expr else-expr)

(cond ((test1) result1)
      ((test2) result2)
      (else default))

(when test expr...)
(unless test expr...)

(and a b c)  ;; short-circuit
(or a b c)   ;; short-circuit

(case expr
  ((val1) result1)
  ((val2 val3) result2)
  (else default))

;; R7RS "=>" arrow clauses: apply the receiver to the test/key value
(cond ((assv 1 (list (cons 1 10))) => cdr)   ;; -> 10
      (else 0))
(case 5
  ((1 2 3) => (lambda (x) (* x 100)))
  ((4 5 6) => (lambda (x) (* x 10)))          ;; -> 50
  (else 0))
```

## Quoting & Macros

```scheme
'(1 2 3)                          ;; quote -> (1 2 3)
`(1 ,(+ 1 1) 3)                   ;; quasiquote + unquote -> (1 2 3)
`(1 ,@(list 2 3) 4)               ;; unquote-splicing -> (1 2 3 4)
`#(1 ,@(list 2 3) 4)              ;; quasiquoted vector literal -> #(1 2 3 4)

;; Hygienic macros via syntax-rules, including nested ellipsis
(define-syntax my-flatten
  (syntax-rules ()
    ((_ (a ...) ...) (list a ... ...))))
(my-flatten (1 2) (3 4 5))        ;; -> (1 2 3 4 5)
```

## Lists

<!-- doc-example: skip fragment: cheat-sheet entries using assumed bindings/handles (lst, x, v, z, M, A, B, canvas, f, etc.), not a complete program -->
```scheme
(list 1 2 3)              ;; create list
(cons 1 (list 2 3))       ;; prepend
(car lst)                 ;; first element
(cdr lst)                 ;; rest of list
(cadr lst)                ;; second element (car (cdr lst))
(caddr lst)               ;; third element
(length lst)              ;; list length
(append lst1 lst2)        ;; concatenate
(reverse lst)             ;; reverse
(list-ref lst n)          ;; nth element
(list-copy lst)           ;; shallow copy
(member x lst)            ;; find element
(assoc key alist)         ;; lookup in assoc list
(take lst n)              ;; first n elements
(drop lst n)              ;; skip first n elements
```

## Strings

<!-- doc-example: skip fragment: `s` is an assumed string -->
```scheme
(string-length s)               ;; codepoint count
(string-byte-length s)          ;; byte count (differs from string-length on multibyte UTF-8)
(substring s start)              ;; from start to end of string (2-arg R7RS form)
(substring s start end)          ;; from start to end (exclusive)
(string-append s1 s2 ...)        ;; concatenate
(string->number "999999999999999999999")  ;; -> bignum
(number->string n)
;; The source reader, read, and string->number share the R7RS number grammar.
(string->number "1+2i")        ;; rectangular complex
(string->number "#e1.5")       ;; -> 3/2
(string->number "#xFF")        ;; -> 255
1+0i                            ;; -> exact integer 1
```

## Higher-Order Functions

<!-- doc-example: skip fragment: `f`/`lst`/`pred`/`sum` are assumed bindings -->
```scheme
(map f lst)               ;; apply f to each element
(filter pred lst)         ;; select matching elements
(fold f init lst)         ;; reduce left
(fold-right f init lst)   ;; reduce right
(for-each f lst)          ;; side effects
(any pred lst)            ;; any match?
(every pred lst)          ;; all match?
(find pred lst)           ;; first match
(reduce f init lst)       ;; general reduction
(string-for-each f str)   ;; iterate chars
(string-map f str)        ;; map over chars
(vector-for-each f vec)   ;; iterate vector elements
(vector-map f vec)        ;; map over vector elements
(vector-map f vec1 vec2 ...)  ;; map over N vectors in lockstep (R7RS 6.9), stops at shortest

;; apply: leading positional args before the final list argument
(apply + '(1 2 3))              ;; -> 6
(apply + 1 2 '(3 4 5))          ;; -> 15 (leading args precede the final list)
(apply vector-copy (list (vector 7 8 9)))  ;; -> #(7 8 9)  (builtins are values)
(define sum +)
(apply sum '(1 2 3))           ;; -> 6 (variadic builtin used as a value)
```

## Vectors & Tensors

<!-- doc-example: skip fragment: `v`/`i`/`x`/`val` are assumed bindings -->
```scheme
(vector 1 2 3)            ;; create vector (heterogeneous, 16-byte tagged)
(vref v i)                ;; get element
(vector-set! v i x)       ;; set element
(make-vector n val)       ;; n copies of val
(vector-length v)         ;; length
(vector-copy v)           ;; fresh shallow copy
(vector-copy v start)     ;; fresh copy from start to end
(vector-copy v start end) ;; fresh copy of [start,end); works on #(...) literals too
(vector-copy! to at from) ;; in-place copy into to, starting at index at

;; Tensor creation (homogeneous doubles, 8-byte)
#(1.0 2.0 3.0)            ;; tensor literal
(zeros m n)               ;; m*n zeros
(ones m n)                ;; m*n ones
(eye n)                   ;; n*n identity
(arange n)                ;; 0 to n-1
(linspace a b n)          ;; n values from a to b
(reshape v m n)           ;; reshape to m*n
(make-tensor (list m n) val)  ;; m*n filled with val
(rand m n)                ;; m*n random values

;; Operations
(tensor-add a b)          ;; element-wise add
(tensor-sub a b)          ;; element-wise subtract
(tensor-mul a b)          ;; element-wise multiply
(tensor-div a b)          ;; element-wise divide
(tensor-dot a b)          ;; dot product
(matmul A B)              ;; matrix multiply (auto-dispatches SIMD/BLAS/GPU)
(transpose M)             ;; transpose
(norm v)                  ;; L2 norm
(trace M)                 ;; sum of diagonal
(outer u v)               ;; outer product
(tensor-sum v)            ;; sum all
(tensor-mean v)           ;; mean
(tensor-reduce v f init)  ;; custom reduction
(tensor-reduce-all M f init)  ;; reduce entire tensor
(flatten M)               ;; flatten to 1D
(tensor-shape M)          ;; get dimensions
```

## Automatic Differentiation

<!-- doc-example: skip fragment: cheat-sheet entries using assumed bindings/handles (lst, x, v, z, M, A, B, canvas, f, etc.), not a complete program -->
```scheme
;; Symbolic (compile-time)
(diff (* x x) x)          ;; -> (* 2 x)

;; Forward-mode (dual numbers)
(derivative f x)          ;; df/dx at x

;; Reverse-mode (computation graphs)
(gradient f v)            ;; nabla f at v
(jacobian f v)            ;; Jacobian matrix
(hessian f v)             ;; Hessian matrix

;; Vector calculus
(divergence F v)          ;; div(F) at v
(curl F v)                ;; curl(F) at v (3D)
(laplacian f v)           ;; laplacian(f) at v
(directional-derivative f v dir)
```

### Arbitrary-Order AD (Taylor Towers)

See the [Automatic Differentiation guide](guide/AUTOMATIC_DIFFERENTIATION.md)
for the full walkthrough.

<!-- doc-example: skip fragment: cheat-sheet entries using assumed bindings/handles (lst, x, v, z, M, A, B, canvas, f, etc.), not a complete program -->
```scheme
;; Core tower builtins (no require needed)
(taylor f x k)                    ;; k+1 Taylor coefficients c[0..k] of f at x
(derivative-n f x k)              ;; the k-th derivative f^(k)(x), any order
                                   ;; exact (bignum/rational) when x is exact
                                   ;; and f uses only +,-,*,/,non-negative expt
;; Derivative passes can nest at arbitrary depth, subject to available memory.

(require core.ad.guw)
(mixed-partial f xs idxs)         ;; e.g. (mixed-partial f xs '(0 1 1)) = d^3f/dx0dx1^2
(gradient-n f xs order)           ;; full order->=3 symmetric derivative tensor
(taylor-propagate f xs v k)       ;; Taylor coefficients of g(t) = f(xs + t*v)

(require core.ad.taylor_models)
(taylor-model f x0 r k)           ;; validated AD: polynomial + interval remainder
(tm-range tm)                     ;; guaranteed range enclosure, a (lo . hi) pair
(tm-eval tm x)                    ;; guaranteed point enclosure at x

(require core.ad.sparse_guw)
(sparse-hessian f xs)             ;; sparse Hessian via colored reverse-over-Taylor
(sparse-hessian-nonzeros sp)      ;; nonzero (i j) index pairs

(require core.ad.taylor_numerics)
(taylor-ode-solve f y0 t0 t1 k n) ;; order-k constant-step scalar IVP solver
(taylor-root f x0 k)              ;; Householder root refinement (k=1 Newton, k=2 Halley)
(taylor-inverse-series f x0 k)    ;; Taylor series of f^-1 via Lagrange inversion
```

## Exact Arithmetic

```scheme
;; Bignums (automatic promotion beyond 64-bit)
(expt 2 256)              ;; arbitrary precision integer
(* 99999999999999999 99999999999999999)  ;; exact result

;; Rational numbers
1/3                        ;; rational literal
(+ 1/3 1/6)               ;; -> 1/2 (exact)
(* 2/3 3/4)               ;; -> 1/2 (auto-reduces)
(numerator 3/7)            ;; -> 3
(denominator 3/7)          ;; -> 7

;; Exactness predicates
(exact? 42)                ;; -> #t
(exact? 1/3)               ;; -> #t
(inexact? 3.14)            ;; -> #t

;; Conversion
(exact->inexact 1/3)       ;; -> 0.3333333333333333
(inexact->exact 0.5)       ;; -> 1/2
(rationalize 3.14 0.01)    ;; -> 22/7

;; number->string / string->number with bignums
(number->string (expt 2 128))
(string->number "999999999999999999999")  ;; -> bignum

;; Exact roots and exact expt
(sqrt 4/9)                 ;; -> 2/3   exact
(sqrt 16)                  ;; -> 4     exact
(expt 8 1/3)               ;; -> 2     exact rational exponent, exact root
(expt 2/3 -3)              ;; -> 27/8  rational base, negative exponent
(expt 1/3 50)              ;; -> 1/717897987691852588770249
(sqrt 2)                   ;; -> 1.4142135623730951  (no exact root)

;; Exact values survive literals, quotes and vectors
#(1/2 3 1.5 123456789012345678901234567890)
'123456789012345678901234567890          ;; exact, quoted or evaluated
`(x ,(/ 1 3))                            ;; -> (x 1/3)
(tensor 1/2 2/3)                         ;; -> #(0.5 0.6666666666666666)
                                         ;;    tensors are dense f64 by
                                         ;;    construction; #(...) stays exact

;; Exactness through differentiation follows the runtime value
(derivative (lambda (x) (* x x)) 1/3)    ;; -> 2/3   exact
```

Everything above answers identically on the native engine and the bytecode VM.

## Complex Numbers

<!-- doc-example: skip fragment: cheat-sheet entries using assumed bindings/handles (lst, x, v, z, M, A, B, canvas, f, etc.), not a complete program -->
```scheme
;; Creation
(make-rectangular 3.0 4.0)    ;; 3+4i
(make-polar 5.0 0.927)        ;; r*e^(i*theta)

;; Accessors
(real-part z)              ;; real component
(imag-part z)              ;; imaginary component
(magnitude z)              ;; |z| = sqrt(a^2 + b^2)
(angle z)                  ;; arg(z) in radians

;; Arithmetic (all standard ops work)
(+ z1 z2)                 ;; complex addition
(* z1 z2)                 ;; complex multiplication
(/ z1 z2)                 ;; complex division (Smith's formula)
(sqrt (make-rectangular -1.0 0.0))  ;; -> +i   (zero real part elided)
(exp (make-rectangular 0.0 pi))     ;; -> -1+0i (Euler's identity)

;; Predicates
(complex? z)               ;; -> #t
(number? z)                ;; -> #t
```

## Continuations & Exception Handling

<!-- doc-example: skip fragment: illustrative call/cc shapes; the full-page examples above cover real uses -->
```scheme
;; First-class continuations
(call/cc (lambda (k)       ;; capture continuation
  (+ 1 (k 42))))           ;; -> 42

(call-with-current-continuation  ;; long form
  (lambda (k) (k 99)))

;; Dynamic wind (resource management)
(dynamic-wind
  before-thunk              ;; called on entry
  body-thunk                ;; main computation
  after-thunk)              ;; called on exit (even via continuation)

;; Exception handling
(guard (exn                 ;; try/catch equivalent
        ((string? exn) (string-append "caught: " exn))
        (#t "unknown error"))
  (raise "error message"))

(with-exception-handler     ;; low-level handler
  handler-proc
  thunk)

;; Raise exceptions
(raise value)               ;; raise any value as exception
(error "boom" 1 2)          ;; raise an R7RS error-object with irritants 1 2

;; R7RS condition-object accessors (bound inside guard)
(guard (e (#t (list (error-object-message e) (error-object-irritants e))))
  (error "boom" 1 2))       ;; -> ("boom" (1 2))
(error-object? e)           ;; -> #t for an (error ...)-raised condition

;; Standard ports are parameters; implicit I/O follows their current binding.
(define out (open-output-string))
(parameterize ((current-output-port out)) (display "ok"))
(get-output-string out)     ;; -> "ok"

;; Record predicates distinguish types and reject ordinary vectors.
(define-record-type point
  (make-point x y) point?
  (x point-x) (y point-y))
(point? (make-point 1 2))   ;; -> #t

;; Multiple values
(values 1 2 3)              ;; return multiple values
(call-with-values
  (lambda () (values 1 2))
  +)                        ;; -> 3
```

## Parallel Primitives

<!-- doc-example: skip fragment: cheat-sheet entries using assumed bindings/handles (lst, x, v, z, M, A, B, canvas, f, etc.), not a complete program -->
```scheme
;; Parallel versions of standard HOFs
(parallel-map f lst)           ;; map across cores
(parallel-filter pred lst)     ;; filter across cores
(parallel-fold f init lst)     ;; parallel reduction
(parallel-for-each f lst)      ;; parallel side effects

;; Futures (explicit concurrency)
(define f (future thunk))      ;; spawn computation
(force f)                      ;; wait for result

;; Parallel execute (multiple thunks)
(parallel-execute thunk1 thunk2 thunk3)

;; Auto falls back to sequential for small inputs
```

## GPU Acceleration

<!-- doc-example: skip fragment: cheat-sheet entries using assumed bindings/handles (lst, x, v, z, M, A, B, canvas, f, etc.), not a complete program -->
```scheme
;; Automatic dispatch (matmul selects SIMD/BLAS/GPU by cost model)
(matmul A B)                   ;; fastest backend auto-selected

;; Explicit GPU operations
(gpu-matmul A B)               ;; force GPU matrix multiply
(gpu-elementwise * A B)        ;; binary element-wise GPU op: + - * /
(gpu-reduce + M)               ;; full-tensor GPU reduction: + mean max min
(gpu-softmax v)                ;; softmax on GPU
(gpu-transpose M)              ;; GPU transpose

;; Explicit GPU forms use the same tensor result shapes as matmul,
;; tensor-add/sub/mul/div, tensor-sum/mean/max/min, softmax, and transpose.
;; They fall back to CPU when the selected backend is unavailable or too small.

;; Backends: SIMD | Apple Accelerate AMX (~1.1 TFLOPS)
;;           | Metal (macOS, df64 + Ozaki-II) | CUDA (Linux, native f64 + Blackwell SM120 Ozaki-II)

;; Generalized Ozaki Scheme II — (require math.ozaki)
;; High-precision f64 GEMM via 256-bit CRT on CPU, Apple Metal, and NVIDIA CUDA
(ozaki-select-scheme 'int8 1024)        ;; K-adaptive channel table ('int8|'fp8-e4m3|'fp6-e2m3|'fp4-e2m1|'int4)
(ozaki-scheme-gemm-count scheme)        ;; low-precision GEMM count Q
(ozaki-exact-for-k? moduli k)           ;; verify coprimality and dynamic range for inner dim K
```

## Consciousness Engine

<!-- doc-example: skip fragment: `?y` and related bindings are assumed -->
```scheme
;; Logic variables and unification
(define s (make-substitution))     ;; empty substitution
(define s1 (unify ?x 42 s))       ;; bind ?x to 42
(walk ?x s1)                      ;; -> 42
(unify ?x ?y s)                   ;; bind ?x and ?y together

;; Predicates
(logic-var? ?x)                ;; -> #t
(substitution? s)              ;; -> #t

;; Knowledge bases
(define kb (make-kb))
(kb-assert! kb (make-fact 'parent 'alice 'bob))
(kb-query kb (make-fact 'parent 'alice ?child))
                               ;; -> ({?child -> bob}): one substitution per matching fact
(walk ?child (car (kb-query kb '(parent alice ?child))))  ;; -> bob
(kb? kb)                       ;; -> #t
(fact? f)                      ;; -> #t

;; Factor graphs (probabilistic inference)
(define fg (make-factor-graph n dims))   ;; n variables; dims tensor gives states per var
(fg-add-factor! fg var-indices cpt)      ;; var-indices is a tensor, cpt is a tensor
(fg-infer! fg iterations)                ;; belief propagation
(fg-update-cpt! fg factor-idx new-cpt)   ;; update factor's CPT (learning)
(factor-graph? fg)                       ;; -> #t

;; Free energy
(free-energy fg observations)            ;; surprise measure
;; observations: #(var_idx observed_state) pairs (single pair = #(0 1))
(expected-free-energy fg action-var action-state)  ;; EFE for action selection

;; Global workspace (consciousness)
(define ws (make-workspace dim max-modules))     ;; e.g. (make-workspace 3 4)
(ws-register! ws "name" module-closure)          ;; closure returns (cons salience #(...))
(ws-step! ws)                                    ;; competition + broadcast (1 arg)
(workspace? ws)                                  ;; -> #t
```

## Signal Processing

<!-- doc-example: skip fragment: cheat-sheet entries using assumed bindings/handles (lst, x, v, z, M, A, B, canvas, f, etc.), not a complete program -->
```scheme
;; FFT / Inverse FFT
(fft signal)                   ;; Fast Fourier Transform
(ifft spectrum)                ;; Inverse FFT

;; Window functions
(hamming-window n)             ;; Hamming window of size n
(hann-window n)                ;; Hann window of size n

;; Convolution
(convolve signal kernel)       ;; linear convolution

;; FIR filter
(fir-filter coeffs signal)     ;; finite impulse response

;; IIR filter
(iir-filter b-coeffs a-coeffs signal)  ;; infinite impulse response

;; Filter design
(butterworth-lowpass order cutoff)     ;; Butterworth lowpass
```

## Web Platform (WASM)

<!-- doc-example: skip fragment: cheat-sheet entries using assumed bindings/handles (lst, x, v, z, M, A, B, canvas, f, etc.), not a complete program -->
```scheme
;; Compile: eshkol-run prog.esk --wasm -o prog.wasm

;; DOM manipulation
(web-create-element tag)           ;; create element
(web-set-text-content elem text)   ;; set text content
(web-add-event-listener elem event handler)  ;; attach handler

;; Canvas API
(define ctx (web-get-context-2d canvas))    ;; get 2D drawing context
(web-canvas-clear-rect ctx x y w h)          ;; clear a rect
(web-canvas-fill-style ctx color)
(web-canvas-fill-rect ctx x y w h)
(web-canvas-begin-path ctx)
(web-canvas-arc ctx cx cy r 0 6.283185)       ;; circle via full-turn arc
(web-canvas-stroke ctx)
(web-canvas-fill-text ctx text x y)           ;; draw text
(web-request-animation-frame callback)
```

## Math Functions

<!-- doc-example: skip pseudo-code: a bare list of builtin names, not code -->
```scheme
;; Arithmetic
+ - * / abs floor ceiling round truncate
modulo remainder quotient gcd lcm min max expt

;; Trigonometric
sin cos tan asin acos atan atan2
sinh cosh tanh asinh acosh atanh

;; Exponential
exp log log10 log2 sqrt pow

;; Directed rounding (no AD; both engines)
fl-next-up fl-next-down
```

```scheme
(fl-next-up 1.0)      ;; -> 1.0000000000000002
(fl-next-down 1.0)    ;; -> 0.9999999999999999
```
The primitive beneath certified enclosures — `ia+`/`ia*`/`ia-sqrt`/... and the
rigorous Taylor models `tm-var`/`tm+`/`tm*`/`tm-bound`/`tm-prove-bound`, all
reached with `(require core.ad.taylor_models)`.

## Type Predicates

<!-- doc-example: skip fragment: cheat-sheet entries using assumed bindings/handles (lst, x, v, z, M, A, B, canvas, f, etc.), not a complete program -->
```scheme
(null? x)    (pair? x)     (list? x)
(number? x)  (integer? x)  (real? x)
(complex? x) (rational? x)
(exact? x)   (inexact? x)
(string? x)  (char? x)     (symbol? x)
(vector? x)  (procedure? x)
(zero? x)    (positive? x) (negative? x)
(even? x)    (odd? x)
(boolean? x) (port? x)

;; Consciousness engine types
(logic-var? x)     (substitution? x)
(kb? x)            (fact? x)
(factor-graph? x)  (workspace? x)
```

## Static Type Checking (strict mode)

<!-- doc-example: skip fragment: `xs`/`s` are assumed bindings -->
```scheme
;; Checked ascription — trusted assertion to the checker, runtime no-op.
;; A provably impossible ascription is reported at compile time:
;;   (the string (+ 1 2))  ;; warning (fatal under --strict-types)
(the number (car xs))     ;; tell the checker this is a number
(the string s)

;; Predicate-guarded narrowing (if / and), cancelled at set!
(if (number? x) (+ x 1) 0)        ;; x : number in then-branch
(and (pair? p) (car p))           ;; p : pair for (car p)
;; narrowing predicates: number? integer? string? symbol?
;;                       pair? null? vector? procedure?

;; Sum-type annotations honored on named-let params;
;; numeric-tower join for recursive accumulators.

;; Linear Qubit — must be used exactly once
(define (h (q : Qubit)) ...)      ;; use-exactly-once enforced
```

## I/O

<!-- doc-example: skip fragment: `x`/`fmt`/`args`/`path` are assumed bindings -->
```scheme
(display x)               ;; print value
(newline)                 ;; print newline
(printf fmt args...)      ;; formatted print

;; Files
(open-input-file path)
(open-output-file path)
(read-line port)
(read-char port)
(peek-char port)
(write-string str port)
(close-port port)
```

## Networking & Streaming (v1.4.0-connection)

<!-- doc-example: skip fragment: cheat-sheet entries using assumed bindings (sock, ws, stream, ctx, host, port), not a complete program -->
```scheme
;; TCP / UDP / Unix sockets — (require core.net)
(tcp-listen host port)            ;; listener handle
(tcp-connect host port)           ;; connected socket
(tcp-accept listener)             ;; one connection
(tcp-read sock n)                 ;; read up to n bytes
(tcp-write sock data)             ;; bytes written
(tcp-read! sock buf)              ;; fill a caller-owned buffer
(tcp-write-all! sock buf)         ;; write it all or raise
(tcp-shutdown sock how)           ;; half-close
(tcp-close sock)
(udp-bind host port)
(udp-sendto sock host port data)
(udp-recvfrom sock n)
(unix-socket-connect path)        ;; local IPC
(net-local-port sock)             ;; also -address / -peer- variants
(net-nonblocking! sock #t)
(net-cancel! sock)

;; Scoped: closes on normal return AND on a raise
(call-with-tcp-listener host port proc)
(call-with-tcp-connection host port proc)
(call-with-tcp-accept listener proc)
(call-with-udp-socket host port proc)

;; Structured failures
(network-error? e) (network-error-code e)
(network-error-operation e) (network-error-reason e)

;; TLS — (require core.tls)
(tls-available?)                  ;; check, never assume
(tls-client-context)
(tls-server-context cert key)
(tls-connect ctx host port)
(tls-read session n) (tls-write-all! session buf)
(tls-session-close session) (tls-context-close ctx)
(call-with-tls-client host port proc)
(tls-error? e)

;; HTTP/1.1
(http-request ...)                ;; client
(http-server-create port)         ;; non-blocking server
(http-server-accept server)
(http-server-respond conn status content-type body)
(http-server-close server)
;; (require core.http_server) for the parser/router
(http-request-method req) (http-request-path req)
(http-request-header req "host") (http-request-body req)

;; WebSocket
(websocket-connect url)
(websocket-send ws text) (websocket-send-binary ws bytes)
(websocket-receive ws) (websocket-close ws)

;; Server-Sent Events — bounded by an admission ticket and a deadline
(call-with-http-sse-stream conn proc)
(sse-admit! ...) (sse-send! stream event)
(sse-progress! stream ...) (sse-finish! stream) (sse-cancel! stream)
(sse-deadline-ms stream)
```

Compile with `--strict-resources` (ADR-0056) to have the compiler require every
socket, TLS session, file and region to be used exactly once.

## C Interop

<!-- doc-example: skip pseudo-code: a grammar shape; return-type/name/param-types are metavariables -->
```scheme
(extern return-type name param-types...)
(extern void printf char* ...)
(extern double sin double)

;; With aliasing
(extern void log :real printf char* ...)
```

## Low-Level Memory & Hardware Layouts (v1.4.0-connection)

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
(field-ref packet-hdr base len)             ;; -> 64
(offsetof packet-hdr len)                   ;; -> 6
```

<!-- doc-example: skip fragment: cheat-sheet entries using assumed layout/pointer bindings -->
```scheme
;; Layout queries & typed field access (native LLVM, VM, and WASM parity)
(sizeof Layout)  (alignof Layout)  (offsetof Layout field)  (bit-offset Layout field)
(field-addr Layout ptr field)
(field-ref Layout ptr field)           (field-set! Layout ptr field val)
(volatile-field-ref Layout ptr field)  (volatile-field-set! Layout ptr field val)

;; Raw pointers, volatile/atomic memory, fences & inline assembly
(null-ptr)  (addr-of obj)  (ptr-add ptr offset)  (ptr->usize p)  (usize->ptr n)
(volatile-load 'i64 ptr)               (volatile-store! 'i64 ptr val)
(atomic-load 'i64 ptr 'seq-cst)        (atomic-store! 'i64 ptr val 'seq-cst)
(atomic-fetch-add! 'i64 ptr 1 'seq-cst)
(atomic-compare-exchange! 'i64 ptr expected desired 'seq-cst 'acquire)
(compiler-fence 'seq-cst)              (memory-fence 'seq-cst)
(unsafe-asm "nop" "" '())              ;; inline assembly (native/kernel)
```

## Verified BLC Linking (`core.blc_link`)

```scheme
(require core.blc)
(require core.blc_link)

(define id (blc-lam (blc-var 1)))
(define packed (blc8-pack id))             ;; packed octets (MSB-first, zero-padded)
(define linked (blc8-link packed packed))  ;; compose two closed packed terms
(blc-closed? (blc8-artifact linked))       ;; -> #t (decode single closed frame, or #f)
```

## Standard Library (require stdlib)

<!-- doc-example: skip fragment: `f`/`g`/`x`/`pred` are assumed bindings -->
```scheme
;; Combinators
(compose f g)             ;; (f (g x))
(identity x)              ;; x
(constantly x)            ;; (lambda (_) x)
(flip f)                  ;; swap arguments
(negate pred)             ;; (not (pred x))

;; Currying
(curry2 f)                ;; curry 2-arg function
(curry3 f)                ;; curry 3-arg function
(partial2 f x)            ;; bind first arg

;; List utilities
(iota n)                  ;; (0 1 ... n-1)
(iota n start)            ;; SRFI-1: n elements from start
(iota n start step)       ;; SRFI-1: n elements, given step
(iota-from n start)       ;; same as (iota n start)
(iota-step n start step)  ;; same as (iota n start step)
(repeat n x)              ;; n copies of x
(sort lst less?)          ;; merge sort
(partition pred lst)      ;; split by predicate
(all? pred lst)           ;; all satisfy?
(none? pred lst)          ;; none satisfy?
(count-if pred lst)       ;; count matches

;; ML utilities
(gradient-descent loss params lr steps)
```

## Math Library

<!-- doc-example: skip fragment: cheat-sheet entries using assumed bindings/handles (lst, x, v, z, M, A, B, canvas, f, etc.), not a complete program -->
```scheme
;; Linear algebra
(det M n)                 ;; determinant
(inv M n)                 ;; inverse
(solve A b n)             ;; solve Ax=b
(cross u v)               ;; 3D cross product
(dot u v)                 ;; dot product
(normalize v)             ;; unit vector

;; Numerical methods
(power-iteration A n max tol)  ;; eigenvalue
(integrate f a b n)            ;; Simpson's rule
(newton f df x0 tol max)       ;; root finding

;; Statistics
(variance v)
(std v)
(covariance u v)
```

## REPL Commands

```
:help        Show help
:quit        Exit REPL
:env         Show symbols
:load FILE   Load file
:reload      Reload last
:time EXPR   Time execution
:ast EXPR    Show AST
:clear       Clear screen
:history     Show history
```

## CLI Options

```bash
eshkol-run [options] file.esk

-h, --help          Help
-d, --debug         Debug mode
-a, --dump-ast      Dump AST
-i, --dump-ir       Dump LLVM IR
-o, --output FILE   Output binary name
-c, --compile-only  Object file only
-O0, -O1, -O2, -O3  Optimization level (applies to both AOT -o and JIT -r/-e)
-l LIB              Link library
-L PATH             Library path
-n, --no-stdlib     Skip stdlib
-e, --eval EXPR     JIT-evaluate one expression
-r, --run FILE      JIT-compile and run in memory (no artifact written)
--shared-lib        Link a shared library (C-ABI exports; add -c for an object)
--wasm              WebAssembly output
--profile NAME      Execution profile: hosted-native, hosted-wasm, hosted-vm,
                    freestanding-kernel-native, freestanding-mcu-native,
                    freestanding-vm, embedded-vm
-B, --emit-eskb P   Emit a bytecode-VM ESKB module to P
--strict-types      Treat all type diagnostics as fatal compile errors (`--types=strict`)
--strict-resources  Enforce compile-time linear resource tracking (ADR-0056)
--unsafe            Skip static type and ownership checks for legacy programs
--version           Version string
--features          This build's compile-time capabilities, as KEY=VALUE lines
--abi-fingerprint   The object-ABI fingerprint (ADR-0012) this build uses
```

Machine-driven use: `eshkol-repl --machine` speaks **EREPL v1**, a versioned
JSON request/response protocol over the original READY/DONE/FAIL framing, with
`tools/erepl_client.py` as the reference client. See
[reference/runtime/eshkol-repl.md](reference/runtime/eshkol-repl.md).
