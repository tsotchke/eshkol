---
name: eshkol
description: Write, run, debug, or review Eshkol .esk programs, including Scheme modules, automatic differentiation, tensors, lexical regions, and native or VM builds. Use when the project or request targets Eshkol.
---

# Eshkol v1.4.0-connection

Start with an existing `.esk` file or a small input with a known result. Keep the project's execution target. A successful native JIT run only establishes behavior on that path.

## Choose a command

- Explore an expression interactively with `eshkol-repl`.
- Run a source file with `eshkol-run -r main.esk`.
- Compile a native executable with `eshkol-run main.esk -o main`. Run it separately with `./main` on Unix.
- Emit VM bytecode with `eshkol-run --profile hosted-vm --emit-eskb main.eskb main.esk`. Pair a VM profile with `--emit-eskb`. Compilation alone does not execute the program.

If installation is requested, choose the command for the user's platform. The one-line installers use the published SDK archives and default to the `lite` variant.

- macOS or Linux — `curl -fsSL https://eshkol.ai/install.sh | sh`
- Windows PowerShell — `irm https://eshkol.ai/install.ps1 | iex`
- Homebrew on macOS — `brew install tsotchke/eshkol/eshkol`

## Write a complete file

Use Scheme prefix notation. Import a module by its dotted name with `require`. Put recursive local procedures in `letrec`, using a `lambda` for each procedure binding.

```scheme
(require core.list.higher_order)

(define (fact-letrec n)
  (letrec ((fact (lambda (k) (if (= k 0) 1 (* k (fact (- k 1)))))))
    (fact n)))

(display (fact-letrec 5))
(newline)
(display (map1 (lambda (x) (* x 2)) (list 1 2 3 4 5)))
(newline)
```

Save as `main.esk` and run with `eshkol-run -r main.esk`. Expect two lines.

```text
120
(2 4 6 8 10)
```

Use `display` for program output. It adds no separator or line ending. Use `(newline)` explicitly, even if the REPL echoes the last expression on its own line.

## Differentiate a function

Use the built-in AD operators directly. Calling `derivative` with just a function returns a callable derivative. Supply a point as the second argument for an immediate value.

```scheme
(define (f x) (* x x))
(define df (derivative f))
(display (df 3.0))
(newline)
(display (derivative (lambda (x) (* x x)) 5.0))
(newline)
```

For several variables, pass a function of **one vector** and a vector of coordinates. Use `gradient` and `hessian` for scalar output. Use `jacobian` when the function returns a vector.

```scheme
(define (loss v)
  (+ (* (vref v 0) (vref v 0))
     (* (vref v 1) (vref v 1))))
(define (field v)
  (vector (* (vref v 0) (vref v 1))
          (* (vref v 0) (vref v 0))))

(display (gradient loss (vector 3.0 4.0)))
(newline)
(display (hessian loss (vector 1.0 1.0)))
(newline)
(display (jacobian field (vector 2.0 3.0)))
(newline)
```

Check the gradient against the components 6 and 8. The Hessian of this loss has 2 on the diagonal and 0 elsewhere. The rows of the Jacobian are (3, 2) and (4, 0).

## Work with tensors

Use `reshape` with a flat numeric vector and separate dimension arguments. For matrix multiplication the inner dimensions must match. Here the result has shape 2 by 2.

```scheme
(define A (reshape #(1.0 2.0 3.0 4.0 5.0 6.0) 2 3))
(define B (reshape #(7.0 8.0 9.0 10.0 11.0 12.0) 3 2))
(define C (tensor-matmul A B))
(display C)
(newline)
```

## Scope temporary allocations

Ownership-Aware Lexical Regions (OALR) group allocations in arenas. Use `with-region` around temporary work. Its value is the last expression. Values that escape remain live, so returning a small result limits what the caller retains.

```scheme
(define (numbers n base)
  (let loop ((i 0) (acc '()))
    (if (= i n) acc (loop (+ i 1) (cons (+ base i) acc)))))
(define (sum xs)
  (if (null? xs) 0 (+ (car xs) (sum (cdr xs)))))
(define (subtotal n)
  (with-region (sum (numbers n 0))))

(display (subtotal 5))
(newline)
```

This computes 10 and lets the temporary list leave scope. For an explicitly named region, use a quoted name such as `(with-region 'scratch (+ 1 2) (* 5 6))`.

## Check the result

- Keep exact inputs when the answer must be exact. `(+ 1/3 1/6)` gives `1/2`. A decimal like `0.1` introduces inexact arithmetic. Check floating-point results with an appropriate tolerance.
- Check a module's `provide` declarations before using an export. For example, `core.list.higher_order` maps to `lib/core/list/higher_order.esk`. Check the [Scheme compatibility guide](https://eshkol.ai/content/breakdown_scheme_compatibility.html) before borrowing a form from Racket or Common Lisp.
- Check the exit status and actual values on the requested engine. For differences between native and VM execution, reduce the example to a small input and consult [VM parity](https://eshkol.ai/content/vm_parity.html).
- Use the [documentation index](https://eshkol.ai/llms.txt) for topic links and the [repository](https://github.com/tsotchke/eshkol) for runnable examples and tests.
