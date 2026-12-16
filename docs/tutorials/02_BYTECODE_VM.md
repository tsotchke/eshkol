# Tutorial 2: The Eshkol Bytecode VM

Eshkol has two execution backends: the **LLVM native compiler** (AOT, fast,
produces machine code) and the **bytecode VM** (interpreted, portable,
instant startup). This tutorial shows you when and how to use each.

---

## When to Use What

| Feature | LLVM Backend | Bytecode VM |
|---|---|---|
| Startup time | ~100ms (compile first) | Instant |
| Execution speed | Native (fast) | Interpreted (~10-50x slower) |
| Output format | Platform binary | `.eskb` portable bytecode |
| Autodiff | Full (forward + reverse) | Forward-mode + bounded reverse-mode AD |
| Platform | Requires an LLVM toolchain (18-24) | Runs anywhere (including WASM) |
| Best for | Production, performance | REPL, prototyping, web, scripting |

**Rule of thumb:** Use the LLVM backend for anything performance-sensitive.
Use the VM for quick iteration, the REPL, and the browser.

---

## Part 1: Running Code in the REPL

The REPL uses the LLVM JIT backend by default:

```bash
$ eshkol-repl
  (ASCII banner)

  Version 1.3.5-evolve | Type :help for commands | Type :examples for demos
  Press Ctrl+D or type (exit) to quit

eshkol> (+ 1 2 3)
6
eshkol> (define (fib n) (if (< n 2) n (+ (fib (- n 1)) (fib (- n 2)))))
eshkol> (fib 10)
55
eshkol> :quit
Goodbye!
```

Every expression is JIT-compiled to native code and executed. Definitions
persist across evaluations — you can incrementally build up a program.

### Hot Reload

The REPL supports live redefinition. Redefine any function or variable and
all subsequent calls use the new definition:

```scheme
> (define (greet name) (display "Hello, ") (display name) (newline))
> (greet "Alice")
Hello, Alice
> (define (greet name) (display "Hey ") (display name) (display "!") (newline))
> (greet "Alice")
Hey Alice!
```

This works for functions, variables, lambdas, and even across closures
that reference the redefined name.

---

## Part 2: Compiling to Native Code

For production, compile to a native binary:

```bash
# Compile
$ eshkol-run program.esk -o program

# Run
$ ./program
```

Add optimization:

```bash
$ eshkol-run program.esk -o program -O 2
```

Optimization levels: 0 (none), 1 (basic), 2 (full), 3 (aggressive).

---

## Part 3: Compiling to Bytecode

Emit portable ESKB bytecode alongside native compilation:

```bash
# Compile to both native AND bytecode
$ eshkol-run program.esk -o program -B program.eskb
```

The `.eskb` file is a section-based binary container:

- Header with magic bytes and version
- Instruction stream (64 core opcodes)
- Constant pool (numbers, strings, symbols)
- Local variable table
- CRC32 integrity check

---

## Part 4: The VM Architecture

The bytecode VM is a hybrid register+stack machine:

- **64 core opcodes** — arithmetic, control flow, function calls, data structures
- **555+ native call IDs** — builtins accessible from bytecode via `OP_NATIVE_CALL`
- **Arena memory** — same OALR system as the native backend, zero GC
- **Closure support** — first-class functions with captured environments
- **Tail call optimization** — proper tail calls for unbounded recursion

### Runtime evaluation environments

ESKB images emitted by the v1.4 writer carry optional top-level binding
metadata. The VM rebuilds that environment on load, allowing `eval` with
`interaction-environment` to resolve and mutate live user bindings, including
boxed bindings. Older images remain loadable; they support literal and builtin
evaluation but fail closed for source names whose metadata was not persisted.
The supported persisted surface is the top-level interaction environment;
nested lexical `eval` environments are not serialized and remain unsupported.

### Browser project files

In the playground, select source files or a project folder before evaluating a
form that uses `include`, `include-ci` or a relative `load`. Folder selection
preserves subdirectories. Embedders can pass an `eshkolFiles` object to the
`EshkolVM` factory. Its keys are virtual project paths and its values are UTF-8
source strings. The exported `run_program_at(source, path)` resolves nested
loads relative to the entry file and returns the guest status.

### Key Opcodes

| Opcode | Description |
|---|---|
| `PUSH` | Push constant onto stack |
| `POP` | Pop top of stack |
| `ADD`, `SUB`, `MUL`, `DIV` | Arithmetic |
| `CALL` | Call function (push frame, jump) |
| `OP_NATIVE_CALL` | Call native builtin by ID |
| `RET` | Return from function |
| `JMP`, `JZ` | Unconditional/conditional jump |
| `MAKE_CLOSURE` | Create closure with captured variables |
| `GET_LOCAL`, `SET_LOCAL` | Access local variables |
| `CONS`, `CAR`, `CDR` | List operations |
| `TAIL_CALL` | Tail-recursive call (reuse frame) |

---

## Part 5: The Browser REPL

The VM compiles to WebAssembly, powering the browser REPL at
[eshkol.ai](https://eshkol.ai). Everything you type in the browser runs
through the same 64-opcode core ISA:

```scheme
;; These all work in the browser REPL:
(define (factorial n)
  (if (= n 0) 1
      (* n (factorial (- n 1)))))

(display (factorial 20))
;; => 2432902008176640000

;; Exact arithmetic (bignums)
(display (expt 2 64))
;; => 18446744073709551616

;; Higher-order functions
(display (map (lambda (x) (* x x)) '(1 2 3 4 5)))
;; => (1 4 9 16 25)

;; Autodiff (forward-mode dual numbers)
(define (f x) (* x x x))
(display (derivative f 2.0))
;; => 12.0
```

---

## Part 6: VM vs LLVM Feature Parity

Most features work in both backends. Key differences:

| Feature | LLVM | VM |
|---|---|---|
| Forward-mode AD | Yes | Yes (dual numbers) |
| Reverse-mode AD | Yes | Bounded scalar Wengert-tape API (`reverse-gradient`) |
| Gradient/Jacobian/Hessian | Yes | Available: forward carrier passes for gradient/Jacobian; higher-order AD for Hessian |
| Tensors | Yes (N-dimensional) | Yes (1D) |
| Complex numbers | Yes | Yes |
| Bignums + Rationals | Yes | Yes |
| call/cc | Yes | Yes |
| dynamic-wind | Yes | Yes |
| Parallel primitives | Yes | No |
| GPU acceleration | Yes (Metal/CUDA) | No |
| XLA backend | Yes | No |

API availability and differentiation algorithm are separate questions. The VM's
gradient and Jacobian operators use forward carrier passes, while Hessians use
higher-order seeded AD passes. The separate `reverse-gradient` operator records
supported scalar arithmetic on a Wengert tape. These paths have their own
operation and carrier limits; their presence does not establish general tensor
reverse-mode parity or guarantee a diagnostic for every unsupported composition.
The dispatch and implementations are in `lib/backend/vm_native.c`.

---

*Next: Tutorial 3 — The Weight Matrix Transformer*
