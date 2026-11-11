# `eshkol-run` — Compiler & JIT Driver

`eshkol-run` is the primary entry point: it compiles `.esk` source to native
code (AOT), evaluates or runs it in-process via the LLVM JIT, emits object files
/ shared libraries / WebAssembly / VM bytecode, and dumps ASTs and IR.

```
Usage: eshkol-run [options] <input.esk|input.o> [input.esk|input.o]
       eshkol-run -e '<expression>'   (JIT evaluate expression)
       eshkol-run -r <file.esk>       (JIT run file)
```

Reported version: `Eshkol Compiler v1.3.5-evolve` (`--version`).

## Modes at a glance

| Mode | Invocation | Effect |
|------|-----------|--------|
| AOT compile + link | `eshkol-run in.esk -o out` | Produce a native executable |
| Object only | `eshkol-run -c in.esk -o in.o` | Emit an object file, no link |
| Shared library | `eshkol-run -s in.esk -o libin.so` | Emit a shared library |
| JIT run | `eshkol-run -r in.esk` | Compile in-memory and run immediately |
| JIT eval | `eshkol-run -e '(expr)'` | Evaluate one expression in-process |
| WebAssembly | `eshkol-run -w in.esk -o in.wasm` | Emit `.wasm` |
| VM bytecode | `eshkol-run --profile hosted-vm -B out.eskb in.esk` | Emit ESKB |

Multiple `.esk`/`.o` inputs may be given and are linked together.

## Full flag reference

### Output & compilation

| Flag | Alias | Meaning |
|------|-------|---------|
| `--output FILE` | `-o` | Output path (executable, object, `.so`, `.wasm`, per mode). A native executable or shared library is linked beside `FILE` and moved onto it in one step, so `FILE` is always a whole artifact; if `FILE` is a symbolic link, the link is replaced and its target is left as it was. Two compiles of the same `FILE` take turns: the second waits up to 30 s (`ESHKOL_OUTPUT_CLAIM_WAIT_SECONDS`) |
| `--compile-only` | `-c` | Compile to an intermediate object file (no link) |
| `--emit-object` | | Alias for `--compile-only` |
| `--shared-lib` | `-s` | Compile to a shared library |
| `-fPIC` | | Emit position-independent native AOT object code; redundant for WebAssembly and artifactless `-r` / `-e` |
| `--wasm` | `-w` | Compile to WebAssembly (`.wasm`) |
| `--no-stdlib` | `-n` | Do not auto-load the standard library |
| `--emit-depfile PATH` | | With `-o` / `--emit-object`, write a Makefile-format depfile listing the entry source plus every file reached transitively via `(load …)` / `(import …)` / `(require …)` |
| `--emit-eskb FILE` | `-B` | Compile to an ESKB bytecode container for the VM |

### JIT execution

| Flag | Alias | Meaning |
|------|-------|---------|
| `--run` | `-r` | JIT-run the given `.esk` file (compile in memory, execute). The file is a positional argument, not an option value: `--run=file.esk` is rejected |
| `--eval 'EXPR'` | `-e` | JIT-evaluate a single expression |

### Optimization & debugging

| Flag | Alias | Meaning |
|------|-------|---------|
| `--optimize N` | `-O` | LLVM optimization level: `0` none, `1` basic, `2` full, `3` aggressive |
| `--debug` | `-d` | Add debugging information inside the program |
| `--debug-info` | `-g` | Emit DWARF debug info (source-level lldb/gdb). Has no effect under `-r` / `-e`, and the driver warns when combined with them |
| `--dump-ast` | `-a` | Dump the AST to a `.ast` file |
| `--dump-ir` | `-i` | Dump LLVM IR to a `.ll` file |

On macOS, linked `-g` executables and shared libraries include an adjacent
`<output>.dSYM` bundle. Keep it with the matching binary for LLDB; intermediate
linker objects are removed. The compiler runs `dsymutil` from the selected C++
toolchain or `PATH`; `ESHKOL_DSYMUTIL` selects an explicit tool. A missing or
failing tool, or a bundle whose UUID differs from the binary, fails the build.
Object-only `-g -c` output keeps DWARF in the requested object file.

### Type checking

| Flag | Meaning |
|------|---------|
| `--types=gradual` | The default: nominal type mismatches are warnings and compilation continues |
| `--types=strict` | Every type error is fatal |
| `--strict-types` | Same as `--types=strict` |
| `--max-source-bytes=N` | Largest source text accepted (default `64M`; `0` removes the cap). Also `ESHKOL_MAX_SOURCE_BYTES`. Nesting **depth** has no limit. |
| `--max-pass-depth=N` | Levels of **code** nesting the compiler descends (default `1000`; `0` removes the count). Also `ESHKOL_MAX_PASS_DEPTH`. Quoted data is unaffected. |
| `--unsafe` | Skip static type and ownership checks for a legacy program. Runtime ascription checks still apply. |

"Fatal" is enforced, not advisory: under `--strict-types` a program with type
errors stops before code generation, the command exits **nonzero**, and **no
output binary is written**. In the default gradual mode the same programs report
`[WARN] Type warning: …` and compile as before.

**Failed dependent-type obligations are fatal in both modes** (ADR 0042): an
index that is not definitionally equal to the one a type requires, a universe
inconsistency, an ill-formed Pi, Sigma or family type. Only a program that writes a dependent type can incur one. The bytecode
VM refuses the same programs.

**Linearity violations are likewise fatal in both modes.** Gradual
typing governs how much the checker is required to INFER; it is not a licence to
compile a program the checker has PROVEN ill-formed. Cloning or dropping a value
of a linear type (`Qubit`) stops code generation, exits nonzero and writes no
binary with or without `--strict-types` — that is what makes the no-cloning
guarantee a type error rather than a convention. `--unsafe`, documented as
bypassing no-cloning for FFI and low-level work, still suppresses it silently.
The rule is enforced identically on the bytecode VM: `--profile hosted-vm
--emit-eskb` refuses a violating program and writes no `.eskb`, and the
standalone VM refuses to run one. See
[the specification, 3.6.8](../../COMPLETE_LANGUAGE_SPECIFICATION.md) for which
shapes are enforced and which are not yet.

### Search paths

| Flag | Alias | Meaning |
|------|-------|---------|
| `-I DIR` | | Add a source/module search path |
| `--lib NAME` | `-l` | Link a shared library into the executable |
| `--lib-path DIR` | `-L` | Add a directory to the library search path |
| `-D NAME[=VALUE]` | | Define a compile-time feature visible to `cond-expand`; the optional value is accepted for build-tool compatibility |

### Targets & profiles

| Flag | Meaning |
|------|---------|
| `--target TRIPLE` | Set the LLVM target triple (cross-compilation) |
| `--profile NAME` | Execution profile (see below) |
| `--emit-eskb FILE` / `-B FILE` | Emit Eshkol VM bytecode (ESKB). A VM profile requires this flag and writes only the admission-checked ESKB; without a VM profile the ESKB is written alongside the native artifact |
| `--require-vm-entry NAME` | Require a named VM entry in the emitted ESKB (VM profile only) |
| `--require-vm-entry-zero-arg NAME` | Require a named zero-argument VM entry in the emitted ESKB |

**Profiles:** `hosted-native`, `hosted-wasm`, `hosted-vm`,
`freestanding-kernel-native`, `freestanding-mcu-native`, `freestanding-vm`,
`embedded-vm`. See [`eshkol-vm-standalone`](eshkol-vm-standalone.md) for the ESKB
format and the VM profiles, and the [platform target matrix](../../platform/TARGET_SUPPORT_MATRIX.md)
for what each profile guarantees.

**Bare-metal targets.** With a freestanding profile, `--target` also accepts
the bare-metal spellings below. Each resolves to one machine description (CPU,
feature set, ABI, float ABI, code model) that the data layout, instruction
selection, ELF flags and ARM build attributes all follow; the object is
emitted with static relocations and per-function sections for a link script.

| `--target` | Machine | ABI |
|---|---|---|
| `thumbv7em-none-eabi` | Cortex-M4, ARMv7E-M Thumb-2, no FPU | AAPCS, soft float |
| `thumbv7em-none-eabihf` | Cortex-M4F, FPv4-SP-D16 | AAPCS-VFP, hard float |
| `aarch64-unknown-none` (also `-none-elf`, `aarch64-none-elf`) | ARMv8-A | AAPCS64 |
| `riscv32imac-unknown-none-elf` (also `riscv32-unknown-none-elf`) | RV32IMAC | ilp32 |
| `riscv64gc-unknown-none-elf` (also `riscv64-unknown-none-elf`) | RV64GC, medany | lp64d |
| `riscv64imac-unknown-none-elf` | RV64IMAC, medany | lp64 |

In freestanding profiles integer operators (`+ - * quotient remainder modulo`,
comparisons, `bitwise-*`, shifts) compile to native modular machine arithmetic
at the width of their machine-typed operands, and an `:export-symbol` function
whose parameters and return are machine-typed is exported with the platform C
ABI. The [embedded targets guide](../../platform/EMBEDDED_TARGETS.md) covers the
freestanding runtime subset, the reference boards and running images under QEMU.

### Info

| Flag | Alias | Meaning |
|------|-------|---------|
| `--help` | `-h` | Print help |
| `--version` | | Print version |
| `--features` | | Print this build's compile-time capabilities as `KEY=VALUE` lines (`version=`, `llvm-backend=`, `gpu=`, `gpu-metal=`, `gpu-cuda=`, `blas=`, `xla=`, `tensor-dtypes=`) and exit |
| `--abi-fingerprint` | | Print the object-ABI fingerprint this build was compiled against (ADR-0012, `inc/eshkol/abi_fingerprint.h`) as `KEY=VALUE` lines — `symbol=`, `version=`, `header_size=`, `subtype_offset=`, `payload_align=`, `runtime_header_size=` — then exit. `symbol=` is the exact identifier `-r`'s persistent JIT run-cache folds into its cache key (`makeJitRunCacheKey()` in `exe/eshkol-run.cpp`), so two builds can be compared for cache/link compatibility from the CLI instead of via `nm` |
| `--stdlib-identity` | | Print this build's expected stdlib identity as `KEY=VALUE` lines: `schema=eshkol.stdlib-identity/v1`, `release=`, `abi=`, `source=`, and `symbol=`; exit without loading a stdlib or evaluating code. |
| `--check-stdlib-identity` | `FILE` | Check the embedded identity in an object or LLVM bitcode file against this compiler. File contents determine the format. A match prints the same identity plus `status=PASS`; missing, unstamped, declaration-only, mixed, or mismatched identities fail with exit 1 and no success output. |

The `source=` field is the configured compiler/runtime/stdlib closure fingerprint,
including toolchain inputs; it is not a Git revision. The metadata commands use
the same identity checks as the AOT and JIT consumers. They inspect bytes only:
a match does not prove linking, execution, consumer compatibility, or release
qualification. Keep the selected source revision and artifact byte hashes in
the corresponding baseline receipt.

CMake also writes the exact source-digest input to
`build/generated/eshkol/stdlib_identity_source.txt`. With the trusted compiler's
`source=` value recorded independently, compare a candidate source tree using:

```sh
python3 scripts/check_stdlib_source_identity.py \
  --source-root /path/to/source \
  --material /path/to/build/generated/eshkol/stdlib_identity_source.txt \
  --expected-source-fingerprint '<trusted compiler source= value>'
```

The checker enumerates the scopes in `cmake/StdlibIdentityInputs.cmake`, including
hidden and ignored inputs, and compares their relative names and bytes with the
pinned material. It refuses changed inputs, unsupported collectors, symlinks and
special files in those scopes. Run it on a quiescent or immutable source tree;
its change checks do not provide filesystem snapshot isolation. Files outside
those configured scopes, build flags, external dependencies, artifact provenance
and runtime behavior need separate evidence. Taking the expected digest from the
material itself does not establish a compiler/source relationship.

## Verified examples

```sh
$ eshkol-run -r hello.esk                 # JIT run
42

$ eshkol-run -e '(display (+ 2 3))'       # JIT eval, explicit output
5

$ eshkol-run hello.esk -o hello && ./hello # AOT compile + run
hi

$ eshkol-run -c hello.esk -o hello.o      # object only  (25 KB .o)
$ eshkol-run -r hello.esk --dump-ir       # also writes hello.ll to CWD
$ eshkol-run -r hello.esk --dump-ast      # also writes hello.ast to CWD
```

`-e` does not auto-print the resulting value, and `--help` says so
("output is shown via `(display ...)`"). Use `display` explicitly
(`-e '(display (+ 2 3))'`); side effects and definitions do run.

`--dump-ir` / `--dump-ast` write `<source-basename>.ll` / `.ast` into the current
working directory.

## Related

- [Environment variables](environment-variables.md) — `ESHKOL_JIT_CACHE`,
  search paths, resource limits, and more.
- [JIT internals](jit-internals.md) — run cache, stdlib object cache, code-model
  notes.
- [`eshkol-repl`](eshkol-repl.md) — interactive REPL and the `--machine`
  warm-worker protocol.
