# `eshkol-vm-standalone` — Bytecode VM & ESKB Format

`eshkol-vm-standalone` is the standalone bytecode virtual machine. It runs
compiled Eshkol bytecode (`.eskb`) files, and can also compile-and-run `.esk`
source directly. It is the execution engine for the VM profiles
(`hosted-vm`, `freestanding-vm`, `embedded-vm`) that `eshkol-run --emit-eskb`
targets.

## Invoking the VM

It uses a hand-rolled argv parser (there is **no** `--help`):

```
eshkol-vm-standalone [--trace] [--emit-eskb PATH] [--max-source-bytes=N]
                     [--max-pass-depth=N] <input.eskb | input.esk> [program args...]
```

| Token | Effect |
|-------|--------|
| `<file>.eskb` | Load and run the bytecode chunk |
| `<file>.esk` | Compile the source and run it |
| `--trace` | Enable per-instruction VM tracing |
| `--emit-eskb PATH` | Emit bytecode to `PATH` |
| `--max-source-bytes=N` | Largest source text accepted (default `64M`; `0` removes the cap) |
| `--max-pass-depth=N` | Levels of **code** nesting the compiler descends (default `1000`; `0` removes the count) |
| `--` | Treat the rest of argv as positional |
| *(no args)* | Run the built-in VM self-tests |

Everything from the input file onward is passed to the program as its command
line. Set `ESHKOL_VM_NO_DISASM=1` to suppress the disassembly dump.

Nesting depth, when the VM reads a datum, is bounded by memory and by nothing
else: its reader carries the open containers on its own heap stack. A quoted
datum a million levels deep reads, compares and prints in full. The two
options above are the only reading limits, they take the same values as
`ESHKOL_MAX_SOURCE_BYTES` and `ESHKOL_MAX_PASS_DEPTH`, and they are the same
numbers the native front end uses — see
[Environment variables](environment-variables.md#reading-the-input-size-cap-and-why-there-is-no-depth-limit).

### Verified example

```sh
# Emit bytecode from source (a VM profile writes only the ESKB):
$ eshkol-run --profile hosted-vm -B out.eskb prog.esk
[ESKB] Wrote 17130 bytes to out.eskb (3 functions, 4198 instructions, 735 constants)
[ESKB] Emitted bytecode to out.eskb

# Run it on the standalone VM:
$ eshkol-vm-standalone out.eskb
[ESKB] Loaded out.eskb: 4141 instructions, 735 constants
=== Eshkol VM — running out.eskb ===
3
=== Execution complete ===
```

## Emitting ESKB with `eshkol-run`

Bytecode emission is done by `eshkol-run` under a VM profile:

```
eshkol-run --profile <hosted-vm|freestanding-vm|embedded-vm> --emit-eskb OUT.eskb INPUT.esk
```

A VM profile requires `--emit-eskb` (short form `-B`); without a VM profile,
`-B` writes the ESKB alongside the native artifact. VM profiles set the
backend to the VM and **forbid** JIT eval/run, `--shared-lib`, `--wasm`, and
`--lib`. `embedded-vm` additionally forbids `--target` and hardens admission:
host-only native policy, and it rejects string constants and desktop native
calls (so the bytecode is portable to a constrained embedded VM).

### Entry-point admission gates

After emission you can assert that the produced bytecode exposes named entry
points; on failure the emitted file is deleted and the command errors.

| Flag | Meaning |
|------|---------|
| `--require-vm-entry NAME` | Re-load the emitted ESKB and require a function named `NAME` exists |
| `--require-vm-entry-zero-arg NAME` | Require `NAME` exists as a **zero-argument** entry with no upvalues |

Both require a VM profile plus `--emit-eskb`.

## ESKB binary format

ESKB ("Eshkol Bytecode") is a section-based binary using LEB128 variable-length
encoding. Defined in `lib/backend/eskb_format.h`.

- **Magic** `0x45534B42` = ASCII `"ESKB"`; **version** `2`. Version 2 adds
  `OP_CLOSURE_LONG` followed by an explicit capture-count word, so closure
  captures are not truncated at the compact operand's 255-count boundary.
  **Version 3** differs from version 2 only in each function descriptor's
  parameter field: one byte in version 2 (255 = variadic), a LEB128 code in
  version 3 (0 = variadic, k + 1 = k fixed parameters). The writer emits
  version 3 only for a module with a function of 255 or more fixed
  parameters, so every other module keeps its version 2 bytes; the reader
  accepts both.
- **Procedure arity** travels in the high bits of each function's code-offset
  constant: bit 40 with an 8-bit arity (255 = variadic) for arities below 255
  and variadic procedures, bit 41 with a 20-bit arity at bits 42..61 for 255
  or more fixed parameters (`inc/eshkol/backend/vm_func_arity.h`).
- **16-byte header**: `magic`, `version`, `flags`, `checksum` (CRC32, polynomial
  `0xEDB88320`, over everything after the header).
- **Flags**: `LITTLE_ENDIAN` (0x01), `DEBUG_INFO` (0x02).
- **Sections** (`{u8 id, u32 size}` descriptors): `CONST` (0), `CODE` (1),
  `META`/debug (2), `SYMB`/export table (3).
- **Constant tags**: NIL 0, INT64 1, F64 2, BOOL 3, STRING 6.

Two emit variants exist: `eshkol_emit_eskb` (desktop — keeps the desktop builtin
preamble) and `eshkol_emit_eskb_embedded` (omits the preamble and rejects
bytecode that still reaches the desktop native table). `--profile embedded-vm`
selects the embedded variant.

> Note: the same `"ESKB"` 4-character code is also used by an unrelated
> knowledge-base persistence file format (v2) in `lib/core/kb_persistence.cpp`;
> that is not VM bytecode.

## Continuations and top-level definitions

A continuation captures control state and not the store (R7RS 6.10). On the VM
the store is the set of top-level bindings: they occupy the operand-stack slots
below a boundary that rises as the program defines more, and everything at or
above the boundary is control state — operands, the `let` slots of the running
top-level form, procedure frames. A continuation image holds only the control
side, together with its call frames, handlers and dynamic-wind and
`parameterize` state.

The two sides are addressed independently: a binding by its own slot, control
relative to the boundary. A continuation can therefore be re-entered wherever
the boundary now stands, after any number of later top-level definitions, and
whether it was captured at top level or inside a procedure. On re-entry:

- every binding keeps its current value — a `set!` made since the capture is
  not undone, and closures over a binding go on sharing it;
- the captured top-level form resumes, and then each later form runs again in
  order, as on the native engine. A definition reached again assigns the
  location it established the first time (R7RS 5.3.1), so procedures that
  already refer to that binding see the new value;
- `dynamic-wind` before and after thunks, `parameterize` bindings, handlers and
  `with-region` brackets are re-established or left exactly as for any other
  re-entry.

The embedding API and the REPL follow the same rule across calls: a
continuation captured by one `eshkol_vm_eval_source` call and invoked from a
later one resumes the earlier input, then runs every input evaluated since.

Re-entry places the image above the current boundary, so it needs the image's
own depth in free operand slots. The operand stack is the bound
(`ESHKOL_VM_STACK_SIZE`); a re-entry that does not fit raises a catchable
error naming both sizes.

`OP_GLOBAL_MARK` is the commit point: the compiler emits it before the first
form of a program and after every top-level form, including each form of a
module or library body. Bytecode written by an earlier release marks only after
its first form. A continuation that such a file captures inside that first
form is restored in place rather than moved, and re-entering it after later
definitions raises a catchable error that says to recompile; every other
continuation in such a file behaves as described above. The ESKB format and
version numbers are unchanged
(`tests/vm_parity/engine_agreement/continuation_reentry_after_defines.esk`,
`continuation_reentry_dynamic_extents.esk`,
`continuation_reentry_stored_continuation.esk`,
`tests/vm/embed_continuation_reentry_test.c`).

## Dynamic-extent capacity

The dynamic-wind stack and the `parameterize` binding stack grow with nesting
depth rather than sitting at a fixed size. They are VM-owned `malloc` storage
outside the Eshkol heap that `ESHKOL_MAX_HEAP` bounds, so their size is stated
here: each wind entry is two tagged values (32 bytes on a 64-bit build) and
each parameter binding one, and both stacks stop at `VM_MAX_WIND_DEPTH`
(4194304 entries, so at most about 128 MB and 64 MB respectively). Reaching
that ceiling, or a failed growth below it, raises a catchable error naming the
depth; it is never a fatal overflow. In practice the operand stack
(`ESHKOL_VM_STACK_SIZE`) bounds recursive nesting first.

## Embedding: one call at a time, process-wide

`inc/eshkol/backend/vm.h` exposes `eshkol_vm_create`, `eshkol_vm_eval_source`,
`eshkol_vm_eval_eskb`, `eshkol_vm_reset`, `eshkol_vm_set_sdnc_work_limit` and
`eshkol_vm_destroy`. Calls into that API are serialized **process-wide**: one
call at a time across every instance and every thread. The compiler behind the
API keeps one set of tables for the process — its interned identifiers, its
module registries and its macro registry — so two threads calling on two
instances is not supported, and neither is a host callback that re-enters the
API. Instances are otherwise independent: each has its own heap, step budget,
memory budget and definitions, and one instance's teardown leaves the next a
clean compiler state.

A long-running host that wants parallelism runs one VM per process.

## Shared runtime behavior

The VM's record predicates distinguish record types, and a record accessor
raises a catchable type error when given the wrong type. Hash-table lookup
compares keys with `equal?` and returns the stored value, including records.
The standard `current-input-port`, `current-output-port`, and
`current-error-port` are parameters; an input or output operation without an
explicit port uses the current parameter binding. Supplying a port of the
wrong direction raises a catchable type error.

`swish` accepts an optional beta parameter and computes
`x * sigmoid(beta * x)`. `make-string` requires a nonnegative integer length
and an optional character fill; it repeats the complete UTF-8 character and
raises a catchable error for invalid arguments. The VM also validates tensor
shapes for variadic `zeros` and `ones` and rejects indexing an empty tensor.
The [VM parity ratchet](../../VM_PARITY.md) records the supported subset and
its differential checks.

## Embedding: host writes into the VM heap

A host native registered with `eshkol_vm_register_host_native` is already
accounted for: the dispatcher treats every host native as a mutation the region
write barrier did not see, so a region open across that call exits by marking
from the whole heap and keeps whatever the host stored.

An embedder that writes a VM heap object's fields directly — outside a
registered native, through the `VM*` it owns — must call
`eshkol_vm_host_note_mutation(vm)` after the write; without it an open region's
exit can free an object the host has just stored a reference to.

## Related

- [`eshkol-run`](eshkol-run.md) — the `--profile` / `--emit-eskb` /
  `--require-vm-entry` flags.
- [Platform target matrix](../../platform/TARGET_SUPPORT_MATRIX.md) — artifact
  expectations for the VM profiles.
- `ESHKOL_VM_MAX_INSN` in [environment variables](environment-variables.md) —
  the VM runaway-instruction guard.
