/**
 * @file eshkol_vm.c
 * @brief Eshkol bytecode VM — unity build hub.
 *
 * This file #includes all VM components in the correct order.
 * The source VM implements the 63 base bytecode opcodes plus native-call
 * dispatch, with arena-based memory (OALR), closures, continuations, and a
 * full numeric tower. The SDNC weight-matrix artifact separately lifts the
 * canonical 64 base + 19 AD opcode ISA into transformer weights.
 *
 * Components:
 *   vm_core.c      — Types, heap, stack, value representation
 *   vm_native.c    — 550+ native function implementations
 *   vm_limits.c    — Runaway-instruction guard and timeout checkpoint
 *   vm_ops.c       — Comparison, pair, vector and operand-stack opcode bodies
 *   vm_control.c   — Continuations, dynamic wind, exception-handler stack
 *   vm_frame.c     — Upvalues, closure construction, the return sequence
 *   vm_run.c       — 63-opcode interpreter dispatch loop
 *   vm_lifecycle.c — vm_create()/vm_free(), test-program assembler helpers
 *   vm_tests.c     — Built-in test suite
 *   vm_parser.c    — S-expression tokenizer and parser
 *   vm_compiler.c  — Bytecode compiler (source → FuncChunk)
 *   vm_peephole.c  — Peephole optimization pass
 *
 * Copyright (C) Tsotchke Corporation. MIT License.
 */

#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <setjmp.h>
#include <ctype.h>
#include <math.h>
#include <stdint.h>
#ifndef ESHKOL_VM_WASM
#include <stdatomic.h>
#endif
#include <limits.h>
#include <time.h>
#ifndef ESHKOL_VM_WASM
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <direct.h>
#include <io.h>
#include <fcntl.h>
#include <errno.h>
#include <sys/stat.h>
#include <wchar.h>
#ifndef getcwd
#define getcwd _getcwd
#endif
#ifndef chdir
#define chdir _chdir
#endif
#else
#include <dirent.h>
#include <unistd.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/wait.h>
#include <signal.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <netdb.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <glob.h>
#include <fnmatch.h>
#include <errno.h>
#include <dlfcn.h>
#if !defined(_WIN32) && !defined(ESHKOL_VM_WASM)
#include <regex.h>
#endif
#ifdef __APPLE__
#include <util.h>
#else
#include <pty.h>
#endif
#ifndef _WIN32
#include <termios.h>
#endif
#endif
#endif

#include "eshkol/core/arity_contract.h"
#include "eshkol/backend/vm_limits.h"
#include "eshkol/core/resource_limits.h"
#include "eshkol/core/unicode.h"
#define ESHKOL_VM_WAVE4B_CORE 1
#include "eshkol/backend/vm.h"
#define VAL_ENV 38
#define HEAP_ENV 36
/* Thread-local storage, spelled as inc/eshkol/eshkol.h spells it. The VM
 * sources are freestanding-safe and do not include that header, so the
 * spelling is repeated here rather than depending on it; native Windows
 * builds the VM stub instead, and __declspec(thread) keeps this translation
 * unit portable anyway. */
#if defined(__cplusplus)
#define ESHKOL_RUNTIME_THREAD_LOCAL thread_local
#elif defined(_MSC_VER)
#define ESHKOL_RUNTIME_THREAD_LOCAL __declspec(thread)
#else
#define ESHKOL_RUNTIME_THREAD_LOCAL _Thread_local
#endif
/* Process-wide caches -- the compiler's interned names and the reader's
 * reusable token buffer -- are shared by every VM in the process, so they
 * are allocated here, before vm_embed_api.c redirects malloc/free to one
 * embedded instance's budget. Charged to an instance, they would be freed
 * with it while another instance still used them. Both stay bounded: the
 * names by the number of distinct spellings, the buffer by giving back
 * anything past 1 MiB after each read. */
static void* vm_process_realloc(void* p, size_t bytes) { return realloc(p, bytes); }
static void vm_process_free(void* p) { free(p); }
#ifndef ESHKOL_VM_WASM
#define ESHKOL_VM_EMBED_PRELUDE 1
#include "vm_embed_api.c"
#undef ESHKOL_VM_EMBED_PRELUDE
#else
static inline int vm_embed_step(VM* vm) { (void)vm; return 1; }
static inline int vm_embed_charge_sdnc(VM* vm, size_t units) { (void)vm; (void)units; return 1; }
static inline int vm_embed_native_gate(VM* vm, int fid) { (void)vm; (void)fid; return 0; }
#endif
#ifndef ESHKOL_VM_WASM
#include "eshkol/core/runtime.h"
#endif

/* quantum-random / -int / -range (vm_native.c dispatch cases 1860-1862) route
 * through the SAME eshkol_qrng_* entry points the LLVM AOT/JIT backend uses
 * (lib/quantum/quantum_rng_wrapper.c), rather than the VM's own separate
 * generator, so the two backends agree on both the numbers and the entropy
 * source. See that file's honesty notice for what source is actually active
 * in a given build. */
#include "../quantum/quantum_rng_wrapper.h"

#ifdef ESHKOL_VM_WASM
/* The VM networking natives reference POSIX socket and fd declarations.
 * Emscripten provides these headers in its sysroot; include them for the
 * browser REPL unity build. */
#include <unistd.h>
#include <fcntl.h>
#include <errno.h>
#include <sys/time.h>
#include <poll.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <netdb.h>
#endif

#if defined(_WIN32) || defined(ESHKOL_VM_WASM)
typedef void regex_t;
#endif

/* ESKB binary format */
#include "eskb_writer.c"
#include "eskb_reader.c"

/* Arena memory system (OALR regions) */
#include "vm_arena.h"
/* Single canonical Scheme-level prelude shared by compile_and_run(),
 * repl_session_create(), and the bytecode-cache generator. */
#include "vm_prelude_source.h"
#define ESHKOL_PRELUDE_CODEC_ONLY 1
#include "vm_prelude_cache.c"
#undef ESHKOL_PRELUDE_CODEC_ONLY
#ifdef ESHKOL_VM_NO_DISASM
/* Filesystem-free WASM loads the complete compiled bootstrap image. */
#include "vm_prelude_cache.h"
#endif

/* Unified numeric tower types */
#include "vm_numeric.h"

/* ADR-0064 Wave 3: Host capability adapter (hosted POSIX/Windows vs fail-closed WASM) */
#include "eshkol/backend/vm_host_ops.h"
#if defined(ESHKOL_VM_WASM) || defined(__EMSCRIPTEN__)
#include "vm_host_ops_wasm.c"
#else
#include "vm_host_ops_hosted.c"
#endif

/* Shortest round-trip double->text formatter, shared byte-for-byte with the
 * native runtime (eshkol_format_double) so VM display / number->string agree
 * with the JIT/AOT paths (issue #310, ADR-0003 parity). */
#include "eshkol/core/dtoa_shortest.h"

/* R7RS 7.1.1 symbol external representation — the needs-bars predicate and
 * the |...| body escaper, shared byte-for-byte with the native runtime writer
 * so `(write '|weird sym|)` emits the same thing on both substrates and reads
 * back through either reader (ADR-0003 parity). */
#include "eshkol/core/symbol_syntax.h"

/* Runtime type libraries */
#include "vm_complex.c"
/* vm_bignum.c FIRST: the rational tower is bignum-capable (SW-18/ESH-0105), so
 * vm_rational.c calls the bignum primitives directly. */
#include "vm_bignum.c"
#include "vm_rational.c"
#include "vm_dual.c"
#include "vm_hyperdual.c"
#include "vm_autodiff.c"
#include "vm_tensor.c"
#include "vm_tensor_ops.c"
#include "vm_logic.c"
#include "vm_inference.c"
#include "vm_workspace.c"
#include "vm_string.c"
#include "vm_io.c"
#include "vm_hashtable.c"
#include "vm_bytevector.c"
#include "vm_multivalue.c"
#include "vm_error.c"
#include "vm_parameter.c"
#include "vm_lowlevel_mem.c"

/* VM core: types, heap, stack operations */
#include "vm_core.c"

/* Implemented after BUILTINS[] is defined. vm_run.c calls this at the exact
 * OP_NATIVE_CALL dispatch point so serialized bytecode retains alias-level
 * execution evidence. */
static void vm_language_coverage_native_dispatch(VM* vm, int native_id);
static int vm_language_coverage_compilation_enabled(void);
static uint32_t vm_language_coverage_name_hash(const char* name);
static void vm_language_coverage_named_call(VM* vm, Value func);
static void vm_language_coverage_form(int name_hash);
static void vm_language_coverage_read(VM* vm, int binding_hash);

/* Compiler-only promise helpers.  They intentionally have no BUILTINS[]
 * spelling: public delay/force/make-promise/promise? forms lower to them. */
#define VM_NATIVE_PROMISE_CREATE 2098
#define VM_NATIVE_PROMISE_P      2099

/* Compiler-only `with-region` bracket, the VM counterpart of native's
 * region_push / eshkol_region_unwind_to pair (vm_region_evac.c). Like the
 * promise helpers above these have no BUILTINS[] spelling: only
 * compile_form_with_region() emits them. */
#define VM_NATIVE_REGION_EVAC_PUSH 2213
#define VM_NATIVE_REGION_EVAC_POP  2214

/* Model serialization helpers */
#include "vm_model_io.c"

/* GPU tensor dispatch (threshold-based routing to Metal/CUDA) */
#include "vm_gpu_dispatch.h"

/* Geometric manifold operations (Riemannian, geodesic, Lie groups) */
#include "vm_geometric.c"

/* ADR-0018 signed-curvature chart externs and Wave 1 reflection builtins */
#include "vm_curvature_ext.c"

/* Thread pool and parallel primitives (before vm_native so parallel-map can use g_pool) */
#ifndef ESHKOL_VM_WASM
#include "vm_parallel.c"
#endif

/* Native function dispatch (550+ functions) */
static int vm_tensor_linalg_ext_dispatch_stack(VM *, int);
static int vm_provider_ext_dispatch_stack(VM *, int);
static int vm_dispatch_coroutine(VM* vm, int fid);
static int vm_coroutine_unhandled(VM* vm, Value exn);
static int vm_coroutine_continuation_gate(VM* vm, VmContinuation* cont);
static int vm_eval_env_ext_dispatch(VM* vm, int fid);
static void vm_exec_set_car(VM* vm);
static void vm_exec_set_cdr(VM* vm);
#include "vm_native_helpers.c"
#include "vm_native_ad_io.c"
#include "vm_native.c"
#include "vm_native_dispatch_ext.c"
#include "../core/kernels/kernels_tensor_linalg.c"
#include "vm_tensor_linalg_ext.c"
#include "vm_provider_ext.c"

/* Stage-1 OALR region evacuator (SW-14). Included AFTER vm_native.c so every
 * heap payload type it deep-walks — VmVector, VmContinuation, VmParameter,
 * VmKnowledgeBase, VmWorkspace, VmFuture, ... — is already in scope, and
 * BEFORE vm_run.c so the interpreter can call it. */
#include "vm_region_evac.c"

/* VM interpreter, one module per responsibility. The opcode-body modules
 * precede vm_run.c because the dispatch loop calls into them, and they all
 * follow vm_native.c / vm_region_evac.c because they call into those. */
#include "vm_limits.c"      /* runaway-instruction guard, timeout checkpoint */
#include "vm_ops.c"         /* comparison, pair, vector, operand-stack opcodes */
#include "vm_control.c"     /* continuations, dynamic wind, handler stack */
#include "vm_coroutine_ext.c"
#include "vm_frame.c"       /* upvalues, closure construction, return */

/* VM interpreter: 63-opcode dispatch loop */
#include "vm_run.c"

/* VM instance lifecycle + hand-assembled test-program helpers (vm_tests.c
 * calls emit(); keep this ahead of it). */
#include "vm_lifecycle.c"

/* Built-in tests */
#include "vm_tests.c"

/* S-expression parser */
/* Forward declaration for vm_parser.c's scan_for_observing_context_scoped */
struct Node;
static int vm_head_is_active_macro(const struct Node* head);

#include "vm_parser.c"

/* Hygienic macro expander (syntax-rules) — must precede compiler */
#include "vm_macro.c"
static int vm_head_is_active_macro(const Node* head) {
    return head && head->type == N_SYMBOL &&
           vm_macro_lookup_node((const MacroNode*)head) != NULL;
}

/* Global repatch arrays for forward-reference upvalue patching (mutual recursion) */
static int* g_repatch_func_slots = NULL;
static int* g_repatch_uv_indices = NULL;
static int* g_repatch_enc_slots = NULL;
static int g_n_repatch = 0;

/* Forward declaration: BUILTINS[] (below) is not yet visible here, but
 * vm_compiler.c's generic call-compilation path (textually included next)
 * needs to consult it — see the definition after BUILTINS[] for why. */
static int vm_builtin_arity_at_index(int local_index, const char* name);
static int vm_builtin_operands_at_index(int local_index, const char* name);

/* Bytecode compiler */
static int vm_eval_ad_lower(FuncChunk* c, Node* node);
static int vm_eval_allow_head(FuncChunk* c, Node* head);
static int vm_eval_unbound(const char* name);
#include "vm_compiler.c"
#include "vm_compiler_forms.c"
#include "vm_eval_env_ext.c"
#include "vm_match.c"

/* Peephole optimizer */
#include "vm_peephole.c"

/* Symbolic automatic differentiation */
#include "vm_symbolic_ad.c"


/*******************************************************************************
 * Compile & Run
 ******************************************************************************/


/*******************************************************************************
 * Bridge: run a compiled FuncChunk through the VM
 ******************************************************************************/

/**
 * @brief Terminal fatal-error report: answers 1 (and names the failure on
 *        stderr) when @p vm stopped with vm->error set.
 *
 * The interpreter has ~130 fatal paths that only set vm->error without
 * printing anything (heap exhaustion, bad operands, arity faults, AD tape
 * faults, ...). Combined with the old unconditional `return 0` from main()
 * those runs were completely invisible: no message, a success exit status,
 * and every remaining top-level form silently dropped. Reporting once here,
 * at the single point where execution ends, guarantees that EVERY fatal path
 * produces both an ERROR marker on stderr and a nonzero exit status without
 * having to duplicate a diagnostic at each site.
 */
static int vm_report_fatal(VM* vm) {
    if (!vm || !vm->error) return 0;
    fprintf(stderr, "ERROR: VM terminated on a fatal runtime error"
                    " (pc=%d sp=%d fp=%d)\n", vm->pc, vm->sp, vm->fp);
    return 1;
}

/** @brief Run @p chunk on a fresh VM. Returns 0 on a clean run and 1 when
 *         the interpreter stopped on a fatal error (vm->error) — the caller
 *         turns that into a NONZERO process exit status. The VM used to
 *         swallow every fatal error and exit 0, so a "DIVIDE BY ZERO" or
 *         "FRAME OVERFLOW" silently dropped all remaining top-level forms
 *         while still reporting success to the shell and to CI. */
static int run_compiled_chunk(FuncChunk* chunk) {
    VM* vm = vm_create();
    if (!vm) return 1;

    /* Transfer bytecode to VM */
    free(vm->code);
    vm->code = (Instr*)calloc(chunk->code_len, sizeof(Instr));
    if (!vm->code) { vm_free(vm); return 1; }
    vm->code_len = chunk->code_len;
    for (int i = 0; i < chunk->code_len; i++) {
        vm->code[i].op = chunk->code[i].op;
        vm->code[i].operand = chunk->code[i].operand;
    }

    /* Transfer constants. The pool is grown to the chunk's full count: the
     * old `i < MAX_CONSTS` clamp dropped the tail while still advertising
     * n_constants, so OP_CONST past the pool read uninitialized memory. */
    if (!vm_ensure_const_cap(vm, chunk->n_constants)) { vm_free(vm); return 1; }
    for (int i = 0; i < chunk->n_constants; i++) {
        vm->constants[i] = chunk->constants[i];
    }
    vm->n_constants = chunk->n_constants;

    vm->eval_chunk = chunk;
    {
        int ec_slot = resolve_local(chunk, "__eshkol-effect-context");
        vm->effect_context_slot_plus1 = (ec_slot >= 0) ? (ec_slot + 1) : 0;
    }
    vm_run(vm);
    vm_run_exit_handlers(vm);
    int failed = vm_report_fatal(vm);
    vm_free(vm);
    return failed;
}

/* Load the compiled bootstrap image used by the filesystem-free WASM VM. */
static int vm_load_prelude_cache(FuncChunk* chunk) {
#ifdef ESHKOL_VM_NO_DISASM
    if (!chunk || prelude_code_len <= 0 || chunk->code_len ||
        chunk->n_constants || chunk->n_locals) return 0;
#ifdef ESHKOL_VM_PRELUDE_COMPACT
#if ESHKOL_VM_PRELUDE_COMPACT != 2
#error "unsupported prelude cache format"
#endif
    const uint8_t *operands = prelude_operand_bytes;
    const uint8_t *operand_end = operands + sizeof(prelude_operand_bytes);
    const uint8_t *constants = prelude_constant_bytes;
    const uint8_t *constant_end = constants + sizeof(prelude_constant_bytes);
    /* Validate the entire immutable stream before changing the chunk. */
    for (int i = 0; i < prelude_code_len; ++i) {
        int64_t operand;
        if (!prelude_get_integer(&operands, operand_end, &operand) ||
            operand < INT32_MIN || operand > INT32_MAX) return 0;
    }
    if (operands != operand_end) return 0;
    for (int i = 0; i < prelude_n_constants; ++i) {
        int64_t integer; double floating;
        if (prelude_const_types[i] == VAL_FLOAT) {
            if (!prelude_get_float(&constants, constant_end, &floating)) return 0;
        } else if (prelude_const_types[i] == VAL_INT || prelude_const_types[i] == VAL_BOOL) {
            if (!prelude_get_integer(&constants, constant_end, &integer)) return 0;
        } else return 0;
    }
    if (constants != constant_end) return 0;
    operands = prelude_operand_bytes;
    constants = prelude_constant_bytes;
#endif
    if (!chunk_ensure_code_cap(chunk, prelude_code_len)) return 0;
    for (int i = 0; i < prelude_code_len; ++i) {
#ifdef ESHKOL_VM_PRELUDE_COMPACT
        int64_t operand = 0;
        (void)prelude_get_integer(&operands, operand_end, &operand);
        chunk->code[i] = (Instr){prelude_ops[i], (int32_t)operand};
#else
        chunk->code[i] = (Instr){prelude_ops[i], prelude_operands[i]};
#endif
    }
    chunk->code_len = prelude_code_len;
    for (int i = 0; i < prelude_n_constants; ++i) {
        Value value = NIL_VAL;
        value.type = prelude_const_types[i];
#ifdef ESHKOL_VM_PRELUDE_COMPACT
        if (value.type == VAL_FLOAT) (void)prelude_get_float(&constants, constant_end, &value.as.f);
        else (void)prelude_get_integer(&constants, constant_end, &value.as.i);
#else
        if (value.type == VAL_FLOAT) value.as.f = prelude_const_floats[i];
        else value.as.i = prelude_const_ints[i];
#endif
        if (chunk_add_const(chunk, value) < 0) return 0;
    }
    for (int i = 0; i < prelude_n_locals; ++i) {
        int slot = add_local(chunk, prelude_local_names[i]);
        if (slot < 0) return 0;
#ifdef ESHKOL_VM_PRELUDE_BINDING_IDS
        chunk->locals[slot].coverage_binding_id = prelude_binding_ids[i];
#endif
    }
    return 1;
#else
    (void)chunk;
    return 0;
#endif
}
/* Builtin function table: name → (native_id, arity, min_arity).
 *
 * `arity` is how many operands emit_builtin_preamble() loads into the op —
 * it is the SHAPE of the call the opcode expects, not necessarily the number
 * of arguments a caller must supply. A builtin whose opcode is shared with a
 * longer sibling declares the extra slot here and lets the unsupplied local
 * default, so `arity` over-states its real minimum.
 *
 * `min_arity` is that real minimum, in four states, so that an entry which
 * says nothing keeps costing nothing:
 *
 *   0   ESHKOL_BUILTIN_MIN_IS_ARITY — unset; the minimum IS `arity`. Most
 *       rows leave it implicitly zero, which is what a three-field
 *       initialiser produces.
 *   > 0 the real minimum, for a builtin with a DOCUMENTED OPTIONAL parameter:
 *       `substring` loads three operands but `(substring s 1)` is the
 *       documented two-argument call.
 *   -1  ESHKOL_BUILTIN_MIN_VARIADIC — variadic in the native lowering. There
 *       is no minimum to enforce and the under-arity check does not apply.
 *       `gcd`/`lcm` are the case: their llvm_codegen handlers
 *       (codegenGCD/codegenLCM) return the R7RS identity for a zero-argument
 *       call and then loop over `num_vars`, so native accepts every count and
 *       the VM must not refuse one.
 *   -2  ESHKOL_BUILTIN_MIN_ZERO — the documented minimum is ZERO: every
 *       parameter is optional. `(read-line)`, `(read-char)` and
 *       `(prevent-sleep)` are legal calls to rows whose opcode still loads an
 *       operand. This needs a marker of its own because 0 is already spoken
 *       for by "unset", and a row that cannot SAY zero is a row whose real
 *       minimum is unsayable — which is how `(read-line)` came to be refused
 *       by the VM and accepted by native.
 *
 * A row whose minimum is BELOW its arity is calling for the missing operands
 * to be supplied: emit_call() pushes ESHKOL_ABSENT_ARG (a VAL_VOID) for each
 * one, and the native op reads that marker and applies the documented default
 * — see vm_native_absent() in lib/backend/vm_native.c. Lowering a row's
 * minimum WITHOUT teaching its op that default would turn a refused call into
 * a wrong answer, so the two always land together.
 *
 * These numbers are GENERATED, not typed: scripts/gen_builtin_min_arity.py
 * derives every one of them from the arity guard the native lowering already
 * enforces and from the declarative documented signature, and
 * scripts/check_builtin_min_arity.py re-derives them and fails the build when
 * the table has drifted away from either. Note the surface manifest is also
 * generated from this table, so a row shape that
 * scripts/gen_language_surface.py cannot parse deletes the builtin from the
 * manifest in silence; its pattern tracks BuiltinDef for that reason.
 *
 * `mirrors:` — a row may carry a trailing block comment reading
 * `mirrors: <public-name>`, which scripts/gen_language_surface.py copies onto
 * the row's manifest entry.  It declares that the row is NOT an independent
 * construct: it is this VM's private spelling —
 * an arity split, or a lower-level handle form — of <public-name>, which the
 * native engine reaches by a different vehicle (a codegen intrinsic, or a core
 * module compiled into every program).  Without it the cross-surface gates
 * (scripts/p8/five_way_surface.py axis 6) can only relate the two spellings by
 * NAME IDENTITY, so the moment a private spelling is renamed apart from its
 * public one the gate reports a backend asymmetry that does not exist.  That is
 * exactly what happened when the geometric fallback constructors were renamed
 * to the `-handle` family to stop them shadowing core.manifold.
 *
 * The annotation cannot be used to paper over a real gap: the gate resolves
 * <public-name> on the native surface itself and only then treats this row as
 * covered.  Naming a target the native engine does not have leaves the
 * disagreement standing. */
#define ESHKOL_BUILTIN_MIN_IS_ARITY  0
#define ESHKOL_BUILTIN_MIN_VARIADIC (-1)
#define ESHKOL_BUILTIN_MIN_ZERO     (-2)
typedef struct { const char* name; int native_id; int arity; int min_arity; int variadic; } BuiltinDef;

#if defined(__clang__) || defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#endif
static const BuiltinDef BUILTINS[] = {
    /* ═══════════════════════════════════════════════════════════════
     * Math (1 arg) — IDs 20-31, 35
     * ═══════════════════════════════════════════════════════════════ */
    {"sin", 20, 1}, {"cos", 21, 1}, {"tan", 22, 1},
    {"exp", 23, 1}, {"log", 24, 1}, {"sqrt", 25, 1},
    {"floor", 26, 1}, {"ceiling", 27, 1}, {"round", 28, 1},
    {"asin", 29, 1}, {"acos", 30, 1},
    {"_atan1", 31, 1},   /* 1-arg atan (internal); prelude defines variadic atan */
    {"_atan2", 250, 2},  /* 2-arg atan2 (internal) */
    {"abs", 35, 1},
    /* Math (2 arg) — IDs 32-38 */
    {"expt", 32, 2}, {"pow", 32, 2},
    {"_min2", 33, 2}, {"_max2", 34, 2},  /* internal 2-arg; prelude defines variadic min/max */
    {"modulo", 36, 2}, {"%", 36, 2}, {"remainder", 37, 2}, {"quotient", 38, 2},
    /* Predicates — IDs 40-44 */
    {"positive?", 40, 1}, {"negative?", 41, 1},
    {"odd?", 42, 1}, {"even?", 43, 1}, {"zero?", 44, 1},
    /* Number->string — ID 51, 2-arg (n, radix); prelude wraps as variadic */
    {"_number->string-2", 51, 2},
    /* I/O — ID 60-61.
     *
     * The VM dispatches on a fixed operand count, so the explicit-port form of
     * a public name needs its own row; the VM prelude re-joins them into the
     * one optional-argument `newline` a program actually calls.  Native codegen
     * has no such split (string_io_codegen's `newline` reads the optional port
     * straight off the call), so the shim has no native row of its own and the
     * surface gates would read that as a backend asymmetry.  `mirrors:` records
     * the public name this row is a private arity split of — see the
     * `mirrors:` contract above BUILTINS[]. */
    {"newline", 60, 0},
    {"_newline1", 2230, 1},  /* mirrors: newline */
    /* Apply — ID 70; list/accessor operations — IDs 71-106
     * (100-101 remain reserved for packed literal construction). */
    {"apply", 70, 2, 0, 1}, {"length", 71, 1},
    /* Compound list accessors — IDs 77-106.  The VM native dispatcher
     * interprets this family from the accessor path, so every
     * c[ad]+r spelling has the same first-class representation. */
    {"cadr", 77, 1}, {"cddr", 78, 1}, {"caar", 79, 1}, {"caddr", 80, 1},
    {"cdar", 81, 1},
    {"caaar", 82, 1}, {"caadr", 83, 1}, {"cadar", 84, 1}, {"cdaar", 85, 1},
    {"cdadr", 86, 1}, {"cddar", 87, 1}, {"cdddr", 88, 1},
    {"caaaar", 89, 1}, {"caaadr", 90, 1}, {"caadar", 91, 1}, {"caaddr", 92, 1},
    {"cadaar", 93, 1}, {"cadadr", 94, 1}, {"caddar", 95, 1}, {"cadddr", 96, 1},
    {"cdaaar", 97, 1}, {"cdaadr", 98, 1}, {"cdadar", 99, 1}, {"cdaddr", 102, 1},
    {"cddaar", 103, 1}, {"cddadr", 104, 1}, {"cdddar", 105, 1}, {"cddddr", 106, 1},
    /* AD dual-number compatibility names route to the production 370+ VM
     * implementation.  The historical 110-121 IDs had no dispatcher cases
     * and therefore failed silently as "unhandled native call". */
    {"make-dual", 370, 2},
    {"dual-value", 371, 1}, {"dual-derivative", 372, 1},
    {"dual+", 373, 2}, {"dual*", 375, 2}, {"dual-", 374, 2}, {"dual/", 376, 2},
    {"dual-sin", 377, 1}, {"dual-cos", 378, 1},
    {"dual-exp", 379, 1}, {"dual-log", 380, 1}, {"dual-sqrt", 381, 1},
    /* Identity, numeric equivalence, and structural equality. */
    {"eq?", VM_NATIVE_OBJECT_IDENTITY, 2}, {"eqv?", 133, 2}, {"equal?", 134, 2},
    /* List operations — IDs 135-141 */
    {"append", 135, 2, -2}, {"reverse", 136, 1},
    {"member", 137, 2}, {"assoc", 138, 2}, {"memq", 139, 2},
    {"list->vector", 227, 1}, {"vector->list", 140, 1}, {"iota", 141, 1},
    {"set-car!", 229, 2}, {"set-cdr!", 230, 2},
    /* Arithmetic as first-class (2-arg) — IDs 142-145 */
    {"add2", 142, 2}, {"sub2", 143, 2}, {"mul2", 144, 2}, {"div2", 145, 2},
    /* Comparison operators as first-class — IDs 146-150 */
    {"<", 146, 2}, {">", 147, 2}, {"<=", 148, 2}, {">=", 149, 2}, {"=", 150, 2},
    /* Additional predicates — IDs 160-166 */
    {"symbol?", 160, 1}, {"char?", 161, 1},
    {"exact?", 162, 1}, {"inexact?", 163, 1},
    {"nan?", 164, 1}, {"infinite?", 165, 1}, {"finite?", 166, 1},
    /* Additional list ops — IDs 186-189 */
    {"list-ref", 186, 2}, {"list-tail", 187, 2},
    {"last-pair", 188, 1}, {"list?", 189, 1},
    /* ═══════════════════════════════════════════════════════════════
     * Core operations as first-class closures — IDs 200-226
     * These are the CANONICAL IDs for core ops.
     * ═══════════════════════════════════════════════════════════════ */
    {"car", 200, 1}, {"cdr", 201, 1}, {"cons", 202, 2},
    {"null?", 203, 1}, {"pair?", 204, 1}, {"not", 205, 1},
    {"number?", 206, 1}, {"string?", 207, 1}, {"boolean?", 208, 1},
    {"procedure?", 209, 1}, {"vector?", 210, 1},
    {"display", 211, 1}, {"_write1", 212, 1}, {"_write2", 618, 2},
    /* The explicit-port form, so the prelude can join `display` into the one
     * optional-port procedure a program passes as a value, as it does for
     * `write` and `newline`. */
    {"_display2", 2226, 2},  /* mirrors: display */
    {"exact->inexact", 213, 1}, {"inexact->exact", 214, 1},
    {"string->number", 215, 1},
    {"char->integer", 216, 1}, {"integer->char", 217, 1},
    {"make-vector", 218, 2, 1}, {"vector-ref", 219, 2}, {"vref", 219, 2}, {"vector-set!", 220, 3},
    {"vector-length", 221, 1},
    {"string->list", 222, 1}, {"list->string", 223, 1},
    /* Variadic in native: codegenGCD/codegenLCM answer a zero-argument call
     * with the R7RS identity (0 and 1) and then fold over `num_vars`, so
     * `(gcd 3)` is legal and must not be refused here. The opcode still
     * takes two operands, which is why the row cannot say so with `arity`. */
    {"gcd", 224, 2, -1}, {"lcm", 225, 2, -1}, {"make-string", 226, 2, 1},
    /* String operations — compiler opcodes cover inline use;
     * these entries make them first-class closures for higher-order use */
    {"string-length", 550, 1}, {"string-ref", 551, 2},
    {"substring", 553, 3, 2},
    {"_string-append-2", 554, 2},  /* 2-arg; prelude defines variadic string-append */
    {"string-upcase", 557, 1}, {"string-downcase", 558, 1},
    {"string-contains", 555, 2},
    {"string=?", 560, 2}, {"string<?", 561, 2}, {"string-ci=?", 562, 2},
    {"string-fill!", 556, 2}, {"string-copy", 566, 1},
    {"string-byte-length", 571, 1},
    /* Extended string operations — IDs 2410-2422 (ADR-0064 Wave 1B) */
    {"string<=?", 2410, 2}, {"string>=?", 2411, 2}, {"string>?", 2412, 2},
    {"string-ci<?", 2413, 2}, {"string-ci<=?", 2414, 2},
    {"string-ci>?", 2415, 2}, {"string-ci>=?", 2416, 2},
    {"string-foldcase", 2417, 1},
    {"string-contains?", 2418, 2},
    {"string-index", 2419, 2},
    {"string-set!", 2420, 3},
    {"string-copy!", 2421, 5, 3},
    {"string-port?", 2422, 1},
    /* Misc — IDs 236-238 */
    {"boolean=?", 236, 2}, {"error", 237, 1, 0, 1}, {"void", 238, 0},
    {"symbol->string", 184, 1}, {"string->symbol", 185, 1},
    /* gensym — ID 2227. Was implemented in lib/core/introspection.cpp
     * (eshkol_gensym) but never registered in this table, so `(gensym)`
     * resolved as an undefined global (compiled as NIL) and calling it
     * fataled the VM ("calling non-function"). See vm_native.c case 2227. */
    {"gensym", 2227, 0},
    {"truncate", 190, 1},
    /* ═══════════════════════════════════════════════════════════════
     * Complex numbers — IDs 300-317
     * ═══════════════════════════════════════════════════════════════ */
    {"make-rectangular", 300, 2}, {"make-polar", 301, 2},
    {"real-part", 302, 1}, {"imag-part", 303, 1},
    {"magnitude", 304, 1}, {"angle", 305, 1},
    {"conjugate", 306, 1}, {"complex?", 317, 1},
    /* ═══════════════════════════════════════════════════════════════
     * Native 128-bit integer (i128) — IDs 2100-2119
     * Distinct wrapping fixed-width type, OFF the numeric tower.
     * ═══════════════════════════════════════════════════════════════ */
    {"i128", 2100, 1}, {"int->i128", 2100, 1},
    {"string->i128", 2101, 1}, {"i128?", 2102, 1},
    {"i128-add", 2103, 2}, {"i128-sub", 2104, 2}, {"i128-mul", 2105, 2},
    {"i128-quotient", 2106, 2}, {"i128-remainder", 2107, 2},
    {"i128-neg", 2108, 1},
    {"i128-shl", 2109, 2}, {"i128-ashr", 2110, 2}, {"i128-lshr", 2111, 2},
    {"i128=?", 2112, 2}, {"i128<?", 2113, 2}, {"i128>?", 2114, 2},
    {"i128<=?", 2115, 2}, {"i128>=?", 2116, 2},
    {"i128->string", 2117, 1}, {"i128->int", 2118, 1},
    {"i128-floor-remainder", 2119, 2},
    /* ═══════════════════════════════════════════════════════════════
     * Rational numbers — IDs 330-349
     * ═══════════════════════════════════════════════════════════════ */
    {"numerator", 346, 1}, {"denominator", 347, 1},
    {"rationalize", 349, 2},
    /* ═══════════════════════════════════════════════════════════════
     * AD — new-style IDs 370-399, high-level 750-756
     * ═══════════════════════════════════════════════════════════════ */
    {"make-dual", 370, 2}, {"dual-primal", 371, 1}, {"dual-tangent", 372, 1},
    {"dual?", 1849, 1}, {"derivative", 393, 2}, {"diff", 393, 2},
    {"taylor", 757, 3}, {"derivative-n", 758, 3},
    /* `gradient` is intercepted by a compiler special form (currying + point
     * spreading; see compile_expr).  The table entry is kept so a first-class
     * reference `(map gradient …)` still resolves to the arity-2 primitive,
     * and so the builtin count is unchanged. */
    {"gradient", 750, 2},
    {"jacobian", 751, 2}, {"hessian", 752, 2},
    {"divergence", 753, 2}, {"curl", 754, 2},
    {"laplacian", 755, 2}, {"directional-derivative", 756, 3},
    {"reverse-gradient", 1840, 2},
    /* Low-level reverse-mode tape API */
    {"ad-tape-new", 390, 0}, {"ad-const", 391, 2}, {"ad-var", 392, 2},
    {"ad-add", 394, 3}, {"ad-sub", 395, 3}, {"ad-mul", 396, 3}, {"ad-div", 397, 3},
    {"ad-sin", 398, 2}, {"ad-cos", 399, 2}, {"ad-exp", 400, 2},
    {"ad-log", 401, 2}, {"ad-sqrt", 402, 2}, {"ad-neg", 403, 2},
    {"ad-abs", 404, 2}, {"ad-relu", 405, 2}, {"ad-sigmoid", 406, 2}, {"ad-tanh", 407, 2},
    {"ad-backward", 408, 2}, {"ad-gradient", 409, 2}, {"ad-gradient-of", 409, 2},
    {"ad-tape-release", 1841, 1}, {"ad-node-value", 1842, 2}, {"ad-value", 1842, 2},
    {"ad-value-of", 1842, 2}, {"ad-tape-length", 1843, 1}, {"ad-pow", 1844, 3},
    {"ad-reset-counters!", 2082, 0}, {"ad-primal-calls", 2083, 0},
    {"ad-reverse-passes", 2084, 0}, {"ad-tape-allocations", 2085, 0},
    {"ad-scalar-ad-nodes", 2089, 0}, {"ad-tensor-ad-nodes", 2090, 0},
    {"ad-finite-difference-evals", 2086, 0}, {"ad-counters", 2087, 0},
    /* Write end of the finite-difference counter: every FD site — compiler,
     * runtime or stdlib Scheme — reports one perturbation evaluation through
     * this, so `(= (ad-finite-difference-evals) 0)` is a measurement and not a
     * tautology. See lib/core/ad/tape.esk `record-fd-op!`. */
    {"ad-note-finite-difference!", 2088, 0},
    /* ═══════════════════════════════════════════════════════════════
     * Tensors — IDs 410-470
     * ═══════════════════════════════════════════════════════════════ */
    {"make-tensor", 410, 2, 1},
    /* `tensor` is NOT an alias of make-tensor: it is the variadic constructor
     * compiled by vm_compiler.c's (tensor ...) special form via native 473.
     * This first-class entry is the closure form, reached only when `tensor` is
     * passed as a value; native 474 treats its single argument as one
     * constructor argument (typically a nested collection). Binding the name to
     * make-tensor's 2-arg native made every (tensor ...) call silently wrong. */
    {"tensor", 474, 1},
    {"tensor-get", 411, 2}, {"tensor-ref", 411, 2},
    {"tensor-set!", 412, 3},
    {"tensor-shape", 413, 1}, {"tensor-data", 414, 1},
    {"tensor-reshape", 415, 2}, {"reshape", 415, 2},
    {"tensor-transpose", 416, 1}, {"transpose", 416, 1},
    {"flatten", 420, 1}, {"zeros", 417, 1}, {"ones", 418, 1},
    {"arange", 419, 1},
    {"tensor-dtype", 421, 1}, {"tensor-cast", 422, 2},
    {"matmul", 440, 2}, {"gpu-matmul", 440, 2}, {"tensor-matmul", 440, 2},
    {"tensor-add", 441, 2}, {"tensor-sub", 442, 2},
    {"tensor-mul", 443, 2}, {"tensor-div", 444, 2},
    {"tensor-pow", 445, 2}, {"tensor-maximum", 446, 2}, {"tensor-minimum", 447, 2},
    {"batch-matmul", 448, 2}, {"tensor-dot", 449, 2},
    {"tensor-neg", 450, 1}, {"tensor-abs", 451, 1}, {"tensor-sqrt", 452, 1},
    {"tensor-exp", 453, 1}, {"tensor-log", 454, 1},
    {"tensor-sin", 455, 1}, {"tensor-cos", 461, 1},
    {"tensor-scale", 456, 2},
    {"tensor-apply", 478, 2},
    {"_tensor-reduce-sum", 457, 2}, {"_tensor-reduce-mean", 458, 2},
    {"_tensor-reduce-max", 459, 2}, {"_tensor-reduce-min", 460, 2},
    {"layer-norm", 475, 4}, {"scaled-dot-attention", 477, 3},
    {"gpu-elementwise", 470, 3}, {"gpu-reduce", 471, 2},
    {"linear-solve", 472, 2},
    {"tensor-inverse", 479, 1},
    {"gpu-transpose", 416, 1},
    {"relu", 462, 1}, {"softmax", 463, 1}, {"gpu-softmax", 463, 1}, {"sigmoid", 464, 1},
    /* The unit-beta tensor kernel behind the prelude's `swish`. */
    {"_swish-tensor", 469, 1},  /* mirrors: swish */
    {"cross-entropy-loss", 480, 2},
    {"eye", 745, 1}, {"linspace", 746, 3},
    {"model-save", 800, 2}, {"model-load", 801, 1},
    {"tensor-save", 802, 2}, {"tensor-load", 803, 1},
    /* Geometric manifold operations — IDs 804-859.
     *
     * lib/core/manifold.esk is the sole, pure-Scheme implementation of the
     * "manifold-*"/"make-{euclidean,hyperbolic,spherical}-manifold" record
     * API (#(type dim) values) shared by native, VM and WASM; SW-105/106
     * gave it a closed-form (manifold-parallel-transport m base-a base-b v).
     * Native ids 804-806/812/857 are a DISTINCT, lower-level, arena-backed
     * "geometric fallback" surface over opaque manifold handles (dedicated
     * coverage: tests/vm/geometric_fallback_numeric_regression.esk, SW-72),
     * predating that module and kept for VM/WASM programs that never
     * require it. Both used to share the SAME public names: emit_builtin_
     * preamble() pre-claims a VM prelude local for every BUILTINS[] name
     * before lib/stdlib.esk (which unconditionally requires core.manifold)
     * ever compiles, so vm_compile_module_by_name's "keep the VM's builtin
     * when the canonical stdlib repeats its public wrapper" rule discarded
     * the module's own definitions under every colliding name — silently,
     * since native LLVM codegen has no such bootstrap step and always ran
     * the module's code, so only the VM and WASM engines (which bootstrap
     * through here) diverged. Each fallback op now has its own "-handle"-
     * suffixed (or, where one already existed, low-level) name, so both
     * surfaces are reachable and the "manifold-*" names are the module's
     * alone — the collisions were a naming accident, not a place either
     * surface was meant to shadow the other.
     *
     * The rename did cost one thing the collision had been paying for by
     * accident: the cross-surface gates recognised these rows as covered on
     * the native engine only because the SAME name was defined in
     * lib/core/manifold.esk. Renaming them apart made four rows read as
     * VM-only builtins the native engine had never registered. The `mirrors:`
     * annotations below state that relation explicitly instead of leaning on
     * name identity — each names the core.manifold entry point the native
     * engine actually runs. The hyperbolic constructor takes the curvature as
     * an argument where the module fixes the Poincare ball at K = -1; that is
     * the fallback surface being lower-level, not a second construct. */
    {"make-euclidean-manifold-handle", 804, 1},   /* mirrors: make-euclidean-manifold */
    {"make-hyperbolic-manifold-handle", 805, 2},  /* mirrors: make-hyperbolic-manifold */
    {"make-spherical-manifold-handle", 806, 1},   /* mirrors: make-spherical-manifold */
    {"make-product-manifold", 807, 2},
    {"manifold-curvature", 808, 1},
    {"hyperbolic-exp-map", 809, 3}, {"manifold-exp-map", 809, 3},
    {"hyperbolic-log-map", 810, 3}, {"manifold-log-map", 810, 3},
    {"geodesic-distance", 811, 3}, {"manifold-distance", 811, 3},
    {"parallel-transport", 812, 4},
    {"manifold-project", 813, 2},
    {"mobius-add", 814, 3}, {"mobius-scalar-mul", 815, 3},
    {"poincare-distance", 816, 3}, {"frechet-mean", 817, 3},
    {"great-circle-distance", 819, 2}, {"slerp", 820, 3},
    {"spherical-exp", 821, 2}, {"spherical-exp-map", 821, 2},
    {"spherical-log", 822, 2}, {"spherical-log-map", 822, 2},
    {"spherical-project", 823, 1},
    {"so3-exp", 824, 1}, {"so3-log", 825, 1},
    {"se3-exp", 826, 1}, {"se3-log", 827, 1},
    {"quaternion-mul", 828, 2},
    {"metric-tensor", 829, 1}, {"christoffel", 830, 2},
    {"riemann-curvature", 831, 1}, {"ricci-scalar", 832, 1},
    {"sectional-curvature", 833, 3},
    {"wedge-product", 834, 2}, {"exterior-derivative", 835, 1},
    {"hodge-star", 836, 2}, {"interior-product", 837, 2}, {"pullback", 838, 2},
    {"riemannian-sgd-step", 839, 4},
    {"riemannian-adam-step", 840, 6},
    {"riemannian-grad", 841, 3}, {"retraction", 842, 3},
    {"vector-transport", 843, 4},
    {"geodesic-attention-scores", 844, 3},
    {"geodesic-attention-values", 845, 3},
    {"curvature-softmax", 846, 2},
    {"geodesic-attention-forward", 847, 4},
    {"set-curvature!", 850, 2}, {"get-curvature", 851, 1},
    {"curvature-gradient", 852, 2},
    {"transition-geometry!", 853, 3},
    {"manifold-interpolate", 854, 3},
    {"curvature-hessian", 855, 2}, {"adaptive-curvature-step", 856, 2},
    {"manifold-handle-type", 857, 1},  /* mirrors: manifold-type */
    {"manifold-dim", 858, 1},
    {"manifold-destroy!", 859, 1},
    {"make-riemannian-adam-state", 860, 1},
    {"riemannian-adam-step!", 861, 7},
    /* ═══════════════════════════════════════════════════════════════
     * Consciousness Engine — IDs 500-549
     * ═══════════════════════════════════════════════════════════════ */
    {"make-logic-var", 500, 1},
    {"logic-var?", 501, 1}, {"unify", 502, 3}, {"walk", 503, 2},
    {"make-substitution", 505, 0}, {"substitution?", 506, 1},
    {"_make-fact1", 507, 1}, {"fact?", 508, 1},
    {"make-kb", 509, 0}, {"kb?", 510, 1},
    {"kb-assert!", 511, 2}, {"kb-query", 512, 2},
    {"_make-fg2", 520, 2}, {"factor-graph?", 521, 1},
    {"fg-add-factor!", 522, 3}, {"fg-infer!", 523, 3},
    {"fg-update-cpt!", 524, 3},
    {"free-energy", 525, 2}, {"expected-free-energy", 526, 3},
    {"fg-observe!", 527, 3}, {"free-energy-bethe", 528, 2},
    {"make-workspace", 540, 2}, {"workspace?", 541, 1},
    {"ws-register!", 542, 3}, {"ws-step!", 543, 1},
    {"ws-get-content", 544, 1}, {"ws-set-content!", 545, 2},
    {"ws-get-dim", 546, 1}, {"ws-get-step-count", 547, 1},
    /* R7RS dynamic parameters — make-parameter has optional arity and is
     * lowered directly by vm_compiler.c; these fixed-arity operations remain
     * first-class preamble closures. */
    {"parameter-ref", 701, 1}, {"parameter?", 704, 1},
    /* ═══════════════════════════════════════════════════════════════
     * I/O — IDs 580-602
     * ═══════════════════════════════════════════════════════════════ */
    {"open-input-file", 580, 1}, {"open-output-file", 581, 1},
    {"close-port", 582, 1}, {"read-char", 583, 1, -2}, {"read-line", 585, 1, -2},
    {"write-char", 586, 1}, {"write-string", 587, 2, 1},
    {"_read0", 588, 0}, {"_read1", 619, 1},
    {"eof-object?", 592, 1},
    {"open-input-string", 596, 1}, {"open-output-string", 597, 0},
    {"get-output-string", 598, 1}, {"file-exists?", 599, 1},
    {"delete-file", 600, 1},
    {"directory-entries", 601, 1}, {"command-line", 602, 0},
    /* System termination — 2097. The native LLVM engine lowers `exit` as a
     * noreturn libc call; the VM exposes the same documented procedure as a
     * first-class closure so failure branches work on both engines. */
    {"exit", 2097, 1},
    {"term-cursor-pos", 603, 0},
    {"term-set-scroll-region", 1930, 2}, {"term-reset-scroll-region", 1931, 0},
    {"term-enable-mouse", 1932, 0}, {"term-disable-mouse", 1933, 0},
    {"term-read-mouse-event", 1934, 1},
    {"term-enable-alternate-screen", 1935, 0},
    {"term-disable-alternate-screen", 1936, 0},
    {"term-clipboard-write", 1937, 1}, {"term-clipboard-read", 1938, 0},
    {"term-hyperlink", 1939, 2}, {"term-detect-capabilities", 1940, 0},
    {"term-bell", 1941, 0},
    {"fs-watch-native", 1942, 2}, {"fs-watch-recursive", 1943, 2},
    {"fs-watch-poll", 1944, 1}, {"fs-unwatch", 1945, 1},
    {"ansi-strip", 1946, 1}, {"string-display-width", 1947, 1},
    {"string-truncate-display", 1948, 3},
    {"executable-path", 1949, 1}, {"monotonic-time-ms", 1950, 0},
    {"temp-directory", 1951, 0}, {"prevent-sleep", 1952, 1},
    {"allow-sleep", 1953, 1},
    {"url-encode", 1954, 1}, {"url-decode", 1955, 1},
    {"url-parse", 1960, 1},
    {"base64url-encode", 1961, 1}, {"base64url-decode", 1962, 1},
    {"base64-encode-string", 2080, 1}, {"base64-decode-string", 2081, 1},
    {"uuid-v4", 1963, 0}, {"constant-time-equal?", 1964, 2},
    {"sha256-file", 1965, 1},
    {"regex-compile", 1966, 1}, {"regex-free", 1967, 1},
    {"regex-match", 1968, 2}, {"regex-match?", 1969, 2},
    {"regex-match-groups", 1970, 2}, {"regex-split", 1971, 2},
    {"current-timestamp", 1972, 0}, {"current-time-ns", 1973, 0},
    {"format-iso8601", 1974, 1}, {"parse-iso8601", 1975, 1},
    {"format-relative", 1976, 1}, {"local-timezone-offset", 1977, 0},
    {"diff-lines", 1978, 2}, {"fuzzy-match", 1979, 4},
    {"semver-parse", 1980, 1}, {"semver-compare", 1981, 2},
    {"semver-satisfies?", 1982, 2},
    {"make-pipe", 1983, 0}, {"fd-write", 1984, 2},
    {"make-line-reader", 1985, 2}, {"line-reader-poll", 1986, 1},
    {"line-reader-close", 1987, 1}, {"fd-close", 1988, 1},
    /* ESH-0011 portable event loop — IDs 2220-2225. The VM calls the same
     * lib/core/event_loop.c the native backends do, so there is no parity gap
     * to justify: handles, interest bits and poll results are identical. */
    {"make-event-loop", 2220, 1}, {"event-loop-add-fd!", 2221, 3},
    {"event-loop-remove-fd!", 2222, 2}, {"event-loop-poll", 2223, 2},
    {"event-loop-close", 2224, 1}, {"event-loop-backend", 2225, 0},
    /* Directed rounding (certified enclosures) — IDs 2228-2229. Unary
     * Scheme surface; direction is fixed by the native ID, not an argument
     * (see lib/backend/llvm_codegen.cpp's codegenNextafter for the matching
     * native-codegen lowering and the rationale for nextafter over
     * fesetround). */
    {"fl-next-up", 2228, 1}, {"fl-next-down", 2229, 1},
    {"stop-gradient", 2252, 1},
    {"make-lru-cache", 1989, 1}, {"lru-get", 1990, 2},
    {"lru-set!", 1991, 3}, {"lru-has?", 1992, 2},
    {"lru-delete!", 1993, 2}, {"lru-clear!", 1994, 1},
    {"lru-size", 1995, 1},
    {"_emit-event", 1996, 3}, {"make-event-emitter", 1997, 0},
    {"on!", 1998, 3}, {"once!", 1999, 3}, {"off!", 2000, 3},
    {"make-channel", 2001, 1}, {"channel-send!", 2002, 2},
    {"channel-receive", 2003, 2}, {"channel-recv!", 2003, 2},
    {"channel-try-receive", 2004, 1}, {"channel-try-recv!", 2004, 1},
    {"channel-close!", 2005, 1}, {"make-mutex", 2006, 0},
    {"mutex-lock!", 2007, 1}, {"mutex-unlock!", 2008, 1},
    {"with-mutex", 2009, 2}, {"make-condition-variable", 2010, 0},
    {"make-condvar", 2010, 0}, {"condition-wait", 2011, 2},
    {"condvar-wait!", 2011, 2}, {"condition-signal", 2012, 1},
    {"condvar-signal!", 2012, 1}, {"condition-broadcast", 2013, 1},
    {"condvar-broadcast!", 2013, 1},
    {"json-get-in", 2014, 3, 2}, {"json-stringify-pretty", 2015, 2},
    {"json-merge", 2016, 2},
    {"compression-available", 2017, 0}, {"deflate", 2018, 1},
    {"inflate", 2019, 1}, {"gzip", 2020, 1}, {"gunzip", 2021, 1},
    {"make-timer", 2022, 2}, {"timer-cancel!", 2023, 1},
    {"make-interval", 2024, 2}, {"interval-cancel!", 2025, 1},
    {"timer-check", 2026, 1},
    {"db-transaction", 2027, 2}, {"db-busy-timeout", 2028, 2},
    {"db-last-insert-id", 2029, 1}, {"db-changes", 2030, 1},
    {"at-exit", 2031, 1},
    {"dlopen", 2032, 1}, {"dlsym", 2033, 2}, {"dlclose", 2034, 1},
    {"_format-list", 2035, 2},
    {"yoga-node-create", 2036, 0}, {"yoga-node-set!", 2037, 3},
    {"yoga-node-add-child!", 2038, 2}, {"yoga-node-calculate!", 2039, 3},
    {"yoga-node-get-computed", 2040, 2}, {"yoga-node-free!", 2041, 1},
    {"http-server-create", 2042, 1}, {"http-server-port", 2043, 1},
    {"http-server-accept", 2044, 3}, {"http-server-respond", 2045, 4},
    {"http-server-close", 2046, 1},
    {"http-request", 2047, 5},
    {"websocket-connect", 2048, 2}, {"websocket-send", 2049, 2},
    {"websocket-send-binary", 2050, 2}, {"websocket-receive", 2051, 2},
    {"websocket-close", 2052, 1},
    {"ts-parser-new", 2053, 1}, {"ts-parser-free", 2054, 1},
    {"ts-parse", 2055, 2}, {"ts-tree-free", 2056, 1},
    {"ts-node-type", 2057, 1}, {"ts-node-text", 2058, 2},
    {"ts-node-children", 2059, 1}, {"ts-query-new", 2060, 2},
    {"ts-query-matches", 2061, 3}, {"ts-query-free", 2062, 1},
    {"ts-available", 2063, 0}, {"ts-tree-root", 2064, 1},
    {"http-set-proxy", 2065, 1}, {"http-set-tls-client-cert", 2066, 3},
    {"display-error", 2067, 1},
    {"open-binary-input-file", 2068, 1}, {"open-binary-output-file", 2069, 1},
    {"read-u8", 2070, 1, -2}, {"write-u8", 2071, 2, 1},
    {"read-bytevector", 2072, 2, 1}, {"write-bytevector", 2073, 2, 1},
    {"string-ends-with?", 1956, 2}, {"string-index-of", 1957, 3},
    {"string-pad-left", 1958, 3}, {"string-pad-right", 1959, 3},
    /* Parallel primitives — IDs 620-628 */
    {"parallel-map", 620, 2}, {"parallel-filter", 621, 2},
    {"parallel-fold", 622, 3}, {"parallel-for-each", 623, 2},
    {"future", 625, 1}, {"force", 132, 1}, {"force-future", 626, 1},
    {"procedure-arity", 2380, 1}, {"features", 2381, 0},
    {"future-ready?", 627, 1},
    {"thread-pool-info", 628, 0}, {"thread-pool-size", 628, 0},
    /* Bytevectors — IDs 680-689 */
    {"make-bytevector", 680, 2, 1}, {"bytevector-length", 681, 1},
    {"bytevector-u8-ref", 682, 2}, {"bytevector-u8-set!", 683, 3},
    {"bytevector-append", 684, 2, -2}, {"bytevector-copy!", 685, 3},
    {"bytevector?", 686, 1}, {"bytevector-copy", 687, 1},
    /* The prelude's variadic bytevector wrapper passes its rest list here. */
    {"_bytevector-from-list", 2250, 1},
    {"utf8->string", 688, 1}, {"string->utf8", 689, 1},
    /* ═══════════════════════════════════════════════════════════════
     * Hash tables — IDs 660-670
     * ═══════════════════════════════════════════════════════════════ */
    {"make-hash-table", 660, 0},
    /* `hash-ref` shares opcode 661 with the three-argument
     * `hash-table-ref/default`: the third operand is the default to
     * return on a miss, and `(hash-ref table key)` legitimately omits
     * it. The documented arity is 2. */
    {"hash-ref", 661, 3, 2}, {"hash-table-ref/default", 661, 3},
    {"hash-table-ref", 2448, 3, 2},
    {"hash-set!", 662, 3}, {"hash-table-set!", 662, 3},
    {"hash-delete!", 663, 2}, {"hash-remove!", 663, 2},
    {"hash-table-delete!", 663, 2},
    {"hash-has-key?", 664, 2}, {"hash-table-contains?", 664, 2},
    {"hash-table-exists?", 664, 2},
    {"hash-keys", 665, 1}, {"hash-table-keys", 665, 1},
    {"hash-values", 666, 1}, {"hash-table-values", 666, 1},
    {"hash-count", 667, 1}, {"hash-table-size", 667, 1},
    {"hash-table/count", 667, 1},
    {"hash-clear!", 669, 1}, {"hash-table-clear!", 669, 1},
    {"hash-table?", 670, 1},
    /* ═══════════════════════════════════════════════════════════════
     * Character operations — IDs 680-691
     * ═══════════════════════════════════════════════════════════════ */
    {"char-alphabetic?", 1680, 1}, {"char-numeric?", 1681, 1},
    {"char-whitespace?", 1682, 1}, {"char-upper-case?", 1683, 1},
    {"char-lower-case?", 1684, 1}, {"char-upcase", 1685, 1},
    {"char-downcase", 1686, 1},
    {"char=?", 1687, 2}, {"char<?", 1688, 2}, {"char>?", 1689, 2},
    /* Extended character operations — IDs 2400-2407 (ADR-0064 Wave 1B) */
    {"char-ci=?", 2400, 2}, {"char-ci<?", 2401, 2}, {"char-ci>?", 2402, 2},
    {"char-ci<=?", 2403, 2}, {"char-ci>=?", 2404, 2},
    {"char-foldcase", 2405, 1}, {"digit-value", 2406, 1},
    {"char-ready?", 2407, 1, -2},
    /* ═══════════════════════════════════════════════════════════════
     * Bitwise operations — IDs 1692-1696, 2200-2202
     * ═══════════════════════════════════════════════════════════════ */
    {"bitwise-and", 1692, 2}, {"bitwise-or", 1693, 2},
    {"bitwise-xor", 1694, 2}, {"bitwise-not", 1695, 1},
    {"arithmetic-shift", 1696, 2},
    /* Directional shift spellings and population count, documented in
     * docs/tutorials/20_BITWISE_AND_SYSTEM.md; `bit-count` is the
     * docs/API_REFERENCE.md spelling of `popcount`. */
    {"bit-shift-left", 2200, 2}, {"bit-shift-right", 2201, 2},
    {"popcount", 2202, 1}, {"bit-count", 2202, 1},
    /* ═══════════════════════════════════════════════════════════════
     * Type predicates — IDs 1697-1710
     * ═══════════════════════════════════════════════════════════════ */
    {"real?", 1697, 1}, {"rational?", 1698, 1}, {"tensor?", 1699, 1},
    /* SW-31: integer? had NO builtin entry — it existed only as a compiler
     * intercept, so it could not be passed as a value at all. */
    {"integer?", 1717, 1},
    {"type-of", 740, 1},
    {"type-name", 2243, 1},
    /* Error objects — IDs 711-714.
     * These three were misbound by one slot: native 711 is error-MESSAGE and
     * 712 is error-TYPE, so R7RS `error-object?` answered the message string
     * ("boom" instead of #t) and `error-object-message` answered the type
     * ("error" instead of "boom"). The predicate is 714 and the message is 711.
     * It only became observable once `(error ...)` and the tensor-operand
     * rejections started raising catchably — before that no `guard` could reach
     * an error object on the VM at all. */
    {"error-object?", 714, 1}, {"error-object-message", 711, 1},
    {"error-object-irritants", 713, 1},
    /* Math extensions — IDs 720-746 */
    {"cosh", 720, 1}, {"sinh", 721, 1}, {"tanh", 722, 1},
    {"sign", 743, 1}, {"linspace", 746, 3}, {"eye", 745, 1},
    /* SW-220: IDs 731-738, and `inexact` is R7RS's name for exact->inexact */
    {"asinh", 731, 1}, {"acosh", 732, 1}, {"atanh", 733, 1}, {"log2", 734, 1},
    {"log10", 735, 1}, {"exp2", 736, 1}, {"cbrt", 737, 1}, {"square", 738, 1},
    {"inexact", 213, 1}, {"atan2", 250, 2},
    /* Port predicates — IDs 728-730 */
    {"input-port?", 728, 1}, {"output-port?", 729, 1}, {"port?", 730, 1},
    /* ═══════════════════════════════════════════════════════════════
     * Higher-order (native accelerated) — IDs 900-910
     * ═══════════════════════════════════════════════════════════════ */
    {"any", 900, 2}, {"every", 901, 2}, {"find", 902, 2},
    {"take", 903, 2}, {"drop", 904, 2},
    {"string-reverse", 905, 1}, {"string-repeat", 906, 2},
    {"string-trim", 907, 1}, {"string-split", 908, 2},
    {"string-join", 909, 2},
    /* ═══════════════════════════════════════════════════════════════
     * System Information — IDs 1700-1719
     * ═══════════════════════════════════════════════════════════════ */
    {"os-type", 1700, 0}, {"os-arch", 1701, 0},
    {"home-directory", 1702, 0}, {"current-directory", 1703, 0},
    {"set-current-directory!", 1704, 1},
    {"hostname", 1705, 0}, {"username", 1706, 0},
    {"cpu-count", 1707, 0}, {"executable-exists?", 1708, 1},
    {"current-time-ms", 1709, 0}, {"getpid", 1710, 0},
    {"sleep-ms", 1711, 1}, {"setenv", 1712, 2}, {"unsetenv", 1713, 1},
    {"current-error-port", 1714, 0},
    /* The prelude binds current-input-port, current-output-port and
     * current-error-port to the parameter objects this returns. */
    {"_std-port-parameter", 2242, 1},  /* mirrors: current-output-port */
    {"getenv", 1715, 1}, {"get-environment-variable", 1715, 1},
    /* ═══════════════════════════════════════════════════════════════
     * Path Manipulation — IDs 1720-1739
     * ═══════════════════════════════════════════════════════════════ */
    {"path-join", 1720, 2}, {"path-dirname", 1721, 1},
    {"path-basename", 1722, 1}, {"path-extname", 1723, 1},
    {"path-is-absolute?", 1724, 1}, {"path-normalize", 1725, 1},
    {"realpath", 1726, 1}, {"path-relative", 1727, 2},
    {"path-resolve", 1728, 2},
    /* ═══════════════════════════════════════════════════════════════
     * Filesystem — IDs 1740-1769
     * ═══════════════════════════════════════════════════════════════ */
    {"file-size", 1740, 1}, {"file-stat", 1741, 1},
    {"file-rename", 1742, 2}, {"file-copy", 1743, 2},
    {"mkdir-recursive", 1744, 1}, {"file-chmod", 1745, 2},
    {"symlink-create", 1746, 2}, {"symlink-read", 1747, 1},
    {"directory-walk", 1748, 1}, {"directory-delete-recursive", 1749, 1},
    {"mkstemp", 1750, 1}, {"mkdtemp", 1751, 1},
    {"file-mtime", 1752, 1}, {"file-atime", 1753, 1},
    {"file-lock", 1754, 1}, {"file-unlock", 1755, 1},
    {"glob-expand", 1756, 1}, {"glob-match", 1757, 2},
    {"file-mmap", 1758, 3, 1}, {"file-munmap", 1759, 1},
    {"make-temp-file", 1760, 3}, {"make-temp-dir", 1761, 2},
    /* ═══════════════════════════════════════════════════════════════
     * Shell Utilities — IDs 1770-1779
     * ═══════════════════════════════════════════════════════════════ */
    {"shell-quote", 1770, 1}, {"shell-split", 1771, 1},
    /* ═══════════════════════════════════════════════════════════════
     * Process Management — IDs 1780-1799
     * ═══════════════════════════════════════════════════════════════ */
    {"process-spawn", 1780, 3, 2}, {"process-wait", 1781, 1},
    {"process-spawn-with-env", 1780, 3},
    {"process-spawn-argv-env", 1780, 3},
    {"process-spawn-argv-options", 1803, 2},
    {"process-spawn-argv-with-options", 1803, 2},
    {"process-kill", 1782, 2}, {"io-poll", 1783, 2},
    {"poll", 1783, 2}, {"process-pid", 1784, 0},
    {"process-setpgid", 1785, 2}, {"process-kill-tree", 1786, 2},
    {"process-spawn-pty", 1787, 1}, {"process-read-nonblocking", 1788, 2},
    {"fork", 1789, 0},
    {"unix-socket-connect", 1790, 1}, {"socket-send", 1791, 2},
    {"socket-recv", 1792, 2}, {"socket-close", 1793, 1},
    {"signal-install", 1794, 1}, {"signal-check", 1795, 0},
    {"signal-reset", 1796, 1}, {"signal-ignore", 1797, 1},
    {"signal-count", 1798, 0},
    {"execv", 1799, 2},
    /* ═══════════════════════════════════════════════════════════════
     * KB Extensions — IDs 1800-1809
     * ═══════════════════════════════════════════════════════════════ */
    {"kb-count", 1800, 1}, {"kb-retract!", 1801, 2},
    {"kb-count-predicate", 1802, 2}, {"kb-count-matching", 1802, 2},
    /* ═══════════════════════════════════════════════════════════════
     * Factor Graph Extensions — IDs 1810-1819
     * ═══════════════════════════════════════════════════════════════ */
    {"fg-marginal", 1810, 2}, {"fg-entropy", 1811, 2},
    {"fg-total-entropy", 1812, 1}, {"fg-joint-entropy", 1812, 1},
    /* Tensor persistence is registered once above at IDs 802/803.  The old
     * 1820/1821 ESKT entries shadowed the validated ESKM loaders because the
     * preamble binds duplicate names in declaration order. */
    {"kb-save", 1822, 2},
    /* ═══════════════════════════════════════════════════════════════
     * Image I/O — IDs 1850-1859
     * ═══════════════════════════════════════════════════════════════ */
    {"image-read", 1850, 1}, {"image-write", 1851, 3},
    {"image-to-grayscale", 1852, 1}, {"image-resize", 1853, 3},
    /* Seeded pseudorandom numbers — the native VM uses the same hosted
     * runtime state as AOT/JIT; the WASM VM uses the same algorithm locally. */
    {"random", 1863, 0}, {"srand48", 1864, 1},
    {"make-prng", 1866, 1}, {"prng?", 1867, 1},
    {"prng-random", 1868, 1}, {"prng-random-integer", 1869, 2},
    /* Quantum-inspired RNG — IDs 1860-1862 */
    {"quantum-random", 1860, 0},
    {"quantum-random-int", 1861, 1},
    {"quantum-random-range", 1862, 2},
    /* ═══════════════════════════════════════════════════════════════
     * User-reachable region handles (#341) — IDs 2210-2212
     *
     * The variadic surface forms `region-open` and `region-close` are folded
     * onto these fixed-arity natives by the prelude (BUILTINS[] is fixed-arity
     * only); `region-open?` is direct. All three dispatch into the SAME C
     * implementation the native backend uses (lib/core/runtime_regions.cpp), so
     * the handle protocol, its validation and its error text cannot diverge
     * between substrates. What differs is only reclamation: a close here is
     * bookkeeping-only and frees no VM heap. This is the ONE region surface the
     * VM does not reclaim — `with-region` does, through the Stage-1 evacuator
     * (vm_region_evac.c), whose lexical extent tells the teardown where the
     * region ends; a handle can be closed out of order, from another dynamic
     * extent, or never. Wiring handles through the same evacuator is Stage-2.
     * See tests/vm_parity/PARITY.tsv.
     * ═══════════════════════════════════════════════════════════════ */
    {"_region-open", 2210, 2},
    {"_region-close-list", 2211, 2},
    {"region-open?", 2212, 1},
    /* ═══════════════════════════════════════════════════════════════
     * ADR-0064 Wave 2A: Tensor linalg & manipulation (IDs 2500-2534)
     * ═══════════════════════════════════════════════════════════════ */
    {"det", 2500, 0, 0, 1},
    {"tensor-det", 2501, 0, 0, 1},
    {"norm", 2502, 0, 0, 1},
    {"tensor-norm", 2503, 0, 0, 1},
    {"outer", 2504, 0, 0, 1},
    {"einsum", 2505, 0, 0, 1},
    {"pad", 2506, 0, 0, 1},
    {"slice", 2507, 0, 0, 1},
    {"split", 2508, 0, 0, 1},
    {"squeeze", 2509, 0, 0, 1},
    {"unsqueeze", 2510, 0, 0, 1},
    {"stack", 2511, 0, 0, 1},
    {"tile", 2512, 0, 0, 1},
    {"tensor->vector", 2513, 0, 0, 1},
    {"vector->tensor", 2514, 0, 0, 1},
    {"tensor-length", 2515, 0, 0, 1},
    {"tensor-set", 2516, 0, 0, 1},
    {"tensor-argmax", 2517, 0, 0, 1},
    {"tensor-argmin", 2518, 0, 0, 1},
    {"tensor-reduce", 2519, 0, 0, 1},
    {"tensor-reduce-all", 2520, 0, 0, 1},
    {"tensor-std", 2521, 0, 0, 1},
    {"tensor-var", 2522, 0, 0, 1},
    {"tensor-cov", 2523, 0, 0, 1},
    {"tensor-corrcoef", 2524, 0, 0, 1},
    {"tensor-cholesky", 2525, 0, 0, 1},
    {"tensor-lu", 2526, 0, 0, 1},
    {"tensor-qr", 2527, 0, 0, 1},
    {"tensor-solve", 2528, 0, 0, 1},
    {"tensor-svd", 2529, 0, 0, 1},
    {"tensor-disk-fill!", 2530, 0, 0, 1},
    {"tensor-rect-fill!", 2531, 0, 0, 1},
    {"tensor-token-estimate", 2532, 0, 0, 1},
    {"matrix-to-string", 2533, 0, 0, 1},
    {"vector-to-string", 2534, 0, 0, 1},
    /* ═══════════════════════════════════════════════════════════════
     * ADR-0064 Wave 2B: Portable ML/NN/loss/opt/dataloader (IDs 2550-2613)
     * ═══════════════════════════════════════════════════════════════ */
    {"celu", 2550, 2, 1},
    {"elu", 2551, 2, 1},
    {"gelu", 2552, 1},
    {"hard-sigmoid", 2553, 1},
    {"hard-swish", 2554, 1},
    {"leaky-relu", 2555, 2, 1},
    {"mish", 2556, 1},
    {"selu", 2557, 1},
    {"silu", 2558, 1},
    {"softplus", 2559, 2, 1},
    {"_wave2b-swish", 2560, 2}, /* mirrors: swish */
    {"bce-loss", 2561, 2},
    {"binary-cross-entropy-loss", 2562, 2},
    {"contrastive-loss", 2563, 4, 3},
    {"cosine-embedding-loss", 2564, 4, 3},
    {"focal-loss", 2565, 3, 2},
    {"hinge-loss", 2566, 2},
    {"huber-loss", 2567, 3, 2},
    {"kl-div-loss", 2568, 2},
    {"label-smoothing-loss", 2569, 4, 3},
    {"mae-loss", 2570, 2},
    {"mse-loss", 2571, 2},
    {"smooth-l1-loss", 2572, 3, 2},
    {"triplet-loss", 2573, 4, 3},
    {"avg-pool2d", 2574, 3},
    {"max-pool2d", 2575, 3},
    {"batch-norm", 2576, 5, 4},
    {"conv1d", 2577, 3},
    {"conv2d", 2578, 4, 3},
    {"conv3d", 2579, 4, 2},
    {"dropout", 2580, 2},
    {"embedding", 2581, 2},
    {"feed-forward", 2582, 5},
    {"multi-head-attention", 2583, 9, 8},
    {"causal-mask", 2584, 1},
    {"padding-mask", 2585, 2},
    {"positional-encoding", 2586, 2},
    {"rotary-embedding", 2587, 3},
    {"dequant-q4_0", 2588, 2},
    {"dequant-q8_0", 2589, 2},
    {"kaiming-normal!", 2590, 2},
    {"kaiming-uniform!", 2591, 2},
    {"xavier-normal!", 2592, 3},
    {"xavier-uniform!", 2593, 3},
    {"lecun-normal!", 2594, 2},
    {"check-grad-health", 2595, 1},
    {"clip-grad-norm!", 2596, 2},
    {"zero-grad!", 2597, 1},
    {"sgd-step", 2598, 5, 3},
    {"adam-step", 2599, 9, 6},
    {"adamw-step", 2600, 10, 6},
    {"adagrad-step", 2601, 5, 4},
    {"rmsprop-step", 2602, 6, 4},
    {"cosine-annealing-lr", 2603, 4},
    {"exponential-decay-lr", 2604, 3},
    {"linear-warmup-lr", 2605, 3},
    {"step-decay-lr", 2606, 4},
    {"make-dataloader", 2607, 3, 2},
    {"dataloader-has-next?", 2608, 1},
    {"dataloader-length", 2609, 1},
    {"dataloader-next", 2610, 1},
    {"dataloader-reset", 2611, 1},
    {"dataloader-reset!", 2612, 1},
    {"train-test-split", 2613, 3, 2},
    /* ═══════════════════════════════════════════════════════════════
     * ADR-0064 Wave 2C: Differentiable external memory & SDNC (2630-2656)
     * ═══════════════════════════════════════════════════════════════ */
    {"make-dnc-memory", 2630, 2}, {"dnc-memory?", 2631, 1},
    {"dnc-content-address", 2632, 3}, {"dnc-loc-address", 2633, 3},
    {"dnc-alloc-weights", 2634, 2}, {"dnc-read", 2635, 2},
    {"dnc-write!", 2636, 4}, {"dnc-read-grad", 2637, 4},
    {"sdnc-program", 2650, 1}, {"sdnc?", 2651, 1},
    {"sdnc-run", 2652, 2}, {"sdnc-params", 2653, 1},
    {"sdnc-set-params!", 2654, 2},
    {"sdnc-weight-grad", 2655, 4, 3},
    {"sdnc-improve!", 2656, 4},
    /* ═══════════════════════════════════════════════════════════════
     * ADR-0064 Wave 3: Host I/O, Time, PRNG, KB & ONNX (2700-2745)
     * ═══════════════════════════════════════════════════════════════ */
    {"binary-port?", 2700, 1},
    {"textual-port?", 2701, 1},
    {"input-port-open?", 2702, 1},
    {"output-port-open?", 2703, 1},
    {"_wave3-input-parameter", 2704, 0}, /* mirrors: current-input-port */
    {"_wave3-output-parameter", 2705, 0}, /* mirrors: current-output-port */
    {"close-input-port", 2706, 1},
    {"close-output-port", 2707, 1},
    {"_wave3-flush-output-port", 2708, 1}, /* mirrors: flush-output-port */
    {"eof-object", 2709, 0},
    {"_wave3-u8-ready", 2710, 1}, /* mirrors: u8-ready? */
    {"_wave3-peek-char", 2711, 1}, /* mirrors: peek-char */
    {"_wave3-peek-u8", 2712, 1}, /* mirrors: peek-u8 */
    {"_wave3-read-string", 2713, 1}, /* mirrors: read-string */
    {"_wave3-read-bytevector", 2714, 1}, /* mirrors: read-bytevector! */
    {"read-file", 2715, 1},
    {"write-file", 2716, 2},
    {"append-file", 2717, 2},
    {"open-output-file-append", 2718, 1},
    {"file-delete", 2719, 1},
    {"file-readable?", 2720, 1},
    {"file-writable?", 2721, 1},
    {"directory-exists?", 2722, 1},
    {"make-directory", 2723, 1},
    {"delete-directory", 2724, 1},
    {"directory-list", 2725, 1},
    {"_wave3-call-input", 2726, 1}, /* mirrors: call-with-input-file */
    {"_wave3-call-output", 2727, 1}, /* mirrors: call-with-output-file */
    {"_wave3-check-port", 2728, 1}, /* mirrors: call-with-port */
    {"_wave3-with-input", 2729, 1}, /* mirrors: with-input-from-file */
    {"_wave3-with-output", 2730, 1}, /* mirrors: with-output-to-file */
    {"_wave3-write-line", 2731, 1}, /* mirrors: write-line */
    {"_wave3-write-simple", 2732, 1}, /* mirrors: write-simple */
    {"_wave3-write-shared", 2733, 1}, /* mirrors: write-shared */
    {"onnx-export-tensor", 2734, 2},
    {"_wave3-report-environment", 2735, 1}, /* mirrors: scheme-report-environment */
    {"current-jiffy", 2736, 0},
    {"jiffies-per-second", 2737, 0},
    {"current-second", 2738, 0},
    {"current-seconds", 2739, 0},
    {"current-time", 2740, 0},
    {"_wave3-time-result", 2741, 2}, /* mirrors: time */
    {"_wave3-randint", 2742, 3}, /* mirrors: randint */
    {"_wave3-randn", 2743, 1}, /* mirrors: randn */
    {"kb-load", 2744, 1},
    {"kb-query-prefix", 2745, 2},
    /* ═══════════════════════════════════════════════════════════════
     * ADR-0064 Wave 4A: Pure-C11 stackful coroutines (2800-2808)
     * ═══════════════════════════════════════════════════════════════ */
    {"make-coroutine", 2800, 1},
    {"coroutine?", 2801, 1},
    {"coroutine-resume", 2802, 2, 1},
    {"coroutine-yield", 2803, 1, -2},
    {"coroutine-status", 2804, 1},
    {"coroutine-raise", 2805, 2},
    {"coroutine-release!", 2806, 1},
    {"coroutine-stats", 2807, 0},
    {"current-coroutine", 2808, 0},
    /* ═══════════════════════════════════════════════════════════════
     * ADR-0064 Wave 4B: eval, environments, AD AST, & embeddable VM (2820-2839)
     * ═══════════════════════════════════════════════════════════════ */
    {"eval", 2820, 2, 1},
    {"interaction-environment", 2821, 0},
    {"environment", 2822, 0},
    {"null-environment", 2823, 1},
    {"_eval-packed", 2824, 1},
    {"_interaction-environment-packed", 2825, 1},
    {"_environment-packed", 2826, 1},
    {"_null-environment-packed", 2827, 1},
    {"_directional-derivative-eval", 2828, 3},
    {"_laplacian-eval", 2829, 2},
    {"_diff-quoted", 2830, 1},
    {"make-dual-number", 2831, 2},
    {"dual-number?", 2832, 1},
    {"autodiff-forward", 2833, 2},
    {"autodiff-reverse", 2834, 2},
    {"_wave4b-reserved-2835", 2835, 0},
    {"_wave4b-reserved-2836", 2836, 0},
    {"_wave4b-reserved-2837", 2837, 0},
    {"_wave4b-reserved-2838", 2838, 0},
    {"_wave4b-reserved-2839", 2839, 0},
    /* Sentinel */
    {"__eshkol-emergency-exit", VM_NATIVE_EMERGENCY_EXIT, 1},
    {"sleep", 1718, 1},
    /* Zero-waiver parity closure (v1.4.0) */
    {"arena_tape_release", 2900, 1},
    {"ad-squared-distance", 2901, 2},
    {"vqe-energy-primitive", 2902, 2},
    {"__arena-used", 2903, 0},
    {"thread-pool-stats", 2904, 0},
    {"system", 2905, 1},
    {"poll-fd", 2906, 3, 2},
    /* Low-level guest memory, pointers, volatile, atomics, fences, target-intrinsic */
    {"null-ptr", 2910, 0},
    {"addr-of", 2911, 1},
    {"ptr->usize", 2912, 1},
    {"usize->ptr", 2913, 1},
    {"ptr-add", 2914, 2},
    {"ptr->string", 2915, 1},
    {"ptr->string-n", 2916, 2},
    {"volatile-load", 2917, 2},
    {"volatile-store!", 2918, 3},
    {"atomic-load", 2919, 3},
    {"atomic-store!", 2920, 4},
    {"atomic-exchange!", 2921, 4},
    {"atomic-compare-exchange!", 2922, 6},
    {"atomic-fetch-add!", 2923, 4},
    {"atomic-fetch-sub!", 2924, 4},
    {"atomic-fetch-and!", 2925, 4},
    {"atomic-fetch-or!", 2926, 4},
    {"atomic-fetch-xor!", 2927, 4},
    {"compiler-fence", 2928, 1},
    {"memory-fence", 2929, 1},
    {"target-intrinsic", 2930, 3},
    {NULL, 0, 0}
};
#if defined(__clang__) || defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

/* The caller obligation carried by ONE BuiltinDef row, in one place.
 *
 * `arity` is the opcode's operand SHAPE; `min_arity` overrides it when the row
 * shares a longer sibling's opcode (0 = unset, so the minimum IS `arity`) and
 * declares the row variadic when negative. Every engine's wrong-arity refusal
 * derives from this function, so none of them can invent a second reading of
 * the same row. */
static int vm_builtin_row_min_arity(const BuiltinDef* def) {
    int declared_min = def->min_arity;
    if (declared_min == ESHKOL_BUILTIN_MIN_VARIADIC) return -1;  /* no claim to make */
    if (declared_min == ESHKOL_BUILTIN_MIN_ZERO) return 0;       /* all optional */
    if (declared_min < 0) return -1;   /* any other negative: no claim */
    return declared_min ? declared_min : def->arity;
}

static int vm_builtin_count(void);

/**
 * @brief Declared arity of the raw BUILTINS[] op bound at top-level local
 *        @p local_index under @p name, or -1 when that local is not a
 *        preamble binding of that builtin.
 *
 * P8 axis-3 (arity_sweep_native_vm_parity): emit_builtin_preamble() binds
 * every BUILTINS[] entry to a FIXED-arity closure whose body is exactly
 * `def->arity` OP_GET_LOCAL loads, but nothing at the call site checked a
 * call's argument count against that arity — a wrong-arity call compiled
 * clean and, at runtime, read whichever uninitialised slot(s) OP_GET_LOCAL
 * landed on. `(ceiling)` (declared arity 1) silently ran as `(ceiling 0)`
 * and printed `0`, while the native engine has refused the same call at
 * compile time since ESH-0362.
 *
 * The discriminator is the BINDING, not the name. Many BUILTINS[] entries
 * (`error`, `append`, `iota`, `hash-ref`, ...) are internal fixed-arity
 * primitives that the Scheme prelude immediately rebinds under the SAME
 * public name at a different (often variadic) arity — the raw 1-argument
 * `error` op backs the public variadic `(error msg irritant...)`. Those
 * prelude defines add a LATER top-level local, so a call that resolves to
 * one is not a call to the raw op and carries none of its arity. Because
 * emit_builtin_preamble() runs first on a fresh chunk, builtin `b` occupies
 * top-level local index `b`: a resolved index below the builtin count whose
 * name still matches is the preamble's own binding and nothing else. That
 * makes the check exact for EVERY builtin rather than a hand-audited subset,
 * and it needs no name allowlist: a prelude wrapper, a user redefinition and
 * a lambda parameter all shadow by resolving somewhere else.
 */
static int vm_builtin_arity_at_index(int local_index, const char* name) {
    int n_builtins = vm_builtin_count();
    if (local_index < 0 || local_index >= n_builtins || !name || !*name) return -1;
    if (strcmp(BUILTINS[local_index].name, name) != 0) return -1;
    /* The MINIMUM, not the opcode's operand count: a builtin that shares a
     * longer sibling's opcode declares its real minimum in min_arity, and 0
     * there means the two are the same. Refusing on the operand count would
     * reject `(hash-ref table key)`, which is the documented two-argument
     * form. */
    return vm_builtin_row_min_arity(&BUILTINS[local_index]);
}

/**
 * @brief How many operands the OPCODE bound at top-level local @p local_index
 *        under @p name loads, or -1 when that local is not a preamble binding
 *        of that builtin.
 *
 * The companion of vm_builtin_arity_at_index(), which answers the CALLER's
 * minimum. The two differ exactly when the row documents an optional
 * parameter, and the gap between them is the number of operands the call site
 * has to supply on the caller's behalf: emit_builtin_preamble() compiles the
 * body as `arity` unconditional OP_GET_LOCAL loads, so a shorter call must
 * arrive with the missing slots already filled by ESHKOL_ABSENT_ARG rather
 * than reading whatever the stack happened to hold.
 */
static int vm_builtin_operands_at_index(int local_index, const char* name) {
    int n_builtins = vm_builtin_count();
    if (local_index < 0 || local_index >= n_builtins || !name || !*name) return -1;
    if (strcmp(BUILTINS[local_index].name, name) != 0) return -1;
    return BUILTINS[local_index].arity;
}

/* THE SHARED ARITY FACT — see inc/eshkol/core/arity_contract.h.
 *
 * BUILTINS[] is the single source: scripts/gen_language_surface.py GENERATES
 * tests/coverage/language_surface.json from it, and
 * scripts/check_builtin_min_arity.py fails the build when the two drift. The
 * native LLVM backend used to keep a SECOND, hand-maintained copy of the same
 * fact — a 34-name `fixed_arity` map in lib/backend/llvm_codegen.cpp — which
 * covered a hand-picked subset and could not be kept in step with this table
 * by anything but vigilance. It consults this function instead, so a builtin
 * cannot be fixed-arity on one engine and something else on the other.
 *
 * Returns the minimum argument count the named builtin requires, or -1 when
 * the table makes NO claim: an unknown name, or a row declared variadic in the
 * native lowering (`gcd`, `lcm`).
 */
int eshkol_builtin_min_arity(const char* name) {
    if (!name || !*name) return -1;
    int n_builtins = vm_builtin_count();
    for (int i = 0; i < n_builtins; i++) {
        if (strcmp(BUILTINS[i].name, name) == 0)
            return vm_builtin_row_min_arity(&BUILTINS[i]);
    }
    return -1;
}

static int vm_language_coverage_compilation_enabled(void) {
#if defined(ESHKOL_VM_WASM) || defined(GENERATE_PRELUDE_CACHE)
    /* Bootstrap bytes are a deterministic build artifact, not an executed
     * coverage sample. An inherited trace directory must not alter them. */
    return 0;
#else
    const char* trace_dir = getenv("ESHKOL_LANGUAGE_COVERAGE_TRACE_DIR");
    return trace_dir && *trace_dir;
#endif
}

/* Stable across processes, architectures, and ESKB serialization.  The
 * coverage gate maps the 31-bit FNV-1a value to the manifest and rejects any
 * collision rather than risking attribution to the wrong public spelling. */
static uint32_t vm_language_coverage_name_hash(const char* name) {
    uint32_t hash = UINT32_C(2166136261);
    if (!name) return 0;
    for (const unsigned char* p = (const unsigned char*)name; *p; ++p) {
        hash ^= (uint32_t)*p;
        hash *= UINT32_C(16777619);
    }
    return hash & UINT32_C(0x7fffffff);
}

static int vm_builtin_count(void) {
    int count = 0;
    while (BUILTINS[count].name) count++;
    return count;
}

#ifndef ESHKOL_VM_WASM
/* First-sighting guards for the VM coverage markers, the VM counterpart of
 * the per-site guard byte the native backend emits.  The runtime records a
 * marker only the first time it sees it, so a marker inside a hot loop used
 * to pay a runtime call, a PID check and a hash-set insert per iteration.
 *
 * Each table is direct-mapped and keyed by exactly the value that identifies
 * the record (builtin row, or the 31-bit head-symbol hash), so a slot that
 * already holds the key proves the runtime has seen that record.  A colliding
 * key only overwrites the slot and costs a later redundant runtime call; it
 * can never suppress a record.  Loads and stores are relaxed atomics: parallel
 * workers share these tables, and a race again costs at most a redundant call
 * because the runtime still deduplicates. */
enum { VM_LANGUAGE_COVERAGE_SEEN_SLOTS = 4096 };
static _Atomic uint32_t vm_language_coverage_seen_native[VM_LANGUAGE_COVERAGE_SEEN_SLOTS];
static _Atomic uint32_t vm_language_coverage_seen_call[VM_LANGUAGE_COVERAGE_SEEN_SLOTS];
static _Atomic uint32_t vm_language_coverage_seen_form[VM_LANGUAGE_COVERAGE_SEEN_SLOTS];
static _Atomic uint32_t vm_language_coverage_seen_read[VM_LANGUAGE_COVERAGE_SEEN_SLOTS];

static int vm_language_coverage_first_sighting(_Atomic uint32_t* slots,
                                               uint32_t key) {
    const uint32_t tag = key + 1u; /* keys are < 2^31; 0 marks an empty slot */
    const uint32_t slot =
        (key ^ (key >> 12) ^ (key >> 24)) & (VM_LANGUAGE_COVERAGE_SEEN_SLOTS - 1);
    if (atomic_load_explicit(&slots[slot], memory_order_relaxed) == tag) return 0;
    atomic_store_explicit(&slots[slot], tag, memory_order_relaxed);
    return 1;
}
#endif

static void vm_language_coverage_native_dispatch(VM* vm, int native_id) {
#ifndef ESHKOL_VM_WASM
    if (!vm || vm->pc < 2 || vm->pc > vm->code_len) return;
    const Instr marker = vm->code[vm->pc - 2];
    if (marker.op != OP_LANGUAGE_COVERAGE || marker.operand < 0) return;

    const int builtin_index = marker.operand;
    const int builtin_count = vm_builtin_count();
    if (builtin_index >= builtin_count) return;
    const BuiltinDef* def = &BUILTINS[builtin_index];
    /* Private packed-tail ABIs still execute the named public builtin.
     * Validate that exact mapping before de-duplication, and record the
     * actual dispatch ID rather than attributing execution to the old ABI. */
    if (def->native_id != native_id &&
        !(def->native_id == 237 && native_id == VM_NATIVE_ERROR_WITH_IRRITANTS) &&
        !(def->native_id == 70 && native_id == VM_NATIVE_APPLY_PACKED)) return;
    if (!vm_language_coverage_first_sighting(vm_language_coverage_seen_native,
                                             (uint32_t)builtin_index)) {
        return;
    }
    eshkol_language_coverage_vm_dispatch(def->name, (uint32_t)native_id);
#else
    (void)vm;
    (void)native_id;
#endif
}

/* Reached only when the compiler armed the marker, i.e. when tracing was on
 * at compile time. Executing the marker IS the evidence: it sits at the head
 * of the compiled form, so an untaken branch never reports its constructs. */
static void vm_language_coverage_form(int name_hash) {
#ifndef ESHKOL_VM_WASM
    if (name_hash <= 0) return;
    if (!vm_language_coverage_first_sighting(vm_language_coverage_seen_form,
                                             (uint32_t)name_hash)) {
        return;
    }
    eshkol_language_coverage_vm_form_hash((uint32_t)name_hash);
#else
    (void)name_hash;
#endif
}

static void vm_language_coverage_read(VM* vm, int binding_hash) {
#ifndef ESHKOL_VM_WASM
    if (!vm || vm->error || binding_hash <= 0 || vm->pc < 2 || vm->pc > vm->code_len) return;
    if (vm->language_coverage_load_pc != vm->pc - 1) return;
    vm->language_coverage_load_pc = 0;
    const uint8_t previous = vm->code[vm->pc - 2].op;
    if (previous != OP_GET_LOCAL && previous != OP_GET_UPVALUE) return;
    if (!vm_language_coverage_first_sighting(vm_language_coverage_seen_read,
                                             (uint32_t)binding_hash)) return;
    eshkol_language_coverage_vm_read_hash((uint32_t)binding_hash);
#else
    (void)vm; (void)binding_hash;
#endif
}

static void vm_language_coverage_named_call(VM* vm, Value func) {
#ifndef ESHKOL_VM_WASM
    if (!vm || func.type != VAL_CLOSURE || vm->pc < 2 || vm->pc > vm->code_len)
        return;
    const Instr marker = vm->code[vm->pc - 2];
    if (marker.op != OP_LANGUAGE_COVERAGE_CALL || marker.operand < 0 ||
        vm->language_coverage_call_pc != vm->pc - 1 ||
        vm->language_coverage_call_hash != (uint32_t)marker.operand) {
        return;
    }
    if (!vm_language_coverage_first_sighting(vm_language_coverage_seen_call,
                                             (uint32_t)marker.operand)) {
        return;
    }
    eshkol_language_coverage_vm_call_hash((uint32_t)marker.operand);
#else
    (void)vm;
    (void)func;
#endif
}

/* Emit preamble: define all builtins as first-class closures.
 * Each builtin becomes a closure that calls NATIVE_CALL with the right ID.
 * This makes builtins passable as arguments: (map even? lst) just works. */
static void emit_builtin_preamble(FuncChunk* c) {
    for (int b = 0; BUILTINS[b].name; b++) {
        const BuiltinDef* def = &BUILTINS[b];
        int func_slot = add_local(c, def->name);
        char identity[256];
        snprintf(identity, sizeof(identity), "vm.builtin:%s", def->name);
        if (func_slot >= 0) c->locals[func_slot].coverage_binding_id =
            vm_language_coverage_name_hash(identity);

        /* Emit: JUMP over body → body (GETL params, NATIVE_CALL, RET) → CLOSURE */
        int cfunc = chunk_add_const(c, INT_VAL(0)); /* placeholder for func PC */
        int jover = placeholder(c);

        int func_pc = c->code_len;
        c->constants[cfunc].as.i = VM_PACK_FUNC_ARITY(
            func_pc, def->variadic ? VM_FUNC_ARITY_VARIADIC : def->arity);

        /* Function body: load args from local slots, call native, return */
        /* Preserve variadic error/apply tails in their new private ABIs.
         * Legacy 237 and 70 retain their original operand layouts for ESKB. */
        if (def->native_id >= 2500 && def->native_id < 2550) {
            chunk_emit(c, OP_PACK_REST, 0);
        } else if (def->variadic && (def->native_id == 237 || def->native_id == 70)) {
            chunk_emit(c, OP_PACK_REST, def->arity);
        } else {
            for (int a = 0; a < def->arity; a++)
                chunk_emit(c, OP_GET_LOCAL, a);
        }
        if (vm_language_coverage_compilation_enabled()) {
            chunk_emit(c, OP_LANGUAGE_COVERAGE, b);
        }
        chunk_emit(c, OP_NATIVE_CALL,
                   def->variadic && def->native_id == 237 ?
                   VM_NATIVE_ERROR_WITH_IRRITANTS :
                   (def->variadic && def->native_id == 70 ?
                    VM_NATIVE_APPLY_PACKED : def->native_id));
        chunk_emit(c, OP_RETURN, 0);

        patch(c, jover, OP_JUMP, c->code_len);
        chunk_emit(c, OP_CLOSURE, cfunc); /* 0 upvalues */
        /* Closure is now on stack at func_slot */
    }
}

/* Embedders that do not link the frontend retain their restricted source
 * profile. Hosted compilation always asks the installed checker. */
static int vm_word_char(char c) {
    return isalnum((unsigned char)c) || c == '-' || c == '_' || c == '?' || c == '!' ||
           c == '>' || c == '<' || c == '*' || c == '/' || c == '%';
}

static int vm_source_carries_linear_annotation(const char* source) {
    /* Quantum registers (ADR-0048) are linear too: qreg annotations, and the
     * forms that create registers without any annotation (qalloc's result is
     * qreg<n> by its signature) or open a quantum region. Also fail closed on
     * define-type when no AST-level bridge is linked so aliases cannot evade
     * linearity checking. */
    static const char* const kLinearTypeNames[] = { "Qubit", "Handle", "Stream", "qreg", "qregion" };
    static const char* const kQuantumForms[] = {
        "qalloc", "define-quantum-region", "with-quantum-region", "call-with-quantum-region",
        "define-type"
    };
    if (!source) return 0;
    for (const char* p = source; *p; ++p) {
        if (p == source || !vm_word_char(p[-1])) {
            for (size_t i = 0; i < sizeof(kQuantumForms) / sizeof(kQuantumForms[0]); ++i) {
                size_t len = strlen(kQuantumForms[i]);
                if (strncmp(p, kQuantumForms[i], len) == 0 && !vm_word_char(p[len])) return 1;
            }
        }
        if (*p != ':') continue;
        const char* q = p + 1;
        while (*q == ' ' || *q == '\t' || *q == '\n' || *q == '\r') q++;
        for (size_t i = 0; i < sizeof(kLinearTypeNames) / sizeof(kLinearTypeNames[0]); ++i) {
            const char* name = kLinearTypeNames[i];
            size_t len = strlen(name);
            if (strncmp(q, name, len) != 0) continue;
            char after = q[len];
            /* Whole word: the annotation ends at a delimiter, never mid-identifier. */
            if (!(isalnum((unsigned char)after) || after == '-' || after == '_' ||
                  after == '?' || after == '!')) {
                return 1;
            }
        }
    }
    return 0;
}

/**
 * @brief True when @p source carries structural types (ADR-0046): a record,
 * channel-endpoint, one-shot or quantified type former, or the record/session
 * libraries whose operations the structural layer types. Such a program has
 * row, rank and protocol obligations the bridge decides, exactly as it
 * decides linearity.
 */
static int vm_source_carries_structural_types(const char* source) {
    static const char* const kMarkers[] = {
        "core.records", "core.sessions", "(forall", "(chan ", "(record ", "(-o "
    };
    if (!source) return 0;
    for (size_t i = 0; i < sizeof(kMarkers) / sizeof(kMarkers[0]); ++i) {
        if (strstr(source, kMarkers[i])) return 1;
    }
    return 0;
}

/* The installed implementation, or NULL. See inc/eshkol/backend/vm.h for why
 * this is a hook and not a direct call: this translation unit ships inside
 * libeshkol-runtime.a, which is linked into every program the compiler emits,
 * and those must not pull in the C++ type checker. */
static EshkolLinearCheckFn g_vm_linear_check = NULL;

void eshkol_vm_install_linear_check(EshkolLinearCheckFn fn) {
    g_vm_linear_check = fn;
}

/* Skip whitespace and return the end of the balanced s-expression at @p p
 * (bounded by @p limit characters), or NULL when there is none. */
static const char* vm_sexp_end(const char* p, size_t limit) {
    while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
    if (!*p || *p == ')') return NULL;
    if (*p != '(') {
        while (*p && *p != ' ' && *p != '\t' && *p != '\n' && *p != '\r' &&
               *p != '(' && *p != ')') p++;
        return p;
    }
    int depth = 0;
    for (size_t n = 0; *p && n < limit; ++p, ++n) {
        if (*p == '(') depth++;
        else if (*p == ')' && --depth == 0) return p + 1;
    }
    return NULL;
}

/* When @p p starts text the reader does not read as code that could carry a
 * type -- a line comment, a string literal, a character literal or a
 * |vertical-line| symbol -- return the first character after it; otherwise
 * return @p p unchanged. */
static const char* vm_skip_inert_text(const char* p) {
    if (*p == ';') {
        while (*p && *p != '\n') p++;
        return p;
    }
    if (*p == '"' || *p == '|') {
        const char close = *p;
        for (p++; *p && *p != close; p++) {
            if (*p == '\\' && p[1]) p++;
        }
        return *p ? p + 1 : p;
    }
    if (p[0] == '#' && p[1] == '\\') {
        p += 2;
        if (*p) p++;
        while (*p && *p != ' ' && *p != '\t' && *p != '\n' && *p != '\r' &&
               *p != '(' && *p != ')' && *p != '"' && *p != ';') p++;
        return p;
    }
    return p;
}

/* True when [begin, end) holds a group (vector X Y ...) with an index: three
 * or more elements, the shape of a length-indexed vector type. */
static int vm_text_has_indexed_vector(const char* begin, const char* end) {
    for (const char* p = begin; p && p < end; ++p) {
        const char* code = vm_skip_inert_text(p);
        if (code != p) {
            if (code >= end) break;
            p = code - 1;
            continue;
        }
        if (*p != '(' || strncmp(p + 1, "vector", 6) != 0) continue;
        const char* q = p + 7;
        if (*q != ' ' && *q != '\t' && *q != '\n' && *q != '\r') continue;
        int elements = 1;
        for (const char* e = vm_sexp_end(q, (size_t)(end - q)); e && e <= end;
             e = vm_sexp_end(e, (size_t)(end - e))) {
            if (++elements >= 3) return 1;
        }
    }
    return 0;
}

/**
 * @brief True when @p source writes a type in the dependent type language
 *        (ADR-0042): a Pi or Sigma, a universe, a define-type family with
 *        declared parameter sorts, or a length-indexed (vector T n) in an
 *        annotation, an ascription, a declaration or a define-type.
 *
 * Such a program can fail a dependent-type obligation, which the native
 * engine refuses to compile; the VM then asks the same front end. A program
 * without these forms cannot fail one, and pays nothing.
 */
static int vm_source_carries_dependent_annotation(const char* source) {
    static const char* const kKeywords[] = {
        "(Pi", "(Sigma", "(\xCE\xA0", "(\xCE\xA3"
    };
    if (!source) return 0;
    /* Comments, strings and character literals are skipped: only code can
     * carry an annotation, and a type spelled in prose is not one. */
    for (const char* p = source; *p; ++p) {
        const char* code = vm_skip_inert_text(p);
        if (code != p) {
            if (!*code) break;
            p = code - 1;
            continue;
        }
        for (size_t i = 0; i < sizeof(kKeywords) / sizeof(kKeywords[0]); ++i) {
            const size_t len = strlen(kKeywords[i]);
            if (strncmp(p, kKeywords[i], len) != 0) continue;
            const char after = p[len];
            if (after == ' ' || after == '\t' || after == '\n' || after == '\r' || after == '(') {
                return 1;
            }
        }
        /* Dependent universe syntax is strictly `(universe <non-neg-int>)`,
         * e.g. `(universe 0)` — never an ordinary local binding `(let ((universe ...)))`
         * (ICC 22729). */
        if (strncmp(p, "(universe", 9) == 0 &&
            (p[9] == ' ' || p[9] == '\t' || p[9] == '\n' || p[9] == '\r')) {
            const char* q = p + 9;
            while (*q == ' ' || *q == '\t' || *q == '\n' || *q == '\r') ++q;
            if (*q >= '0' && *q <= '9') {
                while (*q >= '0' && *q <= '9') ++q;
                while (*q == ' ' || *q == '\t' || *q == '\n' || *q == '\r') ++q;
                if (*q == ')') return 1;
            }
        }
    }
    for (const char* p = source; *p; ++p) {
        const char* code = vm_skip_inert_text(p);
        if (code != p) {
            if (!*code) break;
            p = code - 1;
            continue;
        }
        const char* q = NULL;
        int sexps = 2;
        int define_type = 0;
        if (*p == ':') {
            q = p + 1;
        } else if (strncmp(p, "(the", 4) == 0 && (p[4] == ' ' || p[4] == '\n' || p[4] == '\t')) {
            q = p + 4;
            sexps = 1;
        } else if (strncmp(p, "(define-type", 12) == 0 &&
                   (p[12] == ' ' || p[12] == '\n' || p[12] == '\t')) {
            q = p + 12;
            define_type = 1;
        }
        if (!q) continue;
        const char* start = q;
        const char* end = q;
        for (int i = 0; i < sexps && end; ++i) {
            const char* next = vm_sexp_end(end, 4096);
            if (!next) break;
            if (define_type && i == 0 && memchr(end, ':', (size_t)(next - end))) return 1;
            end = next;
        }
        if (end && end > start && vm_text_has_indexed_vector(start, end)) return 1;
    }
    return 0;
}

static EshkolSourceCheckFn g_vm_dependent_check = NULL;

void eshkol_vm_install_dependent_check(EshkolSourceCheckFn fn) {
    g_vm_dependent_check = fn;
}

/**
 * @brief Run the native engine's dependent-type check over @p source.
 * @return 0 to proceed, nonzero when the VM must refuse this program.
 */
static int vm_reject_dependent_violations(const char* source, const char* source_name) {
    if (!source) return 0;
    if (!g_vm_dependent_check) {
        if (!vm_source_carries_dependent_annotation(source)) return 0;
        vm_compile_error("this build cannot verify dependent types",
                         "no dependent-type checker is installed; link a driver that "
                         "calls eshkol_vm_install_dependent_check()");
        return 1;
    }
    const int failed = g_vm_dependent_check(source, source_name);
    if (failed > 0) {
        /* The bridge printed each failed obligation with the native wording. */
        vm_compile_error("refusing to compile a program whose dependent types do not hold",
                         "each failed obligation is reported above");
        return 1;
    }
    if (failed < 0) {
        vm_compile_error("refusing to compile a program carrying a dependent type "
                         "that the front end could not analyse",
                         "the dependent obligations of this source cannot be verified");
        return 1;
    }
    return 0;
}

/**
 * @brief Run the native engine's linear check over @p source before compiling.
 * @return 0 to proceed, nonzero when the VM must refuse this program.
 */
static int vm_reject_linear_violations(const char* source, const char* source_name) {
    if (!source) return 0;

    if (!g_vm_linear_check) {
        if (!vm_source_carries_linear_annotation(source) &&
            !vm_source_carries_structural_types(source)) return 0;
        vm_compile_error("this build cannot verify linear (no-cloning) typing",
                         "no linear checker is installed; link a driver that "
                         "calls eshkol_vm_install_linear_check(), or remove the "
                         "linear type annotations");
        return 1;
    }

    int violations = g_vm_linear_check(source, source_name);
    if (violations > 0) {
        /* The bridge has already printed each violation, with the same wording
         * the native engine uses — one rule, one diagnostic. */
        vm_compile_error("refusing to compile a program that violates linear "
                         "(no-cloning) or structural (record, rank, protocol) typing",
                         "linear types are use-exactly-once; run with --unsafe "
                         "to bypass (no-cloning is then NOT enforced)");
        return 1;
    }
    if (violations < 0) {
        vm_compile_error("refusing to compile source that the front end could not analyse",
                         "the no-cloning guarantee cannot be verified for this "
                         "source, and an unverified linear program must not run");
        return 1;
    }
    return 0;
}

/* True when @p source writes a refinement type: `(Refine` in any case,
 * followed by whitespace. Aliases are written with the same form. */
static int vm_source_carries_refinement(const char* source) {
    static const char kWord[] = "(refine";
    for (const char* p = source; *p; ++p) {
        size_t i = 0;
        while (kWord[i] && p[i] && (char)tolower((unsigned char)p[i]) == kWord[i]) ++i;
        if (!kWord[i] && (p[i] == ' ' || p[i] == '\t' || p[i] == '\n' || p[i] == '\r')) return 1;
    }
    return 0;
}

static EshkolSourceCheckFn g_vm_refinement_check = NULL;

void eshkol_vm_install_refinement_check(EshkolSourceCheckFn fn) {
    g_vm_refinement_check = fn;
}

/**
 * @brief Run the native engine's refinement check (ADR-0044) over @p source.
 * @return 0 to proceed, nonzero when the VM must refuse this program.
 */
static int vm_reject_refinement_violations(const char* source, const char* source_name) {
    if (!source) return 0;
    if (!g_vm_refinement_check) {
        if (!vm_source_carries_refinement(source)) return 0;
        vm_compile_error("this build cannot verify refinement types",
                         "no refinement checker is installed; link a driver that "
                         "calls eshkol_vm_install_refinement_check(), or remove the "
                         "refinement type annotations");
        return 1;
    }
    int errors = g_vm_refinement_check(source, source_name);
    if (errors > 0) {
        vm_compile_error("refusing to compile a program whose refinement types do not hold",
                         "each refinement error above names the obligation and a "
                         "counterexample; run with --unsafe to bypass");
        return 1;
    }
    if (errors < 0) {
        vm_compile_error("refusing to compile a program carrying a refinement type "
                         "that the front end could not analyse",
                         "an unverified refinement must not run");
        return 1;
    }
    return 0;
}

/**
 * @brief The one front-end type gate of the VM: every source-level judgment
 *        the native engine makes before code generation, in the native order.
 *
 * Dependent-type obligations (ADR-0042), linearity, then refinements
 * (ADR-0044). The installed linear checker examines every source unit,
 * including programs whose linear types arise through aliases or expansion.
 * Source execution and bytecode emission use this gate.
 * @return 0 to proceed, nonzero when the VM must refuse this program.
 */
static int vm_reject_type_violations(const char* source, const char* source_name) {
    if (vm_reject_dependent_violations(source, source_name)) return 1;
    if (vm_reject_linear_violations(source, source_name)) return 1;
    if (vm_reject_refinement_violations(source, source_name)) return 1;
    return 0;
}

/* Global ESKB output path — aliased through CompilerContext */
#define g_eskb_output_path g_compiler_ctx.eskb_output
#define g_source_file_path g_compiler_ctx.source_path

/** @brief Compile @p source into @p main_chunk, ready to run. Returns 0 when
 *         it compiled, 1 when it was refused (the chunk is then released). */
static int compile_program_unit(const char* source, FuncChunk* main_chunk) {
    /* The one documented input-size cap, shared by both readers and every
     * entry point.  Over it is an ordinary refusal; nesting depth itself has
     * no limit (see parse_datum_iterative in vm_parser.c). */
    if (!vm_reader_source_within_cap(source)) return 1;
    /* Engine parity: the linear (no-cloning) rule is decided before a single
     * instruction is emitted, exactly as the native engine decides it before
     * code generation. A violating program must not run on ANY engine. */
    vm_clear_compile_failure();
    vm_reset_compilation_unit_modules();
    vm_hott_begin_unit();
    if (vm_reject_type_violations(source, g_source_file_path)) return 1;

    if (chunk_init_arrays(main_chunk) != 0) return 1;
    vm_seed_entry_module_path(g_source_file_path);

    /* WASM loads the complete bootstrap image. Desktop compiles the same
     * builtin/prelude prefix and then the canonical stdlib closure. */
#ifdef ESHKOL_VM_NO_DISASM
    (void)vm_load_prelude_cache(main_chunk);
#else
    emit_builtin_preamble(main_chunk);
    src_ptr = ESHKOL_VM_PRELUDE_SOURCE;
    while (1) {
        skip_ws();
        if (!*src_ptr) break;
        Node* expr = parse_sexp();
        if (!expr) break;
        int locals_before = main_chunk->n_locals;
        compile_expr(main_chunk, expr, 0);
        if (main_chunk->n_locals == locals_before)
            chunk_emit(main_chunk, OP_POP, 0);
        free_node(expr);
    }
    vm_compile_standard_library(main_chunk);
#endif

    /* stack_depth synced via n_locals */
    /* Everything registered so far belongs to the builtin preamble and the
     * Scheme prelude; user definitions start here (R7RS 5.3.1 redefinition
     * may only reassign a location the user program itself created). */
    vm_set_user_locals_base(main_chunk->n_locals);
    /* STORE/CONTROL boundary: every top-level binding slot established so
     * far is the store, which a continuation re-entry must not roll back.
     * See OP_GLOBAL_MARK in vm_core.c and vm_exec_global_mark(). */
    chunk_emit(main_chunk, OP_GLOBAL_MARK, main_chunk->n_locals);
    src_ptr = source;

    /* TWO-PASS COMPILATION:
     * Pass 1: Parse ALL top-level expressions into an AST array.
     * Pass 2: Scan for defines that need heap boxing (captured + mutated).
     * Pass 3: Compile with boxing information. */

    /* Pass 1: Parse */
    int top_expr_cap = 256;
    Node** top_exprs = (Node**)calloc((size_t)top_expr_cap, sizeof(Node*));
    if (!top_exprs) {
        chunk_free_arrays(main_chunk);
        return 1;
    }
    int n_top_exprs = 0;
    while (1) {
        skip_ws();
        if (!*src_ptr) break;
        Node* expr = parse_sexp();
        if (!expr) break;
        if (n_top_exprs >= top_expr_cap) {
            int new_cap = top_expr_cap * 2;
            Node** grown = (Node**)realloc(top_exprs, (size_t)new_cap * sizeof(Node*));
            if (!grown) {
                free_node(expr);
                for (int i = 0; i < n_top_exprs; i++) free_node(top_exprs[i]);
                free(top_exprs);
                chunk_free_arrays(main_chunk);
                return 1;
            }
            top_exprs = grown;
            top_expr_cap = new_cap;
        }
        top_exprs[n_top_exprs++] = expr;
    }

    /* Pass 1b: R7RS §5.3.1 — which top-level names does the program define
     * more than once?  Must be known before Pass 3 compiles any body, because
     * a redefinition assigns to the name's existing location instead of
     * binding a new one, and the grouping below has to leave those defines
     * ungrouped so no slot is pre-registered for them. */
    vm_register_redefined_from_forms(top_exprs, n_top_exprs);

    /* Pass 1c: R7RS-small 5.6.1 — which libraries does this unit define, and
     * where?  Known before any import is compiled so an import written above
     * its `define-library` is refused rather than silently satisfied by the
     * body that gets spliced in below it. */
    vm_plan_unit_libraries(top_exprs, n_top_exprs);

    /* Pass 1d: every top-level macro of the unit is visible to the whole
     * unit (forward references), as on the native engine. */
    vm_preregister_unit_syntax(main_chunk, top_exprs, n_top_exprs);

    /* Pass 2: Scan for top-level defines that need boxing. A handler closure
     * created by guard is an implicit closure even though it is not spelled
     * as a lambda, so a set! in a guard clause must share the enclosing
     * top-level location as well (SW-85b). Box every user top-level location
     * mutated anywhere in the unit; this is conservative but preserves the
     * same location for ordinary closures, handlers, and continuations. */
    const char** boxed_names = (const char**)malloc(
        (size_t)(n_top_exprs > 0 ? n_top_exprs : 1) * sizeof(*boxed_names));
    if (!boxed_names) {
        for (int i = 0; i < n_top_exprs; i++) free_node(top_exprs[i]);
        free(top_exprs);
        chunk_free_arrays(main_chunk);
        return 1;
    }
    int n_boxed = 0;
    int program_has_set = 0;
    for (int i = 0; i < n_top_exprs; ++i)
        if (node_contains_set(top_exprs[i])) { program_has_set = 1; break; }
    if (program_has_set) for (int i = 0; i < n_top_exprs; i++) {
        Node* expr = top_exprs[i];
        /* Check if this is a simple define: (define name value) */
        if (expr->type == N_LIST && expr->n_children >= 3
            && expr->children[0]->type == N_SYMBOL
            && eshkol_syntax_base_is(expr->children[0]->symbol, "define")
            && expr->children[1]->type == N_SYMBOL) {
            const char* name = expr->children[1]->symbol;
            /* Scan ALL subsequent expressions for set! + capture */
            int has_set = 0;
            for (int j = 0; j < n_top_exprs; j++) {
                if (scan_for_set(top_exprs[j], name)) has_set = 1;
            }
            if (has_set) {
                boxed_names[n_boxed++] = name;  /* lives as long as top_exprs */
            }
        }
    }
    /* The name-pool sweep must see this table while it is in use. */
    vm_set_boxed_toplevel_names(boxed_names, n_boxed);

    /* Allocate repatch arrays for group compilation */
    g_repatch_func_slots = (int*)calloc(256, sizeof(int));
    g_repatch_uv_indices = (int*)calloc(256, sizeof(int));
    g_repatch_enc_slots = (int*)calloc(256, sizeof(int));
    g_n_repatch = 0;

    /* Reserve every top-level procedure location before compiling any user
     * expression. This preserves source-order side effects while allowing a
     * procedure body to capture a later mutually-recursive definition even
     * when a non-definition form appears between the two definitions. */
    vm_predeclare_function_slots(main_chunk, top_exprs, n_top_exprs);
    /* The reserved procedure locations are bindings: commit them before the
     * first form runs, so a continuation captured in that form holds control
     * state only. */
    chunk_emit(main_chunk, OP_GLOBAL_MARK, main_chunk->n_locals);

    /* Helper: is this a function-define? (define (name ...) body) */
    #define IS_FUNC_DEFINE(e) ((e)->type == N_LIST && (e)->n_children >= 3 \
        && (e)->children[0]->type == N_SYMBOL \
        && eshkol_syntax_base_is((e)->children[0]->symbol, "define") \
        && (e)->children[1]->type == N_LIST \
        && (e)->children[1]->n_children >= 1 \
        && (e)->children[1]->children[0]->type == N_SYMBOL)

    /* R7RS §5.3.1: a name defined more than once at top level must NOT join a
     * mutual-recursion group. The group path pre-registers a NIL local for
     * every member before compiling any of them, which is indistinguishable
     * from "this name already has a location" and would make the group's own
     * first definition look like a redefinition of itself. Leaving those
     * defines ungrouped sends each through the single-form path, where the
     * first binds the location and the rest assign to it. */
    /* Procedure locations are now predeclared for the complete unit above;
     * the old consecutive-group emitter is intentionally bypassed. Keeping
     * the source loop below in original order is required for top-level
     * effects between definitions. */
    #define IS_GROUPABLE_FUNC_DEFINE(e) 0

    /* Pass 3: Compile with boxing + letrec-style groups for mutual recursion */
    int expr_i = 0;
    while (expr_i < n_top_exprs) {
        /* Detect groups of consecutive function defines (size >= 2) */
        int group_start = expr_i;
        while (expr_i < n_top_exprs && IS_GROUPABLE_FUNC_DEFINE(top_exprs[expr_i])) expr_i++;
        int group_size = expr_i - group_start;

        if (group_size >= 2) {
            /* ═══ Letrec-style group compilation ═══ */
            int group_base = main_chunk->n_locals;

            /* Step 1: Push NIL placeholders, register all names */
            for (int gi = 0; gi < group_size; gi++) {
                char* fname = top_exprs[group_start + gi]->children[1]->children[0]->symbol;
                chunk_emit(main_chunk, OP_NIL, 0);
                add_local(main_chunk, fname);
            }

            /* Step 2: Compile each define body, SET_LOCAL to overwrite NIL */
            /* We re-use compile_expr which dispatches to compile_form_define.
             * BUT compile_form_define will add_local AGAIN (creating a duplicate slot).
             * We need it to find the pre-registered slot instead.
             * Solution: temporarily set n_locals back, let compile_form_define
             * add_local at the right position, then fix up. */
            /* Actually simpler: just call compile_expr for each define.
             * compile_form_define will add_local (creating slot group_base+group_size+gi).
             * The closure lands at that slot. Then we copy it to the pre-registered slot
             * and pop the extra. */
            /* Slots for every group member are pre-registered above, so the
             * R7RS 5.3.1 redefinition rule must stay out of this window (see
             * IS_GROUPABLE_FUNC_DEFINE and vm_redefinition_target_slot). */
            g_vm_predeclared_group_depth++;
            for (int gi = 0; gi < group_size; gi++) {
                compile_expr(main_chunk, top_exprs[group_start + gi], 0);
                /* compile_form_define pushed closure and added a new local.
                 * Copy the closure to the pre-registered slot, then pop the extra. */
                int target_slot = group_base + gi;
                chunk_emit(main_chunk, OP_SET_LOCAL, target_slot);
                /* SET_LOCAL popped TOS. n_locals grew by 1 from compile_form_define.
                 * The extra local is at the end — remove it. */
                /* We can't easily un-add a local, so just leave it. The pre-registered
                 * slot has the correct value. The extra slot is dead but harmless. */
            }
            g_vm_predeclared_group_depth--;

            /* Remove duplicate locals created by compile_form_define.
             * Reset n_locals to group_base + group_size so resolve_local
             * finds the pre-registered slots, not the duplicates. */
            main_chunk->n_locals = group_base + group_size;

            /* Step 3: Re-patch upvalues using saved mappings from compile_form_define.
             * func_slot values point to duplicate slots (group_base+group_size+gi).
             * Map them back to pre-registered slots (subtract group_size). */
            for (int ri = 0; ri < g_n_repatch; ri++) {
                /* Map duplicate slots back to pre-registered slots */
                int real_func_slot = g_repatch_func_slots[ri];
                int real_enc_slot = g_repatch_enc_slots[ri];
                if (real_func_slot >= group_base + group_size)
                    real_func_slot -= group_size;
                if (real_enc_slot >= group_base + group_size)
                    real_enc_slot -= group_size;
                chunk_emit(main_chunk, OP_GET_LOCAL, real_func_slot);
                chunk_emit(main_chunk, OP_DUP, 0);
                chunk_emit(main_chunk, OP_CONST, chunk_add_const(main_chunk, INT_VAL(g_repatch_uv_indices[ri])));
                chunk_emit(main_chunk, OP_CONST, chunk_add_const(main_chunk, INT_VAL(real_enc_slot)));
                chunk_emit(main_chunk, OP_NATIVE_CALL, 151);
                chunk_emit(main_chunk, OP_POP, 0);
                chunk_emit(main_chunk, OP_POP, 0);
            }
            g_n_repatch = 0;
        } else if (group_size == 1) {
            /* Single define — use existing compile logic */
            Node* expr = top_exprs[group_start];
            int do_box = 0;
            if (expr->children[1]->type == N_SYMBOL) {
                const char* name = expr->children[1]->symbol;
                for (int b = 0; b < n_boxed; b++)
                    if (strcmp(boxed_names[b], name) == 0) { do_box = 1; break; }
            }
            if (do_box) {
                vm_compile_boxed_variable_define(main_chunk, expr);
            } else {
                compile_expr(main_chunk, expr, 0);
            }
        }
        chunk_emit(main_chunk, OP_GLOBAL_MARK, main_chunk->n_locals);

        /* Compile non-define expressions until next define group */
        while (expr_i < n_top_exprs && !IS_GROUPABLE_FUNC_DEFINE(top_exprs[expr_i])) {
            Node* expr = top_exprs[expr_i];
            /* Check for simple value define with boxing */
            int do_box = 0;
            if (expr->type == N_LIST && expr->n_children >= 3
                && expr->children[0]->type == N_SYMBOL
                && eshkol_syntax_base_is(expr->children[0]->symbol, "define")
                && expr->children[1]->type == N_SYMBOL) {
                const char* name = expr->children[1]->symbol;
                for (int b = 0; b < n_boxed; b++)
                    if (strcmp(boxed_names[b], name) == 0) { do_box = 1; break; }
            }
            int locals_before = main_chunk->n_locals;
            if (do_box) {
                vm_compile_boxed_variable_define(main_chunk, expr);
            } else {
                compile_expr(main_chunk, expr, 0);
                if (main_chunk->n_locals == locals_before) {
                    /* BATCH semantics: discard every top-level expression's
                     * value, exactly like `eshkol-run -r` and the natively
                     * built VM.  Auto-printing the LAST expression is REPL
                     * behaviour and belongs to repl_session_eval(auto_print=1);
                     * it must NOT be gated on ESHKOL_VM_NO_DISASM, which is a
                     * display-VERBOSITY macro.  That coupling made the same
                     * program print differently depending on how the binary was
                     * built: the WASM batch runner (vm_wasm_repl.c defines the
                     * macro) emitted a trailing final value where native -r
                     * emits nothing — e.g. a closing (ad-tape-release t) leaked
                     * "()".  Caught by scripts/run_wasm_differential.sh on
                     * tests/vm_parity/corpus/33_ad_pow_lowlevel.esk. */
                    chunk_emit(main_chunk, OP_POP, 0);
                }
            }
            chunk_emit(main_chunk, OP_GLOBAL_MARK, main_chunk->n_locals);
            expr_i++;
        }
    }
    #undef IS_GROUPABLE_FUNC_DEFINE
    #undef IS_FUNC_DEFINE

    /* Free repatch arrays */
    free(g_repatch_func_slots); free(g_repatch_uv_indices); free(g_repatch_enc_slots);
    g_repatch_func_slots = g_repatch_uv_indices = g_repatch_enc_slots = NULL;
    g_n_repatch = 0;

    /* Free ASTs */
    vm_set_boxed_toplevel_names(NULL, 0);
    free((void*)boxed_names);
    for (int i = 0; i < n_top_exprs; i++)
        free_node(top_exprs[i]);
    free(top_exprs);
    chunk_emit(main_chunk, OP_HALT, 0);

    /* A fatal compile-time defect must not produce a running program. The VM's
     * ordinary diagnostics are warnings, so without this the compiler could
     * report a defect and still answer — the exact silent-defect shape the
     * native lanes were fixed out of. */
    if (vm_compile_failed()) {
        fprintf(stderr, "ERROR: refusing to run a program that failed to compile\n");
        chunk_free_arrays(main_chunk);
        return 1;
    }

    /* Print bytecode summary + disassemble (skip in WASM / quiet mode) */
#ifdef ESHKOL_VM_NO_DISASM
    goto skip_disasm;
#else
    if (getenv("ESHKOL_VM_NO_DISASM")) goto skip_disasm;
#endif
    printf("  [compiled: %d instructions, %d constants, %d locals]\n",
           main_chunk->code_len, main_chunk->n_constants, main_chunk->n_locals);
    static const char* opn[] = {
        "NOP","CONST","NIL","TRUE","FALSE","POP","DUP",
        "ADD","SUB","MUL","DIV","MOD","NEG","ABS",
        "EQ","LT","GT","LE","GE","NOT",
        "GETL","SETL","GETUP","SETUP",
        "CLOS","CALL","TCALL","RET",
        "JUMP","JIF","LOOP",
        "CONS","CAR","CDR","NULLP",
        "PRINT","HALT","NATV","CLOSUP",
        "VECNW","VECRF","VECST","VECLN",
        "STRRF","STRLN",
        "PAIRP","NUMP","STRP","BOOLP","PROCP","VECP",
        "SETCR","SETCD","POPN","OCLOS","CCALL","IVCC",
        "GUARD","UNGRD","GETXN","PKRST","WNDPS","WNDPP","VOID","LCOV","LCAL",
        "GMARK","CLOSL","CLOSC","RAISE_SECONDARY","TCALL_POPN","LFORM","LREAD"
    };
    const size_t opn_count = sizeof(opn) / sizeof(opn[0]);
    for (int i = 0; i < main_chunk->code_len; i++) {
        Instr ins = main_chunk->code[i];
        const char* op_name = ((unsigned)ins.op < opn_count) ? opn[ins.op] : "???";
        printf("    [%3d] %-6s %d", i, op_name, ins.operand);
        if (ins.op == OP_CONST && ins.operand < main_chunk->n_constants) {
            Value v = main_chunk->constants[ins.operand];
            if (v.type == VAL_INT) printf("  ; %lld", (long long)v.as.i);
        }
        if (ins.op == OP_CLOSURE) printf("  ; func@%lld, %d upvals",
            (long long)main_chunk->constants[ins.operand & 0xFFFF].as.i,
            (ins.operand >> 16) & 0xFF);
        if (ins.op == OP_CLOSURE_LONG && i + 1 < main_chunk->code_len &&
            main_chunk->code[i + 1].op == OP_CLOSURE_COUNT)
            printf("  ; func@%lld, %d upvals",
                   (long long)main_chunk->constants[ins.operand].as.i,
                   main_chunk->code[i + 1].operand);
        printf("\n");
    }

    /* Dump bytecode for weight matrix integration (if requested) */
    if (getenv("ESHKOL_DUMP_BC")) {
        const char* path = getenv("ESHKOL_DUMP_BC");
        FILE* bf = fopen(path, "wb");
        if (bf) {
            uint32_t magic = 0x45534B42; /* "ESKB" */
            uint32_t n_instr = main_chunk->code_len;
            uint32_t n_const = main_chunk->n_constants;
            fwrite(&magic, 4, 1, bf);
            fwrite(&n_instr, 4, 1, bf);
            fwrite(&n_const, 4, 1, bf);
            /* Write instructions as (op:u8, operand:i32) pairs */
            for (int i = 0; i < (int)n_instr; i++) {
                uint8_t op = main_chunk->code[i].op;
                int32_t operand = main_chunk->code[i].operand;
                fwrite(&op, 1, 1, bf);
                fwrite(&operand, 4, 1, bf);
            }
            /* Write constants as (type:u8, value:f64) pairs */
            for (int i = 0; i < (int)n_const; i++) {
                uint8_t type = main_chunk->constants[i].type;
                double val = 0;
                if (type == VAL_INT) val = (double)main_chunk->constants[i].as.i;
                else if (type == VAL_FLOAT) val = main_chunk->constants[i].as.f;
                else if (type == VAL_BOOL) val = (double)main_chunk->constants[i].as.b;
                fwrite(&type, 1, 1, bf);
                fwrite(&val, 8, 1, bf);
            }
            fclose(bf);
            printf("  [dumped bytecode: %d instructions, %d constants → %s]\n",
                   (int)n_instr, (int)n_const, path);
        }
    }

    /* Emit ESKB binary format (if --emit-eskb was requested via global) */
    if (g_eskb_output_path) {
        /* Convert FuncChunk constants and code to ESKB format */
        EskbInstr* eskb_code = (EskbInstr*)calloc(main_chunk->code_len, sizeof(EskbInstr));
        EskbConst* eskb_consts = (EskbConst*)calloc(main_chunk->n_constants > 0 ? main_chunk->n_constants : 1, sizeof(EskbConst));
        if (eskb_code && eskb_consts) {
            for (int i = 0; i < main_chunk->code_len; i++) {
                eskb_code[i].op = main_chunk->code[i].op;
                eskb_code[i].operand = main_chunk->code[i].operand;
            }
            for (int i = 0; i < main_chunk->n_constants; i++) {
                Value v = main_chunk->constants[i];
                switch (v.type) {
                case VAL_NIL:
                    eskb_consts[i].type = ESKB_CONST_NIL;
                    break;
                case VAL_INT:
                    eskb_consts[i].type = ESKB_CONST_INT64;
                    eskb_consts[i].as.i = v.as.i;
                    break;
                case VAL_FLOAT:
                    eskb_consts[i].type = ESKB_CONST_F64;
                    eskb_consts[i].as.f = v.as.f;
                    break;
                case VAL_BOOL:
                    eskb_consts[i].type = ESKB_CONST_BOOL;
                    eskb_consts[i].as.b = v.as.b;
                    break;
                default:
                    /* Closures, pairs, etc. — store as int64 */
                    eskb_consts[i].type = ESKB_CONST_INT64;
                    eskb_consts[i].as.i = v.as.i;
                    break;
                }
            }
            eskb_write_file(g_eskb_output_path, eskb_code, main_chunk->code_len,
                            eskb_consts, main_chunk->n_constants, g_source_file_path);
        }
        free(eskb_code);
        free(eskb_consts);
    }

    skip_disasm:
    return 0;
}

/** @brief Compile @p source and execute it. Returns 0 on a clean run, 1 if
 *         the program was refused or the VM stopped on a fatal runtime error
 *         — propagated to main()'s exit status so a fatal VM error can never
 *         look like success. Compilation is one compiler section (see
 *         vm_compile_section_enter); the run is not, so an `eval` the program
 *         performs is a section of its own. */
static int compile_and_run(const char* source) {
    FuncChunk main_chunk;
    vm_compile_section_enter();
    const int refused = compile_program_unit(source, &main_chunk);
    /* The section ends HERE, before the peephole pass, the ESKB write and the
     * run. Everything downstream reads the chunk, whose local names are
     * strdup'd copies (add_local) and whose constants are packed into
     * bytecode -- it holds no interned name, so a sweep at this point cannot
     * pull anything out from under it. A vm_name_keep() added below this line
     * would be a use-after-free: intern inside compile_program_unit, or open
     * a section of your own around the new code. */
    vm_compile_section_leave(1);
    if (refused) return 1;
    /* Run peephole optimization before execution */
    peephole_optimize(&main_chunk);

    /* Execute using full VM */
    int status = run_compiled_chunk(&main_chunk);
    chunk_free_arrays(&main_chunk);
    return status;
}

/*******************************************************************************
 * Unified main() — handles .esk source, .eskb bytecode, and built-in tests
 ******************************************************************************/

typedef struct VmEskbEmitOptions {
    int include_desktop_prelude;
    int reject_desktop_native_calls;
} VmEskbEmitOptions;

/* Compile source into a FuncChunk without executing it.
 * Used by ESKB emitters to produce bytecode for export. */
static void compile_source_to_chunk_with_options(const char* source,
                                                 FuncChunk* chunk,
                                                 const VmEskbEmitOptions* options) {
    g_vm_n_private_imports = 0;
    int include_desktop_prelude = 1;
    if (options) include_desktop_prelude = options->include_desktop_prelude ? 1 : 0;
    vm_reset_compilation_unit_modules();
    vm_seed_entry_module_path(g_source_file_path);

    if (include_desktop_prelude) {
#ifdef ESHKOL_VM_NO_DISASM
        (void)vm_load_prelude_cache(chunk);
#else
        emit_builtin_preamble(chunk);

        /* Scheme prelude: this emitter is a fourth consumer of the VM
         * prelude, not a fourth definition.  Keeping a private copy here
         * previously let ESKB drift behind source execution and the cached
         * REPL path (notably missing variadic read/write and multi-list map),
         * producing bytecode that called NIL-valued globals. */
        const char* prelude = ESHKOL_VM_PRELUDE_SOURCE;
        src_ptr = prelude;
        while (1) {
            skip_ws(); if (!*src_ptr) break;
            Node* expr = parse_sexp(); if (!expr) break;
            int lb = chunk->n_locals;
            compile_expr(chunk, expr, 0);
            if (chunk->n_locals == lb) chunk_emit(chunk, OP_POP, 0);
            free_node(expr);
        }
        vm_compile_standard_library(chunk);
#endif
    }

    /* Compile user source.
     *
     * R7RS 5.3.1: this emitter compiles form-by-form, so the redefined
     * top-level names have to be pre-scanned from the source before the first
     * body is compiled — otherwise the ESKB bytecode would keep the stale
     * binding that source execution no longer has, and the VM parity gate
     * would see vm-eskb diverge from vm-src. */
    if (!vm_reader_source_within_cap(source)) return;
    vm_prescan_redefined_toplevel_names(source);
    /* Same reason, for R7RS-small 5.6.1: the libraries this unit defines have
     * to be known before the first import is compiled, or an import above its
     * `define-library` would be emitted as if it had resolved. */
    vm_clear_compile_failure();
    vm_prescan_unit_libraries(source);
    /* Every top-level macro of the unit is visible to the whole unit. */
    vm_prescan_unit_syntax(chunk, source);
    vm_set_user_locals_base(chunk->n_locals);
    vm_prescan_forward_function_slots(chunk, source);
    /* Commit the prelude's bindings and the reserved procedure locations
     * before the first form runs, so a continuation captured in that form
     * holds control state only. */
    chunk_emit(chunk, OP_GLOBAL_MARK, chunk->n_locals);

    int n_boxed = 0;
    const char** boxed_names = vm_prescan_boxed_toplevel_names(source, &n_boxed);

    src_ptr = source;
    while (1) {
        skip_ws(); if (!*src_ptr) break;
        Node* expr = parse_sexp(); if (!expr) break;
        int lb = chunk->n_locals;
        int do_box = 0;
        if (expr->type == N_LIST && expr->n_children >= 3 &&
            expr->children[0]->type == N_SYMBOL &&
            eshkol_syntax_base_is(expr->children[0]->symbol, "define") &&
            expr->children[1]->type == N_SYMBOL) {
            for (int b = 0; b < n_boxed; ++b) {
                if (strcmp(boxed_names[b], expr->children[1]->symbol) == 0) {
                    do_box = 1;
                    break;
                }
            }
        }
        if (do_box) vm_compile_boxed_variable_define(chunk, expr);
        else compile_expr(chunk, expr, 0);
        // SET_LOCAL in a boxed definition already consumes its value.
        if (!do_box && chunk->n_locals == lb) chunk_emit(chunk, OP_POP, 0);
        chunk_emit(chunk, OP_GLOBAL_MARK, chunk->n_locals);
        free_node(expr);
    }
    vm_set_boxed_toplevel_names(NULL, 0);
    free((void*)boxed_names);
    vm_clear_redefined_toplevel_names();
    chunk_emit(chunk, OP_HALT, 0);
}

static int validate_eskb_emit_policy(const FuncChunk* chunk,
                                     const VmEskbEmitOptions* options) {
    if (!chunk || !options) return -1;
    if (!options->reject_desktop_native_calls) return 0;
    for (int pc = 0; pc < chunk->code_len; pc++) {
        const Instr ins = chunk->code[pc];
        if (ins.op == OP_NATIVE_CALL &&
            (ins.operand < ESHKOL_VM_HOST_NATIVE_BASE ||
             ESHKOL_VM_IS_PACKED_LITERAL_FID(ins.operand))) {
            fprintf(stderr,
                    "ERROR: embedded-vm ESKB emission rejected desktop native call %d at pc %d\n",
                    ins.operand, pc);
            return -1;
        }
    }
    return 0;
}

static int emit_eskb_from_chunk(const FuncChunk* main_chunk,
                                const char* output_path,
                                const VmEskbEmitOptions* options) {
    if (!main_chunk || !output_path || !options) return -1;
    if (validate_eskb_emit_policy(main_chunk, options) != 0) return -1;

    EskbInstr* instrs = (EskbInstr*)calloc(main_chunk->code_len, sizeof(EskbInstr));
    EskbConst* consts = (EskbConst*)calloc(main_chunk->n_constants > 0 ? main_chunk->n_constants : 1, sizeof(EskbConst));
    if (!instrs || !consts) { free(instrs); free(consts); return -1; }

    for (int i = 0; i < main_chunk->code_len; i++) {
        instrs[i].op = main_chunk->code[i].op;
        instrs[i].operand = main_chunk->code[i].operand;
    }
    for (int i = 0; i < main_chunk->n_constants; i++) {
        Value v = main_chunk->constants[i];
        if (v.type == VAL_INT) { consts[i].type = ESKB_CONST_INT64; consts[i].as.i = v.as.i; }
        else if (v.type == VAL_FLOAT) { consts[i].type = ESKB_CONST_F64; consts[i].as.f = v.as.f; }
        else if (v.type == VAL_BOOL) { consts[i].type = ESKB_CONST_BOOL; consts[i].as.b = v.as.b; }
        else { consts[i].type = ESKB_CONST_NIL; }
    }

    int n_functions = 1 + main_chunk->n_entries;
    EskbFunctionDef* functions =
        (EskbFunctionDef*)calloc((size_t)n_functions, sizeof(EskbFunctionDef));
    if (!functions) {
        free(instrs);
        free(consts);
        return -1;
    }

    functions[0].name = "main";
    functions[0].n_params = 0;
    functions[0].n_locals = (uint32_t)main_chunk->n_locals;
    functions[0].n_upvalues = 0;
    functions[0].code = instrs;
    functions[0].code_len = main_chunk->code_len;
    functions[0].code_base = 0;

    for (int i = 0; i < main_chunk->n_entries; i++) {
        const ChunkEntry* entry = &main_chunk->entries[i];
        if (entry->code_offset < 0 || entry->code_len <= 0 ||
            entry->code_offset + entry->code_len > main_chunk->code_len ||
            (entry->n_params != VM_FUNC_ARITY_VARIADIC &&
             (entry->n_params < 0 || entry->n_params > VM_FUNC_ARITY_MAX)) ||
            entry->n_upvalues < 0) {
            free(functions);
            free(instrs);
            free(consts);
            return -1;
        }
        functions[i + 1].name = entry->name;
        functions[i + 1].n_params = entry->n_params;
        functions[i + 1].n_locals = (uint32_t)entry->n_locals;
        functions[i + 1].n_upvalues = (uint32_t)entry->n_upvalues;
        functions[i + 1].code = instrs + entry->code_offset;
        functions[i + 1].code_len = entry->code_len;
        functions[i + 1].code_base = entry->code_offset;
    }

    const char** env_names = NULL;
    uint8_t* env_flags = NULL;
    if (main_chunk->n_locals > 0) {
        env_names = (const char**)calloc((size_t)main_chunk->n_locals, sizeof(*env_names));
        env_flags = (uint8_t*)calloc((size_t)main_chunk->n_locals, sizeof(*env_flags));
        if (!env_names || !env_flags) {
            free(env_names); free(env_flags);
            free(functions); free(instrs); free(consts);
            return -1;
        }
        for (int i = 0; i < main_chunk->n_locals; i++) {
            env_names[i] = main_chunk->locals[i].name;
            env_flags[i] = (main_chunk->locals[i].boxed ? ESKB_ENV_BOXED : 0) |
                           (main_chunk->locals[i].compiler_temporary ? ESKB_ENV_TEMPORARY : 0);
        }
    }

    int result = eskb_write_file_with_functions_and_env(
        output_path, consts, main_chunk->n_constants, functions, n_functions,
        NULL, env_names, env_flags, main_chunk->n_locals);
    free(env_names);
    free(env_flags);
    free(functions);
    free(instrs);
    free(consts);
    return result;
}

static int emit_eskb_with_options(const char* source,
                                  const char* output_path,
                                  const VmEskbEmitOptions* options,
                                  const char* source_path) {
    if (!source || !output_path || !options) return -1;
    /* Engine parity, emit side: bytecode for a program that clones a qubit is
     * an artifact for a program the type system rejected — the same thing the
     * native engine refuses to write. Decided before compilation so nothing
     * downstream can trust the file's existence. */
    vm_clear_compile_failure();
    vm_hott_begin_unit();
    const char* saved_source_path = g_compiler_ctx.source_path;
    g_compiler_ctx.source_path = source_path;
    if (vm_reject_type_violations(source, source_path ? source_path : output_path)) {
        g_compiler_ctx.source_path = saved_source_path;
        return -1;
    }

    FuncChunk main_chunk; chunk_init_arrays(&main_chunk);
    vm_compile_section_enter();
    compile_source_to_chunk_with_options(source, &main_chunk, options);
    /* Same rule as compile_and_run(): the ESKB emission below the leave reads
     * only the chunk's own storage and must not intern a name. */
    vm_compile_section_leave(1);
    /* Never write bytecode for a program that failed to compile: an emitted
     * .eskb is indistinguishable from a good one once it leaves this process. */
    if (vm_compile_failed()) {
        fprintf(stderr, "ERROR: refusing to emit bytecode for a program that "
                        "failed to compile\n");
        chunk_free_arrays(&main_chunk);
        g_compiler_ctx.source_path = saved_source_path;
        return -1;
    }
    int result = emit_eskb_from_chunk(&main_chunk, output_path, options);
    chunk_free_arrays(&main_chunk);
    g_compiler_ctx.source_path = saved_source_path;
    return result;
}

/* Public API: compile Eshkol source to desktop-compatible ESKB bytecode file.
 * Called from eshkol-run via extern "C" linkage. */
int eshkol_emit_eskb(const char* source, const char* output_path) {
    VmEskbEmitOptions options = {1, 0};
    return emit_eskb_with_options(source, output_path, &options, NULL);
}

/* Public API: compile source for embedded/product VM admission. This omits
 * the desktop builtin preamble and rejects bytecode that still reaches the
 * desktop native table. */
int eshkol_emit_eskb_embedded(const char* source, const char* output_path) {
    VmEskbEmitOptions options = {0, 1};
    return emit_eskb_with_options(source, output_path, &options, NULL);
}

int eshkol_emit_eskb_with_source_path(const char* source,
                                      const char* output_path,
                                      const char* source_path) {
    VmEskbEmitOptions options = {1, 0};
    return emit_eskb_with_options(source, output_path, &options, source_path);
}

int eshkol_emit_eskb_embedded_with_source_path(const char* source,
                                               const char* output_path,
                                               const char* source_path) {
    VmEskbEmitOptions options = {0, 1};
    return emit_eskb_with_options(source, output_path, &options, source_path);
}

/*******************************************************************************
 * Persistent REPL API — compile incrementally into an existing VM
 ******************************************************************************/

typedef struct {
    VM* vm;
    FuncChunk chunk;
    int initialized;
    int user_locals_base;
} ReplSession;

/* Create a REPL session: compile prelude, create VM, run prelude */
static ReplSession* repl_session_create_in_section(void);
static ReplSession* repl_session_create(void) {
    vm_compile_section_enter();
    ReplSession* rs = repl_session_create_in_section();
    vm_compile_section_leave(1);
    return rs;
}

static ReplSession* repl_session_create_in_section(void) {
    ReplSession* rs = (ReplSession*)calloc(1, sizeof(ReplSession));
    if (!rs) return NULL;

    vm_clear_compile_failure();
    vm_reset_compilation_unit_modules();
    chunk_init_arrays(&rs->chunk);

    /* Try loading prelude from cache first (skips ~50ms recompilation) */
    int cache_loaded = vm_load_prelude_cache(&rs->chunk);

    if (!cache_loaded) {
        /* No cache — compile builtins + prelude from source. The prelude source
         * lives in vm_prelude_source.h so this site, the batch compile_and_run()
         * site above, and the bytecode-cache generator all share the same
         * canonical definition. */
        emit_builtin_preamble(&rs->chunk);
        src_ptr = ESHKOL_VM_PRELUDE_SOURCE;
        while (1) {
            skip_ws(); if (!*src_ptr) break;
            Node* expr = parse_sexp(); if (!expr) break;
            int lb = rs->chunk.n_locals;
            compile_expr(&rs->chunk, expr, 0);
            if (rs->chunk.n_locals == lb)
                chunk_emit(&rs->chunk, OP_POP, 0);
            free_node(expr);
        }
#ifndef ESHKOL_VM_NO_DISASM
        vm_compile_standard_library(&rs->chunk);
#endif
    }

    /* Keep committed top-level slots visible across REPL inputs. */
    chunk_emit(&rs->chunk, OP_GLOBAL_MARK, rs->chunk.n_locals);
    int halt_pos = rs->chunk.code_len;
    chunk_emit(&rs->chunk, OP_HALT, 0);

    /* Create VM and transfer prelude code */
    rs->vm = vm_create();
    if (!rs->vm) { free(rs); return NULL; }
    rs->vm->eval_chunk = &rs->chunk;
    {
        int ec_slot = resolve_local(&rs->chunk, "__eshkol-effect-context");
        rs->vm->effect_context_slot_plus1 = (ec_slot >= 0) ? (ec_slot + 1) : 0;
    }

    free(rs->vm->code);
    rs->vm->code = (Instr*)calloc(rs->chunk.code_len, sizeof(Instr));
    rs->vm->code_len = rs->chunk.code_len;
    for (int i = 0; i < rs->chunk.code_len; i++)
        rs->vm->code[i] = rs->chunk.code[i];
    if (!vm_ensure_const_cap(rs->vm, rs->chunk.n_constants)) return NULL;
    for (int i = 0; i < rs->chunk.n_constants; i++)
        rs->vm->constants[i] = rs->chunk.constants[i];
    rs->vm->n_constants = rs->chunk.n_constants;

    /* Run prelude to populate stack with closures */
    vm_run(rs->vm);
    rs->vm->halted = 0;
    rs->vm->error = 0;

    /* Remove the HALT — chunk is now the living base for incremental compilation */
    rs->chunk.code_len = halt_pos;
    rs->user_locals_base = rs->chunk.n_locals;
    vm_set_user_locals_base(rs->user_locals_base);

    rs->initialized = 1;
    return rs;
}

/* Evaluate an expression in an existing REPL session.
 * Definitions persist across calls. */
static jmp_buf g_repl_jmp;
static int g_repl_jmp_active = 0;

/** @brief Pop the value the last top-level expression left on the stack and
 *         write it as one REPL transcript line.
 *
 * Display syntax, then a newline: the terminator is what makes the answer a
 * LINE rather than a fragment, and every consumer of a REPL transcript is
 * line-oriented — a terminal, a machine-mode reader, and the browser bundle's
 * Emscripten `print` callback, which is only ever invoked on a complete line.
 *
 * The unspecified value is not an answer, so it produces no line at all (the
 * same rule `display`'s opcode applies to VAL_VOID); the pop happens either
 * way so the stack returns to its pre-eval depth and the next eval's locals
 * land on the slots the chunk assigned them. */
static void repl_session_echo(VM* vm) {
    Value v = vm_pop(vm);
    if (v.type == VAL_VOID) return;
    print_value(vm, v);
    printf("\n");
    fflush(stdout);
    if (vm->n_outputs < 256) vm->outputs[vm->n_outputs++] = v;
}

static int repl_session_eval(ReplSession* rs, const char* source, int auto_print) {
    if (!vm_reader_source_within_cap(source)) { vm_clear_compile_failure(); return -1; }
    if (!rs || !rs->initialized) return -1;
    /* Compiling the input is one compiler section; running it is not. */
    vm_compile_section_enter();
    rs->vm->eval_chunk = &rs->chunk;
    {
        int ec_slot = resolve_local(&rs->chunk, "__eshkol-effect-context");
        rs->vm->effect_context_slot_plus1 = (ec_slot >= 0) ? (ec_slot + 1) : 0;
    }

    vm_clear_compile_failure();
    vm_set_user_locals_base(rs->user_locals_base);

    /* Reset error flags at start of each eval */
    rs->vm->error = 0;
    rs->vm->halted = 0;

    /* Save state for error recovery — if eval fails, roll back */
    int code_start = rs->chunk.code_len;
    int const_start = rs->chunk.n_constants;
    int locals_start = rs->chunk.n_locals;
    int saved_sp = rs->vm->sp;
    int saved_fp = rs->vm->fp;
    int saved_frame_count = rs->vm->frame_count;
    int saved_global_top = rs->vm->global_top;
    int saved_control_shift = rs->vm->control_shift;
    VmModuleStateSnapshot module_state_before;
    vm_module_state_snapshot(&module_state_before);

    /* setjmp boundary — catches fatal errors during compilation/execution */
    g_repl_jmp_active = 1;
    if (setjmp(g_repl_jmp) != 0) {
        /* A fatal compile-time or runtime error longjmped here from inside
         * however many compiler sections were open. End them all before
         * anything else: the section lock is process-wide, so leaving it
         * held would deadlock the next compile on any thread. */
        vm_compile_section_abort();
        /* Error occurred — roll back */
        rs->chunk.code_len = code_start;
        rs->chunk.n_constants = const_start;
        chunk_discard_locals(&rs->chunk, locals_start);
        rs->vm->sp = saved_sp;
        rs->vm->fp = saved_fp;
        rs->vm->frame_count = saved_frame_count;
        rs->vm->global_top = saved_global_top;
        rs->vm->control_shift = saved_control_shift;
        vm_compile_section_enter();
        vm_module_state_restore(&module_state_before);
        vm_compile_section_leave(1);
        rs->vm->halted = 0;
        rs->vm->error = 0;
        g_repl_jmp_active = 0;
        printf("Error during evaluation\n");
        return -1;
    }

    /* Parse and compile user expression INTO the existing chunk */
    src_ptr = source;
    Node* top_exprs[256];
    int n_top = 0;
    while (1) {
        skip_ws(); if (!*src_ptr) break;
        Node* expr = parse_sexp(); if (!expr) break;
        if (n_top < 256) top_exprs[n_top++] = expr;
    }
    if (vm_compile_failed()) {
        for (int i = 0; i < n_top; ++i) free_node(top_exprs[i]);
        vm_module_state_restore(&module_state_before);
        g_repl_jmp_active = 0;
        printf("Error during evaluation\n");
        vm_compile_section_leave(1);
        return -1;
    }
    vm_preregister_unit_syntax(&rs->chunk, top_exprs, n_top);

    /* REPL ECHO IS NOT THE `display` PRIMITIVE.
     *
     * OP_PRINT is the lowering of `(display x)` — vm_compiler.c emits it for
     * that form and nothing else — so it writes the value and NOTHING more:
     * no separator, no newline.  The auto-print of the last expression is a
     * REPL transcript concern (a prompt-and-answer line), and it used to ride
     * on OP_PRINT only because that opcode happened to append "\n" back when
     * it was also the REPL's echo.  Once OP_PRINT was corrected to match the
     * native `display` byte-for-byte, the echo silently lost its line
     * terminator: every REPL answer became an unterminated fragment.
     *
     * On a terminal that is merely ugly.  Through the browser bundle it is a
     * total outage: Emscripten hands stdout to the page's `print` callback
     * one COMPLETE LINE at a time, so an answer with no "\n" is buffered
     * forever and `repl_eval` looks like it produced nothing at all (the site
     * then renders "error: could not parse expression").
     *
     * So the echo is emitted HERE, in C, by the session that owns the
     * transcript: the last expression leaves its value on the VM stack, and
     * repl_session_echo() below prints it with its terminator once the run
     * succeeds.  The opcode keeps exactly one meaning, and the REPL keeps
     * exactly one place that decides what a transcript line looks like. */
    int echo_pending = 0;
    for (int i = 0; i < n_top; i++) {
        int lb = rs->chunk.n_locals;
        compile_expr(&rs->chunk, top_exprs[i], 0);
        if (rs->chunk.n_locals == lb) {
            if (auto_print && i == n_top - 1)
                echo_pending = 1;  /* value stays on the stack for the echo */
            else
                chunk_emit(&rs->chunk, OP_POP, 0);
        } else {
            chunk_emit(&rs->chunk, OP_GLOBAL_MARK, rs->chunk.n_locals);
        }
        free_node(top_exprs[i]);
    }

    /* A module-resolution failure is a compile-time failure too. The REPL
     * compiles one form at a time, so a bad import can follow a visible effect
     * or a new definition. Discard the entire eval before installing or
     * running its bytecode, matching batch compilation's refusal semantics. */
    if (vm_compile_failed()) {
        rs->chunk.code_len = code_start;
        rs->chunk.n_constants = const_start;
        chunk_discard_locals(&rs->chunk, locals_start);
        rs->vm->sp = saved_sp;
        rs->vm->fp = saved_fp;
        rs->vm->frame_count = saved_frame_count;
        rs->vm->global_top = saved_global_top;
        rs->vm->control_shift = saved_control_shift;
        vm_module_state_restore(&module_state_before);
        vm_clear_compile_failure();
        g_repl_jmp_active = 0;
        printf("Error during evaluation\n");
        vm_compile_section_leave(1);
        return -1;
    }
    chunk_emit(&rs->chunk, OP_HALT, 0);

    /* Update VM code (full rebuild — base + user) */
    free(rs->vm->code);
    rs->vm->code = (Instr*)calloc(rs->chunk.code_len, sizeof(Instr));
    rs->vm->code_len = rs->chunk.code_len;
    for (int i = 0; i < rs->chunk.code_len; i++)
        rs->vm->code[i] = rs->chunk.code[i];

    /* Update VM constants */
    if (!vm_ensure_const_cap(rs->vm, rs->chunk.n_constants)) { g_repl_jmp_active = 0; vm_compile_section_leave(1); return -1; }
    for (int i = const_start; i < rs->chunk.n_constants; i++)
        rs->vm->constants[i] = rs->chunk.constants[i];
    rs->vm->n_constants = rs->chunk.n_constants;

    /* Run from where user code starts */
    rs->vm->pc = code_start;
    rs->vm->halted = 0;
    rs->vm->error = 0;
    vm_compile_section_leave(1);
    vm_run(rs->vm);

    int had_error = rs->vm->error;
    if (!had_error && echo_pending && rs->vm->sp > saved_sp)
        repl_session_echo(rs->vm);

    if (had_error) {
        /* Error occurred — roll back to pre-eval state.
         * Definitions from this eval are discarded. */
        rs->chunk.code_len = code_start;
        rs->chunk.n_constants = const_start;
        /* Free any new local names */
        chunk_discard_locals(&rs->chunk, locals_start);
        /* Restore VM stack state */
        rs->vm->sp = saved_sp;
        rs->vm->fp = saved_fp;
        rs->vm->frame_count = saved_frame_count;
        rs->vm->global_top = saved_global_top;
        rs->vm->control_shift = saved_control_shift;
        vm_compile_section_enter();
        vm_module_state_restore(&module_state_before);
        vm_compile_section_leave(1);
    } else if (echo_pending) {
        /* The last expression left its value on the stack for the echo.
         * A continuation that re-enters an earlier input runs this code
         * again on its way forward, where nothing echoes: the HALT becomes
         * the POP that drops the value there. */
        rs->chunk.code[rs->chunk.code_len - 1] = (Instr){OP_POP, 0};
    } else {
        /* Success — remove just the HALT, keep new definitions */
        rs->chunk.code_len--;
    }

    rs->vm->halted = 0;
    rs->vm->error = 0;
    g_repl_jmp_active = 0;
    return had_error ? -1 : 0;
}

static void repl_session_destroy(ReplSession* rs) {
    if (!rs) return;
    if (rs->vm) vm_free(rs->vm);
    chunk_free_arrays(&rs->chunk);
    free(rs);
}

/*******************************************************************************
 * Public bytecode VM API — exported as eshkol_vm_* symbols.
 *
 * These wrappers give external callers (e.g. qLLM bridge) a stable C ABI for
 * loading an in-memory ESKB chunk, executing it, and tearing the VM down,
 * without exposing the VM/EskbModule struct internals.
 *
 * Returned handle = malloc'd struct holding {VM*, EskbModule}; opaque on the
 * caller side. NULL on failure.
 ******************************************************************************/

typedef struct EshkolVmHandle {
    VM*        vm;
    EskbModule mod;
    FuncChunk* eval_chunk;
    int        mod_owned;  /* 1 if mod is heap-decoded and must be freed */
} EshkolVmHandle;

int eshkol_vm_get_profile_limits(EshkolVmProfileLimits* out) {
    if (!out) return -1;
    out->heap_objects = ESHKOL_VM_HEAP_SIZE;
    out->stack_slots = ESHKOL_VM_STACK_SIZE;
    out->max_frames = ESHKOL_VM_MAX_FRAMES_CEILING;
    /* The constant pool's INITIAL capacity is ESHKOL_VM_MAX_CONSTS; it grows on
     * demand, so the figure a profile must advertise as its limit is the
     * ceiling the growth stops at. */
    out->max_constants = ESHKOL_VM_MAX_CONSTS_CEILING;
    out->max_instructions = ESHKOL_VM_MAX_CODE;
    return 0;
}

int eshkol_vm_default_load_options(EshkolVmLoadOptions* out) {
    if (!out) return -1;
    out->native_policy = ESHKOL_VM_NATIVE_POLICY_DESKTOP;
    out->reject_string_constants = 0;
    out->reject_desktop_native_calls = 0;
    out->required_functions = NULL;
    out->required_function_count = 0;
    out->required_function_metadata = NULL;
    out->required_function_metadata_count = 0;
    return 0;
}

static int eshkol_vm_normalize_load_options(const EshkolVmLoadOptions* options,
                                            EshkolVmLoadOptions* out) {
    if (eshkol_vm_default_load_options(out) != 0) return -1;
    if (options) {
        *out = *options;
    }
    if (out->native_policy != ESHKOL_VM_NATIVE_POLICY_DESKTOP &&
        out->native_policy != ESHKOL_VM_NATIVE_POLICY_HOST_ONLY) {
        return -1;
    }
    out->reject_string_constants = out->reject_string_constants ? 1 : 0;
    out->reject_desktop_native_calls = out->reject_desktop_native_calls ? 1 : 0;
    if (out->required_function_count < 0) return -1;
    if (out->required_function_count > 0 && !out->required_functions) return -1;
    if (out->required_function_metadata_count < 0) return -1;
    if (out->required_function_metadata_count > 0 &&
        !out->required_function_metadata) {
        return -1;
    }
    return 0;
}

int eshkol_vm_set_native_policy(EshkolVmHandle* h, int policy) {
    if (!h || !h->vm) return -1;
    if (policy != ESHKOL_VM_NATIVE_POLICY_DESKTOP &&
        policy != ESHKOL_VM_NATIVE_POLICY_HOST_ONLY) {
        return -1;
    }
    h->vm->native_policy = policy;
    return 0;
}

int eshkol_vm_get_native_policy(EshkolVmHandle* h) {
    if (!h || !h->vm) return -1;
    return h->vm->native_policy;
}

static int eshkol_vm_validate_stack_operand(int32_t operand) {
    return operand >= 0 && operand < ESHKOL_VM_STACK_SIZE;
}

static int eshkol_vm_validate_vec_create_operand(int32_t operand) {
    /* Reader numeric tensor literals encode their count as -(count + 1).
     * Decode in a wider type so INT32_MIN is rejected without overflowing. */
    int64_t count = operand < 0 ? -(int64_t)operand - 1 : operand;
    return count >= 0 && count < ESHKOL_VM_STACK_SIZE;
}

static int eshkol_vm_validate_module_profile(const EskbModule* mod) {
    if (!mod) return -1;
    /* The pool grows on demand; the ceiling is the profile bound. */
    if (mod->n_constants < 0 || mod->n_constants > ESHKOL_VM_MAX_CONSTS_CEILING) return -1;
    if (mod->code_len <= 0 || mod->code_len > ESHKOL_VM_MAX_CODE) return -1;
    if (mod->n_functions <= 0 || !mod->functions) return -1;
    if (!mod->opcodes || !mod->operands) return -1;

    for (int fi = 0; fi < mod->n_functions; fi++) {
        const EskbFunction* fn = &mod->functions[fi];
        if (!fn->name || !fn->name[0] || fn->code_len <= 0) return -1;
        if (fn->n_locals < 0 || fn->n_locals > ESHKOL_VM_STACK_SIZE) return -1;
        if (fn->n_upvalues < 0 ||
            fn->n_upvalues > ESHKOL_VM_MAX_CLOSURE_UPVALUES) return -1;
        if (fn->code_offset < 0 || fn->code_offset >= mod->code_len) return -1;
        if (fn->code_len > mod->code_len - fn->code_offset) return -1;
        for (int fj = fi + 1; fj < mod->n_functions; fj++) {
            const EskbFunction* other = &mod->functions[fj];
            if (other->name && strcmp(fn->name, other->name) == 0) return -1;
        }
    }
    if (mod->n_env < 0 || mod->n_env > mod->functions[0].n_locals) return -1;

    for (int pc = 0; pc < mod->code_len; pc++) {
        const uint8_t op = mod->opcodes[pc];
        const int32_t operand = mod->operands[pc];
        if (op >= OP_COUNT) return -1;

        switch (op) {
        case OP_CONST:
            if (operand < 0 || operand >= mod->n_constants) return -1;
            break;
        case OP_CLOSURE: {
            if (operand < 0) return -1;
            int const_idx = operand & 0xFFFF;
            int n_upvalues = (operand >> 16) & 0xFF;
            if (const_idx < 0 || const_idx >= mod->n_constants) return -1;
            if (mod->const_types && mod->const_types[const_idx] != ESKB_CONST_INT64) return -1;
            if (mod->const_ints) {
                int32_t func_pc = (int32_t)mod->const_ints[const_idx];
                if (func_pc < 0 || func_pc >= mod->code_len) return -1;
            }
            if (n_upvalues < 0 ||
                n_upvalues > ESHKOL_VM_MAX_CLOSURE_UPVALUES) return -1;
            break;
        }
        case OP_CLOSURE_LONG:
            if (operand < 0 || operand >= mod->n_constants) return -1;
            if (mod->const_types && mod->const_types[operand] != ESKB_CONST_INT64) return -1;
            if (mod->const_ints) {
                int32_t func_pc = (int32_t)mod->const_ints[operand];
                if (func_pc < 0 || func_pc >= mod->code_len) return -1;
            }
            if (pc + 1 >= mod->code_len ||
                mod->opcodes[pc + 1] != OP_CLOSURE_COUNT ||
                mod->operands[pc + 1] < 0 ||
                mod->operands[pc + 1] > ESHKOL_VM_MAX_CLOSURE_UPVALUES) return -1;
            pc++;
            break;
        case OP_CLOSURE_COUNT:
            return -1;
        case OP_GET_LOCAL:
        case OP_SET_LOCAL:
            if (!eshkol_vm_validate_stack_operand(operand)) return -1;
            break;
        case OP_GET_UPVALUE:
        case OP_SET_UPVALUE:
        case OP_OPEN_CLOSURE:
            if (operand < 0) return -1;
            break;
        case OP_CALL:
        case OP_TAIL_CALL:
        case OP_POPN:
        case OP_PACK_REST:
            if (!eshkol_vm_validate_stack_operand(operand)) return -1;
            break;
        case OP_TAIL_CALL_POPN: {
            int argc = operand & 0xFFFF;
            if (!eshkol_vm_validate_stack_operand(argc)) return -1;
            break;
        }
        case OP_GLOBAL_MARK:
            if (operand < 0 || operand > ESHKOL_VM_STACK_SIZE) return -1;
            break;
        case OP_VEC_CREATE:
            if (!eshkol_vm_validate_vec_create_operand(operand)) return -1;
            break;
        case OP_JUMP:
        case OP_JUMP_IF_FALSE:
        case OP_LOOP:
        case OP_PUSH_HANDLER:
            if (operand < 0 || operand >= mod->code_len) return -1;
            break;
        case OP_NATIVE_CALL:
            if (operand < 0) return -1;
            break;
        case OP_LANGUAGE_COVERAGE:
            if (operand < 0 || operand >= vm_builtin_count()) return -1;
            if (pc + 1 >= mod->code_len ||
                mod->opcodes[pc + 1] != OP_NATIVE_CALL ||
                (mod->operands[pc + 1] != BUILTINS[operand].native_id &&
                 !(BUILTINS[operand].native_id == 237 &&
                   mod->operands[pc + 1] == VM_NATIVE_ERROR_WITH_IRRITANTS) &&
                 !(BUILTINS[operand].native_id == 70 &&
                   mod->operands[pc + 1] == VM_NATIVE_APPLY_PACKED))) {
                return -1;
            }
            break;
        case OP_LANGUAGE_COVERAGE_CALL:
            if (operand < 0) return -1;
            if (pc + 1 >= mod->code_len ||
                (mod->opcodes[pc + 1] != OP_CALL &&
                 mod->opcodes[pc + 1] != OP_TAIL_CALL &&
                 mod->opcodes[pc + 1] != OP_TAIL_CALL_POPN)) {
                return -1;
            }
            break;
        case OP_LANGUAGE_COVERAGE_READ:
            if (operand <= 0 || pc == 0 ||
                (mod->opcodes[pc - 1] != OP_GET_LOCAL &&
                 mod->opcodes[pc - 1] != OP_GET_UPVALUE)) return -1;
            break;
        case OP_LANGUAGE_COVERAGE_FORM:
            /* A form marker precedes an arbitrary lowering, so there is no
             * successor opcode to validate; the operand is the stable
             * non-negative 31-bit head-symbol hash and nothing else. */
            if (operand <= 0) return -1;
            break;
        default:
            break;
        }
    }

    return 0;
}

static int eshkol_vm_materialize_eskb_constants(VM* vm, const EskbModule* mod,
                                                int reject_string_constants) {
    if (!vm || !mod) return -1;
    if (mod->n_constants < 0) return -1;
    if (!vm_ensure_const_cap(vm, mod->n_constants)) return -1;

    for (int i = 0; i < mod->n_constants; i++) {
        switch (mod->const_types[i]) {
        case ESKB_CONST_NIL:
            vm->constants[i] = NIL_VAL;
            break;
        case ESKB_CONST_INT64:
            vm->constants[i] = INT_VAL(mod->const_ints[i]);
            break;
        case ESKB_CONST_F64:
            vm->constants[i] = FLOAT_VAL(mod->const_floats[i]);
            break;
        case ESKB_CONST_BOOL:
            vm->constants[i] = BOOL_VAL((int)mod->const_ints[i]);
            break;
        case ESKB_CONST_STRING:
            if (reject_string_constants) return -1;
            if (!mod->const_strings || !mod->const_strings[i]) return -1;
            vm->constants[i] = vm_string_value(vm, mod->const_strings[i],
                                               mod->const_ints[i]);
            if (vm->error || vm->constants[i].type != VAL_STRING) return -1;
            break;
        default:
            vm->constants[i] = INT_VAL(mod->const_ints[i]);
            break;
        }
    }
    vm->n_constants = mod->n_constants;
    return 0;
}

/* Rebuild the compiler-side binding view needed by runtime eval. Legacy
 * images have no ENV section and therefore expose an empty source environment
 * (literal/builtin eval still works; unresolved source names fail closed). */
static FuncChunk* eshkol_vm_make_eval_chunk(VM* vm, const EskbModule* mod) {
    if (!vm || !mod || mod->code_len <= 0) return NULL;
    FuncChunk* c = (FuncChunk*)calloc(1, sizeof(*c));
    if (!c || chunk_init_arrays(c) != 0) { free(c); return NULL; }
    if (mod->code_len > c->code_cap) {
        Instr* code = (Instr*)realloc(c->code, (size_t)mod->code_len * sizeof(*code));
        if (!code) { chunk_free_arrays(c); free(c); return NULL; }
        c->code = code; c->code_cap = mod->code_len;
    }
    for (int i = 0; i < mod->code_len; i++)
        c->code[i] = (Instr){mod->opcodes[i], mod->operands[i]};
    c->code_len = mod->code_len;
    if (mod->n_constants > c->const_cap) {
        Value* constants = (Value*)realloc(c->constants,
                                           (size_t)mod->n_constants * sizeof(*constants));
        if (!constants) { chunk_free_arrays(c); free(c); return NULL; }
        c->constants = constants; c->const_cap = mod->n_constants;
    }
    for (int i = 0; i < mod->n_constants; i++) c->constants[i] = vm->constants[i];
    c->n_constants = mod->n_constants;
    if (mod->n_env > c->local_cap) {
        Local* locals = (Local*)realloc(c->locals, (size_t)mod->n_env * sizeof(*locals));
        if (!locals) { chunk_free_arrays(c); free(c); return NULL; }
        c->locals = locals; c->local_cap = mod->n_env;
    }
    for (int i = 0; i < mod->n_env; i++) {
        Local* local = &c->locals[i];
        memset(local, 0, sizeof(*local));
        local->name = strdup(mod->env_names[i]);
        if (!local->name) { chunk_free_arrays(c); free(c); return NULL; }
        local->slot = i;
        local->boxed = (mod->env_flags[i] & ESKB_ENV_BOXED) != 0;
        local->compiler_temporary = (mod->env_flags[i] & ESKB_ENV_TEMPORARY) != 0;
        local->serial = ++g_vm_binding_serial;
        ++c->n_locals;
        c->initialized_locals = c->n_locals;
    }
    c->stack_depth = c->n_locals;
    vm->eval_chunk = c;
    {
        int ec_slot = resolve_local(c, "__eshkol-effect-context");
        vm->effect_context_slot_plus1 = (ec_slot >= 0) ? (ec_slot + 1) : 0;
    }
    return c;
}

static void eshkol_vm_free_eval_chunk(VM* vm) {
    if (!vm || !vm->eval_chunk) return;
    FuncChunk* c = (FuncChunk*)vm->eval_chunk;
    chunk_free_arrays(c);
    free(c);
    vm->eval_chunk = NULL;
}

static const EskbFunction* eshkol_vm_find_module_function(const EskbModule* mod,
                                                          const char* name) {
    if (!mod || !name) return NULL;
    for (int fi = 0; fi < mod->n_functions; fi++) {
        if (mod->functions[fi].name &&
            strcmp(mod->functions[fi].name, name) == 0) {
            return &mod->functions[fi];
        }
    }
    return NULL;
}

static int eshkol_vm_validate_function_requirements(
    const EskbModule* mod,
    const EshkolVmLoadOptions* options) {
    if (!mod || !options) return -1;
    if (options->required_function_count > mod->n_functions) return -1;

    for (int i = 0; i < options->required_function_count; i++) {
        const char* required = options->required_functions[i];
        if (!required || !required[0]) return -1;
        if (!eshkol_vm_find_module_function(mod, required)) return -1;
    }

    if (options->required_function_metadata_count > mod->n_functions) return -1;
    for (int i = 0; i < options->required_function_metadata_count; i++) {
        const EshkolVmFunctionRequirement* req =
            &options->required_function_metadata[i];
        if (!req->name || !req->name[0]) return -1;
        if (req->n_params < -1 || req->max_locals < -1 ||
            req->max_code_len < -1) {
            return -1;
        }
        if (req->require_no_upvalues != 0 && req->require_no_upvalues != 1) {
            return -1;
        }

        const EskbFunction* fn = eshkol_vm_find_module_function(mod, req->name);
        if (!fn) return -1;
        if (req->n_params >= 0 && fn->n_params != req->n_params) return -1;
        if (req->max_locals >= 0 && fn->n_locals > req->max_locals) return -1;
        if (req->max_code_len >= 0 && fn->code_len > req->max_code_len) {
            return -1;
        }
        if (req->require_no_upvalues && fn->n_upvalues != 0) return -1;
    }

    return 0;
}

static int eshkol_vm_validate_load_policy(const EskbModule* mod,
                                          const EshkolVmLoadOptions* options) {
    if (!mod || !options) return -1;
    if (eshkol_vm_validate_function_requirements(mod, options) != 0) return -1;

    if (!options->reject_desktop_native_calls) return 0;

    for (int pc = 0; pc < mod->code_len; pc++) {
        if (mod->opcodes[pc] == OP_NATIVE_CALL &&
            (mod->operands[pc] < ESHKOL_VM_HOST_NATIVE_BASE ||
             ESHKOL_VM_IS_PACKED_LITERAL_FID(mod->operands[pc]))) {
            return -1;
        }
    }
    return 0;
}

EshkolVmHandle* eshkol_vm_load_chunk(const void* buffer, size_t size) {
    return eshkol_vm_load_chunk_with_options(buffer, size, NULL);
}

EshkolVmHandle* eshkol_vm_load_chunk_with_options(const void* buffer, size_t size,
                                                 const EshkolVmLoadOptions* options) {
    EshkolVmLoadOptions effective_options;
    if (eshkol_vm_normalize_load_options(options, &effective_options) != 0) return NULL;
    if (!buffer || size == 0) return NULL;
    EshkolVmHandle* h = (EshkolVmHandle*)calloc(1, sizeof(EshkolVmHandle));
    if (!h) return NULL;
    if (eskb_load_memory(buffer, size, &h->mod) != 0) {
        free(h); return NULL;
    }
    h->mod_owned = 1;
    if (eshkol_vm_validate_module_profile(&h->mod) != 0) {
        eskb_module_free(&h->mod);
        free(h);
        return NULL;
    }
    if (eshkol_vm_validate_load_policy(&h->mod, &effective_options) != 0) {
        eskb_module_free(&h->mod);
        free(h);
        return NULL;
    }
    h->vm = vm_create();
    if (!h->vm) { eskb_module_free(&h->mod); free(h); return NULL; }
    h->vm->native_policy = effective_options.native_policy;
    free(h->vm->code);
    h->vm->code = (Instr*)calloc(h->mod.code_len ? h->mod.code_len : 1, sizeof(Instr));
    if (!h->vm->code) { vm_free(h->vm); eskb_module_free(&h->mod); free(h); return NULL; }
    h->vm->code_len = h->mod.code_len;
    for (int i = 0; i < h->mod.code_len; i++) {
        h->vm->code[i] = (Instr){h->mod.opcodes[i], h->mod.operands[i]};
    }
    if (eshkol_vm_materialize_eskb_constants(
            h->vm, &h->mod, effective_options.reject_string_constants) != 0) {
        vm_free(h->vm);
        eskb_module_free(&h->mod);
        free(h);
        return NULL;
    }
    h->eval_chunk = eshkol_vm_make_eval_chunk(h->vm, &h->mod);
    if (!h->eval_chunk) {
        vm_free(h->vm);
        eskb_module_free(&h->mod);
        free(h);
        return NULL;
    }
    return h;
}

static int eshkol_vm_function_index(EshkolVmHandle* h, const char* name) {
    if (!h || !name) return -1;
    for (int i = 0; i < h->mod.n_functions; i++) {
        if (h->mod.functions[i].name && strcmp(h->mod.functions[i].name, name) == 0) {
            return i;
        }
    }
    return -1;
}

static void eshkol_vm_prepare_entry(EshkolVmHandle* h, int function_index) {
    VM* vm = h->vm;
    vm->pc = h->mod.functions[function_index].code_offset;
    vm->sp = 0;
    vm->fp = 0;
    vm->frame_count = 0;
    vm->control_shift = 0;
    vm->halted = 0;
    vm->error = 0;
    vm_clear_handlers(vm);
    vm->n_winds = 0;
    vm->promise_eval_head = NIL_VAL;
    vm->native_call_depth = 0;
    vm->native_escape_context = NULL;
    vm->current_exception = NIL_VAL;
    memset(vm->ad_node_map, -1, sizeof(vm->ad_node_map));
}

int eshkol_vm_run(EshkolVmHandle* h) {
    if (!h || !h->vm) return -1;
    if (h->mod.n_functions <= 0) return -1;
    if (h->mod.functions[0].n_params != 0) return -1;
    if (h->mod.functions[0].n_upvalues != 0) return -1;
    eshkol_vm_prepare_entry(h, 0);
    vm_run(h->vm);
    return h->vm->error ? -1 : 0;
}

int eshkol_vm_call(EshkolVmHandle* h, const char* name) {
    if (!h || !h->vm) return -1;
    int function_index = eshkol_vm_function_index(h, name);
    if (function_index < 0) return -1;
    if (h->mod.functions[function_index].n_params != 0) return -1;
    if (h->mod.functions[function_index].n_upvalues != 0) return -1;
    eshkol_vm_prepare_entry(h, function_index);
    vm_run(h->vm);
    return h->vm->error ? -1 : 0;
}

int eshkol_vm_has_function(EshkolVmHandle* h, const char* name) {
    if (!h || !h->vm || !name) return -1;
    return eshkol_vm_function_index(h, name) >= 0 ? 1 : 0;
}

int eshkol_vm_function_count(EshkolVmHandle* h) {
    if (!h || !h->vm) return -1;
    return h->mod.n_functions;
}

const char* eshkol_vm_function_name(EshkolVmHandle* h, int index) {
    if (!h || !h->vm || index < 0 || index >= h->mod.n_functions) return NULL;
    return h->mod.functions[index].name;
}

int eshkol_vm_function_info(EshkolVmHandle* h, int index,
                            EshkolVmFunctionInfo* out) {
    if (!h || !h->vm || !out || index < 0 || index >= h->mod.n_functions) {
        return -1;
    }

    const EskbFunction* fn = &h->mod.functions[index];
    out->name = fn->name;
    out->n_params = fn->n_params;
    out->n_locals = fn->n_locals;
    out->n_upvalues = fn->n_upvalues;
    out->code_offset = fn->code_offset;
    out->code_len = fn->code_len;
    return 0;
}

void eshkol_vm_release_chunk(EshkolVmHandle* h) {
    if (!h) return;
    if (h->vm) {
        vm_run_exit_handlers(h->vm);
        eshkol_vm_free_eval_chunk(h->vm);
        vm_free(h->vm);
    }
    if (h->mod_owned) eskb_module_free(&h->mod);
    free(h);
}
#ifdef ESHKOL_VM_WASM
void eshkol_vm_destroy(EshkolVmInstance* inst) {
    eshkol_vm_release_chunk((EshkolVmHandle*)(void*)inst);
}
#endif

/* Top-of-stack inspector — exposes the last-pushed value as int64 for tests
 * that want to do a return-value smoke check without exposing Value internals.
 * Returns 0 on success, -1 on empty stack or non-int top. */
int eshkol_vm_top_int64(EshkolVmHandle* h, int64_t* out) {
    if (!h || !h->vm || !out) return -1;
    if (h->vm->sp <= 0) return -1;
    Value v = h->vm->stack[h->vm->sp - 1];
    if (v.type == VAL_INT) { *out = v.as.i; return 0; }
    if (v.type == VAL_FLOAT) { *out = (int64_t)v.as.f; return 0; }
    if (v.type == VAL_BOOL) { *out = v.as.b ? 1 : 0; return 0; }
    return -1;
}

int eshkol_vm_top_double(EshkolVmHandle* h, double* out) {
    if (!h || !h->vm || !out) return -1;
    if (h->vm->sp <= 0) return -1;
    Value v = h->vm->stack[h->vm->sp - 1];
    if (v.type == VAL_FLOAT) { *out = v.as.f; return 0; }
    if (v.type == VAL_INT) { *out = (double)v.as.i; return 0; }
    if (v.type == VAL_BOOL) { *out = v.as.b ? 1.0 : 0.0; return 0; }
    return -1;
}

#ifndef ESHKOL_VM_WASM
#include "vm_embed_api.c"
#endif

#if !defined(ESHKOL_VM_LIBRARY_MODE) && !defined(GENERATE_PRELUDE_CACHE)
#include <eshkol/core/config.h>
#include <eshkol/frontend/ast_strings.h>

/* The compiler's name pool holds what its registries refer to, not every
 * identifier the process has compiled: 5000 REPL inputs and 5000 evals, each
 * naming a fresh unbound identifier (which the compiler interns while it
 * checks module visibility), must leave the pool bounded. */
static int test_compiler_name_pool_bounded(void) {
    enum { ROUNDS = 5000, BOUND = 4096 };
    ReplSession* rs = repl_session_create();
    int ok = rs != NULL;
    char source[160];
    for (int i = 0; ok && i < ROUNDS; ++i) {
        snprintf(source, sizeof(source), "(define (pool-probe-%d) (pool-missing-%d))", i, i);
        ok = repl_session_eval(rs, source, 0) == 0;
    }
    const size_t after_inputs = vm_names_pool_count();
    /* `eval` interns the identifier it is given while it resolves it, so an
     * eval of a fresh name per round is the other way the pool grows. */
    for (int i = 0; ok && i < ROUNDS; ++i) {
        snprintf(source, sizeof(source),
                 "(define pool-eval-%d %d) (eval 'pool-eval-%d (interaction-environment))",
                 i, i, i);
        ok = repl_session_eval(rs, source, 0) == 0;
    }
    const size_t after_evals = vm_names_pool_count();
    if (rs) repl_session_destroy(rs);
    ok = ok && after_inputs <= BOUND && after_evals <= BOUND;
    printf("  test_compiler_name_pool_bounded: %s (%zu names after %d inputs, %zu after %d evals)\n",
           ok ? "PASS" : "FAIL", after_inputs, ROUNDS, after_evals, ROUNDS);
    return ok;
}

/* A fatal compile-time error inside a REPL input longjmps out of however
 * many compiler sections were open. The section lock is process-wide, so if
 * that path left it held the next compile would never start -- in this
 * process or in any other thread of it. The session must answer the next
 * input normally, and a second instance must still be able to compile. */
static int test_repl_compile_error_then_compile(void) {
    ReplSession* rs = repl_session_create();
    int ok = rs != NULL;
    /* A synthesis hole is a compile-time refusal this compiler reports
     * rather than completing, so the eval is discarded on the error path
     * that has to end the compiler sections it was inside. */
    if (ok) ok = repl_session_eval(rs, "(display ??)", 0) == -1;
    if (ok) ok = repl_session_eval(rs, "(define after-error 7)", 0) == 0;
    if (ok) ok = repl_session_eval(rs, "(display (+ after-error 1))", 0) == 0;
    if (ok) ok = repl_session_eval(rs, "(display ??)", 0) == -1;
    if (ok) ok = repl_session_eval(rs, "(display after-error)", 0) == 0;
    if (rs) repl_session_destroy(rs);
    /* A fresh session proves the lock is free for the next compiler section. */
    if (ok) {
        ReplSession* next = repl_session_create();
        ok = next != NULL && repl_session_eval(next, "(display 1)", 0) == 0;
        if (next) repl_session_destroy(next);
    }
    printf("  test_repl_compile_error_then_compile: %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

/* Handling a refused eval consumes exactly the original expression. */
static int test_eval_unbound_then_define(void) {
    ReplSession* rs = repl_session_create();
    if (!rs) return 0;
    int base = rs->vm->sp;
    int ok = repl_session_eval(rs, "(guard (e (#t 42)) (eval 'nope-at-all "
                                   "(interaction-environment)))", 0) == 0 &&
             rs->vm->sp == base && rs->vm->global_top == base;
    if (ok) ok = repl_session_eval(rs,
        "(define (after-eval x) (+ x 1)) (define answer (after-eval 1))", 0) == 0 &&
        rs->vm->sp == base + 2 && rs->vm->global_top == base + 2 &&
        rs->vm->stack[base + 1].type == VAL_INT && rs->vm->stack[base + 1].as.i == 2;
    repl_session_destroy(rs);
    printf("  test_eval_unbound_then_define: %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

int main(int argc, char** argv) {
    /* Hosted type checks allocate frontend ASTs even on refused input.
     * Register before any worker shutdown handlers so those run first. */
    if (atexit(eshkol_ast_strings_teardown) != 0) return 1;
    /* Engine parity: this binary links the front end, so it installs the REAL
     * linear (no-cloning) judgment — the same TypeChecker the LLVM engine uses,
     * not a second implementation of the rule. Installed before anything is
     * read, so no compilation path can run ahead of it. Without this the VM
     * enforced nothing at all and ran a qubit clone to completion, exit 0. */
    eshkol_vm_install_linear_check(eshkol_linear_check_source);
    eshkol_vm_install_refinement_check(eshkol_refinement_check_source);
    /* The same cubical kernel the native engine runs (ADR-0043). */
    eshkol_vm_install_hott_form(eshkol_hott_form_source);
    eshkol_vm_install_dependent_check(eshkol_dependent_check_source);

    /* SW-10: resolve the documented resource-limit environment variables before
     * anything runs. The VM sources themselves are freestanding-safe and never
     * touch the environment; this hosted entry point is where ESHKOL_VM_MAX_INSN
     * (and its siblings) become the active configuration that vm_run() reads. */
    {
        eshkol_resource_limits_t limits = eshkol_init_limits_from_env();
        eshkol_vm_install_limits(
            limits.max_vm_instructions,
            eshkol_limit_is_active(ESHKOL_LIMIT_ACTIVE_VM_INSN),
            limits.enforce_hard_limits,
            eshkol_limit_poll_interrupt);
        eshkol_vm_install_tensor_limit(
            limits.max_tensor_elements,
            eshkol_limit_is_active(ESHKOL_LIMIT_ACTIVE_TENSOR));
    }

    if (argc > 1) {
        /* Parse flags */
        int trace = 0;
        const char* input = NULL;
        const char* eskb_output = NULL;
        int input_index = -1;
        int positional_only = 0;
        for (int i = 1; i < argc; i++) {
            if (!positional_only && strcmp(argv[i], "--") == 0) {
                positional_only = 1;
            } else if (!input && !positional_only && strcmp(argv[i], "--unsafe") == 0) {
                eshkol_config_t config = *eshkol_config_get();
                config.unsafe_mode = true;
                eshkol_config_set(&config);
            } else if (!positional_only && strcmp(argv[i], "--trace") == 0) {
                trace = 1; g_trace_on = 1;
            } else if (!positional_only && strcmp(argv[i], "--emit-eskb") == 0 && i + 1 < argc) {
                eskb_output = argv[++i];
            } else if (!positional_only &&
                       strncmp(argv[i], "--max-source-bytes=", 19) == 0) {
                size_t bytes = 0;
                if (!eshkol_reader_parse_size(argv[i] + 19, &bytes)) {
                    fprintf(stderr, "ERROR: --max-source-bytes expects a byte "
                                    "count (N, NK, NM, NG); 0 removes the cap\n");
                    return 1;
                }
                eshkol_reader_set_max_source_bytes(bytes);
            } else if (!positional_only &&
                       strncmp(argv[i], "--max-pass-depth=", 17) == 0) {
                size_t depth = 0;
                if (!eshkol_reader_parse_size(argv[i] + 17, &depth)) {
                    fprintf(stderr, "ERROR: --max-pass-depth expects a level "
                                    "count; 0 removes the budget\n");
                    return 1;
                }
                eshkol_reader_set_max_pass_depth(depth);
            } else if (!input) {
                input = argv[i];
                input_index = i;
            }
        }

        if (input) {
            /* A fatal runtime error must reach the shell as a NONZERO status.
             * The VM previously returned 0 unconditionally, so a program that
             * died on "DIVIDE BY ZERO" / "FRAME OVERFLOW" / a bad native call
             * — dropping every remaining top-level form — was indistinguishable
             * from a clean run for scripts, Makefiles and CI. */
            int run_failed = 0;
            vm_set_command_line(argc - input_index, &argv[input_index]);
            size_t len = strlen(input);
            if (len > 5 && strcmp(input + len - 5, ".eskb") == 0) {
                /* Load and run ESKB bytecode */
                EskbModule mod;
                if (eskb_load_file(input, &mod) == 0) {
                    EshkolVmLoadOptions load_options;
                    if (eshkol_vm_validate_module_profile(&mod) != 0) {
                        fprintf(stderr, "ERROR: invalid ESKB VM bytecode profile in %s\n", input);
                        eskb_module_free(&mod);
                        return 1;
                    }
                    if (eshkol_vm_default_load_options(&load_options) != 0 ||
                        eshkol_vm_validate_load_policy(&mod, &load_options) != 0) {
                        fprintf(stderr, "ERROR: ESKB module disallowed by VM load policy in %s\n", input);
                        eskb_module_free(&mod);
                        return 1;
                    }
                    VM* vm = vm_create();
                    if (!vm) { fprintf(stderr, "ERROR: cannot create VM\n"); eskb_module_free(&mod); return 1; }
                    free(vm->code);
                    vm->code = (Instr*)calloc(mod.code_len ? (size_t)mod.code_len : 1,
                                              sizeof(Instr));
                    if (!vm->code) {
                        fprintf(stderr, "ERROR: cannot allocate ESKB bytecode for %s\n", input);
                        vm_free(vm);
                        eskb_module_free(&mod);
                        return 1;
                    }
                    vm->code_len = mod.code_len;
                    for (int i = 0; i < mod.code_len; i++)
                        vm->code[i] = (Instr){mod.opcodes[i], mod.operands[i]};
                    if (eshkol_vm_materialize_eskb_constants(vm, &mod, 0) != 0) {
                        fprintf(stderr, "ERROR: invalid ESKB constants in %s\n", input);
                        vm_free(vm);
                        eskb_module_free(&mod);
                        return 1;
                    }
                    if (!eshkol_vm_make_eval_chunk(vm, &mod)) {
                        fprintf(stderr, "ERROR: cannot reconstruct ESKB evaluation environment in %s\n", input);
                        vm_free(vm);
                        eskb_module_free(&mod);
                        return 1;
                    }
                    fprintf(stderr, "=== Eshkol VM — running %s ===\n", input);
                    vm_run(vm);
                    vm_run_exit_handlers(vm);
                    fprintf(stderr, "=== Execution complete ===\n");
                    run_failed = vm_report_fatal(vm);
                    eshkol_vm_free_eval_chunk(vm);
                    vm_free(vm);
                    eskb_module_free(&mod);
                } else {
                    fprintf(stderr, "ERROR: failed to load ESKB file %s\n", input);
                    return 1;
                }
            } else {
                /* Compile and run .esk source */
                FILE* f = fopen(input, "r");
                if (!f) { fprintf(stderr, "Cannot open %s\n", input); return 1; }
                fseek(f, 0, SEEK_END); long flen = ftell(f); fseek(f, 0, SEEK_SET);
                char size_message[320];
                if (flen < 0) { fprintf(stderr, "Cannot measure %s\n", input); fclose(f); return 1; }
                if (eshkol_reader_source_over_cap((size_t)flen, size_message, sizeof(size_message))) {
                    fprintf(stderr, "ERROR: %s: %s\n", input, size_message);
                    fclose(f); return 1;
                }
                char* source = malloc((size_t)flen + 1);
                if (!source) { fprintf(stderr, "Out of memory\n"); fclose(f); return 1; }
                fread(source, 1, (size_t)flen, f); source[flen] = 0; fclose(f);
                fprintf(stderr, "=== Eshkol VM+Compiler — compiling %s ===\n", input);
                g_source_file_path = input;
                if (eskb_output && eshkol_emit_eskb_with_source_path(source, eskb_output, input) != 0)
                    run_failed = 1;
                else
                    run_failed = compile_and_run(source);
                free(source);
                /* A program the compiler REFUSED never executed, so saying it
                 * completed would contradict the nonzero exit right above it
                 * and read, to anything scraping this output, as a success.
                 * A program that ran and then died is a different outcome and
                 * keeps the completion banner it always had. */
                fprintf(stderr, vm_compile_failed() ? "=== Compilation refused ===\n"
                                           : "=== Execution complete ===\n");
            }
            if (run_failed) return 1;
        }
    } else {
        vm_set_command_line(argc, argv);
        /* Run built-in VM tests */
        printf("=== Eshkol VM (unified compiler+interpreter) ===\n\n");
        test_arithmetic();
        test_comparison();
        test_pairs();
        test_list_build();
        test_factorial();
        test_tail_factorial();
        test_fibonacci();
        test_map();
        test_closures();
        printf("\n=== Tests complete ===\n");
        if (!test_parameter_save_refusal()) return 1;
        if (!test_compiler_name_pool_bounded()) return 1;
        if (!test_repl_compile_error_then_compile()) return 1;
        if (!test_eval_unbound_then_define()) return 1;
        int source_failures = run_source_tests();
        if (source_failures != 0) return 1;
    }
    return 0;
}
#endif /* ESHKOL_VM_LIBRARY_MODE */
