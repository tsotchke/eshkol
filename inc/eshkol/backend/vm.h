/**
 * @file vm.h
 * @brief Public C ABI for the Eshkol bytecode VM.
 *
 * Lets external callers (e.g. qLLM) load an in-memory ESKB chunk, dispatch
 * the bytecode through the interpreter, and tear the VM down without
 * touching VM/EskbModule internals.
 *
 * Copyright (C) Tsotchke Corporation. MIT License.
 */

#ifndef ESHKOL_BACKEND_VM_H
#define ESHKOL_BACKEND_VM_H

#include <stddef.h>
#include <stdint.h>

#include "eshkol/backend/vm_limits.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Opaque VM handle. Returned by eshkol_vm_load_chunk; freed by eshkol_vm_release_chunk. */
typedef struct EshkolVmHandle EshkolVmHandle;

typedef struct EshkolVmProfileLimits {
    int heap_objects;
    int stack_slots;
    int max_frames;
    int max_constants;
    int max_instructions;
} EshkolVmProfileLimits;

typedef struct EshkolVmFunctionRequirement {
    const char* name;
    int n_params;
    int max_locals;
    int max_code_len;
    /* 0 allows closures, 1 requires a closed/no-upvalue entry. */
    int require_no_upvalues;
} EshkolVmFunctionRequirement;

typedef struct EshkolVmLoadOptions {
    int native_policy;
    int reject_string_constants;
    int reject_desktop_native_calls;
    const char* const* required_functions;
    int required_function_count;
    const EshkolVmFunctionRequirement* required_function_metadata;
    int required_function_metadata_count;
} EshkolVmLoadOptions;

typedef struct EshkolVmFunctionInfo {
    const char* name;
    /* Fixed parameter count, or -2 for a variadic function. */
    int n_params;
    int n_locals;
    int n_upvalues;
    int code_offset;
    int code_len;
} EshkolVmFunctionInfo;

/* Return the VM profile limits compiled into this runtime. */
int eshkol_vm_get_profile_limits(EshkolVmProfileLimits* out);

/* Fill load options with the desktop-compatible defaults used by
 * eshkol_vm_load_chunk: desktop native policy and string constants allowed. */
int eshkol_vm_default_load_options(EshkolVmLoadOptions* out);

/* Compile Eshkol source to ESKB bytecode. The default emitter preserves the
 * desktop VM prelude. The embedded emitter omits that prelude and fails if
 * emitted bytecode still reaches desktop-native OP_NATIVE_CALL ids. */
int eshkol_emit_eskb(const char* source, const char* output_path);
int eshkol_emit_eskb_embedded(const char* source, const char* output_path);
/* Source-path-aware emitters preserve the requiring file's directory for
 * path-literal load resolution during ESKB compilation. */
int eshkol_emit_eskb_with_source_path(const char* source, const char* output_path,
                                      const char* source_path);
int eshkol_emit_eskb_embedded_with_source_path(const char* source,
                                               const char* output_path,
                                               const char* source_path);

/* ---- Linear (no-cloning) parity between the two engines -------------------
 *
 * The linear-type rule lives in the HoTT type checker, on the LLVM engine's
 * side of the tree. The VM reaches its compiler through an independent reader
 * that produces a different AST entirely and never builds a TypeChecker, so a
 * qubit clone used to run to completion here with exit 0 and no diagnostic —
 * an engine-parity defect on a type-system GUARANTEE.
 *
 * The rule is NOT reimplemented for the VM. Instead a driver that has the front
 * end linked installs it, and the VM calls it before compiling. This is a hook
 * rather than a direct call for a link reason that is also a design one: this
 * translation unit is part of libeshkol-runtime.a, which is linked into every
 * program the compiler EMITS, and those programs must not drag in the C++ type
 * checker. The hook keeps the dependency pointing the right way — drivers know
 * about the checker, the runtime does not.
 *
 * A build that installs nothing does not silently accept linear programs: any
 * source carrying a linear annotation is REFUSED, because "I cannot verify
 * this" is not "this is fine". */
typedef int (*EshkolLinearCheckFn)(const char* source, const char* source_name);

/* Install the linear-check implementation. Passing NULL restores the
 * refuse-linear-annotated-programs default. */
void eshkol_vm_install_linear_check(EshkolLinearCheckFn fn);

/* The implementation, in lib/types/linear_check_bridge.cpp. Drives the real
 * front end (parser, macro expander, TypeChecker) over @p source and returns
 * the number of linearity violations, or -1 when the source could not be
 * analysed at all. Only available where the front end is linked. */
int eshkol_linear_check_source(const char* source, const char* source_name);

/* Refinement types (ADR-0044) reach the VM by the same route and for the same
 * reasons: the VM calls the installed checker before compiling any source that
 * writes `(Refine ...`, and refuses the program when it reports errors (or when
 * nothing is installed: an unverified refinement is not a proved one). */
typedef int (*EshkolSourceCheckFn)(const char* source, const char* source_name);
void eshkol_vm_install_refinement_check(EshkolSourceCheckFn fn);

/* The implementation, in lib/types/linear_check_bridge.cpp: the number of
 * refinement errors, or -1 when the source could not be analysed. */
int eshkol_refinement_check_source(const char* source, const char* source_name);

/* HoTT forms (ADR-0043). `(hott decl...)` and `(hott-eval term)` are handled
 * by the cubical kernel, which lives in the C++ front end; like the linear
 * check, the VM reaches it through a hook the driver installs. The hook gets
 * one form as text (NULL starts a new compilation unit) and returns a
 * malloc'd string: the normal form for hott-eval, "" for hott, or the
 * diagnostic with *ok = 0. A build that installs nothing refuses HoTT forms. */
typedef char* (*EshkolHottFormFn)(const char* form_text, int* ok);
void eshkol_vm_install_hott_form(EshkolHottFormFn fn);
/* The implementation, in lib/types/hott_forms.cpp. */
char* eshkol_hott_form_source(const char* form_text, int* ok);

/* The dependent-type counterpart (ADR-0042). A program that writes a type in
 * the dependent language -- a Pi or Sigma, a universe, a length-indexed
 * vector, a define-type family with declared parameter sorts -- can fail an
 * obligation the native engine refuses to compile. The VM asks the same
 * front end, through this hook, and refuses the same programs. The
 * implementation, eshkol_dependent_check_source() in
 * lib/types/linear_check_bridge.cpp, returns the number of failed
 * obligations, or -1 when the source could not be analysed. A build that
 * installs nothing refuses dependent-typed programs. */
void eshkol_vm_install_dependent_check(EshkolSourceCheckFn fn);
int eshkol_dependent_check_source(const char* source, const char* source_name);

/* Decode an ESKB chunk from an in-memory buffer and create a runnable VM.
 * Returns NULL on bad magic, version mismatch, CRC mismatch, allocation
 * failure, profile-limit violation, or NULL/zero-size input. */
EshkolVmHandle* eshkol_vm_load_chunk(const void* buffer, size_t size);
/* Release a chunk handle and its evaluation environment. Accepts NULL. */
void eshkol_vm_release_chunk(EshkolVmHandle* h);

/* Decode an ESKB chunk with explicit load policy. Passing NULL options is
 * equivalent to eshkol_vm_load_chunk. `reject_string_constants` lets embedded
 * profiles refuse dynamic ESKB strings and route text through content packs.
 * `reject_desktop_native_calls` rejects OP_NATIVE_CALL operands below
 * ESHKOL_VM_HOST_NATIVE_BASE before bytecode can run. `required_functions`
 * can name entry points that must exist in the decoded ESKB function table.
 * `required_function_metadata` can additionally require hook arity, closedness,
 * and local/code budget ceilings. Use -1 to skip optional integer checks. */
EshkolVmHandle* eshkol_vm_load_chunk_with_options(const void* buffer, size_t size,
                                                 const EshkolVmLoadOptions* options);

/* Run the loaded bytecode to completion. Returns 0 on success, -1 if the
 * VM raised an error or the handle is invalid. */
int eshkol_vm_run(EshkolVmHandle* h);

/* Run a named function from the loaded ESKB code section. This resets the VM
 * instruction/stack/frame state before dispatch while preserving VM heap and
 * host resources owned by the handle. This zero-argument API rejects entries
 * whose decoded metadata declares parameters or upvalues. Returns 0 on success,
 * -1 for a missing entry point, invalid handle, unsupported dispatch metadata,
 * or VM error. */
int eshkol_vm_call(EshkolVmHandle* h, const char* name);

/* Return 1 if the loaded ESKB chunk contains a function with `name`, 0 if it
 * does not, and -1 for invalid inputs. */
int eshkol_vm_has_function(EshkolVmHandle* h, const char* name);

/* Return the decoded ESKB function-table size, or -1 for invalid input. */
int eshkol_vm_function_count(EshkolVmHandle* h);

/* Return a borrowed function name for `index`, valid until the VM handle is
 * destroyed. Returns NULL for invalid handles or out-of-range indices. */
const char* eshkol_vm_function_name(EshkolVmHandle* h, int index);

/* Fill decoded ESKB function metadata for `index`. `name` is borrowed and is
 * valid until the VM handle is destroyed. Returns 0 on success, -1 for invalid
 * handles, out-of-range indices, or NULL output. */
int eshkol_vm_function_info(EshkolVmHandle* h, int index,
                            EshkolVmFunctionInfo* out);

/* Read the top-of-stack value as int64 (also coerces float/bool). Returns 0
 * on success, -1 if the stack is empty or the top is not coercible. */
int eshkol_vm_top_int64(EshkolVmHandle* h, int64_t* out);

/* Read the top-of-stack value as double (also coerces int64/bool). Returns 0
 * on success, -1 if the stack is empty or the top is not coercible. */
int eshkol_vm_top_double(EshkolVmHandle* h, double* out);

#define ESHKOL_VM_HOST_NATIVE_BASE 100000

#define ESHKOL_VM_NATIVE_POLICY_DESKTOP 0
#define ESHKOL_VM_NATIVE_POLICY_HOST_ONLY 1

/* Control which native-call surface OP_NATIVE_CALL can reach for this VM.
 * DESKTOP preserves the existing broad native table. HOST_ONLY rejects all
 * desktop native fids and permits only ESHKOL_VM_HOST_NATIVE_BASE + slot. */
int eshkol_vm_set_native_policy(EshkolVmHandle* h, int policy);
int eshkol_vm_get_native_policy(EshkolVmHandle* h);

/* Host-callback registry. Function pointer signature receives the opaque VM;
 * the callback reads its arguments from the VM stack and pushes results back
 * through the eshkol_vm_host_* helpers below.
 * Returns the assigned slot index on success (>=0), -1 on failure
 * (table full / duplicate name / null fn). The integer fid that bytecode
 * should encode in OP_NATIVE_CALL is ESHKOL_VM_HOST_NATIVE_BASE + slot_index. */
typedef struct VM VM;
typedef int (*eshkol_vm_host_native_fn)(VM* vm);

typedef struct EshkolVmHostNative {
    const char* name;
    eshkol_vm_host_native_fn fn;
} EshkolVmHostNative;

/* Instance host slots use ESHKOL_VM_HOST_NATIVE_BASE + the array index.
 * Callbacks are trusted C code. The table is validated and copied by create. */
typedef struct EshkolVmHostNatives {
    const EshkolVmHostNative* natives;
    size_t native_count;
} EshkolVmHostNatives;

typedef struct EshkolVmInstance EshkolVmInstance;
typedef struct EshkolVmConfig {
    const void* host_ops;       /* Pointer to an EshkolVmHostNatives, or NULL. */
    size_t max_steps;          /* 0 selects the default (1,000,000 per call). */
    size_t memory_budget_bytes; /* 0 selects the default (64 MiB). */
    int fail_closed_host;      /* Nonzero disables every host callback. */
} EshkolVmConfig;

/* Source definitions persist until reset. ESKB executes in a fresh VM.
 * Serialize calls into the VM runtime, including calls on different instances.
 * That serialization is PROCESS-WIDE: one call into this API at a time across
 * every instance and every thread, because the compiler behind it keeps one
 * set of tables for the process (its interned names, module and macro
 * registries). Two threads calling on two instances is not supported.
 * Host callbacks must not re-enter this API. Each output pointer is optional
 * and receives an owned NUL-terminated buffer when capture succeeds. On error
 * the buffers may contain output produced before the error. Pass distinct
 * locations for the two output pointers. Return values are 0 or -1. */
EshkolVmInstance* eshkol_vm_create(const EshkolVmConfig* cfg);
#if defined(ESHKOL_VM_LEGACY_STUB)
void eshkol_vm_destroy(EshkolVmHandle* h);
#else
void eshkol_vm_destroy(EshkolVmInstance* inst);
#endif
int eshkol_vm_eval_source(EshkolVmInstance* inst, const char* source,
                          char** out_stdout, char** out_stderr);
int eshkol_vm_eval_eskb(EshkolVmInstance* inst, const uint8_t* eskb_bytes,
                        size_t eskb_len, char** out_stdout, char** out_stderr);
/* Opt into the deterministic SDNC kernels on this instance. Zero disables
 * them (the default). Each evaluation starts with the supplied work budget:
 * one unit per SDNC call plus one per requested sdnc-improve! iteration.
 * Weights, program state and outputs are charged to memory_budget_bytes.
 * This setting survives reset; registered host callbacks are independent.
 * Calls on instances must be serialized as specified above. */
int eshkol_vm_set_sdnc_work_limit(EshkolVmInstance* inst, size_t units);
int eshkol_vm_reset(EshkolVmInstance* inst);
void eshkol_vm_free_buffer(char* buf);
/* Borrowed until the next operation or destruction. Empty after success. */
const char* eshkol_vm_last_error(const EshkolVmInstance* inst);
/** @brief Public embedding C ABI version returned by eshkol_vm_abi_version(). */
#define ESHKOL_VM_ABI_VERSION 1u

uint32_t eshkol_vm_abi_version(void);

/* Install a deterministic host-native table. Slots map directly to the input
 * array order, so bytecode fids are ESHKOL_VM_HOST_NATIVE_BASE + index.
 * Validation is all-or-nothing: invalid names, null callbacks, duplicates, or
 * over-capacity tables leave the existing registry unchanged. */
int eshkol_vm_install_host_natives(const EshkolVmHostNative* entries, int count);
void eshkol_vm_clear_host_natives(void);
int eshkol_vm_host_native_capacity(void);
int eshkol_vm_host_native_count(void);

int eshkol_vm_register_host_native(const char* name, eshkol_vm_host_native_fn fn);

/* Release a previously-registered slot so it can be reused by a later
 * register call. The slot index remains valid (as a tombstone) so any
 * other live registrations keep their indices stable. Returns 0 on
 * success, -1 if `slot` is out of range or already free. */
int eshkol_vm_unregister_host_native(int slot);

/* ===== Resource limits (SW-10) =====
 *
 * The VM owns this state rather than reading the hosted resource-limit layer,
 * because these sources also build for WebAssembly and freestanding profiles
 * where lib/core/resource_limits.cpp is not linked. A hosted entry point
 * resolves the configuration and installs it here; anything that does not call
 * the installer keeps the compiled-in defaults and links nothing extra. */
extern uint64_t g_eshkol_vm_max_insn;            /* 0 = unlimited */
extern int      g_eshkol_vm_insn_limit_active;   /* opt-in, like every ceiling */
extern int      g_eshkol_vm_enforce_hard_limits;
extern void   (*g_eshkol_vm_poll_interrupt)(void);

/**
 * @brief Install the resolved limit configuration from a hosted entry point.
 * @param max_insn Instruction ceiling (0 = unlimited).
 * @param active   Non-zero if ESHKOL_VM_MAX_INSN was actually asked for.
 * @param enforce  Non-zero to terminate rather than merely record a breach.
 * @param poll     Cooperative timeout poll, or NULL for none.
 */
void eshkol_vm_install_limits(uint64_t max_insn, int active, int enforce,
                              void (*poll)(void));

/* Helpers callable only from a registered host-native callback. */
int eshkol_vm_host_pop_int64(VM* vm, int64_t* out);
int eshkol_vm_host_push_int64(VM* vm, int64_t value);
/* Tell the VM that host code has stored a value into an existing heap object
 * without going through a VM opcode or a registered host native. A region exit
 * then recomputes reachability from the whole heap instead of trusting its
 * remembered set, so the stored reference cannot be freed.
 *
 * A callback registered through eshkol_vm_register_host_native() needs no call:
 * every host-native dispatch already counts as such a mutation. This entry is
 * for code that holds a VM* and writes heap objects directly (an embedder that
 * links the VM sources). Calling it when nothing was stored only costs a
 * region exit its remembered-set shortcut. */
void eshkol_vm_host_note_mutation(VM* vm);

int eshkol_vm_host_pop_double(VM* vm, double* out);
int eshkol_vm_host_push_double(VM* vm, double value);

#ifdef __cplusplus
}
#endif

/* Preserve source and binary compatibility for loaded ESKB handles. */
#if !defined(ESHKOL_VM_WAVE4B_CORE) && !defined(ESHKOL_VM_LEGACY_STUB)
static inline void eshkol_vm_destroy_handle_compat(EshkolVmHandle* handle) {
    eshkol_vm_destroy((EshkolVmInstance*)(void*)handle);
}
#ifdef __cplusplus
inline void eshkol_vm_destroy(EshkolVmHandle* handle) {
    eshkol_vm_destroy_handle_compat(handle);
}
inline void eshkol_vm_destroy(decltype(nullptr)) {
    eshkol_vm_destroy(static_cast<EshkolVmInstance*>(nullptr));
}
#else
#define eshkol_vm_destroy(handle) \
    _Generic((handle), EshkolVmHandle*: eshkol_vm_destroy_handle_compat, \
             default: eshkol_vm_destroy)(handle)
#endif
#endif

#endif /* ESHKOL_BACKEND_VM_H */
