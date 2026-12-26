#include "../../inc/eshkol/core/number_syntax.h"
#include "../../inc/eshkol/core/reader_limits.h"
#include "../../inc/eshkol/core/unicode.h"
#include <stdarg.h>
#include "../../inc/eshkol/core/http_syntax.h"
#include "../../inc/eshkol/core/websocket_handshake.h"
#include <eshkol/core/linear_solve_portable.h>
#include <eshkol/core/tensor_inverse_checked.h>
#include <math.h>
#include <limits.h>
#include <stdint.h>
#if defined(ESHKOL_VM_WASM)
#include <emscripten/emscripten.h>
extern double emscripten_date_now(void);

/* A synchronous poll can honor a deadline in Node or a worker, where
 * Atomics.wait is legal. The browser main thread gets a nonblocking result
 * unless its embedder replaces this import with a JSPI-suspending timer. */
extern int vm_guest_wait_ms_host(int ms) EM_IMPORT(eshkol_guest_wait_ms);
#endif
#include "eshkol/core/gensym_sequence.h"
#include "eshkol/core/prng_state.h"
#include "eshkol/core/seed_entropy.h"
#include "eshkol/core/table_hash.h"
#include <stdlib.h>
#include "vm_integer_arithmetic.h"
#include "../core/model_io_atomic.h"
#include "../core/tensor_observation.h"
#include "../core/ascription_tags.h"

/* Seeded pseudorandom numbers use the hosted runtime's one canonical
 * drand48-compatible state on the native VM. The WASM VM has no hosted
 * runtime, so it carries the identical 48-bit algorithm locally. */
#ifndef ESHKOL_VM_WASM
extern double eshkol_drand48(void);
extern void eshkol_srand48(int64_t seed);
static double vm_prng_next(void) { return eshkol_drand48(); }
static void vm_prng_seed(int64_t seed) { eshkol_srand48(seed); }
#else
static uint64_t vm_prng_state;
static int vm_prng_initialized;
static void vm_prng_seed(int64_t seed) {
    vm_prng_state = eshkol_prng_state_seed(seed);
    vm_prng_initialized = 1;
}
static double vm_prng_next(void) {
    if (!vm_prng_initialized) {
        eshkol_seed_entropy(&vm_prng_state, sizeof(vm_prng_state));
        vm_prng_initialized = 1;
    }
    return eshkol_prng_state_random(&vm_prng_state);
}
#endif

/* Match the native integer-bound conversion, including finite inexact input. */
static int64_t vm_quantum_random_bound(VM* vm, Value value) {
    if (value.type == VAL_INT) return value.as.i;
    double number = as_number_vm(vm, value);
    if (isnan(number)) return 0;
    if (number >= 9223372036854775808.0) return INT64_MAX;
    if (number <= -9223372036854775808.0) return INT64_MIN;
    return (int64_t)number;
}

/* ESH-0011 portable event loop. The VM calls exactly the same
 * lib/core/event_loop.c the JIT/AOT backends do — one implementation, one set
 * of semantics, so there is no native-vs-VM parity gap to justify.
 *
 * Guarded for Emscripten: the wasm VM (lib/backend/vm_wasm_repl.c) is built as
 * a standalone unity without lib/core, and the browser sandbox has no file
 * descriptors, so the whole surface degrades to #f there — the same
 * degradation make-pipe / fd-write / fd-close already use. */
#ifndef ESHKOL_VM_WASM
#include "eshkol/core/event_loop.h"
#endif
#include "../../inc/eshkol/core/string_escape.h"

/* Shared capability guard (inc/eshkol/runtime_exports.h), declared here so
 * this C TU stays free of the C++ export header. */
extern int eshkol_capability_require(const char* capability);
extern int eshkol_capability_runtime_clear(void);
extern int eshkol_capability_runtime_install(const char* names);
/* User-reachable region handles (#341, lib/core/runtime_regions.cpp). Declared
 * rather than included: this translation unit is C and does not pull in the
 * hosted arena header, but the handle table, its generation-tagged validation
 * and its message text must be the SAME code the native backend uses so the two
 * substrates cannot drift. Keep in sync with lib/core/arena_memory.h.
 *
 * The one exception is the WASM VM, which links no part of the hosted runtime
 * and therefore has to carry the bookkeeping-only half of the table itself —
 * see the block below for why that is sound and how CI pins it. */
#define ESHKOL_RH_OK        0
#define ESHKOL_RH_ERR_STALE 1

#if defined(ESHKOL_VM_WASM)
/* WASM VM substrate: the handle table has to be HERE, not linked.
 *
 * The WASM VM is a single translation unit — Emscripten compiles
 * lib/backend/vm_wasm_repl.c (which #includes eshkol_vm.c) with no part of the
 * hosted runtime linked in, so lib/core/runtime_regions.cpp simply does not
 * exist in that build.  Left undefined these six entry points become
 * Emscripten's aborting `missing function:` stubs, and because a `guard` records
 * a handle mark on every handler push (vm_run.c), that abort fires on ANY
 * program using exceptions — not merely on programs using region handles.
 *
 * WHY A SECOND IMPLEMENTATION IS SOUND HERE. The VM only ever asks for the
 * BOOKKEEPING-ONLY contract (`reclaim` = 0, close with no keeps to promote):
 * a VM close frees no VM heap, which is the Stage-2 boundary — `with-region`
 * reclaims there through vm_region_evac.c, the handle surface does not yet.
 * See tests/vm_parity/PARITY.tsv.  That contract is pure
 * slot+generation bookkeeping with no arena, no region stack and no evacuator
 * behind it, which is exactly the part that is expressible in this TU.  What
 * must not drift is the OBSERVABLE protocol — token layout, the open/live/
 * close/not-live transitions and the out-of-order close cascade — and that is
 * pinned by CI rather than by hope:
 * tests/vm_parity/corpus/region_handle_contract.esk runs on native, on the
 * native VM (scripts/run_vm_parity.sh) and on THIS build
 * (scripts/run_wasm_differential.sh), byte-compared against native.  Any
 * divergence from the reclaim=0 path of runtime_regions.cpp fails that lane.
 *
 * The status TEXT is the one part no cross-substrate test currently observes:
 * a misuse is raised, and the corpus file compares the handler's tag rather
 * than the message (native echoes it on stderr, the VM does not).  So the
 * strings below are copied verbatim and must be updated together with
 * eshkol_region_handle_status_message() in runtime_regions.cpp — a diff of the
 * two switch bodies is the check, since no lane will catch it for you.
 *
 * Plain statics rather than thread_local: this build is single-threaded
 * (-s ENVIRONMENT=node, no pthreads), so per-thread tables would be one table.
 */
#define ESHKOL_RH_ERR_TOO_MANY 3
/* == ESHKOL_MAX_REGION_HANDLES (lib/core/arena_memory.h), so a loop that opens
 * without closing hits the same bounded ESHKOL_RH_ERR_TOO_MANY on both. */
#define VM_RH_MAX_HANDLES 64
/* Token layout, verbatim from runtime_regions.cpp: low bits hold slot+1 (so 0
 * is never valid and a zeroed integer cannot masquerade as a handle), the rest
 * hold the slot generation. */
#define VM_RH_SLOT_BITS 8
#define VM_RH_SLOT_MASK ((int64_t)((1 << VM_RH_SLOT_BITS) - 1))

typedef struct {
    uint64_t generation;  /* bumped on every close; never 0 once used */
    uint64_t open_seq;    /* monotonic open order — the cascade/unwind ordering */
    uint8_t  in_use;
} VmRegionHandleSlot;

static VmRegionHandleSlot vm_rh_slots[VM_RH_MAX_HANDLES];
static uint64_t vm_rh_seq = 0;

/** @brief Resolve a token to a slot index, or -1 if it names no open handle. */
static int vm_rh_decode(int64_t token) {
    if (token <= 0) return -1;
    const int slot = (int)(token & VM_RH_SLOT_MASK) - 1;
    if (slot < 0 || slot >= VM_RH_MAX_HANDLES) return -1;
    if (!vm_rh_slots[slot].in_use) return -1;
    if ((uint64_t)(token >> VM_RH_SLOT_BITS) != vm_rh_slots[slot].generation) return -1;
    return slot;
}

/** @brief Retire a slot, invalidating every token that named it (bumping the
 *         generation is what makes double-close and use-after-close safe). */
static void vm_rh_retire(int slot) {
    vm_rh_slots[slot].in_use = 0;
    vm_rh_slots[slot].open_seq = 0;
    vm_rh_slots[slot].generation++;
    if (vm_rh_slots[slot].generation == 0) vm_rh_slots[slot].generation = 1;
}

int64_t eshkol_region_handle_open(const char* name, uint64_t size_hint,
                                  int reclaim, int* status) {
    /* No arena to name or size, and no region to reclaim: the VM contract. */
    (void)name; (void)size_hint; (void)reclaim;
    if (status) *status = ESHKOL_RH_OK;
    int slot = -1;
    for (int i = 0; i < VM_RH_MAX_HANDLES; ++i) {
        if (!vm_rh_slots[i].in_use) { slot = i; break; }
    }
    if (slot < 0) {
        if (status) *status = ESHKOL_RH_ERR_TOO_MANY;
        return 0;
    }
    if (vm_rh_slots[slot].generation == 0) vm_rh_slots[slot].generation = 1;
    vm_rh_slots[slot].open_seq = ++vm_rh_seq;
    vm_rh_slots[slot].in_use = 1;
    return (int64_t)((vm_rh_slots[slot].generation << VM_RH_SLOT_BITS) |
                     (uint64_t)(slot + 1));
}

int eshkol_region_handle_close(int64_t token, void* vals, uint64_t n) {
    /* Nothing is reclaimed, so every kept value is already where it will stay. */
    (void)vals; (void)n;
    const int slot = vm_rh_decode(token);
    /* Double-close, use-after-close and a fabricated integer: one clean status. */
    if (slot < 0) return ESHKOL_RH_ERR_STALE;
    /* An out-of-order close CASCADES: closing an outer handle retires every
     * handle opened after it.  The reclaiming path reads that ordering off the
     * region stack; with no region stack, the monotonic open sequence is it. */
    const uint64_t seq = vm_rh_slots[slot].open_seq;
    for (int i = 0; i < VM_RH_MAX_HANDLES; ++i) {
        if (vm_rh_slots[i].in_use && vm_rh_slots[i].open_seq >= seq) vm_rh_retire(i);
    }
    return ESHKOL_RH_OK;
}

int eshkol_region_handle_live(int64_t token) {
    return vm_rh_decode(token) >= 0 ? 1 : 0;
}

uint64_t eshkol_region_handle_seq_mark(void) {
    return vm_rh_seq;
}

void eshkol_region_handle_seq_unwind_to(uint64_t mark) {
    for (int i = 0; i < VM_RH_MAX_HANDLES; ++i) {
        if (vm_rh_slots[i].in_use && vm_rh_slots[i].open_seq > mark) vm_rh_retire(i);
    }
}

/* Verbatim from runtime_regions.cpp: this text is what a `guard` around a
 * misused handle displays, so it is part of the compared output. */
const char* eshkol_region_handle_status_message(int status) {
    switch (status) {
        case 0:  return "region handle ok";
        case 1:  return "region-close: invalid or already-closed region handle";
        case 2:  return "region-close: region handle no longer names a live region";
        case 3:  return "region-open: too many open region handles — a region-close is missing";
        case 4:  return "region-open: region stack overflow — a region-close is missing";
        case 5:  return "region-open: failed to create region";
        default: return "region handle: unknown error";
    }
}
#else
extern int64_t eshkol_region_handle_open(const char* name, uint64_t size_hint,
                                         int reclaim, int* status);
extern int eshkol_region_handle_close(int64_t token, void* vals, uint64_t n);
extern int eshkol_region_handle_live(int64_t token);
extern const char* eshkol_region_handle_status_message(int status);
extern uint64_t eshkol_region_handle_seq_mark(void);
extern void eshkol_region_handle_seq_unwind_to(uint64_t mark);
#endif  /* ESHKOL_VM_WASM */

/* Heap pointer validation — prevent OOB heap access from untrusted values.
 * Used before any vm->heap.objects[val.as.ptr] dereference. */
#define VM_VALIDATE_HEAP(vm, val) \
    (is_valid_heap_ptr((vm), (val).as.ptr) ? \
     (vm)->heap.objects[(val).as.ptr] : \
     (fprintf(stderr, "HEAP ACCESS: invalid ptr %d (max %d)\n", \
              (val).as.ptr, (vm)->heap.next_free), \
      (vm)->error = 1, (HeapObject*)NULL))

/** @brief Allocate a cons pair of two raw int64 values (as INT_VALs). */
static Value vm_int_pair(VM* vm, int64_t car, int64_t cdr) {
    int32_t ptr = heap_alloc(&vm->heap);
    if (ptr < 0) {
        vm->error = 1;
        return NIL_VAL;
    }
    vm->heap.objects[ptr]->type = HEAP_CONS;
    vm->heap.objects[ptr]->cons.car = INT_VAL(car);
    vm->heap.objects[ptr]->cons.cdr = INT_VAL(cdr);
    return PAIR_VAL(ptr);
}

/** @brief Allocate a cons pair from two already-tagged Values. */
static Value vm_cons_value(VM* vm, Value car, Value cdr) {
    int32_t ptr = heap_alloc(&vm->heap);
    if (ptr < 0) {
        vm->error = 1;
        return NIL_VAL;
    }
    vm->heap.objects[ptr]->type = HEAP_CONS;
    vm->heap.objects[ptr]->cons.car = car;
    vm->heap.objects[ptr]->cons.cdr = cdr;
    return PAIR_VAL(ptr);
}

/** @brief Copy a C string (or explicit-length buffer) into a new heap VmString Value. */
static Value vm_string_value(VM* vm, const char* data, int64_t len) {
    if (!data) return NIL_VAL;
    if (len < 0) len = (int64_t)strlen(data);
    VmString* s = vm_string_new(&vm->heap.regions, data, len);
    if (!s) return NIL_VAL;
    int32_t ptr = heap_alloc(&vm->heap);
    if (ptr < 0) {
        vm->error = 1;
        return NIL_VAL;
    }
    vm->heap.objects[ptr]->type = HEAP_STRING;
    vm->heap.objects[ptr]->opaque.ptr = s;
    return (Value){.type = VAL_STRING, .as.ptr = ptr};
}

#if defined(ESHKOL_VM_WASM)
#define VM_GUEST_LOOP_SLOT_BITS 5
#define VM_GUEST_LOOP_SLOT_MASK ((1 << VM_GUEST_LOOP_SLOT_BITS) - 1)
static int vm_guest_fd_valid(VM* vm, int fd) {
    return vm && fd >= 0 && fd < VM_GUEST_FD_MAX && vm->guest_fds[fd].open;
}
static int vm_guest_fd_alloc(VM* vm) {
    for (int i = 0; i < VM_GUEST_FD_MAX; ++i)
        if (!vm->guest_fds[i].open) return i;
    return -1;
}
static int vm_guest_loop_valid(VM* vm, int handle) {
    const int slot = handle & VM_GUEST_LOOP_SLOT_MASK;
    const uint32_t generation = (uint32_t)handle >> VM_GUEST_LOOP_SLOT_BITS;
    return vm && handle > 0 && slot > 0 && slot <= VM_GUEST_LOOP_MAX &&
           vm->guest_loops[slot - 1].open &&
           vm->guest_loops[slot - 1].generation == generation;
}
static void vm_guest_loop_forget_fd(VM* vm, int fd) {
    if (!vm || fd < 0) return;
    for (int li = 0; li < VM_GUEST_LOOP_MAX; ++li) {
        VmGuestLoop* loop = &vm->guest_loops[li];
        if (!loop->open) continue;
        for (int i = 0; i < loop->n_fds; ++i) {
            if (loop->fds[i] != fd) continue;
            loop->fds[i] = loop->fds[--loop->n_fds];
            loop->events[i] = loop->events[loop->n_fds];
            --i;
        }
    }
}
static Value vm_guest_ready_list(VM* vm, VmGuestLoop* loop) {
    Value result = NIL_VAL;
    for (int i = loop->n_fds - 1; i >= 0; --i) {
        int fd = loop->fds[i], events = loop->events[i], ready = 0;
        if (!vm_guest_fd_valid(vm, fd)) continue;
        VmGuestFd* g = &vm->guest_fds[fd];
        if (g->writable && (events & 2) && g->len < sizeof(g->data)) ready |= 2;
        if (!g->writable && (events & 1)) {
            size_t buffered = g->len;
            /* Keep readiness tied to the shared pipe identity as well as the
             * endpoint slot; this remains correct if a future allocator
             * recycles one endpoint after its peer is closed. */
            for (int j = 0; j < VM_GUEST_FD_MAX; ++j)
                if (vm->guest_fds[j].open && !vm->guest_fds[j].writable &&
                    vm->guest_fds[j].pipe == g->pipe && vm->guest_fds[j].len > buffered)
                    buffered = vm->guest_fds[j].len;
            if (buffered > 0) ready |= 1;
            if (g->peer < 0 || !vm_guest_fd_valid(vm, g->peer)) ready |= 4;
        }
        if (ready) result = vm_cons_value(vm,
            vm_cons_value(vm, INT_VAL(fd), INT_VAL(ready)), result);
    }
    return result;
}
#endif

/** Build a string from a Scheme character list using the shared UTF-8 encoder.
 * The explicit byte length retained by VmString is necessary for U+0000, and
 * the encoder maps invalid scalar values to U+FFFD. */
static Value vm_list_to_string_value(VM* vm, Value lst) {
    int len = 0;
    Value cur = lst;
    /* A finite heap bounds the traversal and prevents a cyclic list looping. */
    int limit = vm->heap.next_free;
    while (cur.type == VAL_PAIR && len < limit &&
           is_valid_heap_ptr(vm, cur.as.ptr)) {
        len++;
        cur = vm->heap.objects[cur.as.ptr]->cons.cdr;
    }

    int* cps = len ? (int*)vm_alloc(&vm->heap.regions, (size_t)len * sizeof(int)) : NULL;
    if (len && !cps) return NIL_VAL;
    cur = lst;
    for (int i = 0; i < len; i++) {
        cps[i] = (int)as_number(vm->heap.objects[cur.as.ptr]->cons.car);
        cur = vm->heap.objects[cur.as.ptr]->cons.cdr;
    }

    VmString* s = vm_string_from_list(&vm->heap.regions, cps, len);
    if (!s) return NIL_VAL;
    int32_t ptr = heap_alloc(&vm->heap);
    if (ptr < 0) {
        vm->error = 1;
        return NIL_VAL;
    }
    vm->heap.objects[ptr]->type = HEAP_STRING;
    vm->heap.objects[ptr]->opaque.ptr = s;
    return (Value){.type = VAL_STRING, .as.ptr = ptr};
}

/** @brief Build a `(key . value)` pair for use as one entry of an association list. */
static Value vm_alist_entry(VM* vm, const char* key, Value value) {
    return vm_cons_value(vm, vm_string_value(vm, key, -1), value);
}

/** @brief Extract a process id from a process handle Value, which may be a raw
 *         number or a `(pid . fd)` pair as used by PTY-backed subprocesses. */
static int64_t vm_process_pid_from_value(VM* vm, Value value) {
    if (value.type == VAL_PAIR && is_valid_heap_ptr(vm, value.as.ptr)) {
        HeapObject* obj = vm->heap.objects[value.as.ptr];
        if (obj && obj->type == HEAP_CONS)
            return (int64_t)as_number(obj->cons.car);
    }
    return (int64_t)as_number(value);
}

/** @brief Extract a file descriptor from a process handle Value: prefers the
 *         `(pid . fd)` pair form, otherwise looks up the fd by pid in the
 *         VM's tracked PTY handle table, falling back to the raw number. */
static int vm_process_fd_from_value(VM* vm, Value value) {
    if (value.type == VAL_PAIR && is_valid_heap_ptr(vm, value.as.ptr)) {
        HeapObject* obj = vm->heap.objects[value.as.ptr];
        if (obj && obj->type == HEAP_CONS)
            return (int)as_number(obj->cons.cdr);
    }

    int64_t pid_or_fd = (int64_t)as_number(value);
    for (int i = 0; i < vm->n_pty_handles; i++) {
        if (vm->pty_handles[i].pid == pid_or_fd)
            return vm->pty_handles[i].fd;
    }
    return (int)pid_or_fd;
}

/** @brief Record (or update) the fd associated with a spawned PTY process's pid
 *         in the VM's fixed-size pty_handles table, so it can later be resolved
 *         back to a file descriptor by vm_process_fd_from_value(). */
static void vm_process_track_pty(VM* vm, int64_t pid, int fd) {
    if (!vm || pid <= 0 || fd < 0) return;
    for (int i = 0; i < vm->n_pty_handles; i++) {
        if (vm->pty_handles[i].pid == pid) {
            vm->pty_handles[i].fd = fd;
            return;
        }
    }
    if (vm->n_pty_handles < (int)(sizeof(vm->pty_handles) / sizeof(vm->pty_handles[0]))) {
        vm->pty_handles[vm->n_pty_handles].pid = pid;
        vm->pty_handles[vm->n_pty_handles].fd = fd;
        vm->n_pty_handles++;
    }
}

/** @brief Remove a pid's entry from the PTY handle table (swap-with-last), optionally
 *         closing its fd first. No-op on POSIX-less builds beyond bookkeeping. */
static void vm_process_forget_pty(VM* vm, int64_t pid, int close_fd) {
    if (!vm || pid <= 0) return;
    for (int i = 0; i < vm->n_pty_handles; i++) {
        if (vm->pty_handles[i].pid == pid) {
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
            if (close_fd && vm->pty_handles[i].fd >= 0) close(vm->pty_handles[i].fd);
#else
            (void)close_fd;
#endif
            vm->pty_handles[i] = vm->pty_handles[vm->n_pty_handles - 1];
            vm->n_pty_handles--;
            return;
        }
    }
}

/** @brief Safely unwrap a heap-backed string or symbol spelling.
 *
 * Symbols and strings have distinct Scheme value tags, but intentionally
 * share the immutable VmString byte representation.  Existing hosted APIs
 * that historically accepted the VM's old string-as-symbol representation
 * therefore remain source-compatible while `string?`, `symbol?`, and
 * `write` can now distinguish the language types correctly.
 */
static VmString* vm_value_as_string(VM* vm, Value value) {
    if (!vm || (value.type != VAL_STRING && value.type != VAL_SYMBOL) ||
        !is_valid_heap_ptr(vm, value.as.ptr))
        return NULL;
    HeapObject* obj = vm->heap.objects[value.as.ptr];
    if (!obj || obj->type != HEAP_STRING)
        return NULL;
    return (VmString*)obj->opaque.ptr;
}

/** Return a UTF-8 string view for either a Scheme string or character.
 * Character-accepting string helpers use this instead of collapsing VAL_CHAR
 * to NULL through vm_value_as_string().  The one-codepoint string is arena
 * owned, matching every other VM string temporary. */
static VmString* vm_value_as_string_or_char(VM* vm, Value value) {
    VmString* string_value = vm_value_as_string(vm, value);
    if (string_value || value.type != VAL_CHAR) return string_value;
    char utf8[4];
    int byte_len = vm_utf8_encode((int)value.as.i, utf8);
    return vm_string_new(&vm->heap.regions, utf8, byte_len);
}

/** @brief Safely unwrap a VAL_PORT Value to its underlying VmPort*, resolving the
 *         well-known stdin/stdout/stderr opaque pointers to the live singleton
 *         port objects (re-initializing them if needed). Returns NULL on any
 *         type/heap mismatch. */
static VmPort* vm_value_as_port(VM* vm, Value value) {
    if (!vm || value.type != VAL_PORT || !is_valid_heap_ptr(vm, value.as.ptr))
        return NULL;
    HeapObject* obj = vm->heap.objects[value.as.ptr];
    if (!obj || obj->type != HEAP_PORT || !obj->opaque.ptr)
        return NULL;

    void* opaque = obj->opaque.ptr;
    if (opaque == (void*)stdin) return vm_port_current_input();
    if (opaque == (void*)stdout) return vm_port_current_output();
    if (opaque == (void*)stderr) return vm_port_current_error();

    VmPort* port = (VmPort*)opaque;
    if (port == &vm_stdin_port || port == &vm_stdout_port || port == &vm_stderr_port)
        vm_io_init_std_ports();
    return port;
}

/** @brief Safely unwrap a VAL_BYTEVECTOR Value to its underlying VmBytevector*,
 *         or NULL if the value isn't a valid heap-backed bytevector. */
static VmBytevector* vm_value_as_bytevector(VM* vm, Value value) {
    if (!vm || value.type != VAL_BYTEVECTOR || !is_valid_heap_ptr(vm, value.as.ptr))
        return NULL;
    HeapObject* obj = vm->heap.objects[value.as.ptr];
    if (!obj || obj->type != HEAP_BYTEVECTOR)
        return NULL;
    return (VmBytevector*)obj->opaque.ptr;
}

typedef int32_t (*VmCompressionAllocFn)(const char*, int32_t, int32_t,
                                        char**, int32_t*);
typedef void (*VmCompressionFreeFn)(void*);
typedef int (*VmSqliteExecFn)(int64_t, const char*);
typedef int64_t (*VmSqliteLastInsertIdFn)(int64_t);
typedef int (*VmSqliteChangesFn)(int64_t);

#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
static volatile sig_atomic_t vm_last_signal = 0;
static volatile sig_atomic_t vm_signal_count = 0;

/** @brief POSIX signal handler: async-signal-safe — just latches the signal
 *         number and bumps a counter for later polling by VM opcodes. */
static void vm_signal_handler(int sig) {
    vm_last_signal = sig;
    vm_signal_count++;
}
#endif

/** @brief True if stdout is attached to a terminal (always false on WASM/Windows). */
static int vm_term_stdout_is_tty(void) {
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
    return isatty(STDOUT_FILENO);
#else
    return 0;
#endif
}

/** @brief True if stdin is attached to a terminal (always false on WASM/Windows). */
static int vm_term_stdin_is_tty(void) {
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
    return isatty(STDIN_FILENO);
#else
    return 0;
#endif
}

/** @brief Write a raw string straight to stdout, but only if stdout is a tty
 *         (used for control/escape sequences that would corrupt piped output). */
static void vm_term_write_tty(const char* s) {
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
    if (s && vm_term_stdout_is_tty()) {
        fputs(s, stdout);
        fflush(stdout);
    }
#else
    (void)s;
#endif
}

/** @brief printf-style two-int formatted write to stdout, gated on tty detection
 *         like vm_term_write_tty(). */
static void vm_term_printf_tty(const char* fmt, int a, int b) {
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
    if (fmt && vm_term_stdout_is_tty()) {
        printf(fmt, a, b);
        fflush(stdout);
    }
#else
    (void)fmt; (void)a; (void)b;
#endif
}

/** @brief Stat `path` and report existence, modification time (nanoseconds),
 *         and size — used to detect file-watch changes by comparing snapshots
 *         over time. All output params are zeroed first; no-op on WASM. */
static void vm_file_watch_signature(const char* path, int* exists, int64_t* mtime_ns, int64_t* size) {
    if (exists) *exists = 0;
    if (mtime_ns) *mtime_ns = 0;
    if (size) *size = 0;
    if (!path || !*path) return;
#if defined(_WIN32) && !defined(ESHKOL_VM_WASM)
    struct _stat64 st;
    if (_stat64(path, &st) == 0) {
        if (exists) *exists = 1;
        if (mtime_ns) *mtime_ns = (int64_t)st.st_mtime * 1000000000LL;
        if (size) *size = (int64_t)st.st_size;
    }
#elif !defined(ESHKOL_VM_WASM)
    struct stat st;
    if (stat(path, &st) == 0) {
        if (exists) *exists = 1;
#ifdef __APPLE__
        if (mtime_ns) *mtime_ns = (int64_t)st.st_mtimespec.tv_sec * 1000000000LL +
                                  (int64_t)st.st_mtimespec.tv_nsec;
#else
        if (mtime_ns) *mtime_ns = (int64_t)st.st_mtim.tv_sec * 1000000000LL +
                                  (int64_t)st.st_mtim.tv_nsec;
#endif
        if (size) *size = (int64_t)st.st_size;
    }
#endif
}

/** @brief Allocate a free slot in the VM's fixed-size fs_watchers table and
 *         record `path`'s initial existence/mtime/size signature so future
 *         polls can detect changes. Returns the slot index, or -1 if no
 *         slot is free or the path is invalid. */
static int vm_file_watch_start(VM* vm, const char* path, int recursive) {
    if (!vm || !path || !*path) return -1;
    int slot = -1;
    for (int i = 1; i < (int)(sizeof(vm->fs_watchers) / sizeof(vm->fs_watchers[0])); i++) {
        if (!vm->fs_watchers[i].active) {
            slot = i;
            break;
        }
    }
    if (slot < 0) return -1;

    int exists = 0;
    int64_t mtime_ns = 0;
    int64_t size = 0;
    vm_file_watch_signature(path, &exists, &mtime_ns, &size);
    vm->fs_watchers[slot].active = 1;
    vm->fs_watchers[slot].recursive = recursive ? 1 : 0;
    vm->fs_watchers[slot].exists = exists;
    vm->fs_watchers[slot].mtime_ns = mtime_ns;
    vm->fs_watchers[slot].size = size;
    snprintf(vm->fs_watchers[slot].path, sizeof(vm->fs_watchers[slot].path), "%s", path);
    return slot;
}

/** @brief Resolve an executable name to its full path: on Windows via
 *         SearchPathA, on POSIX by checking for a literal slash (direct
 *         access() check) or scanning $PATH for an executable match.
 *         Returns #f if not found (and always #f on WASM). */
static Value vm_executable_path_value(VM* vm, const char* name) {
    if (!vm || !name || !*name) return BOOL_VAL(0);
#if defined(ESHKOL_VM_WASM)
    (void)name;
    return BOOL_VAL(0);
#elif defined(_WIN32)
    char result[MAX_PATH];
    DWORD n = SearchPathA(NULL, name, ".exe", MAX_PATH, result, NULL);
    if (n > 0 && n < MAX_PATH) return vm_string_value(vm, result, (int64_t)n);
    n = SearchPathA(NULL, name, NULL, MAX_PATH, result, NULL);
    if (n > 0 && n < MAX_PATH) return vm_string_value(vm, result, (int64_t)n);
    return BOOL_VAL(0);
#else
    if (strchr(name, '/')) {
        if (access(name, X_OK) == 0) return vm_string_value(vm, name, -1);
        return BOOL_VAL(0);
    }

    const char* path_env = getenv("PATH");
    if (!path_env || !*path_env) return BOOL_VAL(0);
    char* path_copy = strdup(path_env);
    if (!path_copy) return BOOL_VAL(0);
    Value result = BOOL_VAL(0);
    char* save = NULL;
    for (char* dir = strtok_r(path_copy, ":", &save); dir; dir = strtok_r(NULL, ":", &save)) {
        if (!*dir) dir = ".";
        char full[4096];
        int n = snprintf(full, sizeof(full), "%s/%s", dir, name);
        if (n > 0 && n < (int)sizeof(full) && access(full, X_OK) == 0) {
            result = vm_string_value(vm, full, n);
            break;
        }
    }
    free(path_copy);
    return result;
#endif
}

/** @brief Portable monotonic clock in milliseconds (CLOCK_MONOTONIC on POSIX,
 *         GetTickCount64 on Windows, always 0 on WASM). */
static int64_t vm_monotonic_time_ms(void) {
#if defined(ESHKOL_VM_WASM)
    return (int64_t)emscripten_get_now();
#elif defined(_WIN32)
    return (int64_t)GetTickCount64();
#else
    struct timespec ts;
#ifdef CLOCK_MONOTONIC
    if (clock_gettime(CLOCK_MONOTONIC, &ts) == 0)
        return (int64_t)ts.tv_sec * 1000 + (int64_t)ts.tv_nsec / 1000000;
#endif
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return (int64_t)tv.tv_sec * 1000 + (int64_t)tv.tv_usec / 1000;
#endif
}

/** @brief Return the platform temp directory: GetTempPathA on Windows (falling
 *         back to %TEMP%), or the first of $TMPDIR/$TMP/$TEMP/"/tmp" on POSIX. */
static const char* vm_temp_directory_path(void) {
#if defined(_WIN32)
    static char buf[MAX_PATH];
    DWORD n = GetTempPathA(MAX_PATH, buf);
    if (n > 0 && n < MAX_PATH) {
        while (n > 1 && (buf[n - 1] == '\\' || buf[n - 1] == '/')) buf[--n] = '\0';
        return buf;
    }
    const char* tmp = getenv("TEMP");
    if (tmp && *tmp) return tmp;
    return ".";
#else
    const char* tmp = getenv("TMPDIR");
    if (!tmp || !*tmp) tmp = getenv("TMP");
    if (!tmp || !*tmp) tmp = getenv("TEMP");
    if (!tmp || !*tmp) tmp = "/tmp";
    return tmp;
#endif
}

/** @brief Register a new sleep-inhibitor handle in the VM's fixed-size table
 *         and, on Windows, call SetThreadExecutionState to actually prevent
 *         system/display sleep. Returns a positive handle, or 0 if the table
 *         is full. */
static int64_t vm_prevent_sleep_start(VM* vm) {
    if (!vm) return 0;
    int slot = -1;
    for (int i = 1; i < (int)(sizeof(vm->sleep_inhibitors) / sizeof(vm->sleep_inhibitors[0])); i++) {
        if (!vm->sleep_inhibitors[i].active) {
            slot = i;
            break;
        }
    }
    if (slot < 0) return 0;
    if (vm->next_sleep_inhibitor <= 0) vm->next_sleep_inhibitor = 1;
    int64_t handle = vm->next_sleep_inhibitor++;
    vm->sleep_inhibitors[slot].active = 1;
    vm->sleep_inhibitors[slot].handle = handle;
#if defined(_WIN32) && !defined(ESHKOL_VM_WASM)
    SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED);
#endif
    return handle;
}

/** @brief Release a sleep-inhibitor handle previously returned by
 *         vm_prevent_sleep_start(); on Windows, restores normal sleep once no
 *         inhibitors remain active. Returns 1 if the handle was found. */
static int vm_prevent_sleep_stop(VM* vm, int64_t handle) {
    if (!vm || handle <= 0) return 0;
    for (int i = 1; i < (int)(sizeof(vm->sleep_inhibitors) / sizeof(vm->sleep_inhibitors[0])); i++) {
        if (vm->sleep_inhibitors[i].active && vm->sleep_inhibitors[i].handle == handle) {
            memset(&vm->sleep_inhibitors[i], 0, sizeof(vm->sleep_inhibitors[i]));
#if defined(_WIN32) && !defined(ESHKOL_VM_WASM)
            int still_active = 0;
            for (int j = 1; j < (int)(sizeof(vm->sleep_inhibitors) / sizeof(vm->sleep_inhibitors[0])); j++)
                if (vm->sleep_inhibitors[j].active) still_active = 1;
            if (!still_active) SetThreadExecutionState(ES_CONTINUOUS);
#endif
            return 1;
        }
    }
    return 0;
}

/** @brief Return the byte length of the ANSI/C1 escape sequence starting at
 *         `s[pos]` (CSI, OSC, DCS/APC/PM/SOS, or a 2-3 byte ESC-prefixed
 *         sequence), or 0 if `s[pos]` doesn't begin an escape sequence.
 *         Used to skip over escapes when measuring or stripping display text. */
static int vm_ansi_escape_len(const char* s, int len, int pos) {
    if (!s || pos < 0 || pos >= len) return 0;
    unsigned char c = (unsigned char)s[pos];

    if (c == 0x9B) { /* C1 CSI */
        int i = pos + 1;
        while (i < len) {
            unsigned char ch = (unsigned char)s[i++];
            if (ch >= 0x40 && ch <= 0x7E) return i - pos;
        }
        return len - pos;
    }
    if (c == 0x9D) { /* C1 OSC */
        int i = pos + 1;
        while (i < len) {
            unsigned char ch = (unsigned char)s[i];
            if (ch == 0x07) return i + 1 - pos;
            if (ch == 0x1B && i + 1 < len && s[i + 1] == '\\') return i + 2 - pos;
            i++;
        }
        return len - pos;
    }
    if (c != 0x1B) return 0;
    if (pos + 1 >= len) return 1;

    unsigned char next = (unsigned char)s[pos + 1];
    if (next == '[') { /* CSI */
        int i = pos + 2;
        while (i < len) {
            unsigned char ch = (unsigned char)s[i++];
            if (ch >= 0x40 && ch <= 0x7E) return i - pos;
        }
        return len - pos;
    }
    if (next == ']' || next == 'P' || next == '^' || next == '_' || next == 'X') {
        int i = pos + 2;
        while (i < len) {
            unsigned char ch = (unsigned char)s[i];
            if (ch == 0x07) return i + 1 - pos;
            if (ch == 0x1B && i + 1 < len && s[i + 1] == '\\') return i + 2 - pos;
            i++;
        }
        return len - pos;
    }
    if (strchr("()*+-./", next)) return (pos + 2 < len) ? 3 : 2;
    return 2;
}

/** @brief True if Unicode codepoint `cp` renders as double-width in a terminal
 *         (CJK ideographs, Hangul, fullwidth forms, most emoji, etc). */
static int vm_display_is_wide_char(uint32_t cp) {
    if (cp >= 0x4E00 && cp <= 0x9FFF) return 1;
    if (cp >= 0x3400 && cp <= 0x4DBF) return 1;
    if (cp >= 0x20000 && cp <= 0x2A6DF) return 1;
    if (cp >= 0xF900 && cp <= 0xFAFF) return 1;
    if (cp >= 0xAC00 && cp <= 0xD7AF) return 1;
    if (cp >= 0xFF01 && cp <= 0xFF60) return 1;
    if (cp >= 0xFFE0 && cp <= 0xFFE6) return 1;
    if (cp >= 0x2E80 && cp <= 0x303E) return 1;
    if (cp >= 0x3040 && cp <= 0x30FF) return 1;
    if (cp >= 0x31F0 && cp <= 0x31FF) return 1;
    if (cp >= 0x1F300 && cp <= 0x1F9FF) return 1;
    if (cp >= 0x1FA00 && cp <= 0x1FAFF) return 1;
    if (cp >= 0x2600 && cp <= 0x27BF) return 1;
    return 0;
}

/** @brief True if Unicode codepoint `cp` is zero-width for display purposes
 *         (combining marks, variation selectors, joiners/format chars). */
static int vm_display_is_zero_width(uint32_t cp) {
    if (cp >= 0x0300 && cp <= 0x036F) return 1;
    if (cp >= 0x1AB0 && cp <= 0x1AFF) return 1;
    if (cp >= 0x1DC0 && cp <= 0x1DFF) return 1;
    if (cp >= 0x20D0 && cp <= 0x20FF) return 1;
    if (cp >= 0xFE20 && cp <= 0xFE2F) return 1;
    if (cp == 0x200B || cp == 0x200C || cp == 0x200D ||
        cp == 0x200E || cp == 0x200F || cp == 0xFEFF) return 1;
    if (cp >= 0xFE00 && cp <= 0xFE0F) return 1;
    if (cp >= 0xE0100 && cp <= 0xE01EF) return 1;
    return 0;
}

/** @brief Compute the terminal display width (in columns) of a UTF-8 byte
 *         buffer, decoding codepoints and skipping ANSI escapes, zero-width
 *         combining marks (counted as 0), and counting wide CJK/emoji
 *         codepoints as 2 columns. */
static int64_t vm_string_display_width_bytes(const char* data, int len) {
    if (!data || len <= 0) return 0;
    int64_t width = 0;
    int pos = 0;
    while (pos < len) {
        int skip = vm_ansi_escape_len(data, len, pos);
        if (skip > 0) {
            pos += skip;
            continue;
        }
        int before = pos;
        int cp = vm_utf8_decode(data, len, &pos);
        if (pos <= before) pos = before + 1;
        if (vm_display_is_zero_width((uint32_t)cp)) continue;
        width += vm_display_is_wide_char((uint32_t)cp) ? 2 : 1;
    }
    return width;
}

/** @brief Find the byte length of the longest prefix of a UTF-8 buffer whose
 *         display width (per vm_string_display_width_bytes rules) does not
 *         exceed `max_cols`. Used to truncate strings at a column budget. */
static int vm_display_prefix_byte_len(const char* data, int len, int64_t max_cols) {
    if (!data || len <= 0 || max_cols < 0) return 0;
    int64_t width = 0;
    int pos = 0;
    int end = 0;
    while (pos < len) {
        int skip = vm_ansi_escape_len(data, len, pos);
        if (skip > 0) {
            pos += skip;
            end = pos;
            continue;
        }
        int before = pos;
        int cp = vm_utf8_decode(data, len, &pos);
        if (pos <= before) pos = before + 1;
        int char_width = 0;
        if (!vm_display_is_zero_width((uint32_t)cp))
            char_width = vm_display_is_wide_char((uint32_t)cp) ? 2 : 1;
        if (width + char_width > max_cols) break;
        width += char_width;
        end = pos;
    }
    return end;
}

/** @brief Return a copy of `input` with all ANSI/C1 escape sequences removed. */
static Value vm_ansi_strip_value(VM* vm, VmString* input) {
    if (!vm || !input || !input->data) return BOOL_VAL(0);
    int len = input->byte_len;
    char* out = (char*)malloc((size_t)len + 1);
    if (!out) return BOOL_VAL(0);

    int i = 0;
    int j = 0;
    while (i < len) {
        int skip = vm_ansi_escape_len(input->data, len, i);
        if (skip > 0) {
            i += skip;
            continue;
        }
        out[j++] = input->data[i++];
    }
    out[j] = '\0';
    Value result = vm_string_value(vm, out, j);
    free(out);
    return result;
}

/** @brief Truncate `input` to at most `max_cols` display columns, appending
 *         `suffix` (e.g. an ellipsis) when truncation occurs. If `suffix`
 *         alone is wider than `max_cols`, only a prefix of the suffix is used.
 *         Returns `input` unchanged if it already fits. */
static Value vm_string_truncate_display_value(VM* vm,
                                              VmString* input,
                                              int64_t max_cols,
                                              VmString* suffix) {
    if (!vm || !input || !input->data) return vm_string_value(vm, "", 0);
    if (max_cols < 0) max_cols = 0;

    int64_t full_width = vm_string_display_width_bytes(input->data, input->byte_len);
    if (full_width <= max_cols)
        return vm_string_value(vm, input->data, input->byte_len);

    const char* suffix_data = (suffix && suffix->data) ? suffix->data : "";
    int suffix_len = (suffix && suffix->data) ? suffix->byte_len : 0;
    int64_t suffix_width = vm_string_display_width_bytes(suffix_data, suffix_len);

    int prefix_len = 0;
    int append_suffix_len = suffix_len;
    if (suffix_width <= max_cols) {
        prefix_len = vm_display_prefix_byte_len(input->data, input->byte_len,
                                                max_cols - suffix_width);
    } else {
        append_suffix_len = vm_display_prefix_byte_len(suffix_data, suffix_len, max_cols);
    }

    size_t out_len = (size_t)prefix_len + (size_t)append_suffix_len;
    char* out = (char*)malloc(out_len + 1);
    if (!out) return BOOL_VAL(0);
    if (prefix_len > 0) memcpy(out, input->data, (size_t)prefix_len);
    if (append_suffix_len > 0)
        memcpy(out + prefix_len, suffix_data, (size_t)append_suffix_len);
    out[out_len] = '\0';
    Value result = vm_string_value(vm, out, (int64_t)out_len);
    free(out);
    return result;
}

/** @brief True if `c` is an RFC 3986 URL-unreserved character (alnum, `-_.~`)
 *         that does not need percent-encoding. */
static int vm_url_is_unreserved(unsigned char c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
           (c >= '0' && c <= '9') || c == '-' || c == '_' ||
           c == '.' || c == '~';
}

/** @brief Decode a single hex digit character to its 0-15 value, or -1 if not
 *         a hex digit. */
static int vm_url_hex_value(unsigned char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    return -1;
}

/** @brief Percent-encode `input` per RFC 3986 (unreserved chars pass through
 *         literally, everything else becomes `%XX`). */
static Value vm_url_encode_value(VM* vm, VmString* input) {
    if (!vm || !input || !input->data) return BOOL_VAL(0);
    static const char hex[] = "0123456789ABCDEF";
    size_t cap = (size_t)input->byte_len * 3 + 1;
    char* out = (char*)malloc(cap);
    if (!out) return BOOL_VAL(0);
    size_t pos = 0;
    for (int i = 0; i < input->byte_len; i++) {
        unsigned char c = (unsigned char)input->data[i];
        if (vm_url_is_unreserved(c)) {
            out[pos++] = (char)c;
        } else {
            out[pos++] = '%';
            out[pos++] = hex[(c >> 4) & 0x0F];
            out[pos++] = hex[c & 0x0F];
        }
    }
    out[pos] = '\0';
    Value result = vm_string_value(vm, out, (int64_t)pos);
    free(out);
    return result;
}

/** @brief Percent-decode `input` (`%XX` sequences and `+` as space, form-encoding style). */
static Value vm_url_decode_value(VM* vm, VmString* input) {
    if (!vm || !input || !input->data) return BOOL_VAL(0);
    char* out = (char*)malloc((size_t)input->byte_len + 1);
    if (!out) return BOOL_VAL(0);
    int pos = 0;
    for (int i = 0; i < input->byte_len; i++) {
        unsigned char c = (unsigned char)input->data[i];
        if (c == '%' && i + 2 < input->byte_len) {
            int hi = vm_url_hex_value((unsigned char)input->data[i + 1]);
            int lo = vm_url_hex_value((unsigned char)input->data[i + 2]);
            if (hi >= 0 && lo >= 0) {
                out[pos++] = (char)((hi << 4) | lo);
                i += 2;
                continue;
            }
        }
        out[pos++] = (c == '+') ? ' ' : (char)c;
    }
    out[pos] = '\0';
    Value result = vm_string_value(vm, out, pos);
    free(out);
    return result;
}

/** @brief Scan forward from `p` for the first URL authority-terminating
 *         character (`/`, `?`, or `#`), returning `end` if none is found. */
static const char* vm_find_url_sep(const char* p, const char* end) {
    while (p < end) {
        if (*p == '/' || *p == '?' || *p == '#') return p;
        p++;
    }
    return end;
}

/** @brief Compare a length-delimited byte span `p[0..len)` against a C string
 *         for exact equality. */
static int vm_span_eq_cstr(const char* p, int len, const char* s) {
    return p && s && len == (int)strlen(s) && memcmp(p, s, (size_t)len) == 0;
}

/** @brief Parse a `scheme://host[:port][/path][?query][#fragment]` URL into
 *         an association list of its components. Applies default ports for
 *         http/https when none is given. Returns #f for malformed input
 *         (missing scheme separator or empty authority/host). */
static Value vm_url_parse_value(VM* vm, VmString* input) {
    if (!vm || !input || !input->data || input->byte_len <= 0) return BOOL_VAL(0);
    const char* begin = input->data;
    const char* end = input->data + input->byte_len;
    const char* scheme_end = NULL;
    for (const char* p = begin; p + 2 < end; p++) {
        if (p[0] == ':' && p[1] == '/' && p[2] == '/') {
            scheme_end = p;
            break;
        }
    }
    if (!scheme_end || scheme_end == begin) return BOOL_VAL(0);

    const char* authority = scheme_end + 3;
    const char* authority_end = vm_find_url_sep(authority, end);
    if (authority == authority_end) return BOOL_VAL(0);

    const char* host_start = authority;
    const char* host_end = authority_end;
    int64_t port = 0;
    const char* colon = NULL;
    for (const char* p = authority_end; p > authority; p--) {
        if (*(p - 1) == ':') {
            colon = p - 1;
            break;
        }
    }
    if (colon && colon + 1 < authority_end) {
        int all_digits = 1;
        int64_t parsed = 0;
        for (const char* p = colon + 1; p < authority_end; p++) {
            if (!isdigit((unsigned char)*p)) { all_digits = 0; break; }
            parsed = parsed * 10 + (*p - '0');
            if (parsed > 65535) { all_digits = 0; break; }
        }
        if (all_digits) {
            host_end = colon;
            port = parsed;
        }
    }
    if (host_start == host_end) return BOOL_VAL(0);
    int scheme_len = (int)(scheme_end - begin);
    if (port == 0) {
        if (vm_span_eq_cstr(begin, scheme_len, "https")) port = 443;
        else if (vm_span_eq_cstr(begin, scheme_len, "http")) port = 80;
    }

    const char* path_start = authority_end;
    const char* path_end = authority_end;
    if (path_start < end && *path_start == '/') {
        path_end = path_start;
        while (path_end < end && *path_end != '?' && *path_end != '#') path_end++;
    }

    const char* query_start = NULL;
    const char* query_end = NULL;
    const char* fragment_start = NULL;
    for (const char* p = authority_end; p < end; p++) {
        if (*p == '?' && !query_start && !fragment_start) {
            query_start = p + 1;
            query_end = end;
        } else if (*p == '#') {
            fragment_start = p + 1;
            if (query_start) query_end = p;
            break;
        }
    }

    Value result = NIL_VAL;
    if (fragment_start)
        result = vm_cons_value(vm, vm_alist_entry(vm, "fragment",
                              vm_string_value(vm, fragment_start, (int64_t)(end - fragment_start))), result);
    if (query_start)
        result = vm_cons_value(vm, vm_alist_entry(vm, "query",
                              vm_string_value(vm, query_start, (int64_t)(query_end - query_start))), result);
    if (path_start < end && *path_start == '/')
        result = vm_cons_value(vm, vm_alist_entry(vm, "path",
                              vm_string_value(vm, path_start, (int64_t)(path_end - path_start))), result);
    else
        result = vm_cons_value(vm, vm_alist_entry(vm, "path", vm_string_value(vm, "/", 1)), result);
    if (port > 0)
        result = vm_cons_value(vm, vm_alist_entry(vm, "port", INT_VAL(port)), result);
    result = vm_cons_value(vm, vm_alist_entry(vm, "host",
                          vm_string_value(vm, host_start, (int64_t)(host_end - host_start))), result);
    result = vm_cons_value(vm, vm_alist_entry(vm, "scheme",
                          vm_string_value(vm, begin, (int64_t)scheme_len)), result);
    return result;
}

/** @brief Extract a raw byte pointer and length from a Value that is either a
 *         string or a bytevector, for use by encoding/hashing routines that
 *         operate on either representation uniformly. Returns 0 if neither. */
static int vm_bytes_from_value(VM* vm, Value value, const unsigned char** data, int64_t* len) {
    VmString* s = vm_value_as_string(vm, value);
    if (s && s->data) {
        if (data) *data = (const unsigned char*)s->data;
        if (len) *len = s->byte_len;
        return 1;
    }
    VmBytevector* bv = vm_value_as_bytevector(vm, value);
    if (bv && bv->data) {
        if (data) *data = (const unsigned char*)bv->data;
        if (len) *len = bv->len;
        return 1;
    }
    return 0;
}

/** @brief Base64url-encode (RFC 4648 sec 5, unpadded) the bytes of a string
 *         or bytevector Value. */
static Value vm_base64url_encode_value(VM* vm, Value input) {
    static const char table[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    const unsigned char* data = NULL;
    int64_t len = 0;
    if (!vm_bytes_from_value(vm, input, &data, &len) || len < 0) return BOOL_VAL(0);
    size_t out_len = ((size_t)len / 3) * 4;
    if (len % 3 == 1) out_len += 2;
    else if (len % 3 == 2) out_len += 3;
    char* out = (char*)malloc(out_len + 1);
    if (!out) return BOOL_VAL(0);
    size_t pos = 0;
    int64_t i = 0;
    for (; i + 2 < len; i += 3) {
        unsigned int n = ((unsigned int)data[i] << 16) |
                         ((unsigned int)data[i + 1] << 8) |
                         (unsigned int)data[i + 2];
        out[pos++] = table[(n >> 18) & 63];
        out[pos++] = table[(n >> 12) & 63];
        out[pos++] = table[(n >> 6) & 63];
        out[pos++] = table[n & 63];
    }
    if (i < len) {
        unsigned int n = (unsigned int)data[i] << 16;
        if (i + 1 < len) n |= (unsigned int)data[i + 1] << 8;
        out[pos++] = table[(n >> 18) & 63];
        out[pos++] = table[(n >> 12) & 63];
        if (i + 1 < len) out[pos++] = table[(n >> 6) & 63];
    }
    out[pos] = '\0';
    Value result = vm_string_value(vm, out, (int64_t)pos);
    free(out);
    return result;
}

/** @brief Decode a single base64url alphabet character to its 0-63 value, or
 *         -1 if not part of the alphabet. */
static int vm_base64url_value(unsigned char c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '-') return 62;
    if (c == '_') return 63;
    return -1;
}

/** @brief Base64url-decode (RFC 4648 sec 5, tolerating trailing `=` padding)
 *         the bytes of a string or bytevector Value into a new string. */
static Value vm_base64url_decode_value(VM* vm, Value input) {
    const unsigned char* data = NULL;
    int64_t len = 0;
    if (!vm_bytes_from_value(vm, input, &data, &len) || len < 0) return BOOL_VAL(0);
    while (len > 0 && data[len - 1] == '=') len--;
    if ((len % 4) == 1) return BOOL_VAL(0);
    size_t out_cap = ((size_t)len * 6) / 8 + 1;
    char* out = (char*)malloc(out_cap);
    if (!out) return BOOL_VAL(0);
    int acc = 0;
    int bits = 0;
    size_t pos = 0;
    for (int64_t i = 0; i < len; i++) {
        int v = vm_base64url_value(data[i]);
        if (v < 0) {
            free(out);
            return BOOL_VAL(0);
        }
        acc = (acc << 6) | v;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out[pos++] = (char)((acc >> bits) & 0xFF);
        }
    }
    out[pos] = '\0';
    Value result = vm_string_value(vm, out, (int64_t)pos);
    free(out);
    return result;
}

/** @brief Base64-encode bytes using the padded RFC 4648 section 4 alphabet. */
static Value vm_base64_encode_value(VM* vm, Value input) {
    static const char table[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    const unsigned char* data = NULL;
    int64_t len = 0;
    if (!vm_bytes_from_value(vm, input, &data, &len) || len < 0)
        return BOOL_VAL(0);
    const size_t groups = ((size_t)len + 2u) / 3u;
    if (groups > (SIZE_MAX - 1u) / 4u)
        return BOOL_VAL(0);

    size_t out_len = 4u * groups;
    char* out = (char*)malloc(out_len + 1u);
    if (!out) return BOOL_VAL(0);

    size_t pos = 0;
    int64_t i = 0;
    while (i + 2 < len) {
        uint32_t word = ((uint32_t)data[i] << 16) |
                        ((uint32_t)data[i + 1] << 8) |
                        (uint32_t)data[i + 2];
        out[pos++] = table[(word >> 18) & 63u];
        out[pos++] = table[(word >> 12) & 63u];
        out[pos++] = table[(word >> 6) & 63u];
        out[pos++] = table[word & 63u];
        i += 3;
    }
    if (i < len) {
        uint32_t word = (uint32_t)data[i] << 16;
        const int have_second = (i + 1 < len);
        if (have_second) word |= (uint32_t)data[i + 1] << 8;
        out[pos++] = table[(word >> 18) & 63u];
        out[pos++] = table[(word >> 12) & 63u];
        out[pos++] = have_second ? table[(word >> 6) & 63u] : '=';
        out[pos++] = '=';
    }
    out[pos] = '\0';
    Value result = vm_string_value(vm, out, (int64_t)pos);
    free(out);
    return result;
}

/** @brief Decode one RFC 4648 section 4 alphabet character. */
static int vm_base64_value(unsigned char c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
}

/** @brief Strictly decode padded RFC 4648 section 4 Base64 into a string.
 *
 * Rejects misplaced padding and non-canonical non-zero trailing bits rather
 * than accepting multiple encodings of the same byte sequence. */
static Value vm_base64_decode_value(VM* vm, Value input) {
    const unsigned char* data = NULL;
    int64_t len = 0;
    if (!vm_bytes_from_value(vm, input, &data, &len) || len < 0)
        return BOOL_VAL(0);
    if (len == 0) return vm_string_value(vm, "", 0);
    if ((len % 4) != 0) return BOOL_VAL(0);

    int padding = 0;
    if (data[len - 1] == '=') padding++;
    if (len >= 2 && data[len - 2] == '=') padding++;
    for (int64_t i = 0; i < len - padding; ++i) {
        if (data[i] == '=' || vm_base64_value(data[i]) < 0)
            return BOOL_VAL(0);
    }
    for (int64_t i = len - padding; i < len; ++i) {
        if (data[i] != '=') return BOOL_VAL(0);
    }

    size_t out_len = ((size_t)len / 4u) * 3u - (size_t)padding;
    char* out = (char*)malloc(out_len + 1u);
    if (!out) return BOOL_VAL(0);
    size_t pos = 0;

    for (int64_t i = 0; i < len; i += 4) {
        const int last = (i + 4 == len);
        int a = vm_base64_value(data[i]);
        int b = vm_base64_value(data[i + 1]);
        int c = data[i + 2] == '=' ? 0 : vm_base64_value(data[i + 2]);
        int d = data[i + 3] == '=' ? 0 : vm_base64_value(data[i + 3]);
        if (a < 0 || b < 0 || c < 0 || d < 0 ||
            (!last && (data[i + 2] == '=' || data[i + 3] == '='))) {
            free(out);
            return BOOL_VAL(0);
        }
        if (last && padding == 2 && (b & 0x0f) != 0) {
            free(out);
            return BOOL_VAL(0);
        }
        if (last && padding == 1 && (c & 0x03) != 0) {
            free(out);
            return BOOL_VAL(0);
        }

        uint32_t word = ((uint32_t)a << 18) | ((uint32_t)b << 12) |
                        ((uint32_t)c << 6) | (uint32_t)d;
        if (pos < out_len) out[pos++] = (char)((word >> 16) & 0xffu);
        if (pos < out_len) out[pos++] = (char)((word >> 8) & 0xffu);
        if (pos < out_len) out[pos++] = (char)(word & 0xffu);
    }
    out[pos] = '\0';
    Value result = vm_string_value(vm, out, (int64_t)pos);
    free(out);
    return result;
}

/** @brief Fill `out` with `len` bytes from the operating system's
 *         cryptographic source, the one source the VM draws unguessable
 *         values from. Returns 0 when that source cannot be read, which is a
 *         refusal rather than a weaker stream: the seeded generator behind
 *         `(random)` is for reproducible simulation and has no part here. */
static int vm_random_bytes(unsigned char* out, size_t len) {
    if (!out || len == 0) return 0;
#if defined(__EMSCRIPTEN__)
    /* A WASM host without the native core CSPRNG refuses rather than
     * substituting a stream a clock could have produced. */
    return 0;
#else
    return eshkol_random_bytes((char*)out, len) == 0;
#endif
}

/** @brief Generate a random RFC 4122 version-4 UUID string, using
 *         vm_random_bytes() and setting the version/variant bits per spec. */
static Value vm_uuid_v4_value(VM* vm) {
    unsigned char bytes[16];
    if (!vm_random_bytes(bytes, sizeof(bytes))) return BOOL_VAL(0);
    bytes[6] = (bytes[6] & 0x0F) | 0x40;
    bytes[8] = (bytes[8] & 0x3F) | 0x80;
    char buf[37];
    snprintf(buf, sizeof(buf),
             "%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x",
             bytes[0], bytes[1], bytes[2], bytes[3],
             bytes[4], bytes[5], bytes[6], bytes[7],
             bytes[8], bytes[9], bytes[10], bytes[11],
             bytes[12], bytes[13], bytes[14], bytes[15]);
    return vm_string_value(vm, buf, 36);
}

/** @brief Compare two string/bytevector Values for equality in constant time
 *         (branchless OR-accumulated XOR over the full max length), to avoid
 *         timing side channels when comparing secrets like tokens or MACs. */
static Value vm_constant_time_equal_value(VM* vm, Value a_val, Value b_val) {
    const unsigned char* a = NULL;
    const unsigned char* b = NULL;
    int64_t a_len = 0;
    int64_t b_len = 0;
    if (!vm_bytes_from_value(vm, a_val, &a, &a_len) ||
        !vm_bytes_from_value(vm, b_val, &b, &b_len))
        return BOOL_VAL(0);
    int64_t max_len = a_len > b_len ? a_len : b_len;
    volatile unsigned char diff = (unsigned char)(a_len ^ b_len);
    for (int64_t i = 0; i < max_len; i++) {
        unsigned char ac = i < a_len ? a[i] : 0;
        unsigned char bc = i < b_len ? b[i] : 0;
        diff |= (unsigned char)(ac ^ bc);
    }
    return BOOL_VAL(diff == 0);
}

typedef struct {
    uint32_t h[8];
    uint64_t bit_len;
    unsigned char buf[64];
    size_t buf_len;
} VmSha256;

/** @brief Right-rotate a 32-bit word by `n` bits (SHA-256 primitive). */
static uint32_t vm_sha256_rotr(uint32_t x, int n) {
    return (x >> n) | (x << (32 - n));
}

/** @brief Process one 64-byte block through the SHA-256 compression function,
 *         updating `ctx->h` in place (standard FIPS 180-4 message schedule
 *         and 64-round compression loop). */
static void vm_sha256_transform(VmSha256* ctx, const unsigned char block[64]) {
    static const uint32_t k[64] = {
        0x428a2f98U,0x71374491U,0xb5c0fbcfU,0xe9b5dba5U,0x3956c25bU,0x59f111f1U,0x923f82a4U,0xab1c5ed5U,
        0xd807aa98U,0x12835b01U,0x243185beU,0x550c7dc3U,0x72be5d74U,0x80deb1feU,0x9bdc06a7U,0xc19bf174U,
        0xe49b69c1U,0xefbe4786U,0x0fc19dc6U,0x240ca1ccU,0x2de92c6fU,0x4a7484aaU,0x5cb0a9dcU,0x76f988daU,
        0x983e5152U,0xa831c66dU,0xb00327c8U,0xbf597fc7U,0xc6e00bf3U,0xd5a79147U,0x06ca6351U,0x14292967U,
        0x27b70a85U,0x2e1b2138U,0x4d2c6dfcU,0x53380d13U,0x650a7354U,0x766a0abbU,0x81c2c92eU,0x92722c85U,
        0xa2bfe8a1U,0xa81a664bU,0xc24b8b70U,0xc76c51a3U,0xd192e819U,0xd6990624U,0xf40e3585U,0x106aa070U,
        0x19a4c116U,0x1e376c08U,0x2748774cU,0x34b0bcb5U,0x391c0cb3U,0x4ed8aa4aU,0x5b9cca4fU,0x682e6ff3U,
        0x748f82eeU,0x78a5636fU,0x84c87814U,0x8cc70208U,0x90befffaU,0xa4506cebU,0xbef9a3f7U,0xc67178f2U
    };
    uint32_t w[64];
    for (int i = 0; i < 16; i++) {
        w[i] = ((uint32_t)block[i * 4] << 24) |
               ((uint32_t)block[i * 4 + 1] << 16) |
               ((uint32_t)block[i * 4 + 2] << 8) |
               (uint32_t)block[i * 4 + 3];
    }
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = vm_sha256_rotr(w[i - 15], 7) ^ vm_sha256_rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = vm_sha256_rotr(w[i - 2], 17) ^ vm_sha256_rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = ctx->h[0], b = ctx->h[1], c = ctx->h[2], d = ctx->h[3];
    uint32_t e = ctx->h[4], f = ctx->h[5], g = ctx->h[6], h = ctx->h[7];
    for (int i = 0; i < 64; i++) {
        uint32_t S1 = vm_sha256_rotr(e, 6) ^ vm_sha256_rotr(e, 11) ^ vm_sha256_rotr(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t temp1 = h + S1 + ch + k[i] + w[i];
        uint32_t S0 = vm_sha256_rotr(a, 2) ^ vm_sha256_rotr(a, 13) ^ vm_sha256_rotr(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t temp2 = S0 + maj;
        h = g; g = f; f = e; e = d + temp1;
        d = c; c = b; b = a; a = temp1 + temp2;
    }
    ctx->h[0] += a; ctx->h[1] += b; ctx->h[2] += c; ctx->h[3] += d;
    ctx->h[4] += e; ctx->h[5] += f; ctx->h[6] += g; ctx->h[7] += h;
}

/** @brief Initialize a SHA-256 context with the standard FIPS 180-4 initial hash values. */
static void vm_sha256_init(VmSha256* ctx) {
    static const uint32_t init[8] = {
        0x6a09e667U,0xbb67ae85U,0x3c6ef372U,0xa54ff53aU,
        0x510e527fU,0x9b05688cU,0x1f83d9abU,0x5be0cd19U
    };
    memcpy(ctx->h, init, sizeof(init));
    ctx->bit_len = 0;
    ctx->buf_len = 0;
}

/** @brief Feed `len` bytes of `data` into a SHA-256 context, buffering
 *         partial blocks and transforming complete 64-byte blocks as they fill. */
static void vm_sha256_update(VmSha256* ctx, const unsigned char* data, size_t len) {
    ctx->bit_len += (uint64_t)len * 8U;
    while (len > 0) {
        size_t n = 64 - ctx->buf_len;
        if (n > len) n = len;
        memcpy(ctx->buf + ctx->buf_len, data, n);
        ctx->buf_len += n;
        data += n;
        len -= n;
        if (ctx->buf_len == 64) {
            vm_sha256_transform(ctx, ctx->buf);
            ctx->buf_len = 0;
        }
    }
}

/** @brief Apply SHA-256 padding (0x80, zero bytes, 64-bit big-endian bit
 *         length) to the context's final partial block and write the 32-byte
 *         digest to `out`. */
static void vm_sha256_final(VmSha256* ctx, unsigned char out[32]) {
    ctx->buf[ctx->buf_len++] = 0x80;
    if (ctx->buf_len > 56) {
        while (ctx->buf_len < 64) ctx->buf[ctx->buf_len++] = 0;
        vm_sha256_transform(ctx, ctx->buf);
        ctx->buf_len = 0;
    }
    while (ctx->buf_len < 56) ctx->buf[ctx->buf_len++] = 0;
    for (int i = 7; i >= 0; i--) {
        ctx->buf[ctx->buf_len++] = (unsigned char)((ctx->bit_len >> (i * 8)) & 0xFF);
    }
    vm_sha256_transform(ctx, ctx->buf);
    for (int i = 0; i < 8; i++) {
        out[i * 4] = (unsigned char)(ctx->h[i] >> 24);
        out[i * 4 + 1] = (unsigned char)(ctx->h[i] >> 16);
        out[i * 4 + 2] = (unsigned char)(ctx->h[i] >> 8);
        out[i * 4 + 3] = (unsigned char)ctx->h[i];
    }
}

/** @brief Stream-hash a file's contents with SHA-256 and return the digest as
 *         a lowercase hex string. Returns #f if the file can't be opened or
 *         a read error occurs. */
static Value vm_sha256_file_value(VM* vm, VmString* path) {
    if (!vm || !path || !path->data) return BOOL_VAL(0);
    FILE* f = fopen(path->data, "rb");
    if (!f) return BOOL_VAL(0);
    VmSha256 ctx;
    vm_sha256_init(&ctx);
    unsigned char buf[65536];
    size_t n;
    while ((n = fread(buf, 1, sizeof(buf), f)) > 0) {
        vm_sha256_update(&ctx, buf, n);
    }
    int ok = !ferror(f);
    fclose(f);
    if (!ok) return BOOL_VAL(0);
    unsigned char digest[32];
    vm_sha256_final(&ctx, digest);
    static const char hex[] = "0123456789abcdef";
    char out[65];
    for (int i = 0; i < 32; i++) {
        out[i * 2] = hex[(digest[i] >> 4) & 0x0F];
        out[i * 2 + 1] = hex[digest[i] & 0x0F];
    }
    out[64] = '\0';
    return vm_string_value(vm, out, 64);
}

/** @brief Compile an extended POSIX regex and store it in a free slot of the
 *         VM's regex_handles table. Returns the slot index (usable as an
 *         opaque handle Value) or -1 on failure/no free slot; always -1 on
 *         WASM/Windows where POSIX regex.h isn't available. */
static int vm_regex_compile_handle(VM* vm, VmString* pattern) {
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
    if (!vm || !pattern || !pattern->data) return -1;
    int slot = -1;
    for (int i = 1; i < (int)(sizeof(vm->regex_handles) / sizeof(vm->regex_handles[0])); i++) {
        if (!vm->regex_handles[i].active) { slot = i; break; }
    }
    if (slot < 0) return -1;
    regex_t* re = (regex_t*)calloc(1, sizeof(regex_t));
    if (!re) return -1;
    int rc = regcomp(re, pattern->data, REG_EXTENDED);
    if (rc != 0) {
        free(re);
        return -1;
    }
    vm->regex_handles[slot].active = 1;
    vm->regex_handles[slot].regex = re;
    return slot;
#else
    (void)vm; (void)pattern;
    return -1;
#endif
}

/** @brief Resolve a regex handle Value back to its compiled regex_t*, or NULL
 *         if the handle is out of range or not active. */
static void* vm_regex_get(VM* vm, Value handle_val) {
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
    if (!vm) return NULL;
    int handle = (int)as_number(handle_val);
    if (handle <= 0 || handle >= (int)(sizeof(vm->regex_handles) / sizeof(vm->regex_handles[0])) ||
        !vm->regex_handles[handle].active)
        return NULL;
    return vm->regex_handles[handle].regex;
#else
    (void)vm; (void)handle_val;
    return NULL;
#endif
}

/** @brief Free the compiled regex behind a handle Value and clear its slot. */
static int vm_regex_free_handle(VM* vm, Value handle_val) {
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
    if (!vm) return 0;
    int handle = (int)as_number(handle_val);
    if (handle <= 0 || handle >= (int)(sizeof(vm->regex_handles) / sizeof(vm->regex_handles[0])) ||
        !vm->regex_handles[handle].active)
        return 0;
    regex_t* re = (regex_t*)vm->regex_handles[handle].regex;
    if (re) {
        regfree(re);
        free(re);
    }
    memset(&vm->regex_handles[handle], 0, sizeof(vm->regex_handles[handle]));
    return 1;
#else
    (void)vm; (void)handle_val;
    return 0;
#endif
}

/** @brief Free every still-active compiled regex owned by this VM (called on VM teardown). */
static void vm_regex_free_all(VM* vm) {
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
    if (!vm) return;
    for (int i = 1; i < (int)(sizeof(vm->regex_handles) / sizeof(vm->regex_handles[0])); i++) {
        if (!vm->regex_handles[i].active) continue;
        regex_t* re = (regex_t*)vm->regex_handles[i].regex;
        if (re) {
            regfree(re);
            free(re);
        }
        memset(&vm->regex_handles[i], 0, sizeof(vm->regex_handles[i]));
    }
#else
    (void)vm;
#endif
}

/** @brief Run a compiled regex against `subject`. If `boolean_only`, returns
 *         #t/#f for whether it matched; otherwise returns the matched
 *         substring, or #f if there's no match. */
static Value vm_regex_match_value(VM* vm, void* re_ptr, VmString* subject, int boolean_only) {
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
    regex_t* re = (regex_t*)re_ptr;
    if (!vm || !re || !subject || !subject->data) return BOOL_VAL(0);
    regmatch_t m[1];
    int rc = regexec(re, subject->data, 1, m, 0);
    if (rc != 0 || m[0].rm_so < 0) return BOOL_VAL(0);
    if (boolean_only) return BOOL_VAL(1);
    return vm_string_value(vm, subject->data + m[0].rm_so, (int64_t)(m[0].rm_eo - m[0].rm_so));
#else
    (void)vm; (void)re_ptr; (void)subject; (void)boolean_only;
    return BOOL_VAL(0);
#endif
}

/** @brief Run a compiled regex against `subject` and return an association
 *         list with the full match ("full"), its start/end byte offsets, and
 *         the list of capture group strings ("groups"), or #f on no match. */
static Value vm_regex_match_groups_value(VM* vm, void* re_ptr, VmString* subject) {
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
    regex_t* re = (regex_t*)re_ptr;
    if (!vm || !re || !subject || !subject->data) return BOOL_VAL(0);
    size_t nmatch = re->re_nsub + 1;
    if (nmatch > 32) nmatch = 32;
    regmatch_t matches[32];
    int rc = regexec(re, subject->data, nmatch, matches, 0);
    if (rc != 0 || matches[0].rm_so < 0) return BOOL_VAL(0);
    Value groups = NIL_VAL;
    for (size_t i = nmatch; i > 1; i--) {
        regmatch_t m = matches[i - 1];
        Value item = (m.rm_so >= 0)
            ? vm_string_value(vm, subject->data + m.rm_so, (int64_t)(m.rm_eo - m.rm_so))
            : vm_string_value(vm, "", 0);
        groups = vm_cons_value(vm, item, groups);
    }
    Value result = NIL_VAL;
    result = vm_cons_value(vm, vm_alist_entry(vm, "end", INT_VAL((int64_t)matches[0].rm_eo)), result);
    result = vm_cons_value(vm, vm_alist_entry(vm, "start", INT_VAL((int64_t)matches[0].rm_so)), result);
    result = vm_cons_value(vm, vm_alist_entry(vm, "groups", groups), result);
    result = vm_cons_value(vm, vm_alist_entry(vm, "full",
                          vm_string_value(vm, subject->data + matches[0].rm_so,
                                          (int64_t)(matches[0].rm_eo - matches[0].rm_so))), result);
    return result;
#else
    (void)vm; (void)re_ptr; (void)subject;
    return BOOL_VAL(0);
#endif
}

/** @brief Split `subject` into a list of substrings at each successive match
 *         of the compiled regex (up to 1024 splits), similar to Perl/JS
 *         string.split(regex). */
static Value vm_regex_split_value(VM* vm, void* re_ptr, VmString* subject) {
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
    regex_t* re = (regex_t*)re_ptr;
    if (!vm || !re || !subject || !subject->data) return BOOL_VAL(0);
    const char* base = subject->data;
    int offset = 0;
    Value rev = NIL_VAL;
    int parts = 0;
    while (offset <= subject->byte_len && parts < 1024) {
        regmatch_t m[1];
        int rc = regexec(re, base + offset, 1, m, 0);
        if (rc != 0 || m[0].rm_so < 0) break;
        int start = offset + (int)m[0].rm_so;
        int end = offset + (int)m[0].rm_eo;
        rev = vm_cons_value(vm, vm_string_value(vm, base + offset, start - offset), rev);
        parts++;
        if (end <= offset) break;
        offset = end;
    }
    rev = vm_cons_value(vm, vm_string_value(vm, base + offset, subject->byte_len - offset), rev);
    Value out = NIL_VAL;
    while (rev.type == VAL_PAIR) {
        Value car = vm->heap.objects[rev.as.ptr]->cons.car;
        out = vm_cons_value(vm, car, out);
        rev = vm->heap.objects[rev.as.ptr]->cons.cdr;
    }
    return out;
#else
    (void)vm; (void)re_ptr; (void)subject;
    return BOOL_VAL(0);
#endif
}

/** @brief Gregorian leap-year test. */
static int vm_time_is_leap_year(int year) {
    return (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0);
}

/** @brief Number of days in a given month/year (accounting for leap years). */
static int vm_time_days_in_month(int year, int month) {
    static const int days[] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    if (month < 1 || month > 12) return 0;
    if (month == 2 && vm_time_is_leap_year(year)) return 29;
    return days[month - 1];
}

/** @brief Portable replacement for timegm(): convert a UTC broken-down date/time
 *         to Unix seconds without depending on a non-standard libc function. */
static int64_t vm_timegm_portable(int year, int month, int day,
                                  int hour, int minute, int second) {
    static const int days_before_month[] = {
        0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334
    };
    int64_t days = 0;
    if (year >= 1970) {
        for (int y = 1970; y < year; y++)
            days += vm_time_is_leap_year(y) ? 366 : 365;
    } else {
        for (int y = year; y < 1970; y++)
            days -= vm_time_is_leap_year(y) ? 366 : 365;
    }
    days += days_before_month[month - 1];
    if (month > 2 && vm_time_is_leap_year(year)) days++;
    days += day - 1;
    return days * 86400LL + (int64_t)hour * 3600LL +
           (int64_t)minute * 60LL + (int64_t)second;
}

/** @brief Portable wall-clock time in nanoseconds since the Unix epoch
 *         (FILETIME on Windows, clock_gettime/gettimeofday on POSIX, 0 on WASM). */
static int64_t vm_current_time_ns_now(void) {
#if defined(ESHKOL_VM_WASM)
    static double epoch_offset_ms = -1.0;
    const double monotonic_ms = emscripten_get_now();
    if (epoch_offset_ms < 0.0)
        epoch_offset_ms = emscripten_date_now() - monotonic_ms;
    return (int64_t)((epoch_offset_ms + monotonic_ms) * 1000000.0);
#elif defined(_WIN32)
    FILETIME ft;
    GetSystemTimeAsFileTime(&ft);
    uint64_t v = ((uint64_t)ft.dwHighDateTime << 32) | ft.dwLowDateTime;
    v -= 116444736000000000ULL;
    return (int64_t)(v * 100ULL);
#else
    struct timespec ts;
    if (clock_gettime(CLOCK_REALTIME, &ts) == 0)
        return (int64_t)ts.tv_sec * 1000000000LL + (int64_t)ts.tv_nsec;
    struct timeval tv;
    if (gettimeofday(&tv, NULL) == 0)
        return (int64_t)tv.tv_sec * 1000000000LL + (int64_t)tv.tv_usec * 1000LL;
    return 0;
#endif
}

/** @brief Format a nanosecond (or, if the magnitude implies it, millisecond)
 *         epoch timestamp Value as an ISO-8601 UTC string with millisecond
 *         precision, e.g. "2026-07-08T12:00:00.000Z". */
static Value vm_format_iso8601_value(VM* vm, Value ns_val) {
    int64_t ns;
    if (ns_val.type == VAL_INT) {
        ns = ns_val.as.i;
    } else {
        double d = as_number(ns_val);
        if (fabs(d) >= 1000000000000000.0)
            ns = (int64_t)llround(d / 1000000.0) * 1000000LL;
        else
            ns = (int64_t)d;
    }
    time_t secs = (time_t)(ns / 1000000000LL);
    long ms = (long)((ns / 1000000LL) % 1000LL);
    if (ms < 0) {
        ms += 1000;
        secs -= 1;
    }

    struct tm tmv;
#if defined(_WIN32) && !defined(ESHKOL_VM_WASM)
    if (gmtime_s(&tmv, &secs) != 0) return BOOL_VAL(0);
#elif !defined(ESHKOL_VM_WASM)
    if (!gmtime_r(&secs, &tmv)) return BOOL_VAL(0);
#else
    memset(&tmv, 0, sizeof(tmv));
    tmv.tm_year = 70;
    tmv.tm_mday = 1;
#endif

    char buf[40];
    int n = snprintf(buf, sizeof(buf), "%04d-%02d-%02dT%02d:%02d:%02d.%03ldZ",
                     tmv.tm_year + 1900, tmv.tm_mon + 1, tmv.tm_mday,
                     tmv.tm_hour, tmv.tm_min, tmv.tm_sec, ms);
    if (n <= 0 || n >= (int)sizeof(buf)) return BOOL_VAL(0);
    return vm_string_value(vm, buf, n);
}

/** @brief Parse an ISO-8601 date-time string (with optional fractional
 *         seconds and 'Z' or `+HH:MM`/`-HH:MM` timezone offset) into a
 *         nanosecond epoch timestamp Value, or #f if malformed or out of range. */
static Value vm_parse_iso8601_value(VM* vm, VmString* str) {
    (void)vm;
    if (!str || !str->data) return BOOL_VAL(0);
    const char* s = str->data;
    int year = 0, month = 0, day = 0, hour = 0, minute = 0, second = 0;
    int ms = 0;
    int n = 0;
    if (sscanf(s, "%4d-%2d-%2d%*[T ]%2d:%2d:%2d%n",
               &year, &month, &day, &hour, &minute, &second, &n) != 6)
        return BOOL_VAL(0);
    if (month < 1 || month > 12 || day < 1 ||
        day > vm_time_days_in_month(year, month) ||
        hour < 0 || hour > 23 || minute < 0 || minute > 59 ||
        second < 0 || second > 59)
        return BOOL_VAL(0);

    const char* p = s + n;
    if (*p == '.') {
        p++;
        int digits = 0;
        int frac = 0;
        while (*p >= '0' && *p <= '9' && digits < 9) {
            frac = frac * 10 + (*p - '0');
            digits++;
            p++;
        }
        if (digits == 0) return BOOL_VAL(0);
        while (digits < 3) { frac *= 10; digits++; }
        while (digits > 3) { frac /= 10; digits--; }
        ms = frac;
    }

    char tz_sign = 0;
    int tz_hour = 0, tz_minute = 0;
    if (*p == 'Z') {
        p++;
    } else if (*p == '+' || *p == '-') {
        tz_sign = *p++;
        int consumed = 0;
        if (sscanf(p, "%2d:%2d%n", &tz_hour, &tz_minute, &consumed) != 2)
            return BOOL_VAL(0);
        if (tz_hour < 0 || tz_hour > 23 || tz_minute < 0 || tz_minute > 59)
            return BOOL_VAL(0);
        p += consumed;
    }
    if (*p != '\0') return BOOL_VAL(0);

    int64_t secs = vm_timegm_portable(year, month, day, hour, minute, second);
    if (tz_sign == '+') secs -= (int64_t)tz_hour * 3600LL + (int64_t)tz_minute * 60LL;
    if (tz_sign == '-') secs += (int64_t)tz_hour * 3600LL + (int64_t)tz_minute * 60LL;
    return INT_VAL(secs * 1000000000LL + (int64_t)ms * 1000000LL);
}

/** @brief Format an elapsed-time duration as a short human-readable relative
 *         string ("5s ago", "3m ago", "2h ago", "1d ago"). */
static Value vm_format_relative_value(VM* vm, int64_t seconds_ago) {
    if (seconds_ago < 0) seconds_ago = 0;
    char buf[32];
    if (seconds_ago < 60)
        snprintf(buf, sizeof(buf), "%llds ago", (long long)seconds_ago);
    else if (seconds_ago < 3600)
        snprintf(buf, sizeof(buf), "%lldm ago", (long long)(seconds_ago / 60));
    else if (seconds_ago < 86400)
        snprintf(buf, sizeof(buf), "%lldh ago", (long long)(seconds_ago / 3600));
    else
        snprintf(buf, sizeof(buf), "%lldd ago", (long long)(seconds_ago / 86400));
    return vm_string_value(vm, buf, -1);
}

/** @brief Compute the local timezone's current UTC offset in seconds by
 *         comparing localtime() and gmtime() of "now" (0 on WASM). */
static int64_t vm_local_timezone_offset_seconds(void) {
#if defined(ESHKOL_VM_WASM)
    return 0;
#else
    time_t now = time(NULL);
    struct tm local_tm;
    struct tm utc_tm;
#if defined(_WIN32)
    if (localtime_s(&local_tm, &now) != 0 || gmtime_s(&utc_tm, &now) != 0)
        return 0;
#else
    if (!localtime_r(&now, &local_tm) || !gmtime_r(&now, &utc_tm))
        return 0;
#endif
    return (int64_t)difftime(mktime(&local_tm), mktime(&utc_tm));
#endif
}

typedef struct {
    const char* data;
    int len;
} VmLineSlice;

/** @brief Split a string into newline-delimited line slices (borrowed
 *         pointers into `s`'s data, no copying), up to `cap` lines. Returns
 *         the line count, or -1 if the line count would exceed `cap`. */
static int vm_split_lines(VmString* s, VmLineSlice* out, int cap) {
    if (!s || !s->data || cap <= 0) return -1;
    if (s->byte_len == 0) return 0;
    int count = 0;
    int start = 0;
    for (int i = 0; i <= s->byte_len; i++) {
        if (i == s->byte_len || s->data[i] == '\n') {
            if (count >= cap) return -1;
            out[count].data = s->data + start;
            out[count].len = i - start;
            count++;
            start = i + 1;
        }
    }
    return count;
}

/** @brief Byte-for-byte equality of two line slices. */
static int vm_line_equal(VmLineSlice a, VmLineSlice b) {
    return a.len == b.len && memcmp(a.data, b.data, (size_t)a.len) == 0;
}

/** @brief Build a new string consisting of `prefix` followed by `line`'s text
 *         (used to render diff output lines with a leading `+`/`-`/` `). */
static Value vm_prefixed_line_value(VM* vm, char prefix, VmLineSlice line) {
    char* buf = (char*)malloc((size_t)line.len + 2);
    if (!buf) return BOOL_VAL(0);
    buf[0] = prefix;
    if (line.len > 0) memcpy(buf + 1, line.data, (size_t)line.len);
    buf[line.len + 1] = '\0';
    Value v = vm_string_value(vm, buf, (int64_t)line.len + 1);
    free(buf);
    return v;
}

/** @brief Compute a line-based diff between `old_s` and `new_s` using classic
 *         dynamic-programming LCS (longest common subsequence) over up to
 *         MAX_LINES=256 lines each, returning a list of prefixed lines
 *         (`+`/`-`/` ` per vm_prefixed_line_value) reconstructed by
 *         backtracking through the DP table. Returns #f if either input
 *         exceeds the line cap. */
static Value vm_diff_lines_value(VM* vm, VmString* old_s, VmString* new_s) {
    enum { MAX_LINES = 256 };
    VmLineSlice old_lines[MAX_LINES];
    VmLineSlice new_lines[MAX_LINES];
    int n_old = vm_split_lines(old_s, old_lines, MAX_LINES);
    int n_new = vm_split_lines(new_s, new_lines, MAX_LINES);
    if (n_old < 0 || n_new < 0) return BOOL_VAL(0);

    int cols = n_new + 1;
    int cells = (n_old + 1) * (n_new + 1);
    int* dp = (int*)calloc((size_t)cells, sizeof(int));
    if (!dp) return BOOL_VAL(0);
    for (int i = 1; i <= n_old; i++) {
        for (int j = 1; j <= n_new; j++) {
            if (vm_line_equal(old_lines[i - 1], new_lines[j - 1]))
                dp[i * cols + j] = dp[(i - 1) * cols + (j - 1)] + 1;
            else {
                int a = dp[(i - 1) * cols + j];
                int b = dp[i * cols + (j - 1)];
                dp[i * cols + j] = a > b ? a : b;
            }
        }
    }

    int i = n_old;
    int j = n_new;
    Value rev = NIL_VAL;
    while (i > 0 || j > 0) {
        if (i > 0 && j > 0 && vm_line_equal(old_lines[i - 1], new_lines[j - 1])) {
            rev = vm_cons_value(vm, vm_prefixed_line_value(vm, '=', old_lines[i - 1]), rev);
            i--;
            j--;
        } else if (j > 0 && (i == 0 || dp[i * cols + (j - 1)] >= dp[(i - 1) * cols + j])) {
            rev = vm_cons_value(vm, vm_prefixed_line_value(vm, '+', new_lines[j - 1]), rev);
            j--;
        } else {
            rev = vm_cons_value(vm, vm_prefixed_line_value(vm, '-', old_lines[i - 1]), rev);
            i--;
        }
    }
    free(dp);
    return rev;
}

/** @brief Case-insensitive single-character equality. */
static int vm_fuzzy_char_equal(char a, char b) {
    return tolower((unsigned char)a) == tolower((unsigned char)b);
}

/** @brief Fuzzy-match `pattern` as a subsequence of `candidate` (fzf-style),
 *         scoring consecutive matches and matches at word boundaries (after
 *         `-`/`_`/space/`/` or at a lower-to-upper camelCase transition)
 *         higher, and penalizing gaps between matched characters. Returns
 *         a non-negative score, or -1 if `pattern` isn't a subsequence. */
static int vm_fuzzy_score(const char* pattern, const char* candidate) {
    if (!pattern || !candidate) return -1;
    if (!*pattern) return 0;
    int score = 0;
    int pi = 0;
    int last_match = -2;
    for (int ci = 0; candidate[ci] && pattern[pi]; ci++) {
        if (!vm_fuzzy_char_equal(pattern[pi], candidate[ci])) continue;
        score += 10;
        if (ci == last_match + 1) score += 5;
        if (ci == 0 || candidate[ci - 1] == '-' || candidate[ci - 1] == '_' ||
            candidate[ci - 1] == ' ' || candidate[ci - 1] == '/' ||
            (islower((unsigned char)candidate[ci - 1]) && isupper((unsigned char)candidate[ci])))
            score += 3;
        score -= ci - last_match - 1;
        last_match = ci;
        pi++;
    }
    return pattern[pi] ? -1 : score;
}

typedef struct {
    int score;
    Value candidate;
} VmFuzzyResult;

/** @brief qsort comparator for VmFuzzyResult, sorting by descending score. */
static int vm_fuzzy_result_cmp(const void* a, const void* b) {
    const VmFuzzyResult* ra = (const VmFuzzyResult*)a;
    const VmFuzzyResult* rb = (const VmFuzzyResult*)b;
    return rb->score - ra->score;
}

/** @brief Fuzzy-match `pattern` against a list of string `candidates` (up to
 *         1024), scoring each with vm_fuzzy_score(), sorting by descending
 *         score, and returning the top `max_results` as a list of
 *         `(score . candidate)` pairs. `key_fn` is currently unused. */
static Value vm_fuzzy_match_value(VM* vm, VmString* pattern, Value candidates, Value key_fn, int max_results) {
    (void)key_fn;
    if (!vm || !pattern || !pattern->data || max_results <= 0) return NIL_VAL;
    VmFuzzyResult results[1024];
    int n = 0;
    while (candidates.type == VAL_PAIR && n < (int)(sizeof(results) / sizeof(results[0]))) {
        HeapObject* pair = vm->heap.objects[candidates.as.ptr];
        Value candidate = pair->cons.car;
        VmString* s = vm_value_as_string(vm, candidate);
        if (s && s->data) {
            int score = vm_fuzzy_score(pattern->data, s->data);
            if (score >= 0) {
                results[n].score = score;
                results[n].candidate = candidate;
                n++;
            }
        }
        candidates = pair->cons.cdr;
    }
    qsort(results, (size_t)n, sizeof(results[0]), vm_fuzzy_result_cmp);
    if (max_results > n) max_results = n;
    Value out = NIL_VAL;
    for (int i = max_results - 1; i >= 0; i--) {
        Value entry = vm_cons_value(vm, INT_VAL((int64_t)results[i].score), results[i].candidate);
        out = vm_cons_value(vm, entry, out);
    }
    return out;
}

typedef struct {
    int major;
    int minor;
    int patch;
    char prerelease[128];
    char build[128];
} VmSemver;

/** @brief Parse a run of decimal digits at `*p` into `*out`, advancing `*p`.
 *         Returns 0 (no advance) if there's no leading digit. */
static int vm_parse_uint_component(const char** p, int* out) {
    if (!p || !*p || !isdigit((unsigned char)**p)) return 0;
    int value = 0;
    while (isdigit((unsigned char)**p)) {
        value = value * 10 + (**p - '0');
        (*p)++;
    }
    *out = value;
    return 1;
}

/** @brief Parse a semantic version string ("vMAJOR.MINOR.PATCH[-prerelease][+build]")
 *         into a VmSemver struct. Returns 0 on any malformed input. */
static int vm_semver_parse_cstr(const char* s, VmSemver* out) {
    if (!s || !out) return 0;
    memset(out, 0, sizeof(*out));
    const char* p = s;
    if (*p == 'v' || *p == 'V') p++;
    if (!vm_parse_uint_component(&p, &out->major) || *p++ != '.') return 0;
    if (!vm_parse_uint_component(&p, &out->minor) || *p++ != '.') return 0;
    if (!vm_parse_uint_component(&p, &out->patch)) return 0;
    if (*p == '-') {
        p++;
        int n = 0;
        while (*p && *p != '+' && n < (int)sizeof(out->prerelease) - 1) {
            out->prerelease[n++] = *p++;
        }
        out->prerelease[n] = '\0';
        if (n == 0) return 0;
    }
    if (*p == '+') {
        p++;
        int n = 0;
        while (*p && n < (int)sizeof(out->build) - 1) {
            out->build[n++] = *p++;
        }
        out->build[n] = '\0';
        if (n == 0) return 0;
    }
    return *p == '\0';
}

/** @brief True if a dot-separated prerelease identifier span is all digits
 *         (numeric identifiers sort before alphanumeric ones in semver). */
static int vm_semver_identifier_numeric(const char* s, int len) {
    if (len <= 0) return 0;
    for (int i = 0; i < len; i++)
        if (!isdigit((unsigned char)s[i])) return 0;
    return 1;
}

/** @brief Compare two semver prerelease strings per the SemVer 2.0 precedence
 *         rules: dot-separated identifiers compared left to right, numeric
 *         identifiers compared numerically and sorting before alphanumeric
 *         ones, a shorter identifier list with equal leading fields sorts
 *         lower, and no prerelease (empty string) outranks any prerelease. */
static int vm_semver_compare_prerelease(const char* a, const char* b) {
    if (!a[0] && !b[0]) return 0;
    if (!a[0]) return 1;
    if (!b[0]) return -1;
    const char* pa = a;
    const char* pb = b;
    while (*pa || *pb) {
        const char* ea = strchr(pa, '.');
        const char* eb = strchr(pb, '.');
        int la = ea ? (int)(ea - pa) : (int)strlen(pa);
        int lb = eb ? (int)(eb - pb) : (int)strlen(pb);
        if (la == 0 && lb == 0) return 0;
        if (la == 0) return -1;
        if (lb == 0) return 1;
        int na = vm_semver_identifier_numeric(pa, la);
        int nb = vm_semver_identifier_numeric(pb, lb);
        if (na && nb) {
            long va = 0, vb = 0;
            for (int i = 0; i < la; i++) va = va * 10 + (pa[i] - '0');
            for (int i = 0; i < lb; i++) vb = vb * 10 + (pb[i] - '0');
            if (va < vb) return -1;
            if (va > vb) return 1;
        } else if (na != nb) {
            return na ? -1 : 1;
        } else {
            int cmp = strncmp(pa, pb, (size_t)(la < lb ? la : lb));
            if (cmp < 0) return -1;
            if (cmp > 0) return 1;
            if (la < lb) return -1;
            if (la > lb) return 1;
        }
        pa = ea ? ea + 1 : pa + la;
        pb = eb ? eb + 1 : pb + lb;
    }
    return 0;
}

/** @brief Full semver comparison: major, then minor, then patch, then prerelease
 *         precedence. Returns -1/0/1. */
static int vm_semver_compare_structs(const VmSemver* a, const VmSemver* b) {
    if (a->major != b->major) return a->major < b->major ? -1 : 1;
    if (a->minor != b->minor) return a->minor < b->minor ? -1 : 1;
    if (a->patch != b->patch) return a->patch < b->patch ? -1 : 1;
    return vm_semver_compare_prerelease(a->prerelease, b->prerelease);
}

/** @brief Parse a semver string and return it as an association list of
 *         major/minor/patch/prerelease/build fields, or #f if malformed. */
static Value vm_semver_parse_value(VM* vm, VmString* s) {
    VmSemver v;
    if (!s || !s->data || !vm_semver_parse_cstr(s->data, &v)) return BOOL_VAL(0);
    Value result = NIL_VAL;
    result = vm_cons_value(vm, vm_alist_entry(vm, "build", vm_string_value(vm, v.build, -1)), result);
    result = vm_cons_value(vm, vm_alist_entry(vm, "prerelease", vm_string_value(vm, v.prerelease, -1)), result);
    result = vm_cons_value(vm, vm_alist_entry(vm, "patch", INT_VAL((int64_t)v.patch)), result);
    result = vm_cons_value(vm, vm_alist_entry(vm, "minor", INT_VAL((int64_t)v.minor)), result);
    result = vm_cons_value(vm, vm_alist_entry(vm, "major", INT_VAL((int64_t)v.major)), result);
    return result;
}

/** @brief Parse and compare two semver strings, returning -1/0/1 (or #f if
 *         either fails to parse). */
static Value vm_semver_compare_value(VM* vm, VmString* a_s, VmString* b_s) {
    (void)vm;
    VmSemver a, b;
    if (!a_s || !b_s || !vm_semver_parse_cstr(a_s->data, &a) ||
        !vm_semver_parse_cstr(b_s->data, &b))
        return BOOL_VAL(0);
    int cmp = vm_semver_compare_structs(&a, &b);
    if (cmp < 0) return INT_VAL(-1);
    if (cmp > 0) return INT_VAL(1);
    return INT_VAL(0);
}

/** @brief Test whether `version` satisfies a single npm-style semver range
 *         expression: comparison operators (`=`,`>`,`>=`,`<`,`<=`), caret
 *         ranges (`^x.y.z` — compatible within the same major version), or
 *         tilde ranges (`~x.y.z` — compatible within the same minor version). */
static int vm_semver_satisfies_range(const VmSemver* version, const char* range) {
    while (*range && isspace((unsigned char)*range)) range++;
    char op[3] = "";
    if ((range[0] == '>' || range[0] == '<' || range[0] == '=') && range[1] == '=') {
        op[0] = range[0];
        op[1] = '=';
        range += 2;
    } else if (*range == '>' || *range == '<' || *range == '=') {
        op[0] = *range++;
    } else if (*range == '^' || *range == '~') {
        op[0] = *range++;
    }
    while (*range && isspace((unsigned char)*range)) range++;

    VmSemver target;
    if (!vm_semver_parse_cstr(range, &target)) return 0;
    int cmp = vm_semver_compare_structs(version, &target);
    if (!op[0] || op[0] == '=') return cmp == 0;
    if (strcmp(op, ">=") == 0) return cmp >= 0;
    if (strcmp(op, "<=") == 0) return cmp <= 0;
    if (strcmp(op, ">") == 0) return cmp > 0;
    if (strcmp(op, "<") == 0) return cmp < 0;
    if (op[0] == '^') {
        if (cmp < 0) return 0;
        VmSemver upper = target;
        upper.major++;
        upper.minor = 0;
        upper.patch = 0;
        upper.prerelease[0] = '\0';
        return vm_semver_compare_structs(version, &upper) < 0;
    }
    if (op[0] == '~') {
        if (cmp < 0) return 0;
        VmSemver upper = target;
        upper.minor++;
        upper.patch = 0;
        upper.prerelease[0] = '\0';
        return vm_semver_compare_structs(version, &upper) < 0;
    }
    return 0;
}

/** @brief Parse `version_s` and test it against range expression `range_s`,
 *         returning #t/#f (or #f if `version_s` fails to parse). */
static Value vm_semver_satisfies_value(VM* vm, VmString* version_s, VmString* range_s) {
    (void)vm;
    VmSemver version;
    if (!version_s || !range_s || !vm_semver_parse_cstr(version_s->data, &version))
        return BOOL_VAL(0);
    return BOOL_VAL(vm_semver_satisfies_range(&version, range_s->data));
}

/** @brief Allocate a free slot in the VM's line_readers table for buffered
 *         async line-at-a-time reading of file descriptor `fd`. Returns the
 *         slot index (handle), or -1 if no slot is free. */
static int vm_line_reader_start(VM* vm, int fd) {
    if (!vm || fd < 0) return -1;
    for (int i = 1; i < (int)(sizeof(vm->line_readers) / sizeof(vm->line_readers[0])); i++) {
        if (vm->line_readers[i].active) continue;
        vm->line_readers[i].active = 1;
        vm->line_readers[i].fd = fd;
        vm->line_readers[i].len = 0;
        return i;
    }
    return -1;
}

/** @brief Non-blocking poll of a line reader: returns the next complete line
 *         already buffered, otherwise attempts a non-blocking read() to pull
 *         in more data and re-checks for a newline; if the internal buffer
 *         fills without a newline, flushes it as a line anyway. Returns #f
 *         if no line is available yet. */
static Value vm_line_reader_poll_value(VM* vm, int handle) {
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
    if (!vm || handle <= 0 ||
        handle >= (int)(sizeof(vm->line_readers) / sizeof(vm->line_readers[0])) ||
        !vm->line_readers[handle].active)
        return BOOL_VAL(0);
    int len = vm->line_readers[handle].len;
    for (int i = 0; i < len; i++) {
        if (vm->line_readers[handle].buffer[i] == '\n') {
            Value line = vm_string_value(vm, vm->line_readers[handle].buffer, i);
            int remaining = len - i - 1;
            if (remaining > 0)
                memmove(vm->line_readers[handle].buffer,
                        vm->line_readers[handle].buffer + i + 1,
                        (size_t)remaining);
            vm->line_readers[handle].len = remaining;
            return line;
        }
    }

    int fd = vm->line_readers[handle].fd;
    int old_flags = fcntl(fd, F_GETFL, 0);
    if (old_flags < 0) return BOOL_VAL(0);
    if (fcntl(fd, F_SETFL, old_flags | O_NONBLOCK) != 0) return BOOL_VAL(0);
    char chunk[512];
    ssize_t n = read(fd, chunk, sizeof(chunk));
    (void)fcntl(fd, F_SETFL, old_flags);
    if (n <= 0) return BOOL_VAL(0);
    int space = (int)sizeof(vm->line_readers[handle].buffer) - len;
    if (n > space) n = space;
    if (n > 0) {
        memcpy(vm->line_readers[handle].buffer + len, chunk, (size_t)n);
        len += (int)n;
        vm->line_readers[handle].len = len;
    }
    for (int i = 0; i < len; i++) {
        if (vm->line_readers[handle].buffer[i] == '\n') {
            Value line = vm_string_value(vm, vm->line_readers[handle].buffer, i);
            int remaining = len - i - 1;
            if (remaining > 0)
                memmove(vm->line_readers[handle].buffer,
                        vm->line_readers[handle].buffer + i + 1,
                        (size_t)remaining);
            vm->line_readers[handle].len = remaining;
            return line;
        }
    }
    if (len >= (int)sizeof(vm->line_readers[handle].buffer)) {
        Value line = vm_string_value(vm, vm->line_readers[handle].buffer, len);
        vm->line_readers[handle].len = 0;
        return line;
    }
#else
    (void)vm; (void)handle;
#endif
    return BOOL_VAL(0);
}

static int vm_values_equal_deep(VM* vm, Value a, Value b, int depth);

/** @brief True if `handle` refers to an active LRU cache in the VM's table. */
static int vm_lru_cache_valid(VM* vm, int handle) {
    return vm && handle > 0 &&
           handle < (int)(sizeof(vm->lru_caches) / sizeof(vm->lru_caches[0])) &&
           vm->lru_caches[handle].active;
}

/** @brief Linear-search a cache's entries for one matching `key` (deep
 *         equality). Returns the entry index, or -1 if not found. */
static int vm_lru_find_entry(VM* vm, int handle, Value key) {
    if (!vm_lru_cache_valid(vm, handle)) return -1;
    for (int i = 0; i < (int)(sizeof(vm->lru_caches[handle].entries) /
                              sizeof(vm->lru_caches[handle].entries[0])); i++) {
        if (vm->lru_caches[handle].entries[i].active &&
            vm_values_equal_deep(vm, vm->lru_caches[handle].entries[i].key, key, 0))
            return i;
    }
    return -1;
}

/** @brief Find a free entry slot in the cache, or if full, evict and return
 *         the slot with the oldest (smallest) access tick — the LRU victim. */
static int vm_lru_alloc_entry(VM* vm, int handle) {
    if (!vm_lru_cache_valid(vm, handle)) return -1;
    for (int i = 0; i < vm->lru_caches[handle].max_size; i++) {
        if (!vm->lru_caches[handle].entries[i].active)
            return i;
    }
    int victim = 0;
    int64_t oldest = vm->lru_caches[handle].entries[0].tick;
    for (int i = 1; i < vm->lru_caches[handle].max_size; i++) {
        if (vm->lru_caches[handle].entries[i].tick < oldest) {
            oldest = vm->lru_caches[handle].entries[i].tick;
            victim = i;
        }
    }
    return victim;
}

/** @brief Allocate a new LRU cache (capacity clamped to [1,64]) in a free
 *         slot of the VM's lru_caches table. Returns the handle, or -1 if
 *         no slot is free. */
static int vm_lru_create(VM* vm, int max_size) {
    if (!vm) return -1;
    if (max_size < 1) max_size = 1;
    if (max_size > 64) max_size = 64;
    for (int i = 1; i < (int)(sizeof(vm->lru_caches) / sizeof(vm->lru_caches[0])); i++) {
        if (vm->lru_caches[i].active) continue;
        memset(&vm->lru_caches[i], 0, sizeof(vm->lru_caches[i]));
        vm->lru_caches[i].active = 1;
        vm->lru_caches[i].max_size = max_size;
        vm->lru_caches[i].tick = 1;
        return i;
    }
    return -1;
}

/** @brief Look up `key` in the cache, bumping its access tick (marking it
 *         most-recently-used) on a hit. Returns #f on a miss. */
static Value vm_lru_get_value(VM* vm, int handle, Value key) {
    int idx = vm_lru_find_entry(vm, handle, key);
    if (idx < 0) return BOOL_VAL(0);
    vm->lru_caches[handle].entries[idx].tick = ++vm->lru_caches[handle].tick;
    return vm->lru_caches[handle].entries[idx].value;
}

/** @brief Insert or update `key`→`value` in the cache, evicting the LRU
 *         entry if the cache is full and `key` is new. Returns 1 on success,
 *         0 if the handle is invalid. */
static int vm_lru_set_value(VM* vm, int handle, Value key, Value value) {
    if (!vm_lru_cache_valid(vm, handle)) return 0;
    int idx = vm_lru_find_entry(vm, handle, key);
    if (idx < 0) {
        idx = vm_lru_alloc_entry(vm, handle);
        if (idx < 0) return 0;
        if (!vm->lru_caches[handle].entries[idx].active)
            vm->lru_caches[handle].size++;
    }
    vm->lru_caches[handle].entries[idx].active = 1;
    vm->lru_caches[handle].entries[idx].tick = ++vm->lru_caches[handle].tick;
    vm->lru_caches[handle].entries[idx].key = key;
    vm->lru_caches[handle].entries[idx].value = value;
    return 1;
}

/** @brief True if `handle` refers to an active event emitter in the VM's table. */
static int vm_event_emitter_valid(VM* vm, int handle) {
    return vm && handle > 0 &&
           handle < (int)(sizeof(vm->event_emitters) / sizeof(vm->event_emitters[0])) &&
           vm->event_emitters[handle].active;
}

/** @brief Allocate a new event emitter in a free slot of the VM's
 *         event_emitters table. Returns the handle, or -1 if none free. */
static int vm_event_emitter_create(VM* vm) {
    if (!vm) return -1;
    for (int i = 1; i < (int)(sizeof(vm->event_emitters) / sizeof(vm->event_emitters[0])); i++) {
        if (vm->event_emitters[i].active) continue;
        memset(&vm->event_emitters[i], 0, sizeof(vm->event_emitters[i]));
        vm->event_emitters[i].active = 1;
        return i;
    }
    return -1;
}

/** @brief Register `handler` (a closure) as a listener for `event` on the
 *         given emitter, optionally auto-removing after the first invocation
 *         (`once`). Returns 1 on success, 0 if the handle/handler is invalid
 *         or the listener table is full. */
static int vm_event_listener_add(VM* vm, int handle, Value event, Value handler, int once) {
    if (!vm_event_emitter_valid(vm, handle) || handler.type != VAL_CLOSURE)
        return 0;
    for (int i = 0; i < (int)(sizeof(vm->event_emitters[handle].listeners) /
                              sizeof(vm->event_emitters[handle].listeners[0])); i++) {
        if (vm->event_emitters[handle].listeners[i].active) continue;
        vm->event_emitters[handle].listeners[i].active = 1;
        vm->event_emitters[handle].listeners[i].once = once ? 1 : 0;
        vm->event_emitters[handle].listeners[i].event = event;
        vm->event_emitters[handle].listeners[i].handler = handler;
        return 1;
    }
    return 0;
}

/** @brief Remove all listeners on `handle` that match both `event` and
 *         `handler` (deep equality). Returns the number removed. */
static int vm_event_listener_remove(VM* vm, int handle, Value event, Value handler) {
    if (!vm_event_emitter_valid(vm, handle)) return 0;
    int removed = 0;
    for (int i = 0; i < (int)(sizeof(vm->event_emitters[handle].listeners) /
                              sizeof(vm->event_emitters[handle].listeners[0])); i++) {
        if (!vm->event_emitters[handle].listeners[i].active) continue;
        if (vm_values_equal_deep(vm, vm->event_emitters[handle].listeners[i].event, event, 0) &&
            vm_values_equal_deep(vm, vm->event_emitters[handle].listeners[i].handler, handler, 0)) {
            memset(&vm->event_emitters[handle].listeners[i], 0,
                   sizeof(vm->event_emitters[handle].listeners[i]));
            removed++;
        }
    }
    return removed;
}

/** @brief Copy up to `max_args` elements of a Scheme list into a flat C
 *         array, for passing as native call arguments. Returns the count copied. */
static int vm_event_args_from_list(VM* vm, Value args_list, Value* args, int max_args) {
    int argc = 0;
    Value cur = args_list;
    while (cur.type == VAL_PAIR && argc < max_args && is_valid_heap_ptr(vm, cur.as.ptr)) {
        HeapObject* node = vm->heap.objects[cur.as.ptr];
        if (!node || node->type != HEAP_CONS) break;
        args[argc++] = node->cons.car;
        cur = node->cons.cdr;
    }
    return argc;
}

/** @brief Synchronously invoke every listener registered for `event` on
 *         `handle`, passing `args_list`'s elements as call arguments, and
 *         removing any that were registered with `once`. Returns the number
 *         of listeners invoked, or -1 for an invalid handle. */
static int vm_event_emit(VM* vm, int handle, Value event, Value args_list) {
    if (!vm_event_emitter_valid(vm, handle)) return -1;
    Value args[16];
    int argc = vm_event_args_from_list(vm, args_list, args, 16);
    int invoked = 0;

    for (int i = 0; i < (int)(sizeof(vm->event_emitters[handle].listeners) /
                              sizeof(vm->event_emitters[handle].listeners[0])); i++) {
        if (!vm->event_emitters[handle].listeners[i].active) continue;
        if (!vm_values_equal_deep(vm, vm->event_emitters[handle].listeners[i].event, event, 0))
            continue;

        Value handler = vm->event_emitters[handle].listeners[i].handler;
        int once = vm->event_emitters[handle].listeners[i].once;
        if (once)
            memset(&vm->event_emitters[handle].listeners[i], 0,
                   sizeof(vm->event_emitters[handle].listeners[i]));
        (void)vm_call_closure_from_native(vm, handler, args, argc);
        invoked++;
    }
    return invoked;
}

/** @brief True if `handle` refers to an active bounded channel in the VM's table. */
static int vm_channel_valid(VM* vm, int handle) {
    return vm && handle > 0 &&
           handle < (int)(sizeof(vm->channels) / sizeof(vm->channels[0])) &&
           vm->channels[handle].active;
}

/** @brief Allocate a new fixed-capacity ring-buffer channel (capacity clamped
 *         to [1,64]) in a free slot of the VM's channels table. */
static int vm_channel_create(VM* vm, int capacity) {
    if (!vm) return -1;
    if (capacity < 1) capacity = 1;
    if (capacity > 64) capacity = 64;
    for (int i = 1; i < (int)(sizeof(vm->channels) / sizeof(vm->channels[0])); i++) {
        if (vm->channels[i].active) continue;
        memset(&vm->channels[i], 0, sizeof(vm->channels[i]));
        vm->channels[i].active = 1;
        vm->channels[i].capacity = capacity;
        return i;
    }
    return -1;
}

/** @brief Non-blocking send: push `value` onto the channel's ring buffer.
 *         Returns 0 (without blocking) if the channel is closed or full. */
static int vm_channel_send_value(VM* vm, int handle, Value value) {
    if (!vm_channel_valid(vm, handle) || vm->channels[handle].closed)
        return 0;
    if (vm->channels[handle].count >= vm->channels[handle].capacity)
        return 0;
    vm->channels[handle].buffer[vm->channels[handle].tail] = value;
    vm->channels[handle].tail =
        (vm->channels[handle].tail + 1) % vm->channels[handle].capacity;
    vm->channels[handle].count++;
    return 1;
}

/** @brief Non-blocking receive: pop the oldest value from the channel's ring
 *         buffer. Returns #f if empty. */
static Value vm_channel_receive_value(VM* vm, int handle) {
    if (!vm_channel_valid(vm, handle) || vm->channels[handle].count <= 0)
        return BOOL_VAL(0);
    Value value = vm->channels[handle].buffer[vm->channels[handle].head];
    vm->channels[handle].buffer[vm->channels[handle].head] = NIL_VAL;
    vm->channels[handle].head =
        (vm->channels[handle].head + 1) % vm->channels[handle].capacity;
    vm->channels[handle].count--;
    return value;
}

/** @brief True if `handle` refers to an active mutex in the VM's table. */
static int vm_mutex_valid(VM* vm, int handle) {
    return vm && handle > 0 &&
           handle < (int)(sizeof(vm->mutexes) / sizeof(vm->mutexes[0])) &&
           vm->mutexes[handle].active;
}

/** @brief Allocate a new cooperative (non-OS-level) recursive mutex in a free
 *         slot of the VM's mutexes table. Returns the handle, or -1 if none free. */
static int vm_mutex_create(VM* vm) {
    if (!vm) return -1;
    for (int i = 1; i < (int)(sizeof(vm->mutexes) / sizeof(vm->mutexes[0])); i++) {
        if (vm->mutexes[i].active) continue;
        memset(&vm->mutexes[i], 0, sizeof(vm->mutexes[i]));
        vm->mutexes[i].active = 1;
        return i;
    }
    return -1;
}

/** @brief Acquire the (cooperative, recursion-counted) mutex; always succeeds
 *         immediately since this VM is single-threaded per call. */
static int vm_mutex_lock_handle(VM* vm, int handle) {
    if (!vm_mutex_valid(vm, handle)) return 0;
    vm->mutexes[handle].locked = 1;
    vm->mutexes[handle].recursion++;
    return 1;
}

/** @brief Release one recursive acquisition of the mutex; clears the locked
 *         flag once the recursion count reaches zero. Returns 0 if not held. */
static int vm_mutex_unlock_handle(VM* vm, int handle) {
    if (!vm_mutex_valid(vm, handle) || vm->mutexes[handle].recursion <= 0)
        return 0;
    vm->mutexes[handle].recursion--;
    if (vm->mutexes[handle].recursion == 0)
        vm->mutexes[handle].locked = 0;
    return 1;
}

/** @brief True if `handle` refers to an active condition variable in the VM's table. */
static int vm_condvar_valid(VM* vm, int handle) {
    return vm && handle > 0 &&
           handle < (int)(sizeof(vm->condvars) / sizeof(vm->condvars[0])) &&
           vm->condvars[handle].active;
}

/** @brief Allocate a new condition variable in a free slot of the VM's
 *         condvars table. Returns the handle, or -1 if none free. */
static int vm_condvar_create(VM* vm) {
    if (!vm) return -1;
    for (int i = 1; i < (int)(sizeof(vm->condvars) / sizeof(vm->condvars[0])); i++) {
        if (vm->condvars[i].active) continue;
        memset(&vm->condvars[i], 0, sizeof(vm->condvars[i]));
        vm->condvars[i].active = 1;
        return i;
    }
    return -1;
}

/** @brief True if `handle` refers to an allocated timer in the VM's table. */
static int vm_timer_valid(VM* vm, int handle) {
    return vm && handle > 0 &&
           handle < (int)(sizeof(vm->timers) / sizeof(vm->timers[0])) &&
           vm->timers[handle].allocated;
}

/** @brief Register a one-shot or repeating timer that invokes `callback`
 *         after `delay_ms` (polled cooperatively by vm_timers_poll_due(),
 *         not driven by OS timer interrupts). Returns the handle, or -1 on
 *         invalid args / no free slot. */
static int vm_timer_create(VM* vm, int64_t delay_ms, Value callback, int repeating) {
    if (!vm || callback.type != VAL_CLOSURE) return -1;
    if (delay_ms < 0) delay_ms = 0;
    if (repeating && delay_ms <= 0) delay_ms = 1;
    for (int i = 1; i < (int)(sizeof(vm->timers) / sizeof(vm->timers[0])); i++) {
        if (vm->timers[i].allocated) continue;
        memset(&vm->timers[i], 0, sizeof(vm->timers[i]));
        vm->timers[i].allocated = 1;
        vm->timers[i].active = 1;
        vm->timers[i].repeating = repeating ? 1 : 0;
        vm->timers[i].interval_ms = delay_ms;
        vm->timers[i].next_due_ms = vm_monotonic_time_ms() + delay_ms;
        vm->timers[i].callback = callback;
        return i;
    }
    return -1;
}

/** @brief Cancel and free a timer's slot. */
static int vm_timer_cancel(VM* vm, int handle) {
    if (!vm_timer_valid(vm, handle)) return 0;
    memset(&vm->timers[handle], 0, sizeof(vm->timers[handle]));
    return 1;
}

/** @brief Scan all active timers and synchronously invoke the callback of
 *         any whose due time has passed, rescheduling repeating timers or
 *         deactivating one-shot ones. Re-entrancy-guarded via
 *         `vm->polling_timers` since callbacks may themselves trigger polling. */
static void vm_timers_poll_due(VM* vm) {
    if (!vm || vm->polling_timers) return;
    vm->polling_timers = 1;
    int64_t now = vm_monotonic_time_ms();
    for (int i = 1; i < (int)(sizeof(vm->timers) / sizeof(vm->timers[0])); i++) {
        if (!vm->timers[i].allocated || !vm->timers[i].active)
            continue;
        if (now < vm->timers[i].next_due_ms)
            continue;
        Value callback = vm->timers[i].callback;
        if (vm->timers[i].fired_count < INT32_MAX)
            vm->timers[i].fired_count++;
        if (vm->timers[i].repeating) {
            vm->timers[i].next_due_ms = now + vm->timers[i].interval_ms;
        } else {
            vm->timers[i].active = 0;
        }
        if (callback.type == VAL_CLOSURE)
            (void)vm_call_closure_from_native(vm, callback, NULL, 0);
    }
    vm->polling_timers = 0;
}

/** @brief Register a zero-argument closure to run on VM exit (like C's
 *         atexit()). Returns 0 if the handler table is full or `thunk` isn't
 *         a closure. */
static int vm_exit_handler_add(VM* vm, Value thunk) {
    if (!vm || thunk.type != VAL_CLOSURE ||
        vm->n_exit_handlers >= (int)(sizeof(vm->exit_handlers) / sizeof(vm->exit_handlers[0])))
        return 0;
    vm->exit_handlers[vm->n_exit_handlers++] = thunk;
    return 1;
}

/** @brief Run all registered exit handlers in LIFO order, exactly once (guarded
 *         by `exit_handlers_drained`). */
static void vm_run_exit_handlers(VM* vm) {
    if (!vm || vm->exit_handlers_drained) return;
    vm->exit_handlers_drained = 1;
    for (int i = vm->n_exit_handlers - 1; i >= 0; i--) {
        if (vm->exit_handlers[i].type == VAL_CLOSURE)
            (void)vm_call_closure_from_native(vm, vm->exit_handlers[i], NULL, 0);
    }
    vm->n_exit_handlers = 0;
}

/** @brief Look up a symbol by name in the running process's dynamic symbol
 *         table. POSIX uses dlsym(RTLD_DEFAULT); native Windows resolves the
 *         explicitly exported agent ABI from the executable module. */
static void* vm_runtime_symbol(const char* name) {
#if defined(ESHKOL_VM_WASM)
    (void)name;
    return NULL;
#elif defined(_WIN32)
    if (!name) return NULL;
    HMODULE self = GetModuleHandleW(NULL);
    return self ? (void*)(uintptr_t)GetProcAddress(self, name) : NULL;
#else
    if (!name) return NULL;
#ifdef RTLD_DEFAULT
    return dlsym(RTLD_DEFAULT, name);
#else
    static void* self_handle = NULL;
    if (!self_handle) self_handle = dlopen(NULL, RTLD_LAZY);
    return self_handle ? dlsym(self_handle, name) : NULL;
#endif
#endif
}

/** @brief Resolve the optional `eshkol_sqlite_exec` runtime hook, if the host
 *         binary links a SQLite bridge. */
static VmSqliteExecFn vm_sqlite_exec_symbol(void) {
    return (VmSqliteExecFn)(uintptr_t)vm_runtime_symbol("eshkol_sqlite_exec");
}

/** @brief Resolve the optional `eshkol_sqlite_last_insert_rowid` runtime hook. */
static VmSqliteLastInsertIdFn vm_sqlite_last_insert_id_symbol(void) {
    return (VmSqliteLastInsertIdFn)(uintptr_t)
        vm_runtime_symbol("eshkol_sqlite_last_insert_rowid");
}

/** @brief Resolve the optional `eshkol_sqlite_changes` runtime hook. */
static VmSqliteChangesFn vm_sqlite_changes_symbol(void) {
    return (VmSqliteChangesFn)(uintptr_t)vm_runtime_symbol("eshkol_sqlite_changes");
}

/** @brief True if `handle` refers to an active, non-NULL loaded dynamic library handle. */
static int vm_dlopen_valid(VM* vm, int handle) {
    return vm && handle > 0 &&
           handle < (int)(sizeof(vm->dynamic_libraries) / sizeof(vm->dynamic_libraries[0])) &&
           vm->dynamic_libraries[handle].active &&
           vm->dynamic_libraries[handle].handle;
}

/** @brief Store a native dlopen() handle in a free slot of the VM's
 *         dynamic_libraries table, returning its VM-level handle index. If
 *         the table is full, closes `handle` immediately and returns -1. */
static int vm_dlopen_store(VM* vm, void* handle) {
    if (!vm || !handle) return -1;
    for (int i = 1; i < (int)(sizeof(vm->dynamic_libraries) /
                              sizeof(vm->dynamic_libraries[0])); i++) {
        if (vm->dynamic_libraries[i].active) continue;
        vm->dynamic_libraries[i].active = 1;
        vm->dynamic_libraries[i].handle = handle;
        return i;
    }
#if !defined(_WIN32) && !defined(ESHKOL_VM_WASM)
    dlclose(handle);
#endif
    return -1;
}

/** @brief dlclose() every still-active dynamic library owned by this VM
 *         (called on VM teardown). */
static void vm_dlopen_close_all(VM* vm) {
    if (!vm) return;
#if !defined(_WIN32) && !defined(ESHKOL_VM_WASM)
    for (int i = 1; i < (int)(sizeof(vm->dynamic_libraries) /
                              sizeof(vm->dynamic_libraries[0])); i++) {
        if (vm->dynamic_libraries[i].active && vm->dynamic_libraries[i].handle)
            dlclose(vm->dynamic_libraries[i].handle);
        vm->dynamic_libraries[i].active = 0;
        vm->dynamic_libraries[i].handle = NULL;
    }
#else
    (void)vm;
#endif
}

/** @brief Append `len` bytes of `s` to the fixed-capacity buffer `out` at
 *         `*pos`, NUL-terminating, and advance `*pos`. Returns 0 (no write)
 *         if it would overflow `cap`. */
static int vm_format_append(char* out, size_t cap, size_t* pos, const char* s, size_t len) {
    if (!out || !pos || !s) return 0;
    if (*pos + len >= cap) return 0;
    memcpy(out + *pos, s, len);
    *pos += len;
    out[*pos] = '\0';
    return 1;
}

/** @brief vm_format_append() convenience wrapper for a NUL-terminated C string. */
static int vm_format_append_cstr(char* out, size_t cap, size_t* pos, const char* s) {
    return vm_format_append(out, cap, pos, s ? s : "", s ? strlen(s) : 0);
}

/** @brief Format a single Value according to a `~`-format directive character
 *         (`d` decimal, `x` hex, `f` float, `s` write-style quoted string,
 *         `a`/default display-style) and append the result to `out`. */
static int vm_format_append_value(VM* vm, char* out, size_t cap, size_t* pos,
                                  Value value, char directive) {
    char buf[128];
    switch (directive) {
    case 'd':
        snprintf(buf, sizeof(buf), "%lld", (long long)as_number(value));
        return vm_format_append_cstr(out, cap, pos, buf);
    case 'x':
        snprintf(buf, sizeof(buf), "%llx", (unsigned long long)(int64_t)as_number(value));
        return vm_format_append_cstr(out, cap, pos, buf);
    case 'f':
        eshkol_dtoa_shortest(buf, sizeof(buf), as_number(value));
        return vm_format_append_cstr(out, cap, pos, buf);
    case 's':
        if (value.type == VAL_STRING) {
            VmString* s = vm_value_as_string(vm, value);
            if (!vm_format_append_cstr(out, cap, pos, "\"")) return 0;
            if (s && s->data &&
                !vm_format_append(out, cap, pos, s->data, (size_t)s->byte_len))
                return 0;
            return vm_format_append_cstr(out, cap, pos, "\"");
        }
        /* fall through: non-strings print as display values */
    case 'a':
    default:
        switch ((int)value.type) {
        case VAL_STRING:
        case VAL_SYMBOL: {
            VmString* s = vm_value_as_string(vm, value);
            return s && s->data &&
                   vm_format_append(out, cap, pos, s->data, (size_t)s->byte_len);
        }
        case VAL_INT:
            snprintf(buf, sizeof(buf), "%lld", (long long)value.as.i);
            return vm_format_append_cstr(out, cap, pos, buf);
        case VAL_FLOAT:
            eshkol_dtoa_shortest(buf, sizeof(buf), value.as.f);
            return vm_format_append_cstr(out, cap, pos, buf);
        case VAL_BOOL:
            return vm_format_append_cstr(out, cap, pos, value.as.b ? "#t" : "#f");
        case VAL_NIL:
            return vm_format_append_cstr(out, cap, pos, "()");
        default:
            snprintf(buf, sizeof(buf), "#<value:%d>", (int)value.type);
            return vm_format_append_cstr(out, cap, pos, buf);
        }
    }
}

/** @brief Pop the next argument off a Scheme argument list, advancing `*args`
 *         to its tail. Returns 0 if the list is exhausted or malformed. */
static int vm_format_next_arg(VM* vm, Value* args, Value* out) {
    if (!vm || !args || !out || args->type != VAL_PAIR || !is_valid_heap_ptr(vm, args->as.ptr))
        return 0;
    HeapObject* cell = vm->heap.objects[args->as.ptr];
    if (!cell || cell->type != HEAP_CONS) return 0;
    *out = cell->cons.car;
    *args = cell->cons.cdr;
    return 1;
}

/** @brief Common Lisp/Scheme `format`-style directive interpreter: expands
 *         `~a`/`~s`/`~d`/`~x`/`~f` placeholders in `fmt` by consuming
 *         successive values from `args`, `~%` as a newline, and `~~` as a
 *         literal tilde, into a 16KB-capped output buffer. Returns #f on
 *         malformed format strings or buffer overflow. */
static Value vm_format_list_value(VM* vm, VmString* fmt, Value args) {
    if (!fmt || !fmt->data) return BOOL_VAL(0);
    char out[16384];
    size_t pos = 0;
    out[0] = '\0';
    for (int64_t i = 0; i < fmt->byte_len; i++) {
        char ch = fmt->data[i];
        if (ch != '~') {
            if (!vm_format_append(out, sizeof(out), &pos, &ch, 1)) return BOOL_VAL(0);
            continue;
        }
        if (++i >= fmt->byte_len) {
            if (!vm_format_append_cstr(out, sizeof(out), &pos, "~")) return BOOL_VAL(0);
            break;
        }
        char directive = fmt->data[i];
        if (directive == '~') {
            if (!vm_format_append_cstr(out, sizeof(out), &pos, "~")) return BOOL_VAL(0);
        } else if (directive == '%') {
            if (!vm_format_append_cstr(out, sizeof(out), &pos, "\n")) return BOOL_VAL(0);
        } else if (directive == 'a' || directive == 's' || directive == 'd' ||
                   directive == 'x' || directive == 'f') {
            Value arg = NIL_VAL;
            if (!vm_format_next_arg(vm, &args, &arg)) return BOOL_VAL(0);
            if (!vm_format_append_value(vm, out, sizeof(out), &pos, arg, directive))
                return BOOL_VAL(0);
        } else {
            if (!vm_format_append_cstr(out, sizeof(out), &pos, "~") ||
                !vm_format_append(out, sizeof(out), &pos, &directive, 1))
                return BOOL_VAL(0);
        }
    }
    return vm_string_value(vm, out, (int64_t)pos);
}

/** @brief True if `handle` refers to an active Yoga-style flexbox layout node. */
static int vm_yoga_valid(VM* vm, int handle) {
    return vm && handle > 0 &&
           handle < (int)(sizeof(vm->yoga_nodes) / sizeof(vm->yoga_nodes[0])) &&
           vm->yoga_nodes[handle].active;
}

/** @brief Compare a VmString against a C string literal for exact equality. */
static int vm_yoga_string_eq(VmString* s, const char* lit) {
    return s && s->data && lit && s->byte_len == (int64_t)strlen(lit) &&
           memcmp(s->data, lit, (size_t)s->byte_len) == 0;
}

typedef int64_t (*VmYogaCreateFn)(void);
typedef void (*VmYogaFreeFn)(int64_t);
typedef void (*VmYogaSetFloatFn)(int64_t, int32_t, double);
typedef void (*VmYogaSetIntFn)(int64_t, int32_t, int32_t);
typedef void (*VmYogaAddChildFn)(int64_t, int64_t, int32_t);
typedef void (*VmYogaCalculateFn)(int64_t, double, double);
typedef double (*VmYogaGetComputedFn)(int64_t, int32_t);

static int vm_yoga_enum_value(VmString* value, const char* const* names,
                              int count, int* out) {
    for (int i = 0; i < count; ++i) {
        if (vm_yoga_string_eq(value, names[i])) { *out = i; return 1; }
    }
    return 0;
}

static void vm_yoga_clear_subtree(VM* vm, int handle) {
    if (!vm_yoga_valid(vm, handle)) return;
    for (int i = 1; i < (int)(sizeof(vm->yoga_nodes) / sizeof(vm->yoga_nodes[0])); ++i) {
        if (vm->yoga_nodes[i].active && vm->yoga_nodes[i].parent == handle)
            vm_yoga_clear_subtree(vm, i);
    }
    memset(&vm->yoga_nodes[handle], 0, sizeof(vm->yoga_nodes[handle]));
}

/** @brief True if `handle` refers to an active listening HTTP server socket. */
static int vm_http_server_valid(VM* vm, int handle) {
    return vm && handle > 0 &&
           handle < (int)(sizeof(vm->http_servers) / sizeof(vm->http_servers[0])) &&
           vm->http_servers[handle].active;
}

/** @brief Register a listening socket fd as an HTTP server in a free slot of
 *         the VM's http_servers table (client_fd starts unset). Returns the
 *         handle, or -1 if none free. */
static int vm_http_server_store(VM* vm, int listen_fd, int port) {
    for (int i = 1; i < (int)(sizeof(vm->http_servers) / sizeof(vm->http_servers[0])); i++) {
        if (!vm->http_servers[i].active) {
            vm->http_servers[i].active = 1;
            vm->http_servers[i].listen_fd = listen_fd;
            vm->http_servers[i].client_fd = -1;
            vm->http_servers[i].port = port;
            return i;
        }
    }
    return -1;
}

/** @brief Parse a minimal `http://host[:port][/path]` URL into separate host,
 *         port (default 80), and path (default "/") buffers. Returns 0 on
 *         any malformed input or buffer-capacity overflow. */
static int vm_http_parse_url(VmString* url, char* host, size_t host_cap,
                             int* port, char* path, size_t path_cap) {
    if (!url || !url->data || !host || !port || !path || host_cap == 0 || path_cap == 0)
        return 0;
    const char* s = url->data;
    const char* prefix = "http://";
    size_t prefix_len = strlen(prefix);
    if ((size_t)url->byte_len <= prefix_len || memcmp(s, prefix, prefix_len) != 0)
        return 0;
    const char* host_start = s + prefix_len;
    const char* end = s + url->byte_len;
    const char* path_start = host_start;
    while (path_start < end && *path_start != '/') path_start++;
    const char* colon = NULL;
    for (const char* p = host_start; p < path_start; p++) {
        if (*p == ':') colon = p;
    }
    size_t host_len = (size_t)((colon ? colon : path_start) - host_start);
    if (host_len == 0 || host_len >= host_cap) return 0;
    memcpy(host, host_start, host_len);
    host[host_len] = '\0';
    *port = 80;
    if (colon) {
        int parsed_port = atoi(colon + 1);
        if (parsed_port <= 0 || parsed_port > 65535) return 0;
        *port = parsed_port;
    }
    size_t path_len = (path_start < end) ? (size_t)(end - path_start) : 1;
    if (path_len >= path_cap) return 0;
    if (path_start < end) {
        memcpy(path, path_start, path_len);
        path[path_len] = '\0';
    } else {
        snprintf(path, path_cap, "/");
    }
    return 1;
}

/** @brief Resolve `host`/`port` via getaddrinfo and open a blocking TCP
 *         connection with a send/receive timeout, trying each resolved
 *         address in turn. Returns the connected fd, or -1 on failure
 *         (always -1 on WASM/Windows). */
static int vm_http_connect(const char* host, int port, int timeout_ms) {
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
    char port_buf[16];
    snprintf(port_buf, sizeof(port_buf), "%d", port);
    struct addrinfo hints;
    memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    struct addrinfo* res = NULL;
    if (getaddrinfo(host, port_buf, &hints, &res) != 0) return -1;
    int fd = -1;
    for (struct addrinfo* ai = res; ai; ai = ai->ai_next) {
        fd = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (fd < 0) continue;
        struct timeval tv;
        tv.tv_sec = timeout_ms > 0 ? timeout_ms / 1000 : 30;
        tv.tv_usec = timeout_ms > 0 ? (timeout_ms % 1000) * 1000 : 0;
        (void)setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, (socklen_t)sizeof(tv));
        (void)setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, (socklen_t)sizeof(tv));
        if (connect(fd, ai->ai_addr, ai->ai_addrlen) == 0) break;
        close(fd);
        fd = -1;
    }
    freeaddrinfo(res);
    return fd;
#else
    (void)host; (void)port; (void)timeout_ms;
    return -1;
#endif
}

/** @brief Build a `(status headers body)` list Value representing a parsed
 *         HTTP response. Returns #f if either string allocation fails. */
static Value vm_http_response_value(VM* vm, int status,
                                    const char* headers, int64_t headers_len,
                                    const char* body, int64_t body_len) {
    Value body_value = vm_string_value(vm, body ? body : "", body_len >= 0 ? body_len : 0);
    Value headers_value = vm_string_value(vm, headers ? headers : "", headers_len >= 0 ? headers_len : 0);
    if (body_value.type != VAL_STRING || headers_value.type != VAL_STRING)
        return BOOL_VAL(0);
    Value result = NIL_VAL;
    result = vm_cons_value(vm, body_value, result);
    result = vm_cons_value(vm, headers_value, result);
    result = vm_cons_value(vm, INT_VAL((int64_t)status), result);
    return result;
}

/** @brief Parse a `ws://host[:port][/path]` URL by rewriting it to an
 *         equivalent `http://` URL and delegating to vm_http_parse_url(). */
static int vm_ws_parse_url(VmString* url, char* host, size_t host_cap,
                           int* port, char* path, size_t path_cap) {
    if (!url || !url->data) return 0;
    const char* s = url->data;
    const char* prefix = "ws://";
    size_t prefix_len = strlen(prefix);
    if ((size_t)url->byte_len <= prefix_len || memcmp(s, prefix, prefix_len) != 0)
        return 0;
    VmString tmp = *url;
    tmp.data = (char*)url->data;
    tmp.byte_len = url->byte_len;
    char http_url[4096];
    int n = snprintf(http_url, sizeof(http_url), "http://%.*s",
                     (int)(url->byte_len - (int64_t)prefix_len), s + prefix_len);
    if (n <= 0 || n >= (int)sizeof(http_url)) return 0;
    tmp.data = http_url;
    tmp.byte_len = n;
    return vm_http_parse_url(&tmp, host, host_cap, port, path, path_cap);
}

/** @brief True if `handle` refers to an active, not-yet-closed WebSocket client. */
static int vm_ws_valid(VM* vm, int handle) {
    return vm && handle > 0 &&
           handle < (int)(sizeof(vm->websocket_clients) / sizeof(vm->websocket_clients[0])) &&
           vm->websocket_clients[handle].active &&
           !vm->websocket_clients[handle].closed;
}

/** @brief Register a connected socket fd as a WebSocket client in a free slot
 *         of the VM's websocket_clients table. Returns the handle, or -1 if
 *         none free. */
static int vm_ws_store(VM* vm, int fd) {
    for (int i = 1; i < (int)(sizeof(vm->websocket_clients) / sizeof(vm->websocket_clients[0])); i++) {
        if (!vm->websocket_clients[i].active) {
            vm->websocket_clients[i].active = 1;
            vm->websocket_clients[i].fd = fd;
            vm->websocket_clients[i].closed = 0;
            return i;
        }
    }
    return -1;
}

/** @brief Loop send() until all `len` bytes are written to `fd`. Returns 0 on
 *         any send failure. */
static int vm_ws_send_all(int fd, const void* data, size_t len) {
    const char* p = (const char*)data;
    size_t sent_total = 0;
    while (sent_total < len) {
        ssize_t n = send(fd, p + sent_total, len - sent_total, 0);
        if (n <= 0) return 0;
        sent_total += (size_t)n;
    }
    return 1;
}

/** @brief Encode and send one RFC 6455 WebSocket frame (FIN bit set, given
 *         opcode, RFC-mandated masked payload length encoding with a
 *         zero mask key) followed by the payload. */
static int vm_ws_send_frame(int fd, int opcode, const void* data, size_t len);

/**
 * @brief Fails a WebSocket connection: reports the close code, then closes.
 *
 * The twin of sys_ws_fail_connection(). RFC 6455 section 7.1.7 fails a
 * connection by sending a Close frame and closing the socket; returning with
 * the stream mid-frame would put the next frame header under the peer's
 * control. Any gathered fragment is released with the connection.
 */
static void vm_ws_fail_connection(VM* vm, int handle, int close_code) {
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
    if (close_code > 0) {
        unsigned char body[2];
        body[0] = (unsigned char)((close_code >> 8) & 0xff);
        body[1] = (unsigned char)(close_code & 0xff);
        (void)vm_ws_send_frame(vm->websocket_clients[handle].fd, 8,
                               (const char*)body, 2);
    }
    if (vm->websocket_clients[handle].fragment_data) {
        free(vm->websocket_clients[handle].fragment_data);
        vm->websocket_clients[handle].fragment_data = NULL;
    }
    vm->websocket_clients[handle].fragment_length = 0;
    vm->websocket_clients[handle].fragment_opcode = 0;
    close(vm->websocket_clients[handle].fd);
    vm->websocket_clients[handle].closed = 1;
#else
    (void)vm; (void)handle; (void)close_code;
#endif
}

static int vm_ws_send_frame(int fd, int opcode, const void* data, size_t len) {
    unsigned char header[14];
    int hlen;
    /* RFC 6455 section 5.3: a fresh masking key per frame from the operating
     * system's cryptographic source, and the payload masked with it. When the
     * source cannot be read the frame is not sent. */
    unsigned char mask[4];
    if (!eshkol_ws_generate_mask(mask)) return 0;
    hlen = eshkol_ws_write_frame_header(header, opcode, len, mask);
    if (!vm_ws_send_all(fd, header, (size_t)hlen)) return 0;
    if (len == 0) return 1;
    const unsigned char* payload = (const unsigned char*)data;
    unsigned char chunk[4096];
    size_t offset = 0;
    while (offset < len) {
        size_t span = len - offset;
        if (span > sizeof(chunk)) span = sizeof(chunk);
        memcpy(chunk, payload + offset, span);
        /* The key index follows the payload offset, not the chunk's, so a
         * payload larger than one chunk is masked correctly. */
        eshkol_ws_mask_payload(chunk, span, offset, mask);
        if (!vm_ws_send_all(fd, chunk, span)) return 0;
        offset += span;
    }
    return 1;
}

typedef int32_t (*VmTsAvailableFn)(void);
typedef int64_t (*VmTsParserNewFn)(const char*);
typedef void (*VmTsParserFreeFn)(int64_t);
typedef int64_t (*VmTsParseFn)(int64_t, const char*, int32_t);
typedef void (*VmTsTreeFreeFn)(int64_t);
typedef int32_t (*VmTsTreeRootFn)(int64_t, char*, int32_t);
typedef int32_t (*VmTsNodeInfoFn)(int64_t, uint32_t, uint32_t, char*, int32_t);
typedef int32_t (*VmTsNodeChildrenFn)(int64_t, uint32_t, uint32_t,
                                     char*, int32_t, int32_t*);
typedef int32_t (*VmTsNodeTextFn)(int64_t, uint32_t, uint32_t, char*, int32_t);
typedef int64_t (*VmTsQueryNewFn)(const char*, const char*);
typedef void (*VmTsQueryFreeFn)(int64_t);
typedef int32_t (*VmTsQueryMatchesFn)(int64_t, int64_t, int32_t,
                                     char*, int32_t, int32_t*);

/** The VM deliberately resolves the same pinned native Tree-sitter bridge as
 * LLVM/JIT and AOT.  There is no line-oriented approximation: if the real
 * capability is not linked, ts-available reports false and constructors fail. */
static void* vm_ts_symbol(const char* name) {
    return vm_runtime_symbol(name);
}

static char* vm_ts_string_copy(const VmString* string) {
    if (!string || !string->data || string->byte_len < 0 ||
        string->byte_len > INT32_MAX)
        return NULL;
    char* copy = (char*)malloc((size_t)string->byte_len + 1u);
    if (!copy) return NULL;
    if (string->byte_len > 0)
        memcpy(copy, string->data, (size_t)string->byte_len);
    copy[string->byte_len] = '\0';
    return copy;
}

static int vm_ts_split_tabs(char* record, char** fields, int capacity) {
    int count = 0;
    if (!record || !fields || capacity <= 0) return 0;
    fields[count++] = record;
    for (char* cursor = record; *cursor && count < capacity; ++cursor) {
        if (*cursor == '\t') {
            *cursor = '\0';
            fields[count++] = cursor + 1;
        }
    }
    return count;
}

static int vm_ts_parse_node_record(char* record, int tree, int root,
                                   uint32_t* start_out, uint32_t* end_out,
                                   char* type_out, size_t type_capacity) {
    char* fields[9];
    (void)tree;
    (void)root;
    if (!record || !start_out || !end_out || !type_out || type_capacity == 0 ||
        vm_ts_split_tabs(record, fields, 9) != 9)
        return 0;
    char* endptr = NULL;
    unsigned long start = strtoul(fields[5], &endptr, 10);
    if (!endptr || *endptr) return 0;
    unsigned long finish = strtoul(fields[6], &endptr, 10);
    size_t type_len = strlen(fields[0]);
    if (!endptr || *endptr || start > UINT32_MAX || finish > UINT32_MAX ||
        start > finish || type_len == 0 || type_len >= type_capacity)
        return 0;
    *start_out = (uint32_t)start;
    *end_out = (uint32_t)finish;
    memcpy(type_out, fields[0], type_len + 1u);
    return 1;
}

static int vm_ts_store_node(VM* vm, int tree, int root, char* record) {
    if (!vm || tree <= 0 || tree >= (int)(sizeof(vm->ts_trees) / sizeof(vm->ts_trees[0])) ||
        !vm->ts_trees[tree].active)
        return -1;
    uint32_t start = 0;
    uint32_t end = 0;
    char type[128];
    if (!vm_ts_parse_node_record(record, tree, root, &start, &end,
                                 type, sizeof(type)))
        return -1;
    for (int i = 1; i < (int)(sizeof(vm->ts_nodes) / sizeof(vm->ts_nodes[0])); ++i) {
        if (!vm->ts_nodes[i].active) {
            vm->ts_nodes[i].active = 1;
            vm->ts_nodes[i].tree = tree;
            vm->ts_nodes[i].start = start;
            vm->ts_nodes[i].end = end;
            vm->ts_nodes[i].root = root;
            memcpy(vm->ts_nodes[i].type, type, strlen(type) + 1u);
            return i;
        }
    }
    return -1;
}

/** @brief Reverse a proper Scheme list, allocating a fresh chain of cons cells. */
static Value vm_reverse_list(VM* vm, Value list) {
    Value out = NIL_VAL;
    Value cur = list;
    while (cur.type == VAL_PAIR && is_valid_heap_ptr(vm, cur.as.ptr)) {
        HeapObject* cell = vm->heap.objects[cur.as.ptr];
        if (!cell || cell->type != HEAP_CONS) break;
        out = vm_cons_value(vm, cell->cons.car, out);
        cur = cell->cons.cdr;
    }
    return out;
}

/** Return the named children reported by the real pinned Tree-sitter runtime. */
static Value vm_ts_node_children_value(VM* vm, int node_handle) {
    if (!vm || node_handle <= 0 ||
        node_handle >= (int)(sizeof(vm->ts_nodes) / sizeof(vm->ts_nodes[0])) ||
        !vm->ts_nodes[node_handle].active)
        return BOOL_VAL(0);

    int tree_handle = vm->ts_nodes[node_handle].tree;
    if (tree_handle <= 0 ||
        tree_handle >= (int)(sizeof(vm->ts_trees) / sizeof(vm->ts_trees[0])) ||
        !vm->ts_trees[tree_handle].active)
        return BOOL_VAL(0);

    VmTsNodeChildrenFn children_fn = (VmTsNodeChildrenFn)(uintptr_t)
        vm_ts_symbol("eshkol_ts_node_children");
    if (!children_fn) return BOOL_VAL(0);
    uint32_t start = vm->ts_nodes[node_handle].root ? 0u : vm->ts_nodes[node_handle].start;
    uint32_t end = vm->ts_nodes[node_handle].root ? 0u : vm->ts_nodes[node_handle].end;
    int32_t count = 0;
    int32_t required = children_fn(tree_handle, start, end, NULL, 0, &count);
    if (required < 0 || count < 0) return BOOL_VAL(0);
    if (count == 0) return NIL_VAL;
    char* buffer = (char*)malloc((size_t)required + 1u);
    int* allocated = (int*)calloc((size_t)count, sizeof(int));
    if (!buffer || !allocated) {
        free(buffer);
        free(allocated);
        return BOOL_VAL(0);
    }
    int32_t written = children_fn(tree_handle, start, end, buffer,
                                  required + 1, &count);
    if (written != required) {
        free(buffer);
        free(allocated);
        return BOOL_VAL(0);
    }
    Value result = NIL_VAL;
    char* record = buffer;
    int ok = 1;
    int32_t stored = 0;
    for (int32_t i = 0; i < count; ++i) {
        size_t record_length = strlen(record);
        int child = vm_ts_store_node(vm, tree_handle, 0, record);
        if (child <= 0) { ok = 0; break; }
        allocated[stored++] = child;
        result = vm_cons_value(vm, INT_VAL((int64_t)child), result);
        if (vm->error) { ok = 0; break; }
        record += record_length + 1u;
    }
    if (!ok) {
        for (int32_t i = 0; i < stored; ++i)
            memset(&vm->ts_nodes[allocated[i]], 0, sizeof(vm->ts_nodes[allocated[i]]));
    }
    free(buffer);
    free(allocated);
    return ok ? vm_reverse_list(vm, result) : BOOL_VAL(0);
}

/** Build an association list for one exact Tree-sitter query capture. */
static Value vm_ts_match_value(VM* vm, int tree, char* record) {
    char* fields[7];
    if (vm_ts_split_tabs(record, fields, 7) != 7) return BOOL_VAL(0);
    char* endptr = NULL;
    unsigned long start_ul = strtoul(fields[1], &endptr, 10);
    if (!endptr || *endptr) return BOOL_VAL(0);
    unsigned long end_ul = strtoul(fields[2], &endptr, 10);
    if (!endptr || *endptr || start_ul > UINT32_MAX || end_ul > UINT32_MAX ||
        start_ul >= end_ul)
        return BOOL_VAL(0);
    uint32_t start = (uint32_t)start_ul;
    uint32_t end = (uint32_t)end_ul;
    VmTsNodeInfoFn info_fn = (VmTsNodeInfoFn)(uintptr_t)
        vm_ts_symbol("eshkol_ts_node_info");
    VmTsNodeTextFn text_fn = (VmTsNodeTextFn)(uintptr_t)
        vm_ts_symbol("eshkol_ts_node_text");
    if (!info_fn || !text_fn) return BOOL_VAL(0);

    int32_t info_required = info_fn(tree, start, end, NULL, 0);
    int32_t text_required = text_fn(tree, start, end, NULL, 0);
    if (info_required < 0 || text_required < 0) return BOOL_VAL(0);
    char* info = (char*)malloc((size_t)info_required + 1u);
    char* text = (char*)malloc((size_t)text_required + 1u);
    if (!info || !text) {
        free(info);
        free(text);
        return BOOL_VAL(0);
    }
    if (info_fn(tree, start, end, info, info_required + 1) != info_required ||
        text_fn(tree, start, end, text, text_required + 1) != text_required) {
        free(info);
        free(text);
        return BOOL_VAL(0);
    }
    uint32_t node_start = 0;
    uint32_t node_end = 0;
    char type[128];
    if (!vm_ts_parse_node_record(info, tree, 0, &node_start, &node_end,
                                 type, sizeof(type))) {
        free(info);
        free(text);
        return BOOL_VAL(0);
    }
    Value match = NIL_VAL;
    match = vm_cons_value(vm, vm_alist_entry(vm, "text", vm_string_value(vm, text, text_required)), match);
    match = vm_cons_value(vm, vm_alist_entry(vm, "end", INT_VAL((int64_t)end)), match);
    match = vm_cons_value(vm, vm_alist_entry(vm, "start", INT_VAL((int64_t)start)), match);
    match = vm_cons_value(vm, vm_alist_entry(vm, "type", vm_string_value(vm, type, -1)), match);
    match = vm_cons_value(vm, vm_alist_entry(vm, "capture", vm_string_value(vm, fields[0], -1)), match);
    free(info);
    free(text);
    return match;
}

static Value vm_ts_query_matches_value(VM* vm, int query, int tree) {
    if (!vm || query <= 0 ||
        query >= (int)(sizeof(vm->ts_queries) / sizeof(vm->ts_queries[0])) ||
        tree <= 0 || tree >= (int)(sizeof(vm->ts_trees) / sizeof(vm->ts_trees[0])) ||
        !vm->ts_queries[query].active || !vm->ts_trees[tree].active)
        return BOOL_VAL(0);
    VmTsQueryMatchesFn matches_fn = (VmTsQueryMatchesFn)(uintptr_t)
        vm_ts_symbol("eshkol_ts_query_matches");
    if (!matches_fn) return BOOL_VAL(0);
    int32_t count = 0;
    int32_t required = matches_fn(query, tree, 0, NULL, 0, &count);
    if (required < 0 || count < 0) return BOOL_VAL(0);
    if (count == 0) return NIL_VAL;
    char* buffer = (char*)malloc((size_t)required + 1u);
    if (!buffer) return BOOL_VAL(0);
    int32_t written = matches_fn(query, tree, 0, buffer, required + 1, &count);
    if (written != required) {
        free(buffer);
        return BOOL_VAL(0);
    }
    Value result = NIL_VAL;
    char* record = buffer;
    int ok = 1;
    for (int32_t i = 0; i < count; ++i) {
        size_t record_length = strlen(record);
        Value match = vm_ts_match_value(vm, tree, record);
        if (match.type == VAL_BOOL && !match.as.b) { ok = 0; break; }
        result = vm_cons_value(vm, match, result);
        if (vm->error) { ok = 0; break; }
        record += record_length + 1u;
    }
    free(buffer);
    return ok ? vm_reverse_list(vm, result) : BOOL_VAL(0);
}

/** @brief Look up `key` (by deep equality) in an association-list-shaped
 *         Value, writing its value into `*out`. Returns 1 on a hit. */
static int vm_json_alist_ref(VM* vm, Value obj, Value key, Value* out) {
    Value cur = obj;
    while (cur.type == VAL_PAIR && is_valid_heap_ptr(vm, cur.as.ptr)) {
        HeapObject* node = vm->heap.objects[cur.as.ptr];
        if (!node || node->type != HEAP_CONS) break;
        Value entry = node->cons.car;
        if (entry.type == VAL_PAIR && is_valid_heap_ptr(vm, entry.as.ptr)) {
            HeapObject* pair = vm->heap.objects[entry.as.ptr];
            if (pair && pair->type == HEAP_CONS &&
                vm_values_equal_deep(vm, pair->cons.car, key, 0)) {
                if (out) *out = pair->cons.cdr;
                return 1;
            }
        }
        cur = node->cons.cdr;
    }
    return 0;
}

/** @brief Look up the element at `index` in a proper list Value, writing it
 *         into `*out`. Returns 1 on a hit. */
static int vm_json_list_ref(VM* vm, Value obj, int index, Value* out) {
    if (index < 0) return 0;
    Value cur = obj;
    int i = 0;
    while (cur.type == VAL_PAIR && is_valid_heap_ptr(vm, cur.as.ptr)) {
        HeapObject* node = vm->heap.objects[cur.as.ptr];
        if (!node || node->type != HEAP_CONS) break;
        if (i == index) {
            if (out) *out = node->cons.car;
            return 1;
        }
        i++;
        cur = node->cons.cdr;
    }
    return 0;
}

/** @brief Walk a JSON-like Value (nested alists/lists/vectors) along a `path`
 *         list of keys/indices, returning the nested value found, or
 *         `default_value` if any step of the path doesn't resolve. */
static Value vm_json_get_in_value(VM* vm, Value obj, Value path, Value default_value) {
    Value current = obj;
    Value cur_path = path;
    while (cur_path.type == VAL_PAIR && is_valid_heap_ptr(vm, cur_path.as.ptr)) {
        HeapObject* node = vm->heap.objects[cur_path.as.ptr];
        if (!node || node->type != HEAP_CONS) return default_value;
        Value key = node->cons.car;
        Value next = NIL_VAL;
        int found = 0;

        if (current.type == VAL_PAIR) {
            if (key.type == VAL_INT || key.type == VAL_FLOAT)
                found = vm_json_list_ref(vm, current, (int)as_number(key), &next);
            if (!found)
                found = vm_json_alist_ref(vm, current, key, &next);
        } else if (current.type == VAL_VECTOR && is_valid_heap_ptr(vm, current.as.ptr) &&
                   (key.type == VAL_INT || key.type == VAL_FLOAT)) {
            VmVector* vec = (VmVector*)vm->heap.objects[current.as.ptr]->opaque.ptr;
            int idx = (int)as_number(key);
            if (vec && idx >= 0 && idx < vec->len) {
                next = vec->items[idx];
                found = 1;
            }
        }

        if (!found) return default_value;
        current = next;
        cur_path = node->cons.cdr;
    }
    return current;
}

/** @brief True if `key` is present as a key in association-list `alist`. */
static int vm_json_key_in_alist(VM* vm, Value alist, Value key) {
    Value ignored = NIL_VAL;
    return vm_json_alist_ref(vm, alist, key, &ignored);
}

/** @brief Shallow-merge two association lists: entries of `a` whose key
 *         appears in `b` are dropped, then all of `b`'s entries are
 *         appended, so `b` wins on key conflicts (up to 128 total entries). */
static Value vm_json_merge_value(VM* vm, Value a, Value b) {
    Value entries[128];
    int n = 0;
    Value cur = a;
    while (cur.type == VAL_PAIR && n < 128 && is_valid_heap_ptr(vm, cur.as.ptr)) {
        HeapObject* node = vm->heap.objects[cur.as.ptr];
        if (!node || node->type != HEAP_CONS) break;
        Value entry = node->cons.car;
        int overridden = 0;
        if (entry.type == VAL_PAIR && is_valid_heap_ptr(vm, entry.as.ptr)) {
            HeapObject* pair = vm->heap.objects[entry.as.ptr];
            if (pair && pair->type == HEAP_CONS)
                overridden = vm_json_key_in_alist(vm, b, pair->cons.car);
        }
        if (!overridden) entries[n++] = entry;
        cur = node->cons.cdr;
    }
    cur = b;
    while (cur.type == VAL_PAIR && n < 128 && is_valid_heap_ptr(vm, cur.as.ptr)) {
        HeapObject* node = vm->heap.objects[cur.as.ptr];
        if (!node || node->type != HEAP_CONS) break;
        entries[n++] = node->cons.car;
        cur = node->cons.cdr;
    }
    Value result = NIL_VAL;
    for (int i = n - 1; i >= 0; i--)
        result = vm_cons_value(vm, entries[i], result);
    return result;
}

typedef struct {
    char* data;
    size_t cap;
    size_t pos;
    int ok;
} VmJsonBuffer;

/** @brief Append a NUL-terminated string to a fixed-capacity VmJsonBuffer,
 *         marking `out->ok = 0` on overflow instead of writing past the end. */
static void vm_json_append(VmJsonBuffer* out, const char* s) {
    if (!out || !out->ok || !s) return;
    size_t len = strlen(s);
    if (out->pos + len >= out->cap) {
        out->ok = 0;
        return;
    }
    memcpy(out->data + out->pos, s, len);
    out->pos += len;
    out->data[out->pos] = '\0';
}

/** @brief Append one character to a VmJsonBuffer, marking `out->ok = 0` on overflow. */
static void vm_json_append_char(VmJsonBuffer* out, char c) {
    if (!out || !out->ok || out->pos + 1 >= out->cap) {
        if (out) out->ok = 0;
        return;
    }
    out->data[out->pos++] = c;
    out->data[out->pos] = '\0';
}

/** @brief Emit `level * indent` space characters for pretty-printed JSON indentation. */
static void vm_json_indent(VmJsonBuffer* out, int level, int indent) {
    for (int i = 0; i < level * indent; i++)
        vm_json_append_char(out, ' ');
}

static void vm_json_write_value(VM* vm, VmJsonBuffer* out, Value value, int level, int indent);

/** @brief Heuristic for JSON serialization: a non-empty proper list whose
 *         every element is a `(string-key . value)` pair is treated as a
 *         JSON object; otherwise (or if empty) it's serialized as an array. */
static int vm_json_list_is_object(VM* vm, Value list) {
    int saw = 0;
    Value cur = list;
    while (cur.type == VAL_PAIR && is_valid_heap_ptr(vm, cur.as.ptr)) {
        HeapObject* node = vm->heap.objects[cur.as.ptr];
        if (!node || node->type != HEAP_CONS) return 0;
        Value entry = node->cons.car;
        if (entry.type != VAL_PAIR || !is_valid_heap_ptr(vm, entry.as.ptr)) return 0;
        HeapObject* pair = vm->heap.objects[entry.as.ptr];
        if (!pair || pair->type != HEAP_CONS || pair->cons.car.type != VAL_STRING)
            return 0;
        saw = 1;
        cur = node->cons.cdr;
    }
    return saw && cur.type == VAL_NIL;
}

/** @brief Write a Scheme string Value as a JSON string literal, escaping
 *         `"`, `\`, and control characters (`\n`/`\r`/`\t` as short escapes,
 *         other control chars as `\u00XX`). */
static void vm_json_write_string(VM* vm, VmJsonBuffer* out, Value value) {
    VmString* s = vm_value_as_string(vm, value);
    vm_json_append_char(out, '"');
    if (s && s->data) {
        for (int64_t i = 0; i < s->byte_len; i++) {
            unsigned char c = (unsigned char)s->data[i];
            char tmp[8];
            switch (c) {
            case '"': vm_json_append(out, "\\\""); break;
            case '\\': vm_json_append(out, "\\\\"); break;
            case '\n': vm_json_append(out, "\\n"); break;
            case '\r': vm_json_append(out, "\\r"); break;
            case '\t': vm_json_append(out, "\\t"); break;
            default:
                if (c < 0x20) {
                    snprintf(tmp, sizeof(tmp), "\\u%04x", c);
                    vm_json_append(out, tmp);
                } else {
                    vm_json_append_char(out, (char)c);
                }
                break;
            }
        }
    }
    vm_json_append_char(out, '"');
}

/** @brief Serialize a Scheme list as a JSON array, recursing into
 *         vm_json_write_value() for each element and applying pretty-print
 *         indentation when `indent > 0`. */
static void vm_json_write_array(VM* vm, VmJsonBuffer* out, Value list, int level, int indent) {
    vm_json_append_char(out, '[');
    Value cur = list;
    int first = 1;
    while (cur.type == VAL_PAIR && is_valid_heap_ptr(vm, cur.as.ptr)) {
        HeapObject* node = vm->heap.objects[cur.as.ptr];
        if (!node || node->type != HEAP_CONS) break;
        if (!first) vm_json_append_char(out, ',');
        if (indent > 0) {
            vm_json_append_char(out, '\n');
            vm_json_indent(out, level + 1, indent);
        }
        vm_json_write_value(vm, out, node->cons.car, level + 1, indent);
        first = 0;
        cur = node->cons.cdr;
    }
    if (!first && indent > 0) {
        vm_json_append_char(out, '\n');
        vm_json_indent(out, level, indent);
    }
    vm_json_append_char(out, ']');
}

/** @brief Serialize an association list as a JSON object, writing each
 *         `(string-key . value)` pair as `"key": value`, with pretty-print
 *         indentation when `indent > 0`. */
static void vm_json_write_object(VM* vm, VmJsonBuffer* out, Value alist, int level, int indent) {
    vm_json_append_char(out, '{');
    Value cur = alist;
    int first = 1;
    while (cur.type == VAL_PAIR && is_valid_heap_ptr(vm, cur.as.ptr)) {
        HeapObject* node = vm->heap.objects[cur.as.ptr];
        if (!node || node->type != HEAP_CONS) break;
        Value entry = node->cons.car;
        if (entry.type == VAL_PAIR && is_valid_heap_ptr(vm, entry.as.ptr)) {
            HeapObject* pair = vm->heap.objects[entry.as.ptr];
            if (pair && pair->type == HEAP_CONS) {
                if (!first) vm_json_append_char(out, ',');
                if (indent > 0) {
                    vm_json_append_char(out, '\n');
                    vm_json_indent(out, level + 1, indent);
                }
                vm_json_write_string(vm, out, pair->cons.car);
                vm_json_append(out, indent > 0 ? ": " : ":");
                vm_json_write_value(vm, out, pair->cons.cdr, level + 1, indent);
                first = 0;
            }
        }
        cur = node->cons.cdr;
    }
    if (!first && indent > 0) {
        vm_json_append_char(out, '\n');
        vm_json_indent(out, level, indent);
    }
    vm_json_append_char(out, '}');
}

/** @brief Central JSON serialization dispatcher: maps nil→null, booleans,
 *         integers, floats (%.17g round-trip precision), strings (escaped),
 *         lists (object or array per vm_json_list_is_object()), and vectors
 *         (always arrays) to their JSON text form; anything else becomes "null". */
static void vm_json_write_value(VM* vm, VmJsonBuffer* out, Value value, int level, int indent) {
    char num[64];
    switch ((int)value.type) {
    case VAL_NIL:
        vm_json_append(out, "null");
        break;
    case VAL_BOOL:
        vm_json_append(out, value.as.b ? "true" : "false");
        break;
    case VAL_INT:
        snprintf(num, sizeof(num), "%lld", (long long)value.as.i);
        vm_json_append(out, num);
        break;
    case VAL_FLOAT:
        snprintf(num, sizeof(num), "%.17g", value.as.f);
        vm_json_append(out, num);
        break;
    case VAL_STRING:
    case VAL_SYMBOL:
        vm_json_write_string(vm, out, value);
        break;
    case VAL_PAIR:
        if (vm_json_list_is_object(vm, value))
            vm_json_write_object(vm, out, value, level, indent);
        else
            vm_json_write_array(vm, out, value, level, indent);
        break;
    case VAL_VECTOR: {
        if (!is_valid_heap_ptr(vm, value.as.ptr)) {
            vm_json_append(out, "null");
            break;
        }
        VmVector* vec = (VmVector*)vm->heap.objects[value.as.ptr]->opaque.ptr;
        vm_json_append_char(out, '[');
        for (int i = 0; vec && i < vec->len; i++) {
            if (i > 0) vm_json_append_char(out, ',');
            if (indent > 0) {
                vm_json_append_char(out, '\n');
                vm_json_indent(out, level + 1, indent);
            }
            vm_json_write_value(vm, out, vec->items[i], level + 1, indent);
        }
        if (vec && vec->len > 0 && indent > 0) {
            vm_json_append_char(out, '\n');
            vm_json_indent(out, level, indent);
        }
        vm_json_append_char(out, ']');
        break;
    }
    default:
        vm_json_append(out, "null");
        break;
    }
}

/** @brief Serialize `value` to a JSON string (indent clamped to [0,8] spaces
 *         per level; 0 means compact single-line output), into a 16KB-capped
 *         buffer. Returns #f on overflow. */
static Value vm_json_stringify_pretty_value(VM* vm, Value value, int indent) {
    char buf[16384];
    VmJsonBuffer out = {buf, sizeof(buf), 0, 1};
    buf[0] = '\0';
    if (indent < 0) indent = 0;
    if (indent > 8) indent = 8;
    vm_json_write_value(vm, &out, value, 0, indent);
    if (!out.ok) return BOOL_VAL(0);
    return vm_string_value(vm, out.data, (int64_t)out.pos);
}

/** @brief Resolve a named optional compression runtime hook (e.g. a
 *         gzip/zlib bridge), if the host binary links one. */
static VmCompressionAllocFn vm_compression_symbol(const char* name) {
    return (VmCompressionAllocFn)(uintptr_t)vm_runtime_symbol(name);
}

/** @brief True if the optional `eshkol_compression_available` runtime hook is
 *         linked and reports support. */
static int vm_compression_available(void) {
    typedef int32_t (*VmCompressionAvailableFn)(void);
    VmCompressionAvailableFn fn =
        (VmCompressionAvailableFn)(uintptr_t)
        vm_runtime_symbol("eshkol_compression_available");
    return fn && fn();
}

/** @brief Extract a raw byte pointer/length (bounded to int32_t) from a
 *         string or bytevector Value for passing to a compression FFI hook. */
static int vm_compression_input(VM* vm, Value value, const char** data, int32_t* len) {
    VmString* s = vm_value_as_string(vm, value);
    if (s && s->data && s->byte_len >= 0 && s->byte_len <= INT32_MAX) {
        *data = s->data;
        *len = (int32_t)s->byte_len;
        return 1;
    }
    VmBytevector* bv = vm_value_as_bytevector(vm, value);
    if (bv && bv->data && bv->len >= 0 && bv->len <= INT32_MAX) {
        *data = (const char*)bv->data;
        *len = (int32_t)bv->len;
        return 1;
    }
    return 0;
}

/** @brief Invoke the production allocating compression hook. The native zlib
 *         implementation grows decompression storage exactly as required and
 *         enforces the same 256 MiB bomb limit as the LLVM builtin adapter. */
static Value vm_compression_call(VM* vm, Value input,
                                 VmCompressionAllocFn fn) {
    const char* data = NULL;
    int32_t len = 0;
    VmCompressionFreeFn free_fn = (VmCompressionFreeFn)(uintptr_t)
        vm_runtime_symbol("eshkol_compression_free");
    if (!fn || !vm_compression_available() ||
        !free_fn || !vm_compression_input(vm, input, &data, &len))
        return BOOL_VAL(0);
    char* buf = NULL;
    int32_t n = 0;
    if (fn(data, len, 256 * 1024 * 1024, &buf, &n) != 0 || n < 0 || !buf) {
        if (buf) free_fn(buf);
        return BOOL_VAL(0);
    }
    VmBytevector* bv = vm_bv_make(&vm->heap.regions, n, 0);
    if (!bv) {
        free_fn(buf);
        return BOOL_VAL(0);
    }
    if (n > 0) memcpy(bv->data, buf, (size_t)n);
    free_fn(buf);
    int32_t ptr = heap_alloc(&vm->heap);
    if (ptr < 0) {
        vm->error = 1;
        return BOOL_VAL(0);
    }
    vm->heap.objects[ptr]->type = HEAP_BYTEVECTOR;
    vm->heap.objects[ptr]->opaque.ptr = bv;
    return (Value){.type = VAL_BYTEVECTOR, .as.ptr = ptr};
}

/** @brief Byte-level suffix test: does `s` end with `suffix`. */
static int vm_string_ends_with_bytes(VmString* s, VmString* suffix) {
    if (!s || !suffix || !s->data || !suffix->data) return 0;
    if (suffix->byte_len > s->byte_len) return 0;
    return memcmp(s->data + s->byte_len - suffix->byte_len,
                  suffix->data,
                  (size_t)suffix->byte_len) == 0;
}

/** @brief Find the character index of the first occurrence of `sub` in `s`
 *         at or after character index `start_idx`, decoding UTF-8 as it
 *         scans. Returns #f if not found (or if `start_idx` is out of range). */
static Value vm_string_index_of_value(VmString* s, VmString* sub, int64_t start_idx) {
    if (!s || !sub || !s->data || !sub->data) return BOOL_VAL(0);
    if (start_idx < 0) start_idx = 0;
    if (start_idx > s->char_len) return BOOL_VAL(0);
    if (sub->byte_len == 0) return INT_VAL(start_idx);
    int start_byte = vm_utf8_byte_offset(s->data, s->byte_len, (int)start_idx);
    if (start_byte < 0) start_byte = s->byte_len;
    for (int char_i = (int)start_idx, byte_i = start_byte;
         byte_i + sub->byte_len <= s->byte_len && char_i <= s->char_len;
         char_i++) {
        if (memcmp(s->data + byte_i, sub->data, (size_t)sub->byte_len) == 0)
            return INT_VAL(char_i);
        int next = byte_i;
        vm_utf8_decode(s->data, s->byte_len, &next);
        if (next <= byte_i) next = byte_i + 1;
        byte_i = next;
    }
    return BOOL_VAL(0);
}

/** @brief Pad `s` to `width` characters (clamped to 1M) by inserting the
 *         codepoint `cp` (default space if invalid) on the left or right per
 *         `left`. Returns `s` unchanged if it's already at least `width` chars. */
static Value vm_string_pad_value(VM* vm, VmString* s, int64_t width, int cp, int left) {
    if (!vm || !s || !s->data) return BOOL_VAL(0);
    if (width <= s->char_len) return vm_string_value(vm, s->data, s->byte_len);
    if (width > 1000000) width = 1000000;
    char enc[4];
    int enc_len = vm_utf8_encode(cp, enc);
    if (enc_len <= 0) {
        enc[0] = ' ';
        enc_len = 1;
    }
    int64_t pad_count = width - s->char_len;
    size_t out_len = (size_t)s->byte_len + (size_t)pad_count * (size_t)enc_len;
    char* out = (char*)malloc(out_len + 1);
    if (!out) return BOOL_VAL(0);
    char* p = out;
    if (!left) {
        memcpy(p, s->data, (size_t)s->byte_len);
        p += s->byte_len;
    }
    for (int64_t i = 0; i < pad_count; i++) {
        memcpy(p, enc, (size_t)enc_len);
        p += enc_len;
    }
    if (left) {
        memcpy(p, s->data, (size_t)s->byte_len);
        p += s->byte_len;
    }
    *p = '\0';
    Value result = vm_string_value(vm, out, (int64_t)out_len);
    free(out);
    return result;
}

#if defined(_WIN32) && !defined(ESHKOL_VM_WASM)
/** @brief Windows-only: append one argument to a CreateProcess command line
 *         buffer, quoting it and escaping embedded backslashes/quotes per
 *         the MSVCRT argv-parsing convention. Returns 0 on buffer overflow. */
static int vm_win_append_process_arg(char* out, size_t out_size, size_t* pos, const char* arg) {
    if (!out || !pos || !arg) return 0;

    if (*pos + 1 >= out_size) return 0;
    if (*pos > 0) out[(*pos)++] = ' ';

    if (*pos + 1 >= out_size) return 0;
    out[(*pos)++] = '"';

    size_t backslashes = 0;
    for (const char* p = arg; *p; ++p) {
        if (*p == '\\') {
            backslashes++;
            continue;
        }
        if (*p == '"') {
            while (backslashes > 0) {
                backslashes--;
                if (*pos + 2 >= out_size) return 0;
                out[(*pos)++] = '\\';
                out[(*pos)++] = '\\';
            }
            if (*pos + 2 >= out_size) return 0;
            out[(*pos)++] = '\\';
            out[(*pos)++] = '"';
            continue;
        }
        while (backslashes > 0) {
            backslashes--;
            if (*pos + 1 >= out_size) return 0;
            out[(*pos)++] = '\\';
        }
        if (*pos + 1 >= out_size) return 0;
        out[(*pos)++] = *p;
    }

    while (backslashes > 0) {
        backslashes--;
        if (*pos + 2 >= out_size) return 0;
        out[(*pos)++] = '\\';
        out[(*pos)++] = '\\';
    }

    if (*pos + 2 > out_size) return 0;
    out[(*pos)++] = '"';
    out[*pos] = '\0';
    return 1;
}

/** @brief Windows-only: build a full space-separated, quoted CreateProcess
 *         command line string from an argv array. */
static int vm_win_build_process_command_line(char* out, size_t out_size, char** argv, int argc) {
    if (!out || out_size == 0 || !argv || argc <= 0) return 0;
    size_t pos = 0;
    out[0] = '\0';
    for (int i = 0; i < argc; ++i) {
        if (!vm_win_append_process_arg(out, out_size, &pos, argv[i])) return 0;
    }
    return 1;
}
#endif

/** @brief Structural (deep) equality of two Values, recursing into pairs
 *         (with depth cap 128 against cycles/deep structures), comparing
 *         string contents byte-for-byte, treating int/float as
 *         numerically comparable, and unwrapping HEAP_FACT wrappers so a
 *         fact and its underlying value compare equal. Non-pair/string heap
 *         objects fall back to pointer identity. */
static int vm_values_equal_deep(VM* vm, Value a, Value b, int depth) {
    if (depth > 128) return 0;
    if (a.type != b.type) {
        if ((a.type == VAL_INT || a.type == VAL_FLOAT) &&
            (b.type == VAL_INT || b.type == VAL_FLOAT))
            return as_number(a) == as_number(b);
        return 0;
    }

    switch ((int)a.type) {
    case VAL_NIL:
        return 1;
    case VAL_INT:
        return a.as.i == b.as.i;
    case VAL_FLOAT:
        return a.as.f == b.as.f;
    case VAL_BOOL:
        return a.as.b == b.as.b;
    case VAL_STRING:
    case VAL_SYMBOL: {
        if (!is_valid_heap_ptr(vm, a.as.ptr) || !is_valid_heap_ptr(vm, b.as.ptr)) return 0;
        if (vm->heap.objects[a.as.ptr]->type != HEAP_STRING ||
            vm->heap.objects[b.as.ptr]->type != HEAP_STRING) return 0;
        VmString* sa = (VmString*)vm->heap.objects[a.as.ptr]->opaque.ptr;
        VmString* sb = (VmString*)vm->heap.objects[b.as.ptr]->opaque.ptr;
        return sa && sb && sa->byte_len == sb->byte_len &&
               memcmp(sa->data, sb->data, (size_t)sa->byte_len) == 0;
    }
    case VAL_PAIR: {
        if (!is_valid_heap_ptr(vm, a.as.ptr) || !is_valid_heap_ptr(vm, b.as.ptr)) return 0;
        HeapObject* oa = vm->heap.objects[a.as.ptr];
        HeapObject* ob = vm->heap.objects[b.as.ptr];
        if (oa->type == HEAP_FACT)
            return vm_values_equal_deep(vm, oa->cons.car, b, depth + 1);
        if (ob->type == HEAP_FACT)
            return vm_values_equal_deep(vm, a, ob->cons.car, depth + 1);
        if (oa->type != HEAP_CONS || ob->type != HEAP_CONS) return a.as.ptr == b.as.ptr;
        return vm_values_equal_deep(vm, oa->cons.car, ob->cons.car, depth + 1) &&
               vm_values_equal_deep(vm, oa->cons.cdr, ob->cons.cdr, depth + 1);
    }
    default:
        return a.as.ptr == b.as.ptr;
    }
}

#ifndef ESHKOL_VM_WASM
/** @brief Safety guard for recursive directory deletion: resolves `path` to
 *         its canonical form and rejects it if it matches a hardcoded list
 *         of critical system directories (`/`, `/usr`, `/etc`, `/Users`, etc). */
static int vm_directory_delete_forbidden_root(const char* path) {
    if (!path || !*path) return 1;

    char resolved[4096];
    const char* p = path;
    if (realpath(path, resolved)) p = resolved;

    static const char* forbidden[] = {
        "/", "/usr", "/bin", "/sbin", "/etc", "/var", "/home", "/Users",
        "/System", "/Library", "/Applications", "/private", "/private/tmp",
        NULL
    };

    for (int i = 0; forbidden[i]; i++) {
        if (strcmp(p, forbidden[i]) == 0) return 1;
    }
    return 0;
}

/** @brief POSIX recursive rm -rf: for a directory, recurses into every
 *         non-`.`/`..` entry (via lstat, so symlinks aren't followed into)
 *         then rmdir()s it; for anything else, unlink()s it directly.
 *         Depth-capped at 128 to guard against symlink cycles. */
static int vm_directory_delete_recursive_posix(const char* path, int depth) {
    if (!path || depth > 128) return 0;

    struct stat st;
    if (lstat(path, &st) != 0) return 0;

    if (S_ISDIR(st.st_mode) && !S_ISLNK(st.st_mode)) {
        DIR* dir = opendir(path);
        if (!dir) return 0;

        int ok = 1;
        struct dirent* ent;
        while ((ent = readdir(dir)) != NULL) {
            if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0)
                continue;

            char child[4096];
            int n = snprintf(child, sizeof(child), "%s/%s", path, ent->d_name);
            if (n <= 0 || n >= (int)sizeof(child)) {
                ok = 0;
                continue;
            }
            if (!vm_directory_delete_recursive_posix(child, depth + 1))
                ok = 0;
        }
        closedir(dir);

        if (rmdir(path) != 0) ok = 0;
        return ok;
    }

    return unlink(path) == 0;
}
#endif

/** @brief True if `c` is a path separator for the target platform (`/` or
 *         `\` on Windows, `/` only elsewhere). */
static int vm_path_is_separator(char c) {
#ifdef _WIN32
    return c == '/' || c == '\\';
#else
    return c == '/';
#endif
}

/** @brief The platform's canonical path separator character. */
static char vm_path_separator(void) {
#ifdef _WIN32
    return '\\';
#else
    return '/';
#endif
}

/** @brief Find the last path-separator character in `path`, or NULL if none. */
static const char* vm_path_last_separator(const char* path) {
    const char* last = NULL;
    if (!path) return NULL;
    for (const char* p = path; *p; ++p) {
        if (vm_path_is_separator(*p)) last = p;
    }
    return last;
}

/** @brief True if `path` is absolute in the platform's native sense (leading
 *         `/` on POSIX; drive-letter `C:\` or UNC `\\` prefix on Windows). */
static int vm_path_is_absolute_native(const char* path) {
    if (!path || path[0] == '\0') return 0;
#ifdef _WIN32
    size_t len = strlen(path);
    if (len >= 3 && isalpha((unsigned char)path[0]) &&
        path[1] == ':' && vm_path_is_separator(path[2])) {
        return 1;
    }
    return len >= 2 && vm_path_is_separator(path[0]) && vm_path_is_separator(path[1]);
#else
    return path[0] == '/';
#endif
}

/** @brief Read a byte range `[offset, offset+len)` of a file into a new
 *         bytevector via a memory-mapped read (mmap on POSIX,
 *         CreateFileMapping/MapViewOfFile on Windows, aligning the mapping to
 *         the platform's allocation granularity), avoiding a full-file
 *         buffered read for large files. `len < 0` means "to end of file".
 *         Returns NULL on any I/O error, out-of-range offset, or on WASM
 *         (unsupported). */
static VmBytevector* vm_file_mmap_copy_to_bytevector(VM* vm,
                                                     const char* path,
                                                     int64_t offset,
                                                     int64_t len) {
    if (!vm || !path || offset < 0) return NULL;

#if defined(ESHKOL_VM_WASM)
    (void)vm;
    (void)path;
    (void)offset;
    (void)len;
    return NULL;
#elif defined(_WIN32)
    HANDLE file = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL,
                              OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (file == INVALID_HANDLE_VALUE) return NULL;

    LARGE_INTEGER file_size;
    if (!GetFileSizeEx(file, &file_size) || file_size.QuadPart < 0 ||
        offset > file_size.QuadPart) {
        CloseHandle(file);
        return NULL;
    }

    int64_t available = file_size.QuadPart - offset;
    if (len < 0 || len > available) len = available;
    if (len < 0 || len > INT32_MAX) {
        CloseHandle(file);
        return NULL;
    }

    if (len == 0) {
        CloseHandle(file);
        return vm_bv_alloc(&vm->heap.regions, 0);
    }

    HANDLE mapping = CreateFileMappingA(file, NULL, PAGE_READONLY, 0, 0, NULL);
    if (!mapping) {
        CloseHandle(file);
        return NULL;
    }

    SYSTEM_INFO system_info;
    GetSystemInfo(&system_info);
    uint64_t granularity = system_info.dwAllocationGranularity
        ? (uint64_t)system_info.dwAllocationGranularity
        : 65536u;
    uint64_t offset_u = (uint64_t)offset;
    uint64_t aligned = offset_u - (offset_u % granularity);
    size_t delta = (size_t)(offset_u - aligned);
    uint64_t map_len_u = (uint64_t)delta + (uint64_t)len;
    if (map_len_u > (uint64_t)SIZE_MAX) {
        CloseHandle(mapping);
        CloseHandle(file);
        return NULL;
    }

    void* mapped = MapViewOfFile(mapping, FILE_MAP_READ,
                                 (DWORD)(aligned >> 32),
                                 (DWORD)(aligned & 0xffffffffu),
                                 (SIZE_T)map_len_u);
    if (!mapped) {
        CloseHandle(mapping);
        CloseHandle(file);
        return NULL;
    }

    VmBytevector* bv = vm_bv_alloc(&vm->heap.regions, (int)len);
    if (bv) {
        memcpy(bv->data, (const uint8_t*)mapped + delta, (size_t)len);
    }
    UnmapViewOfFile(mapped);
    CloseHandle(mapping);
    CloseHandle(file);
    return bv;
#else
    int fd = open(path, O_RDONLY);
    if (fd < 0) return NULL;

    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) ||
        offset > (int64_t)st.st_size) {
        close(fd);
        return NULL;
    }

    int64_t available = (int64_t)st.st_size - offset;
    if (len < 0 || len > available) len = available;
    if (len < 0 || len > INT32_MAX) {
        close(fd);
        return NULL;
    }

    if (len == 0) {
        close(fd);
        return vm_bv_alloc(&vm->heap.regions, 0);
    }

    long page = sysconf(_SC_PAGE_SIZE);
    if (page <= 0) page = 4096;
    int64_t aligned = offset - (offset % page);
    size_t delta = (size_t)(offset - aligned);
    size_t map_len = delta + (size_t)len;

    void* mapped = mmap(NULL, map_len, PROT_READ, MAP_PRIVATE, fd, (off_t)aligned);
    close(fd);
    if (mapped == MAP_FAILED) return NULL;

    VmBytevector* bv = vm_bv_alloc(&vm->heap.regions, (int)len);
    if (bv) {
        memcpy(bv->data, (const uint8_t*)mapped + delta, (size_t)len);
    }
    munmap(mapped, map_len);
    return bv;
#endif
}

/** @brief Bounds-checked strcpy: copies `src` into `dst` only if it
 *         (including NUL) fits within `dst_len`. Returns 0 on overflow. */
static int vm_path_copy_cstr(char* dst, size_t dst_len, const char* src) {
    if (!dst || dst_len == 0 || !src) return 0;
    size_t len = strlen(src);
    if (len >= dst_len) return 0;
    memcpy(dst, src, len + 1);
    return 1;
}

/** @brief Normalize a filesystem path: splits on separators, resolves `.`
 *         and `..` components (dropping a preceding segment for each `..`),
 *         preserves platform-specific absolute-path prefixes (drive letters
 *         and UNC `\\` prefixes on Windows, leading `/` on POSIX), and
 *         rejoins with the platform separator. Falls back to "." for an
 *         empty result. Returns 0 on any buffer-capacity overflow. */
static int vm_path_normalize_cstr(const char* input, char* result, size_t result_len) {
    if (!input || !result || result_len == 0) return 0;

    char buf[4096];
    if (!vm_path_copy_cstr(buf, sizeof(buf), input)) return 0;

    char* parts[256];
    int nparts = 0;
    char prefix[8] = "";
    char* scan = buf;
    int absolute = vm_path_is_absolute_native(buf);

#ifdef _WIN32
    size_t buf_len = strlen(buf);
    if (buf_len >= 2 && isalpha((unsigned char)buf[0]) && buf[1] == ':') {
        prefix[0] = buf[0];
        prefix[1] = ':';
        prefix[2] = 0;
        scan = buf + 2;
        if (vm_path_is_separator(*scan)) scan++;
    } else if (buf_len >= 2 && vm_path_is_separator(buf[0]) && vm_path_is_separator(buf[1])) {
        prefix[0] = vm_path_separator();
        prefix[1] = vm_path_separator();
        prefix[2] = 0;
        scan = buf + 2;
    } else if (vm_path_is_separator(buf[0])) {
        scan = buf + 1;
    }
    char* tok = strtok(scan, "/\\");
#else
    if (buf[0] == '/') scan = buf + 1;
    char* tok = strtok(scan, "/");
#endif

    while (tok && nparts < 256) {
        if (strcmp(tok, ".") == 0 || strcmp(tok, "") == 0) {
            /* skip */
        } else if (strcmp(tok, "..") == 0) {
            if (nparts > 0) nparts--;
        } else {
            parts[nparts++] = tok;
        }
#ifdef _WIN32
        tok = strtok(NULL, "/\\");
#else
        tok = strtok(NULL, "/");
#endif
    }

    size_t pos = 0;
    if (prefix[0]) {
        size_t prefix_len = strlen(prefix);
        if (prefix_len >= result_len) return 0;
        memcpy(result + pos, prefix, prefix_len);
        pos += prefix_len;
    }
    if (absolute &&
        !(prefix[0] == vm_path_separator() &&
          prefix[1] == vm_path_separator() &&
          prefix[2] == 0)) {
        if (pos >= result_len - 1) return 0;
        result[pos++] = vm_path_separator();
    }
    for (int i = 0; i < nparts; i++) {
        if (i > 0) {
            if (pos >= result_len - 1) return 0;
            result[pos++] = vm_path_separator();
        }
        size_t len = strlen(parts[i]);
        if (pos + len >= result_len) return 0;
        memcpy(result + pos, parts[i], len);
        pos += len;
    }

    if (pos == 0) {
        if (result_len < 2) return 0;
        result[pos++] = '.';
    }
    result[pos] = 0;
    return 1;
}

/** @brief Split `path` in place (via strtok, destroying separators) into up
 *         to `max_parts` non-empty component pointers. Returns the count. */
static int vm_path_split_mut(char* path, char** parts, int max_parts) {
    int nparts = 0;
#ifdef _WIN32
    char* tok = strtok(path, "/\\");
#else
    char* tok = strtok(path, "/");
#endif
    while (tok && nparts < max_parts) {
        if (*tok) parts[nparts++] = tok;
#ifdef _WIN32
        tok = strtok(NULL, "/\\");
#else
        tok = strtok(NULL, "/");
#endif
    }
    return nparts;
}

/** @brief Compute the relative path from `from` to `to`: normalizes both,
 *         falls back to `to`'s absolute form if their absoluteness or
 *         (on Windows) drive/UNC-server differ, otherwise finds the longest
 *         common path-component prefix and emits one `..` per remaining
 *         `from` component followed by `to`'s remaining components. */
static int vm_path_relative_cstr(const char* from, const char* to, char* result, size_t result_len) {
    if (!from || !to || !result || result_len == 0) return 0;

    char from_norm[4096];
    char to_norm[4096];
    if (!vm_path_normalize_cstr(from, from_norm, sizeof(from_norm)) ||
        !vm_path_normalize_cstr(to, to_norm, sizeof(to_norm))) {
        return 0;
    }

    int from_abs = vm_path_is_absolute_native(from_norm);
    int to_abs = vm_path_is_absolute_native(to_norm);
    if (from_abs != to_abs) return vm_path_copy_cstr(result, result_len, to_norm);

    char from_buf[4096];
    char to_buf[4096];
    if (!vm_path_copy_cstr(from_buf, sizeof(from_buf), from_norm) ||
        !vm_path_copy_cstr(to_buf, sizeof(to_buf), to_norm)) {
        return 0;
    }

    char* from_parts[256];
    char* to_parts[256];
    int n_from = vm_path_split_mut(from_buf, from_parts, 256);
    int n_to = vm_path_split_mut(to_buf, to_parts, 256);

#ifdef _WIN32
    if (from_abs && to_abs) {
        if (n_from > 0 && n_to > 0 &&
            strchr(from_parts[0], ':') && strchr(to_parts[0], ':') &&
            _stricmp(from_parts[0], to_parts[0]) != 0) {
            return vm_path_copy_cstr(result, result_len, to_norm);
        }
        if (from_norm[0] == '\\' && from_norm[1] == '\\' &&
            to_norm[0] == '\\' && to_norm[1] == '\\' &&
            (n_from < 2 || n_to < 2 ||
             _stricmp(from_parts[0], to_parts[0]) != 0 ||
             _stricmp(from_parts[1], to_parts[1]) != 0)) {
            return vm_path_copy_cstr(result, result_len, to_norm);
        }
    }
#endif

    int common = 0;
    while (common < n_from && common < n_to &&
#ifdef _WIN32
           _stricmp(from_parts[common], to_parts[common]) == 0
#else
           strcmp(from_parts[common], to_parts[common]) == 0
#endif
    ) {
        common++;
    }

    size_t pos = 0;
    for (int i = common; i < n_from; i++) {
        if (pos > 0) {
            if (pos >= result_len - 1) return 0;
            result[pos++] = vm_path_separator();
        }
        if (pos + 2 >= result_len) return 0;
        result[pos++] = '.';
        result[pos++] = '.';
    }
    for (int i = common; i < n_to; i++) {
        if (pos > 0) {
            if (pos >= result_len - 1) return 0;
            result[pos++] = vm_path_separator();
        }
        size_t len = strlen(to_parts[i]);
        if (pos + len >= result_len) return 0;
        memcpy(result + pos, to_parts[i], len);
        pos += len;
    }

    if (pos == 0) {
        if (result_len < 2) return 0;
        result[pos++] = '.';
    }
    result[pos] = 0;
    return 1;
}

/** @brief Extract the underlying datum from a knowledge-base fact Value: for
 *         a HEAP_FACT wrapper, unwraps to its stored car; for a plain cons,
 *         returns it as-is. Returns 0 for anything else. */
static int vm_kb_extract_fact_datum(VM* vm, Value fact_val, Value* out) {
    if (!out) return 0;
    if (fact_val.type == VAL_PAIR && is_valid_heap_ptr(vm, fact_val.as.ptr)) {
        HeapObject* obj = vm->heap.objects[fact_val.as.ptr];
        if (obj->type == HEAP_FACT) {
            *out = obj->cons.car;
            return 1;
        }
        if (obj->type == HEAP_CONS) {
            *out = fact_val;
            return 1;
        }
    }
    return 0;
}

/** @brief Extract the datum Value stored in an internal VmFact struct, if present. */
static int vm_kb_stored_fact_datum(VM* vm, VmFact* fact, Value* out) {
    if (!fact || !fact->has_datum || !out) return 0;
    if (!is_valid_heap_ptr(vm, fact->datum_ptr)) return 0;
    *out = PAIR_VAL(fact->datum_ptr);
    return 1;
}

/** @brief True if a fact's datum is a `(predicate . args)` pair whose car
 *         deep-equals `predicate`. */
static int vm_kb_fact_predicate_matches(VM* vm, VmFact* fact, Value predicate) {
    Value datum;
    if (!vm_kb_stored_fact_datum(vm, fact, &datum)) return 0;
    if (datum.type != VAL_PAIR || !is_valid_heap_ptr(vm, datum.as.ptr)) return 0;
    HeapObject* obj = vm->heap.objects[datum.as.ptr];
    if (obj->type != HEAP_CONS) return 0;
    return vm_values_equal_deep(vm, obj->cons.car, predicate, 0);
}

/* ══════════════════════════════════════════════════════════════════════════
 * Logic-variable representation — ONE definition for the whole engine
 *
 * Before this bridge existed the VM answered "is this a logic variable?"
 * in three mutually incompatible ways: the KB pattern matcher accepted
 * only a VAL_STRING beginning `?`, `unify` (fid 502) wanted a bare
 * VAL_INT variable id, and `logic-var?` (fid 501) tested for a
 * HEAP_LOGIC_VAR object that nothing ever constructed.  A quoted `?x`
 * compiles to a VAL_SYMBOL, which satisfied none of them, so the
 * documented `(kb-query kb '(parent alice ?child))` could never match.
 *
 * The documented public contract governs: a `?`-prefixed token IS a logic
 * variable, in a quoted datum exactly as in argument position.  Every
 * dispatch site below now routes through vm_logic_var_id_of() /
 * vm_value_is_logic_var(), and terms cross into vm_logic.c's real
 * unification engine through vm_logic_term_from_value(), so the VM and
 * the native LLVM runtime implement one semantics rather than two.
 * ══════════════════════════════════════════════════════════════════════════ */

/* Term KINDs (VM_TERM_KIND_*) are defined in vm_logic.c, next to the term
 * type they annotate, because the substitution printer there needs them too. */

#define VM_LOGIC_TERM_MAX_DEPTH 64


/** @brief Read the text of a VAL_SYMBOL / VAL_STRING value.
 * @return 1 and fills @p out_text/@p out_len (and @p out_kind with
 *         VM_TERM_KIND_SYMBOL or VM_TERM_KIND_STRING) when @p value is a
 *         heap-backed symbol or string; 0 otherwise. */
static int vm_logic_text_of(VM* vm, Value value, const char** out_text,
                            int* out_len, int* out_kind) {
    if (!vm) return 0;
    if (value.type != VAL_SYMBOL && value.type != VAL_STRING) return 0;
    if (!is_valid_heap_ptr(vm, value.as.ptr)) return 0;
    HeapObject* obj = vm->heap.objects[value.as.ptr];
    if (!obj || obj->type != HEAP_STRING || !obj->opaque.ptr) return 0;
    VmString* s = (VmString*)obj->opaque.ptr;
    if (!s || !s->data || s->byte_len < 0) return 0;
    if (out_text) *out_text = s->data;
    if (out_len)  *out_len  = s->byte_len;
    if (out_kind) *out_kind = (value.type == VAL_SYMBOL) ? VM_TERM_KIND_SYMBOL
                                                         : VM_TERM_KIND_STRING;
    return 1;
}

/**
 * @brief THE logic-variable predicate for the VM.
 *
 * A value is a logic variable when it is
 *   - a `?`-prefixed SYMBOL — `?x`, `'?x`, `'(parent alice ?child)`, or a
 *     symbol produced at runtime by `read` / `string->symbol` / `kb-load`;
 *   - a HEAP_LOGIC_VAR heap object — reserved for a first-class VM
 *     logic-variable object; recognised here so the type stays live.
 *
 * A `?`-prefixed STRING is deliberately NOT a logic variable: `"?x"` is a
 * string, and the native runtime treats it as one.  (The old KB matcher
 * accepted only that spelling, which is precisely why the documented
 * symbol spelling never matched.)
 *
 * The name — `?` included — is what gets interned, so `?x` denotes the
 * same variable however it was spelled.
 *
 * @return 1 and, if @p out_id is non-NULL, the interned variable id.
 */
static int vm_logic_var_id_of(VM* vm, Value value, uint64_t* out_id) {
    const char* text = NULL;
    int len = 0, kind = 0;

    if (value.type == VAL_PAIR && is_valid_heap_ptr(vm, value.as.ptr)) {
        HeapObject* obj = vm->heap.objects[value.as.ptr];
        if (obj && obj->type == HEAP_LOGIC_VAR) {
            if (out_id) *out_id = (uint64_t)obj->cons.car.as.i;
            return 1;
        }
    }

    if (!vm_logic_text_of(vm, value, &text, &len, &kind)) return 0;
    if (kind != VM_TERM_KIND_SYMBOL) return 0;
    if (len < 2 || text[0] != '?') return 0;

    if (out_id) {
        char stack_buf[128];
        char* name = (len < (int)sizeof(stack_buf))
            ? stack_buf
            : (char*)malloc((size_t)len + 1);
        if (!name) return 0;
        memcpy(name, text, (size_t)len);
        name[len] = '\0';
        *out_id = vm_make_logic_var(name);
        if (name != stack_buf) free(name);
    }
    return 1;
}

/** @brief Boolean form of vm_logic_var_id_of(); this is what `logic-var?`
 *         (fid 501) answers with, so the predicate and the pattern matcher
 *         can never disagree again. */
static int vm_value_is_logic_var(VM* vm, Value value) {
    return vm_logic_var_id_of(vm, value, NULL);
}

/* Bridge: VM Value <-> vm_logic.c VmValue term. */
static VmValue vm_logic_term_from_value(VM* vm, Value v, int depth);
static VmFact* vm_logic_fact_from_datum(VM* vm, Value datum, int depth);

/** @brief Build a VmValue term whose identity is the VM heap slot itself.
 *         Used for values with no structural term encoding (closures,
 *         tensors, ports): they unify only with themselves. */
static VmValue vm_logic_term_opaque(Value v) {
    VmValue t;
    memset(&t, 0, sizeof(t));
    t.type = VM_VAL_HEAP_PTR;
    t.flags = VM_TERM_KIND_OPAQUE;
    /* Tag in the high half so two different value types sharing a heap slot
     * index (or a garbage `as.ptr` on a non-pointer tag) never unify. */
    t.data.ptr_val = ((uint64_t)(uint32_t)v.type << 32) | (uint64_t)(uint32_t)v.as.ptr;
    return t;
}

/**
 * @brief Convert a VM `Value` into a unification term.
 *
 * Ground symbols and strings are interned (vm_logic_intern_text) so that
 * two separately allocated spellings of `alice` are pointer-equal terms —
 * without that, no ground argument could ever unify.  Proper lists become
 * nested VmFacts, which is what gives structural (nested-pattern)
 * unification; improper lists and unrepresentable objects degrade to
 * identity-only opaque terms rather than silently matching.
 */
static VmValue vm_logic_term_from_value(VM* vm, Value v, int depth) {
    VmValue t;
    memset(&t, 0, sizeof(t));

    uint64_t var_id = 0;
    if (vm_logic_var_id_of(vm, v, &var_id) && var_id != UINT64_MAX) {
        t.type = VM_VAL_LOGIC_VAR;
        t.flags = VM_TERM_KIND_PLAIN;
        t.data.int_val = (int64_t)var_id;
        return t;
    }

    switch (v.type) {
        case VAL_NIL:
            t.type = VM_VAL_NULL;
            return t;
        case VAL_INT:
            t.type = VM_VAL_INT64;
            t.data.int_val = v.as.i;
            return t;
        case VAL_FLOAT:
            t.type = VM_VAL_DOUBLE;
            t.data.double_val = v.as.f;
            return t;
        case VAL_BOOL:
            t.type = VM_VAL_BOOL;
            t.data.int_val = v.as.b ? 1 : 0;
            return t;
        default:
            break;
    }

    const char* text = NULL;
    int len = 0, kind = 0;
    if (vm_logic_text_of(vm, v, &text, &len, &kind)) {
        /* Interning gives equal ground text one pointer, which is the fast
         * path in vm_values_equal.  If the pool is full we still hand over the
         * heap string's own NUL-terminated arena text (VmString.data) rather
         * than degrading to an identity-only term: vm_values_equal falls back
         * to strcmp, so a full pool costs a comparison and never a match. */
        const char* interned = vm_logic_intern_text(text, len, kind);
        t.type = VM_VAL_HEAP_PTR;
        t.flags = (uint8_t)kind;
        t.data.ptr_val = (uint64_t)(uintptr_t)(interned ? interned : text);
        return t;
    }

    if (v.type == VAL_PAIR && depth < VM_LOGIC_TERM_MAX_DEPTH &&
        is_valid_heap_ptr(vm, v.as.ptr)) {
        HeapObject* obj = vm->heap.objects[v.as.ptr];
        if (obj && (obj->type == HEAP_CONS || obj->type == HEAP_FACT)) {
            VmFact* nested = vm_logic_fact_from_datum(vm, v, depth + 1);
            if (nested) {
                t.type = VM_VAL_HEAP_PTR;
                t.flags = VM_TERM_KIND_FACT;
                t.data.ptr_val = (uint64_t)(uintptr_t)nested;
                return t;
            }
        }
    }

    if (v.type == VAL_NIL) { t.type = VM_VAL_NULL; return t; }
    return vm_logic_term_opaque(v);
}

/**
 * @brief Convert a `(predicate arg ...)` datum list (or a HEAP_FACT
 *        wrapper around one) into a VmFact suitable for vm_unify().
 *
 * When the list head is a ground symbol or string it becomes the fact's
 * interned predicate and the tail becomes the arguments — matching the
 * native engine, whose predicate/arity pre-filter this mirrors.  When the
 * head is anything else (a number, a logic variable, a nested list) the
 * predicate is left 0, which the query pre-filter treats as "matches any
 * predicate", and every element becomes an argument.
 *
 * @return NULL for a non-list, an improper list, or on allocation failure.
 */
static VmFact* vm_logic_fact_from_datum(VM* vm, Value datum, int depth) {
    if (depth > VM_LOGIC_TERM_MAX_DEPTH) return NULL;
    if (datum.type != VAL_PAIR || !is_valid_heap_ptr(vm, datum.as.ptr)) return NULL;

    HeapObject* obj = vm->heap.objects[datum.as.ptr];
    if (obj && obj->type == HEAP_FACT) {
        return vm_logic_fact_from_datum(vm, obj->cons.car, depth);
    }
    if (!obj || obj->type != HEAP_CONS) return NULL;

    /* Count elements and reject improper lists (no faithful term form). */
    int n = 0;
    Value cur = datum;
    while (cur.type == VAL_PAIR && is_valid_heap_ptr(vm, cur.as.ptr)) {
        HeapObject* c = vm->heap.objects[cur.as.ptr];
        if (!c || c->type != HEAP_CONS) return NULL;
        n++;
        cur = c->cons.cdr;
        if (n > 4096) return NULL;
    }
    if (cur.type != VAL_NIL) return NULL;

    /* Head becomes the predicate only when it is a GROUND symbol/string. */
    Value head = vm->heap.objects[datum.as.ptr]->cons.car;
    uint64_t predicate = 0;
    int first_arg = 0;
    const char* text = NULL;
    int len = 0, kind = 0;
    if (!vm_value_is_logic_var(vm, head) &&
        vm_logic_text_of(vm, head, &text, &len, &kind)) {
        /* As above: the heap string's own text is the fallback when the pool
         * is full, and vm_unify_facts compares predicates by strcmp when the
         * pointers differ. */
        const char* interned = vm_logic_intern_text(text, len, kind);
        predicate = (uint64_t)(uintptr_t)(interned ? interned : text);
        first_arg = 1;
    }

    int arity = n - first_arg;
    VmValue* args = NULL;
    if (arity > 0) {
        args = (VmValue*)vm_alloc(&vm->heap.regions, (size_t)arity * sizeof(VmValue));
        if (!args) return NULL;
        cur = datum;
        for (int i = 0; i < first_arg; i++)
            cur = vm->heap.objects[cur.as.ptr]->cons.cdr;
        for (int i = 0; i < arity; i++) {
            /* Read car AND cdr before recursing: heap_alloc can grow
             * vm->heap.objects, so a HeapObject* must not be held across a
             * call that might allocate. */
            HeapObject* c = vm->heap.objects[cur.as.ptr];
            Value elem = c->cons.car;
            Value next = c->cons.cdr;
            args[i] = vm_logic_term_from_value(vm, elem, depth + 1);
            cur = next;
        }
    }

    return vm_make_fact_obj(&vm->heap.regions, predicate, args, arity);
}

/** @brief Materialise a heap-backed VAL_SYMBOL / VAL_STRING from interned
 *         term text, so a substitution binding can be handed back to
 *         Scheme code as an ordinary value. */
static Value vm_logic_value_from_text(VM* vm, const char* text, int kind) {
    if (!text) return NIL_VAL;
    VmString* s = vm_string_from_cstr(&vm->heap.regions, text);
    if (!s) return NIL_VAL;
    int32_t ptr = heap_alloc(&vm->heap);
    if (ptr < 0) return NIL_VAL;
    vm->heap.objects[ptr]->type = HEAP_STRING;
    vm->heap.objects[ptr]->opaque.ptr = s;
    Value out;
    out.type = (kind == VM_TERM_KIND_STRING) ? VAL_STRING : VAL_SYMBOL;
    out.as.ptr = ptr;
    return out;
}

/**
 * @brief Convert a unification term back into a VM `Value` — the inverse of
 *        vm_logic_term_from_value(), used by `walk` and by substitution
 *        display.  Facts are rebuilt as `(predicate arg ...)` lists (or a
 *        bare argument list when the fact carries no predicate), which is
 *        exactly the shape they were read from.
 */
static Value vm_logic_value_from_term(VM* vm, const VmValue* t, int depth) {
    if (!t || depth > VM_LOGIC_TERM_MAX_DEPTH) return NIL_VAL;
    switch (t->type) {
        case VM_VAL_NULL:   return NIL_VAL;
        case VM_VAL_INT64:  return INT_VAL(t->data.int_val);
        case VM_VAL_DOUBLE: return FLOAT_VAL(t->data.double_val);
        case VM_VAL_BOOL:   return BOOL_VAL((int)t->data.int_val);
        case VM_VAL_LOGIC_VAR: {
            const char* name = vm_logic_var_name((uint64_t)t->data.int_val);
            return name ? vm_logic_value_from_text(vm, name, VM_TERM_KIND_SYMBOL)
                        : NIL_VAL;
        }
        case VM_VAL_HEAP_PTR:
            switch (t->flags) {
                case VM_TERM_KIND_SYMBOL:
                case VM_TERM_KIND_STRING:
                    return vm_logic_value_from_text(
                        vm, (const char*)(uintptr_t)t->data.ptr_val, t->flags);
                case VM_TERM_KIND_OPAQUE: {
                    Value out;
                    out.type = (ValType)(uint32_t)(t->data.ptr_val >> 32);
                    out.as.ptr = (int32_t)(uint32_t)t->data.ptr_val;
                    return out;
                }
                case VM_TERM_KIND_FACT: {
                    VmFact* f = (VmFact*)(uintptr_t)t->data.ptr_val;
                    if (!f) return NIL_VAL;
                    Value list = NIL_VAL;
                    for (int i = f->arity - 1; i >= 0; i--) {
                        Value el = vm_logic_value_from_term(vm, &f->args[i], depth + 1);
                        int32_t p = heap_alloc(&vm->heap);
                        if (p < 0) return NIL_VAL;
                        vm->heap.objects[p]->type = HEAP_CONS;
                        vm->heap.objects[p]->cons.car = el;
                        vm->heap.objects[p]->cons.cdr = list;
                        list = PAIR_VAL(p);
                    }
                    if (f->predicate) {
                        Value head = vm_logic_value_from_text(
                            vm, (const char*)(uintptr_t)f->predicate,
                            VM_TERM_KIND_SYMBOL);
                        int32_t p = heap_alloc(&vm->heap);
                        if (p < 0) return NIL_VAL;
                        vm->heap.objects[p]->type = HEAP_CONS;
                        vm->heap.objects[p]->cons.car = head;
                        vm->heap.objects[p]->cons.cdr = list;
                        list = PAIR_VAL(p);
                    }
                    return list;
                }
                default: return NIL_VAL;
            }
        default: return NIL_VAL;
    }
}

/** @brief Push a substitution onto the VM stack as a VAL_SUBST heap value, or
 *         `#f` when unification failed — the documented `(unify t1 t2 s) ->
 *         Substitution | #f`.  (kb-query's no-match result stays `()`: that
 *         one really is an empty list of solutions.) */
static void vm_logic_push_subst(VM* vm, VmSubstitution* s) {
    if (!s) { vm_push(vm, BOOL_VAL(0)); return; }
    VM_PUSH_HEAP_OPAQUE(vm, HEAP_SUBST, VAL_SUBST, s);
}

/** @brief Query the terminal for the cursor's current row/column via the
 *         DSR (`\033[6n`) escape sequence: temporarily switches stdin to raw
 *         non-blocking mode, writes the query, polls (100ms timeout) for the
 *         `\033[row;colR` reply, and restores the terminal mode. Returns 0
 *         (with row/col left at 0) if stdin/stdout aren't ttys, the terminal
 *         doesn't respond, or on WASM/Windows. */
static int vm_query_terminal_cursor(int* row, int* col) {
    if (row) *row = 0;
    if (col) *col = 0;
#if defined(ESHKOL_VM_WASM) || defined(_WIN32)
    return 0;
#else
    if (!row || !col) return 0;
    if (!isatty(STDIN_FILENO) || !isatty(STDOUT_FILENO)) return 0;

    struct termios orig;
    int restore = 0;
    if (tcgetattr(STDIN_FILENO, &orig) == 0) {
        struct termios raw = orig;
        raw.c_lflag &= ~(ICANON | ECHO);
        raw.c_cc[VMIN] = 0;
        raw.c_cc[VTIME] = 0;
        if (tcsetattr(STDIN_FILENO, TCSANOW, &raw) == 0) restore = 1;
    }

    int ok = 0;
    char buf[32];
    int i = 0;
    if (write(STDOUT_FILENO, "\033[6n", 4) == 4) {
        while (i < (int)sizeof(buf) - 1) {
            struct pollfd pfd = { .fd = STDIN_FILENO, .events = POLLIN };
            if (poll(&pfd, 1, 100) <= 0) break;
            if (read(STDIN_FILENO, &buf[i], 1) != 1) break;
            if (buf[i++] == 'R') break;
        }
        buf[i] = '\0';
        ok = (sscanf(buf, "\033[%d;%dR", row, col) == 2) ||
             (sscanf(buf, "\033[%d;%d", row, col) == 2);
    }

    if (restore) tcsetattr(STDIN_FILENO, TCSANOW, &orig);
    if (!ok) {
        *row = 0;
        *col = 0;
    }
    return ok;
#endif
}

/** @brief Safely unwrap a VAL_AD_TAPE Value to its underlying AdTape*, or
 *         NULL if the value isn't a valid heap-backed AD tape. */
static AdTape* vm_ad_tape_from_value(VM* vm, Value tape_val) {
    if (tape_val.type != VAL_AD_TAPE) return NULL;
    if (!is_heap_type(vm, tape_val, HEAP_AD_TAPE)) return NULL;
    return (AdTape*)vm->heap.objects[tape_val.as.ptr]->opaque.ptr;
}

/* ESH-0226: centralized, type-checked tensor-operand unpack.
 *
 * Every tensor op below must route its tensor operand through this helper
 * instead of blindly reinterpreting the heap pointer as a VmTensor* (the
 * naive `(VmTensor*)vm->heap.objects[v.as.ptr]->opaque.ptr` pattern segfaults
 * whenever the operand is actually some other heap-allocated type). Mirrors
 * the LLVM-path invariant already enforced natively via
 * eshkol_tensor_operand_checked() (lib/core/runtime_tensor_alloc.cpp,
 * ESH-0069): a bare vector literal such as #(1.0 2.0 3.0 4.0) is a
 * first-class argument to tensor ops (matmul, reshape, ...) in documented
 * Eshkol programs, so it must be coerced to a fresh 1-D tensor rather than
 * rejected or, worse, misread as one.
 *
 *   (a) v is already a tensor -> return its VmTensor* unchanged (zero-copy).
 *   (b) v is a homogeneous numeric vector (every element int or float) ->
 *       coerce to a fresh 1-D tensor.
 *   (c) anything else -> clean VM error (vm->error = 1), no fabricated
 *       value, no crash.
 */
/** @brief Extract a shape / index list of ANY rank into arena-backed storage.
 *
 * The fixed `int64_t shape[8]` + vm_extract_shape(..., 8) idiom this replaces
 * silently dropped every dimension past the eighth, so a rank-9 shape became a
 * rank-8 tensor with a different element count. The rank is now read from the
 * list itself: a proper list of dimensions of any length, or a bare number
 * (rank-1), with no ceiling.
 *
 * @param out_ndims receives the dimension count (0 on failure)
 * @return arena-backed dimensions, or NULL for an empty/unusable shape.
 */
static int64_t* vm_extract_shape_dyn(VM* vm, Value shape_val, int* out_ndims) {
    if (out_ndims) *out_ndims = 0;
    int64_t n = 0;
    VmVector* svec = NULL;
    if (shape_val.type == VAL_PAIR) {
        Value cur = shape_val;
        while (cur.type == VAL_PAIR && is_valid_heap_ptr(vm, cur.as.ptr)) {
            n++;
            cur = vm->heap.objects[cur.as.ptr]->cons.cdr;
        }
    } else if (shape_val.type == VAL_VECTOR && is_valid_heap_ptr(vm, shape_val.as.ptr)) {
        /* A shape/index given as a vector is as valid as a list; the old
         * vm_extract_shape() fell through to its scalar branch and produced a
         * rank-1 shape of 0 for it. */
        svec = (VmVector*)vm->heap.objects[shape_val.as.ptr]->opaque.ptr;
        n = svec ? (int64_t)svec->len : 0;
    } else {
        n = 1;   /* a bare dimension is a rank-1 shape (matches vm_extract_shape) */
    }
    if (n <= 0) return NULL;
    if ((uint64_t)n > SIZE_MAX / sizeof(int64_t)) return NULL;
    int64_t* dims = (int64_t*)vm_alloc(&vm->heap.regions, (size_t)n * sizeof(int64_t));
    if (!dims) { vm->error = 1; return NULL; }
    if (svec) {
        for (int64_t i = 0; i < n; i++) dims[i] = (int64_t)as_number_vm(vm, svec->items[i]);
    } else if (shape_val.type == VAL_PAIR) {
        int64_t i = 0;
        Value cur = shape_val;
        while (cur.type == VAL_PAIR && is_valid_heap_ptr(vm, cur.as.ptr) && i < n) {
            dims[i++] = (int64_t)as_number(vm->heap.objects[cur.as.ptr]->cons.car);
            cur = vm->heap.objects[cur.as.ptr]->cons.cdr;
        }
        n = i;
    } else {
        dims[0] = (int64_t)as_number(shape_val);
    }
    if (n <= 0) return NULL;
    if (out_ndims) *out_ndims = (int)n;
    return dims;
}

/* Validate shape values before converting them; indexing keeps its separate
 * coercion contract. Integer payloads must never round-trip through double. */
static int64_t* vm_extract_tensor_shape_dyn(VM* vm, Value shape_val,
                                            int* out_ndims) {
    if (out_ndims) *out_ndims = 0;
    VmVector* vec = NULL;
    int64_t count = 0;
    if (shape_val.type == VAL_INT) count = 1;
    else if (shape_val.type == VAL_VECTOR && is_valid_heap_ptr(vm, shape_val.as.ptr)) {
        vec = (VmVector*)vm->heap.objects[shape_val.as.ptr]->opaque.ptr;
        if (!vec) return NULL;
        count = vec->len;
    } else if (shape_val.type == VAL_PAIR) {
        Value cur = shape_val;
        while (cur.type == VAL_PAIR && is_valid_heap_ptr(vm, cur.as.ptr)) {
            if (vm->heap.objects[cur.as.ptr]->cons.car.type != VAL_INT) return NULL;
            count++;
            cur = vm->heap.objects[cur.as.ptr]->cons.cdr;
        }
        if (cur.type != VAL_NIL) return NULL;
    } else return NULL;
    if (count <= 0 || count > INT_MAX || (uint64_t)count > SIZE_MAX / sizeof(int64_t)) return NULL;
    int64_t* dims = (int64_t*)vm_alloc(&vm->heap.regions, (size_t)count * sizeof(int64_t));
    if (!dims) return NULL;
    Value cur = shape_val;
    for (int64_t i = 0; i < count; ++i) {
        Value dim = vec ? vec->items[i] : shape_val;
        if (shape_val.type == VAL_PAIR) {
            dim = vm->heap.objects[cur.as.ptr]->cons.car;
            cur = vm->heap.objects[cur.as.ptr]->cons.cdr;
        }
        if (dim.type == VAL_INT) dims[i] = dim.as.i;
        else if (vec && dim.type == VAL_FLOAT && isfinite(dim.as.f) &&
                 dim.as.f >= 0.0 && dim.as.f < 0x1p63 && floor(dim.as.f) == dim.as.f)
            dims[i] = (int64_t)dim.as.f;
        else return NULL;
    }
    if (out_ndims) *out_ndims = (int)count;
    return dims;
}

/* #322: measure the row-major (leftmost-spine) shape of a possibly-nested
 * numeric vector, so a nested vector literal like #(#(1 2) #(3 4)) can be
 * coerced to an N-D tensor exactly as the native reader materializes it (a
 * nested numeric literal IS a tensor natively). Walks element[0] down each
 * nesting level, recording each vector length as one dimension. Returns the
 * rank (>= 1), or -1 on a malformed level. The nesting depth is the literal's
 * own, so there is no rank ceiling: vm_vec_shape_depth() measures the spine
 * first and the caller allocates that many dimensions. The result is only a
 * candidate shape; vm_vec_fill validates rectangularity. */
static int vm_vec_shape_depth(VM* vm, Value v) {
    int rank = 0;
    while (v.type == VAL_VECTOR && is_valid_heap_ptr(vm, v.as.ptr)) {
        VmVector* vec = (VmVector*)vm->heap.objects[v.as.ptr]->opaque.ptr;
        if (!vec) return -1;
        rank++;
        if (vec->len <= 0) break;   /* empty level: no deeper spine to follow */
        v = vec->items[0];
    }
    return rank;
}

static int vm_vec_shape(VM* vm, Value v, int64_t* shape, int max_dims) {
    int rank = 0;
    while (v.type == VAL_VECTOR && is_valid_heap_ptr(vm, v.as.ptr)) {
        VmVector* vec = (VmVector*)vm->heap.objects[v.as.ptr]->opaque.ptr;
        if (!vec) return -1;
        if (rank >= max_dims) return -1;
        shape[rank++] = vec->len;
        if (vec->len <= 0) break;   /* empty level: no deeper spine to follow */
        v = vec->items[0];
    }
    return rank;
}

/* #322: recursively flatten a nested numeric vector into `out` in row-major
 * order, validating it against `shape[depth..rank)`. A ragged sub-vector
 * (length != shape[depth]) or a non-numeric leaf is a clean failure (returns
 * -1), matching native's "nested vector shape mismatch" rejection. `*pos` is
 * the write cursor; `cap` guards the destination buffer. */
/* Where a nested-vector coercion went wrong, so the diagnostic can NAME the
 * offending dimension rather than only reporting "shape mismatch". */
typedef struct {
    int     level;    /* nesting level that disagreed (0 = outermost); -1 = none */
    int64_t expected; /* length the inferred shape requires there (-1 = a scalar) */
    int64_t got;      /* length actually found (-1 when that level is not a vector) */
} VmVecMismatch;

static int vm_tensor_write_node(VM* vm, const VmTensor* tensor, int64_t pos, int node);

static int vm_vec_fill(VM* vm, Value v, const int64_t* shape, int depth, int rank,
                       VmTensor* out, int64_t* pos, int64_t cap, VmVecMismatch* bad, int node) {
    if (depth == rank) {
        if (v.type != VAL_INT && v.type != VAL_FLOAT) {
            /* A vector where the shape says a number belongs: this branch nests
             * deeper than the leftmost spine the shape was measured from. */
            if (bad && bad->level < 0) {
                bad->level = depth; bad->expected = -1; bad->got = -1;
                if (v.type == VAL_VECTOR && is_valid_heap_ptr(vm, v.as.ptr)) {
                    VmVector* deeper = (VmVector*)vm->heap.objects[v.as.ptr]->opaque.ptr;
                    if (deeper) bad->got = (int64_t)deeper->len;
                }
            }
            return -1;
        }
        if (*pos >= cap) return -1;
        if (!vm_tensor_write_node(vm, out, *pos, node)) return -1;
        out->data[(*pos)++] = as_number(v);
        return 0;
    }
    if (v.type != VAL_VECTOR || !is_valid_heap_ptr(vm, v.as.ptr)) {
        if (bad && bad->level < 0) {
            bad->level = depth; bad->expected = shape[depth]; bad->got = -1;
        }
        return -1;
    }
    VmVector* vec = (VmVector*)vm->heap.objects[v.as.ptr]->opaque.ptr;
    if (!vec || (int64_t)vec->len != shape[depth]) {              /* ragged */
        if (bad && bad->level < 0) {
            bad->level = depth; bad->expected = shape[depth];
            bad->got = vec ? (int64_t)vec->len : -1;
        }
        return -1;
    }
    for (int i = 0; i < vec->len; i++) {
        int child = vm->active_tape ?
            heap_ad_indexed_node(&vm->heap, v.as.ptr, vm->ad_tape_generation, i) : -1;
        if (vm_vec_fill(vm, vec->items[i], shape, depth + 1, rank, out, pos, cap, bad, child) != 0)
            return -1;
    }
    return 0;
}

/* ── (tensor <nested collection>) support ───────────────────────────────────
 *
 * vm_vec_shape/vm_vec_fill above handle nested VECTOR literals only, because a
 * nested numeric vector literal IS a tensor natively.  The `tensor`
 * constructor also accepts nested LISTS and tensors, so these three helpers
 * view all three uniformly as "collections" and reuse the same
 * shape-then-validate-while-filling structure.
 */

/** @brief Element count of @p v viewed as a collection, or -1 if @p v is not
 *         one (i.e. it is a scalar leaf). A tensor counts as its flat length,
 *         so a tensor nested inside a list contributes its own elements. */
static int vm_tensor_collection_len(VM* vm, Value v) {
    if (v.type == VAL_PAIR) {
        int len = 0;
        Value cur = v;
        while (cur.type == VAL_PAIR && is_valid_heap_ptr(vm, cur.as.ptr)) {
            len++;
            cur = vm->heap.objects[cur.as.ptr]->cons.cdr;
        }
        return len;
    }
    if (v.type == VAL_VECTOR && is_valid_heap_ptr(vm, v.as.ptr)) {
        VmVector* vec = (VmVector*)vm->heap.objects[v.as.ptr]->opaque.ptr;
        return vec ? (int)vec->len : -1;
    }
    if (v.type == VAL_TENSOR && is_valid_heap_ptr(vm, v.as.ptr)) {
        VmTensor* t = (VmTensor*)vm->heap.objects[v.as.ptr]->opaque.ptr;
        return t ? (int)t->total : -1;
    }
    return -1;
}

/** @brief Element @p index of collection @p v (NIL when out of range). */
static Value vm_tensor_collection_at(VM* vm, Value v, int index) {
    if (index < 0) return NIL_VAL;
    if (v.type == VAL_PAIR) {
        Value cur = v;
        while (index-- > 0) {
            if (cur.type != VAL_PAIR || !is_valid_heap_ptr(vm, cur.as.ptr)) return NIL_VAL;
            cur = vm->heap.objects[cur.as.ptr]->cons.cdr;
        }
        if (cur.type != VAL_PAIR || !is_valid_heap_ptr(vm, cur.as.ptr)) return NIL_VAL;
        return vm->heap.objects[cur.as.ptr]->cons.car;
    }
    if (v.type == VAL_VECTOR && is_valid_heap_ptr(vm, v.as.ptr)) {
        VmVector* vec = (VmVector*)vm->heap.objects[v.as.ptr]->opaque.ptr;
        if (!vec || index >= vec->len) return NIL_VAL;
        return vec->items[index];
    }
    if (v.type == VAL_TENSOR && is_valid_heap_ptr(vm, v.as.ptr)) {
        VmTensor* t = (VmTensor*)vm->heap.objects[v.as.ptr]->opaque.ptr;
        if (!t || index >= t->total) return NIL_VAL;
        return FLOAT_VAL(t->data[index]);
    }
    return NIL_VAL;
}

static int vm_tensor_read_node(VM* vm, const VmTensor* tensor, int64_t pos) {
    size_t extent = (size_t)(tensor->storage_extent ? tensor->storage_extent : tensor->total);
    int* nodes = ad_tensor_nodes((AdTape*)vm->active_tape, tensor->storage_id, extent, 0);
    return nodes ? nodes[tensor->storage_offset + pos] : -1;
}

static int vm_tensor_write_node(VM* vm, const VmTensor* tensor, int64_t pos, int node) {
    if (!vm->active_tape) return 1;
    size_t extent = (size_t)(tensor->storage_extent ? tensor->storage_extent : tensor->total);
    int* nodes = ad_tensor_nodes((AdTape*)vm->active_tape, tensor->storage_id, extent, node >= 0);
    if (!nodes && node >= 0) {
        vm_raise_error_msg(vm, "tensor: derivative storage allocation failed");
        return 0;
    }
    if (nodes) nodes[tensor->storage_offset + pos] = node;
    return 1;
}

/**
 * @brief The VM half of the tensor slot store boundary for a value that may
 *        be a derivative carrier (ADR-0020 amendment 2).
 *
 * Stores @p v into flat slot @p i of the contiguous tensor @p t. A real number
 * converts exactly as `inexact` converts it (vm_tensor_slot_value). A forward-
 * mode carrier -- a VAL_DUAL, which on the VM is both the first-order dual and
 * the Taylor tower, with any exact halves -- gives the tensor a dual_data
 * array parallel to data (the representation the vector coercion and the
 * dual-aware tensor natives already use) and is kept whole there, so an
 * element read returns the carrier rather than its primal. Every tensor
 * construction path stores through here: `(tensor a b ...)`, a nested
 * collection, `make-tensor`'s fill, and a collection coerced to an operand.
 *
 * @return 1 on success, 0 when @p v has no tensor representation (nothing is
 *         written).
 */
static int vm_tensor_store_value(VM* vm, VmTensor* t, int64_t i, Value v) {
    if (!t || !t->data || i < 0 || i >= t->total) return 0;
    if (v.type == VAL_DUAL) {
        if (!is_valid_heap_ptr(vm, v.as.ptr) || !vm->heap.objects[v.as.ptr] ||
            vm->heap.objects[v.as.ptr]->type != HEAP_DUAL ||
            !vm->heap.objects[v.as.ptr]->opaque.ptr)
            return 0;
        if (!t->dual_data) {
            t->dual_data = (VmDual*)vm_alloc(&vm->heap.regions,
                                             (size_t)t->total * sizeof(VmDual));
            if (!t->dual_data) return 0;
            memset(t->dual_data, 0, (size_t)t->total * sizeof(VmDual));
            for (int64_t j = 0; j < t->total; j++) t->dual_data[j].primal = t->data[j];
            t->dtype = VM_TENSOR_DTYPE_DUAL;
        }
        t->dual_data[i] = *(VmDual*)vm->heap.objects[v.as.ptr]->opaque.ptr;
        t->data[i] = as_number_vm(vm, v);
        return 1;
    }
    double d = 0.0;
    if (!vm_tensor_slot_value(vm, v, &d)) return 0;
    t->data[i] = d;
    if (t->dual_data) {
        memset(&t->dual_data[i], 0, sizeof(VmDual));
        t->dual_data[i].primal = d;
    }
    return 1;
}

/** @brief Row-major fill of @p data from nested collection @p v, validating
 *         @p v against @p shape at every level. Returns 0 on success, -1 when
 *         @p v is ragged (a level's length disagrees with the shape) or nests
 *         deeper/shallower than the inferred rank. */
static int vm_tensor_nested_fill(VM* vm, Value v, const int64_t* shape, int level,
                                 int rank, VmTensor* out, int64_t* pos, int64_t cap, int source_node) {
    if (level == rank) {
        if (vm_tensor_collection_len(vm, v) >= 0) return -1;  /* deeper than rank */
        /* MS-04 / SW-166: a tensor's elements are homogeneous doubles, so an
         * exact rational or bignum leaf is a legitimate numeric element, not
         * a rejection — it must convert with the same correctly-rounded
         * nearest-double conversion the rest of the numeric tower uses
         * (as_number_vm, which unwraps VAL_RATIONAL/VAL_BIGNUM through their
         * heap payload) rather than either being refused here or, on the
         * native engine's equivalent path, silently reading as 0.0. */
        if (v.type != VAL_INT && v.type != VAL_FLOAT &&
            v.type != VAL_RATIONAL && v.type != VAL_BIGNUM && v.type != VAL_DUAL) return -1;
        if (*pos >= cap) return -1;
        /* A derivative carrier leaf is kept whole (ADR-0020 amendment 2). */
        if (!vm_tensor_store_value(vm, out, *pos, v) ||
            !vm_tensor_write_node(vm, out, *pos, source_node)) return -1;
        ++*pos;
        return 0;
    }
    int len = vm_tensor_collection_len(vm, v);
    if (len != (int)shape[level]) return -1;                  /* ragged */
    Value cell = v;
    for (int i = 0; i < len; i++) {
        int node = -1;
        Value value;
        if (v.type == VAL_PAIR) {
            value = vm->heap.objects[cell.as.ptr]->cons.car;
            if (vm->active_tape)
                node = heap_ad_pair_field_node(&vm->heap, cell.as.ptr, vm->ad_tape_generation, 0);
            cell = vm->heap.objects[cell.as.ptr]->cons.cdr;
        } else {
            value = vm_tensor_collection_at(vm, v, i);
            if (vm->active_tape && v.type == VAL_VECTOR)
                node = heap_ad_indexed_node(&vm->heap, v.as.ptr, vm->ad_tape_generation, i);
            else if (vm->active_tape && v.type == VAL_TENSOR)
                node = vm_tensor_read_node(vm, (VmTensor*)vm->heap.objects[v.as.ptr]->opaque.ptr, i);
        }
        if (vm_tensor_nested_fill(vm, value, shape, level + 1, rank, out, pos, cap, node) != 0)
            return -1;
    }
    return 0;
}

/**
 * @brief Build a tensor from a rectangular nested collection (lists, vectors
 *        and tensors may be mixed at any level).
 *
 * The shape is measured down the leftmost spine, then validated on the way in
 * while filling: a ragged nesting is REJECTED (@p err set) rather than
 * silently truncated or zero-filled. Rank is the nesting's own depth — the
 * spine is measured first and the shape buffer allocated to fit, so there is
 * no rank ceiling on a nested constructor argument.
 *
 * @return The new tensor, or NULL with *@p err set to a diagnostic.
 */
static VmTensor* vm_tensor_from_nested(VM* vm, Value v, const char** err) {
    /* Pass 1: how deep does the leftmost spine nest? */
    int depth = 0;
    for (Value probe = v; vm_tensor_collection_len(vm, probe) >= 0;
         probe = vm_tensor_collection_at(vm, probe, 0)) {
        depth++;
        if (vm_tensor_collection_len(vm, probe) == 0) break;
    }
    if (depth <= 0) { if (err) *err = "tensor: not a collection"; return NULL; }
    int64_t* shape = (int64_t*)vm_alloc(&vm->heap.regions,
                                        (size_t)depth * sizeof(int64_t));
    if (!shape) { if (err) *err = "tensor: allocation failed"; return NULL; }
    int rank = 0;
    Value spine = v;
    for (;;) {
        int len = vm_tensor_collection_len(vm, spine);
        if (len < 0) break;                       /* scalar leaf: shape ends */
        if (len == 0) { if (err) *err = "tensor: empty nested collection"; return NULL; }
        if (rank >= depth) break;
        shape[rank++] = len;
        spine = vm_tensor_collection_at(vm, spine, 0);
    }
    if (rank == 0) { if (err) *err = "tensor: not a collection"; return NULL; }

    VmTensor* t = vm_tensor_new(&vm->heap.regions, shape, rank);
    if (!t) { if (err) *err = "tensor: allocation failed"; return NULL; }
    int64_t pos = 0;
    if (vm_tensor_nested_fill(vm, v, shape, 0, rank, t, &pos, t->total, -1) != 0
        || pos != t->total) {
        if (err) *err = "tensor: nested collection is not rectangular";
        return NULL;
    }
    return t;
}

/**
 * @brief Flat numeric read of a factor-graph sequence operand — the ONE
 *        reader every factor-graph native uses for its `#(...)` arguments.
 *
 * The consciousness surface documents factor-graph arguments as reader
 * literals: `(make-factor-graph 2 #(2 2))`, `(fg-add-factor! fg #(0 1) #(...))`,
 * `(free-energy fg #(1 1))`.  In the NATIVE runtime a numeric `#(...)` literal
 * already IS a tensor, so lib/core/inference.cpp reads it straight through
 * extract_tensor().  In the VM it is a HEAP_VECTOR — `(tensor? #(2 2))` is #f
 * there — and each factor-graph native had hand-rolled a tensor-or-list reader
 * that matched NEITHER form for the documented surface: var-dims collapsed to
 * one degenerate dimension, every factor was dropped on the floor, and
 * observations were never seen.  free-energy therefore answered -0.0 for every
 * graph and every evidence set on every VM target (the browser/WASM VM is
 * merely where it was first noticed, since WASM *is* the VM).
 *
 * Reading through vm_tensor_collection_len/at makes list, vector and tensor
 * operands one thing here, exactly as they already are for the `tensor`
 * constructor — so the surface cannot drift per call site again.
 *
 * @param v      Sequence operand: tensor, vector, proper list, or bare scalar.
 * @param out_n  Receives the element count (0 when there is nothing to read).
 * @return Flat doubles, valid until the enclosing region pops (the tensor case
 *         aliases the tensor's own storage), or NULL when the count is 0.
 */
#define VM_FG_SEQ_MAX_DEPTH 16   /* nesting guard; a factor-graph operand is
                                  * shape at most, never a deep structure */

/** @brief Leaf count of @p v flattened row-major (-1 if it is not numeric
 *         data at all). Nesting is shape, exactly as it is for a tensor. */
static int vm_fg_seq_count(VM* vm, Value v, int depth) {
    if (depth > VM_FG_SEQ_MAX_DEPTH) return -1;
    if (v.type == VAL_TENSOR && is_valid_heap_ptr(vm, v.as.ptr)) {
        VmTensor* t = (VmTensor*)vm->heap.objects[v.as.ptr]->opaque.ptr;
        return (t && t->data) ? (int)t->total : -1;
    }
    int len = vm_tensor_collection_len(vm, v);
    if (len < 0) {                                   /* scalar leaf */
        if (v.type == VAL_INT || v.type == VAL_FLOAT ||
            v.type == VAL_RATIONAL || v.type == VAL_BIGNUM) return 1;
        return -1;
    }
    int total = 0;
    for (int i = 0; i < len; i++) {
        int sub = vm_fg_seq_count(vm, vm_tensor_collection_at(vm, v, i), depth + 1);
        if (sub < 0) return -1;
        total += sub;
    }
    return total;
}

/** @brief Row-major flatten of @p v into @p out (bounded by @p cap). */
static void vm_fg_seq_fill(VM* vm, Value v, double* out, int cap, int* pos, int depth) {
    if (depth > VM_FG_SEQ_MAX_DEPTH || *pos >= cap) return;
    if (v.type == VAL_TENSOR && is_valid_heap_ptr(vm, v.as.ptr)) {
        VmTensor* t = (VmTensor*)vm->heap.objects[v.as.ptr]->opaque.ptr;
        if (!t || !t->data) return;
        for (int i = 0; i < (int)t->total && *pos < cap; i++) out[(*pos)++] = t->data[i];
        return;
    }
    int len = vm_tensor_collection_len(vm, v);
    if (len < 0) { out[(*pos)++] = as_number_vm(vm, v); return; }
    for (int i = 0; i < len && *pos < cap; i++)
        vm_fg_seq_fill(vm, vm_tensor_collection_at(vm, v, i), out, cap, pos, depth + 1);
}

static const double* vm_fg_seq_doubles(VM* vm, Value v, int* out_n) {
    if (out_n) *out_n = 0;
    if (v.type == VAL_NIL) return NULL;              /* '() — no elements */

    /* Zero-copy: a tensor operand is already a flat double buffer. */
    if (v.type == VAL_TENSOR && is_valid_heap_ptr(vm, v.as.ptr)) {
        VmTensor* t = (VmTensor*)vm->heap.objects[v.as.ptr]->opaque.ptr;
        if (!t || !t->data || t->total <= 0) return NULL;
        if (out_n) *out_n = (int)t->total;
        return t->data;
    }

    /* Nesting is shape, so `#(#(0 0))` flattens to the same two elements it
     * is natively (where that literal already IS a rank-2 tensor) — see
     * tests/ad/free_energy_ad_test.esk, whose observation operand is exactly
     * that. */
    int n = vm_fg_seq_count(vm, v, 0);
    if (n <= 0) return NULL;
    double* buf = (double*)vm_alloc(&vm->heap.regions, (size_t)n * sizeof(double));
    if (!buf) return NULL;
    int pos = 0;
    vm_fg_seq_fill(vm, v, buf, n, &pos, 0);
    if (pos == 0) return NULL;
    if (out_n) *out_n = pos;
    return buf;
}

static void vm_raise_error_msg(VM* vm, const char* msg);   /* defined below */

/* Shared implementation for direct and first-class string->list calls. */
static void vm_exec_string_to_list(VM* vm) {
    Value value = vm_pop(vm);
    if (!is_heap_type(vm, value, HEAP_STRING)) {
        vm_raise_error_msg(vm, "string->list: expected string");
        return;
    }
    VmString* string = (VmString*)vm->heap.objects[value.as.ptr]->opaque.ptr;
    if (!string) {
        vm_raise_error_msg(vm, "string->list: expected string");
        return;
    }

    Value result = NIL_VAL;
    int32_t tail = -1;
    int pos = 0;
    while (pos < string->byte_len) {
        int codepoint = vm_utf8_decode(string->data, string->byte_len, &pos);
        int32_t cell = heap_alloc(&vm->heap);
        if (cell < 0) {
            vm_raise_error_msg(vm, "string->list: allocation failed");
            return;
        }
        vm->heap.objects[cell]->type = HEAP_CONS;
        vm->heap.objects[cell]->cons.car = (Value){.type = VAL_CHAR, .as.i = codepoint};
        vm->heap.objects[cell]->cons.cdr = NIL_VAL;
        if (tail < 0) result = PAIR_VAL(cell);
        else vm->heap.objects[tail]->cons.cdr = PAIR_VAL(cell);
        tail = cell;
    }
    vm_push(vm, result);
}

/**
 * @brief Coerce @p v to a tensor operand for @p op_name, or RAISE.
 *
 * Every rejection is now a CATCHABLE error (vm_raise_error_msg) instead of a
 * fatal vm->error. Setting vm->error killed the whole program: a `guard` around
 * the access could not intercept it, so
 * `(guard (e (#t "caught")) (tensor-shape #(#(1.0 2.0) #(3.0))))` printed
 * nothing, exited nonzero, and dropped every later top-level form — while
 * native fabricates `()` and keeps going. Neither is the contract: a ragged
 * operand must raise a clean, catchable error NAMING the dimension that
 * disagreed (tests/vm_parity/corpus/41_tensor_literals.esk).
 *
 * A NULL answer means the error was already raised, so callers must `break`
 * WITHOUT pushing: the raise restored the handler's stack pointer and a
 * fabricated push would corrupt it.
 */
/* The word a type error uses for an operand's type: the vocabulary of the
 * native runtime's eshkol_format_value_type_tag, so a refusal reads the same on
 * every engine. */
static const char* vm_error_operand_type_word(Value v) {
    switch ((int)v.type) {
        case VAL_NIL:        return "null";
        case VAL_VOID:       return "unspecified";
        case VAL_INT:        return "integer";
        case VAL_FLOAT:      return "double";
        case VAL_BOOL:       return "boolean";
        case VAL_CHAR:       return "character";
        case VAL_SYMBOL:     return "symbol";
        case VAL_COMPLEX:    return "complex";
        case VAL_BIGNUM:     return "bignum";
        case VAL_RATIONAL:   return "rational";
        case VAL_I128:       return "i128";
        case VAL_PAIR:       return "pair";
        case VAL_STRING:     return "string";
        case VAL_VECTOR:     return "vector";
        case VAL_TENSOR:     return "tensor";
        case VAL_BYTEVECTOR: return "bytevector";
        case VAL_HASH:       return "hash-table";
        case VAL_PORT:       return "port";
        case VAL_CLOSURE:    return "procedure";
        case VAL_CONTINUATION: return "continuation";
        default:             return "heap-object";
    }
}

static VmTensor* vm_tensor_operand_carrier(VM* vm, Value v, const char* op_name) {
    if (v.type == VAL_TENSOR) {
        if (!is_valid_heap_ptr(vm, v.as.ptr)) return NULL;
        VmTensor* tensor = (VmTensor*)vm->heap.objects[v.as.ptr]->opaque.ptr;
        if (!tensor || !eshkol_tensor_operand_metadata_valid(
                          tensor->shape, tensor->n_dims,
                          tensor->data, tensor->total, op_name)) {
            char msg[176];
            snprintf(msg, sizeof msg, "%s: invalid tensor metadata",
                     op_name ? op_name : "tensor-op");
            vm_raise_error_msg(vm, msg);
            return NULL;
        }
        return tensor;
    }
    if (v.type == VAL_VECTOR) {
        if (!is_valid_heap_ptr(vm, v.as.ptr)) return NULL;
        VmVector* vec = (VmVector*)vm->heap.objects[v.as.ptr]->opaque.ptr;
        if (!vec) return NULL;

        /* Fast path: a flat numeric vector -> a fresh 1-D tensor. Forward-mode
         * derivative calls use the same vector shape with VAL_DUAL elements
         * (a dual or a Taylor tower); the slot store boundary keeps those
         * carriers whole in dual_data instead of rejecting them or retaining
         * only primals (ADR-0020 amendment 2). */
        int all_numeric = 1;
        for (int i = 0; i < vec->len; i++) {
            ValType et = vec->items[i].type;
            if (et != VAL_INT && et != VAL_FLOAT && et != VAL_RATIONAL &&
                et != VAL_BIGNUM && et != VAL_DUAL) {
                all_numeric = 0;
                break;
            }
        }
        if (all_numeric) {
            int64_t shape1[1] = { vec->len };
            VmTensor* t = vm_tensor_new(&vm->heap.regions, shape1, 1);
            if (!t) return NULL;
            int stored = 1;
            for (int i = 0; i < vec->len && stored; i++) {
                stored = vm_tensor_store_value(vm, t, i, vec->items[i]);
                if (stored && vm->active_tape) {
                    int node = heap_ad_indexed_node(&vm->heap, v.as.ptr, vm->ad_tape_generation, i);
                    if (!vm_tensor_write_node(vm, t, i, node)) return NULL;
                }
            }
            if (stored) return t;
        }

        /* #322: a nested numeric vector (#(#(1 2) #(3 4)) ...) coerces to an
         * N-D tensor, mirroring native, where such a reader literal already IS
         * a rank-N tensor. Rectangular required; ragged nesting is an error. */
        int depth = vm_vec_shape_depth(vm, v);
        int64_t* shape = (depth > 0)
            ? (int64_t*)vm_alloc(&vm->heap.regions, (size_t)depth * sizeof(int64_t))
            : NULL;
        int rank = shape ? vm_vec_shape(vm, v, shape, depth) : -1;
        if (rank >= 2) {
            int64_t total = eshkol_tensor_shape_total(shape, rank);
            VmTensor* t = (total > 0) ? vm_tensor_new(&vm->heap.regions, shape, rank) : NULL;
            VmVecMismatch bad = { -1, 0, 0 };
            if (t) {
                int64_t pos = 0;
                if (vm_vec_fill(vm, v, shape, 0, rank, t, &pos, total, &bad, -1) == 0 &&
                    pos == total) {
                    return t;
                }
            }
            char msg[208];
            const char* who = op_name ? op_name : "tensor-op";
            if (bad.level >= 0 && bad.expected >= 0 && bad.got >= 0)
                snprintf(msg, sizeof msg, "%s: nested vector is ragged - dimension %d "
                         "has length %lld but %lld was expected",
                         who, bad.level, (long long)bad.got, (long long)bad.expected);
            else if (bad.level >= 0 && bad.expected < 0)
                snprintf(msg, sizeof msg, "%s: nested vector is ragged - dimension %d "
                         "nests deeper than rank %d", who, bad.level, rank);
            else if (bad.level >= 0)
                snprintf(msg, sizeof msg, "%s: nested vector is ragged - dimension %d "
                         "is not a vector of length %lld",
                         who, bad.level, (long long)bad.expected);
            else
                snprintf(msg, sizeof msg, "%s: nested vector shape mismatch (operand "
                         "must be a rectangular numeric tensor)", who);
            vm_raise_error_msg(vm, msg);
            return NULL;
        }

        {
            char msg[176];
            snprintf(msg, sizeof msg, "%s: vector operand must be numeric "
                     "(element 0 is not a number)", op_name ? op_name : "tensor-op");
            vm_raise_error_msg(vm, msg);
        }
        return NULL;
    }
    {
        char msg[176];
        snprintf(msg, sizeof msg, "%s: expected a tensor or numeric vector operand",
                 op_name ? op_name : "tensor-op");
        vm_raise_error_msg(vm, msg);
    }
    return NULL;
}

/* ── Forward tangents through tensor operations (SW-186) ──
 *
 * A tensor may carry a first-order tangent in dual_data, parallel to data.
 * vm_tensor_operand_carrier (above) returns it with that carrier; only the
 * natives that propagate it (or read only shape metadata) call it.
 * vm_tensor_operand is the default for every other native and REFUSES a
 * tensor that carries a tangent: a derivative is never read as its primal
 * and answered as 0. The linear operations get their tangent by running the
 * existing double kernels on tangent tensors (vm_tensor_tangent_of), so
 * broadcasting and shape rules are the kernels' own. */
static int vm_tensor_has_tangent(const VmTensor* t) {
    if (!t || !t->dual_data) return 0;
    for (int64_t i = 0; i < t->total; i++) {
        if (t->dual_data[i].tangent != 0.0 || vm_dual_is_series(&t->dual_data[i])) return 1;
    }
    return 0;
}

static VmTensor* vm_tensor_operand(VM* vm, Value v, const char* op_name) {
    VmTensor* t = vm_tensor_operand_carrier(vm, v, op_name);
    if (t && vm_tensor_has_tangent(t)) {
        char msg[240];
        snprintf(msg, sizeof msg,
                 "%s: a derivative cannot pass through this tensor operation on the VM "
                 "(it has no forward-mode rule here); use the native backend",
                 op_name ? op_name : "tensor operation");
        vm_raise_error_msg(vm, msg);
        return NULL;
    }
    return t;
}

/* ADR-0057 (v1.4.1): carrier-aware nested higher-order tensor AD helpers.
 * Return 1 when any element of @p t carries a Taylor tower or nested level. */
static int vm_tensor_has_series(const VmTensor* t) {
    if (!t || !t->dual_data) return 0;
    for (int64_t i = 0; i < t->total; i++) {
        if (vm_dual_is_series(&t->dual_data[i])) return 1;
    }
    return 0;
}

static VmDual vm_tensor_dual_elem(const VmTensor* t, int64_t idx) {
    if (t->dual_data) return t->dual_data[idx];
    VmDual d;
    memset(&d, 0, sizeof(d));
    d.primal = t->data[idx];
    return d;
}

static int vm_tensor_init_dual_carrier(VM* vm, VmTensor* out) {
    if (!out) return 0;
    out->dual_data = (VmDual*)vm_alloc(&vm->heap.regions, (size_t)out->total * sizeof(VmDual));
    if (!out->dual_data) return 0;
    memset(out->dual_data, 0, (size_t)out->total * sizeof(VmDual));
    out->dtype = VM_TENSOR_DTYPE_DUAL;
    return 1;
}

static inline void vm_tensor_store_dual(VmTensor* out, int64_t idx, const VmDual* d) {
    out->dual_data[idx] = *d;
    out->data[idx] = d->primal;
}

/* Broadcast flat index @p out_idx in @p out_shape into flat index in @p t. */
static int64_t vm_tensor_broadcast_index(const VmTensor* t, const int64_t* out_shape,
                                         int64_t out_ndim, int64_t out_idx) {
    if (t->n_dims == 0 || t->total == 1) return 0;
    int64_t rem = out_idx;
    int64_t t_idx = 0;
    int64_t t_stride = 1;
    for (int64_t d = out_ndim - 1; d >= 0; d--) {
        int64_t coord = rem % out_shape[d];
        rem /= out_shape[d];
        int64_t td = d - (out_ndim - t->n_dims);
        if (td >= 0) {
            int64_t t_dim = t->shape[td];
            int64_t tc = (t_dim == 1) ? 0 : coord;
            t_idx += tc * t_stride;
            t_stride *= t_dim;
        }
    }
    return t_idx;
}

static VmDual* vm_dual_apply_unary_fid(VmRegionStack* rs, const VmDual* x, int fid) {
    switch (fid) {
        case 450: return vm_dual_neg(rs, x);
        case 451: return vm_dual_abs(rs, x);
        case 452: return vm_dual_sqrt(rs, x);
        case 453: return vm_dual_exp(rs, x);
        case 454: return vm_dual_log(rs, x);
        case 455: return vm_dual_sin(rs, x);
        case 461: return vm_dual_cos(rs, x);
        case 462: return vm_dual_tanh(rs, x);
        default: return NULL;
    }
}

/* The tangent of @p t as a plain contiguous tensor of its shape: zeros when
 * it carries none. NULL (with a raised error) for a higher-order element. */
static VmTensor* vm_tensor_tangent_of(VM* vm, const VmTensor* t, const char* who) {
    VmRegionStack* rs = &vm->heap.regions;
    VmTensor* c = vm_tensor_copy(rs, t);
    if (!c) return NULL;
    if (c->dual_data) {
        for (int64_t i = 0; i < c->total; i++) {
            if (vm_dual_is_series(&c->dual_data[i])) {
                char msg[200];
                snprintf(msg, sizeof msg, "%s: a higher-order derivative cannot pass through a tensor operation on the VM; use the native backend", who);
                vm_raise_error_msg(vm, msg);
                return NULL;
            }
            c->data[i] = c->dual_data[i].tangent;
        }
    } else {
        for (int64_t i = 0; i < c->total; i++) c->data[i] = 0.0;
    }
    c->dual_data = NULL;
    c->dtype = VM_TENSOR_DTYPE_F64;
    return c;
}

/* Make @p out (fresh, contiguous) carry @p tangent (same shape) as its tangent. */
static int vm_tensor_attach_tangent(VM* vm, VmTensor* out, const VmTensor* tangent) {
    if (!out || !tangent || tangent->total != out->total) return 0;
    out->dual_data = (VmDual*)vm_alloc(&vm->heap.regions, (size_t)out->total * sizeof(VmDual));
    if (!out->dual_data) return 0;
    memset(out->dual_data, 0, (size_t)out->total * sizeof(VmDual));
    for (int64_t i = 0; i < out->total; i++) {
        out->dual_data[i].primal = out->data[i];
        out->dual_data[i].tangent = tangent->data[i];
    }
    out->dtype = VM_TENSOR_DTYPE_DUAL;
    return 1;
}

/* First-order tangent for the elementwise tensor family.  Keeping the chain
 * rule here means every VM unary builtin uses the same carrier boundary and
 * never falls back to reading a dual tensor's primal (SW-186). */
static int vm_tensor_unary_derivative(int fid, double x, double y, double dx, double* result) {
    double d = 0.0;
    switch (fid) {
        case 450: d = -dx; break;                         /* neg */
        case 451: d = (x > 0.0 ? dx : (x < 0.0 ? -dx : 0.0)); break;
        case 452: d = dx / (2.0 * sqrt(x)); break;
        case 453: d = y * dx; break;
        case 454: d = dx / x; break;
        case 455: d = cos(x) * dx; break;
        case 461: d = -sin(x) * dx; break;
        case 462: d = x > 0.0 ? dx : 0.0; break;          /* relu */
        case 464: d = y * (1.0 - y) * dx; break;
        case 465: d = (1.0 - y * y) * dx; break; /* tanh */
        case 466: d = (x > 0.0 ? 1.0 : 0.01) * dx; break;
        case 467: d = x > 0.0 ? dx : exp(x) * dx; break; /* elu */
        case 468: {                                      /* gelu */
            const double k = 0.7978845608028654;
            double u = k * (x + 0.044715 * x * x * x);
            double du = k * (1.0 + 3.0 * 0.044715 * x * x);
            d = (0.5 * (1.0 + tanh(u)) + 0.5 * x * (1.0 - tanh(u) * tanh(u)) * du) * dx;
            break;
        }
        case 469: {                                      /* swish */
            double s = 1.0 / (1.0 + exp(-x));
            d = (s + x * s * (1.0 - s)) * dx;
            break;
        }
        default:
            return 0;
    }
    *result = d;
    return 1;
}

