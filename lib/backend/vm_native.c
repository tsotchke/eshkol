#include "../../inc/eshkol/core/number_syntax.h"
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
        char name[64];
        int n = len < (int)sizeof(name) - 1 ? len : (int)sizeof(name) - 1;
        memcpy(name, text, (size_t)n);
        name[n] = '\0';
        *out_id = vm_make_logic_var(name);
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

static int vm_vec_fill(VM* vm, Value v, const int64_t* shape, int depth, int rank,
                       double* out, int64_t* pos, int64_t cap, VmVecMismatch* bad) {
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
        out[(*pos)++] = as_number(v);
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
        if (vm_vec_fill(vm, vec->items[i], shape, depth + 1, rank, out, pos, cap, bad) != 0)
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
                                 int rank, VmTensor* out, int64_t* pos, int64_t cap) {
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
        if (!vm_tensor_store_value(vm, out, (*pos)++, v)) return -1;
        return 0;
    }
    int len = vm_tensor_collection_len(vm, v);
    if (len != (int)shape[level]) return -1;                  /* ragged */
    for (int i = 0; i < len; i++) {
        if (vm_tensor_nested_fill(vm, vm_tensor_collection_at(vm, v, i),
                                  shape, level + 1, rank, out, pos, cap) != 0)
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
    if (vm_tensor_nested_fill(vm, v, shape, 0, rank, t, &pos, t->total) != 0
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
            for (int i = 0; i < vec->len && stored; i++)
                stored = vm_tensor_store_value(vm, t, i, vec->items[i]);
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
                if (vm_vec_fill(vm, v, shape, 0, rank, t->data, &pos, total, &bad) == 0 &&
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
static VmTensor* vm_tensor_unary_with_tangent(VM* vm, const VmTensor* t,
                                              VmTensor* out, int fid,
                                              const char* who) {
    if (!out || !vm_tensor_has_tangent(t)) return out;
    VmRegionStack* rs = &vm->heap.regions;
    VmTensor* tangent = vm_tensor_new(rs, t->shape, t->n_dims);
    if (!tangent) return NULL;
    for (int64_t i = 0; i < t->total; ++i) {
        double x = t->data[i];
        double dx = t->dual_data ? t->dual_data[i].tangent : 0.0;
        double d = 0.0;
        switch (fid) {
            case 450: d = -dx; break;                         /* neg */
            case 451: d = (x > 0.0 ? dx : (x < 0.0 ? -dx : 0.0)); break;
            case 452: d = dx / (2.0 * sqrt(x)); break;
            case 453: d = out->data[i] * dx; break;
            case 454: d = dx / x; break;
            case 455: d = cos(x) * dx; break;
            case 461: d = -sin(x) * dx; break;
            case 462: d = x > 0.0 ? dx : 0.0; break;          /* relu */
            case 464: d = out->data[i] * (1.0 - out->data[i]) * dx; break;
            case 465: d = (1.0 - out->data[i] * out->data[i]) * dx; break; /* tanh */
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
                vm_raise_error_msg(vm, who ? who : "tensor unary operation");
                return NULL;
        }
        tangent->data[i] = d;
    }
    if (!vm_tensor_attach_tangent(vm, out, tangent)) return NULL;
    return out;
}

static VmTensor* vm_tensor_softmax_with_tangent(VM* vm, const VmTensor* t,
                                                VmTensor* out) {
    if (!out || !vm_tensor_has_tangent(t)) return out;
    VmTensor* tangent = vm_tensor_new(&vm->heap.regions, t->shape, t->n_dims);
    if (!tangent) return NULL;
    int64_t width = t->n_dims ? t->shape[t->n_dims - 1] : t->total;
    if (width <= 0) width = 1;
    for (int64_t base = 0; base < t->total; base += width) {
        double dot = 0.0;
        for (int64_t j = 0; j < width && base + j < t->total; ++j) {
            double dx = t->dual_data ? t->dual_data[base + j].tangent : 0.0;
            dot += out->data[base + j] * dx;
        }
        for (int64_t j = 0; j < width && base + j < t->total; ++j) {
            double dx = t->dual_data ? t->dual_data[base + j].tangent : 0.0;
            tangent->data[base + j] = out->data[base + j] * (dx - dot);
        }
    }
    if (!vm_tensor_attach_tangent(vm, out, tangent)) return NULL;
    return out;
}

/* Broadcast-aware tangent rules for tensor-pow/max/min.  Ties follow the
 * existing native rule: maximum/minimum select the second operand when equal. */
static VmTensor* vm_tensor_binary_special_tangent(VM* vm, const VmTensor* a,
                                                  const VmTensor* b, VmTensor* out,
                                                  int fid) {
    if (!out || (!vm_tensor_has_tangent(a) && !vm_tensor_has_tangent(b))) return out;
    VmRegionStack* rs = &vm->heap.regions;
    VmTensor* tangent = vm_tensor_new(rs, out->shape, out->n_dims);
    int64_t* indices = vm_tensor_dim_scratch(rs, out->n_dims);
    if (!tangent || !indices) return NULL;
    for (int64_t i = 0; i < out->total; ++i) {
        int64_t ai = vm_broadcast_src_index(i, out->shape, out->n_dims,
                                             a->shape, a->n_dims, a->strides, indices);
        int64_t bi = vm_broadcast_src_index(i, out->shape, out->n_dims,
                                             b->shape, b->n_dims, b->strides, indices);
        double da = a->dual_data ? a->dual_data[ai].tangent : 0.0;
        double db = b->dual_data ? b->dual_data[bi].tangent : 0.0;
        double av = a->data[ai], bv = b->data[bi];
        if (fid == 445) {
            if (db != 0.0) {
                if (av <= 0.0) {
                    vm_raise_error_msg(vm, "tensor-pow: derivative with respect to exponent requires a positive base");
                    return NULL;
                }
                tangent->data[i] = out->data[i] * (db * log(av) + bv * da / av);
            } else if (av == 0.0) {
                /* For a constant positive integer exponent, d(0^n)=0. */
                tangent->data[i] = (bv > 1.0 && floor(bv) == bv) ? 0.0 :
                    (bv == 1.0 ? da : 0.0);
            } else if (av < 0.0 && floor(bv) == bv) {
                /* Integer powers have a real derivative at negative bases. */
                tangent->data[i] = bv * pow(av, bv - 1.0) * da;
            } else if (av > 0.0) {
                tangent->data[i] = bv * pow(av, bv - 1.0) * da;
            } else {
                vm_raise_error_msg(vm, "tensor-pow: derivative domain requires a positive base or constant integer exponent");
                return NULL;
            }
        } else if (fid == 446) {
            tangent->data[i] = av > bv ? da : db;
        } else {
            tangent->data[i] = av < bv ? da : db;
        }
    }
    if (!vm_tensor_attach_tangent(vm, out, tangent)) return NULL;
    return out;
}

/**
 * @brief SW-26: `(vector-ref t idx)` where `t` is a HEAP_TENSOR, not a
 *         HEAP_VECTOR — e.g. the tensor `fg-marginal` returns. Before this
 *         fix every vector-ref call site (native cases 219/OP_VEC_REF/
 *         lbl_VEC_REF) matched only VAL_VECTOR and silently answered `()`
 *         for anything else, even though `display` on the same tensor value
 *         formats it correctly (the value itself is fine; only indexed
 *         access was missing the arm).
 *
 * Mirrors CollectionCodegen::vectorRef's native-codegen tensor dispatch
 * (collection_codegen.cpp) exactly: a tensor of rank <= 1 bounds-checks
 * `idx` against the total element count and answers the scalar element; a
 * tensor of rank > 1 bounds-checks `idx` against shape[0] (row count) and
 * answers a view of rank n_dims-1 that shares the source's backing store
 * (vm_tensor_slice — no copy), exactly like indexing the first axis of a
 * nested vector would.
 *
 * On success PUSHES the result and returns 1. On an out-of-range index this
 * RAISES a catchable "vector-ref: index out of bounds" error and returns 0
 * without pushing. `vm_tensor_operand` returning NULL without having raised
 * (the corrupted-heap-pointer sentinel case) is likewise a silent "return 0,
 * push nothing" per its own documented contract above.
 */
static Value vm_make_taylor_val(VM* vm, VmDual* tower);   /* defined below */

/** @brief The ONE element reader for a tensor slot (ADR-0020 amendment 2).
 *
 * A tensor carrying dual_data holds a whole forward-mode carrier per slot --
 * a first-order dual or a Taylor tower, with any exact halves. The element is
 * returned as that carrier, copied so a later store into the slot cannot
 * change a value already read. Rebuilding it from primal/tangent (as the
 * tensor-ref native once did) dropped a tower's higher coefficients and its
 * exactness (SW-197). A plain tensor's slot is its f64. */
static Value vm_tensor_element_value(VM* vm, const VmTensor* t, int64_t flat) {
    if (t->dual_data) {
        VmDual* copy = (VmDual*)vm_alloc(&vm->heap.regions, sizeof(VmDual));
        if (!copy) { vm->error = 1; return NIL_VAL; }
        *copy = t->dual_data[flat];
        return vm_make_taylor_val(vm, copy);
    }
    return FLOAT_VAL(t->data[flat]);
}

static int vm_vecref_tensor_path(VM* vm, Value tensor_val, Value idx_val) {
    /* An element read keeps the element's derivative carrier (SW-186). */
    VmTensor* t = vm_tensor_operand_carrier(vm, tensor_val, "vector-ref");
    if (!t) return 0;
    int64_t idx = (int64_t)as_number(idx_val);
    if (t->n_dims <= 1) {
        if (idx < 0 || idx >= t->total) {
            vm_raise_error_msg(vm, "vector-ref: index out of bounds");
            return 0;
        }
        vm_push(vm, vm_tensor_element_value(vm, t, idx));
        return 1;
    }
    if (idx < 0 || idx >= t->shape[0]) {
        vm_raise_error_msg(vm, "vector-ref: index out of bounds");
        return 0;
    }
    VmTensor* row = vm_tensor_slice(&vm->heap.regions, t, idx);
    if (!row) {
        vm_raise_error_msg(vm, "vector-ref: index out of bounds");
        return 0;
    }
    int32_t p = heap_alloc(&vm->heap);
    if (p < 0) { vm->error = 1; return 0; }
    vm->heap.objects[p]->type = HEAP_TENSOR;
    vm->heap.objects[p]->opaque.ptr = row;
    vm_push(vm, (Value){.type = VAL_TENSOR, .as.ptr = p});
    return 1;
}

/**
 * @brief SW-26 sibling: `(vector-set! t idx val)` where `t` is a HEAP_TENSOR.
 *
 * Mirrors CollectionCodegen::vectorSet's tensor path: unlike vector-ref,
 * native does NOT special-case N-D row addressing here — `idx` is always
 * bounds-checked against the FLAT total element count regardless of rank,
 * and the value is converted to the slot's double by vm_tensor_slot_value(),
 * the VM half of the ADR-0020 slot store boundary (a value with no
 * real-number representation raises instead of being stored as 0.0).
 *
 * Returns 1 on success (caller still pushes the void result, matching the
 * VAL_VECTOR path's convention). On an out-of-range index this RAISES a
 * catchable "vector-set!: index out of bounds" error and returns 0.
 */
static int vm_vecset_tensor_path(VM* vm, Value tensor_val, Value idx_val, Value val) {
    VmTensor* t = vm_tensor_operand(vm, tensor_val, "vector-set!");
    if (!t) return 0;
    int64_t idx = (int64_t)as_number(idx_val);
    if (idx < 0 || idx >= t->total) {
        vm_raise_error_msg(vm, "vector-set!: index out of bounds");
        return 0;
    }
    double slot = 0.0;
    if (!vm_tensor_slot_value(vm, val, &slot)) {
        vm_raise_error_msg(vm, "vector-set!: value has no representation in a numeric "
                               "tensor slot (a tensor-backed vector holds real numbers only)");
        return 0;
    }
    t->data[idx] = slot;
    return 1;
}

/**
 * @brief SW-26 sibling: `(vector-length t)` where `t` is a HEAP_TENSOR.
 * Mirrors CollectionCodegen::vectorLength's tensor path: the flat total
 * element count, not shape[0]. Silently answers 0 for a malformed operand,
 * matching vector-length's existing non-VAL_VECTOR fallback (this builtin
 * has never raised on a type mismatch).
 */
static int64_t vm_veclen_tensor_path(VM* vm, Value tensor_val) {
    VmTensor* t = vm_tensor_operand(vm, tensor_val, "vector-length");
    return t ? t->total : 0;
}

/* quantum-random / -int / -range (dispatch cases 1860-1862 below) used to be
 * backed by a VM-only xorshift64* PRNG that was numerically divergent from
 * the eshkol_qrng_* generator the LLVM AOT/JIT backend used for the same
 * builtins (docs/design/MOONLAB_INTEGRATION.md Section 3.2 flagged this as a
 * cross-backend honesty problem: same builtin name, different numbers,
 * neither one real quantum entropy). Fixed by routing the VM dispatch
 * through the SAME eshkol_qrng_uint64() / eshkol_qrng_double() entry points
 * (lib/quantum/quantum_rng_wrapper.c, included via eshkol_vm.c) that the
 * LLVM backend calls - see that file's honesty notice for what source is
 * actually active (classical fallback by default and on WASM; Moonlab's
 * Bell-verified QRNG when built with -DESHKOL_QUANTUM_ENABLED=ON). */

/* Runtime host-native registry. Compile-time fids stay in the static switch
 * below; fids >= ESHKOL_VM_HOST_NATIVE_BASE are looked up here by slot index
 * (slot = fid - ESHKOL_VM_HOST_NATIVE_BASE). */
#ifndef ESHKOL_VM_HOST_NATIVE_BASE
#define ESHKOL_VM_HOST_NATIVE_BASE 100000
#endif

#ifndef ESHKOL_VM_NATIVE_POLICY_DESKTOP
#define ESHKOL_VM_NATIVE_POLICY_DESKTOP 0
#endif

#ifndef ESHKOL_VM_NATIVE_POLICY_HOST_ONLY
#define ESHKOL_VM_NATIVE_POLICY_HOST_ONLY 1
#endif

#define VM_HOST_NATIVE_MAX 64
#define VM_HOST_NATIVE_NAME_MAX 128

#ifndef ESHKOL_BACKEND_VM_H
typedef int (*eshkol_vm_host_native_fn)(VM* vm);
typedef struct EshkolVmHostNative {
    const char* name;
    eshkol_vm_host_native_fn fn;
} EshkolVmHostNative;
#endif

static eshkol_vm_host_native_fn g_host_natives[VM_HOST_NATIVE_MAX];
static char g_host_native_names[VM_HOST_NATIVE_MAX][VM_HOST_NATIVE_NAME_MAX];
static int g_host_native_count = 0;

/** @brief True if `name` is non-NULL, non-empty, and fits within the fixed
 *         VM_HOST_NATIVE_NAME_MAX buffer. */
static int vm_host_native_name_is_valid(const char* name) {
    if (!name) return 0;
    size_t name_len = strlen(name);
    return name_len > 0 && name_len < VM_HOST_NATIVE_NAME_MAX;
}

/** @brief Tombstone a host-native registry slot (clear function pointer and name). */
static void vm_host_native_clear_slot(int slot) {
    g_host_natives[slot] = NULL;
    g_host_native_names[slot][0] = '\0';
}

/** @brief Populate a host-native registry slot with a function pointer and its name. */
static void vm_host_native_copy_slot(int slot,
                                     const char* name,
                                     eshkol_vm_host_native_fn fn) {
    size_t name_len = strlen(name);
    g_host_natives[slot] = fn;
    memcpy(g_host_native_names[slot], name, name_len + 1);
}

/** @brief Replace the entire host-native function registry with `entries`
 *         (rejecting the call on any duplicate name, NULL fn, or invalid
 *         name, or if `count` exceeds VM_HOST_NATIVE_MAX). Used by embedders
 *         to expose custom native functions to Eshkol bytecode via fids
 *         >= ESHKOL_VM_HOST_NATIVE_BASE. Returns 0 on success, -1 on
 *         validation failure (leaving the existing registry untouched). */
int eshkol_vm_install_host_natives(const EshkolVmHostNative* entries, int count) {
    if (count < 0 || count > VM_HOST_NATIVE_MAX) return -1;
    if (count > 0 && !entries) return -1;

    for (int i = 0; i < count; i++) {
        if (!entries[i].fn || !vm_host_native_name_is_valid(entries[i].name)) return -1;
        for (int j = 0; j < i; j++) {
            if (strcmp(entries[i].name, entries[j].name) == 0) return -1;
        }
    }

    for (int i = 0; i < VM_HOST_NATIVE_MAX; i++) {
        vm_host_native_clear_slot(i);
    }
    for (int i = 0; i < count; i++) {
        vm_host_native_copy_slot(i, entries[i].name, entries[i].fn);
    }
    g_host_native_count = count;
    return 0;
}

/** @brief Remove all registered host-native functions. */
void eshkol_vm_clear_host_natives(void) {
    for (int i = 0; i < VM_HOST_NATIVE_MAX; i++) {
        vm_host_native_clear_slot(i);
    }
    g_host_native_count = 0;
}

/** @brief Maximum number of host-native functions that can be registered at once. */
int eshkol_vm_host_native_capacity(void) {
    return VM_HOST_NATIVE_MAX;
}

/** @brief Current number of registered host-native functions (including any tombstoned slots below it). */
int eshkol_vm_host_native_count(void) {
    return g_host_native_count;
}

/** @brief Register a single named host-native function, reusing a
 *         tombstoned slot if available to preserve dense/stable slot
 *         indices (bytecode fids encode the slot directly). Returns the
 *         assigned slot index, or -1 on a duplicate name, invalid name, or
 *         if the registry is full. */
int eshkol_vm_register_host_native(const char* name, eshkol_vm_host_native_fn fn) {
    if (!fn || !vm_host_native_name_is_valid(name)) return -1;
    /* Tombstone-aware lookup: a tombstoned slot has fn == NULL and an empty
     * name; live slots cannot duplicate `name`. */
    for (int i = 0; i < g_host_native_count; i++) {
        if (g_host_natives[i] && strcmp(g_host_native_names[i], name) == 0) return -1;
    }
    /* Prefer a tombstoned slot to preserve dense indexing and keep the table
     * within capacity. Stable slot indices are essential because bytecode
     * encodes the fid as ESHKOL_VM_HOST_NATIVE_BASE + slot. */
    int slot = -1;
    for (int i = 0; i < g_host_native_count; i++) {
        if (g_host_natives[i] == NULL) { slot = i; break; }
    }
    if (slot < 0) {
        if (g_host_native_count >= VM_HOST_NATIVE_MAX) return -1;
        slot = g_host_native_count++;
    }
    vm_host_native_copy_slot(slot, name, fn);
    return slot;
}

/** @brief Tombstone a previously-registered host-native slot. Returns 0 on
 *         success, -1 if the slot is out of range or already empty. */
int eshkol_vm_unregister_host_native(int slot) {
    if (slot < 0 || slot >= g_host_native_count) return -1;
    if (g_host_natives[slot] == NULL) return -1;
    vm_host_native_clear_slot(slot);
    return 0;
}

/** @brief Host-native FFI helper: pop the top VM stack value and coerce it to
 *         an int64 (accepting VAL_INT, VAL_FLOAT truncation, or VAL_BOOL as
 *         0/1). Returns -1 on a VM error or unsupported type. */
int eshkol_vm_host_pop_int64(VM* vm, int64_t* out) {
    if (!vm || !out) return -1;
    Value v = vm_pop(vm);
    if (vm->error) return -1;
    if (v.type == VAL_INT) { *out = v.as.i; return 0; }
    if (v.type == VAL_FLOAT) { *out = (int64_t)v.as.f; return 0; }
    if (v.type == VAL_BOOL) { *out = v.as.b ? 1 : 0; return 0; }
    return -1;
}

/** @brief Host-native FFI helper: push an int64 onto the VM stack as an
 *         INT_VAL. Returns -1 if the push failed to grow the stack by exactly one. */
int eshkol_vm_host_push_int64(VM* vm, int64_t value) {
    if (!vm) return -1;
    int32_t before = vm->sp;
    vm_push(vm, INT_VAL(value));
    return (!vm->error && vm->sp == before + 1) ? 0 : -1;
}

/** @brief Host-native FFI helper: pop the top VM stack value and coerce it to
 *         a double (accepting VAL_FLOAT, VAL_INT, or VAL_BOOL as 0.0/1.0).
 *         Returns -1 on a VM error or unsupported type. */
int eshkol_vm_host_pop_double(VM* vm, double* out) {
    if (!vm || !out) return -1;
    Value v = vm_pop(vm);
    if (vm->error) return -1;
    if (v.type == VAL_FLOAT) { *out = v.as.f; return 0; }
    if (v.type == VAL_INT)   { *out = (double)v.as.i; return 0; }
    if (v.type == VAL_BOOL)  { *out = v.as.b ? 1.0 : 0.0; return 0; }
    return -1;
}

/** @brief Host-native FFI helper: push a double onto the VM stack as a FLOAT_VAL. */
int eshkol_vm_host_push_double(VM* vm, double value) {
    if (!vm) return -1;
    int32_t before = vm->sp;
    vm_push(vm, FLOAT_VAL(value));
    return (!vm->error && vm->sp == before + 1) ? 0 : -1;
}

/** @brief Invoke a user closure as part of an AD operation and account for
 *         the actual primal evaluation performed by this VM backend. */
static Value vm_ad_call_closure(VM* vm, Value closure, Value* args, int argc) {
    if (!vm) return NIL_VAL;
    vm->ad_primal_calls++;
    /* Every AD operator calls the differentiated function through here, so
     * this is the one place the live-pass count (ADR-0027 section 3) is
     * kept. A raise that escapes the call restores it from the native-escape
     * snapshot in vm_run. */
    int live = vm->ad_live_passes;
    vm->ad_live_passes = live + 1;
    Value result = vm_call_closure_from_native(vm, closure, args, argc);
    vm->ad_live_passes = live;
    return result;
}

static Value vm_ad_call_closure_traced(VM* vm, Value closure, Value* args,
                                       int argc, int* result_ad_node) {
    if (!vm) { if (result_ad_node) *result_ad_node = -1; return NIL_VAL; }
    vm->ad_primal_calls++;
    int live = vm->ad_live_passes;
    vm->ad_live_passes = live + 1;
    Value result = vm_call_closure_from_native_traced(
        vm, closure, args, argc, result_ad_node);
    vm->ad_live_passes = live;
    return result;
}

/** @brief Recover a closure's declared fixed-argument arity via the VM's
 *         func_pc -> arity map (built from the compiled chunk / ESKB module
 *         function table).  Returns -1 when the callable is not a closure or
 *         its arity was not recorded (e.g. an anonymous lambda that never
 *         entered the entry table); callers treat -1 as "spread the point".
 *         This mirrors the native codegen reading the closure's input_arity so
 *         `gradient` expands a point to a callable's true signature. */
static int vm_closure_arity(VM* vm, Value f) {
    if (!vm || f.type != VAL_CLOSURE || f.as.ptr < 0 || f.as.ptr >= vm->heap.capacity)
        return -1;
    HeapObject* cl = vm->heap.objects[f.as.ptr];
    if (!cl || cl->type != HEAP_CLOSURE) return -1;
    return cl->closure.arity;   /* -1 when unknown */
}

/** @brief Allocate a Scheme vector (VAL_VECTOR) holding @p n inexact gradient
 *         components.  Gradient vectors are double carriers even when a
 *         component happens to be integral, matching the native vector AD
 *         result and preserving outer mixed-mode tangents.  Used
 *         to return a gradient as a first-class vector rather than a tensor,
 *         so `vref`/`vector?` behave exactly as on the native path. */
static Value vm_make_double_vector(VM* vm, const double* data, int n) {
    int32_t ptr = heap_alloc(&vm->heap);
    if (ptr < 0) { vm->error = 1; return NIL_VAL; }
    VmVector* vec = (VmVector*)vm_alloc(&vm->heap.regions, sizeof(VmVector));
    if (!vec) { vm->error = 1; return NIL_VAL; }
    vec->len = n;
    vec->cap = n;
    vec->items = n ? (Value*)vm_alloc(&vm->heap.regions, (size_t)n * sizeof(Value)) : NULL;
    if (n && !vec->items) { vm->error = 1; return NIL_VAL; }
    for (int i = 0; i < n; i++) vec->items[i] = FLOAT_VAL(data[i]);
    vm->heap.objects[ptr]->type = HEAP_VECTOR;
    vm->heap.objects[ptr]->opaque.ptr = vec;
    return (Value){ .type = VAL_VECTOR, .as.ptr = ptr };
}

static Value vm_make_value_vector(VM* vm, const Value* data, int n) {
    int32_t ptr = heap_alloc(&vm->heap);
    if (ptr < 0) { vm->error = 1; return NIL_VAL; }
    VmVector* vec = (VmVector*)vm_alloc(&vm->heap.regions, sizeof(VmVector));
    if (!vec) { vm->error = 1; return NIL_VAL; }
    vec->len = n;
    vec->cap = n;
    vec->items = n ? (Value*)vm_alloc(&vm->heap.regions,
                                       (size_t)n * sizeof(Value)) : NULL;
    if (n && !vec->items) { vm->error = 1; return NIL_VAL; }
    for (int i = 0; i < n; i++) vec->items[i] = data[i];
    vm->heap.objects[ptr]->type = HEAP_VECTOR;
    vm->heap.objects[ptr]->opaque.ptr = vec;
    return (Value){ .type = VAL_VECTOR, .as.ptr = ptr };
}

/** @brief The exact rational for an exact VM numeric Value, or NULL when the
 *         value is inexact (a flonum) or is not a number.
 *
 * SW-85. This is the SEED side of VM AD exactness. Before it, every AD entry
 * point read its point through as_number_vm(), which correctly unwraps a
 * rational to a double — the only thing a `double` carrier can accept — and
 * that coercion is where `(derivative (lambda (x) (* x x)) 1/3)` stopped being
 * 2/3 and became 0.6666666666666666. Native's exact tier accepts fixnum,
 * bignum and ratnum points alike, so all three are handled here; anything else
 * answers NULL and the caller keeps its existing double path unchanged. */
static VmRational* vm_exact_rational_of(VM* vm, Value v) {
    if (!vm) return NULL;
    if (v.type == VAL_INT)
        return vm_rational_from_int(vm_active_arena(&vm->heap.regions), v.as.i);
    if (v.type == VAL_RATIONAL) {
        if (!is_heap_type(vm, v, HEAP_RATIONAL)) return NULL;
        return (VmRational*)vm->heap.objects[v.as.ptr]->opaque.ptr;
    }
    if (v.type == VAL_BIGNUM) {
        if (!is_heap_type(vm, v, HEAP_BIGNUM)) return NULL;
        VmBignum* b = (VmBignum*)vm->heap.objects[v.as.ptr]->opaque.ptr;
        if (!b) return NULL;
        return vm_rational_from_bignum(&vm->heap.regions, b);
    }
    return NULL;
}

/** @brief Push an exact rational as a VM Value, normalizing an integral
 *         rational (denominator 1) to VAL_INT so that `(derivative sq 2)`
 *         answers 4 rather than 4/1 — the same normalization the rest of the
 *         VM's numeric surface performs. Answers 0 on failure so the caller
 *         can fall back. */
static Value vm_exact_rational_val(VM* vm, VmRational* r) {
    if (!r) return NIL_VAL;
    if (!r->is_big && r->denom == 1) return INT_VAL(r->num);
    int32_t ptr = heap_alloc(&vm->heap);
    if (ptr < 0) { vm->error = 1; return NIL_VAL; }
    vm->heap.objects[ptr]->type = HEAP_RATIONAL;
    vm->heap.objects[ptr]->opaque.ptr = r;
    return (Value){.type = VAL_RATIONAL, .as.ptr = ptr};
}

static int vm_push_exact_rational(VM* vm, VmRational* r) {
    Value v = vm_exact_rational_val(vm, r);
    if (v.type == VAL_NIL) return 0;
    vm_push(vm, v);
    return 1;
}

/** @brief Lift a scalar VM value into the dual operand shape.
 *
 * A scalar combined with an exact dual is an exact constant, not an inexact
 * double.  Keeping that distinction here makes ordinary bytecode arithmetic
 * obey the same exactness rule as the explicitly seeded derivative path. */
static VmDual vm_dual_operand(VM* vm, Value v) {
    VmDual d = {0};
    d.primal = as_number_vm(vm, v);
    d.tangent = 0.0;
    if (v.type == VAL_DUAL && v.as.ptr >= 0 && v.as.ptr < vm->heap.capacity &&
        vm->heap.objects[v.as.ptr]) {
        VmDual* stored = (VmDual*)vm->heap.objects[v.as.ptr]->opaque.ptr;
        if (stored) return *stored;
    }
    VmRational* exact = vm_exact_rational_of(vm, v);
    if (exact) {
        d.eprimal = exact;
        d.etangent = vm_rational_from_int(vm_active_arena(&vm->heap.regions), 0);
    }
    return d;
}

/** @brief Allocate a forward-mode dual number (primal + tangent*epsilon) as a
 *         heap-boxed VAL_DUAL, so gradient's dual passes seed a coordinate. */
static Value vm_make_dual_val(VM* vm, double primal, double tangent) {
    VmDual* d = vm_dual_make(&vm->heap.regions, primal, tangent);
    if (!d) return FLOAT_VAL(0);
    int32_t dp = heap_alloc(&vm->heap);
    if (dp < 0) { vm->error = 1; return FLOAT_VAL(0); }
    vm->heap.objects[dp]->type = HEAP_DUAL;
    vm->heap.objects[dp]->opaque.ptr = d;
    return (Value){ .type = VAL_DUAL, .as.ptr = dp };
}

/** @brief Box a Taylor carrier in the VM's existing dual envelope. */
static Value vm_make_taylor_val(VM* vm, VmDual* tower) {
    if (!tower) return NIL_VAL;
    int32_t ptr = heap_alloc(&vm->heap);
    if (ptr < 0) { vm->error = 1; return NIL_VAL; }
    vm->heap.objects[ptr]->type = HEAP_DUAL;
    vm->heap.objects[ptr]->opaque.ptr = tower;
    return (Value){.type = VAL_DUAL, .as.ptr = ptr};
}

/* The exact tangent sidecar is authoritative while an exact scalar gradient is
 * being read back. Ordinary derivative-n nesting intentionally retains the
 * documented inexact mixed-carrier behavior. */
static int vm_exact_gradient_readback;
static int vm_taylor_active_depth;

/** @brief Read the tangent (derivative component) of a dual-number result,
 *         or 0.0 if the callable returned a constant (non-dual) value. */
static double vm_dual_tangent_of(VM* vm, Value v) {
    if (v.type == VAL_DUAL && v.as.ptr >= 0) {
        VmDual* rd = (VmDual*)vm->heap.objects[v.as.ptr]->opaque.ptr;
        return rd ? rd->tangent : 0.0;
    }
    return 0.0;
}

/* ── Vector-field output components, exactly ──
 *
 * div(F) and curl(F) are built from the SAME quantity: the tangent of output
 * component i after F has been called with component j of the point seeded.
 * Both used to reach that quantity through a central difference at h = 1e-7
 * — measurably, `curl` returned
 * #(1.1102230246251565e-09 -3.3306690738754696e-09 0) for a gradient field
 * whose curl is exactly zero. That is the cancellation noise of the step, not
 * a derivative.
 *
 * The forward dual already carries the answer when F returns a list or a
 * vector: each element is a VmDual and its tangent IS the partial. A plain
 * numeric element is equally exact — a component that does not depend on the
 * seeded variable has partial 0, which is precisely what a non-dual result
 * means here.
 *
 * The one shape the carrier cannot express is a TENSOR-returning field:
 * VmTensor::data is a bare double*, so packing dual components into a tensor
 * drops every tangent at construction. That is reported, not approximated —
 * the same ruling ESH-0369 applied to nested derivatives, for the same
 * reason: a named limitation is honest and a fabricated number is not.
 *
 * @return 1 when @p out_tangent holds the exact partial, 0 when the result
 *         shape cannot carry a tangent at all.
 */
static int vm_ad_field_component_tangent(VM* vm, Value result, int i,
                                         double* out_tangent) {
    if (!out_tangent) return 0;
    *out_tangent = 0.0;

    if (result.type == VAL_PAIR) {
        Value cur = result;
        for (int k = 0; k < i && cur.type == VAL_PAIR; k++) {
            cur = vm->heap.objects[cur.as.ptr]->cons.cdr;
        }
        if (cur.type != VAL_PAIR) return 1;   /* short field: absent component is 0 */
        *out_tangent = vm_dual_tangent_of(vm, vm->heap.objects[cur.as.ptr]->cons.car);
        return 1;
    }

    if (result.type == VAL_VECTOR && result.as.ptr >= 0) {
        VmVector* vv = (VmVector*)vm->heap.objects[result.as.ptr]->opaque.ptr;
        if (!vv || !vv->items || i >= vv->len) return 1;
        *out_tangent = vm_dual_tangent_of(vm, vv->items[i]);
        return 1;
    }

    if (result.type == VAL_TENSOR) return 0;  /* tangents lost at construction */

    /* Scalar-valued field: only component 0 exists; the rest are 0. */
    if (i == 0) *out_tangent = vm_dual_tangent_of(vm, result);
    return 1;
}

/** @brief The one diagnostic both div and curl raise when the field's result
 *         shape cannot carry a tangent. Named in one place so the two
 *         operators cannot drift apart in what they tell a caller. */
static void vm_ad_raise_tensor_field_unsupported(VM* vm, const char* op) {
    (void)op;
    vm_raise_error_msg(vm,
        "divergence/curl: a vector field that returns a TENSOR cannot be "
        "differentiated exactly on the VM — the VM's forward dual is a scalar "
        "carrier and VmTensor holds bare doubles, so every tangent is dropped "
        "when the components are packed. Return the field's components as a "
        "list or a vector, or use the native backend. (This used to fall back "
        "to a finite difference and return an approximation with no "
        "diagnostic.)");
}

/* ── AD point extraction: sized by the data, never by a fixed buffer ──
 *
 * Every AD entry point (gradient, jacobian, hessian, divergence, laplacian,
 * directional-derivative, reverse-gradient) needs the same thing: turn a
 * Scheme point — a list, a vector, a tensor of any rank, or a bare scalar —
 * into a flat `double*` of its ACTUAL length, plus N argument slots to call
 * the differentiated callable with.
 *
 * Historically each of those cases open-coded the extraction against a fixed
 * `double point[64]` and clamped with `n < 64` / `min(total, 64)`. Past 64
 * parameters the clamp did not fail: it computed the gradient of a truncated
 * point, called an N-arity closure with 64 arguments (so the remaining
 * parameters read whatever was on the operand stack), and returned the short
 * vector as if it were complete. A wrong gradient that looks well-formed is
 * the worst failure mode an AD system can have, so the buffers are now sized
 * from the data: an arena allocation out of the VM's active region, whose
 * lifetime matches the tape's. There is no parameter-count limit left. */

/** @brief Number of scalar components in an AD point value: list length,
 *         vector length, tensor element count, or 1 for a bare scalar.
 *         Returns the true count with no clamping. */
static int64_t vm_ad_point_arity(VM* vm, Value x_val, int* is_collection) {
    if (is_collection) *is_collection = 1;
    if (x_val.type == VAL_PAIR) {
        int64_t n = 0;
        Value cur = x_val;
        while (cur.type == VAL_PAIR && is_valid_heap_ptr(vm, cur.as.ptr)) {
            n++;
            cur = vm->heap.objects[cur.as.ptr]->cons.cdr;
        }
        return n;
    }
    if (x_val.type == VAL_VECTOR && is_valid_heap_ptr(vm, x_val.as.ptr)) {
        VmVector* vec = (VmVector*)vm->heap.objects[x_val.as.ptr]->opaque.ptr;
        return vec ? (int64_t)vec->len : 0;
    }
    if (x_val.type == VAL_TENSOR && is_valid_heap_ptr(vm, x_val.as.ptr)) {
        VmTensor* t = (VmTensor*)vm->heap.objects[x_val.as.ptr]->opaque.ptr;
        return (t && t->data) ? t->total : 0;
    }
    if (is_collection) *is_collection = 0;
    return 1;
}

/* `reverse-gradient` accepts real scalar points only. as_number_vm() is a
 * conversion helper, not a validator: carriers and unknown heap tags can
 * otherwise become a plausible 0.0 point and produce a fabricated gradient. */
static int vm_ad_real_scalar_value(VM* vm, Value value) {
    switch (value.type) {
    case VAL_INT: case VAL_FLOAT: return 1;
    case VAL_RATIONAL: return is_valid_heap_ptr(vm, value.as.ptr) && is_heap_type(vm, value, HEAP_RATIONAL);
    case VAL_BIGNUM: return is_valid_heap_ptr(vm, value.as.ptr) && is_heap_type(vm, value, HEAP_BIGNUM);
    default: return 0;
    }
}

static void vm_ad_record_unary_result(VM* vm, int source_node, Value source,
        int destination, int (*record)(AdTape*, int)) {
    if (!vm || destination < 0 || destination >= STACK_SIZE) return;
    if (!vm->active_tape) { vm->ad_node_map[destination] = -1; return; }
    vm->ad_node_map[destination] = -1;
    if (source_node == -1) return;
    AdTape* tape = (AdTape*)vm->active_tape;
    if (!vm_ad_real_scalar_value(vm, source) || source_node < 0 || source_node >= tape->len) {
        vm_raise_error_msg(vm, "reverse-gradient: invalid unary operand tape metadata");
        return;
    }
    int result = record(tape, source_node);
    if (result < 0) { vm_raise_error_msg(vm, "reverse-gradient: tape allocation failed"); return; }
    vm->ad_node_map[destination] = result;
}

static int vm_ad_real_point_value(VM* vm, Value point) {
    if (point.type == VAL_PAIR) {
        Value cur = point;
        while (cur.type == VAL_PAIR) {
            if (!is_valid_heap_ptr(vm, cur.as.ptr) || !is_heap_type(vm, cur, HEAP_CONS) ||
                !vm_ad_real_scalar_value(vm, vm->heap.objects[cur.as.ptr]->cons.car)) return 0;
            cur = vm->heap.objects[cur.as.ptr]->cons.cdr;
        }
        return cur.type == VAL_NIL;
    }
    if (point.type == VAL_VECTOR) {
        if (!is_valid_heap_ptr(vm, point.as.ptr)) return 0;
        VmVector* vector = (VmVector*)vm->heap.objects[point.as.ptr]->opaque.ptr;
        if (!vector) return 0;
        for (int i = 0; i < vector->len; ++i)
            if (!vm_ad_real_scalar_value(vm, vector->items[i])) return 0;
        return 1;
    }
    if (point.type == VAL_TENSOR) {
        if (!is_valid_heap_ptr(vm, point.as.ptr)) return 0;
        VmTensor* tensor = (VmTensor*)vm->heap.objects[point.as.ptr]->opaque.ptr;
        return tensor && tensor->data && !tensor->dual_data && tensor->total >= 0;
    }
    return vm_ad_real_scalar_value(vm, point);
}

/** @brief Flatten an AD point (list | vector | tensor of any rank | scalar)
 *         into arena-backed storage sized by the point itself.
 *
 * Points are classified by runtime value, never by construction form: a
 * `(vector ...)` point, an `#(...)` literal, a `(list ...)` and an N-D tensor
 * of the same components all extract identically.
 *
 * @param out_n           receives the component count (0 on failure)
 * @param is_collection   receives 1 for list/vector/tensor, 0 for a scalar
 * @return The flattened components, or NULL when the point is empty or the
 *         arena is exhausted (never a truncated prefix).
 */
static double* vm_ad_extract_point(VM* vm, Value x_val, int64_t* out_n,
                                   int* is_collection) {
    int coll = 0;
    int64_t n = vm_ad_point_arity(vm, x_val, &coll);
    if (is_collection) *is_collection = coll;
    if (out_n) *out_n = 0;
    if (n <= 0) return NULL;
    if ((uint64_t)n > SIZE_MAX / sizeof(double)) return NULL;

    double* point = (double*)vm_alloc(&vm->heap.regions, (size_t)n * sizeof(double));
    if (!point) { vm->error = 1; return NULL; }

    int64_t i = 0;
    if (x_val.type == VAL_PAIR) {
        Value cur = x_val;
        while (cur.type == VAL_PAIR && is_valid_heap_ptr(vm, cur.as.ptr) && i < n) {
            point[i++] = as_number_vm(vm, vm->heap.objects[cur.as.ptr]->cons.car);
            cur = vm->heap.objects[cur.as.ptr]->cons.cdr;
        }
    } else if (x_val.type == VAL_VECTOR && is_valid_heap_ptr(vm, x_val.as.ptr)) {
        VmVector* vec = (VmVector*)vm->heap.objects[x_val.as.ptr]->opaque.ptr;
        if (vec) for (; i < n && i < (int64_t)vec->len; i++)
            point[i] = as_number_vm(vm, vec->items[i]);
    } else if (x_val.type == VAL_TENSOR && is_valid_heap_ptr(vm, x_val.as.ptr)) {
        VmTensor* t = (VmTensor*)vm->heap.objects[x_val.as.ptr]->opaque.ptr;
        if (t && t->data) for (; i < n && i < t->total; i++) point[i] = t->data[i];
    } else {
        point[0] = as_number_vm(vm, x_val);
        i = 1;
    }
    if (out_n) *out_n = i;
    return point;
}

/** @brief The components of a collection point as VM values, carriers kept
 *         (a tensor's components are its doubles). */
static Value* vm_ad_point_values(VM* vm, Value x_val, int64_t n) {
    if (n <= 0 || (uint64_t)n > SIZE_MAX / sizeof(Value)) return NULL;
    Value* out = (Value*)vm_alloc(&vm->heap.regions, (size_t)n * sizeof(Value));
    if (!out) { vm->error = 1; return NULL; }
    int64_t i = 0;
    if (x_val.type == VAL_PAIR) {
        Value cur = x_val;
        while (cur.type == VAL_PAIR && is_valid_heap_ptr(vm, cur.as.ptr) && i < n) {
            out[i++] = vm->heap.objects[cur.as.ptr]->cons.car;
            cur = vm->heap.objects[cur.as.ptr]->cons.cdr;
        }
    } else if (x_val.type == VAL_VECTOR && is_valid_heap_ptr(vm, x_val.as.ptr)) {
        VmVector* vec = (VmVector*)vm->heap.objects[x_val.as.ptr]->opaque.ptr;
        if (vec) for (; i < n && i < (int64_t)vec->len; i++) out[i] = vec->items[i];
    } else if (x_val.type == VAL_TENSOR && is_valid_heap_ptr(vm, x_val.as.ptr)) {
        VmTensor* t = (VmTensor*)vm->heap.objects[x_val.as.ptr]->opaque.ptr;
        if (t && t->data) for (; i < n && i < t->total; i++) out[i] = FLOAT_VAL(t->data[i]);
    } else {
        out[i++] = x_val;
    }
    for (; i < n; i++) out[i] = FLOAT_VAL(0.0);
    return out;
}

/** @brief Arena-allocate @p n argument slots for an AD closure call, sized by
 *         the point's arity rather than a fixed maximum. */
static Value* vm_ad_arg_slots(VM* vm, int64_t n) {
    if (n <= 0) return NULL;
    if ((uint64_t)n > SIZE_MAX / sizeof(Value)) return NULL;
    Value* args = (Value*)vm_alloc(&vm->heap.regions, (size_t)n * sizeof(Value));
    if (!args) vm->error = 1;
    return args;
}

/** @brief Arena-allocate @p n doubles for an AD result (gradient row,
 *         Hessian/Jacobian plane) or a numeric staging buffer, sized by the
 *         data. */
static double* vm_ad_double_buf(VM* vm, int64_t n) {
    if (n <= 0) return NULL;
    if ((uint64_t)n > SIZE_MAX / sizeof(double)) return NULL;
    double* buf = (double*)vm_alloc(&vm->heap.regions, (size_t)n * sizeof(double));
    if (!buf) vm->error = 1;
    return buf;
}

/** @brief Build the single argument an ARITY-1 vector field receives.
 *
 * Returns a Scheme vector whose j-th element is a dual carrying point[j] with
 * tangent 1.0 for j == @p seed and 0.0 otherwise — i.e. the whole point, with
 * one component perturbed, so a field written `(lambda (v) …)` can read its
 * components back with `vref`/`vector-ref` and still carry the tangent.
 *
 * LE-12: the gradient path grew this inline first; divergence, curl and
 * jacobian all spread the point into N scalar arguments unconditionally and so
 * could not call an arity-1 field at all, even though every worked example in
 * the doc set writes fields that way (docs/reference/ad/operators.md:30, ":30
 * `f` is a one-argument function"). Factored out here so the four operators
 * resolve arity by the SAME rule rather than four times over.
 *
 * @return The vector Value, or NIL_VAL with vm->error set on allocation failure.
 */
static Value vm_ad_make_dual_vector(VM* vm, const double* point, int n, int seed) {
    int32_t vptr = heap_alloc(&vm->heap);
    if (vptr < 0) { vm->error = 1; return NIL_VAL; }
    VmVector* vv = (VmVector*)vm_alloc(&vm->heap.regions, sizeof(VmVector));
    if (!vv) { vm->error = 1; return NIL_VAL; }
    vv->len = n; vv->cap = n;
    vv->items = (Value*)vm_alloc(&vm->heap.regions, (size_t)n * sizeof(Value));
    if (!vv->items) { vm->error = 1; return NIL_VAL; }
    for (int j = 0; j < n; j++)
        vv->items[j] = vm_make_dual_val(vm, point[j], (j == seed) ? 1.0 : 0.0);
    vm->heap.objects[vptr]->type = HEAP_VECTOR;
    vm->heap.objects[vptr]->opaque.ptr = vv;
    return (Value){ .type = VAL_VECTOR, .as.ptr = vptr };
}

static Value vm_complex_value(VM* vm, VmComplex* result);

/* ── Nested differentiation: seed and extraction (ADR-0027) ──
 *
 * One rule for every forward operator. A pass runs as a LEVEL carrier when a
 * forward pass is already live or its point is already a carrier; otherwise
 * it keeps its un-nested seed (the scalar dual for `derivative`, the classic
 * tower for `derivative-n`/`taylor`). Extraction reads the result in the
 * pass's own epoch, so whatever the enclosing levels carried is returned
 * whole to them. */

/** @brief The point of a pass as a carrier: a dual is itself, a number is a
 *         scalar constant (exact when the number is). */
static VmDual* vm_ad_point_carrier(VM* vm, Value v) {
    if (v.type == VAL_DUAL && v.as.ptr >= 0 && is_valid_heap_ptr(vm, v.as.ptr) &&
        vm->heap.objects[v.as.ptr]->opaque.ptr)
        return (VmDual*)vm->heap.objects[v.as.ptr]->opaque.ptr;
    return vm_dual_constant(&vm->heap.regions, as_number_vm(vm, v),
                            vm_exact_rational_of(vm, v));
}

static int vm_ad_runs_as_level(VM* vm, Value point) {
    if (vm->ad_live_passes > 0 || point.type == VAL_DUAL) return 1;
    if (point.type == VAL_COMPLEX && point.as.ptr >= 0 &&
        is_valid_heap_ptr(vm, point.as.ptr)) {
        VmComplex* z = (VmComplex*)vm->heap.objects[point.as.ptr]->opaque.ptr;
        return z && (z->creal || z->cimag);
    }
    return 0;
}

/** @brief A coefficient as a VM value: a scalar constant is its number, any
 *         other carrier stays a VAL_DUAL for the enclosing pass. */
static Value vm_ad_coeff_value(VM* vm, VmDual* c) {
    if (!c) { vm->error = 1; return NIL_VAL; }
    /* SW-224: with no forward pass live, no perturbation remains that a
     * carrier could belong to, so whatever a coefficient still carries (a
     * NaN or infinite tangent a pole left behind, a tower of a finished
     * pass) is not user-visible: the value is its primal. This is the one
     * exit every extraction takes, so no result ever surfaces as a dual. */
    if (vm->ad_live_passes == 0 && !vm_dual_is_constant(c)) {
        VmRational* e = vm_dual_exact_value(c);
        if (e) {
            Value v = vm_exact_rational_val(vm, e);
            if (v.type != VAL_NIL) return v;
        }
        return FLOAT_VAL(c->kind == VM_DUAL_KIND_TAYLOR && c->coeff ? c->coeff[0] : c->primal);
    }
    if (vm_dual_is_constant(c)) {
        if (c->eprimal) {
            Value v = vm_exact_rational_val(vm, c->eprimal);
            if (v.type != VAL_NIL) return v;
        }
        return FLOAT_VAL(c->primal);
    }
    return vm_make_taylor_val(vm, c);
}

/** @brief Section 4 on one real component: coefficient k (or k! times it) of
 *         @p part in @p epoch, or, when the part does not depend on this
 *         level, the part itself at order 0 and a zero otherwise. */
static VmDual* vm_ad_read_part(VM* vm, VmDual* part, uint64_t epoch, uint32_t k,
                               int derivative, int point_exact) {
    VmRegionStack* rs = &vm->heap.regions;
    if (epoch == 0 && part->kind == VM_DUAL_KIND_SCALAR && k <= 1) {
        /* The un-nested first-order pass: its perturbation is the scalar
         * dual's tangent. */
        if (k == 0) return part;
        return vm_dual_constant(rs, part->tangent, vm_dual_exact_tangent(part));
    }
    VmDual* c = epoch == 0 ? NULL
        : derivative ? vm_dual_level_derivative(rs, part, epoch, k)
                     : vm_dual_level_coefficient(rs, part, epoch, k);
    if (c) return c;
    if (k == 0) return part;
    return point_exact
        ? vm_dual_constant(rs, 0.0, vm_rational_from_int(vm_active_arena(rs), 0))
        : vm_dual_constant(rs, 0.0, NULL);
}

/** @brief Read the result of the pass of @p epoch (0: the un-nested scalar
 *         dual pass): coefficient @p k, or k! times it when @p derivative.
 *         A vector or list result is read element by element, a complex
 *         result part by part. */
static Value vm_ad_level_read(VM* vm, Value result, uint64_t epoch, uint32_t k,
                              int derivative, int point_exact) {
    VmRegionStack* rs = &vm->heap.regions;
    if (result.type == VAL_VECTOR && result.as.ptr >= 0 &&
        is_valid_heap_ptr(vm, result.as.ptr)) {
        VmVector* v = (VmVector*)vm->heap.objects[result.as.ptr]->opaque.ptr;
        int n = v ? (int)v->len : 0;
        Value* items = n > 0 ? (Value*)vm_alloc(rs, (size_t)n * sizeof(Value)) : NULL;
        if (n > 0 && !items) { vm->error = 1; return NIL_VAL; }
        for (int i = 0; i < n; i++)
            items[i] = vm_ad_level_read(vm, v->items[i], epoch, k, derivative, point_exact);
        return vm_make_value_vector(vm, items, n);
    }
    if (result.type == VAL_PAIR && is_valid_heap_ptr(vm, result.as.ptr)) {
        Value car = vm->heap.objects[result.as.ptr]->cons.car;
        Value cdr = vm->heap.objects[result.as.ptr]->cons.cdr;
        Value head = vm_ad_level_read(vm, car, epoch, k, derivative, point_exact);
        Value tail = cdr.type == VAL_NIL ? cdr
                   : vm_ad_level_read(vm, cdr, epoch, k, derivative, point_exact);
        return vm_cons_value(vm, head, tail);
    }
    if (result.type == VAL_DUAL && result.as.ptr >= 0 &&
        is_valid_heap_ptr(vm, result.as.ptr)) {
        VmDual* r = (VmDual*)vm->heap.objects[result.as.ptr]->opaque.ptr;
        if (r && vm_dual_carrier_epoch(r) == epoch)
            return vm_ad_coeff_value(vm, vm_ad_read_part(vm, r, epoch, k,
                                                         derivative, point_exact));
    } else if (result.type == VAL_COMPLEX && result.as.ptr >= 0 &&
               is_valid_heap_ptr(vm, result.as.ptr)) {
        /* ADR-0025/0027: a complex value stays the outermost structure; each
         * part is read in this level on its own. */
        VmComplex* z = (VmComplex*)vm->heap.objects[result.as.ptr]->opaque.ptr;
        if (z) {
            VmDual* re = z->creal ? z->creal : vm_dual_constant(rs, z->real, NULL);
            VmDual* im = z->cimag ? z->cimag : vm_dual_constant(rs, z->imag, NULL);
            re = vm_ad_read_part(vm, re, epoch, k, derivative, 0);
            im = vm_ad_read_part(vm, im, epoch, k, derivative, 0);
            return vm_complex_value(vm, vm_complex_from_parts(rs, re, im));
        }
    }
    /* The result does not depend on this pass: order 0 is the result, and
     * a higher order is a zero that is exact when both the point and the
     * result are (the numeric tower's contagion). */
    if (k == 0) return result;
    return point_exact && vm_exact_rational_of(vm, result) ? INT_VAL(0) : FLOAT_VAL(0.0);
}

/** @brief Seed the pass for @p f at @p point with @p order and call it.
 *         @p epoch_out receives the pass's epoch, @p point_exact whether its
 *         point is exact. A complex point perturbs its real coordinate (the
 *         holomorphic dz = 1); the imaginary part is constant in this pass. */
static Value vm_ad_seed_and_call(VM* vm, Value f, Value point, uint32_t order,
                                 uint64_t* epoch_out, int* point_exact) {
    VmRegionStack* rs = &vm->heap.regions;
    uint64_t epoch = vm_dual_next_taylor_epoch();
    int level = vm_ad_runs_as_level(vm, point);
    *epoch_out = epoch;
    *point_exact = 0;
    Value arg;
    if (point.type == VAL_COMPLEX && point.as.ptr >= 0 &&
        is_valid_heap_ptr(vm, point.as.ptr)) {
        VmComplex* z = (VmComplex*)vm->heap.objects[point.as.ptr]->opaque.ptr;
        VmDual* re = z->creal ? z->creal : vm_dual_constant(rs, z->real, NULL);
        VmDual* seed = level ? vm_dual_level_seed(rs, re, order, epoch)
                             : vm_dual_make_taylor_seed(rs, NULL, z->real, order, 0, epoch);
        VmDual* im = z->cimag ? z->cimag : vm_dual_constant(rs, z->imag, NULL);
        arg = vm_complex_value(vm, vm_complex_from_parts(rs, seed, im));
    } else {
        VmDual* p = vm_ad_point_carrier(vm, point);
        if (!p) { vm->error = 1; return NIL_VAL; }
        VmRational* exact = vm_dual_exact_value(p);
        *point_exact = exact != NULL;
        VmDual* seed = level
            ? vm_dual_level_seed(rs, p, order, epoch)
            : vm_dual_make_taylor_seed(rs, exact, p->primal, order, exact != NULL, epoch);
        arg = vm_make_taylor_val(vm, seed);
    }
    if (arg.type == VAL_NIL) { vm->error = 1; return NIL_VAL; }
    return vm_ad_call_closure(vm, f, &arg, 1);
}

/** @brief `(derivative-n f x k)` and `(taylor f x k)`: the k-th derivative,
 *         or the coefficient list (c0 ... ck). Order 0 is evaluation. */
static Value vm_taylor_pass(VM* vm, Value f, Value point, uint32_t order,
                            int want_list) {
    if (f.type != VAL_CLOSURE) {
        vm_raise_error_msg(vm, "taylor/derivative-n: the first argument must be a callable function");
        return NIL_VAL;
    }
    if (order == 0) {
        Value evaluated = vm_ad_call_closure(vm, f, &point, 1);
        return want_list ? vm_cons_value(vm, evaluated, NIL_VAL) : evaluated;
    }
    uint64_t epoch = 0;
    int point_exact = 0;
    Value result = vm_ad_seed_and_call(vm, f, point, order, &epoch, &point_exact);
    if (vm->error) return NIL_VAL;
    if (!want_list)
        return vm_ad_level_read(vm, result, epoch, order, 1, point_exact);
    Value out = NIL_VAL;
    for (uint32_t k = order + 1; k-- > 0;)
        out = vm_cons_value(vm, vm_ad_level_read(vm, result, epoch, k, 0, point_exact), out);
    return out;
}

/** @brief A first-order `derivative` that runs as an order-1 level. */
static Value vm_derivative_level(VM* vm, Value f, Value x) {
    uint64_t epoch = 0;
    int point_exact = 0;
    Value result = vm_ad_seed_and_call(vm, f, x, 1, &epoch, &point_exact);
    if (vm->error) return NIL_VAL;
    return vm_ad_level_read(vm, result, epoch, 1, 1, point_exact);
}

/* ── Every vector operator reaches the level protocol (ADR-0027 section 3) ──
 *
 * jacobian, the vector-point hessian, divergence, curl, laplacian and
 * directional-derivative are assembled from forward passes. Nested inside a
 * live pass, or at a point whose components are carriers, each pass is a
 * level of its own over the components' carriers, and the pieces are combined
 * in the generic carrier arithmetic, so the enclosing perturbations reach the
 * answer. Un-nested, the operators keep their scalar-dual fast paths. */

/** @brief Does the point (or direction) carry a carrier in a component? */
static int vm_ad_values_carry(const Value* comps, int n) {
    for (int j = 0; comps && j < n; j++) if (comps[j].type == VAL_DUAL) return 1;
    return 0;
}

/** @brief Call @p f on the component values, as one vector for an arity-1
 *         field and spread otherwise. */
static Value vm_ad_call_components(VM* vm, Value f, Value* args, int n, int arity) {
    if (arity == 1) {
        Value v = vm_make_value_vector(vm, args, n);
        return vm_ad_call_closure(vm, f, &v, 1);
    }
    return vm_ad_call_closure(vm, f, args, n);
}

/** @brief One forward level pass of order @p order over the point
 *         @p comps: x_j = p_j + dir_j t_E, where dir is the unit vector e_i
 *         when @p dir is NULL. Returns f(x); @p epoch_out names the level. */
static Value vm_ad_level_pass(VM* vm, Value f, const Value* comps, int n, int arity,
                              int i, const Value* dir, uint32_t order,
                              uint64_t* epoch_out) {
    VmRegionStack* rs = &vm->heap.regions;
    uint64_t epoch = vm_dual_next_taylor_epoch();
    *epoch_out = epoch;
    Value* args = vm_ad_arg_slots(vm, n);
    if (!args) return NIL_VAL;
    VmDual* t = dir ? vm_dual_level_seed(rs, vm_dual_constant(rs, 0.0,
                          vm_rational_from_int(vm_active_arena(rs), 0)), order, epoch)
                    : NULL;
    for (int j = 0; j < n; j++) {
        if (!dir) {
            args[j] = j == i ? vm_make_taylor_val(vm, vm_dual_level_seed(
                                   rs, vm_ad_point_carrier(vm, comps[j]), order, epoch))
                             : comps[j];
        } else {
            VmDual* x = vm_dual_add(rs, vm_ad_point_carrier(vm, comps[j]),
                                    vm_dual_mul(rs, vm_ad_point_carrier(vm, dir[j]), t));
            args[j] = vm_make_taylor_val(vm, x);
        }
        if (args[j].type == VAL_NIL) { vm->error = 1; return NIL_VAL; }
    }
    return vm_ad_call_components(vm, f, args, n, arity);
}

/** @brief Component @p r of a field value (vector, list, or a scalar for
 *         r == 0); a missing component is 0. */
static Value vm_ad_field_part(VM* vm, Value v, int r) {
    if (v.type == VAL_VECTOR && is_valid_heap_ptr(vm, v.as.ptr)) {
        VmVector* vv = (VmVector*)vm->heap.objects[v.as.ptr]->opaque.ptr;
        return vv && r < (int)vv->len ? vv->items[r] : INT_VAL(0);
    }
    if (v.type == VAL_PAIR) {
        for (int k = 0; k < r && v.type == VAL_PAIR; k++) v = vm->heap.objects[v.as.ptr]->cons.cdr;
        return v.type == VAL_PAIR ? vm->heap.objects[v.as.ptr]->cons.car : INT_VAL(0);
    }
    return r == 0 ? v : INT_VAL(0);
}

static int vm_ad_field_len(VM* vm, Value v) {
    if (v.type == VAL_VECTOR && is_valid_heap_ptr(vm, v.as.ptr)) {
        VmVector* vv = (VmVector*)vm->heap.objects[v.as.ptr]->opaque.ptr;
        return vv ? (int)vv->len : 0;
    }
    int n = 0;
    while (v.type == VAL_PAIR) { n++; v = vm->heap.objects[v.as.ptr]->cons.cdr; }
    return n;
}

/** @brief a + s*b in the generic carrier arithmetic (s = +1 or -1). */
static Value vm_ad_value_axpy(VM* vm, Value a, Value b, int s) {
    VmRegionStack* rs = &vm->heap.regions;
    VmDual* x = vm_ad_point_carrier(vm, a);
    VmDual* y = vm_ad_point_carrier(vm, b);
    VmDual* r = x && y ? (s > 0 ? vm_dual_add(rs, x, y) : vm_dual_sub(rs, x, y)) : NULL;
    return vm_ad_coeff_value(vm, r);
}

/** @brief Pack @p e (row-major, of the given shape) as a tensor. A carrier
 *         entry rides in the parallel dual_data array, so an enclosing pass
 *         reads it back through tensor-ref/vector-ref. */
static Value vm_ad_pack_tensor(VM* vm, const Value* e, const int64_t* shape, int rank) {
    int64_t total = 1;
    for (int k = 0; k < rank; k++) total *= shape[k];
    VmTensor* t = vm_tensor_new(&vm->heap.regions, shape, rank);
    if (!t) { vm->error = 1; return NIL_VAL; }
    int carriers = 0;
    for (int64_t i = 0; i < total; i++) carriers |= e[i].type == VAL_DUAL;
    if (carriers) {
        t->dual_data = (VmDual*)vm_alloc(&vm->heap.regions, (size_t)total * sizeof(VmDual));
        if (!t->dual_data) { vm->error = 1; return NIL_VAL; }
        memset(t->dual_data, 0, (size_t)total * sizeof(VmDual));
        t->dtype = VM_TENSOR_DTYPE_DUAL;
    }
    for (int64_t i = 0; i < total; i++) {
        t->data[i] = as_number_vm(vm, e[i]);
        if (!carriers) continue;
        if (e[i].type == VAL_DUAL) t->dual_data[i] = *vm_ad_point_carrier(vm, e[i]);
        else { t->dual_data[i].primal = t->data[i]; t->dual_data[i].eprimal = vm_exact_rational_of(vm, e[i]); }
    }
    int32_t ptr = heap_alloc(&vm->heap);
    if (ptr < 0) { vm->error = 1; return NIL_VAL; }
    vm->heap.objects[ptr]->type = HEAP_TENSOR;
    vm->heap.objects[ptr]->opaque.ptr = t;
    return (Value){.type = VAL_TENSOR, .as.ptr = ptr};
}

/** @brief The Jacobian as an m x n tensor: column i is the
 *         derivative of every output along e_i. */
static Value vm_ad_level_jacobian(VM* vm, Value f, const Value* comps, int n, int arity) {
    Value* cols = vm_ad_arg_slots(vm, n);
    if (!cols) return NIL_VAL;
    int m = -1;
    for (int i = 0; i < n; i++) {
        uint64_t epoch = 0;
        Value r = vm_ad_level_pass(vm, f, comps, n, arity, i, NULL, 1, &epoch);
        if (vm->error) return NIL_VAL;
        if (r.type != VAL_VECTOR && r.type != VAL_PAIR) {
            vm_raise_error_msg(vm, "jacobian: function returned a non-vector value; jacobian is defined for vector-valued functions (R^n -> R^m). Use gradient for scalar-valued functions.");
            return NIL_VAL;
        }
        cols[i] = vm_ad_level_read(vm, r, epoch, 1, 1, 0);
        if (m < 0) m = vm_ad_field_len(vm, cols[i]);
    }
    if (m < 0) m = 0;
    Value* e = vm_ad_arg_slots(vm, (int64_t)(m > 0 ? m : 1) * n);
    if (!e) return NIL_VAL;
    for (int r = 0; r < m; r++)
        for (int i = 0; i < n; i++) e[r * n + i] = vm_ad_field_part(vm, cols[i], r);
    int64_t shape[2] = { m, n };
    return vm_ad_pack_tensor(vm, e, shape, 2);
}

/** @brief The vector-point Hessian through two nested order-1 levels per
 *         entry: x_k = p_k + d_ki t1 + d_kj t2, H_ij = d/dt2 d/dt1 f. */
static Value vm_ad_level_hessian(VM* vm, Value f, const Value* comps, int n, int arity) {
    VmRegionStack* rs = &vm->heap.regions;
    Value* e = vm_ad_arg_slots(vm, (int64_t)n * n);
    Value* args = vm_ad_arg_slots(vm, n);
    if (!e || !args) return NIL_VAL;
    for (int i = 0; i < n; i++) {
        for (int j = i; j < n; j++) {
            uint64_t e1 = vm_dual_next_taylor_epoch(), e2 = vm_dual_next_taylor_epoch();
            for (int k = 0; k < n; k++) {
                VmDual* x = vm_ad_point_carrier(vm, comps[k]);
                if (x && k == i) x = vm_dual_level_seed(rs, x, 1, e1);
                if (x && k == j) x = vm_dual_level_seed(rs, x, 1, e2);
                args[k] = vm_make_taylor_val(vm, x);
                if (args[k].type == VAL_NIL) { vm->error = 1; return NIL_VAL; }
            }
            Value r = vm_ad_call_components(vm, f, args, n, arity);
            if (vm->error) return NIL_VAL;
            Value hij = vm_ad_level_read(vm, vm_ad_level_read(vm, r, e2, 1, 1, 0), e1, 1, 1, 0);
            e[i * n + j] = hij;
            e[j * n + i] = hij;
        }
    }
    int64_t shape[2] = { n, n };
    return vm_ad_pack_tensor(vm, e, shape, 2);
}

/** @brief div F = sum_i dF_i/dx_i. */
static Value vm_ad_level_divergence(VM* vm, Value f, const Value* comps, int n, int arity) {
    Value acc = INT_VAL(0);
    for (int i = 0; i < n && !vm->error; i++) {
        uint64_t epoch = 0;
        Value r = vm_ad_level_pass(vm, f, comps, n, arity, i, NULL, 1, &epoch);
        if (vm->error) return NIL_VAL;
        acc = vm_ad_value_axpy(vm, acc, vm_ad_field_part(vm, vm_ad_level_read(vm, r, epoch, 1, 1, 0), i), 1);
    }
    return acc;
}

/** @brief laplacian f = sum_i d^2 f/dx_i^2, one order-2 level per axis. */
static Value vm_ad_level_laplacian(VM* vm, Value f, const Value* comps, int n, int arity) {
    Value acc = INT_VAL(0);
    for (int i = 0; i < n && !vm->error; i++) {
        uint64_t epoch = 0;
        Value r = vm_ad_level_pass(vm, f, comps, n, arity, i, NULL, 2, &epoch);
        if (vm->error) return NIL_VAL;
        acc = vm_ad_value_axpy(vm, acc, vm_ad_level_read(vm, r, epoch, 2, 1, 0), 1);
    }
    return acc;
}

/** @brief curl F from the Jacobian's columns (a 2-D field is embedded with
 *         F3 = 0 and no z dependence), as a 3-vector tensor. */
static Value vm_ad_level_curl(VM* vm, Value f, const Value* comps, int n, int arity) {
    int nc = n < 3 ? n : 3;
    Value col[3] = { INT_VAL(0), INT_VAL(0), INT_VAL(0) };
    for (int j = 0; j < nc; j++) {
        uint64_t epoch = 0;
        Value r = vm_ad_level_pass(vm, f, comps, nc, arity, j, NULL, 1, &epoch);
        if (vm->error) return NIL_VAL;
        col[j] = vm_ad_level_read(vm, r, epoch, 1, 1, 0);
    }
#define J(i, j) ((j) < nc ? vm_ad_field_part(vm, col[j], (i)) : INT_VAL(0))
    Value e[3] = {
        vm_ad_value_axpy(vm, J(2, 1), J(1, 2), -1),
        vm_ad_value_axpy(vm, J(0, 2), J(2, 0), -1),
        vm_ad_value_axpy(vm, J(1, 0), J(0, 1), -1) };
#undef J
    int64_t shape[1] = { 3 };
    return vm_ad_pack_tensor(vm, e, shape, 1);
}

/** @brief D_v f = d/dt f(x + v t) at t = 0, one level. */
static Value vm_ad_level_directional(VM* vm, Value f, const Value* comps,
                                     const Value* dir, int n, int arity) {
    uint64_t epoch = 0;
    Value r = vm_ad_level_pass(vm, f, comps, n, arity, -1, dir, 1, &epoch);
    if (vm->error) return NIL_VAL;
    return vm_ad_level_read(vm, r, epoch, 1, 1, 0);
}

/** @brief Should a vector operator take the level route: inside a live pass,
 *         or with a carrier among its point's components? */
static int vm_ad_vector_op_nested(VM* vm, const Value* comps, int n) {
    return vm->ad_live_passes > 0 || vm_ad_values_carry(comps, n);
}



/** @brief Exact forward-mode gradient of @p f_val at @p x_val.
 *
 * Arity-resolved to mirror the native codegen path exactly:
 *   - scalar point            -> f'(x), a bare scalar Value
 *   - collection, arity == 1  -> f receives the whole point as ONE vector
 *     argument; each of N dual passes seeds one component (a vector of dual
 *     elements read back via vref inside f)
 *   - collection, arity != 1  -> f receives N scalar arguments; each of N dual
 *     passes spreads the components into N scalar duals
 * Returns a Scheme vector `#(∂f/∂x1 …)` for a collection point (matching the
 * native `#(...)` return) or a bare scalar for a scalar point.  Forward-mode
 * dual arithmetic is the same mode the native `-r` path uses for a
 * multi-argument scalar loss, so the two agree to the last bit. */
static Value vm_gradient_compute(VM* vm, Value f_val, Value x_val) {
    int arity = vm_closure_arity(vm, f_val);

    /* ADR-0027: a scalar point inside a live pass, or a point that is
     * already a carrier, runs as an order-1 level, so the enclosing
     * perturbations survive the flattening below. */
    if ((x_val.type == VAL_DUAL || x_val.type == VAL_INT || x_val.type == VAL_FLOAT ||
         x_val.type == VAL_RATIONAL || x_val.type == VAL_BIGNUM) &&
        vm_ad_runs_as_level(vm, x_val))
        return vm_derivative_level(vm, f_val, x_val);

    int is_collection = 0;
    int64_t point_n = 0;
    double* point = vm_ad_extract_point(vm, x_val, &point_n, &is_collection);
    if (!point || point_n <= 0) return FLOAT_VAL(0);
    int n = (int)point_n;

    /* Scalar point → scalar derivative (single dual pass).
     *
     * SW-85: vm_ad_extract_point() has already flattened the point into
     * `double* point`, so exactness has to be recovered from the ORIGINAL
     * x_val, not from point[0] — by the time it is a double it is too late.
     * `gradient` at an exact scalar point is the same divergence `derivative`
     * had, and PARITY.tsv's op:GRADIENT row records it as the same fix. */
    if (!is_collection && n == 1) {
        VmRational* xr = vm_exact_rational_of(vm, x_val);
        if (xr) {
            VmDual* ed = vm_dual_make_exact_seed(&vm->heap.regions, xr);
            if (ed) {
                int32_t dp = heap_alloc(&vm->heap);
                if (dp >= 0) {
                    vm->heap.objects[dp]->type = HEAP_DUAL;
                    vm->heap.objects[dp]->opaque.ptr = ed;
                    Value earg = (Value){.type = VAL_DUAL, .as.ptr = dp};
                    Value eres = vm_ad_call_closure(vm, f_val, &earg, 1);
                    if (eres.type == VAL_DUAL && eres.as.ptr >= 0) {
                        VmDual* rd = (VmDual*)vm->heap.objects[eres.as.ptr]->opaque.ptr;
                        VmRational* et = vm_dual_exact_tangent(rd);
                        if (et) {
                            Value ev = vm_exact_rational_val(vm, et);
                            if (ev.type != VAL_NIL) return ev;
                        }
                        return FLOAT_VAL(rd ? rd->tangent : 0);
                    }
                    return FLOAT_VAL(vm_dual_tangent_of(vm, eres));
                }
            }
        }
        Value dual_arg = vm_make_dual_val(vm, point[0], 1.0);
        Value result = vm_ad_call_closure(vm, f_val, &dual_arg, 1);
        return FLOAT_VAL(vm_dual_tangent_of(vm, result));
    }

    double* grads = vm_ad_double_buf(vm, n);
    Value* gradient_values = (Value*)vm_alloc(&vm->heap.regions,
                                               (size_t)n * sizeof(Value));
    if (!grads || !gradient_values) return FLOAT_VAL(0);
    for (int i = 0; i < n; i++) gradient_values[i] = FLOAT_VAL(0.0);

    /* ADR-0027: inside a live pass, or at a point whose components are
     * carriers, every component pass runs as its own order-1 level over the
     * component's carrier, so enclosing perturbations are kept. */
    Value* comps = vm_ad_point_values(vm, x_val, n);
    int nested = vm->ad_live_passes > 0;
    for (int j = 0; comps && j < n && !nested; j++) nested = comps[j].type == VAL_DUAL;
    if (nested && comps) {
        Value* args = vm_ad_arg_slots(vm, n);
        if (!args) return FLOAT_VAL(0);
        for (int i = 0; i < n && !vm->error; i++) {
            uint64_t epoch = vm_dual_next_taylor_epoch();
            VmDual* p = vm_ad_point_carrier(vm, comps[i]);
            Value seed = vm_make_taylor_val(vm, vm_dual_level_seed(&vm->heap.regions, p, 1, epoch));
            for (int j = 0; j < n; j++) args[j] = j == i ? seed : comps[j];
            Value result;
            if (arity == 1) {
                Value* items = vm_ad_arg_slots(vm, n);
                if (!items) return FLOAT_VAL(0);
                memcpy(items, args, (size_t)n * sizeof(Value));
                result = vm_ad_call_closure(vm, f_val, (Value[]){vm_make_value_vector(vm, items, n)}, 1);
            } else {
                result = vm_ad_call_closure(vm, f_val, args, n);
            }
            gradient_values[i] = vm_ad_level_read(vm, result, epoch, 1, 1,
                                                  vm_dual_exact_value(p) != NULL);
            grads[i] = 0.0;
        }
        return vm_make_value_vector(vm, gradient_values, n);
    }

    if (arity == 1) {
        /* Whole-collection loss: pass one vector of dual elements per pass. */
        for (int i = 0; i < n; i++) {
            Value arg = vm_ad_make_dual_vector(vm, point, n, i);
            if (vm->error) break;
            Value result = vm_ad_call_closure(vm, f_val, &arg, 1);
            grads[i] = vm_dual_tangent_of(vm, result);
        }
    } else {
        /* Spread: f takes N scalar args (arity == n, or unknown). */
        Value* args = vm_ad_arg_slots(vm, n);
        if (!args) return FLOAT_VAL(0);
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++)
                args[j] = vm_make_dual_val(vm, point[j], (j == i) ? 1.0 : 0.0);
            Value result = vm_ad_call_closure(vm, f_val, args, n);
            grads[i] = vm_dual_tangent_of(vm, result);
        }
    }

    for (int i = 0; i < n; i++)
        if (gradient_values[i].type == VAL_FLOAT && grads[i] != 0.0)
            gradient_values[i] = FLOAT_VAL(grads[i]);
    return vm_make_value_vector(vm, gradient_values, n);
}

/** @brief Peek into a closure's bytecode to find the native function id (fid)
 *         it's a thin wrapper around, by scanning its first few instructions
 *         for an OP_NATIVE_CALL before an OP_RETURN. Used to recognize
 *         first-class references to builtins (e.g. for AD dual-number
 *         dispatch). Returns -1 if `fn` isn't such a wrapper closure. */
static int vm_closure_native_id(VM* vm, Value fn) {
    if (!vm || fn.type != VAL_CLOSURE || fn.as.ptr < 0 || fn.as.ptr >= vm->heap.capacity) return -1;
    HeapObject* cl = vm->heap.objects[fn.as.ptr];
    if (!cl || cl->type != HEAP_CLOSURE) return -1;
    int pc = cl->closure.func_pc;
    if (pc < 0 || pc >= vm->code_len) return -1;

    for (int i = 0; i < 8 && pc + i < vm->code_len; i++) {
        Instr ins = vm->code[pc + i];
        if (ins.op == OP_NATIVE_CALL) return ins.operand;
        if (ins.op == OP_RETURN) break;
    }
    return -1;
}

/**
 * @brief Central native-function dispatcher for the bytecode VM: given a
 *        native function id (fid) popped from an OP_NATIVE_CALL instruction,
 *        pops its arguments off the VM stack, performs the operation, and
 *        pushes the result. This single function is the implementation of
 *        essentially the entire R7RS-plus-extensions builtin surface — math,
 *        predicates, pairs/lists, strings, vectors, bytevectors, I/O, ports,
 *        hash tables, records, continuations/dynamic-wind, exceptions,
 *        parameters, promises, tensors/AD, complex/rational/bignum numerics,
 *        processes, sockets, regex, JSON, and every helper documented above
 *        in this file — organized as one giant `switch (fid)` over numbered
 *        ranges (see the banner comments before each range for their
 *        purpose). fids >= ESHKOL_VM_HOST_NATIVE_BASE are instead routed to
 *        embedder-registered host-native functions (see
 *        eshkol_vm_register_host_native()). Desktop-only fids are rejected
 *        under ESHKOL_VM_NATIVE_POLICY_HOST_ONLY. Also drains any due
 *        timers on every call via vm_timers_poll_due(). Errors are reported
 *        via `vm->error = 1` rather than by return value.
 */
/**
 * @brief Round @p x to the nearest integer using round-half-to-even (banker's
 *        rounding), as required by R7RS `round`. The C library `round()`
 *        rounds halves away from zero (2.5 → 3), which silently disagreed with
 *        the native/reference path (2.5 → 2, 3.5 → 4).
 */
static double vm_round_half_even(double x) {
    double f = floor(x);
    double diff = x - f;
    double r;
    if (diff < 0.5) r = f;
    else if (diff > 0.5) r = f + 1.0;
    else r = (fmod(f, 2.0) == 0.0) ? f : f + 1.0; /* exactly halfway: round to even */
    /* Preserve the sign of zero so (round -0.5) yields -0.0, matching the
     * reference path, rather than +0.0. */
    if (r == 0.0) return copysign(0.0, x);
    return r;
}

static VmParameter* vm_parameter_from_value(VM* vm, Value value) {
    if (!vm || !is_heap_type(vm, value, HEAP_PARAMETER)) return NULL;
    return (VmParameter*)vm->heap.objects[value.as.ptr]->opaque.ptr;
}

static Value vm_parameter_converter(VmParameter* parameter) {
    Value converter = NIL_VAL;
    vm_param_converter_ref(parameter, &converter);
    return converter;
}

static Value vm_parameter_apply_converter(VM* vm, VmParameter* parameter,
                                          Value value) {
    Value converter = vm_parameter_converter(parameter);
    if (converter.type == VAL_CLOSURE) {
        return vm_call_closure_from_native(vm, converter, &value, 1);
    }
    return value;
}

static void vm_unwind_parameter_bindings(VM* vm, int target_depth) {
    if (!vm) return;
    if (target_depth < 0) target_depth = 0;
    while (vm->n_parameter_bindings > target_depth) {
        Value parameter_value = vm->parameter_bindings[--vm->n_parameter_bindings];
        VmParameter* parameter = vm_parameter_from_value(vm, parameter_value);
        if (parameter) vm_param_pop(parameter);
    }
}

static int vm_record_parameter_binding(VM* vm, Value parameter_value) {
    if (!vm) return 0;
    if (vm->n_parameter_bindings >=
        (int)(sizeof(vm->parameter_bindings) / sizeof(vm->parameter_bindings[0]))) {
        fprintf(stderr, "ERROR: parameterize binding stack overflow\n");
        vm->error = 1;
        return 0;
    }
    vm->parameter_bindings[vm->n_parameter_bindings++] = parameter_value;
    return 1;
}

static void vm_pop_recorded_parameter_binding(VM* vm, Value parameter_value) {
    if (!vm || vm->n_parameter_bindings <= 0) return;
    int top = vm->n_parameter_bindings - 1;
    if (vm->parameter_bindings[top].type == parameter_value.type &&
        vm->parameter_bindings[top].as.ptr == parameter_value.as.ptr) {
        vm->n_parameter_bindings = top;
    }
}

/* Parameters are entered in the VM's dynamic-wind stack as cleanup entries.
 * That makes an outer dynamic-wind's after thunk observe the restored
 * parameter value on exceptions and continuation escapes, just as the
 * compiled native dynamic-wind lowering does. */
static void vm_pop_parameter_binding(VM* vm, Value parameter_value) {
    VmParameter* parameter = vm_parameter_from_value(vm, parameter_value);
    if (parameter) vm_param_pop(parameter);
    vm_pop_recorded_parameter_binding(vm, parameter_value);
}

static void vm_run_wind_after(VM* vm, Value after) {
    if (after.type == VAL_CLOSURE) {
        vm_call_closure_from_native(vm, after, NULL, 0);
    } else if (after.type == VAL_PARAMETER_OBJ) {
        vm_pop_parameter_binding(vm, after);
    }
}

/* Procedure-call semantics for VAL_PARAMETER_OBJ.  The bytecode interpreter
 * calls this from OP_CALL/OP_TAIL_CALL; a zero-arity call reads the dynamic
 * stack and a one-or-more-arity call updates its current slot with the first
 * converted argument, matching the hosted native path's legacy setter API. */
static int vm_host_current_port_arity(VM *vm, Value parameter, int argc);

static Value vm_parameter_invoke(VM* vm, Value parameter_value,
                                 const Value* args, int argc) {
    if (!vm_host_current_port_arity(vm, parameter_value, argc)) return NIL_VAL;
    VmParameter* parameter = vm_parameter_from_value(vm, parameter_value);
    if (!parameter) {
        if (vm) vm->error = 1;
        return NIL_VAL;
    }
    if (argc == 0) {
        Value result;
        vm_param_ref(parameter, &result);
        return result;
    }
    Value converted = vm_parameter_apply_converter(vm, parameter, args[0]);
    vm_param_set(parameter, &converted);
    return converted;
}

/**
 * @brief VM identity equality shared by `eq?`, `eqv?`, and `memq`.
 *
 * Symbols have a dedicated VAL_SYMBOL tag but share the immutable VmString
 * payload representation.  Quoted occurrences are materialised independently,
 * so compare symbol spellings to provide the R7RS canonical-symbol guarantee.
 * `eq?` on distinct mutable strings is unspecified; retaining deterministic
 * content equality for VAL_STRING preserves the VM's established behavior.
 */
/* Exact numeric comparator, defined below with the bignum helpers; needed here
 * so a heap-boxed number compares by value rather than by box identity (SW-31). */
static int vm_bignum_compare_vals(VM* vm, Value a, Value b);

/**
 * @brief `type-name`: classify a VM value as one of the shared runtime type
 *        names (lib/core/value_type_names.h), so the VM and the native
 *        runtime call every value by the same name.
 */
static eshkol_type_name_id_t vm_value_type_name_id(VM* vm, Value v) {
    switch ((int)v.type) {
        case VAL_NIL:          return ESHKOL_TYPE_NAME_NULL_LIST;
        case VAL_VOID:         return ESHKOL_TYPE_NAME_UNSPECIFIED;
        case VAL_INT:
        case VAL_BIGNUM:       return ESHKOL_TYPE_NAME_INTEGER;
        case VAL_RATIONAL:     return ESHKOL_TYPE_NAME_RATIONAL;
        case VAL_FLOAT:        return ESHKOL_TYPE_NAME_REAL;
        case VAL_COMPLEX:      return ESHKOL_TYPE_NAME_COMPLEX;
        case VAL_I128:         return ESHKOL_TYPE_NAME_I128;
        case VAL_DUAL:
        case VAL_HYPER_DUAL:   return ESHKOL_TYPE_NAME_DUAL_NUMBER;
        case VAL_BOOL:         return ESHKOL_TYPE_NAME_BOOLEAN;
        case VAL_CHAR:         return ESHKOL_TYPE_NAME_CHAR;
        case VAL_SYMBOL:       return ESHKOL_TYPE_NAME_SYMBOL;
        case VAL_STRING:       return ESHKOL_TYPE_NAME_STRING;
        case VAL_VECTOR:       return ESHKOL_TYPE_NAME_VECTOR;
        case VAL_TENSOR:       return ESHKOL_TYPE_NAME_TENSOR;
        case VAL_BYTEVECTOR:   return ESHKOL_TYPE_NAME_BYTEVECTOR;
        case VAL_HASH:         return ESHKOL_TYPE_NAME_HASH_TABLE;
        case VAL_MULTI_VALUE:  return ESHKOL_TYPE_NAME_VALUES;
        case VAL_ERROR_OBJ:    return ESHKOL_TYPE_NAME_EXCEPTION;
        case VAL_PORT:         return ESHKOL_TYPE_NAME_PORT;
        case VAL_EOF:          return ESHKOL_TYPE_NAME_EOF_OBJECT;
        case VAL_PARAMETER_OBJ: return ESHKOL_TYPE_NAME_PARAMETER;
        case VAL_CLOSURE:      return ESHKOL_TYPE_NAME_PROCEDURE;
        case VAL_CONTINUATION: return ESHKOL_TYPE_NAME_CONTINUATION;
        case VAL_AD_TAPE:      return ESHKOL_TYPE_NAME_AD_TAPE;
        case VAL_KB:           return ESHKOL_TYPE_NAME_KNOWLEDGE_BASE;
        case VAL_FACTOR_GRAPH: return ESHKOL_TYPE_NAME_FACTOR_GRAPH;
        case VAL_WORKSPACE:    return ESHKOL_TYPE_NAME_WORKSPACE;
        case VAL_SUBST:        return ESHKOL_TYPE_NAME_SUBSTITUTION;
        case VAL_MANIFOLD:     return ESHKOL_TYPE_NAME_MANIFOLD;
        case VAL_FUTURE:       return ESHKOL_TYPE_NAME_FUTURE;
        case VAL_RIEMANNIAN_ADAM_STATE: return ESHKOL_TYPE_NAME_HEAP_OBJECT;
        case VAL_PAIR: {
            /* VAL_PAIR also carries the logic heap objects; the heap
             * object's own type says which. */
            if (!is_valid_heap_ptr(vm, v.as.ptr)) return ESHKOL_TYPE_NAME_UNKNOWN;
            switch ((int)vm->heap.objects[v.as.ptr]->type) {
                case HEAP_CONS:      return ESHKOL_TYPE_NAME_PAIR;
                case HEAP_FACT:      return ESHKOL_TYPE_NAME_FACT;
                case HEAP_LOGIC_VAR: return ESHKOL_TYPE_NAME_LOGIC_VAR;
                case HEAP_PROMISE:   return ESHKOL_TYPE_NAME_PROMISE;
                default:             return ESHKOL_TYPE_NAME_HEAP_OBJECT;
            }
        }
        default:               return ESHKOL_TYPE_NAME_UNKNOWN;
    }
}

/* eqv? on two inexact reals (R7RS 6.1): equal representations, so 0.0 and
 * -0.0 are distinct and a NaN equals itself -- the same bit comparison the
 * native eqv? emits. Shared by eq?/eqv? and equal? on flonums. */
static int vm_same_double_bits(double x, double y) {
    uint64_t bx, by;
    memcpy(&bx, &x, sizeof bx);
    memcpy(&by, &y, sizeof by);
    return bx == by;
}

static int vm_identity_equal(VM* vm, Value a, Value b) {
    if (a.type != b.type) return 0;
    switch ((int)a.type) {
        case VAL_NIL:   return 1;
        case VAL_BOOL:  return a.as.b == b.as.b;
        case VAL_INT:   return a.as.i == b.as.i;
        case VAL_CHAR:  return a.as.i == b.as.i;
        case VAL_FLOAT: return vm_same_double_bits(a.as.f, b.as.f);
        case VAL_STRING: {
            VmString* as = vm_value_as_string(vm, a);
            VmString* bs = vm_value_as_string(vm, b);
            return as && bs && as->byte_len == bs->byte_len &&
                   memcmp(as->data, bs->data, (size_t)as->byte_len) == 0;
        }
        case VAL_SYMBOL: {
            VmString* as = vm_value_as_string(vm, a);
            VmString* bs = vm_value_as_string(vm, b);
            return as && bs && as->byte_len == bs->byte_len &&
                   memcmp(as->data, bs->data, (size_t)as->byte_len) == 0;
        }
        /* SW-31: a HEAP-BOXED NUMBER must compare by VALUE, not by box identity.
         * `eqv?` shares this helper with `eq?` (both are native id 133), so the
         * default heap-pointer branch below made (eqv? 1/3 1/3) and
         * (eqv? (expt 2 100) (expt 2 100)) answer #f — two separately allocated
         * boxes are never the same pointer. R7RS 6.1 requires eqv? to be value
         * equality on numbers of the SAME exactness; the tags are equal here
         * (checked above), so exactness already matches and the comparison is
         * purely on value. Answering #t for `eq?` on equal bignums is a legal
         * choice — R7RS leaves eq? on numbers unspecified. */
        case VAL_RATIONAL:
        case VAL_BIGNUM:
            return vm_bignum_compare_vals(vm, a, b) == 0;
        case VAL_I128:
            return memcmp(vm->heap.objects[a.as.ptr]->opaque.ptr,
                          vm->heap.objects[b.as.ptr]->opaque.ptr, sizeof(eshkol_i128_abi)) == 0;
        case VAL_COMPLEX: {
            VmComplex* az = (VmComplex*)vm->heap.objects[a.as.ptr]->opaque.ptr;
            VmComplex* bz = (VmComplex*)vm->heap.objects[b.as.ptr]->opaque.ptr;
            return az && bz && vm_same_double_bits(az->real, bz->real) &&
                   vm_same_double_bits(az->imag, bz->imag);
        }
        default: return a.as.ptr == b.as.ptr;
    }
}

/**
 * @brief Deep structural equality (`equal?` per R7RS): recurses through pairs
 *        and vectors, compares strings by content and numbers by value.
 *        Numbers keep exactness distinctions (an exact int is not `equal?` to
 *        an inexact float), matching the native/reference path. The prior
 *        implementation compared pairs and vectors by heap identity, so
 *        freshly-built equal structures reported `#f`.
 */
/* ───────────────────────────────────────────────────────────────────────────
 * equal? carries its own stack
 *
 * A pair's spine was already iterated here; a datum nests in the CAR, and a
 * datum nests as deeply as the reader could read it, so the car descent and
 * the vector-element descent are carried on an explicit pending set too.  A
 * million-level quoted datum therefore compares on a constant number of
 * native frames.  The set starts inline and grows on the heap; if it cannot
 * grow, the comparison says so rather than answering from a partial walk.
 * ─────────────────────────────────────────────────────────────────────────── */

typedef struct { Value a; Value b; } VmEqualPair;

typedef struct {
    VmEqualPair  inline_slots[32];
    VmEqualPair* slots;
    size_t       n;
    size_t       cap;
    int          heap;
    int          failed;
} VmEqualWork;

static void vm_equal_work_init(VmEqualWork* w) {
    w->slots = w->inline_slots;
    w->n = 0;
    w->cap = sizeof(w->inline_slots) / sizeof(w->inline_slots[0]);
    w->heap = 0;
    w->failed = 0;
}

static void vm_equal_work_free(VmEqualWork* w) {
    if (w->heap) free(w->slots);
    w->slots = w->inline_slots;
    w->heap = 0;
}

static int vm_equal_work_push(VmEqualWork* w, Value a, Value b) {
    if (w->n == w->cap) {
        const size_t next = w->cap * 2;
        VmEqualPair* grown;
        if (w->heap) {
            grown = (VmEqualPair*)realloc(w->slots, next * sizeof(VmEqualPair));
        } else {
            grown = (VmEqualPair*)malloc(next * sizeof(VmEqualPair));
            if (grown) memcpy(grown, w->slots, w->n * sizeof(VmEqualPair));
        }
        if (!grown) { w->failed = 1; return 0; }
        w->slots = grown;
        w->cap = next;
        w->heap = 1;
    }
    w->slots[w->n].a = a;
    w->slots[w->n].b = b;
    w->n++;
    return 1;
}

/* One step: answers for this pair outright, or queues the sub-pairs that
 * decide it.  A 0 return always means "not equal?". */
static int vm_deep_equal_step(VM* vm, Value a, Value b, VmEqualWork* work) {
    if (a.type != b.type) {
        /* Native #(...) literals use the tensor representation while
         * (vector ...) uses tagged vector slots. Preserve R7RS equal?
         * semantics across that internal boundary. */
        if ((a.type == VAL_VECTOR && b.type == VAL_TENSOR) ||
            (a.type == VAL_TENSOR && b.type == VAL_VECTOR)) {
            Value vv = a.type == VAL_VECTOR ? a : b;
            Value tv = a.type == VAL_TENSOR ? a : b;
            HeapObject* vo = vm->heap.objects[vv.as.ptr];
            HeapObject* to = vm->heap.objects[tv.as.ptr];
            VmVector* vector = (vo && vo->opaque.ptr) ? (VmVector*)vo->opaque.ptr : NULL;
            VmTensor* tensor = (to && to->opaque.ptr) ? (VmTensor*)to->opaque.ptr : NULL;
            if (!vector || !tensor || tensor->n_dims != 1 || vector->len != tensor->total)
                return 0;
            for (int i = 0; i < vector->len; ++i) {
                Value item = vector->items[i];
                double numeric;
                if (item.type == VAL_INT) numeric = (double)item.as.i;
                else if (item.type == VAL_FLOAT) numeric = item.as.f;
                else return 0;
                if (numeric != tensor->data[i]) return 0;
            }
            return 1;
        }
        return 0;
    }
    switch ((int)a.type) {
        case VAL_NIL:   return 1;
        case VAL_BOOL:  return a.as.b == b.as.b;
        case VAL_INT:   return a.as.i == b.as.i;
        case VAL_CHAR:  return a.as.i == b.as.i;
        case VAL_FLOAT: return vm_same_double_bits(a.as.f, b.as.f);
        case VAL_STRING: {
            VmString* as = vm_value_as_string(vm, a);
            VmString* bs = vm_value_as_string(vm, b);
            return as && bs && as->byte_len == bs->byte_len &&
                   memcmp(as->data, bs->data, (size_t)as->byte_len) == 0;
        }
        case VAL_SYMBOL: {
            VmString* as = vm_value_as_string(vm, a);
            VmString* bs = vm_value_as_string(vm, b);
            return as && bs && as->byte_len == bs->byte_len &&
                   memcmp(as->data, bs->data, (size_t)as->byte_len) == 0;
        }
        case VAL_PAIR: {
            /* Iterate the spine to avoid deep C recursion on long lists;
             * recurse only into each car. */
            while (a.type == VAL_PAIR && b.type == VAL_PAIR) {
                HeapObject* ao = vm->heap.objects[a.as.ptr];
                HeapObject* bo = vm->heap.objects[b.as.ptr];
                if (!ao || !bo) return 0;
                if (!vm_equal_work_push(work, ao->cons.car, bo->cons.car)) return 0;
                a = ao->cons.cdr;
                b = bo->cons.cdr;
            }
            /* The tails (a proper list's NIL included) decide it too. */
            return vm_equal_work_push(work, a, b);
        }
        case VAL_VECTOR: {
            HeapObject* ao = vm->heap.objects[a.as.ptr];
            HeapObject* bo = vm->heap.objects[b.as.ptr];
            VmVector* av = (ao && ao->opaque.ptr) ? (VmVector*)ao->opaque.ptr : NULL;
            VmVector* bv = (bo && bo->opaque.ptr) ? (VmVector*)bo->opaque.ptr : NULL;
            if (!av || !bv) return av == bv;
            if (av->len != bv->len) return 0;
            int a_tensor_literal = ao->opaque.subtype == VM_SUBTYPE_TENSOR_LITERAL;
            int b_tensor_literal = bo->opaque.subtype == VM_SUBTYPE_TENSOR_LITERAL;
            if (a_tensor_literal || b_tensor_literal) {
                for (int i = 0; i < av->len; i++) {
                    Value ai = av->items[i], bi = bv->items[i];
                    double an, bn;
                    int a_numeric = ai.type == VAL_INT || ai.type == VAL_FLOAT;
                    int b_numeric = bi.type == VAL_INT || bi.type == VAL_FLOAT;
                    if (a_numeric && b_numeric) {
                        an = ai.type == VAL_INT ? (double)ai.as.i : ai.as.f;
                        bn = bi.type == VAL_INT ? (double)bi.as.i : bi.as.f;
                        if (an != bn) return 0; /* +/-0 equal; NaN unequal */
                    } else if (a_tensor_literal != b_tensor_literal) {
                        /* The native tensor/ordinary-vector bridge is 1-D
                         * and numeric; only two marked tensors descend. */
                        return 0;
                    } else if (!vm_equal_work_push(work, ai, bi)) {
                        return 0;
                    }
                }
                return 1;
            }
            for (int i = 0; i < av->len; i++)
                if (!vm_equal_work_push(work, av->items[i], bv->items[i])) return 0;
            return 1;
        }
        case VAL_BIGNUM: {
            HeapObject* ao = vm->heap.objects[a.as.ptr];
            HeapObject* bo = vm->heap.objects[b.as.ptr];
            VmBignum* ab = (ao && ao->opaque.ptr) ? (VmBignum*)ao->opaque.ptr : NULL;
            VmBignum* bb = (bo && bo->opaque.ptr) ? (VmBignum*)bo->opaque.ptr : NULL;
            return ab && bb && bignum_compare(ab, bb) == 0;
        }
        case VAL_RATIONAL: {
            HeapObject* ao = vm->heap.objects[a.as.ptr];
            HeapObject* bo = vm->heap.objects[b.as.ptr];
            VmRational* ar = (ao && ao->opaque.ptr) ? (VmRational*)ao->opaque.ptr : NULL;
            VmRational* br = (bo && bo->opaque.ptr) ? (VmRational*)bo->opaque.ptr : NULL;
            return ar && br && vm_rational_equal_exact(ar, br);
        }
        case VAL_I128: {
            eshkol_i128_abi* ap = (eshkol_i128_abi*)vm->heap.objects[a.as.ptr]->opaque.ptr;
            eshkol_i128_abi* bp = (eshkol_i128_abi*)vm->heap.objects[b.as.ptr]->opaque.ptr;
            return ap && bp && ap->lo == bp->lo && ap->hi == bp->hi;
        }
        case VAL_TENSOR: {
            /* Numeric vector literals compile to tensors in this VM, so
             * structural tensor equality is needed for equal? on such
             * "vectors" to match the native path. */
            HeapObject* ao = vm->heap.objects[a.as.ptr];
            HeapObject* bo = vm->heap.objects[b.as.ptr];
            VmTensor* at = (ao && ao->opaque.ptr) ? (VmTensor*)ao->opaque.ptr : NULL;
            VmTensor* bt = (bo && bo->opaque.ptr) ? (VmTensor*)bo->opaque.ptr : NULL;
            if (!at || !bt) return at == bt;
            if (at->n_dims != bt->n_dims || at->total != bt->total) return 0;
            for (int i = 0; i < at->n_dims; i++)
                if (at->shape[i] != bt->shape[i]) return 0;
            for (int64_t i = 0; i < at->total; i++)
                if (at->data[i] != bt->data[i]) return 0;
            return 1;
        }
        case VAL_COMPLEX:
            /* equal? on numbers is eqv? (R7RS 6.1): by component value. */
            return vm_identity_equal(vm, a, b);
        default:
            return a.as.ptr == b.as.ptr; /* eq? fallback for opaque types */
    }
}

/**
 * @brief Structural equality (R7RS equal?) on two VM values.
 *
 * Native stack use is constant in how deeply the values nest.  When the
 * pending set cannot grow, the VM reports it rather than answering from an
 * incomplete walk.
 */
static int vm_deep_equal(VM* vm, Value a, Value b) {
    VmEqualWork work;
    vm_equal_work_init(&work);
    int answer = vm_deep_equal_step(vm, a, b, &work);
    while (answer && work.n > 0) {
        const VmEqualPair pair = work.slots[--work.n];
        answer = vm_deep_equal_step(vm, pair.a, pair.b, &work);
    }
    if (work.failed) {
        fprintf(stderr, "ERROR: out of memory comparing two values structurally\n");
        vm->error = 1;
        answer = 0;
    }
    vm_equal_work_free(&work);
    return answer;
}

/* ═══════════════════════════════════════════════════════════════════════════
 * Scheme hash-table keys: hashed and compared by `equal?`
 *
 * A VM hash table stores pointers to boxed Values (vm_hash_box) and is made
 * with vm_hash_key_hash / vm_hash_key_equal (native 660). The hash is a
 * function of exactly what vm_deep_equal compares, so keys that are equal?
 * always hash alike: a string key is found by its characters, not by the
 * heap slot that holds it. Boxed numbers hash the components used in equality.
 * ═══════════════════════════════════════════════════════════════════════════ */
static uint64_t vm_hash_bignum(const VmBignum* b) {
    if (bignum_is_zero(b)) return eshkol_table_hash_pair(0, 0);
    return eshkol_table_hash_pair((uint64_t)b->sign,
        eshkol_table_hash(b->limbs, (size_t)b->n_limbs * sizeof(*b->limbs)));
}

static uint64_t vm_equal_hash(VM* vm, Value v, int depth, unsigned* remaining) {
    uint64_t h = (uint64_t)v.type;
    switch ((int)v.type) {
        case VAL_NIL:  return eshkol_table_hash_pair(h, 0);
        case VAL_BOOL: return eshkol_table_hash_pair(h, (uint64_t)(v.as.b != 0));
        case VAL_INT:
        case VAL_CHAR: return eshkol_table_hash_pair(h, (uint64_t)v.as.i);
        case VAL_FLOAT: {
            double f = v.as.f;
            uint64_t bits;
            memcpy(&bits, &f, sizeof(bits));
            return eshkol_table_hash_pair(h, bits);
        }
        case VAL_STRING:
        case VAL_SYMBOL: {
            VmString* str = vm_value_as_string(vm, v);
            if (!str) return h;
            return eshkol_table_hash_pair(h, eshkol_table_hash(str->data, (size_t)str->byte_len));
        }
        case VAL_PAIR: {
            /* Bound traversal of cyclic or shared structures. */
            while (v.type == VAL_PAIR && depth < 32 && *remaining) {
                --*remaining;
                HeapObject* o = vm->heap.objects[v.as.ptr];
                if (!o || o->type != HEAP_CONS) break;
                h = eshkol_table_hash_pair(h, vm_equal_hash(vm, o->cons.car, depth + 1, remaining));
                v = o->cons.cdr;
                if (v.type != VAL_PAIR)
                    return eshkol_table_hash_pair(h, vm_equal_hash(vm, v, depth + 1, remaining));
            }
            return eshkol_table_hash_pair(h, VAL_PAIR);
        }
        case VAL_VECTOR:
        case VAL_TENSOR: {
            // Numeric vector and tensor elements share the equality domain of doubles.
            HeapObject* o = vm->heap.objects[v.as.ptr];
            if (!o || !o->opaque.ptr) return eshkol_table_hash_pair(0x5e9, 0);
            VmVector* vec = v.type == VAL_VECTOR ? (VmVector*)o->opaque.ptr : NULL;
            VmTensor* tensor = vec ? NULL : (VmTensor*)o->opaque.ptr;
            int64_t length = vec ? vec->len : tensor->total;
            h = eshkol_table_hash_pair(0x5e9, (uint64_t)length);
            if (depth >= 32 || (tensor && !tensor->data)) return h;
            for (int64_t i = 0; i < length && *remaining; ++i) {
                --*remaining;
                double number;
                if (tensor) number = tensor->data[i];
                else {
                    Value item = vec->items[i];
                    if (item.type == VAL_FLOAT) number = item.as.f;
                    else if (item.type == VAL_INT) number = (double)item.as.i;
                    else {
                        h = eshkol_table_hash_pair(h, vm_equal_hash(vm, item, depth + 1, remaining));
                        continue;
                    }
                }
                if (number == 0.0) number = 0.0;
                h = eshkol_table_hash_pair(h, eshkol_table_hash(&number, sizeof(number)));
            }
            return h;
        }
        case VAL_BIGNUM:
            return vm_hash_bignum((VmBignum*)vm->heap.objects[v.as.ptr]->opaque.ptr);
        case VAL_RATIONAL: {
            VmRational* r = (VmRational*)vm->heap.objects[v.as.ptr]->opaque.ptr;
            return r->is_big
                ? eshkol_table_hash_pair(vm_hash_bignum(r->big_num), vm_hash_bignum(r->big_den))
                : eshkol_table_hash_pair((uint64_t)r->num, (uint64_t)r->denom);
        }
        case VAL_I128:
            return eshkol_table_hash(vm->heap.objects[v.as.ptr]->opaque.ptr, sizeof(eshkol_i128_abi));
        case VAL_COMPLEX: {
            VmComplex* z = (VmComplex*)vm->heap.objects[v.as.ptr]->opaque.ptr;
            const double components[] = {z->real, z->imag};
            return eshkol_table_hash(components, sizeof(components));
        }
        default:
            return eshkol_table_hash_pair(h, (uint64_t)(uint32_t)v.as.ptr);   /* identity */
    }
}

static uint64_t vm_hash_key_hash(void* ctx, const void* key) {
    unsigned remaining = 4096;
    return vm_equal_hash((VM*)ctx, *(const Value*)key, 0, &remaining);
}

static int vm_hash_key_equal(void* ctx, const void* a, const void* b) {
    return vm_deep_equal((VM*)ctx, *(const Value*)a, *(const Value*)b);
}

/** @brief Box a Value for storage in a VM hash table (keys and values). */
static Value* vm_hash_box(VM* vm, Value v) {
    Value* box = (Value*)vm_alloc(&vm->heap.regions, sizeof(Value));
    if (box) *box = v;
    return box;
}

/* ═══════════════════════════════════════════════════════════════════════════
 * Bignum-aware arithmetic helpers
 *
 * The base VM's arithmetic/comparison opcodes and native builtins coerced
 * operands through as_number(), which returns 0.0 for a VAL_BIGNUM. Any
 * expression whose exact result overflows int64 (e.g. (+ (expt 7 41) 13),
 * (modulo (expt 10 26) 3)) therefore silently produced a wrong small value on
 * the VM path while the native/JIT/AOT paths stayed correct. These helpers let
 * the ops promote to the arena bignum runtime (vm_bignum.c) whenever a bignum
 * operand appears or an int64 op overflows.
 * ═══════════════════════════════════════════════════════════════════════════ */

/** @brief True when either operand is a heap-boxed bignum. */
static inline int vm_either_bignum(Value a, Value b) {
    return a.type == VAL_BIGNUM || b.type == VAL_BIGNUM;
}

/* ═══════════════════════════════════════════════════════════════════════════
 * R7RS numeric-tower TAG CLASSIFICATION (SW-31)
 *
 * Every numeric type predicate on the VM used to spell its own tag test inline,
 * and each spelled a DIFFERENT, shorter list than the tower actually has. The
 * result was a predicate family that denied whole numeric classes: (number? 1/3)
 * and (number? (expt 2 100)) were #f, (rational? 5) and (rational? 5.0) were #f,
 * (complex? 5) was #f, and (integer? 5.5) was #t because `integer?` was compiled
 * to the very same opcode as `number?`. Routing every predicate through these
 * four functions means a tag can only be forgotten in one place, and adding a
 * numeric tag later updates the whole family at once.
 *
 * Semantics follow R7RS 6.2.1's tower (number > complex > real > rational >
 * integer) and are pinned against the native engine, which was already correct:
 *   number?/complex?  every numeric tag
 *   real?             every numeric tag except COMPLEX
 *   rational?         every real that is FINITE (so 5.5 is rational, +inf.0 is not)
 *   integer?          every real with no fractional part (so 5.0 is an integer,
 *                     5.5 and 1/3 are not; a normalized rational never is)
 * ═══════════════════════════════════════════════════════════════════════════ */

/** @brief `number?` / `complex?` — every tag in the numeric tower. */
static inline int vm_tag_is_number(Value v) {
    return v.type == VAL_INT || v.type == VAL_FLOAT || v.type == VAL_RATIONAL ||
           v.type == VAL_BIGNUM || v.type == VAL_COMPLEX || v.type == VAL_I128;
}

/** @brief `real?` — the tower minus COMPLEX. */
static inline int vm_tag_is_real(Value v) {
    return v.type == VAL_INT || v.type == VAL_FLOAT || v.type == VAL_RATIONAL ||
           v.type == VAL_BIGNUM || v.type == VAL_I128;
}

/** @brief `rational?` — a real with a finite value (NaN and the infinities are
 *         real but not rational). */
static inline int vm_num_is_rational(Value v) {
    if (v.type == VAL_FLOAT) return isfinite(v.as.f);
    return vm_tag_is_real(v);
}

/** @brief `integer?` — a real whose value has no fractional part. An exact
 *         rational is always normalized, so a live VAL_RATIONAL never has
 *         denominator 1 and is never an integer. */
static int vm_num_is_integer(VM* vm, Value v) {
    if (v.type == VAL_INT || v.type == VAL_BIGNUM || v.type == VAL_I128) return 1;
    if (v.type == VAL_FLOAT) return isfinite(v.as.f) && v.as.f == floor(v.as.f);
    if (v.type == VAL_RATIONAL && vm) {
        VmRational* r = (VmRational*)vm->heap.objects[v.as.ptr]->opaque.ptr;
        if (!r) return 0;
        return r->is_big ? vm_bn_is_i64(r->big_den, 1) : (r->denom == 1);
    }
    return 0;
}

/** @brief `odd?` — parity of an integer-valued operand, exact for bignums.
 *         A bignum's parity is the low bit of its least significant limb; the
 *         old code truncated as_number()'s 0.0 and answered "even" for every
 *         bignum. */
static int vm_num_parity_is_odd(VM* vm, Value v) {
    if (v.type == VAL_INT || v.type == VAL_CHAR) return (v.as.i & 1) != 0;
    if (v.type == VAL_BIGNUM && vm) {
        VmBignum* b = (VmBignum*)vm->heap.objects[v.as.ptr]->opaque.ptr;
        if (!b || b->n_limbs == 0) return 0;   /* zero is even */
        return (b->limbs[0] & 1u) != 0;
    }
    double d = as_number_vm(vm, v);
    return fmod(d, 2.0) != 0.0;
}

/** @brief True when @p v is an exact number (used by the sign predicates so a
 *         heap-boxed exact value is compared exactly instead of through a
 *         double that reads it as 0.0). */
static inline int vm_tag_is_exact_number(Value v) {
    return v.type == VAL_INT || v.type == VAL_RATIONAL ||
           v.type == VAL_BIGNUM || v.type == VAL_I128;
}

/** @brief True when either operand is an EXACT value too wide for the plain
 *         int64/double compare paths — a bignum or a rational.
 *
 *  SW-18: the comparison opcodes guarded their exact path with
 *  vm_either_bignum() alone, so a pair of RATIONALs (or a rational against a
 *  fixnum) fell through to as_number_vm() and was compared as doubles.  Two
 *  distinct exact values that round to the same flonum then compared EQUAL:
 *  `(< (/ (expt 2 100) 3) (/ (+ (expt 2 100) 1) 3))` answered #f where native
 *  answers #t.  Comparison must be exact whenever both operands are exact;
 *  vm_bignum_compare_vals() routes a FLOAT operand back to doubles itself, so
 *  inexact contagion is preserved. */
static inline int vm_either_exact_wide(Value a, Value b) {
    return a.type == VAL_BIGNUM || b.type == VAL_BIGNUM ||
           a.type == VAL_RATIONAL || b.type == VAL_RATIONAL;
}

/** @brief True when either operand is a forward-mode differentiation
 *         carrier (VAL_DUAL or its second-order twin VAL_HYPER_DUAL).
 *
 * SW-158: every comparison dispatch (the vm_exec_lt/gt/le/ge/eq() opcode
 * bodies in vm_ops.c, and the first-class-closure copies at cases 146-150
 * below) must test this BEFORE vm_either_exact_wide(), mirroring the native
 * `<`/`>`/`<=`/`>=`/`=` fix (ArithmeticCodegen::compare, ESH-0410 pattern)
 * and the min/max dual arm already handled above at cases 33/34. Without
 * it, a comparison against an exact rational/bignum let
 * vm_either_exact_wide() steal the dispatch, and vm_bignum_compare_vals()
 * -- via vm_coerce_rational()/vm_coerce_bignum(), neither of which knows
 * about VAL_DUAL/VAL_HYPER_DUAL -- read the carrier's tag/heap index as if
 * it were an exact operand instead of extracting its primal. Every
 * conditional branching on a differentiand's comparison then silently took
 * the wrong side and `derivative`/`derivative-n`/`taylor` answered 0. */
static inline int vm_either_ad_carrier(Value a, Value b) {
    return a.type == VAL_DUAL || b.type == VAL_DUAL ||
           a.type == VAL_HYPER_DUAL || b.type == VAL_HYPER_DUAL;
}

/** @brief Coerce an integer-ish Value to a VmBignum*. VAL_BIGNUM returns its
 *         heap payload directly; VAL_INT/VAL_CHAR (and anything else, best
 *         effort) is materialised as a fresh bignum. NULL only on alloc
 *         failure. */
static VmBignum* vm_coerce_bignum(VM* vm, Value v) {
    if (v.type == VAL_BIGNUM)
        return (VmBignum*)vm->heap.objects[v.as.ptr]->opaque.ptr;
    int64_t iv = (v.type == VAL_INT || v.type == VAL_CHAR)
        ? v.as.i : (int64_t)as_number(v);
    return bignum_from_int64(&vm->heap.regions, iv);
}

/** @brief Push a bignum result, demoting it back to a fixnum (VAL_INT) when it
 *         fits in int64 so downstream ops and eqv?/= keep matching the native
 *         fixnum path. Sets vm->error if @p b is NULL. */
static void vm_push_bignum_norm(VM* vm, VmBignum* b) {
    if (!b) { vm->error = 1; return; }
    int ov = 0;
    int64_t iv = bignum_to_int64(b, &ov);
    if (!ov) vm_push(vm, INT_VAL(iv));
    else VM_PUSH_HEAP_OPAQUE(vm, HEAP_BIGNUM, VAL_BIGNUM, b);
}

/** @brief Push an exact rational result in its canonical tagged form: an
 *         integer (fixnum or bignum) when the reduced denominator is 1,
 *         otherwise a VAL_RATIONAL heap box.  Sets vm->error if @p r is NULL.
 *
 *  SW-18: every exact rational result funnels through here so that "denominator
 *  reduced to 1" collapses to an integer on the bignum path exactly as it
 *  already did on the int64 path — otherwise `(/ (expt 2 100) 4)` would answer
 *  a rational-with-denominator-1 instead of the integer native prints. */
static void vm_push_rational_norm(VM* vm, VmRational* r) {
    if (!r) { vm->error = 1; return; }
    if (r->is_big) {
        if (vm_bn_is_i64(r->big_den, 1)) { vm_push_bignum_norm(vm, r->big_num); return; }
        int32_t ptr = heap_alloc(&vm->heap);
        if (ptr < 0) { vm->error = 1; return; }
        vm->heap.objects[ptr]->type = HEAP_RATIONAL;
        vm->heap.objects[ptr]->opaque.ptr = r;
        vm_push(vm, (Value){.type = VAL_RATIONAL, .as.ptr = ptr});
        return;
    }
    if (r->denom == 1) { vm_push(vm, INT_VAL(r->num)); return; }
    int32_t ptr = heap_alloc(&vm->heap);
    if (ptr < 0) { vm->error = 1; return; }
    vm->heap.objects[ptr]->type = HEAP_RATIONAL;
    vm->heap.objects[ptr]->opaque.ptr = r;
    vm_push(vm, (Value){.type = VAL_RATIONAL, .as.ptr = ptr});
}

/** @brief Materialize any exact operand as a VmRational for the exact rational
 *         layer: a VAL_RATIONAL yields its payload, a fixnum/char yields n/1,
 *         and a VAL_BIGNUM yields the bignum over 1.  @p scratch is written for
 *         the non-rational cases and returned. */
static const VmRational* vm_coerce_rational(VM* vm, Value v, VmRational* scratch) {
    if (v.type == VAL_RATIONAL)
        return (const VmRational*)vm->heap.objects[v.as.ptr]->opaque.ptr;
    scratch->num = 0; scratch->denom = 1;
    scratch->is_big = 0; scratch->big_num = NULL; scratch->big_den = NULL;
    if (v.type == VAL_BIGNUM) {
        scratch->is_big = 1;
        scratch->big_num = (VmBignum*)vm->heap.objects[v.as.ptr]->opaque.ptr;
        scratch->big_den = bignum_from_int64(&vm->heap.regions, 1);
        if (!scratch->big_den) return NULL;
        return scratch;
    }
    scratch->num = (v.type == VAL_INT || v.type == VAL_CHAR)
                 ? v.as.i : (int64_t)as_number(v);
    return scratch;
}

static const VmRational* vm_taylor_exact_primal(VM* vm, Value v,
                                                VmDual* dual,
                                                VmRational* scratch) {
    if (dual && vm_dual_taylor_is_exact(dual))
        return vm_dual_taylor_exact_coeff(dual, 0);
    if (dual && vm_dual_is_level(dual))
        return vm_dual_exact_value(dual) ? vm_dual_exact_value(dual)
             : vm_rational_from_double_exact(&vm->heap.regions, dual->primal);
    if (dual && vm_dual_is_taylor(dual))
        return vm_rational_from_double_exact(&vm->heap.regions,
                                             vm_dual_taylor_coeff(dual, 0));
    if (v.type == VAL_FLOAT)
        return vm_rational_from_double_exact(&vm->heap.regions, v.as.f);
    if (v.type != VAL_INT && v.type != VAL_CHAR &&
        v.type != VAL_RATIONAL && v.type != VAL_BIGNUM)
        return NULL;
    return vm_coerce_rational(vm, v, scratch);
}

/** @brief MS-05 / SW-167: exact `sqrt` over the VM's exact tower.
 *
 *  R7RS 6.2.6: the square root of an exact number whose root is exact must
 *  itself be exact ((sqrt 16) => 4, not 4.0; (sqrt 1/4) => 1/2). Mirrors
 *  native eshkol_exact_sqrt_tagged (lib/core/rational.cpp): takes the n=2
 *  integer root of `a`'s numerator and denominator independently
 *  (bignum_iroot), and only reports success when BOTH verify exactly.
 *
 *  Precondition: `a` is non-negative (the caller has already routed a
 *  negative exact operand to vm_math_promote_negative's complex-promotion
 *  path instead, so this function never has to consider sign).
 *
 *  @return 1 and pushes the exact result on success; 0 (nothing pushed,
 *          nothing popped) when the exact root does not exist, so the
 *          caller falls back to its own inexact sqrt(). */
static int vm_exact_sqrt(VM* vm, Value a) {
    VmRegionStack* rs = &vm->heap.regions;
    VmRational scratch;
    const VmRational* r = vm_coerce_rational(vm, a, &scratch);
    if (!r) return 0;
    VmBignum* num_bn = vm_rat_num_bn(rs, r);
    VmBignum* den_bn = vm_rat_den_bn(rs, r);
    if (!num_bn || !den_bn) return 0;

    int num_exact = 0, den_exact = 0;
    VmBignum* num_root = bignum_iroot(rs, num_bn, 2, &num_exact);
    VmBignum* den_root = bignum_iroot(rs, den_bn, 2, &den_exact);
    if (num_exact && den_exact && num_root && den_root) {
        vm_push_rational_norm(vm, vm_rational_alloc_bn(rs, num_root, den_root));
        return 1;
    }
    return 0;
}

/** @brief MS-05 / SW-167: `(expt base exponent)` for a fractional exact
 *  rational exponent over the VM's exact tower (an integer exponent is
 *  already exact via the bignum_pow_tagged-equivalent branches inlined at
 *  native call id 32's dispatch above this helper's call site).
 *
 *  Mirrors native eshkol_exact_rational_pow_tagged: for a NON-NEGATIVE
 *  `base` (VAL_INT / VAL_BIGNUM / VAL_RATIONAL), takes the exponent's
 *  denominator-th root of base's numerator and denominator independently,
 *  then raises each root to the exponent's numerator (sign inverts
 *  num/den). A negative base returns 0 unconditionally: R7RS does not
 *  promise an exact (or even real) result there, and expt has never
 *  promoted to complex the way sqrt/log do (there is no exact-complex
 *  tower to land an exact fractional power of a negative base in).
 *
 *  @return 1 and pushes the exact result on success; 0 (nothing pushed,
 *          nothing popped) otherwise, so the caller falls back to its own
 *          inexact pow(). */
static int vm_exact_rational_pow(VM* vm, Value base, Value exponent) {
    if (exponent.type != VAL_RATIONAL) return 0;
    if (as_number_vm(vm, base) < 0.0) return 0;

    VmRegionStack* rs = &vm->heap.regions;
    VmRational base_scratch;
    const VmRational* br = vm_coerce_rational(vm, base, &base_scratch);
    if (!br) return 0;
    const VmRational* er = (const VmRational*)vm->heap.objects[exponent.as.ptr]->opaque.ptr;

    VmBignum* p_bn = vm_rat_num_bn(rs, er);
    VmBignum* q_bn = vm_rat_den_bn(rs, er);
    if (!p_bn || !q_bn) return 0;

    int ov_q = 0;
    int64_t q_i64 = bignum_to_int64(q_bn, &ov_q);
    if (ov_q || q_i64 <= 0) return 0;

    int p_negative = bignum_sign(p_bn) < 0;
    VmBignum* p_abs = p_negative ? bignum_neg(rs, p_bn) : p_bn;
    int ov_p = 0;
    int64_t p_i64 = p_abs ? bignum_to_int64(p_abs, &ov_p) : 0;
    if (!p_abs || ov_p || p_i64 < 0) return 0;

    VmBignum* num_bn = vm_rat_num_bn(rs, br);
    VmBignum* den_bn = vm_rat_den_bn(rs, br);
    if (!num_bn || !den_bn) return 0;
    if (p_negative && bignum_is_zero(num_bn)) return 0;  /* 0^negative: undefined */

    int num_exact = 0, den_exact = 0;
    VmBignum* num_root = bignum_iroot(rs, num_bn, (uint64_t)q_i64, &num_exact);
    VmBignum* den_root = bignum_iroot(rs, den_bn, (uint64_t)q_i64, &den_exact);
    if (!num_exact || !den_exact || !num_root || !den_root) return 0;

    VmBignum* num_final = bignum_pow(rs, num_root, (uint64_t)p_i64);
    VmBignum* den_final = bignum_pow(rs, den_root, (uint64_t)p_i64);
    if (!num_final || !den_final) return 0;

    if (p_negative) vm_push_rational_norm(vm, vm_rational_alloc_bn(rs, den_final, num_final));
    else            vm_push_rational_norm(vm, vm_rational_alloc_bn(rs, num_final, den_final));
    return 1;
}

/** @brief Compute (a op b) exactly in the bignum domain and push the
 *         normalized result. @p op is one of '+','-','*','q' (quotient),
 *         'r' (remainder), 'm' (R7RS modulo). A float operand on +,-,* falls
 *         back to inexact float (R7RS contagion). Division by zero sets
 *         vm->error. */
static void vm_bignum_arith(VM* vm, Value a, Value b, char op) {
    /* Bignum mixed with an inexact float → inexact float.  Division is
     * included: inexactness is contagious, so `(/ <bignum> 0.0)` is IEEE-754
     * division yielding ±inf.0 / +nan.0 rather than an error. */
    if ((op == '+' || op == '-' || op == '*' || op == '/') &&
        (a.type == VAL_FLOAT || b.type == VAL_FLOAT)) {
        double x = (a.type == VAL_BIGNUM)
            ? bignum_to_double((VmBignum*)vm->heap.objects[a.as.ptr]->opaque.ptr)
            : as_number(a);
        double y = (b.type == VAL_BIGNUM)
            ? bignum_to_double((VmBignum*)vm->heap.objects[b.as.ptr]->opaque.ptr)
            : as_number(b);
        double r = (op == '+') ? x + y : (op == '-') ? x - y
                 : (op == '*') ? x * y : x / y;
        vm_push(vm, FLOAT_VAL(r));
        return;
    }
    VmRegionStack* rs = &vm->heap.regions;
    VmBignum* ab = vm_coerce_bignum(vm, a);
    VmBignum* bb = vm_coerce_bignum(vm, b);
    if (!ab || !bb) { vm->error = 1; return; }
    if ((op == '/' || op == 'q' || op == 'r' || op == 'm') && bignum_is_zero(bb)) {
        vm_raise_error_msg(vm, op == 'q' ? VM_QUOTIENT_DIV_ZERO
                             : op == 'r' ? VM_REMAINDER_DIV_ZERO
                             : op == 'm' ? VM_MODULO_DIV_ZERO
                             : VM_EXACT_DIV_ZERO);
        return;
    }
    VmBignum* r = NULL;
    switch (op) {
    case '+': r = bignum_add(rs, ab, bb); break;
    case '-': r = bignum_sub(rs, ab, bb); break;
    case '*': r = bignum_mul(rs, ab, bb); break;
    case 'q': r = bignum_div(rs, ab, bb); break;
    case 'r': r = bignum_mod(rs, ab, bb); break;
    case '/': {
        /* Exact bignum `/`.  A zero divisor is a fatal exact division by zero
         * (native raises "bignum division by zero").  An even division yields
         * the exact quotient; a non-even one yields an EXACT RATIONAL.
         *
         * SW-18 / ESH-0105: this used to answer the correctly-rounded double
         * for the non-even case, because VmRational was int64/int64 and could
         * not hold a bignum numerator — `(/ (expt 2 100) 3)` printed
         * 4.2255020007607644e+29 where native prints
         * 1267650600228229401496703205376/3.  R7RS 6.2.2 requires an exact
         * operation on exact operands to stay exact, and the rational
         * substrate is bignum-capable now, so the exact result is built
         * instead of rounded. */
        VmBignum* rem = bignum_mod(rs, ab, bb);
        if (rem && bignum_is_zero(rem)) { r = bignum_div(rs, ab, bb); break; }
        vm_push_rational_norm(vm, vm_rational_alloc_bn(rs, ab, bb));
        return;
    }
    case 'm': {
        /* R7RS modulo: result carries the sign of the divisor. bignum_mod
         * returns the truncated remainder (sign of the dividend), so adjust
         * by adding the divisor when the signs disagree. */
        r = bignum_mod(rs, ab, bb);
        if (r && !bignum_is_zero(r) && bignum_sign(r) != bignum_sign(bb))
            r = bignum_add(rs, r, bb);
        break;
    }
    default:
        fprintf(stderr, "ERROR: unsupported bignum operation '%c'\n", op);
        vm->error = 1; return;
    }
    vm_push_bignum_norm(vm, r);
}

/** @brief Three-way compare of two integer-ish values through the bignum
 *         domain (-1/0/1). A float operand compares via double. */
static int vm_bignum_compare_vals(VM* vm, Value a, Value b) {
    /* A FLOAT operand cannot enter the integer bignum domain: vm_coerce_bignum()
     * would materialise it from (int64_t)as_number(), which truncates a flonum.
     * Inexactness is contagious, so comparing through doubles is correct there. */
    if (a.type == VAL_FLOAT || b.type == VAL_FLOAT) {
        double x = as_number_vm(vm, a);
        double y = as_number_vm(vm, b);
        return (x < y) ? -1 : (x > y) ? 1 : 0;
    }
    /* SW-18: a RATIONAL against a BIGNUM is EXACT vs EXACT.  Routing it through
     * doubles made `(< (/ (expt 2 100) 3) (/ (+ (expt 2 100) 1) 3))` answer
     * "equal" — both operands round to the same flonum.  Compare in the exact
     * rational domain instead, which subsumes the integer case. */
    if (a.type == VAL_RATIONAL || b.type == VAL_RATIONAL) {
        VmRational a_scratch, b_scratch;
        const VmRational* ar = vm_coerce_rational(vm, a, &a_scratch);
        const VmRational* br = vm_coerce_rational(vm, b, &b_scratch);
        if (!ar || !br) return 0;
        return vm_rational_compare_exact(&vm->heap.regions, ar, br);
    }
    VmBignum* ab = vm_coerce_bignum(vm, a);
    VmBignum* bb = vm_coerce_bignum(vm, b);
    if (!ab || !bb) return 0;
    return bignum_compare(ab, bb);
}

/* ── i128 (native fixed-width 128-bit integer) VM helpers ──────────────────
 *
 * i128 is a DISTINCT wrapping fixed-width type off the numeric tower. The VM
 * boxes the {lo,hi} payload as a HEAP_I128 opaque on its region heap and shares
 * the exact arithmetic core in <eshkol/core/i128.h> with the native runtime, so
 * both substrates compute bit-identical results. Error policy matches the base
 * VM's own integer arithmetic (fatal vm->error on div-by-zero / bad operand /
 * out-of-range shift), rather than the native path's catchable raise. */
static int32_t vm_box_i128(VM* vm, __int128 value) {
    eshkol_i128_abi* pl =
        (eshkol_i128_abi*)vm_alloc(&vm->heap.regions, sizeof(eshkol_i128_abi));
    if (!pl) { vm->error = 1; return -1; }
    *pl = eshkol_i128_to_abi(value);
    int32_t ptr = heap_alloc(&vm->heap);
    if (ptr < 0) { vm->error = 1; return -1; }
    vm->heap.objects[ptr]->type = HEAP_I128;
    vm->heap.objects[ptr]->opaque.ptr = pl;
    return ptr;
}

__int128 vm_unbox_i128(VM* vm, Value v) {
    return eshkol_i128_from_abi(
        *(eshkol_i128_abi*)vm->heap.objects[v.as.ptr]->opaque.ptr);
}

/* Coerce an operand to a native __int128. i128 unboxes; an exact fixnum widens
 * (the value, NOT a tower promotion). Anything else sets *ok = 0. */
static __int128 vm_coerce_i128(VM* vm, Value v, int* ok) {
    if (v.type == VAL_I128) { *ok = 1; return vm_unbox_i128(vm, v); }
    if (v.type == VAL_INT)  { *ok = 1; return (__int128)v.as.i; }
    *ok = 0;
    return 0;
}

/* Convert numeric division operands only after inexactness has been detected.
 * `as_number()` does not understand heap-backed bignums/rationals, and the
 * ordinary VM numeric coercion does not unbox i128. */
static double vm_division_number_to_double(VM* vm, Value v) {
    if (v.type == VAL_I128) return (double)vm_unbox_i128(vm, v);
    return as_number_vm(vm, v);
}

/* Box and push a computed __int128 result. */
void vm_push_i128(VM* vm, __int128 value) {
    int32_t ptr = vm_box_i128(vm, value);
    if (ptr < 0) return;   /* vm->error already set */
    vm_push(vm, (Value){.type = VAL_I128, .as.ptr = ptr});
}

/** Write one value to an arbitrary VM output port using either display or
 * R7RS external-representation syntax.  Keeping this port-aware serializer
 * beside native dispatch lets `(write value port)` work for file and string
 * ports instead of silently falling back to stdout. */
/* ───────────────────────────────────────────────────────────────────────────
 * Writing to a port carries its own stack
 *
 * Same shape as the console printer in vm_core.c: a list's spine was already
 * walked iteratively, and the CAR descent and the vector-element descent are
 * carried on an explicit work stack, so a datum nested as deeply as the
 * reader could read it is written in full on a constant number of native
 * frames.  A list or vector body carries its cursor rather than being
 * expanded up front, so a long sequence costs one item, not one per element.
 * ─────────────────────────────────────────────────────────────────────────── */

typedef enum { VW_VALUE, VW_LIST_REST, VW_VECTOR_REST, VW_TEXT } VmWriteWorkKind;

typedef struct {
    VmWriteWorkKind kind;
    Value           value;
    int             index;
    const char*     text;
} VmWriteWork;

typedef struct {
    VmWriteWork  inline_slots[64];
    VmWriteWork* slots;
    size_t       n;
    size_t       cap;
    int          heap;
    int          failed;
} VmWriteStack;

static void vw_init(VmWriteStack* st) {
    st->slots = st->inline_slots;
    st->n = 0;
    st->cap = sizeof(st->inline_slots) / sizeof(st->inline_slots[0]);
    st->heap = 0;
    st->failed = 0;
}

static void vw_free(VmWriteStack* st) {
    if (st->heap) free(st->slots);
    st->slots = st->inline_slots;
    st->heap = 0;
}

static void vw_push(VmWriteStack* st, VmWriteWorkKind kind, Value v,
                    int index, const char* text) {
    if (st->failed) return;
    if (st->n == st->cap) {
        const size_t next = st->cap * 2;
        VmWriteWork* grown;
        if (st->heap) {
            grown = (VmWriteWork*)realloc(st->slots, next * sizeof(VmWriteWork));
        } else {
            grown = (VmWriteWork*)malloc(next * sizeof(VmWriteWork));
            if (grown) memcpy(grown, st->slots, st->n * sizeof(VmWriteWork));
        }
        if (!grown) { st->failed = 1; return; }
        st->slots = grown;
        st->cap = next;
        st->heap = 1;
    }
    st->slots[st->n].kind = kind;
    st->slots[st->n].value = v;
    st->slots[st->n].index = index;
    st->slots[st->n].text = text;
    st->n++;
}

/* Emits one value, queueing the parts of it that are themselves values. */
static void vm_write_value_step(VM* vm, Value value, VmPort* port,
                                int write_syntax, VmWriteStack* st) {
    char number[160];
    if (!vm || !port) return;
    switch ((int)value.type) {
    case VAL_NIL: vm_port_write_cstr(port, "()"); break;
    case VAL_INT:
        snprintf(number, sizeof(number), "%lld", (long long)value.as.i);
        vm_port_write_cstr(port, number);
        break;
    case VAL_FLOAT:
        eshkol_dtoa_shortest(number, sizeof(number), value.as.f);
        vm_port_write_cstr(port, number);
        break;
    case VAL_BOOL: vm_port_write_cstr(port, value.as.b ? "#t" : "#f"); break;
    case VAL_CHAR: {
        if (write_syntax) {
            if (value.as.i == ' ') { vm_port_write_cstr(port, "#\\space"); break; }
            if (value.as.i == '\n') { vm_port_write_cstr(port, "#\\newline"); break; }
            if (value.as.i == '\t') { vm_port_write_cstr(port, "#\\tab"); break; }
            vm_port_write_cstr(port, "#\\");
        }
        char bytes[4];
        int count = vm_utf8_encode((int)value.as.i, bytes);
        if (count > 0) vm_port_write_bytes(port, bytes, count);
        break;
    }
    case VAL_STRING:
    case VAL_SYMBOL: {
        VmString* string = vm_value_as_string(vm, value);
        int quote = write_syntax && value.type == VAL_STRING;
        /* `write` of a symbol whose name the R7RS 7.1.1 <identifier> grammar
         * cannot spell bare goes out between vertical lines, escaped — the
         * same decision, from the same shared predicate, that the native
         * writer makes, so both substrates emit the same bytes and both
         * round-trip through their own reader. `display` and bare-spellable
         * names fall through to the plain emit below. */
        if (write_syntax && value.type == VAL_SYMBOL && string && string->data &&
            eshkol_symbol_needs_bars(string->data, (size_t)string->byte_len)) {
            size_t body_len = eshkol_symbol_escaped_body_len(
                string->data, (size_t)string->byte_len);
            char* body = (char*)malloc(body_len + 1);
            if (body) {
                eshkol_symbol_escape_body(string->data,
                                          (size_t)string->byte_len, body);
                vm_port_write_cstr(port, "|");
                vm_port_write_bytes(port, body, (int)body_len);
                vm_port_write_cstr(port, "|");
                free(body);
                break;
            }
            /* allocation failure: fall through and emit the raw name */
        }
        if (quote) vm_port_write_cstr(port, "\"");
        if (string && string->data) {
            for (int i = 0; i < string->byte_len; ++i) {
                unsigned char ch = (unsigned char)string->data[i];
                if (quote && ch == '"') vm_port_write_cstr(port, "\\\"");
                else if (quote && ch == '\\') vm_port_write_cstr(port, "\\\\");
                else if (quote && ch == '\n') vm_port_write_cstr(port, "\\n");
                else if (quote && ch == '\r') vm_port_write_cstr(port, "\\r");
                else if (quote && ch == '\t') vm_port_write_cstr(port, "\\t");
                else vm_port_write_bytes(port, (const char*)&string->data[i], 1);
            }
        }
        if (quote) vm_port_write_cstr(port, "\"");
        break;
    }
    case VAL_PAIR: {
        vm_port_write_cstr(port, "(");
        vw_push(st, VW_LIST_REST, value, 0 /* this is the first element */, NULL);
        break;
    }
    case VAL_VECTOR: {
        vm_port_write_cstr(port, "#(");
        vw_push(st, VW_VECTOR_REST, value, 0, NULL);
        break;
    }
    case VAL_COMPLEX: {
        VmComplex* z = (VmComplex*)vm->heap.objects[value.as.ptr]->opaque.ptr;
        if (!z) { vm_port_write_cstr(port, "<complex>"); break; }
        char real[48], imag[48];
        eshkol_dtoa_shortest(real, sizeof(real), z->real);
        eshkol_dtoa_shortest(imag, sizeof(imag), z->imag);
        if (z->real != 0.0) vm_port_write_cstr(port, real);
        if (z->imag == 1.0) vm_port_write_cstr(port, "+i");
        else if (z->imag == -1.0) vm_port_write_cstr(port, "-i");
        else {
            if (imag[0] != '-' && imag[0] != '+') vm_port_write_cstr(port, "+");
            vm_port_write_cstr(port, imag);
            vm_port_write_cstr(port, "i");
        }
        break;
    }
    case VAL_RATIONAL: {
        VmRational* rational = (VmRational*)vm->heap.objects[value.as.ptr]->opaque.ptr;
        if (!rational) { vm_port_write_cstr(port, "#<rational>"); break; }
        if (rational->is_big) {
            char* ns = bignum_to_string(&vm->heap.regions, rational->big_num);
            char* ds = bignum_to_string(&vm->heap.regions, rational->big_den);
            if (ns && ds) {
                vm_port_write_cstr(port, ns);
                if (!vm_bn_is_i64(rational->big_den, 1)) {
                    vm_port_write_cstr(port, "/");
                    vm_port_write_cstr(port, ds);
                }
            } else {
                vm_port_write_cstr(port, "#<rational>");
            }
        } else {
            snprintf(number, sizeof(number), "%lld/%lld", (long long)rational->num,
                     (long long)rational->denom);
            vm_port_write_cstr(port, number);
        }
        break;
    }
    case VAL_BIGNUM: {
        VmBignum* bignum = (VmBignum*)vm->heap.objects[value.as.ptr]->opaque.ptr;
        char* text = bignum ? bignum_to_string(&vm->heap.regions, bignum) : NULL;
        vm_port_write_cstr(port, text ? text : "#<bignum>");
        break;
    }
    case VAL_I128: {
        eshkol_i128_abi* pl = (eshkol_i128_abi*)vm->heap.objects[value.as.ptr]->opaque.ptr;
        if (!pl) { vm_port_write_cstr(port, "#<i128>"); break; }
        char text[ESHKOL_I128_STR_MAX];
        eshkol_i128_format(eshkol_i128_from_abi(*pl), text);
        vm_port_write_cstr(port, text);
        break;
    }
    case VAL_EOF: vm_port_write_cstr(port, "#<eof>"); break;
    case VAL_VOID: break;
    default:
        snprintf(number, sizeof(number), "#<value:%d>", (int)value.type);
        vm_port_write_cstr(port, number);
        break;
    }
}

/**
 * @brief Writes a value to @p port, in display form or R7RS write form.
 *
 * Native stack use is constant in how deeply the value nests.  When the work
 * stack cannot grow, the remaining structure is elided rather than the
 * process ending, and the elision is visible in what was written.
 */
static void vm_write_value_port(VM* vm, Value value, VmPort* port,
                                int write_syntax) {
    if (!vm || !port) return;
    VmWriteStack st;
    vw_init(&st);
    vm_write_value_step(vm, value, port, write_syntax, &st);
    while (st.n > 0 && !st.failed) {
        const VmWriteWork w = st.slots[--st.n];
        switch (w.kind) {
        case VW_VALUE:
            vm_write_value_step(vm, w.value, port, write_syntax, &st);
            break;
        case VW_TEXT:
            vm_port_write_cstr(port, w.text);
            break;
        case VW_LIST_REST: {
            Value cursor = w.value;
            if (cursor.type == VAL_PAIR) {
                if (w.index) vm_port_write_cstr(port, " ");
                HeapObject* cell = vm->heap.objects[cursor.as.ptr];
                vw_push(&st, VW_LIST_REST, cell->cons.cdr, 1, NULL);
                vw_push(&st, VW_VALUE, cell->cons.car, 0, NULL);
            } else if (cursor.type != VAL_NIL) {
                vm_port_write_cstr(port, " . ");
                vw_push(&st, VW_TEXT, cursor, 0, ")");
                vw_push(&st, VW_VALUE, cursor, 0, NULL);
            } else {
                vm_port_write_cstr(port, ")");
            }
            break;
        }
        case VW_VECTOR_REST: {
            HeapObject* object = vm->heap.objects[w.value.as.ptr];
            VmVector* vector = object ? (VmVector*)object->opaque.ptr : NULL;
            if (vector && w.index < vector->len) {
                if (w.index) vm_port_write_cstr(port, " ");
                vw_push(&st, VW_VECTOR_REST, w.value, w.index + 1, NULL);
                vw_push(&st, VW_VALUE, vector->items[w.index], 0, NULL);
            } else {
                vm_port_write_cstr(port, ")");
            }
            break;
        }
        }
    }
    if (st.failed) vm_port_write_cstr(port, " ...");
    vw_free(&st);
}

/* ═══════════════════════════════════════════════════════════════════════════
 * Standard port parameters (R7RS 6.13.1)
 *
 * current-input-port, current-output-port and current-error-port are
 * parameter objects: `parameterize` rebinds them, and every read or write
 * that names no port uses the port the parameter currently holds. They are
 * made once per VM, with the process's standard ports as defaults, and the
 * prelude binds the three names to them (native 2242).
 * ═══════════════════════════════════════════════════════════════════════════ */
static VmPort* vm_std_port_default(int which) {
    return which == 0 ? vm_port_current_input()
         : which == 2 ? vm_port_current_error()
         : vm_port_current_output();
}

static Value vm_std_port_parameter(VM* vm, int which) {
    if (which < 0 || which > 2) return NIL_VAL;
    if (is_heap_type(vm, vm->std_port_params[which], HEAP_PARAMETER))
        return vm->std_port_params[which];
    int32_t port_slot = heap_alloc(&vm->heap);
    if (port_slot < 0) { vm->error = 1; return NIL_VAL; }
    vm->heap.objects[port_slot]->type = HEAP_PORT;
    vm->heap.objects[port_slot]->opaque.ptr = vm_std_port_default(which);
    Value port = (Value){.type = VAL_PORT, .as.ptr = port_slot};
    Value no_converter = NIL_VAL;
    VmParameter* parameter = vm_param_make(&vm->heap.regions, &port, &no_converter);
    if (!parameter) { vm->error = 1; return NIL_VAL; }
    int32_t param_slot = heap_alloc(&vm->heap);
    if (param_slot < 0) { vm->error = 1; return NIL_VAL; }
    vm->heap.objects[param_slot]->type = HEAP_PARAMETER;
    vm->heap.objects[param_slot]->opaque.ptr = parameter;
    vm->std_port_params[which] = (Value){.type = VAL_PARAMETER_OBJ, .as.ptr = param_slot};
    return vm->std_port_params[which];
}

/** @brief The port a read or write that names none uses: the current value
 *         of the standard port parameter, or the process port before the
 *         parameter exists. */
static VmPort* vm_current_port(VM* vm, int which) {
    if (vm && which >= 0 && which <= 2 &&
        is_heap_type(vm, vm->std_port_params[which], HEAP_PARAMETER)) {
        VmParameter* parameter =
            (VmParameter*)vm->heap.objects[vm->std_port_params[which].as.ptr]->opaque.ptr;
        Value current = NIL_VAL;
        if (parameter) vm_param_ref(parameter, &current);
        VmPort* port = vm_value_as_port(vm, current);
        if (port) return port;
    }
    return vm_std_port_default(which);
}

static VmPort* vm_current_output(VM* vm) { return vm_current_port(vm, 1); }
static VmPort* vm_current_input(VM* vm) { return vm_current_port(vm, 0); }

/** @brief `display` / `write` to the current output port. `write` always
 *         goes through the port writer (it owns R7RS write syntax, e.g. barred
 *         symbols); `display` to the process's standard output keeps the
 *         stdout printer, byte for byte, and any other port gets the port
 *         writer. */
static void vm_emit_current(VM* vm, Value v, int write_syntax) {
    VmPort* port = vm_current_output(vm);
    if (write_syntax || port != vm_port_current_output()) {
        vm_write_value_port(vm, v, port, write_syntax);
    } else {
        print_value_mode(vm, v, 0);
    }
    fflush(stdout);
}

static void vm_newline_current(VM* vm) {
    VmPort* port = vm_current_output(vm);
    if (port == vm_port_current_output()) {
        printf("\n");
        fflush(stdout);
    } else {
        vm_port_write_cstr(port, "\n");
    }
}


/* ── Runtime datum reader -------------------------------------------------
 *
 * The source VM used to implement `(read)` as a single getchar(), returning
 * an integer and ignoring explicit ports.  Keep this reader intentionally
 * self-contained over VmPort so source execution, cached ESKB execution, and
 * WASM share the same bounded R7RS datum semantics.  Flat lists are built
 * iteratively; only syntactic nesting consumes C recursion, guarded by the
 * same conservative depth bound on every platform.
 */
#define VM_READER_MAX_DEPTH 512
#define VM_READER_MAX_TOKEN ESHKOL_VM_PACKED_STRING_MAX_BYTES

static Value vm_reader_datum(VM* vm, VmPort* port, int depth, int* ok, int* eof);
static void vm_dispatch_native(VM* vm, int fid);

/* Number text -> VM value, for every VM reader of number text: the
 * string->number natives and `read` (the source parser, vm_parser.c, builds
 * the same shapes as literal nodes). The grammar is the shared R7RS
 * recognizer (inc/eshkol/core/number_syntax.h); the value is built by the
 * VM's own constructors -- a reduced exact rational by native 330, a complex
 * number by make-rectangular (native 300) -- so a read or converted number is
 * the value the same literal evaluates to. On ESHKOL_NUMSYN_OK the number is
 * pushed; any other status pushes nothing. */
static eshkol_numsyn_status_t vm_push_number_from_text(VM* vm, const char* text, size_t len,
                                                       int radix) {
    eshkol_numsyn_t syn;
    eshkol_numsyn_status_t st = eshkol_number_syntax_parse(text, len, radix, &syn);
    if (st != ESHKOL_NUMSYN_OK) return st;
    for (int p = 0; p < (syn.form == ESHKOL_NUMSYN_REAL ? 1 : 2); ++p) {
        const eshkol_numsyn_part_t* part = &syn.part[p];
        if (part->kind == ESHKOL_NUMSYN_INTEGER || part->kind == ESHKOL_NUMSYN_RATIONAL) {
            const char* slash = strchr(part->text, '/');
            for (int half = 0; half < (slash ? 2 : 1); ++half) {
                char digits[512];
                const char* at = half ? slash + 1 : part->text;
                size_t n = half ? strlen(at) : (slash ? (size_t)(slash - part->text) : strlen(at));
                char* heap_digits = n < sizeof(digits) ? digits : (char*)malloc(n + 1);
                if (!heap_digits) { eshkol_number_syntax_free(&syn); return ESHKOL_NUMSYN_NO_MEMORY; }
                memcpy(heap_digits, at, n);
                heap_digits[n] = 0;
                errno = 0;
                char* end = NULL;
                long long v = strtoll(heap_digits, &end, 10);
                if (errno != ERANGE && end && *end == 0) {
                    vm_push(vm, INT_VAL((int64_t)v));
                } else {
                    VmBignum* bn = bignum_from_string(&vm->heap.regions, heap_digits);
                    int32_t ptr = bn ? heap_alloc(&vm->heap) : -1;
                    if (ptr < 0) {
                        if (heap_digits != digits) free(heap_digits);
                        eshkol_number_syntax_free(&syn);
                        return ESHKOL_NUMSYN_NO_MEMORY;
                    }
                    vm->heap.objects[ptr]->type = HEAP_BIGNUM;
                    vm->heap.objects[ptr]->opaque.ptr = bn;
                    vm_push(vm, (Value){.type = VAL_BIGNUM, .as.ptr = ptr});
                }
                if (heap_digits != digits) free(heap_digits);
            }
            if (slash) vm_dispatch_native(vm, 330);   /* exact-rational */
        } else {
            double v;
            if (part->kind == ESHKOL_NUMSYN_INFNAN) {
                v = part->text[1] == 'i' ? HUGE_VAL : (double)NAN;
                if (part->text[0] == '-') v = -v;
            } else {
                v = strtod(part->text, NULL);
            }
            vm_push(vm, FLOAT_VAL(v));
        }
    }
    if (syn.form != ESHKOL_NUMSYN_REAL) {
        if (syn.form == ESHKOL_NUMSYN_POLAR) {
            Value angle = vm_pop(vm), mag = vm_pop(vm);
            double m = as_number(mag), a = as_number(angle);
            vm_push(vm, FLOAT_VAL(m * cos(a)));
            vm_push(vm, FLOAT_VAL(m * sin(a)));
        }
        vm_dispatch_native(vm, 300);                  /* make-rectangular */
    }
    eshkol_number_syntax_free(&syn);
    return ESHKOL_NUMSYN_OK;
}

/* (string->number s [radix]) on the VM: the number, or #f for text that is
 * not a number or number syntax without a value. Surrounding blanks are
 * ignored, as natively (bignum.cpp). */
static void vm_string_to_number_value(VM* vm, Value s_val, int radix) {
    VmString* s = (s_val.type == VAL_STRING)
        ? (VmString*)vm->heap.objects[s_val.as.ptr]->opaque.ptr : NULL;
    if (!s || !s->data || (radix != 2 && radix != 8 && radix != 10 && radix != 16)) {
        vm_push(vm, BOOL_VAL(0));
        return;
    }
    const char* text = s->data;
    size_t len = (size_t)s->byte_len;
    while (len > 0 && (*text == ' ' || *text == '\t')) { text++; len--; }
    while (len > 0 && (text[len - 1] == ' ' || text[len - 1] == '\t')) len--;
    if (vm_push_number_from_text(vm, text, len, radix) != ESHKOL_NUMSYN_OK)
        vm_push(vm, BOOL_VAL(0));
}
static Value vm_reader_token(VM* vm, VmPort* port, int first, int* ok);

static int vm_reader_delimiter(int ch) {
    return ch < 0 || isspace((unsigned char)ch) || ch == '(' || ch == ')' ||
           ch == '"' || ch == ';' || ch == '\'' || ch == '`' || ch == ',';
}

static int vm_reader_skip_space(VmPort* port) {
    for (;;) {
        int ch = vm_port_peek_byte(port);
        if (ch < 0) return -1;
        if (isspace((unsigned char)ch)) {
            (void)vm_port_read_byte(port);
            continue;
        }
        if (ch == ';') {
            do { ch = vm_port_read_byte(port); } while (ch >= 0 && ch != '\n');
            continue;
        }
        return ch;
    }
}

static Value vm_reader_string_value(VM* vm, const char* bytes, size_t len,
                                    int symbol) {
    if (!vm || !bytes || len > INT32_MAX) return NIL_VAL;
    VmString* string = vm_string_new(&vm->heap.regions, bytes, (int)len);
    int32_t ptr = string ? heap_alloc(&vm->heap) : -1;
    if (!string || ptr < 0) {
        vm->error = 1;
        return NIL_VAL;
    }
    vm->heap.objects[ptr]->type = HEAP_STRING;
    vm->heap.objects[ptr]->opaque.ptr = string;
    return (Value){.type = symbol ? VAL_SYMBOL : VAL_STRING, .as.ptr = ptr};
}

static Value vm_reader_cons(VM* vm, Value car, Value cdr, int* ok) {
    int32_t ptr = heap_alloc(&vm->heap);
    if (ptr < 0) {
        if (ok) *ok = 0;
        vm->error = 1;
        return NIL_VAL;
    }
    vm->heap.objects[ptr]->type = HEAP_CONS;
    vm->heap.objects[ptr]->cons.car = car;
    vm->heap.objects[ptr]->cons.cdr = cdr;
    return PAIR_VAL(ptr);
}

static Value vm_reader_prefixed(VM* vm, const char* name, Value datum, int* ok) {
    Value symbol = vm_reader_string_value(vm, name, strlen(name), 1);
    Value tail = vm_reader_cons(vm, datum, NIL_VAL, ok);
    return *ok ? vm_reader_cons(vm, symbol, tail, ok) : NIL_VAL;
}

static Value vm_reader_list(VM* vm, VmPort* port, int depth, int* ok) {
    Value head = NIL_VAL;
    Value tail = NIL_VAL;
    for (;;) {
        int ch = vm_reader_skip_space(port);
        if (ch < 0) { *ok = 0; vm->error = 1; return NIL_VAL; }
        if (ch == ')') {
            (void)vm_port_read_byte(port);
            return head;
        }
        Value item;
        int datum_eof = 0;
        if (ch == '.') {
            (void)vm_port_read_byte(port);
            int next = vm_port_peek_byte(port);
            if (vm_reader_delimiter(next)) {
                if (head.type != VAL_PAIR) {
                    *ok = 0; vm->error = 1; return NIL_VAL;
                }
                Value cdr = vm_reader_datum(vm, port, depth + 1, ok, &datum_eof);
                if (!*ok || datum_eof || vm_reader_skip_space(port) != ')') {
                    *ok = 0; vm->error = 1; return NIL_VAL;
                }
                (void)vm_port_read_byte(port);
                vm->heap.objects[tail.as.ptr]->cons.cdr = cdr;
                return head;
            }
            /* A dot followed by a non-delimiter is a peculiar identifier
             * (for example `.foo`), not dotted-pair punctuation.  The dot
             * has already been consumed, so seed the ordinary token parser
             * with it and let that parser consume the remainder. */
            item = vm_reader_token(vm, port, '.', ok);
        } else {
            item = vm_reader_datum(vm, port, depth + 1, ok, &datum_eof);
        }
        if (!*ok || datum_eof) { *ok = 0; vm->error = 1; return NIL_VAL; }
        Value cell = vm_reader_cons(vm, item, NIL_VAL, ok);
        if (!*ok) return NIL_VAL;
        if (head.type == VAL_NIL) head = cell;
        else vm->heap.objects[tail.as.ptr]->cons.cdr = cell;
        tail = cell;
    }
}

static Value vm_reader_vector(VM* vm, VmPort* port, int depth, int* ok) {
    Value list = vm_reader_list(vm, port, depth, ok);
    if (!*ok) return NIL_VAL;
    int count = 0;
    for (Value cur = list; cur.type == VAL_PAIR;
         cur = vm->heap.objects[cur.as.ptr]->cons.cdr) ++count;
    int32_t ptr = heap_alloc(&vm->heap);
    VmVector* vector = ptr >= 0
        ? (VmVector*)vm_alloc(&vm->heap.regions, sizeof(VmVector)) : NULL;
    if (ptr < 0 || !vector) { *ok = 0; vm->error = 1; return NIL_VAL; }
    vector->len = count;
    vector->cap = count;
    vector->items = count ? (Value*)vm_alloc(&vm->heap.regions,
                                              (size_t)count * sizeof(Value)) : NULL;
    if (count && !vector->items) { *ok = 0; vm->error = 1; return NIL_VAL; }
    int index = 0;
    for (Value cur = list; cur.type == VAL_PAIR;
         cur = vm->heap.objects[cur.as.ptr]->cons.cdr)
        vector->items[index++] = vm->heap.objects[cur.as.ptr]->cons.car;
    vm->heap.objects[ptr]->type = HEAP_VECTOR;
    vm->heap.objects[ptr]->opaque.ptr = vector;
    return (Value){.type = VAL_VECTOR, .as.ptr = ptr};
}

static int vm_reader_decode_escape(VM* vm, VmPort* port,
                                   unsigned char out[4], size_t* out_len,
                                   int* ok) {
    unsigned char raw[16];
    size_t n = 0;
    int next;
    size_t consumed = 0;
    int status;
    if (!vm || !port || !out || !out_len || !ok) return -1;
    raw[n++] = '\\';
    next = vm_port_read_byte(port);
    if (next < 0) {
        fprintf(stderr, "ERROR: incomplete string escape in VM reader\n");
        *ok = 0; vm->error = 1; return -1;
    }
    raw[n++] = (unsigned char)next;

    if (next == 'x' || next == 'X') {
        while (n < sizeof(raw) - 1) {
            next = vm_port_peek_byte(port);
            if (next < 0 || eshkol_string_escape_hex_digit((unsigned char)next) < 0) break;
            raw[n++] = (unsigned char)vm_port_read_byte(port);
        }
        if (vm_port_peek_byte(port) == ';') raw[n++] = (unsigned char)vm_port_read_byte(port);
    } else if (next == 'u') {
        while (n < 6) {
            next = vm_port_read_byte(port);
            if (next < 0) break;
            raw[n++] = (unsigned char)next;
        }
    } else if (next >= '0' && next <= '7') {
        while (n < 4) {
            next = vm_port_peek_byte(port);
            if (next < '0' || next > '7') break;
            raw[n++] = (unsigned char)vm_port_read_byte(port);
        }
    } else if (next == ' ' || next == '\t') {
        while (n < sizeof(raw) - 1) {
            next = vm_port_peek_byte(port);
            if (next != ' ' && next != '\t') break;
            raw[n++] = (unsigned char)vm_port_read_byte(port);
        }
        if (next == '\n' || next == '\r') {
            raw[n++] = (unsigned char)vm_port_read_byte(port);
            if (raw[n - 1] == '\r' && vm_port_peek_byte(port) == '\n')
                raw[n++] = (unsigned char)vm_port_read_byte(port);
            while (n < sizeof(raw) - 1) {
                next = vm_port_peek_byte(port);
                if (next != ' ' && next != '\t') break;
                raw[n++] = (unsigned char)vm_port_read_byte(port);
            }
        }
    } else if (next == '\n' || next == '\r') {
        if (next == '\r' && vm_port_peek_byte(port) == '\n')
            raw[n++] = (unsigned char)vm_port_read_byte(port);
    }

    status = eshkol_decode_string_escape(raw, n, out, out_len, &consumed);
    if (status != ESHKOL_STRING_ESCAPE_OK) {
        fprintf(stderr, "ERROR: %s string escape in VM reader\n",
                status == ESHKOL_STRING_ESCAPE_INCOMPLETE ? "incomplete" : "malformed");
        *ok = 0; vm->error = 1; return -1;
    }
    return 0;
}

static Value vm_reader_string(VM* vm, VmPort* port, int* ok) {
    size_t cap = 64, len = 0;
    char* bytes = (char*)malloc(cap);
    if (!bytes) { *ok = 0; vm->error = 1; return NIL_VAL; }
    for (;;) {
        int ch = vm_port_read_byte(port);
        if (ch < 0) { free(bytes); *ok = 0; vm->error = 1; return NIL_VAL; }
        if (ch == '"') break;
        if (ch == '\\') {
            unsigned char decoded[4] = {0, 0, 0, 0};
            size_t decoded_len = 0;
            if (vm_reader_decode_escape(vm, port, decoded, &decoded_len, ok) != 0) {
                free(bytes); return NIL_VAL;
            }
            for (size_t i = 0; i < decoded_len; i++) {
                if (len >= VM_READER_MAX_TOKEN) {
                    free(bytes); *ok = 0; vm->error = 1; return NIL_VAL;
                }
                if (len == cap) {
                    size_t next_cap = cap * 2;
                    char* grown = (char*)realloc(bytes, next_cap);
                    if (!grown) { free(bytes); *ok = 0; vm->error = 1; return NIL_VAL; }
                    bytes = grown;
                    cap = next_cap;
                }
                bytes[len++] = (char)decoded[i];
            }
            continue;
        }
        if (len >= VM_READER_MAX_TOKEN) {
            free(bytes); *ok = 0; vm->error = 1; return NIL_VAL;
        }
        if (len == cap) {
            size_t next_cap = cap * 2;
            char* grown = (char*)realloc(bytes, next_cap);
            if (!grown) { free(bytes); *ok = 0; vm->error = 1; return NIL_VAL; }
            bytes = grown;
            cap = next_cap;
        }
        bytes[len++] = (char)ch;
    }
    Value result = vm_reader_string_value(vm, bytes, len, 0);
    free(bytes);
    return result;
}

/* R7RS 7.1.1 production 2 — |<symbol element>*| — called with the opening bar
 * already consumed. Always yields a SYMBOL, never a number: `|1|` is the
 * symbol named "1", which is the whole point of the notation. Escapes match
 * the native reader's exactly (shared alphabet in symbol_syntax.h), so a
 * datum written on either substrate reads back on either substrate.
 *
 * Malformed input sets *ok = 0 and vm->error, the same failure channel
 * vm_reader_string uses, rather than returning a truncated symbol. */
static Value vm_reader_vertical_line_symbol(VM* vm, VmPort* port, int* ok) {
    size_t cap = 64, len = 0;
    char* bytes = (char*)malloc(cap);
    if (!bytes) { *ok = 0; vm->error = 1; return NIL_VAL; }

#define VM_READER_BAR_PUSH(byte)                                              \
    do {                                                                      \
        if (len >= VM_READER_MAX_TOKEN) {                                     \
            free(bytes); *ok = 0; vm->error = 1; return NIL_VAL;               \
        }                                                                     \
        if (len + 1 >= cap) {                                                 \
            size_t next_cap = cap * 2;                                        \
            char* grown = (char*)realloc(bytes, next_cap);                    \
            if (!grown) { free(bytes); *ok = 0; vm->error = 1; return NIL_VAL; } \
            bytes = grown; cap = next_cap;                                    \
        }                                                                     \
        bytes[len++] = (char)(byte);                                          \
    } while (0)

    for (;;) {
        int ch = vm_port_read_byte(port);
        if (ch < 0) {
            fprintf(stderr, "ERROR: unterminated |...| symbol — no closing "
                            "vertical line before end of input\n");
            free(bytes); *ok = 0; vm->error = 1; return NIL_VAL;
        }
        if (ch == '|') break;
        if (ch != '\\') { VM_READER_BAR_PUSH(ch); continue; }

        int esc = vm_port_read_byte(port);
        if (esc < 0) {
            fprintf(stderr, "ERROR: unterminated |...| symbol — no closing "
                            "vertical line before end of input\n");
            free(bytes); *ok = 0; vm->error = 1; return NIL_VAL;
        }
        if (esc == 'x' || esc == 'X') {
            unsigned long cp = 0;
            int digits = 0;
            int term = -1;
            char utf8[4];
            int n_bytes;
            while (digits < 8) {
                term = vm_port_read_byte(port);
                int d = (term < 0) ? -1
                                   : eshkol_symbol_hex_value((unsigned char)term);
                if (d < 0) break;
                cp = (cp << 4) | (unsigned long)d;
                digits++;
            }
            if (digits == 0 || term != ';') {
                fprintf(stderr, "ERROR: malformed hex escape in |...| symbol — "
                                "expected \\x<hex digits>;\n");
                free(bytes); *ok = 0; vm->error = 1; return NIL_VAL;
            }
            n_bytes = eshkol_symbol_utf8_encode(cp, utf8);
            if (n_bytes == 0) {
                fprintf(stderr, "ERROR: hex escape \\x%lx; in |...| symbol is "
                                "outside Unicode range (max 10FFFF)\n", cp);
                free(bytes); *ok = 0; vm->error = 1; return NIL_VAL;
            }
            for (int i = 0; i < n_bytes; ++i) VM_READER_BAR_PUSH(utf8[i]);
            continue;
        }
        int decoded = eshkol_symbol_escape_value((unsigned char)esc);
        if (decoded < 0) {
            fprintf(stderr, "ERROR: unknown escape \\%c in |...| symbol — R7RS "
                            "7.1.1 allows \\a \\b \\t \\n \\r \\| \\\\ and "
                            "\\x<hex>;\n", (char)esc);
            free(bytes); *ok = 0; vm->error = 1; return NIL_VAL;
        }
        VM_READER_BAR_PUSH(decoded);
    }
#undef VM_READER_BAR_PUSH

    Value result = vm_reader_string_value(vm, bytes, len, 1);
    free(bytes);
    return result;
}

static Value vm_reader_token(VM* vm, VmPort* port, int first, int* ok) {
    size_t cap = 64, len = 0;
    char* token = (char*)malloc(cap);
    if (!token) { *ok = 0; vm->error = 1; return NIL_VAL; }
    token[len++] = (char)first;
    while (!vm_reader_delimiter(vm_port_peek_byte(port))) {
        int ch = vm_port_read_byte(port);
        if (len >= VM_READER_MAX_TOKEN) {
            free(token); *ok = 0; vm->error = 1; return NIL_VAL;
        }
        if (len + 1 >= cap) {
            size_t next_cap = cap * 2;
            char* grown = (char*)realloc(token, next_cap);
            if (!grown) { free(token); *ok = 0; vm->error = 1; return NIL_VAL; }
            token = grown;
            cap = next_cap;
        }
        token[len++] = (char)ch;
    }
    token[len] = '\0';

    if (!strcmp(token, "#t") || !strcmp(token, "#true")) {
        free(token); return BOOL_VAL(1);
    }
    if (!strcmp(token, "#f") || !strcmp(token, "#false")) {
        free(token); return BOOL_VAL(0);
    }
    if (!strncmp(token, "#\\", 2)) {
        const char* spelling = token + 2;
        int64_t cp = !strcmp(spelling, "space") ? ' ' :
                     !strcmp(spelling, "newline") ? '\n' :
                     !strcmp(spelling, "tab") ? '\t' :
                     !strcmp(spelling, "return") ? '\r' :
                     !strcmp(spelling, "null") ? 0 :
                     (unsigned char)spelling[0];
        if (spelling[0] == 'x' && spelling[1] != '\0') {
            char* hex_end = NULL;
            errno = 0;
            long parsed = strtol(spelling + 1, &hex_end, 16);
            if (errno == 0 && hex_end && *hex_end == '\0' &&
                parsed >= 0 && parsed <= 0x10ffffL)
                cp = (int64_t)parsed;
        }
        free(token);
        return (Value){.type = VAL_CHAR, .as.i = cp};
    }

    /* A number exactly when the shared R7RS recognizer says so; number
     * syntax with no value (1/0, #e+inf.0) is a read error, not a symbol. */
    {
        eshkol_numsyn_status_t st = vm_push_number_from_text(vm, token, len, 10);
        if (st == ESHKOL_NUMSYN_OK) { free(token); return vm_pop(vm); }
        if (st != ESHKOL_NUMSYN_NOT_A_NUMBER) {
            char msg[160];
            snprintf(msg, sizeof(msg), "read: %.64s: %s", token,
                     eshkol_number_syntax_status_message(st));
            free(token);
            vm_raise_error_msg(vm, msg);
            *ok = 0;
            return NIL_VAL;
        }
    }
    Value result = vm_reader_string_value(vm, token, len, 1);
    free(token);
    return result;
}

static Value vm_reader_datum(VM* vm, VmPort* port, int depth, int* ok, int* eof) {
    if (eof) *eof = 0;
    if (!vm || !port || depth > VM_READER_MAX_DEPTH) {
        if (ok) *ok = 0;
        if (vm) vm->error = 1;
        return NIL_VAL;
    }
    int ch = vm_reader_skip_space(port);
    if (ch < 0) {
        if (eof) *eof = 1;
        return (Value){.type = VAL_EOF};
    }
    ch = vm_port_read_byte(port);
    if (ch == '(') return vm_reader_list(vm, port, depth, ok);
    if (ch == ')') { *ok = 0; vm->error = 1; return NIL_VAL; }
    if (ch == '"') return vm_reader_string(vm, port, ok);
    if (ch == '|') return vm_reader_vertical_line_symbol(vm, port, ok);
    if (ch == '#' && vm_port_peek_byte(port) == '(') {
        (void)vm_port_read_byte(port);
        return vm_reader_vector(vm, port, depth, ok);
    }
    if (ch == '\'' || ch == '`' || ch == ',') {
        const char* prefix = ch == '\'' ? "quote" : ch == '`' ? "quasiquote" : "unquote";
        if (ch == ',' && vm_port_peek_byte(port) == '@') {
            (void)vm_port_read_byte(port);
            prefix = "unquote-splicing";
        }
        int datum_eof = 0;
        Value datum = vm_reader_datum(vm, port, depth + 1, ok, &datum_eof);
        if (!*ok || datum_eof) { *ok = 0; vm->error = 1; return NIL_VAL; }
        return vm_reader_prefixed(vm, prefix, datum, ok);
    }
    return vm_reader_token(vm, port, ch, ok);
}

static Value vm_reader_from_port(VM* vm, VmPort* port) {
    int ok = 1, eof = 0;
    Value result = vm_reader_datum(vm, port, 0, &ok, &eof);
    return ok ? result : NIL_VAL;
}

static int vm_is_promise_value(VM* vm, Value value, VmVector** out) {
    if (value.type != VAL_VECTOR || !is_valid_heap_ptr(vm, value.as.ptr)) return 0;
    HeapObject* object = vm->heap.objects[value.as.ptr];
    if (!object || object->type != HEAP_PROMISE || !object->opaque.ptr) return 0;
    VmVector* promise = (VmVector*)object->opaque.ptr;
    if (promise->len != 3) return 0;
    if (out) *out = promise;
    return 1;
}

static int vm_promise_state(const VmVector* promise) {
    if (!promise || promise->len != 3) return -1;
    if (promise->items[0].type == VAL_INT)
        return (int)promise->items[0].as.i;
    if (promise->items[0].type == VAL_BOOL)
        return promise->items[0].as.b ? 1 : 0;
    return -1;
}

static int vm_promise_mark_equal(Value a, Value b) {
    if (a.type != b.type) return 0;
    switch (a.type) {
    case VAL_NIL:
        return 1;
    case VAL_VECTOR:
        return a.as.ptr == b.as.ptr;
    default:
        return 0;
    }
}

static int vm_promise_mark_reachable(VM* vm, Value mark) {
    Value cursor = vm->promise_eval_head;
    while (!vm_promise_mark_equal(cursor, mark)) {
        VmVector* promise = NULL;
        if (!vm_is_promise_value(vm, cursor, &promise)) return 0;
        int state = vm_promise_state(promise);
        if (state != 3 && state != 4) return 0;
        cursor = promise->items[2];
    }
    return 1;
}

static int vm_promise_eval_begin(VM* vm, Value value, int original_state) {
    VmVector* promise = NULL;
    if ((original_state != 0 && original_state != 2) ||
        !vm_is_promise_value(vm, value, &promise)) {
        vm->error = 1;
        return 0;
    }
    promise->items[2] = vm->promise_eval_head;
    promise->items[0] = INT_VAL(original_state == 0 ? 3 : 4);
    vm->promise_eval_head = value;
    return 1;
}

static int vm_promise_eval_commit_one(VM* vm, Value value, Value result) {
    VmVector* promise = NULL;
    if (!vm_promise_mark_equal(vm->promise_eval_head, value) ||
        !vm_is_promise_value(vm, value, &promise)) {
        vm->error = 1;
        return 0;
    }
    const int state = vm_promise_state(promise);
    if (state != 3 && state != 4) {
        vm->error = 1;
        return 0;
    }
    Value previous = promise->items[2];
    promise->items[1] = NIL_VAL;
    promise->items[2] = result;
    promise->items[0] = INT_VAL(1);
    vm->promise_eval_head = previous;
    return 1;
}

static int vm_promise_eval_commit_to(VM* vm, Value mark, Value result) {
    if (!vm_promise_mark_reachable(vm, mark)) {
        vm->error = 1;
        return 0;
    }
    while (!vm_promise_mark_equal(vm->promise_eval_head, mark)) {
        Value promise_value = vm->promise_eval_head;
        if (!vm_promise_eval_commit_one(vm, promise_value, result)) return 0;
    }
    return 1;
}

static void vm_promise_eval_unwind_to(VM* vm, Value mark) {
    /* A continuation captured inside a force whose evaluation has since
     * completed cannot recreate that expired dynamic extent.  Match the
     * hosted runtime: only roll back when the saved mark is still active. */
    if (!vm_promise_mark_reachable(vm, mark)) return;
    while (!vm_promise_mark_equal(vm->promise_eval_head, mark)) {
        Value promise_value = vm->promise_eval_head;
        VmVector* promise = NULL;
        if (!vm_is_promise_value(vm, promise_value, &promise)) return;
        const int state = vm_promise_state(promise);
        Value previous = promise->items[2];
        promise->items[0] = INT_VAL(state == 4 ? 2 : 0);
        promise->items[2] = NIL_VAL;
        vm->promise_eval_head = previous;
    }
}

static void vm_escape_native_control(VM* vm) {
    if (vm->native_call_depth > 0 && vm->native_escape_context) {
        VmNativeEscape* target = vm->native_escape_context;
        while (target->previous &&
               (vm->frame_count < target->frame_floor ||
                (target->frame_floor > 0 &&
                 vm->frames[target->frame_floor - 1].generation != target->frame_generation))) {
            target = target->previous;
        }
        vm->native_escape_context = target;
        longjmp(target->destination, 1);
    }
}

/* Raise `exn` as the current exception and transfer control to the innermost
 * installed handler (unwinding dynamic-wind after-thunks, parameter bindings
 * and pending promises on the way), exactly like the `raise` native (fid 130).
 * With no handler on the stack this reports an unhandled exception and flags
 * vm->error. Shared by `raise` and by native builtins (e.g. linear-solve) that
 * need to signal a catchable condition. */
static void vm_dispatch_exception(VM* vm, Value exn) {
    vm->current_exception = exn;
    /* Control leaves the extent of every handler running for a
     * raise-continuable: retire those frames; the target is the next one. */
    while (vm->n_handlers > 0 && vm->handler_stack[vm->n_handlers - 1].running)
        vm_pop_handler(vm);
    if (vm->n_handlers > 0) {
        VmExceptionHandler handler = vm->handler_stack[vm->n_handlers - 1];
        int target_winds = handler.n_winds;
        if (handler.saved_value_count > 0 && handler.saved_values) {
            memcpy(vm->stack + handler.saved_value_base, handler.saved_values,
                   (size_t)handler.saved_value_count * sizeof(Value));
        }
        vm_pop_handler(vm);
        while (vm->n_winds > target_winds) {
            vm->n_winds--;
            Value after = vm->wind_stack[vm->n_winds].after;
            vm_run_wind_after(vm, after);
        }
        vm_unwind_parameter_bindings(
            vm, handler.n_parameter_bindings);
        vm_promise_eval_unwind_to(
            vm, handler.promise_mark);
        /* #341: retire every region handle opened after this handler was
         * installed, mirroring the native raise path (which additionally frees
         * the regions and promotes the raised value out of them — there is
         * nothing to free or promote here, the VM close is bookkeeping-only).
         * Doing it keeps handle liveness after a caught exception observably
         * identical on both substrates. */
        eshkol_region_handle_seq_unwind_to(
            handler.region_handle_mark);
        /* Stage-1 evacuator: close every `with-region` the raise is jumping
         * out of, innermost first, BEFORE the operand stack is cut back. The
         * raised condition is promoted out of each region on the way because
         * vm->current_exception (set at the top of this function) is a mark
         * root — the same guarantee native gets by passing the in-flight value
         * to eshkol_region_unwind_to(). Doing it before the sp/fp restore also
         * means anything the abandoned frames still hold is treated as live,
         * which errs toward retention rather than toward a freed value. */
        vm_region_bracket_unwind_to(
            vm, handler.region_bracket_mark);
        vm->sp = handler.sp;
        vm->fp = handler.fp;
        vm->frame_count = handler.frame_count;
        vm->pc = handler.pc;
        if (vm_open_handler_region(vm) < 0) {
            vm->error = 1;
            return;
        }
        vm->handler_call_pending = 1;
        vm_escape_native_control(vm);
    } else if (vm_coroutine_unhandled(vm, exn)) {
        return;
    } else if (vm->isolated_worker) {
        vm->error = 1;   /* settled by the caller; see VM.isolated_worker */
    } else {
        /* Report the condition on stderr ONLY, and report what it actually says.
         * print_value() writes to stdout and renders every error object as the
         * opaque "<error-object>", so an unhandled raise used to (a) throw away
         * the message the raiser built — "tensor-ref: index out of bounds",
         * "tensor-shape: nested vector is ragged - dimension 1 has length 1 but
         * 2 was expected" — and (b) append a fabricated value to the PROGRAM's
         * stdout on a run that failed, which is exactly what the parity gate's
         * out-of-subset stage treats as a mis-execution. */
        if (exn.type == VAL_ERROR_OBJ && is_valid_heap_ptr(vm, exn.as.ptr)) {
            VmError* err = (VmError*)vm->heap.objects[exn.as.ptr]->opaque.ptr;
            if (err) {
                fprintf(stderr, "ERROR: unhandled exception: %s%s%s\n",
                        err->type[0] ? err->type : "error",
                        err->message[0] ? ": " : "",
                        err->message[0] ? err->message : "");
            } else {
                fprintf(stderr, "ERROR: unhandled exception: <error-object>\n");
            }
        } else {
            /* A raise of a plain datum, e.g. (raise 42). Render the scalar
             * cases directly to stderr rather than calling print_value(), which
             * would put them on the program's stdout. */
            char buf[64];
            switch (exn.type) {
            case VAL_NIL:    fprintf(stderr, "ERROR: unhandled exception: ()\n"); break;
            case VAL_INT:    fprintf(stderr, "ERROR: unhandled exception: %lld\n",
                                     (long long)exn.as.i); break;
            case VAL_BOOL:   fprintf(stderr, "ERROR: unhandled exception: #%c\n",
                                     exn.as.b ? 't' : 'f'); break;
            case VAL_FLOAT:  eshkol_dtoa_shortest(buf, sizeof buf, exn.as.f);
                             fprintf(stderr, "ERROR: unhandled exception: %s\n", buf); break;
            case VAL_STRING:
            case VAL_SYMBOL: {
                const char* text = NULL;
                if (is_valid_heap_ptr(vm, exn.as.ptr)) {
                    VmString* s = (VmString*)vm->heap.objects[exn.as.ptr]->opaque.ptr;
                    if (s && s->data) text = s->data;
                }
                fprintf(stderr, "ERROR: unhandled exception: %s\n", text ? text : "");
                break;
            }
            default:
                fprintf(stderr, "ERROR: unhandled exception: <value of type %d>\n",
                        (int)exn.type);
                break;
            }
        }
        vm->error = 1;
    }
}

/* R7RS 6.11: a handler installed by with-exception-handler is for a
 * non-continuable raise. If that handler returns, raise a secondary condition
 * after the original handler has been removed, leaving an enclosing handler
 * as the only possible catcher. */
static void vm_raise_secondary_exception(VM* vm) {
    char original[256];
    original[0] = '\0';
    Value exn = vm->current_exception;
    if (exn.type == VAL_ERROR_OBJ && is_valid_heap_ptr(vm, exn.as.ptr)) {
        VmError* err = (VmError*)vm->heap.objects[exn.as.ptr]->opaque.ptr;
        if (err) snprintf(original, sizeof(original), "%s", err->message);
    } else if ((exn.type == VAL_STRING || exn.type == VAL_SYMBOL) &&
               is_valid_heap_ptr(vm, exn.as.ptr)) {
        VmString* str = (VmString*)vm->heap.objects[exn.as.ptr]->opaque.ptr;
        if (str && str->data) snprintf(original, sizeof(original), "%s", str->data);
    } else if (exn.type == VAL_INT) {
        snprintf(original, sizeof(original), "%lld", (long long)exn.as.i);
    } else if (exn.type == VAL_BOOL) {
        snprintf(original, sizeof(original), "#%c", exn.as.b ? 't' : 'f');
    } else {
        snprintf(original, sizeof(original), "condition");
    }

    char message[320];
    snprintf(message, sizeof(message),
             "handler returned from non-continuable raise: %s", original);
    VmError* err = vm_error_make(&vm->heap.regions, "error", message, NULL, 0);
    Value secondary = NIL_VAL;
    if (err) {
        int32_t ptr = heap_alloc(&vm->heap);
        if (ptr >= 0) {
            vm->heap.objects[ptr]->type = HEAP_ERROR;
            vm->heap.objects[ptr]->opaque.ptr = err;
            secondary = (Value){.type = VAL_ERROR_OBJ, .as.ptr = ptr};
        }
    }
    vm_dispatch_exception(vm, secondary);
}

/*
 * Raise `msg` as a catchable error condition, exactly as `(error msg)` would.
 *
 * This is the VM half of the uniform out-of-range contract for indexed
 * accessors (R7RS 6.9: an out-of-range index is an error).  The AOT/JIT
 * codegen guards (lib/backend/llvm_codegen.cpp emitBoundsCheckRaise, plus the
 * pre-existing vector-ref / vector-set! / string-ref / tensor-ref guards in
 * lib/backend/collection_codegen.cpp) and the C runtime helpers in
 * lib/core/runtime_bytevector.cpp raise the same condition with the same
 * message text, so a `guard` around an out-of-range access behaves
 * byte-for-byte identically on every substrate.  Before this existed the VM
 * silently fabricated a value (-1 for bytevector-u8-ref, () for vector-ref,
 * 0 for string-ref/tensor-ref) and kept running.
 *
 * Pushes nothing: control transfers to the innermost handler, or the
 * unhandled-exception path flags vm->error.  Callers must `break` immediately.
 */
static void vm_raise_error_msg_with_irritants(VM* vm, const char* msg,
                                              Value irritants) {
    vm->error = 0;
    VmError* e = vm_error_make(&vm->heap.regions, "error", msg, NULL, 0);
    if (e) vm_error_set_value_irritants(e, &irritants);
    Value exn = NIL_VAL;
    if (e) {
        int32_t ep = heap_alloc(&vm->heap);
        if (ep >= 0) {
            vm->heap.objects[ep]->type = HEAP_ERROR;
            vm->heap.objects[ep]->opaque.ptr = e;
            exn = (Value){.type = VAL_ERROR_OBJ, .as.ptr = ep};
        }
    }
    vm_dispatch_exception(vm, exn);
}

static void vm_raise_error_msg(VM* vm, const char* msg) {
    vm_raise_error_msg_with_irritants(vm, msg, NIL_VAL);
}

static void vm_push_matmul(VM* vm, VmTensor* a, VmTensor* b) {
    const int mm_tangent = vm_tensor_has_tangent(a) || vm_tensor_has_tangent(b);
    /* Try GPU first, fall through to CPU */
    VmTensor* out = vm_gpu_try_matmul(&vm->heap.regions, a, b);
    if (!out) out = vm_tensor_matmul(&vm->heap.regions, a, b);
    if (!out) { vm_raise_error_msg(vm, "tensor operation: invalid shape or allocation limit"); return; }
    out->dtype = vm_tensor_promote_dtype(a, b);
    if (mm_tangent) {
        /* d(AB) = dA B + A dB */
        VmRegionStack* rs = &vm->heap.regions;
        VmTensor* ta = vm_tensor_tangent_of(vm, a, "matmul");
        VmTensor* tb = ta ? vm_tensor_tangent_of(vm, b, "matmul") : NULL;
        if (!ta || !tb) return;
        VmTensor* l = vm_tensor_matmul(rs, ta, b);
        VmTensor* r = vm_tensor_matmul(rs, a, tb);
        VmTensor* tout = (l && r) ? vm_tensor_add(rs, l, r) : NULL;
        if (!tout || !vm_tensor_attach_tangent(vm, out, tout)) {
            vm_raise_error_msg(vm, "matmul: could not propagate the derivative");
            return;
        }
    }
    VM_PUSH_TENSOR(vm, out);
}

/** @brief The capability gate at a VM sink.
 *
 * Consults the one process-wide capability policy (lib/core/capability_policy.cpp,
 * the same store the native runtime reads) and, when the policy does not grant
 * @p capability, raises a catchable VM error naming the capability and the
 * operation. Returns 1 when the caller must not proceed, 0 when it may.
 *
 * With no policy installed this is a single allow query that always permits,
 * so a program that installs no policy reaches the sink exactly as before.
 *
 * @param capability Capability the sink requires, e.g. "subprocess".
 * @param operation  Operation named in the error, e.g. "process-spawn".
 * @return 1 if the operation was refused (an error has been raised); else 0.
 */
static int vm_capability_denied(VM* vm, const char* capability, const char* operation) {
    if (eshkol_capability_require(capability)) return 0;
    char message[192];
    snprintf(message, sizeof(message), "capability denied: %s (%s)",
             capability, operation ? operation : "");
    vm_raise_error_msg(vm, message);
    return 1;
}
typedef int64_t (*VmSqliteOpenFn)(const char*);
typedef void (*VmSqliteCloseFn)(int64_t);
typedef int64_t (*VmSqlitePrepareFn)(int64_t, const char*);
typedef int (*VmSqliteHandleFn)(int64_t);
typedef void (*VmSqliteVoidHandleFn)(int64_t);
typedef int (*VmSqliteBindTextFn)(int64_t, int, const char*);
typedef int (*VmSqliteBindIntFn)(int64_t, int, int64_t);
typedef int (*VmSqliteBindDoubleFn)(int64_t, int, double);
typedef int (*VmSqliteBindNullFn)(int64_t, int);
typedef int (*VmSqliteCopyColumnFn)(int64_t, int, char*, size_t);
typedef int64_t (*VmSqliteColumnI64Fn)(int64_t, int);
typedef int (*VmSqliteColumnIntFn)(int64_t, int);
typedef double (*VmSqliteColumnDoubleFn)(int64_t, int);
typedef int (*VmSqliteCopyErrorFn)(int64_t, char*, size_t);

static int vm_sqlite_pop_i64(VM* vm, const char* who, int64_t* result) {
    Value value = vm_pop(vm);
    if (value.type == VAL_INT) { *result = value.as.i; return 1; }
    if (value.type == VAL_BIGNUM && is_valid_heap_ptr(vm, value.as.ptr)) {
        VmBignum* b = (VmBignum*)vm->heap.objects[value.as.ptr]->opaque.ptr;
        int overflow = 0;
        int64_t integer = b ? bignum_to_int64(b, &overflow) : 0;
        if (b && !overflow) { *result = integer; return 1; }
    }
    char msg[160]; snprintf(msg, sizeof(msg), "%s: expected exact signed 64-bit integer", who);
    vm_raise_error_msg(vm, msg); return 0;
}

static int vm_sqlite_pop_i32(VM* vm, const char* who, int* result) {
    int64_t value;
    if (!vm_sqlite_pop_i64(vm, who, &value)) return 0;
    if (value < INT32_MIN || value > INT32_MAX) {
        char msg[160]; snprintf(msg, sizeof(msg), "%s: integer outside signed 32-bit range", who);
        vm_raise_error_msg(vm, msg); return 0;
    }
    *result = (int)value; return 1;
}

static int vm_sqlite_pop_string(VM* vm, const char* who, VmString** result) {
    Value value = vm_pop(vm);
    VmString* string = vm_value_as_string(vm, value);
    if (!string || !string->data) {
        char msg[160]; snprintf(msg, sizeof(msg), "%s: expected a string", who);
        vm_raise_error_msg(vm, msg); return 0;
    }
    *result = string; return 1;
}

/* agent.sqlite's established C ABI obtains text byte length from an Eshkol
 * object header immediately before the char pointer. Native tagged strings
 * have that header; VM VmString::data is a plain arena buffer. Copy only for
 * this synchronous SQLITE_TRANSIENT bind and synthesize the same header so
 * embedded NULs and multibyte UTF-8 retain their exact byte length without
 * changing the shared 21-function C ABI. */
typedef struct {
    uint8_t subtype;
    uint8_t flags;
    uint16_t ref_count;
    uint32_t size;
} VmSqliteStringHeader;
_Static_assert(sizeof(VmSqliteStringHeader) == 8, "native Eshkol string header ABI changed");

static char* vm_sqlite_header_string_copy(const VmString* string) {
    if (!string || !string->data || string->byte_len < 0 ||
        (uint64_t)string->byte_len >= UINT32_MAX ||
        (uint64_t)string->byte_len > SIZE_MAX - sizeof(VmSqliteStringHeader) - 1)
        return NULL;
    const size_t byte_len = (size_t)string->byte_len;
    VmSqliteStringHeader* header = (VmSqliteStringHeader*)malloc(
        sizeof(*header) + byte_len + 1);
    if (!header) return NULL;
    header->subtype = 1; /* HEAP_SUBTYPE_STRING in inc/eshkol/eshkol.h */
    header->flags = 0;
    header->ref_count = 0;
    header->size = (uint32_t)(byte_len + 1);
    char* data = (char*)(header + 1);
    if (byte_len) memcpy(data, string->data, byte_len);
    data[byte_len] = '\0';
    return data;
}

static int vm_sqlite_pop_double(VM* vm, const char* who, double* result) {
    Value value = vm_pop(vm);
    if (value.type != VAL_INT && value.type != VAL_FLOAT && value.type != VAL_RATIONAL &&
        value.type != VAL_BIGNUM) {
        char msg[160]; snprintf(msg, sizeof(msg), "%s: expected a real number", who);
        vm_raise_error_msg(vm, msg); return 0;
    }
    *result = as_number_vm(vm, value); return 1;
}

static int vm_sqlite_store_buffer(VM* vm, Value target, const char* bytes, size_t length) {
    if (!vm_value_as_string(vm, target) || !is_valid_heap_ptr(vm, target.as.ptr)) return 0;
    /* SQLite writes into a temporary `make-string` buffer. Replace its
     * backing value with a fresh UTF-8-aware VmString after the C call, so
     * byte counts from SQLite never leave stale codepoint metadata behind. */
    VmString* updated = vm_string_new(&vm->heap.regions, bytes, (int64_t)length);
    if (!updated) return 0;
    vm->heap.objects[target.as.ptr]->opaque.ptr = updated;
    return 1;
}

static const char* vm_sqlite_extern_symbol(int fid) {
    static const char* const symbols[] = {
        "eshkol_sqlite_open", "eshkol_sqlite_close", "eshkol_sqlite_exec",
        "eshkol_sqlite_prepare", "eshkol_sqlite_step", "eshkol_sqlite_reset",
        "eshkol_sqlite_finalize", "eshkol_sqlite_bind_text", "eshkol_sqlite_bind_int",
        "eshkol_sqlite_bind_double", "eshkol_sqlite_bind_null", "eshkol_sqlite_column_text",
        "eshkol_sqlite_column_bytes", "eshkol_sqlite_column_int", "eshkol_sqlite_column_double",
        "eshkol_sqlite_column_count", "eshkol_sqlite_column_name", "eshkol_sqlite_column_type",
        "eshkol_sqlite_last_error", "eshkol_sqlite_last_insert_rowid", "eshkol_sqlite_changes"
    };
    int index = fid - VM_NATIVE_SQLITE_BASE;
    return index >= 0 && index < (int)(sizeof(symbols) / sizeof(symbols[0]))
        ? symbols[index] : NULL;
}

/* Container boundary for the accessor family (SW-221), the VM twin of
 * TaggedValueCodegen::requireContainer. An accessor reads its operand by the
 * container's layout, so it must first establish that the operand IS that
 * container. The accessors used to test for their own type and answer a
 * fabricated value for anything else: (vector-ref (list 1 2 3) 0) answered
 * (), (vector-length (list 1 2 3)) 0, (string-ref (list 1 2) 0) the NUL
 * character. Returns 1 when @p v is one of the @p accepted kinds; otherwise
 * raises a catchable error "<who>: expected <expected>" and returns 0, and the
 * caller must return WITHOUT pushing (the raise restored the handler's stack). */
enum {
    VM_CONTAINER_VECTOR     = 1u << 0,
    VM_CONTAINER_TENSOR     = 1u << 1,
    VM_CONTAINER_STRING     = 1u << 2,
    VM_CONTAINER_BYTEVECTOR = 1u << 3,
};
static int vm_require_container(VM* vm, Value v, unsigned accepted,
                                const char* who, const char* expected) {
    int ok = 0;
    if ((accepted & VM_CONTAINER_VECTOR) && v.type == VAL_VECTOR) ok = 1;
    if ((accepted & VM_CONTAINER_TENSOR) && v.type == VAL_TENSOR) ok = 1;
    if ((accepted & VM_CONTAINER_STRING) && v.type == VAL_STRING) ok = 1;
    if ((accepted & VM_CONTAINER_BYTEVECTOR) && is_heap_type(vm, v, HEAP_BYTEVECTOR)) ok = 1;
    if (ok) return 1;
    char msg[160];
    snprintf(msg, sizeof(msg), "%s: expected %s", who, expected);
    vm_raise_error_msg(vm, msg);
    return 0;
}

/* The accessor implementations shared with the inline opcodes (vm_ops.c). */
static void vm_exec_vec_ref(VM* vm);
static void vm_exec_vec_set(VM* vm);
static void vm_exec_vec_len(VM* vm);
static void vm_exec_str_ref(VM* vm);
static void vm_exec_str_len(VM* vm);

/*
 * Shared int64 bit twiddling for arithmetic-shift / bit-shift-left /
 * bit-shift-right.  The shift amount is clamped to [0, 63] exactly like the
 * native codegen (llvm_codegen.cpp emitArithmeticShiftTagged), so an
 * out-of-word-width count can neither invoke C shift UB nor diverge between
 * substrates.  The left shift goes through uint64_t for the same reason.
 */
static int64_t vm_arith_shift_i64(int64_t val, int64_t count) {
    if (count >= 0) {
        if (count > 63) count = 63;
        return (int64_t)((uint64_t)val << count);
    }
    int64_t amt = -count;
    if (amt > 63) amt = 63;
    return val >> amt;   /* arithmetic (sign-propagating) right shift */
}

/*
 * Population count for `(popcount n)` / `(bit-count n)`, matching
 * codegenPopcount(): the number of 1 bits for val >= 0, and the
 * width-independent R6RS `bitwise-bit-count` convention -1 - popcount(~val)
 * for val < 0 (Eshkol models a negative integer as an infinite
 * two's-complement bit string).  Portable SWAR — no compiler builtins.
 */
/*
 * Push `(arithmetic-shift a count)` — the shared body of arithmetic-shift,
 * bit-shift-left and bit-shift-right — promoting to the exact bignum domain
 * whenever int64 cannot hold the answer, so the VM matches the native
 * codegen's emitArithmeticShiftTagged() (and the documented
 * `(arithmetic-shift 1 64) => 18446744073709551616`).
 *
 * A bignum operand always takes the exact path; an int64 operand takes it only
 * when a left shift would overflow.  Right shifts of an int64 are always exact
 * on the fast path.
 */
static void vm_push_shift_exact(VM* vm, Value a, int64_t count) {
    if (a.type != VAL_BIGNUM) {
        int64_t val = (int64_t)as_number(a);
        if (count < 0) {                       /* right shift: always exact */
            vm_push(vm, INT_VAL(vm_arith_shift_i64(val, count)));
            return;
        }
        if (val == 0) { vm_push(vm, INT_VAL(0)); return; }
        if (count <= 62) {
            int64_t shifted = (int64_t)((uint64_t)val << count);
            if ((shifted >> count) == val) {   /* no bits lost */
                vm_push(vm, INT_VAL(shifted));
                return;
            }
        }
        /* Left shift overflows int64 — fall through to the exact path. */
    }

    VmBignum* ab = vm_coerce_bignum(vm, a);
    if (!ab) { vm->error = 1; return; }
    VmBignum* r = (count >= 0)
        ? bignum_shift_left(&vm->heap.regions, ab, (int)count)
        : bignum_shift_right(&vm->heap.regions, ab, (int)(-count));
    vm_push_bignum_norm(vm, r);
}

static int64_t vm_popcount_i64(int64_t val) {
    uint64_t v = (uint64_t)(val < 0 ? ~val : val);
    v = v - ((v >> 1) & 0x5555555555555555ULL);
    v = (v & 0x3333333333333333ULL) + ((v >> 2) & 0x3333333333333333ULL);
    v = (v + (v >> 4)) & 0x0F0F0F0F0F0F0F0FULL;
    int64_t bits = (int64_t)((v * 0x0101010101010101ULL) >> 56);
    return val < 0 ? -1 - bits : bits;
}

/* R7RS delay-force trampoline.  Both ordinary and delay-force evaluations
 * join the VM-wide intrusive chain so exceptions and continuations can roll
 * them back in O(1) auxiliary memory.  Successful delay-force chains are
 * path-compressed to the final value. */
static Value vm_force_promise_value(VM* vm, Value initial) {
    const Value mark = vm->promise_eval_head;
    Value current = initial;
    Value final = initial;

    for (;;) {
        VmVector* promise = NULL;
        if (!vm_is_promise_value(vm, current, &promise)) {
            final = current;
            break;
        }

        const int state = vm_promise_state(promise);
        if (state == 1) {
            final = promise->items[2];
            break;
        }
        if (state == 3 || state == 4) {
            fprintf(stderr, "ERROR: re-entrant force of an evaluating promise\n");
            vm->error = 1;
            final = NIL_VAL;
            break;
        }
        if (state != 0 && state != 2) {
            fprintf(stderr, "ERROR: invalid promise state %d\n", state);
            vm->error = 1;
            final = NIL_VAL;
            break;
        }

        Value thunk = promise->items[1];
        if (thunk.type != VAL_CLOSURE) {
            fprintf(stderr, "ERROR: unforced promise has no callable thunk\n");
            vm->error = 1;
            final = NIL_VAL;
            break;
        }

        if (!vm_promise_eval_begin(vm, current, state)) {
            final = NIL_VAL;
            break;
        }
        Value result = vm_call_closure_from_native(vm, thunk, NULL, 0);
        if (vm->error) {
            final = NIL_VAL;
            break;
        }

        if (state == 0) {
            if (!vm_promise_eval_commit_one(vm, current, result)) {
                final = NIL_VAL;
                break;
            }
            final = result;
            break;
        }

        current = result;
    }

    if (!vm->error) {
        (void)vm_promise_eval_commit_to(vm, mark, final);
    } else {
        vm_promise_eval_unwind_to(vm, mark);
    }
    return final;
}

/**
 * @brief Task #113 — complex-operand dispatch for the scalar math builtins.
 *
 * The unary math opcodes all reduce their operand with `as_number()`, which
 * answers 0 for a VAL_COMPLEX: `(sqrt (make-rectangular -1.0 0.0))` computed
 * sqrt(0) and printed 0, `(exp z)` printed 1. Silently wrong on every complex
 * input. This routes the complex case to the shared transcendental core
 * (<eshkol/core/complex_math.h>) that the native back end also calls, so both
 * engines return the same bits.
 *
 * @param vm Interpreter state.
 * @param a Already-popped operand.
 * @param fid Native call id of the math builtin.
 * @return 1 when @p a was complex and a result (or a fatal error) has been
 *         pushed/recorded; 0 when the caller must handle @p a itself.
 */
/* ── The complex/derivative boundary (ADR-0025) ──
 *
 * The VM's forward carrier is a first-order dual. A real value entering a
 * complex operation is lifted here, and only here: a dual becomes a complex
 * with a tangent in its real part, so the derivative survives. Taylor towers
 * remain attached to the component carrier; the separate hyper-dual lane is
 * still rejected rather than being read as its primal. */
static int vm_real_with_tangent(VM* vm, Value v, double* primal, double* tangent, const char* who) {
    *tangent = 0.0;
    if (v.type == VAL_HYPER_DUAL) {
        char msg[200];
        snprintf(msg, sizeof msg, "%s: a second-order derivative cannot pass through a complex number on the VM; use the native backend", who);
        vm_raise_error_msg(vm, msg);
        return 0;
    }
    if (v.type == VAL_DUAL) {
        VmDual d = vm_dual_operand(vm, v);
        /* A tower or level carries its perturbations in coefficients a
         * (primal, tangent) pair cannot hold: reading it here would be a
         * silently wrong derivative. Callers that can take a carrier take it
         * before reaching this point. */
        if (d.kind != VM_DUAL_KIND_SCALAR) {
            char msg[200];
            snprintf(msg, sizeof msg, "%s: a higher-order or nested derivative cannot pass through this operation on the VM", who);
            vm_raise_error_msg(vm, msg);
            return 0;
        }
        *primal = d.primal;
        *tangent = d.tangent;
        return 1;
    }
    /* SW-199: as_number() knows only the immediate tags and read an exact
     * rational part as 0. */
    *primal = as_number_vm(vm, v);
    return 1;
}

static int vm_complex_operand(VM* vm, Value v, VmComplex* out, const char* who) {
    memset(out, 0, sizeof *out);
    if (v.type == VAL_COMPLEX) {
        *out = *(VmComplex*)vm->heap.objects[v.as.ptr]->opaque.ptr;
        return 1;
    }
    if (v.type == VAL_DUAL && v.as.ptr >= 0 && is_valid_heap_ptr(vm, v.as.ptr)) {
        /* ADR-0025/0027: a real carrier of any kind becomes the real part,
         * whole. */
        VmDual* d = (VmDual*)vm->heap.objects[v.as.ptr]->opaque.ptr;
        if (d) {
            out->creal = d;
            out->real = as_number_vm(vm, v);
            out->dreal = d->kind == VM_DUAL_KIND_SCALAR ? d->tangent : 0.0;
            return 1;
        }
    }
    return vm_real_with_tangent(vm, v, &out->real, &out->dreal, who);
}

/** @brief A real operand as a carrier for the carrier-aware real functions:
 *         a dual is itself, a number a scalar constant. */
static VmDual* vm_real_carrier(VM* vm, Value v) {
    return vm_ad_point_carrier(vm, v);
}

/* A real result with a tangent is a dual; without one, a plain float. */
static Value vm_real_result(VM* vm, double value, double tangent) {
    return tangent != 0.0 ? vm_make_dual_val(vm, value, tangent) : FLOAT_VAL(value);
}

/* A real elementary function f with derivative fp at x, applied to a real
 * operand that may carry a first-order tangent: pushes f(x), with tangent
 * fp(x) dx when one is present. The one rule for every real function the VM
 * has no dual kernel for, so none of them reads a dual as its primal. */
static void vm_push_real_unary(VM* vm, Value a, double (*f)(double), double (*fp)(double), const char* who,
                               VmDual* (*carrier_fn)(VmRegionStack*, const VmDual*, int), int carrier_op) {
    if (vm->active_tape) {
        int input_slot = vm->sp;
        if (a.type == VAL_DUAL || a.type == VAL_HYPER_DUAL || a.type == VAL_COMPLEX ||
            (input_slot >= 0 && input_slot < STACK_SIZE && vm->ad_node_map[input_slot] >= 0)) {
            char message[192];
            snprintf(message, sizeof(message),
                "reverse-gradient: %s is unsupported for tracked real scalars on the VM", who);
            vm_raise_error_msg(vm, message);
            return;
        }
        if (input_slot >= 0 && input_slot < STACK_SIZE) vm->ad_node_map[input_slot] = -1;
    }
    double x, dx;
    if (a.type == VAL_DUAL && carrier_fn) {
        /* Any carrier kind: the function's own carrier rule (ADR-0027). */
        VmDual* r = carrier_fn(&vm->heap.regions, vm_real_carrier(vm, a), carrier_op);
        if (!r) { vm_raise_error_msg(vm, "carrier allocation failed"); return; }
        vm_push(vm, vm_ad_coeff_value(vm, r));
        return;
    }
    if (!vm_real_with_tangent(vm, a, &x, &dx, who)) return;
    vm_push(vm, vm_real_result(vm, f(x), dx != 0.0 ? fp(x) * dx : 0.0));
}


/* ── asinh acosh atanh log2 log10 exp2 cbrt square (SW-220) ──
 * First-class VM values, on every number kind. A plain real takes the libm
 * function, so its value is bit-identical to native; a carrier (dual, tower,
 * level) or a complex number is composed from the VM's own log / sqrt / exp
 * and arithmetic, which already carry every derivative order and the complex
 * principal branches. */
static void vm_op_arith(VM* vm, char op);
static void vm_dispatch_native(VM* vm, int fid);
static Value vm_math_bin(VM* vm, Value a, Value b, char op) {
    vm_push(vm, a); vm_push(vm, b); vm_op_arith(vm, op);
    return vm->error ? NIL_VAL : vm_pop(vm);
}
static Value vm_math_un(VM* vm, Value a, int fid) {
    vm_push(vm, a); vm_dispatch_native(vm, fid);
    return vm->error ? NIL_VAL : vm_pop(vm);
}
enum { VM_MX_ASINH, VM_MX_ACOSH, VM_MX_ATANH, VM_MX_LOG2, VM_MX_LOG10,
       VM_MX_EXP2, VM_MX_CBRT, VM_MX_SQUARE };
static void vm_math_ext(VM* vm, Value a, int which) {
    if (which == VM_MX_SQUARE) { vm_push(vm, vm_math_bin(vm, a, a, '*')); return; }
    if (vm->active_tape && vm->sp >= 0 && vm->sp < STACK_SIZE &&
        vm->ad_node_map[vm->sp] >= 0) {
        vm->ad_node_map[vm->sp] = -1;
        vm_raise_error_msg(vm, "reverse-gradient: this math operator is unsupported for tracked real scalars on the VM");
        return;
    }
    if (vm->active_tape && vm->sp >= 0 && vm->sp < STACK_SIZE)
        vm->ad_node_map[vm->sp] = -1;
    int carrier = a.type == VAL_DUAL || a.type == VAL_COMPLEX || a.type == VAL_HYPER_DUAL;
    if (!carrier) {
        double x = as_number_vm(vm, a), r = 0.0;
        VmRational* e = vm_exact_rational_of(vm, a);
        /* An exact argument whose value is exact stays exact, as on native:
         * exp2 of an exact integer, log2/log10 of an exact power, cbrt of an
         * exact cube. */
        if (e && !e->is_big && e->denom == 1) {
            int64_t n = e->num;
            if (which == VM_MX_EXP2 && n >= 0 && n < 63) { vm_push(vm, INT_VAL((int64_t)1 << n)); return; }
            if (which == VM_MX_EXP2 && n < 0 && n > -63) {
                Value q = vm_exact_rational_val(vm, vm_rational_make(vm_active_arena(&vm->heap.regions), 1, (int64_t)1 << -n));
                if (q.type != VAL_NIL) { vm_push(vm, q); return; }
            }
            if ((which == VM_MX_LOG2 || which == VM_MX_LOG10) && n > 0) {
                int64_t b = which == VM_MX_LOG2 ? 2 : 10, m = n, k = 0;
                while (m % b == 0) { m /= b; k++; }
                if (m == 1) { vm_push(vm, INT_VAL(k)); return; }
            }
        }
        if (which == VM_MX_CBRT && e) {
            VmDual* c = vm_dual_cbrt(&vm->heap.regions, vm_ad_point_carrier(vm, a));
            vm_push(vm, vm_ad_coeff_value(vm, c));
            return;
        }
        switch (which) {
            case VM_MX_ASINH: r = asinh(x); break;
            case VM_MX_ACOSH: r = acosh(x); break;
            case VM_MX_ATANH: r = atanh(x); break;
            case VM_MX_LOG2:  r = log2(x); break;
            case VM_MX_LOG10: r = log10(x); break;
            case VM_MX_EXP2:  r = exp2(x); break;
            default:          r = cbrt(x); break;
        }
        vm_push(vm, FLOAT_VAL(r));
        return;
    }
    if (a.type == VAL_DUAL) {
        /* A real carrier: the function's own carrier rule. */
        VmRegionStack* rs = &vm->heap.regions;
        VmDual* d = vm_ad_point_carrier(vm, a);
        VmDual* c = NULL;
        switch (which) {
            case VM_MX_ASINH: c = vm_dual_inverse_trig(rs, d, 4); break;
            case VM_MX_ACOSH: c = vm_dual_inverse_trig(rs, d, 5); break;
            case VM_MX_ATANH: c = vm_dual_inverse_trig(rs, d, 3); break;
            case VM_MX_CBRT:  c = vm_dual_cbrt(rs, d); break;
            default: break;
        }
        if (c) { vm_push(vm, vm_ad_coeff_value(vm, c)); return; }
    }
    Value one = FLOAT_VAL(1.0), r = NIL_VAL;
    switch (which) {
    case VM_MX_ASINH:   /* log(x + sqrt(x^2 + 1)) */
        r = vm_math_un(vm, vm_math_bin(vm, a, vm_math_un(vm,
                vm_math_bin(vm, vm_math_bin(vm, a, a, '*'), one, '+'), 25), '+'), 24);
        break;
    case VM_MX_ACOSH:   /* log(x + sqrt(x - 1) sqrt(x + 1)) */
        r = vm_math_un(vm, vm_math_bin(vm, a, vm_math_bin(vm,
                vm_math_un(vm, vm_math_bin(vm, a, one, '-'), 25),
                vm_math_un(vm, vm_math_bin(vm, a, one, '+'), 25), '*'), '+'), 24);
        break;
    case VM_MX_ATANH:   /* (log(1 + x) - log(1 - x)) / 2 */
        r = vm_math_bin(vm, vm_math_bin(vm,
                vm_math_un(vm, vm_math_bin(vm, one, a, '+'), 24),
                vm_math_un(vm, vm_math_bin(vm, one, a, '-'), 24), '-'), FLOAT_VAL(2.0), '/');
        break;
    case VM_MX_LOG2:
        r = vm_math_bin(vm, vm_math_un(vm, a, 24), FLOAT_VAL(log(2.0)), '/');
        break;
    case VM_MX_LOG10:
        r = vm_math_bin(vm, vm_math_un(vm, a, 24), FLOAT_VAL(log(10.0)), '/');
        break;
    case VM_MX_EXP2:
        r = vm_math_un(vm, vm_math_bin(vm, a, FLOAT_VAL(log(2.0)), '*'), 23);
        break;
    default:            /* cbrt: exp(log(x) / 3) on a complex; real carriers
                         * keep the real cube root of a negative value */
        r = vm_math_un(vm, vm_math_bin(vm, vm_math_un(vm, a, 24), FLOAT_VAL(3.0), '/'), 23);
        break;
    }
    if (!vm->error) vm_push(vm, r);
}

static double vm_d_atan(double x)  { return 1.0 / (1.0 + x * x); }
static double vm_d_asin(double x)  { return 1.0 / sqrt(1.0 - x * x); }
static double vm_d_acos(double x)  { return -1.0 / sqrt(1.0 - x * x); }
static double vm_d_sinh(double x)  { return cosh(x); }
static VmDual* vm_dual_hyperbolic(VmRegionStack* rs, const VmDual* a, int sinh_op) {
    return sinh_op ? vm_dual_sinh(rs, a) : vm_dual_cosh(rs, a);
}
static double vm_d_cosh(double x)  { return sinh(x); }

/* Push a complex result, or raise the operation's no-derivative message. */
static void vm_push_complex_result(VM* vm, VmComplex* result) {
    if (vm->heap.regions.dual_error) {
        const char* msg = vm->heap.regions.dual_error;
        vm->heap.regions.dual_error = NULL;
        vm_raise_error_msg(vm, msg);
        return;
    }
    if (!result) {
        if (vm->heap.regions.complex_error) {
            const char* msg = vm->heap.regions.complex_error;
            vm->heap.regions.complex_error = NULL;
            vm_raise_error_msg(vm, msg);
        } else {
            vm->error = 1;
        }
        return;
    }
    int32_t ptr = heap_alloc(&vm->heap);
    if (ptr < 0) { vm->error = 1; return; }
    vm->heap.objects[ptr]->type = HEAP_COMPLEX;
    vm->heap.objects[ptr]->opaque.ptr = result;
    vm_push(vm, (Value){.type = VAL_COMPLEX, .as.ptr = ptr});
}

static Value vm_complex_value(VM* vm, VmComplex* result) {
    if (!result) return NIL_VAL;
    int32_t ptr = heap_alloc(&vm->heap);
    if (ptr < 0) { vm->error = 1; return NIL_VAL; }
    vm->heap.objects[ptr]->type = HEAP_COMPLEX;
    vm->heap.objects[ptr]->opaque.ptr = result;
    return (Value){.type = VAL_COMPLEX, .as.ptr = ptr};
}

static int vm_math_complex_dispatch(VM* vm, Value a, int fid) {
    VmComplex z;
    VmComplex* result = NULL;
    int32_t ptr;
    if (vm->active_tape && a.type == VAL_COMPLEX) {
        if (vm->sp >= 0 && vm->sp < STACK_SIZE) vm->ad_node_map[vm->sp] = -1;
        vm_raise_error_msg(vm, "reverse-gradient: complex operations are unsupported on the VM");
        return 1;
    }
    if (a.type != VAL_COMPLEX) return 0;
    z = *(VmComplex*)vm->heap.objects[a.as.ptr]->opaque.ptr;
    switch (fid) {
        case 20:  result = vm_complex_sin (&vm->heap.regions, &z); break;
        case 21:  result = vm_complex_cos (&vm->heap.regions, &z); break;
        case 22:  result = vm_complex_tan (&vm->heap.regions, &z); break;
        case 23:  result = vm_complex_exp (&vm->heap.regions, &z); break;
        case 24:  result = vm_complex_log (&vm->heap.regions, &z); break;
        case 25:  result = vm_complex_sqrt(&vm->heap.regions, &z); break;
        case 29:  result = vm_complex_asin(&vm->heap.regions, &z); break;
        case 30:  result = vm_complex_acos(&vm->heap.regions, &z); break;
        case 31:  result = vm_complex_atan(&vm->heap.regions, &z); break;
        case 720: result = vm_complex_cosh(&vm->heap.regions, &z); break;
        case 721: result = vm_complex_sinh(&vm->heap.regions, &z); break;
        case 722: result = vm_complex_tanh(&vm->heap.regions, &z); break;
        default: return 0;
    }
    (void)ptr;
    vm_push_complex_result(vm, result);
    return 1;
}

/* Build a packed string/symbol when the compiler supplied the exact pack
 * count in the native-call id.  The old ids 100/101 are still handled by the
 * legacy stack scan below so previously serialized ESKB remains readable. */
static void vm_dispatch_packed_literal(VM* vm, int n_packs, int symbol) {
    int len_pos;
    int64_t slen64;
    int slen;
    char* buf;
    VmString* s;
    int32_t ptr;

    if (!vm || n_packs < 0 || n_packs > ESHKOL_VM_PACKED_LITERAL_MAX_PACKS ||
        vm->sp <= n_packs) {
        if (vm) vm->error = 1;
        return;
    }
    len_pos = vm->sp - n_packs - 1;
    if (vm->stack[len_pos].type != VAL_INT) {
        vm->error = 1;
        return;
    }
    slen64 = vm->stack[len_pos].as.i;
    if (slen64 < 0 || slen64 > ESHKOL_VM_PACKED_STRING_MAX_BYTES ||
        (slen64 + 7) / 8 != n_packs) {
        vm->error = 1;
        return;
    }
    slen = (int)slen64;
    buf = (char*)malloc((size_t)slen + 1);
    if (!buf) {
        vm->error = 1;
        return;
    }
    for (int p = n_packs - 1; p >= 0; p--) {
        Value pack_v = vm_pop(vm);
        if (pack_v.type != VAL_INT) {
            free(buf);
            vm->error = 1;
            return;
        }
        uint64_t pack = (uint64_t)pack_v.as.i;
        for (int b = 0; b < 8 && p * 8 + b < slen; b++)
            buf[p * 8 + b] = (char)((pack >> (b * 8)) & 0xFFu);
    }
    vm_pop(vm); /* length */
    buf[slen] = 0;
    s = vm_string_new(&vm->heap.regions, buf, slen);
    free(buf);
    if (!s) {
        vm->error = 1;
        return;
    }
    ptr = heap_alloc(&vm->heap);
    if (ptr < 0) {
        vm->error = 1;
        return;
    }
    vm->heap.objects[ptr]->type = HEAP_STRING;
    vm->heap.objects[ptr]->opaque.ptr = s;
    vm_push(vm, (Value){.type = symbol ? VAL_SYMBOL : VAL_STRING, .as.ptr = ptr});
}

/**
 * @brief Task #113 — R7RS real-to-complex promotion for `sqrt` and `log`.
 *
 * The square root (and natural log) of a NEGATIVE EXACT real is not a real
 * number: docs/reference/language/numeric-tower.md documents
 * `(display (sqrt -1))` printing `+i`, and the native back end has promoted
 * since the numeric tower landed. The VM answered NaN, so the two engines
 * disagreed on a documented example.
 *
 * Promotion is exactness-aware, exactly as on the native side: an INEXACT
 * negative keeps IEEE semantics (NaN for sqrt, -inf for log), so the
 * documented floating-point behaviour and the infinity/NaN suite are
 * untouched.
 *
 * @param vm Interpreter state.
 * @param a Already-popped operand.
 * @param is_sqrt Non-zero for `sqrt`, zero for `log`.
 * @return 1 when a promoted complex result has been pushed.
 */
static int vm_math_promote_negative(VM* vm, Value a, int is_sqrt) {
    double x, re, im;
    VmComplex* z;
    int32_t ptr;
    if (a.type != VAL_INT && a.type != VAL_BIGNUM && a.type != VAL_RATIONAL) return 0;
    x = as_number_vm(vm, a);
    if (!(x < 0.0)) return 0;
    if (is_sqrt) { re = 0.0; im = sqrt(-x); }
    else         { re = log(-x); im = 3.14159265358979323846; }
    z = vm_complex_new(&vm->heap.regions, re, im);
    if (!z) { vm->error = 1; return 1; }
    ptr = heap_alloc(&vm->heap);
    if (ptr < 0) { vm->error = 1; return 1; }
    vm->heap.objects[ptr]->type = HEAP_COMPLEX;
    vm->heap.objects[ptr]->opaque.ptr = z;
    vm_push(vm, (Value){.type = VAL_COMPLEX, .as.ptr = ptr});
    return 1;
}

/**
 * @brief Was this operand OMITTED by the caller?
 *
 * ESHKOL_ABSENT_ARG. A builtin whose BUILTINS[] row declares a caller minimum
 * below its opcode's operand count has DOCUMENTED OPTIONAL parameters —
 * `(substring s 1)`, `(read-line)`, `(make-vector 3)` are legal calls that the
 * native engine has always accepted. The VM's builtin bodies load a fixed
 * number of operands, so the call site fills the omitted slots with the VM's
 * unspecified value (OP_VOID) rather than leaving them unwritten, and the op
 * below applies the DOCUMENTED DEFAULT for whichever of its parameters came
 * back absent.
 *
 * A source expression never evaluates to VAL_VOID, so an op cannot mistake a
 * real argument for an omitted one. The default belongs here and nowhere else:
 * `substring`'s missing `end` is the string's length, `make-vector`'s missing
 * fill is 0, `read-line`'s missing port is the current input — facts only the
 * operation knows, which is why lowering a row's minimum without teaching its
 * op the default would turn a refused call into a wrong answer.
 *
 * @see BuiltinDef and vm_builtin_row_min_arity() in lib/backend/eshkol_vm.c
 * @see scripts/gen_builtin_min_arity.py, which derives the minima
 */
static inline int vm_native_absent(Value v) { return v.type == VAL_VOID; }

/**
 * @brief Render @p n to its R7RS exact/inexact external representation as a
 *        heap VmString — shared by `number->string` (native calls 563/569)
 *        and print_value_mode()'s VAL_RATIONAL/VAL_BIGNUM display cases, so
 *        a bignum integer or a bignum-backed rational formats identically
 *        (and exactly) through either path off one bignum_to_string() call
 *        per limb array, rather than two independent formatters.
 *
 *        Before this, `number->string` routed every value through
 *        as_number() (VAL_INT/FLOAT/CHAR only — a double 0.0 default for
 *        anything else) and then a plain-double formatter, so
 *        `(number->string (/ (expt 7 30) (expt 11 25)))`, an exact
 *        bignum-backed rational, printed "0" (SW-157).
 */
static VmString* vm_number_value_to_string(VM* vm, Value n) {
    VmRegionStack* rs = &vm->heap.regions;
    if (n.type == VAL_RATIONAL || n.type == VAL_BIGNUM) {
        HeapObject* obj = is_valid_heap_ptr(vm, n.as.ptr) ? vm->heap.objects[n.as.ptr] : NULL;
        if (obj && obj->opaque.ptr) {
            if (n.type == VAL_BIGNUM) {
                char* s = bignum_to_string(rs, (const VmBignum*)obj->opaque.ptr);
                if (s) return vm_string_from_cstr(rs, s);
            } else {
                VmRational* r = (VmRational*)obj->opaque.ptr;
                if (r->is_big) {
                    char* ns = bignum_to_string(rs, r->big_num);
                    char* ds = bignum_to_string(rs, r->big_den);
                    if (ns && ds) {
                        size_t nl = strlen(ns), dl = strlen(ds);
                        char* buf = (char*)vm_alloc(rs, nl + 1 + dl + 1);
                        if (buf) {
                            memcpy(buf, ns, nl);
                            buf[nl] = '/';
                            memcpy(buf + nl + 1, ds, dl);
                            buf[nl + 1 + dl] = 0;
                            return vm_string_from_cstr(rs, buf);
                        }
                    }
                } else {
                    char buf[48];
                    if (r->denom == 1) snprintf(buf, sizeof(buf), "%lld", (long long)r->num);
                    else snprintf(buf, sizeof(buf), "%lld/%lld", (long long)r->num, (long long)r->denom);
                    return vm_string_from_cstr(rs, buf);
                }
            }
        }
        /* Heap object missing/malformed: fall through to the double path
         * below so the call still answers rather than crashing. */
    }
    return vm_number_to_string(rs, as_number_vm(vm, n));
}

static int vm_ad_reject_untraced_input(VM* vm, int slot, const char* operation) {
    if (!vm || !vm->active_tape || slot < 0 || slot >= STACK_SIZE) return 0;
    int node = vm->ad_node_map[slot];
    if (node == -1) { vm->ad_node_map[slot] = -1; return 0; }
    vm->ad_node_map[slot] = -1;
    char message[192];
    snprintf(message, sizeof(message),
        "reverse-gradient: %s is unsupported for tracked real scalars on the VM", operation);
    vm_raise_error_msg(vm, message);
    return 1;
}


/* Checkpoint digests use the VM's existing portable SHA-256 implementation.
 * Entropy keeps the native core CSPRNG; a WASM host without that facility
 * raises instead of substituting deterministic or weak random data. */
#if !defined(__EMSCRIPTEN__)
extern int eshkol_random_bytes(char*, size_t);
extern int eshkol_random_hex(char*, size_t);
#endif

static void vm_dispatch_content_extern(VM* vm, int fid) {
    int64_t capacity;
    if (!vm_sqlite_pop_i64(vm, "content extern output size", &capacity)) return;
    Value target = vm_pop(vm);
    VmString* output = vm_value_as_string(vm, target);
    if (!output || !output->data || capacity < 0 || capacity > output->byte_len) {
        vm_raise_error_msg(vm, "content extern: output size exceeds string buffer");
        return;
    }
    int output_length = output->byte_len;
    if (fid == VM_NATIVE_RANDOM_BYTES_EXTERN || fid == VM_NATIVE_RANDOM_HEX_EXTERN) {
        if (fid == VM_NATIVE_RANDOM_HEX_EXTERN && capacity >= output_length) {
            vm_raise_error_msg(vm, "random-hex-raw: buffer needs room for terminator");
            return;
        }
#if defined(__EMSCRIPTEN__)
        vm_raise_error_msg(vm, "secure random extern is unavailable on this VM host");
        return;
#else
        char* buffer = (char*)malloc((size_t)output_length + 1);
        if (!buffer) { vm_raise_error_msg(vm, "content extern: output allocation failed"); return; }
        memcpy(buffer, output->data, (size_t)output_length + 1);
        int rc = fid == VM_NATIVE_RANDOM_BYTES_EXTERN
            ? eshkol_random_bytes(buffer, (size_t)capacity)
            : eshkol_random_hex(buffer, (size_t)capacity);
        if (rc == 0 && !vm_sqlite_store_buffer(vm, target, buffer, (size_t)output_length)) {
            free(buffer); vm_raise_error_msg(vm, "content extern: output update failed"); return;
        }
        free(buffer); vm_push(vm, INT_VAL(rc)); return;
#endif
    }

    int64_t data_length, key_length = 0;
    VmString *data, *key = NULL;
    if (!vm_sqlite_pop_i64(vm, "content extern data size", &data_length) ||
        !vm_sqlite_pop_string(vm, "content extern data", &data)) return;
    if (data_length < 0 || data_length > data->byte_len) {
        vm_raise_error_msg(vm, "content extern: data size exceeds string"); return;
    }
    if (fid == VM_NATIVE_HMAC_SHA256_EXTERN) {
        if (!vm_sqlite_pop_i64(vm, "content extern key size", &key_length) ||
            !vm_sqlite_pop_string(vm, "content extern key", &key)) return;
        if (key_length < 0 || key_length > key->byte_len) {
            vm_raise_error_msg(vm, "content extern: key size exceeds string"); return;
        }
    }
    if (capacity < 65) { vm_push(vm, INT_VAL(-1)); return; }
    unsigned char digest[32];
    VmSha256 hash;
    if (key) {
        unsigned char block[64] = {0}, inner[32], pad[64];
        if (key_length > 64) {
            vm_sha256_init(&hash);
            vm_sha256_update(&hash, (const unsigned char*)key->data, (size_t)key_length);
            vm_sha256_final(&hash, block);
        } else memcpy(block, key->data, (size_t)key_length);
        for (int i = 0; i < 64; ++i) pad[i] = block[i] ^ 0x36;
        vm_sha256_init(&hash); vm_sha256_update(&hash, pad, sizeof(pad));
        vm_sha256_update(&hash, (const unsigned char*)data->data, (size_t)data_length);
        vm_sha256_final(&hash, inner);
        for (int i = 0; i < 64; ++i) pad[i] = block[i] ^ 0x5c;
        vm_sha256_init(&hash); vm_sha256_update(&hash, pad, sizeof(pad));
        vm_sha256_update(&hash, inner, sizeof(inner)); vm_sha256_final(&hash, digest);
    } else {
        vm_sha256_init(&hash);
        vm_sha256_update(&hash, (const unsigned char*)data->data, (size_t)data_length);
        vm_sha256_final(&hash, digest);
    }
    char* buffer = (char*)malloc((size_t)output_length + 1);
    if (!buffer) { vm_raise_error_msg(vm, "content extern: output allocation failed"); return; }
    memcpy(buffer, output->data, (size_t)output_length + 1);
    static const char hex[] = "0123456789abcdef";
    for (int i = 0; i < 32; ++i) {
        buffer[2*i] = hex[digest[i] >> 4]; buffer[2*i+1] = hex[digest[i] & 15];
    }
    buffer[64] = 0;
    int ok = vm_sqlite_store_buffer(vm, target, buffer, (size_t)output_length);
    free(buffer);
    if (!ok) { vm_raise_error_msg(vm, "content extern: output update failed"); return; }
    vm_push(vm, INT_VAL(0));
}

static void vm_dispatch_sqlite_extern(VM* vm, int fid) {
    const char* missing = "SQLite extern is unavailable on this VM host";
    switch (fid) {
    case VM_NATIVE_SQLITE_OPEN: {
        Value v = vm_pop(vm); VmString* s = vm_value_as_string(vm, v);
        VmSqliteOpenFn fn = (VmSqliteOpenFn)(uintptr_t)vm_runtime_symbol("eshkol_sqlite_open");
        if (!fn) { vm_raise_error_msg(vm, missing); break; }
        if (!s || !s->data) { vm_raise_error_msg(vm, "sqlite-open-raw: expected string"); break; }
        vm_push(vm, INT_VAL(fn(s->data))); break;
    }
    case VM_NATIVE_SQLITE_CLOSE:
    case VM_NATIVE_SQLITE_FINALIZE: {
        int64_t h; if (!vm_sqlite_pop_i64(vm, "SQLite close/finalize", &h)) break;
        if (fid == VM_NATIVE_SQLITE_CLOSE) {
            VmSqliteCloseFn fn = (VmSqliteCloseFn)(uintptr_t)vm_runtime_symbol("eshkol_sqlite_close");
            if (!fn) { vm_raise_error_msg(vm, missing); break; } fn(h);
        } else {
            VmSqliteVoidHandleFn fn = (VmSqliteVoidHandleFn)(uintptr_t)vm_runtime_symbol("eshkol_sqlite_finalize");
            if (!fn) { vm_raise_error_msg(vm, missing); break; } fn(h);
        }
        vm_push(vm, (Value){.type = VAL_VOID, .as.i = 0}); break;
    }
    case VM_NATIVE_SQLITE_EXEC:
    case VM_NATIVE_SQLITE_PREPARE: {
        VmString* sql; int64_t h;
        if (!vm_sqlite_pop_string(vm, "SQLite SQL", &sql) || !vm_sqlite_pop_i64(vm, "SQLite SQL", &h)) break;
        if (fid == VM_NATIVE_SQLITE_EXEC) {
            VmSqliteExecFn fn = (VmSqliteExecFn)(uintptr_t)vm_runtime_symbol("eshkol_sqlite_exec");
            if (!fn) { vm_raise_error_msg(vm, missing); break; } vm_push(vm, INT_VAL(fn(h, sql->data)));
        } else {
            VmSqlitePrepareFn fn = (VmSqlitePrepareFn)(uintptr_t)vm_runtime_symbol("eshkol_sqlite_prepare");
            if (!fn) { vm_raise_error_msg(vm, missing); break; } vm_push(vm, INT_VAL(fn(h, sql->data)));
        }
        break;
    }
    case VM_NATIVE_SQLITE_STEP:
    case VM_NATIVE_SQLITE_RESET:
    case VM_NATIVE_SQLITE_COLUMN_COUNT:
    case VM_NATIVE_SQLITE_CHANGES: {
        int64_t h; if (!vm_sqlite_pop_i64(vm, "SQLite handle operation", &h)) break;
        const char* name = fid == VM_NATIVE_SQLITE_STEP ? "eshkol_sqlite_step" :
            fid == VM_NATIVE_SQLITE_RESET ? "eshkol_sqlite_reset" :
            fid == VM_NATIVE_SQLITE_COLUMN_COUNT ? "eshkol_sqlite_column_count" : "eshkol_sqlite_changes";
        VmSqliteHandleFn fn = (VmSqliteHandleFn)(uintptr_t)vm_runtime_symbol(name);
        if (!fn) { vm_raise_error_msg(vm, missing); break; } vm_push(vm, INT_VAL(fn(h))); break;
    }
    case VM_NATIVE_SQLITE_BIND_TEXT: {
        VmString* text; int i; int64_t h;
        if (!vm_sqlite_pop_string(vm, "sqlite-bind-text-raw", &text) || !vm_sqlite_pop_i32(vm, "sqlite-bind-text-raw", &i) || !vm_sqlite_pop_i64(vm, "sqlite-bind-text-raw", &h)) break;
        VmSqliteBindTextFn fn = (VmSqliteBindTextFn)(uintptr_t)vm_runtime_symbol("eshkol_sqlite_bind_text");
        if (!fn) { vm_raise_error_msg(vm, missing); break; }
        char* tagged_text = vm_sqlite_header_string_copy(text);
        if (!tagged_text) { vm_raise_error_msg(vm, "sqlite-bind-text-raw: text allocation failed"); break; }
        int rc = fn(h, i, tagged_text);
        free((VmSqliteStringHeader*)tagged_text - 1);
        vm_push(vm, INT_VAL(rc)); break;
    }
    case VM_NATIVE_SQLITE_BIND_INT: {
        int64_t v, h; int i;
        if (!vm_sqlite_pop_i64(vm, "sqlite-bind-int-raw", &v) || !vm_sqlite_pop_i32(vm, "sqlite-bind-int-raw", &i) || !vm_sqlite_pop_i64(vm, "sqlite-bind-int-raw", &h)) break;
        VmSqliteBindIntFn fn = (VmSqliteBindIntFn)(uintptr_t)vm_runtime_symbol("eshkol_sqlite_bind_int");
        if (!fn) { vm_raise_error_msg(vm, missing); break; } vm_push(vm, INT_VAL(fn(h, i, v))); break;
    }
    case VM_NATIVE_SQLITE_BIND_DOUBLE: {
        double v; int i; int64_t h;
        if (!vm_sqlite_pop_double(vm, "sqlite-bind-double-raw", &v) || !vm_sqlite_pop_i32(vm, "sqlite-bind-double-raw", &i) || !vm_sqlite_pop_i64(vm, "sqlite-bind-double-raw", &h)) break;
        VmSqliteBindDoubleFn fn = (VmSqliteBindDoubleFn)(uintptr_t)vm_runtime_symbol("eshkol_sqlite_bind_double");
        if (!fn) { vm_raise_error_msg(vm, missing); break; } vm_push(vm, INT_VAL(fn(h, i, v))); break;
    }
    case VM_NATIVE_SQLITE_BIND_NULL: {
        int i; int64_t h;
        if (!vm_sqlite_pop_i32(vm, "sqlite-bind-null-raw", &i) || !vm_sqlite_pop_i64(vm, "sqlite-bind-null-raw", &h)) break;
        VmSqliteBindNullFn fn = (VmSqliteBindNullFn)(uintptr_t)vm_runtime_symbol("eshkol_sqlite_bind_null");
        if (!fn) { vm_raise_error_msg(vm, missing); break; } vm_push(vm, INT_VAL(fn(h, i))); break;
    }
    case VM_NATIVE_SQLITE_COLUMN_TEXT:
    case VM_NATIVE_SQLITE_COLUMN_NAME:
    case VM_NATIVE_SQLITE_LAST_ERROR: {
        int64_t cap; if (!vm_sqlite_pop_i64(vm, "SQLite output capacity", &cap)) break;
        Value target = vm_pop(vm); int index = 0; int64_t h = 0;
        if (fid != VM_NATIVE_SQLITE_LAST_ERROR && (!vm_sqlite_pop_i32(vm, "SQLite column index", &index) || !vm_sqlite_pop_i64(vm, "SQLite column handle", &h))) break;
        if (fid == VM_NATIVE_SQLITE_LAST_ERROR && !vm_sqlite_pop_i64(vm, "sqlite-last-error-raw", &h)) break;
        VmString* old = vm_value_as_string(vm, target);
        if (!old || cap <= 0 || (uint64_t)cap > (uint64_t)old->byte_len || (uint64_t)cap > SIZE_MAX) { vm_raise_error_msg(vm, "SQLite output capacity exceeds Scheme buffer"); break; }
        char* buf = (char*)calloc((size_t)cap, 1); if (!buf) { vm_raise_error_msg(vm, "SQLite output allocation failed"); break; }
        int n = -1;
        if (fid == VM_NATIVE_SQLITE_COLUMN_TEXT) { VmSqliteCopyColumnFn fn = (VmSqliteCopyColumnFn)(uintptr_t)vm_runtime_symbol("eshkol_sqlite_column_text"); if (fn) n = fn(h,index,buf,(size_t)cap); }
        else if (fid == VM_NATIVE_SQLITE_COLUMN_NAME) { VmSqliteCopyColumnFn fn = (VmSqliteCopyColumnFn)(uintptr_t)vm_runtime_symbol("eshkol_sqlite_column_name"); if (fn) n = fn(h,index,buf,(size_t)cap); }
        else { VmSqliteCopyErrorFn fn = (VmSqliteCopyErrorFn)(uintptr_t)vm_runtime_symbol("eshkol_sqlite_last_error"); if (fn) n = fn(h,buf,(size_t)cap); }
        if (n < 0 && !vm_runtime_symbol(fid == VM_NATIVE_SQLITE_COLUMN_TEXT ? "eshkol_sqlite_column_text" : fid == VM_NATIVE_SQLITE_COLUMN_NAME ? "eshkol_sqlite_column_name" : "eshkol_sqlite_last_error")) { free(buf); vm_raise_error_msg(vm, missing); break; }
        if (n >= 0 && (uint64_t)n < (uint64_t)cap && !vm_sqlite_store_buffer(vm,target,buf,(size_t)n)) { free(buf); vm_raise_error_msg(vm,"SQLite output string update failed"); break; }
        free(buf); vm_push(vm, INT_VAL(n)); break;
    }
    case VM_NATIVE_SQLITE_COLUMN_BYTES:
    case VM_NATIVE_SQLITE_COLUMN_INT:
    case VM_NATIVE_SQLITE_COLUMN_DOUBLE:
    case VM_NATIVE_SQLITE_COLUMN_TYPE: {
        int i; int64_t h;
        if (!vm_sqlite_pop_i32(vm, "SQLite column access", &i) || !vm_sqlite_pop_i64(vm, "SQLite column access", &h)) break;
        if (fid == VM_NATIVE_SQLITE_COLUMN_DOUBLE) { VmSqliteColumnDoubleFn fn = (VmSqliteColumnDoubleFn)(uintptr_t)vm_runtime_symbol("eshkol_sqlite_column_double"); if (!fn) { vm_raise_error_msg(vm,missing); break; } vm_push(vm,FLOAT_VAL(fn(h,i))); }
        else if (fid == VM_NATIVE_SQLITE_COLUMN_TYPE) { VmSqliteColumnIntFn fn = (VmSqliteColumnIntFn)(uintptr_t)vm_runtime_symbol("eshkol_sqlite_column_type"); if (!fn) { vm_raise_error_msg(vm,missing); break; } vm_push(vm,INT_VAL(fn(h,i))); }
        else { const char* n = fid == VM_NATIVE_SQLITE_COLUMN_BYTES ? "eshkol_sqlite_column_bytes" : "eshkol_sqlite_column_int"; VmSqliteColumnI64Fn fn = (VmSqliteColumnI64Fn)(uintptr_t)vm_runtime_symbol(n); if (!fn) { vm_raise_error_msg(vm,missing); break; } vm_push(vm,INT_VAL(fn(h,i))); }
        break;
    }
    case VM_NATIVE_SQLITE_LAST_INSERT_ROWID: {
        int64_t h; if (!vm_sqlite_pop_i64(vm, "sqlite-last-insert-rowid-raw", &h)) break;
        typedef int64_t (*Fn)(int64_t); Fn fn = (Fn)(uintptr_t)vm_runtime_symbol("eshkol_sqlite_last_insert_rowid");
        if (!fn) { vm_raise_error_msg(vm,missing); break; } vm_push(vm,INT_VAL(fn(h))); break;
    }
    default: vm_raise_error_msg(vm, "unknown SQLite VM extern"); break;
    }
}

#include "vm_char_string_ext.c"
#include "vm_host_ext.c"
#include "vm_ml_ext.c"
#include "vm_dnc_ext.c"

static void vm_dispatch_native(VM* vm, int fid) {
    if (vm_embed_native_gate(vm, fid)) return;
    if (vm_dispatch_coroutine(vm, fid) || vm_eval_env_ext_dispatch(vm, fid)) return;
    vm_timers_poll_due(vm);
    if (vm->native_policy == ESHKOL_VM_NATIVE_POLICY_HOST_ONLY &&
        ESHKOL_VM_IS_PACKED_LITERAL_FID(fid)) {
        fprintf(stderr, "VM native policy rejected packed literal fid %d\n", fid);
        vm->error = 1;
        return;
    }
    if (fid >= ESHKOL_VM_PACKED_STRING_FID_BASE &&
        fid < ESHKOL_VM_PACKED_STRING_FID_LIMIT) {
        vm_dispatch_packed_literal(
            vm, fid - ESHKOL_VM_PACKED_STRING_FID_BASE, 0);
        return;
    }
    if (fid >= ESHKOL_VM_PACKED_SYMBOL_FID_BASE &&
        fid < ESHKOL_VM_PACKED_SYMBOL_FID_LIMIT) {
        vm_dispatch_packed_literal(
            vm, fid - ESHKOL_VM_PACKED_SYMBOL_FID_BASE, 1);
        return;
    }
    if (fid >= ESHKOL_VM_HOST_NATIVE_BASE) {
        int slot = fid - ESHKOL_VM_HOST_NATIVE_BASE;
        if (slot >= 0 && slot < g_host_native_count && g_host_natives[slot]) {
            if (g_host_natives[slot](vm) != 0) vm->error = 1;
        } else {
            vm->error = 1;
        }
        return;
    }
    if (fid >= VM_NATIVE_SHA256_EXTERN && fid <= VM_NATIVE_RANDOM_HEX_EXTERN) {
        if (vm->native_policy == ESHKOL_VM_NATIVE_POLICY_HOST_ONLY) {
            fprintf(stderr, "VM native policy rejected content extern fid %d\n", fid);
            vm->error = 1;
            return;
        }
        vm_dispatch_content_extern(vm, fid);
        return;
    }
    if (fid >= VM_NATIVE_SQLITE_BASE && fid <= VM_NATIVE_SQLITE_CHANGES) {
        if (vm->native_policy == ESHKOL_VM_NATIVE_POLICY_HOST_ONLY &&
            vm_runtime_symbol(vm_sqlite_extern_symbol(fid))) {
            fprintf(stderr, "VM native policy rejected desktop native fid %d\n", fid);
            vm->error = 1;
            return;
        }
        /* On WASM and other hosts without the linked SQLite backend,
         * vm_runtime_symbol() is NULL and the typed helper raises a catchable
         * unsupported condition instead of invoking a missing-link stub. */
        vm_dispatch_sqlite_extern(vm, fid);
        return;
    }
    if (vm->native_policy == ESHKOL_VM_NATIVE_POLICY_HOST_ONLY) {
        fprintf(stderr, "VM native policy rejected desktop native fid %d\n", fid);
        vm->error = 1;
        return;
    }
    if (vm_host_dispatch(vm, fid)) return;
    switch (fid) {
    /* ══════════════════════════════════════════════════════════════════════
     * Math functions (20-35)
     * ══════════════════════════════════════════════════════════════════════ */

    /* Reverse-mode AD tracing for the transcendental unary ops: when a tape
     * is active and the operand slot is tracked, record the matching tape node
     * (ad_sin/ad_cos/...) and map the result slot to it, so a closure run under
     * `gradient` differentiates through sin/cos/exp/log/sqrt on the one tape.
     * The plain-double forward value the VM already computes matches the tape
     * node's stored value (same libm call), keeping VM/native output aligned. */
#define VM_AD_TRACE_UNARY(vm, in_node, tape_fn, is_dual) do { \
    if ((vm)->active_tape && (vm)->sp > 0) { \
        if (is_dual) { \
            (vm)->ad_node_map[(vm)->sp - 1] = -1; \
            vm_raise_error_msg((vm), "reverse-gradient: dual carriers are unsupported on the VM"); \
        } else { \
            int _node = ((in_node) != -1) \
                ? tape_fn((AdTape*)(vm)->active_tape, (in_node)) : -1; \
            if ((in_node) >= 0 && _node < 0) { \
                (vm)->ad_node_map[(vm)->sp - 1] = -1; \
                vm_raise_error_msg((vm), "reverse-gradient: tape allocation failed"); \
            } else (vm)->ad_node_map[(vm)->sp - 1] = _node; \
        } \
    } \
} while (0)
    case 20: { int _in = (vm->active_tape && vm->sp>0) ? vm->ad_node_map[vm->sp-1] : -1; Value a = vm_pop(vm); if (vm_math_complex_dispatch(vm, a, 20)) break; int _d = (a.type==VAL_DUAL); if (_d) { vm_push(vm,a); vm_dispatch_native(vm,377); } else vm_push(vm, FLOAT_VAL(sin(as_number(a)))); VM_AD_TRACE_UNARY(vm, _in, ad_sin, _d); break; }
    case 21: { int _in = (vm->active_tape && vm->sp>0) ? vm->ad_node_map[vm->sp-1] : -1; Value a = vm_pop(vm); if (vm_math_complex_dispatch(vm, a, 21)) break; int _d = (a.type==VAL_DUAL); if (_d) { vm_push(vm,a); vm_dispatch_native(vm,378); } else vm_push(vm, FLOAT_VAL(cos(as_number(a)))); VM_AD_TRACE_UNARY(vm, _in, ad_cos, _d); break; }
    case 22: { if (vm_ad_reject_untraced_input(vm, vm->sp - 1, "tan")) break; Value a = vm_pop(vm); if (vm_math_complex_dispatch(vm, a, 22)) break; if (a.type==VAL_DUAL) { /* tan = sin/cos */ vm_push(vm,a); vm_dispatch_native(vm,377); Value s=vm_pop(vm); vm_push(vm,a); vm_dispatch_native(vm,378); Value c=vm_pop(vm); vm_push(vm,s); vm_push(vm,c); vm_dispatch_native(vm,376); } else vm_push(vm, FLOAT_VAL(tan(as_number(a)))); break; }
    case 23: { int _in = (vm->active_tape && vm->sp>0) ? vm->ad_node_map[vm->sp-1] : -1; Value a = vm_pop(vm); if (vm_math_complex_dispatch(vm, a, 23)) break; int _d = (a.type==VAL_DUAL); if (_d) { vm_push(vm,a); vm_dispatch_native(vm,379); } else vm_push(vm, FLOAT_VAL(exp(as_number(a)))); VM_AD_TRACE_UNARY(vm, _in, ad_exp, _d); break; }
    /* MS-05 follow-on: both this case and sqrt (25) directly below share the
     * R7RS 6.2.6 negative-exact -> complex promotion architecture (see
     * vm_math_promote_negative's doc comment) and, before this fix, also
     * shared its bug: the non-negative fallback called the heap-blind
     * as_number() rather than as_number_vm(), so `(log 1/2)` (or any
     * non-promoted exact rational/bignum operand) read as_number()'s
     * default 0.0 and answered `log(0.0)` = -inf instead of log(0.5) —
     * caught by exact_roots_test.esk's VM lane exercising the sibling sqrt
     * case with the identical operand shape. */
    case 24: { int _in = (vm->active_tape && vm->sp>0) ? vm->ad_node_map[vm->sp-1] : -1; Value a = vm_pop(vm); if (vm_math_complex_dispatch(vm, a, 24)) break; if (vm_math_promote_negative(vm, a, 0)) break; int _d = (a.type==VAL_DUAL); if (_d) { vm_push(vm,a); vm_dispatch_native(vm,380); } else vm_push(vm, FLOAT_VAL(log(as_number_vm(vm, a)))); VM_AD_TRACE_UNARY(vm, _in, ad_log, _d); break; }
    case 25: { int _in = (vm->active_tape && vm->sp>0) ? vm->ad_node_map[vm->sp-1] : -1; Value a = vm_pop(vm); if (vm_math_complex_dispatch(vm, a, 25)) break; if (vm_math_promote_negative(vm, a, 1)) break;
        /* MS-05 / SW-167: R7RS 6.2.6 exact sqrt -- `a` is non-negative here
         * (a negative exact operand already promoted to complex above). */
        if ((a.type==VAL_INT || a.type==VAL_BIGNUM || a.type==VAL_RATIONAL) && vm_exact_sqrt(vm, a)) {
            VM_AD_TRACE_UNARY(vm, _in, ad_sqrt, 0); break;
        }
        /* as_number_vm, not as_number: an exact rational/bignum operand
         * that reaches here (no exact root -- e.g. (sqrt 1/2)) must still
         * convert through its heap payload, not read the heap-blind
         * as_number()'s default 0.0 (see case 24's comment above). */
        int _d = (a.type==VAL_DUAL); if (_d) { vm_push(vm,a); vm_dispatch_native(vm,381); } else vm_push(vm, FLOAT_VAL(sqrt(as_number_vm(vm, a)))); VM_AD_TRACE_UNARY(vm, _in, ad_sqrt, _d); break; }
    /* floor/ceiling/round preserve exactness: (floor 2.5) is the INEXACT 2.0,
     * not the exact 2 — the integral result shape must not decide the tag. */
    /* SW-29: floor/ceiling/truncate/round of an EXACT operand must stay exact.
     * These went through as_number_vm() unconditionally, so a rational came
     * back as an inexact double — and a bignum-backed one lost every digit past
     * the 53rd. An exact integer is already its own floor/ceiling/truncation/
     * rounding, and a ratnum routes to the exact rational natives (342-345),
     * which compute in the bignum domain. Only a genuinely inexact operand
     * takes the double path. */
    case 26: { if (vm_ad_reject_untraced_input(vm, vm->sp - 1, "floor")) break; Value a = vm_pop(vm);
        if (vm_tag_is_exact_number(a) && a.type != VAL_RATIONAL) { vm_push(vm, a); break; }
        if (a.type == VAL_RATIONAL) { vm_push(vm, a); vm_dispatch_native(vm, 342); break; }
        vm_push(vm, number_val_contagious1(a, floor(as_number_vm(vm,a)))); break; }
    case 27: { if (vm_ad_reject_untraced_input(vm, vm->sp - 1, "ceiling")) break; Value a = vm_pop(vm);
        if (vm_tag_is_exact_number(a) && a.type != VAL_RATIONAL) { vm_push(vm, a); break; }
        if (a.type == VAL_RATIONAL) { vm_push(vm, a); vm_dispatch_native(vm, 343); break; }
        vm_push(vm, number_val_contagious1(a, ceil(as_number_vm(vm,a)))); break; }
    case 28: { if (vm_ad_reject_untraced_input(vm, vm->sp - 1, "round")) break; Value a = vm_pop(vm);
        if (vm_tag_is_exact_number(a) && a.type != VAL_RATIONAL) { vm_push(vm, a); break; }
        if (a.type == VAL_RATIONAL) { vm_push(vm, a); vm_dispatch_native(vm, 345); break; }
        vm_push(vm, number_val_contagious1(a, vm_round_half_even(as_number_vm(vm,a)))); break; }
    /* SW-29: `truncate` had NO implementation at all — the BUILTINS table bound
     * it to native id 190, which no case handled, so every call warned
     * "unhandled native call ID 190" and produced the empty list. */
    case 190: { if (vm_ad_reject_untraced_input(vm, vm->sp - 1, "truncate")) break; Value a = vm_pop(vm);
        if (vm_tag_is_exact_number(a) && a.type != VAL_RATIONAL) { vm_push(vm, a); break; }
        if (a.type == VAL_RATIONAL) { vm_push(vm, a); vm_dispatch_native(vm, 344); break; }
        vm_push(vm, number_val_contagious1(a, trunc(as_number_vm(vm,a)))); break; }
    case 29: { if (vm_ad_reject_untraced_input(vm, vm->sp - 1, "asin")) break; Value a = vm_pop(vm); if (vm_math_complex_dispatch(vm, a, 29)) break; vm_push_real_unary(vm, a, asin, vm_d_asin, "asin", vm_dual_inverse_trig, 0); break; }
    case 30: { if (vm_ad_reject_untraced_input(vm, vm->sp - 1, "acos")) break; Value a = vm_pop(vm); if (vm_math_complex_dispatch(vm, a, 30)) break; vm_push_real_unary(vm, a, acos, vm_d_acos, "acos", vm_dual_inverse_trig, 1); break; }
    case 31: { if (vm_ad_reject_untraced_input(vm, vm->sp - 1, "atan")) break; Value a = vm_pop(vm); if (vm_math_complex_dispatch(vm, a, 31)) break; vm_push_real_unary(vm, a, atan, vm_d_atan, "atan", vm_dual_inverse_trig, 2); break; }
    case 32: {
        if (vm_ad_reject_untraced_input(vm, vm->sp - 2, "expt") ||
            vm_ad_reject_untraced_input(vm, vm->sp - 1, "expt")) break;
        Value b = vm_pop(vm); Value a = vm_pop(vm);
        if (a.type==VAL_DUAL||b.type==VAL_DUAL) { vm_push(vm,a); vm_push(vm,b); vm_dispatch_native(vm,382); break; }
        if ((a.type == VAL_HYPER_DUAL || b.type == VAL_HYPER_DUAL) &&
            a.type != VAL_COMPLEX && b.type != VAL_COMPLEX) {
            VmHyperDual ah = {as_number_vm(vm, a), 0, 0, 0};
            VmHyperDual bh = {as_number_vm(vm, b), 0, 0, 0};
            if (a.type == VAL_HYPER_DUAL)
                ah = *(VmHyperDual*)vm->heap.objects[a.as.ptr]->opaque.ptr;
            if (b.type == VAL_HYPER_DUAL)
                bh = *(VmHyperDual*)vm->heap.objects[b.as.ptr]->opaque.ptr;
            VmHyperDual* result = vm_hd_pow_hd(&vm->heap.regions, &ah, &bh);
            if (!result) { vm_raise_error_msg(vm, "expt: carrier allocation failed"); break; }
            VM_PUSH_HEAP_OPAQUE(vm, HEAP_HYPER_DUAL, VAL_HYPER_DUAL, result);
            break;
        }
        /* Task #113: a complex base OR exponent promotes both and takes the
         * principal a^b = exp(b log a). Without it as_number() answered 0 for
         * the complex side and (expt z 2) silently became 0^2. */
        if (a.type==VAL_COMPLEX || b.type==VAL_COMPLEX) {
            VmComplex az32 = { as_number(a), 0.0 }, bz32 = { as_number(b), 0.0 };
            VmComplex* rz32;
            int32_t pz32;
            if (a.type==VAL_COMPLEX) az32 = *(VmComplex*)vm->heap.objects[a.as.ptr]->opaque.ptr;
            if (b.type==VAL_COMPLEX) bz32 = *(VmComplex*)vm->heap.objects[b.as.ptr]->opaque.ptr;
            rz32 = vm_complex_expt(&vm->heap.regions, &az32, &bz32);
            if (!rz32) { vm->error = 1; break; }
            pz32 = heap_alloc(&vm->heap);
            if (pz32 < 0) { vm->error = 1; break; }
            vm->heap.objects[pz32]->type = HEAP_COMPLEX;
            vm->heap.objects[pz32]->opaque.ptr = rz32;
            vm_push(vm, (Value){.type = VAL_COMPLEX, .as.ptr = pz32});
            break;
        }
        /* Exact integer base with an exact integer exponent -> exact result,
         * matching the native eshkol_bignum_pow_tagged contract (this class
         * of bug was already fixed for non-negative exponents; SW-152 adds
         * the negative-exponent and rational-base cases, which previously
         * fell to pow(as_number(a), as_number(b)) — as_number() returns 0.0
         * for VAL_RATIONAL/VAL_BIGNUM (it only reads VAL_INT/VAL_FLOAT/
         * VAL_CHAR), so (expt 1/3 50) silently printed 0 and (expt 2 -2)
         * printed 0.0 instead of the exact rational 1/4. */
        if ((a.type==VAL_INT || a.type==VAL_BIGNUM) && b.type==VAL_INT) {
            VmRegionStack* bn_rs = &vm->heap.regions;
            VmBignum* base_bn = (a.type==VAL_BIGNUM)
                ? (VmBignum*)vm->heap.objects[a.as.ptr]->opaque.ptr
                : bignum_from_int64(bn_rs, a.as.i);
            /* |b.as.i|, overflow-safe even for INT64_MIN (unsigned negation). */
            uint64_t mag = (b.as.i >= 0) ? (uint64_t)b.as.i : ((uint64_t)0 - (uint64_t)b.as.i);
            VmBignum* p = base_bn ? bignum_pow(bn_rs, base_bn, mag) : NULL;
            if (p) {
                if (b.as.i >= 0) { vm_push_bignum_norm(vm, p); break; }
                /* R7RS 6.2.6: exact base ^ negative exact exponent = the
                 * exact rational 1/base^|exponent|, not an inexact double
                 * (e.g. (expt 2 -2) => 1/4). (expt 0 -n): 1/0 is undefined. */
                if (bignum_is_zero(p)) {
                    vm_raise_error_msg(vm, "expt: 0 raised to a negative power");
                    break;
                }
                vm_push_rational_norm(vm,
                    vm_rational_alloc_bn(bn_rs, bignum_from_int64(bn_rs, 1), p));
                break;
            }
        }
        /* Exact rational base with an exact integer exponent -> exact
         * rational result: numerator and denominator raised independently
         * (repeated squaring), inverted for a negative exponent. Mirrors
         * native eshkol_rational_pow_tagged, which exists precisely because
         * eshkol_bignum_pow_tagged never misreads a rational base as a
         * bignum. */
        if (a.type==VAL_RATIONAL && b.type==VAL_INT) {
            if (b.as.i == 0) { vm_push(vm, INT_VAL(1)); break; }
            VmRegionStack* rs = &vm->heap.regions;
            const VmRational* ra = (const VmRational*)vm->heap.objects[a.as.ptr]->opaque.ptr;
            uint64_t mag = (b.as.i > 0) ? (uint64_t)b.as.i : ((uint64_t)0 - (uint64_t)b.as.i);
            VmBignum* num_bn = vm_rat_num_bn(rs, ra);
            VmBignum* den_bn = vm_rat_den_bn(rs, ra);
            VmBignum* num_pow = num_bn ? bignum_pow(rs, num_bn, mag) : NULL;
            VmBignum* den_pow = den_bn ? bignum_pow(rs, den_bn, mag) : NULL;
            if (num_pow && den_pow) {
                /* A genuine VAL_RATIONAL's numerator is never 0 (that value
                 * reduces to VAL_INT 0 instead), so num_pow can't be 0 either
                 * — inverting it as a denominator never divides by zero. */
                if (b.as.i > 0) vm_push_rational_norm(vm, vm_rational_alloc_bn(rs, num_pow, den_pow));
                else vm_push_rational_norm(vm, vm_rational_alloc_bn(rs, den_pow, num_pow));
                break;
            }
        }
        /* MS-05 / SW-167: exact base ^ fractional exact rational exponent
         * -- (expt 4 1/2) => 2, (expt 8 2/3) => 4, (expt 1/27 1/3) => 1/3.
         * Falls through to the inexact pow() below when the exact root
         * doesn't exist (or the base is negative -- vm_exact_rational_pow
         * checks that itself and returns 0). */
        if ((a.type==VAL_INT || a.type==VAL_BIGNUM || a.type==VAL_RATIONAL) &&
            b.type==VAL_RATIONAL && vm_exact_rational_pow(vm, a, b)) {
            break;
        }
        vm_push(vm, FLOAT_VAL(pow(as_number_vm(vm,a), as_number_vm(vm,b)))); break; }
    /* SW-40: min/max are SELECTION operators — the result IS one of the
     * operands — so a forward-mode derivative through them must carry the
     * SELECTED operand's tangent. Native ArithmeticCodegen::min/max open with
     * exactly this arm (see their "DUAL NUMBER PATH" blocks: promote both
     * sides, compare primals, pack the chosen dual). The VM had no such arm:
     * both operands fell through to as_number_vm(), which returns a dual's
     * primal and DISCARDS its tangent, so the result came back a bare flonum
     * and every derivative through min/max read 0 while the primal stayed
     * correct. A zero derivative is the worst shape of silent-wrong for an AD
     * system: it is indistinguishable from a legitimate stationary point.
     *
     * Tie-breaking mirrors native exactly — FCmpOLE for min and FCmpOGE for
     * max both select the LEFT operand when the primals are equal, which is
     * also what the double path below does.
     *
     * The hyper-dual arm is the second-order twin (VAL_HYPER_DUAL is the VM's
     * {f,f1,f2,f12} carrier); lbl_ABS already treats the two carriers this way
     * and min/max now agree with it. */
    case 33: case 34: { if (vm_ad_reject_untraced_input(vm, vm->sp - 2, fid == 33 ? "min" : "max") ||
                            vm_ad_reject_untraced_input(vm, vm->sp - 1, fid == 33 ? "min" : "max")) break;
        Value b = vm_pop(vm); Value a = vm_pop(vm);
        const int want_max = (fid == 34);
        if (a.type == VAL_HYPER_DUAL || b.type == VAL_HYPER_DUAL) {
            VmHyperDual ah = {as_number_vm(vm,a), 0.0, 0.0, 0.0};
            VmHyperDual bh = {as_number_vm(vm,b), 0.0, 0.0, 0.0};
            if (a.type == VAL_HYPER_DUAL) ah = *(VmHyperDual*)vm->heap.objects[a.as.ptr]->opaque.ptr;
            if (b.type == VAL_HYPER_DUAL) bh = *(VmHyperDual*)vm->heap.objects[b.as.ptr]->opaque.ptr;
            const VmHyperDual* pick = want_max ? ((ah.f >= bh.f) ? &ah : &bh)
                                               : ((ah.f <= bh.f) ? &ah : &bh);
            VmHyperDual* out = vm_hd_make(&vm->heap.regions, pick->f, pick->f1, pick->f2, pick->f12);
            if (!out) { vm_push(vm, NIL_VAL); break; }
            VM_PUSH_HEAP_OPAQUE(vm, HEAP_HYPER_DUAL, VAL_HYPER_DUAL, out);
            break;
        }
        if (a.type == VAL_DUAL || b.type == VAL_DUAL) {
            VmDual* ad_ptr = a.type == VAL_DUAL
                ? (VmDual*)vm->heap.objects[a.as.ptr]->opaque.ptr : NULL;
            VmDual* bd_ptr = b.type == VAL_DUAL
                ? (VmDual*)vm->heap.objects[b.as.ptr]->opaque.ptr : NULL;
            /* A Taylor tower is a complete coefficient series. Selection
             * operators must select that original carrier, not reconstruct a
             * first-order dual and discard c[2..K]. */
            if ((ad_ptr && vm_dual_is_series(ad_ptr)) ||
                (bd_ptr && vm_dual_is_series(bd_ptr))) {
                VmRational ascratch, bscratch;
                const VmRational* ar = vm_taylor_exact_primal(vm, a, ad_ptr, &ascratch);
                const VmRational* br = vm_taylor_exact_primal(vm, b, bd_ptr, &bscratch);
                int pick_left;
                if (ar && br) {
                    int cmp = vm_rational_compare_exact_values(
                        &vm->heap.regions, ar, br);
                    pick_left = want_max ? (cmp >= 0) : (cmp <= 0);
                } else {
                    /* as_number_vm reads a carrier's primal, recursively. */
                    double ap = as_number_vm(vm, a);
                    double bp = as_number_vm(vm, b);
                    pick_left = want_max ? (ap >= bp) : (ap <= bp);
                }
                vm_push(vm, pick_left ? a : b);
                break;
            }
            VmDual ad = {as_number_vm(vm,a), 0.0};
            VmDual bd = {as_number_vm(vm,b), 0.0};
            if (a.type == VAL_DUAL) ad = *(VmDual*)vm->heap.objects[a.as.ptr]->opaque.ptr;
            if (b.type == VAL_DUAL) bd = *(VmDual*)vm->heap.objects[b.as.ptr]->opaque.ptr;
            const VmDual* pick = want_max ? ((ad.primal >= bd.primal) ? &ad : &bd)
                                          : ((ad.primal <= bd.primal) ? &ad : &bd);
            VmDual* out = vm_dual_make(&vm->heap.regions, pick->primal, pick->tangent);
            if (!out) { vm_push(vm, NIL_VAL); break; }
            VM_PUSH_HEAP_OPAQUE(vm, HEAP_DUAL, VAL_DUAL, out);
            break;
        }
        /* Exact and double paths below are MASTER's, verbatim in behaviour:
         * the both-exact ordering tier (#439, SW-32 — min/max agreeing with the
         * engine's own `<`) in front of the exact-wide tier (#432, SW-18/SW-28),
         * then the double fallback. The dual arms above sit in FRONT of all of
         * them, so the changes compose: a dual operand never reaches an exact
         * tier, and an exact operand never reaches a dual arm. */
        if (vm_tag_is_exact_number(a) && vm_tag_is_exact_number(b)) {
            int cmp = vm_bignum_compare_vals(vm,a,b);
            vm_push(vm, (want_max ? (cmp >= 0) : (cmp <= 0)) ? a : b); break; }
        if (vm_either_exact_wide(a,b)) {
            int cmp = vm_bignum_compare_vals(vm,a,b);
            vm_push(vm, (want_max ? (cmp >= 0) : (cmp <= 0)) ? a : b); break; }
        double da=as_number_vm(vm,a),db=as_number_vm(vm,b);
        vm_push(vm, number_val_contagious(a,b, want_max ? (da>db?da:db) : (da<db?da:db))); break; }
    case 35: { int call_sp = vm->sp, call_pc = vm->pc;
        int input_slot = vm->sp - 1;
        int input_node = (vm->active_tape && input_slot >= 0 && input_slot < STACK_SIZE)
            ? vm->ad_node_map[input_slot] : -1;
        Value a = vm_pop(vm);
        if (vm->active_tape && (a.type == VAL_COMPLEX || a.type == VAL_DUAL || a.type == VAL_HYPER_DUAL)) {
            vm_raise_error_msg(vm, "reverse-gradient: abs of complex/dual carriers is unsupported on the VM");
            break;
        }
        if (a.type==VAL_DUAL) { vm_push(vm,a); vm_dispatch_native(vm,383); }
        else if (a.type==VAL_RATIONAL) { vm_push(vm,a); vm_dispatch_native(vm,336); }
        else if (a.type==VAL_BIGNUM) { vm_push_bignum_norm(vm, bignum_abs_val(&vm->heap.regions, (VmBignum*)vm->heap.objects[a.as.ptr]->opaque.ptr)); }
        else vm_push(vm, number_val_contagious1(a, fabs(as_number_vm(vm,a))));
        if (!vm->error && vm->pc == call_pc && vm->sp == call_sp && vm->sp > 0)
            vm_ad_record_unary_result(vm, input_node, a, vm->sp - 1, ad_abs);
        break; }
    /* modulo, remainder, quotient — first-class closure versions */
    /* Each of the three used to `break` on a zero divisor with a bare
     * vm->error = 1 and NO message.  Combined with the VM's old exit-0 that
     * made a division by zero completely invisible: no diagnostic, no exit
     * status, and every later top-level form silently dropped.  Every fatal
     * path here now names itself on stderr. */
    case 36: { if (vm_ad_reject_untraced_input(vm, vm->sp - 2, "modulo") ||
                    vm_ad_reject_untraced_input(vm, vm->sp - 1, "modulo")) break;
        Value b = vm_pop(vm); Value a = vm_pop(vm);
        /* Inexactness is contagious, including when the exact operand is a
         * bignum or i128. Keep an integral inexact result as a float. */
        if (a.type == VAL_FLOAT || b.type == VAL_FLOAT) {
            double x = vm_division_number_to_double(vm, a);
            double y = vm_division_number_to_double(vm, b);
            if (y == 0.0) { fprintf(stderr, "MODULO BY ZERO\n"); vm->error=1; break; }
            double r = fmod(x, y);
            if (r != 0.0 && signbit(r) != signbit(y)) r += y;
            vm_push(vm, FLOAT_VAL(r)); break;
        }
        if (a.type == VAL_I128 || b.type == VAL_I128) {
            vm_push(vm, a); vm_push(vm, b); vm_dispatch_native(vm, 2119); break;
        }
        if (vm_either_bignum(a,b)) { vm_bignum_arith(vm,a,b,'m'); break; }
        int64_t ia = a.type == VAL_INT ? a.as.i : (int64_t)as_number(a);
        int64_t ib = b.type == VAL_INT ? b.as.i : (int64_t)as_number(b);
        /* `modulo` by zero is fatal for exact AND inexact operands — native
         * raises "division by zero" for both (modulo 1 0) and (modulo 1 0.0). */
        if (ib==0){ fprintf(stderr, "MODULO BY ZERO\n"); vm->error=1; break; }
        if (ia == INT64_MIN && ib == -1) { vm_push(vm, INT_VAL(0)); break; }
        int64_t r=vm_i64_remainder_nonzero(ia, ib); if(r!=0&&((r^ib)<0)) r+=ib;
        vm_push(vm, INT_VAL(r)); break; }
    case 37: { if (vm_ad_reject_untraced_input(vm, vm->sp - 2, "remainder") ||
                    vm_ad_reject_untraced_input(vm, vm->sp - 1, "remainder")) break;
        Value b = vm_pop(vm); Value a = vm_pop(vm);
        /* Native remainder treats an inexact zero divisor as fatal too. */
        if (a.type == VAL_FLOAT || b.type == VAL_FLOAT) {
            double x = vm_division_number_to_double(vm, a);
            double y = vm_division_number_to_double(vm, b);
            if (y == 0.0) { fprintf(stderr, "REMAINDER BY ZERO\n"); vm->error=1; break; }
            vm_push(vm, FLOAT_VAL(fmod(x, y))); break;
        }
        if (a.type == VAL_I128 || b.type == VAL_I128) {
            vm_push(vm, a); vm_push(vm, b); vm_dispatch_native(vm, 2107); break;
        }
        if (vm_either_bignum(a,b)) { vm_bignum_arith(vm,a,b,'r'); break; }
        int64_t ia = a.type == VAL_INT ? a.as.i : (int64_t)as_number(a);
        int64_t ib = b.type == VAL_INT ? b.as.i : (int64_t)as_number(b);
        if (ib==0){ fprintf(stderr, "REMAINDER BY ZERO\n"); vm->error=1; break; }
        if (ia == INT64_MIN && ib == -1) { vm_push(vm, INT_VAL(0)); break; }
        vm_push(vm, INT_VAL(vm_i64_remainder_nonzero(ia, ib))); break; }
    case 38: { if (vm_ad_reject_untraced_input(vm, vm->sp - 2, "quotient") ||
                    vm_ad_reject_untraced_input(vm, vm->sp - 1, "quotient")) break;
        Value b = vm_pop(vm); Value a = vm_pop(vm);
        /* `quotient` truncates toward zero and preserves inexact contagion.
         * Do the division in double so large results never pass through an
         * int64 conversion (which both wrapped and made them exact). */
        if (a.type == VAL_FLOAT || b.type == VAL_FLOAT) {
            double x = vm_division_number_to_double(vm, a);
            double y = vm_division_number_to_double(vm, b);
            if (y == 0.0) { fprintf(stderr, "DIVIDE BY ZERO\n"); vm->error=1; break; }
            vm_push(vm, FLOAT_VAL(trunc(x / y))); break;
        }
        if (a.type == VAL_I128 || b.type == VAL_I128) {
            vm_push(vm, a); vm_push(vm, b); vm_dispatch_native(vm, 2106); break;
        }
        if (vm_either_bignum(a,b)) { vm_bignum_arith(vm,a,b,'q'); break; }
        /* Exact fixnums must stay in the integer domain.  Converting them
         * through double first rounds values near INT64_MAX to 2^63; the
         * implementation-defined conversion back to int64_t then turns a
         * positive dividend into INT64_MIN.  That made quotient silently
         * return -4611686018427387904 for
         * (quotient 9223372036854775806 2). */
        if (a.type == VAL_INT && b.type == VAL_INT) {
            if (b.as.i == 0) { fprintf(stderr, "DIVIDE BY ZERO\n"); vm->error=1; break; }
            if (a.as.i == INT64_MIN && b.as.i == -1) {
                /* The exact quotient does not fit a fixnum; promote it to
                 * the VM's arbitrary-precision integer representation. */
                vm_bignum_arith(vm, a, b, 'q');
                break;
            }
            vm_push(vm, INT_VAL(a.as.i / b.as.i));
            break;
        }
        int64_t ia = a.type == VAL_INT ? a.as.i : (int64_t)as_number(a);
        int64_t ib = b.type == VAL_INT ? b.as.i : (int64_t)as_number(b);
        if (ib==0){ fprintf(stderr, "DIVIDE BY ZERO\n"); vm->error=1; break; }
        vm_push(vm, INT_VAL(ia/ib)); break; }
    case 39: { Value b = vm_pop(vm); Value a = vm_pop(vm);
        if (a.type == VAL_FLOAT || b.type == VAL_FLOAT) {
            double x = vm_division_number_to_double(vm, a);
            double y = vm_division_number_to_double(vm, b);
            if (y == 0.0) { fprintf(stderr, "FLOOR QUOTIENT BY ZERO\n"); vm->error = 1; break; }
            vm_push(vm, FLOAT_VAL(floor(x / y))); break;
        }
        if (a.type == VAL_I128 || b.type == VAL_I128) {
            int oka = 0, okb = 0;
            __int128 x = vm_coerce_i128(vm, a, &oka);
            __int128 y = vm_coerce_i128(vm, b, &okb);
            if (!oka || !okb) { fprintf(stderr, "ERROR: floor-quotient: expected integer operands\n"); vm->error = 1; break; }
            if (y == 0) { fprintf(stderr, "ERROR: floor-quotient: division by zero\n"); vm->error = 1; break; }
            vm_push_i128(vm, eshkol_i128_floor_quotient(x, y));
            break;
        }
        if (vm_either_bignum(a, b)) {
            vm_push(vm, a); vm_push(vm, b); vm_dispatch_native(vm, 36);
            Value m = vm_pop(vm);
            vm_push(vm, a); vm_push(vm, m); vm_dispatch_native(vm, 143);
            Value adjusted = vm_pop(vm);
            vm_push(vm, adjusted); vm_push(vm, b); vm_dispatch_native(vm, 38);
            break;
        }
        int64_t ia = a.type == VAL_INT ? a.as.i : (int64_t)as_number(a);
        int64_t ib = b.type == VAL_INT ? b.as.i : (int64_t)as_number(b);
        if (ib == 0) { fprintf(stderr, "FLOOR QUOTIENT BY ZERO\n"); vm->error = 1; break; }
        if (ia == INT64_MIN && ib == -1) {
            vm_bignum_arith(vm, a, b, 'q');
            break;
        }
        int64_t q = ia / ib, r = vm_i64_remainder_nonzero(ia, ib);
        if (r != 0 && ((ia < 0) != (ib < 0))) q -= 1;
        vm_push(vm, INT_VAL(q));
        break;
    }

    /* ══════════════════════════════════════════════════════════════════════
     * Predicates (40-50)
     * ══════════════════════════════════════════════════════════════════════ */
    /* SW-31: the sign and parity predicates used as_number(), which reads a
     * heap-boxed value's .as union as an int64 and answers 0.0 — so every
     * rational, bignum and i128 was reported as neither positive nor negative,
     * (zero? 1/3) answered #t, and (odd? <bignum>) was always #f. The exact
     * tags are compared through the exact comparator the ordering opcodes use;
     * only a genuinely inexact operand goes through a double.
     * These are the FIRST-CLASS routes ((map positive? xs)); the inline
     * compiled forms lower to opcodes that were already exact. */
    case 40: { Value a = vm_pop(vm);
        vm_push(vm, BOOL_VAL(vm_tag_is_exact_number(a)
            ? vm_bignum_compare_vals(vm, a, INT_VAL(0)) > 0
            : as_number_vm(vm, a) > 0)); break; }
    case 41: { Value a = vm_pop(vm);
        vm_push(vm, BOOL_VAL(vm_tag_is_exact_number(a)
            ? vm_bignum_compare_vals(vm, a, INT_VAL(0)) < 0
            : as_number_vm(vm, a) < 0)); break; }
    case 42: { Value a = vm_pop(vm); vm_push(vm, BOOL_VAL(vm_num_parity_is_odd(vm, a))); break; }
    case 43: { Value a = vm_pop(vm); vm_push(vm, BOOL_VAL(!vm_num_parity_is_odd(vm, a))); break; }
    case 44: { Value a = vm_pop(vm);
        vm_push(vm, BOOL_VAL(vm_tag_is_exact_number(a)
            ? vm_bignum_compare_vals(vm, a, INT_VAL(0)) == 0
            : as_number_vm(vm, a) == 0)); break; }
    case 45: { Value a = vm_pop(vm); vm_push(vm, BOOL_VAL(a.type == VAL_PAIR)); break; }
    case 46: { Value a = vm_pop(vm); vm_push(vm, BOOL_VAL(vm_tag_is_number(a))); break; } /* number? (SW-31) */
    case 47: { Value a = vm_pop(vm); vm_push(vm, BOOL_VAL(a.type == VAL_STRING)); break; }
    case 48: { Value a = vm_pop(vm); vm_push(vm, BOOL_VAL(a.type == VAL_BOOL)); break; }
    case 49: { Value a = vm_pop(vm); vm_push(vm, BOOL_VAL(a.type == VAL_CLOSURE)); break; }
    case 50: { Value a = vm_pop(vm); vm_push(vm, BOOL_VAL(a.type == VAL_VECTOR)); break; }

    /* ══════════════════════════════════════════════════════════════════════
     * String operations (51-56) — legacy IDs
     * ══════════════════════════════════════════════════════════════════════ */
    case 51: { /* number->string (n, radix) — radix defaults to 10 via prelude wrapper */
        Value radix_val = vm_pop(vm);
        Value a = vm_pop(vm);
        int radix = (radix_val.type == VAL_INT) ? (int)radix_val.as.i : 10;
        /* SW-157: the decimal path used to fall through to `as_number(a)` for
         * every non-VAL_INT tag, which is a double coercion that only knows
         * VAL_INT/FLOAT/CHAR and reads a rational or bignum as 0.0 — so
         * (number->string (/ (expt 7 30) (expt 11 25))), an exact
         * bignum-backed rational, printed "0". Route VAL_RATIONAL/VAL_BIGNUM
         * (and everything else) through the shared exact/inexact formatter
         * that also backs print_value_mode's display of the same tags. */
        if ((radix == 10 || radix <= 1 || radix > 36) &&
            (a.type == VAL_RATIONAL || a.type == VAL_BIGNUM)) {
            VmString* s = vm_number_value_to_string(vm, a);
            if (s) {
                int32_t ptr = heap_alloc(&vm->heap);
                if (ptr >= 0) {
                    vm->heap.objects[ptr]->type = HEAP_STRING;
                    vm->heap.objects[ptr]->opaque.ptr = s;
                    vm_push(vm, (Value){.type = VAL_STRING, .as.ptr = ptr});
                    break;
                }
            }
            vm_push(vm, NIL_VAL);
            break;
        }
        char buf[128];
        if (radix == 10 || radix <= 1 || radix > 36) {
            if (a.type == VAL_INT) snprintf(buf, sizeof(buf), "%lld", (long long)a.as.i);
            else eshkol_dtoa_shortest(buf, sizeof(buf), as_number(a));
        } else {
            int64_t n = (a.type == VAL_INT) ? a.as.i : (int64_t)as_number(a);
            if (n == 0) { buf[0] = '0'; buf[1] = '\0'; }
            else {
                static const char digits[] = "0123456789abcdefghijklmnopqrstuvwxyz";
                char tmp[128]; int pos = 0, neg = (n < 0);
                uint64_t un = neg ? (uint64_t)(-(n + 1)) + 1 : (uint64_t)n;
                while (un > 0) { tmp[pos++] = digits[un % (uint64_t)radix]; un /= (uint64_t)radix; }
                if (neg) tmp[pos++] = '-';
                for (int i = 0; i < pos; i++) buf[i] = tmp[pos - 1 - i];
                buf[pos] = '\0';
            }
        }
        VmString* s = vm_string_from_cstr(&vm->heap.regions, buf);
        if (s) {
            int32_t ptr = heap_alloc(&vm->heap);
            if (ptr >= 0) {
                vm->heap.objects[ptr]->type = HEAP_STRING;
                vm->heap.objects[ptr]->opaque.ptr = s;
                vm_push(vm, (Value){.type = VAL_STRING, .as.ptr = ptr});
                break;
            }
        }
        vm_push(vm, NIL_VAL);
        break;
    }
    case 55: { Value b = vm_pop(vm); Value a = vm_pop(vm); vm_push(vm, BOOL_VAL(as_number(a) == as_number(b))); break; }

    /* ══════════════════════════════════════════════════════════════════════
     * I/O (60-61)
     * ══════════════════════════════════════════════════════════════════════ */
    case 60: vm_newline_current(vm); vm_push(vm, (Value){.type = VAL_VOID}); break;
    case 61: { Value v = vm_pop(vm); vm_emit_current(vm, v, 0); vm_push(vm, (Value){.type = VAL_VOID}); break; }

    /* ══════════════════════════════════════════════════════════════════════
     * List/apply (70-73)
     * ══════════════════════════════════════════════════════════════════════ */
    case 70: case VM_NATIVE_APPLY_PACKED: { /* apply */
        /* Legacy 70 still consumes (procedure, final-list). New variadic
         * preambles pack after two fixed arguments and supply a third tail
         * containing any further leading operands and the final list. */
        Value packed = fid == VM_NATIVE_APPLY_PACKED ? vm_pop(vm) : NIL_VAL;
        Value args_list = vm_pop(vm);
        Value func = vm_pop(vm);
        /* Push closure below args (OP_CALL convention: closure at fp-1) */
        vm_push(vm, func);
        int argc = 0;
        int invalid_prefix = 0;
        while (packed.type == VAL_PAIR) {
            if (!is_heap_type(vm, packed, HEAP_CONS) || vm->sp >= STACK_SIZE) {
                invalid_prefix = 1;
                break;
            }
            vm_push(vm, args_list);
            argc++;
            args_list = vm->heap.objects[packed.as.ptr]->cons.car;
            packed = vm->heap.objects[packed.as.ptr]->cons.cdr;
        }
        if (vm->error) break;
        if (invalid_prefix) {
            vm_raise_error_msg(vm, "apply: invalid prefix or VM stack capacity exceeded");
            break;
        }
        if (packed.type != VAL_NIL) {
            vm_raise_error_msg(vm, "apply: invalid packed argument tail");
            break;
        }
        Value cur = args_list;
        int invalid_tail = 0;
        /* `apply` has no language-level sixteen-argument limit.  The old
         * fixed cap silently dropped the tail of a proper argument list, so
         * (apply + (list ...)) returned a plausible partial sum with exit 0.
         * Use the VM stack as the actual finite resource and fail loudly if
         * the caller asks for more arguments than this invocation can hold. */
        while (cur.type == VAL_PAIR && vm->sp < STACK_SIZE) {
            if (!is_heap_type(vm, cur, HEAP_CONS)) {
                invalid_tail = 1;
                break;
            }
            if (vm->sp >= 0 && vm->sp < STACK_SIZE)
                vm->ad_node_map[vm->sp] = vm->active_tape
                    ? heap_ad_pair_field_node(&vm->heap, cur.as.ptr, vm->ad_tape_generation, 0) : -1;
            vm_push(vm, vm->heap.objects[cur.as.ptr]->cons.car);
            cur = vm->heap.objects[cur.as.ptr]->cons.cdr;
            argc++;
        }
        if (vm->error) break;
        if (invalid_tail) {
            vm_raise_error_msg(vm, "apply: final argument must be a proper list");
            break;
        }
        if (cur.type == VAL_PAIR) {
            fprintf(stderr, "ERROR: apply: argument list exceeds VM stack capacity\n");
            vm->error = 1;
            break;
        }
        if (cur.type != VAL_NIL) {
            vm_raise_error_msg(vm, "apply: final argument must be a proper list");
            break;
        }
        /* Parameters, continuations and closures share OP_CALL's exact
         * admission/arity contract instead of bypassing it here. */
        (void)vm_enter_call(vm, argc, vm->pc);
        break;
    }
    case 71: { /* length */
        Value lst = vm_pop(vm);
        int len = 0;
        while (lst.type == VAL_PAIR) { len++; if (len > 1000000) { vm->error = 1; break; } lst = vm->heap.objects[lst.as.ptr]->cons.cdr; }
        if (vm->error) break;
        /* R7RS length takes a proper list. Any other operand (a vector,
         * tensor, string, number, or a list whose final cdr is not '())
         * raises the same catchable condition native raises. */
        if (lst.type != VAL_NIL) {
            vm_raise_error_msg(vm, "length: argument is not a proper list");
            break;
        }
        vm_push(vm, INT_VAL(len));
        break;
    }
    case 72: { /* reverse */
        Value lst = vm_pop(vm);
        Value result = NIL_VAL;
        while (lst.type == VAL_PAIR) {
            Value car = vm->heap.objects[lst.as.ptr]->cons.car;
            int32_t ptr = heap_alloc(&vm->heap);
            if (ptr < 0) { vm->error = 1; break; }
            vm->heap.objects[ptr]->type = HEAP_CONS;
            vm->heap.objects[ptr]->cons.car = car;
            vm->heap.objects[ptr]->cons.cdr = result;
            result = PAIR_VAL(ptr);
            lst = vm->heap.objects[lst.as.ptr]->cons.cdr;
        }
        vm_push(vm, result);
        break;
    }
    case 73: { /* append */
        Value b = vm_pop(vm), a = vm_pop(vm);
        if (a.type == VAL_NIL) { vm_push(vm, b); break; }
        Value rev = NIL_VAL;
        Value cur2 = a;
        while (cur2.type == VAL_PAIR) {
            int32_t p = heap_alloc(&vm->heap);
            if (p < 0) { vm->error = 1; break; }
            vm->heap.objects[p]->type = HEAP_CONS;
            vm->heap.objects[p]->cons.car = vm->heap.objects[cur2.as.ptr]->cons.car;
            vm->heap.objects[p]->cons.cdr = rev;
            rev = PAIR_VAL(p);
            cur2 = vm->heap.objects[cur2.as.ptr]->cons.cdr;
        }
        Value result2 = b;
        while (rev.type == VAL_PAIR) {
            int32_t p = heap_alloc(&vm->heap);
            if (p < 0) { vm->error = 1; break; }
            vm->heap.objects[p]->type = HEAP_CONS;
            vm->heap.objects[p]->cons.car = vm->heap.objects[rev.as.ptr]->cons.car;
            vm->heap.objects[p]->cons.cdr = result2;
            result2 = PAIR_VAL(p);
            rev = vm->heap.objects[rev.as.ptr]->cons.cdr;
        }
        vm_push(vm, result2);
        break;
    }

    /* Compound list accessors (77-106; 100-101 are reserved).  The compiler lowers call-position
     * c[ad]+r forms to the same CAR/CDR sequence.  Builtin values reach this
     * dispatcher through the preamble closure, so keep the family in one
     * path table rather than adding one implementation per spelling. */
    case 77: case 78: case 79: case 80: case 81: case 82: case 83:
    case 84: case 85: case 86: case 87: case 88: case 89: case 90:
    case 91: case 92: case 93: case 94: case 95: case 96: case 97:
    case 98: case 99: case 102: case 103: case 104: case 105: case 106: {
        static const char* const accessor_paths[107] = {
            [77] = "da",   [78] = "dd",   [79] = "aa",   [80] = "dda",  [81] = "ad",
            [82] = "aaa",  [83] = "daa",  [84] = "ada",  [85] = "aad",  [86] = "dad",
            [87] = "add",  [88] = "ddd",  [89] = "aaaa", [90] = "daaa", [91] = "adaa",
            [92] = "ddaa", [93] = "aada", [94] = "dada", [95] = "adda", [96] = "ddda",
            [97] = "aaad", [98] = "daad", [99] = "adad", [102] = "ddad", [103] = "aadd",
            [104] = "dadd", [105] = "addd", [106] = "dddd"
        };
        Value result = vm_pop(vm);
        const char* path = accessor_paths[fid];
        int raised = 0;
        for (const char* step = path; *step; step++) {
            if (result.type != VAL_PAIR) {
                vm_raise_error_msg(vm, *step == 'a'
                    ? "car: argument is not a pair"
                    : "cdr: argument is not a pair");
                raised = 1;
                break;
            }
            HeapObject* pair = vm->heap.objects[result.as.ptr];
            result = (*step == 'a') ? pair->cons.car : pair->cons.cdr;
        }
        if (!raised) vm_push(vm, result);
        break;
    }

    /* ══════════════════════════════════════════════════════════════════════
     * List search: member (137), assoc (138)
     * ══════════════════════════════════════════════════════════════════════ */
    case 137: { /* member: (member obj list) — returns sublist starting from obj, or #f */
        Value lst = vm_pop(vm), obj = vm_pop(vm);
        while (lst.type == VAL_PAIR) {
            Value car = vm->heap.objects[lst.as.ptr]->cons.car;
            if (vm_deep_equal(vm, car, obj)) {
                vm_push(vm, lst); break;
            }
            lst = vm->heap.objects[lst.as.ptr]->cons.cdr;
        }
        if (lst.type != VAL_PAIR) vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 138: { /* assoc: (assoc key alist) — returns (key . val) pair, or #f */
        Value alist = vm_pop(vm), key = vm_pop(vm);
        int found = 0;
        while (alist.type == VAL_PAIR) {
            Value pair = vm->heap.objects[alist.as.ptr]->cons.car;
            if (pair.type == VAL_PAIR) {
                Value car = vm->heap.objects[pair.as.ptr]->cons.car;
                if (vm_deep_equal(vm, car, key)) {
                    vm_push(vm, pair); found = 1; break;
                }
            }
            alist = vm->heap.objects[alist.as.ptr]->cons.cdr;
        }
        if (!found) vm_push(vm, BOOL_VAL(0));
        break;
    }

    case 139: { /* memq: (memq obj list) — identity-based search (eq?) */
        Value lst = vm_pop(vm), obj = vm_pop(vm);
        while (lst.type == VAL_PAIR) {
            Value car = vm->heap.objects[lst.as.ptr]->cons.car;
            if (vm_identity_equal(vm, car, obj)) {
                vm_push(vm, lst); break;
            }
            lst = vm->heap.objects[lst.as.ptr]->cons.cdr;
        }
        if (lst.type != VAL_PAIR) vm_push(vm, BOOL_VAL(0));
        break;
    }

    case 140: { /* vector->list: preserve element order */
        Value vec_val = vm_pop(vm);
        if (!vm_require_container(vm, vec_val, VM_CONTAINER_VECTOR, "vector->list", "a vector")) break;
        if (!is_valid_heap_ptr(vm, vec_val.as.ptr) ||
            vm->heap.objects[vec_val.as.ptr]->type != HEAP_VECTOR) {
            vm_raise_error_msg(vm, "vector->list: expected a vector");
            break;
        }
        VmVector* vec = (VmVector*)vm->heap.objects[vec_val.as.ptr]->opaque.ptr;
        Value result = NIL_VAL;
        if (vec) {
            for (int i = vec->len - 1; i >= 0; i--) {
                int32_t p = heap_alloc(&vm->heap);
                if (p < 0) { vm->error = 1; break; }
                vm->heap.objects[p]->type = HEAP_CONS;
                vm->heap.objects[p]->cons.car = vec->items[i];
                vm->heap.objects[p]->cons.cdr = result;
                result = PAIR_VAL(p);
            }
        }
        if (!vm->error) vm_push(vm, result);
        break;
    }

    case 227: { /* list->vector: (list->vector lst) → #(elts...)
                 * Native id 227: previously the name table aliased
                 * list->vector to id 139 (memq), so it silently returned #f. */
        Value lst = vm_pop(vm);
        int n = 0;
        for (Value cur = lst; cur.type == VAL_PAIR; cur = vm->heap.objects[cur.as.ptr]->cons.cdr) n++;
        int32_t p = heap_alloc(&vm->heap); if (p < 0) { vm->error = 1; break; }
        vm->heap.objects[p]->type = HEAP_VECTOR;
        VmVector* v = (VmVector*)vm_alloc(&vm->heap.regions, sizeof(VmVector));
        if (!v) { vm->error = 1; break; }
        v->len = n; v->cap = n;
        v->items = n ? (Value*)vm_alloc(&vm->heap.regions, (size_t)n * sizeof(Value)) : NULL;
        if (n && !v->items) { vm->error = 1; break; }
        int i = 0;
        for (Value cur = lst; cur.type == VAL_PAIR; cur = vm->heap.objects[cur.as.ptr]->cons.cdr)
            v->items[i++] = vm->heap.objects[cur.as.ptr]->cons.car;
        vm->heap.objects[p]->opaque.ptr = v;
        vm_push(vm, (Value){VAL_VECTOR, {.ptr = p}});
        break;
    }

    case 228: { /* char-from-int: tag an integer codepoint as a VAL_CHAR.
                 * Emitted by the compiler for #\x literals so display/char?
                 * distinguish a character from its integer code point. */
        Value a = vm_pop(vm);
        vm_push(vm, (Value){.type = VAL_CHAR, .as.i = (int64_t)as_number(a)});
        break;
    }

    /* ══════════════════════════════════════════════════════════════════════
     * Make-vector (260)
     * ══════════════════════════════════════════════════════════════════════ */
    case 260: {
        Value fill = vm_pop(vm);
        Value n_val = vm_pop(vm);
        (void)fill;
        int n = (int)as_number(n_val);
        if (n < 0) n = 0;
        if (n > 256) n = 256;
        int32_t ptr = heap_alloc(&vm->heap);
        if (ptr < 0) { vm->error = 1; break; }
        vm->heap.objects[ptr]->type = HEAP_VECTOR;
        vm_push(vm, (Value){.type = VAL_VECTOR, .as.ptr = ptr});
        break;
    }

    /* ══════════════════════════════════════════════════════════════════════
     * Complex Number Operations (300-319)
     * ══════════════════════════════════════════════════════════════════════ */
    case 300: case 301: case 302: case 303: case 304: case 305: case 306:
    case 307: case 308: case 309: case 310: case 311: case 312: case 313:
    case 314: case 315: case 316: case 317: case 318: case 319: {
        /* The complex-number family is not on the reverse tape. In
         * particular, a real-part projection after make-rectangular used to
         * look like an untracked real constant and silently report zero.
         * Refuse any operation that consumes a tracked argument, including
         * constructors, predicates, and projections. */
        if (vm->active_tape) {
            int arity = (fid == 300 || fid == 301 ||
                         (fid >= 307 && fid <= 310) || fid == 318 || fid == 319) ? 2 : 1;
            int tracked = 0;
            for (int i = 0; i < arity && vm->sp - i >= 0; ++i)
                if (vm->ad_node_map[vm->sp - i] >= 0) tracked = 1;
            if (tracked) {
                vm_raise_error_msg(vm,
                    "reverse-gradient: complex-number operations are unsupported for tracked values");
                break;
            }
        }
        if (fid == 300) { /* make-rectangular */
            Value imag = vm_pop(vm), real = vm_pop(vm);
            /* ADR-0025/0027: a derivative entering a complex number is kept,
             * whole: each part is a carrier of any kind. */
            if (real.type == VAL_DUAL || imag.type == VAL_DUAL) {
                vm_push_complex_result(vm, vm_complex_from_parts(&vm->heap.regions,
                    vm_real_carrier(vm, real), vm_real_carrier(vm, imag)));
                break;
            }
            double re, dre, im, dim;
            if (!vm_real_with_tangent(vm, real, &re, &dre, "make-rectangular") ||
                !vm_real_with_tangent(vm, imag, &im, &dim, "make-rectangular")) break;
            vm_push_complex_result(vm, vm_complex_new_d(&vm->heap.regions, re, im, dre, dim));
        } else if (fid == 301) { /* make-polar */
            /* Arguments are pushed left-to-right, so angle is on top.  This
             * must be handled before the unary complex-operation path: that
             * path used to pop angle as the magnitude and then magnitude as
             * the angle, silently constructing the wrong complex number. */
            Value angle = vm_pop(vm), magnitude = vm_pop(vm);
            if (angle.type == VAL_DUAL || magnitude.type == VAL_DUAL) {
                VmRegionStack* rs = &vm->heap.regions;
                VmDual* md = vm_real_carrier(vm, magnitude);
                VmDual* td = vm_real_carrier(vm, angle);
                VmDual* re = md && td ? vm_dual_mul(rs, md, vm_dual_cos(rs, td)) : NULL;
                VmDual* im = md && td ? vm_dual_mul(rs, md, vm_dual_sin(rs, td)) : NULL;
                vm_push_complex_result(vm, vm_complex_from_parts(rs, re, im));
                break;
            }
            double m, dm, t, dt;
            if (!vm_real_with_tangent(vm, magnitude, &m, &dm, "make-polar") ||
                !vm_real_with_tangent(vm, angle, &t, &dt, "make-polar")) break;
            /* d(m cos t) = dm cos t - m sin t dt;  d(m sin t) = dm sin t + m cos t dt */
            vm_push_complex_result(vm, vm_complex_new_d(&vm->heap.regions,
                m * cos(t), m * sin(t),
                dm * cos(t) - m * sin(t) * dt,
                dm * sin(t) + m * cos(t) * dt));
        } else if (fid == 302) { /* real-part */
            Value z_val = vm_pop(vm);
            if (z_val.type == VAL_COMPLEX) {
                VmComplex* z = (VmComplex*)vm->heap.objects[z_val.as.ptr]->opaque.ptr;
                /* SW-200: the part's carrier is the part; reading only its
                 * first-order tangent dropped every higher coefficient. */
                vm_push(vm, z->creal ? vm_ad_coeff_value(vm, z->creal)
                                     : vm_real_result(vm, z->real, z->dreal));
            } else if (z_val.type == VAL_DUAL || z_val.type == VAL_HYPER_DUAL) {
                vm_push(vm, z_val);   /* a real carrier is its own real part */
            } else { vm_push(vm, FLOAT_VAL(as_number_vm(vm, z_val))); }
        } else if (fid == 303) { /* imag-part */
            Value z_val = vm_pop(vm);
            if (z_val.type == VAL_COMPLEX) {
                VmComplex* z = (VmComplex*)vm->heap.objects[z_val.as.ptr]->opaque.ptr;
                vm_push(vm, z->cimag ? vm_ad_coeff_value(vm, z->cimag)
                                     : vm_real_result(vm, z->imag, z->dimag));
            } else { vm_push(vm, FLOAT_VAL(0.0)); }
        } else if (fid == 304) { /* magnitude */
            Value z_val = vm_pop(vm);
            if (z_val.type == VAL_COMPLEX && vm_complex_has_level_parts(
                    (VmComplex*)vm->heap.objects[z_val.as.ptr]->opaque.ptr)) {
                VmComplex* z = (VmComplex*)vm->heap.objects[z_val.as.ptr]->opaque.ptr;
                VmRegionStack* rs = &vm->heap.regions;
                if (z->real == 0.0 && z->imag == 0.0) {
                    vm_raise_error_msg(vm, "magnitude: not differentiable at 0");
                    break;
                }
                VmDual* re = vm_cpx_component(rs, z, 0);
                VmDual* im = vm_cpx_component(rs, z, 1);
                VmDual* r = vm_dual_sqrt(rs, vm_dual_add(rs, vm_dual_mul(rs, re, re),
                                                         vm_dual_mul(rs, im, im)));
                vm_push(vm, vm_ad_coeff_value(vm, r));
            } else if (z_val.type == VAL_COMPLEX) {
                VmComplex* z = (VmComplex*)vm->heap.objects[z_val.as.ptr]->opaque.ptr;
                double dm = vm_complex_magnitude_tangent(&vm->heap.regions, z);
                if (vm->heap.regions.complex_error) { const char* msg = vm->heap.regions.complex_error; vm->heap.regions.complex_error = NULL; vm_raise_error_msg(vm, msg); break; }
                vm_push(vm, vm_real_result(vm, vm_complex_magnitude(z), dm));
            } else if (z_val.type == VAL_DUAL) {
                vm_push(vm, z_val); vm_dispatch_native(vm, 35);   /* abs keeps the tangent */
            } else { vm_push(vm, FLOAT_VAL(fabs(as_number(z_val)))); }
        } else if (fid == 317) { /* complex? */
            Value v = vm_pop(vm);
            /* SW-31: R7RS 6.2.1 — EVERY number is complex, not only a boxed one. */
            vm_push(vm, BOOL_VAL(vm_tag_is_number(v)));
        } else {
            int is_binary = (fid >= 307 && fid <= 310) || fid == 318 || fid == 319;
            if (is_binary) {
                Value b_val = vm_pop(vm), a_val = vm_pop(vm);
                VmComplex a_z, b_z;
                if (!vm_complex_operand(vm, a_val, &a_z, "complex arithmetic") ||
                    !vm_complex_operand(vm, b_val, &b_z, "complex arithmetic")) break;
                VmComplex* result = NULL;
                switch (fid) {
                    case 307: result = vm_complex_add(&vm->heap.regions, &a_z, &b_z); break;
                    case 308: result = vm_complex_sub(&vm->heap.regions, &a_z, &b_z); break;
                    case 309: result = vm_complex_mul(&vm->heap.regions, &a_z, &b_z); break;
                    case 310: result = vm_complex_div(&vm->heap.regions, &a_z, &b_z); break;
                    case 318: result = vm_complex_expt(&vm->heap.regions, &a_z, &b_z); break;
                    case 319: vm_push(vm, BOOL_VAL(a_z.real == b_z.real && a_z.imag == b_z.imag)); break;
                }
                if (fid != 319) vm_push_complex_result(vm, result);
            } else {
                Value a_val = vm_pop(vm);
                if (fid == 306 && (a_val.type == VAL_DUAL || a_val.type == VAL_HYPER_DUAL)) {
                    vm_push(vm, a_val);   /* the conjugate of a real carrier is itself */
                    break;
                }
                VmComplex a_z;
                if (!vm_complex_operand(vm, a_val, &a_z, "complex operation")) break;
                VmComplex* result = NULL;
                switch (fid) {
                    case 305: {
                        if (vm_complex_has_level_parts(&a_z)) {
                            VmRegionStack* rs = &vm->heap.regions;
                            if (a_z.real == 0.0 && a_z.imag == 0.0) {
                                vm_raise_error_msg(vm, "angle: not differentiable at 0");
                                break;
                            }
                            VmDual* r = vm_dual_atan2(rs, vm_cpx_component(rs, &a_z, 1),
                                                      vm_cpx_component(rs, &a_z, 0));
                            vm_push(vm, vm_ad_coeff_value(vm, r));
                            break;
                        }
                        double da = vm_complex_angle_tangent(&vm->heap.regions, &a_z);
                        if (vm->heap.regions.complex_error) { const char* msg = vm->heap.regions.complex_error; vm->heap.regions.complex_error = NULL; vm_raise_error_msg(vm, msg); break; }
                        vm_push(vm, vm_real_result(vm, vm_complex_angle(&a_z), da));
                        break;
                    }
                    case 306: result = vm_complex_conjugate(&vm->heap.regions, &a_z); break;
                    case 311: result = vm_complex_sqrt(&vm->heap.regions, &a_z); break;
                    case 312: result = vm_complex_exp(&vm->heap.regions, &a_z); break;
                    case 313: result = vm_complex_log(&vm->heap.regions, &a_z); break;
                    case 314: result = vm_complex_sin(&vm->heap.regions, &a_z); break;
                    case 315: result = vm_complex_cos(&vm->heap.regions, &a_z); break;
                    case 316: result = vm_complex_tan(&vm->heap.regions, &a_z); break;
                }
                if (fid != 305) vm_push_complex_result(vm, result);
            }
        }
        break;
    }

    /* ══════════════════════════════════════════════════════════════════════
     * Native 128-bit Integer Operations (2100-2118)
     *
     * Distinct wrapping fixed-width type OFF the numeric tower. Shares the pure
     * arithmetic core in <eshkol/core/i128.h> with the native runtime. Fatal
     * vm->error on bad operand / div-by-zero / out-of-range shift, matching the
     * base VM's own integer-arithmetic error convention.
     * ══════════════════════════════════════════════════════════════════════ */
    case 2100: { /* (i128 x) / (int->i128 x): construct from a fixnum */
        Value x = vm_pop(vm);
        if (x.type == VAL_I128) { vm_push(vm, x); break; }
        if (x.type != VAL_INT) {
            fprintf(stderr, "ERROR: i128: argument must be an exact integer\n");
            vm->error = 1; break;
        }
        vm_push_i128(vm, (__int128)x.as.i);
        break;
    }
    case 2101: { /* (string->i128 s) */
        Value s = vm_pop(vm);
        VmString* str = vm_value_as_string(vm, s);
        __int128 v;
        if (!str || !eshkol_i128_parse(str->data, (size_t)str->byte_len, &v)) {
            fprintf(stderr, "ERROR: string->i128: not a valid 128-bit integer\n");
            vm->error = 1; break;
        }
        vm_push_i128(vm, v);
        break;
    }
    case 2102: { /* (i128? x) */
        Value x = vm_pop(vm);
        vm_push(vm, BOOL_VAL(x.type == VAL_I128));
        break;
    }
    case 2103: case 2104: case 2105: case 2106: case 2107: case 2119: { /* add/sub/mul/quot/rem/floor-rem */
        Value b = vm_pop(vm), a = vm_pop(vm);
        int oka = 0, okb = 0;
        __int128 x = vm_coerce_i128(vm, a, &oka);
        __int128 y = vm_coerce_i128(vm, b, &okb);
        if (!oka || !okb) {
            fprintf(stderr, "ERROR: i128 arithmetic: argument must be an i128\n");
            vm->error = 1; break;
        }
        __int128 r;
        switch (fid) {
            case 2103: r = eshkol_i128_add(x, y); break;
            case 2104: r = eshkol_i128_sub(x, y); break;
            case 2105: r = eshkol_i128_mul(x, y); break;
            case 2106:
                if (y == 0) { fprintf(stderr, "ERROR: i128-quotient: division by zero\n"); vm->error = 1; goto i128_arith_done; }
                r = eshkol_i128_quotient(x, y); break;
            case 2107:
                if (y == 0) { fprintf(stderr, "ERROR: i128-remainder: division by zero\n"); vm->error = 1; goto i128_arith_done; }
                r = eshkol_i128_remainder(x, y); break;
            default: /* 2119: generic modulo/floor-remainder */
                if (y == 0) { fprintf(stderr, "ERROR: i128-floor-remainder: division by zero\n"); vm->error = 1; goto i128_arith_done; }
                r = eshkol_i128_floor_remainder(x, y); break;
        }
        vm_push_i128(vm, r);
    i128_arith_done:
        break;
    }
    case 2108: { /* (i128-neg n) */
        Value a = vm_pop(vm);
        int ok = 0;
        __int128 x = vm_coerce_i128(vm, a, &ok);
        if (!ok) { fprintf(stderr, "ERROR: i128-neg: argument must be an i128\n"); vm->error = 1; break; }
        vm_push_i128(vm, eshkol_i128_neg(x));
        break;
    }
    case 2109: case 2110: case 2111: { /* shl / ashr / lshr */
        Value cnt = vm_pop(vm), a = vm_pop(vm);
        int ok = 0;
        __int128 x = vm_coerce_i128(vm, a, &ok);
        if (!ok) { fprintf(stderr, "ERROR: i128 shift: value must be an i128\n"); vm->error = 1; break; }
        if (cnt.type != VAL_INT || cnt.as.i < 0 || cnt.as.i > 127) {
            fprintf(stderr, "ERROR: i128 shift: count out of range [0,127]\n");
            vm->error = 1; break;
        }
        unsigned c = (unsigned)cnt.as.i;
        __int128 r = (fid == 2109) ? eshkol_i128_shl(x, c)
                   : (fid == 2110) ? eshkol_i128_ashr(x, c)
                                   : eshkol_i128_lshr(x, c);
        vm_push_i128(vm, r);
        break;
    }
    case 2112: case 2113: case 2114: case 2115: case 2116: { /* = < > <= >= */
        Value b = vm_pop(vm), a = vm_pop(vm);
        int oka = 0, okb = 0;
        __int128 x = vm_coerce_i128(vm, a, &oka);
        __int128 y = vm_coerce_i128(vm, b, &okb);
        if (!oka || !okb) {
            fprintf(stderr, "ERROR: i128 compare: argument must be an i128\n");
            vm->error = 1; break;
        }
        int c = eshkol_i128_cmp(x, y);
        int r = (fid == 2112) ? (c == 0)
              : (fid == 2113) ? (c < 0)
              : (fid == 2114) ? (c > 0)
              : (fid == 2115) ? (c <= 0)
                              : (c >= 0);
        vm_push(vm, BOOL_VAL(r));
        break;
    }
    case 2117: { /* (i128->string n) */
        Value a = vm_pop(vm);
        int ok = 0;
        __int128 x = vm_coerce_i128(vm, a, &ok);
        if (!ok) { fprintf(stderr, "ERROR: i128->string: argument must be an i128\n"); vm->error = 1; break; }
        char buf[ESHKOL_I128_STR_MAX];
        size_t len = eshkol_i128_format(x, buf);
        VmString* str = vm_string_new(&vm->heap.regions, buf, (int)len);
        if (!str) { vm->error = 1; break; }
        VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, str);
        break;
    }
    case 2118: { /* (i128->int n): narrow to fixnum, fatal if out of range */
        Value a = vm_pop(vm);
        int ok = 0;
        __int128 x = vm_coerce_i128(vm, a, &ok);
        if (!ok) { fprintf(stderr, "ERROR: i128->int: argument must be an i128\n"); vm->error = 1; break; }
        if (x < (__int128)INT64_MIN || x > (__int128)INT64_MAX) {
            fprintf(stderr, "ERROR: i128->int: value does not fit in a fixnum\n");
            vm->error = 1; break;
        }
        vm_push(vm, INT_VAL((int64_t)x));
        break;
    }

    /* ══════════════════════════════════════════════════════════════════════
     * Rational Number Operations (330-349)
     * ══════════════════════════════════════════════════════════════════════ */
    case 330: case 331: case 332: case 333: case 334: case 335: case 336:
    case 337: case 338: case 339: case 340: case 341: case 342: case 343:
    case 344: case 345: case 346: case 347: case 348: case 349: {
        VmArena* rat_arena = vm_active_arena(&vm->heap.regions);
        switch (fid) {
        case 330: { Value denom = vm_pop(vm), num = vm_pop(vm);
            VmRational* r;
            if (num.type == VAL_BIGNUM || denom.type == VAL_BIGNUM) {
                /* SW-156: a `/`-syntax rational literal whose numerator or
                 * denominator overflows int64 (e.g. 1/123456789012345678901234567890)
                 * arrives here as a VAL_BIGNUM operand — as_number() only
                 * handles VAL_INT/FLOAT/CHAR and silently reads any other tag
                 * as 0.0, which used to clamp the bignum half to 0 (then to
                 * denominator 1) before it ever reached vm_rational_make's
                 * int64 pair. Build the exact bignum-backed rational instead,
                 * via the same normalize/reduce/demote path arithmetic
                 * results already use (vm_rational_alloc_bn, SW-18). */
                VmRegionStack* rs = &vm->heap.regions;
                VmBignum* num_bn = (num.type == VAL_BIGNUM)
                    ? (VmBignum*)vm->heap.objects[num.as.ptr]->opaque.ptr
                    : bignum_from_int64(rs, (int64_t)as_number(num));
                VmBignum* den_bn = (denom.type == VAL_BIGNUM)
                    ? (VmBignum*)vm->heap.objects[denom.as.ptr]->opaque.ptr
                    : bignum_from_int64(rs, (int64_t)as_number(denom));
                r = (num_bn && den_bn) ? vm_rational_alloc_bn(rs, num_bn, den_bn) : NULL;
            } else {
                r = vm_rational_make(rat_arena, (int64_t)as_number(num), (int64_t)as_number(denom));
            }
            if (!r) { vm_push(vm, NIL_VAL); break; }
            /* Canonical push (SW-18's vm_push_rational_norm), same as every
             * arithmetic result: a reduced-to-denominator-1 rational collapses
             * to a plain integer (fixnum or bignum) instead of staying a
             * VAL_RATIONAL box. Without this, a `/`-literal like
             * 246913578024691357802469135780/2 (which reduces to the bignum
             * 123456789012345678901234567890/1) printed "…/1" — the bignum
             * arm of print_value_mode's VAL_RATIONAL case only ever sees a
             * genuinely-reduced fraction from every OTHER exact-rational
             * producer, which all already funnel through this same helper. */
            vm_push_rational_norm(vm, r);
            break; }
        case 331: case 332: case 333: case 334: {
            Value b_val = vm_pop(vm), a_val = vm_pop(vm);
            /* Classify by the operands' RUNTIME TAGS before entering the exact
             * int64 rational domain.  The `(int64_t)as_number(...)` seed below
             * can only represent an exact fixnum, so every other tag has to be
             * routed first:
             *
             *   FLOAT  — R7RS 6.2.2 inexact contagion: the whole operation is
             *            inexact.  Truncating the flonum into a numerator threw
             *            it away, so (* 0.5493061443340549 1/3) evaluated
             *            (* 0 1/3) and answered the exact 0 — and (+ 0.5 1/3)
             *            answered 1/3.  Every mixed flonum/ratnum + - * / was
             *            wrong this way, in both operand orders.
             *   BIGNUM — exact, and now carried EXACTLY: the rational
             *            substrate is bignum-capable (SW-18/ESH-0105), so a
             *            bignum operand stays on the exact path instead of
             *            taking the correctly-rounded inexact fallback this
             *            branch used to apply.  Reading it as a numerator
             *            answered 0, which also made `(/ 1/3 <bignum>)` a
             *            spurious DIVIDE BY ZERO.
             *            Pinned: tests/vm_parity/found/bignum_exact_rational.esk. */
            if (a_val.type == VAL_FLOAT || b_val.type == VAL_FLOAT) {
                double x = as_number_vm(vm, a_val), y = as_number_vm(vm, b_val);
                double r = (fid == 331) ? x + y : (fid == 332) ? x - y
                         : (fid == 333) ? x * y : x / y;
                vm_push(vm, FLOAT_VAL(r)); break;
            }
            /* Both operands are EXACT (fixnum, bignum or rational).  R7RS
             * 6.2.2: the result must be exact too — never a double. */
            VmRational a_scratch, b_scratch;
            const VmRational* a_r = vm_coerce_rational(vm, a_val, &a_scratch);
            const VmRational* b_r = vm_coerce_rational(vm, b_val, &b_scratch);
            if (!a_r || !b_r) { vm->error = 1; break; }
            /* Exact division by an exact zero is a catchable language error,
             * matching the native backend and allowing `guard` to handle it.
             * Reject it before rational arithmetic so `(/ 1/2 0)` cannot
             * silently produce an inexact value. */
            if (fid == 334 &&
                (b_r->is_big ? bignum_is_zero(b_r->big_num) : b_r->num == 0)) {
                vm_raise_error_msg(vm, VM_EXACT_DIV_ZERO); break;
            }
            char rop = (fid == 331) ? '+' : (fid == 332) ? '-'
                     : (fid == 333) ? '*' : '/';
            VmRational* result =
                vm_rational_arith_exact(&vm->heap.regions, a_r, b_r, rop);
            /* NULL can no longer mean "too big" — the exact path has no size
             * ceiling — so it is a genuine allocation failure. */
            vm_push_rational_norm(vm, result);
            break; }
        case 335: { Value v = vm_pop(vm);
            if (v.type == VAL_RATIONAL) {
                VmRational* r = (VmRational*)vm->heap.objects[v.as.ptr]->opaque.ptr;
                /* SW-18: exact and bignum-capable; the result is pushed in
                 * canonical form (integer when the denominator reduces to 1). */
                VmRational* res = vm_rational_neg_exact(&vm->heap.regions, r);
                if (!res) { vm_push(vm, NIL_VAL); break; }
                vm_push_rational_norm(vm, res);
            } else vm_push(vm, number_val_contagious1(v, -as_number_vm(vm, v))); break; }
        case 336: { Value v = vm_pop(vm);
            if (v.type == VAL_RATIONAL) {
                VmRational* r = (VmRational*)vm->heap.objects[v.as.ptr]->opaque.ptr;
                /* SW-18: exact and bignum-capable; the result is pushed in
                 * canonical form (integer when the denominator reduces to 1). */
                VmRational* res = vm_rational_abs_exact(&vm->heap.regions, r);
                if (!res) { vm_push(vm, NIL_VAL); break; }
                vm_push_rational_norm(vm, res);
            } else vm_push(vm, number_val_contagious1(v, fabs(as_number_vm(vm, v)))); break; }
        case 337: { Value v = vm_pop(vm);
            if (v.type == VAL_RATIONAL) {
                VmRational* r = (VmRational*)vm->heap.objects[v.as.ptr]->opaque.ptr;
                /* SW-18: exact and bignum-capable; the result is pushed in
                 * canonical form (integer when the denominator reduces to 1). */
                VmRational* res = vm_rational_inv_exact(&vm->heap.regions, r);
                if (!res) { vm_push(vm, NIL_VAL); break; }
                vm_push_rational_norm(vm, res);
            } else vm_push(vm, FLOAT_VAL(1.0 / as_number(v))); break; }
        case 338: case 339: { Value b_val = vm_pop(vm), a_val = vm_pop(vm);
            /* Same tag routing as 331-334: a FLOAT or BIGNUM operand cannot be
             * seeded into an int64 numerator, and truncating it there compared
             * the wrong value (`(rational<? 0.2 1/3)` compared 0 against 1/3). */
            if (a_val.type == VAL_FLOAT || b_val.type == VAL_FLOAT) {
                double x = as_number_vm(vm, a_val), y = as_number_vm(vm, b_val);
                if (fid == 338) vm_push(vm, INT_VAL(x < y ? -1 : x > y ? 1 : 0));
                else vm_push(vm, BOOL_VAL(x == y));
                break;
            }
            /* SW-18: a BIGNUM operand used to be compared through doubles, so
             * two exact values differing by less than one ULP of their
             * magnitude compared EQUAL.  Exact operands compare exactly. */
            VmRational a_scratch, b_scratch;
            const VmRational* a_r = vm_coerce_rational(vm, a_val, &a_scratch);
            const VmRational* b_r = vm_coerce_rational(vm, b_val, &b_scratch);
            if (!a_r || !b_r) { vm->error = 1; break; }
            if (fid == 338)
                vm_push(vm, INT_VAL(vm_rational_compare_exact(&vm->heap.regions, a_r, b_r)));
            else vm_push(vm, BOOL_VAL(vm_rational_equal_exact(a_r, b_r)));
            break; }
        case 340: { Value v = vm_pop(vm);
            if (v.type == VAL_RATIONAL) { VmRational* r = (VmRational*)vm->heap.objects[v.as.ptr]->opaque.ptr; vm_push(vm, FLOAT_VAL(vm_rational_to_double(r))); }
            else vm_push(vm, FLOAT_VAL(as_number(v))); break; }
        case 341: { Value v = vm_pop(vm);
            VmRational* r = vm_rational_from_int(rat_arena, (int64_t)as_number(v));
            if (!r) { vm_push(vm, NIL_VAL); break; }
            int32_t ptr = heap_alloc(&vm->heap); if (ptr < 0) { vm->error = 1; break; }
            vm->heap.objects[ptr]->type = HEAP_RATIONAL; vm->heap.objects[ptr]->opaque.ptr = r;
            vm_push(vm, (Value){.type = VAL_RATIONAL, .as.ptr = ptr}); break; }
        case 342: { Value v = vm_pop(vm);
            if (v.type == VAL_RATIONAL) { VmRational* r = (VmRational*)vm->heap.objects[v.as.ptr]->opaque.ptr;
                /* SW-18: rounding a big rational can itself exceed int64, so the
                 * exact result is produced in the bignum domain and demoted only
                 * when it fits. */
                if (r->is_big) vm_push_bignum_norm(vm, vm_rational_floor_bn(&vm->heap.regions, r));
                else vm_push(vm, INT_VAL(vm_rational_floor(r))); }
            else vm_push(vm, INT_VAL((int64_t)floor(as_number(v)))); break; }
        case 343: { Value v = vm_pop(vm);
            if (v.type == VAL_RATIONAL) { VmRational* r = (VmRational*)vm->heap.objects[v.as.ptr]->opaque.ptr;
                /* SW-18: rounding a big rational can itself exceed int64, so the
                 * exact result is produced in the bignum domain and demoted only
                 * when it fits. */
                if (r->is_big) vm_push_bignum_norm(vm, vm_rational_ceil_bn(&vm->heap.regions, r));
                else vm_push(vm, INT_VAL(vm_rational_ceil(r))); }
            else vm_push(vm, INT_VAL((int64_t)ceil(as_number(v)))); break; }
        case 344: { Value v = vm_pop(vm);
            if (v.type == VAL_RATIONAL) { VmRational* r = (VmRational*)vm->heap.objects[v.as.ptr]->opaque.ptr;
                /* SW-18: rounding a big rational can itself exceed int64, so the
                 * exact result is produced in the bignum domain and demoted only
                 * when it fits. */
                if (r->is_big) vm_push_bignum_norm(vm, vm_rational_truncate_bn(&vm->heap.regions, r));
                else vm_push(vm, INT_VAL(vm_rational_truncate(r))); }
            else vm_push(vm, INT_VAL((int64_t)as_number(v))); break; }
        case 345: { Value v = vm_pop(vm);
            if (v.type == VAL_RATIONAL) { VmRational* r = (VmRational*)vm->heap.objects[v.as.ptr]->opaque.ptr;
                /* SW-18: rounding a big rational can itself exceed int64, so the
                 * exact result is produced in the bignum domain and demoted only
                 * when it fits. */
                if (r->is_big) vm_push_bignum_norm(vm, vm_rational_round_bn(&vm->heap.regions, r));
                else vm_push(vm, INT_VAL(vm_rational_round(r))); }
            else vm_push(vm, INT_VAL((int64_t)vm_round_half_even(as_number(v)))); break; }
        case 346: { Value v = vm_pop(vm);
            if (v.type == VAL_RATIONAL) { VmRational* r = (VmRational*)vm->heap.objects[v.as.ptr]->opaque.ptr;
                /* SW-18: a big rational's half is a bignum, not an int64. */
                if (r->is_big) vm_push_bignum_norm(vm, r->big_num);
                else vm_push(vm, INT_VAL(vm_rational_numerator(r))); }
            else vm_push(vm, INT_VAL((int64_t)as_number(v))); break; }
        case 347: { Value v = vm_pop(vm);
            if (v.type == VAL_RATIONAL) { VmRational* r = (VmRational*)vm->heap.objects[v.as.ptr]->opaque.ptr;
                /* SW-18: a big rational's half is a bignum, not an int64. */
                if (r->is_big) vm_push_bignum_norm(vm, r->big_den);
                else vm_push(vm, INT_VAL(vm_rational_denominator(r))); }
            else vm_push(vm, INT_VAL(1)); break; }
        case 348: { Value b_v = vm_pop(vm), a_v = vm_pop(vm);
            vm_push(vm, INT_VAL(vm_rational_gcd((int64_t)as_number(a_v), (int64_t)as_number(b_v)))); break; }
        case 349: {
            Value tol = vm_pop(vm), x = vm_pop(vm);
            const double xf = x.type == VAL_FLOAT ? x.as.f : 0.0;
            const double ef = tol.type == VAL_FLOAT ? tol.as.f : 0.0;
            if (!isfinite(xf) || !isfinite(ef)) {
                vm_push(vm, FLOAT_VAL(isfinite(xf) && isinf(ef) ? 0.0 :
                                      isinf(xf) && isfinite(ef) ? xf : NAN));
                break;
            }
            VmRational xs, ts;
            const VmRational* value = vm_taylor_exact_primal(vm, x, x.type == VAL_DUAL ? (VmDual*)vm->heap.objects[x.as.ptr]->opaque.ptr : NULL, &xs);
            const VmRational* epsilon = vm_taylor_exact_primal(vm, tol, tol.type == VAL_DUAL ? (VmDual*)vm->heap.objects[tol.as.ptr]->opaque.ptr : NULL, &ts);
            VmRational* r = vm_rationalize_exact(&vm->heap.regions, value, epsilon);
            if (r && (x.type == VAL_FLOAT || tol.type == VAL_FLOAT))
                vm_push(vm, FLOAT_VAL(vm_rational_to_double(r)));
            else
                vm_push_rational_norm(vm, r);
            break;
        }
        default: vm_push(vm, NIL_VAL); break;
        }
        break;
    }

    /* ══════════════════════════════════════════════════════════════════════
     * Bignum Operations (350-369)
     * ══════════════════════════════════════════════════════════════════════ */
    case 350: case 351: case 352: case 353: case 354: case 355: case 356:
    case 357: case 358: case 359: case 360: case 361: case 362: case 363:
    case 364: case 365: case 366: case 367: case 368: case 369: {
        VmRegionStack* bn_rs = &vm->heap.regions;
        switch (fid) {
        case 350: { Value v = vm_pop(vm); VmBignum* b = bignum_from_int64(bn_rs, (int64_t)as_number(v));
            if (!b) { vm_push(vm, NIL_VAL); break; }
            VM_PUSH_HEAP_OPAQUE(vm, HEAP_BIGNUM, VAL_BIGNUM, b); break; }
        case 351: { Value v = vm_pop(vm);
            /* SW-155: a VAL_STRING's heap object stores a VmString* (byte_len/
             * char_len/data), not a raw C string — the previous cast read the
             * struct's first bytes as text instead of following ->data, so
             * this call (now reachable from bignum integer-literal codegen)
             * fed bignum_from_string() garbage instead of the digit text. */
            const char* s = "0";
            if (v.type == VAL_STRING && vm->heap.objects[v.as.ptr]->opaque.ptr) {
                VmString* vs = (VmString*)vm->heap.objects[v.as.ptr]->opaque.ptr;
                if (vs->data) s = vs->data;
            }
            VmBignum* b = bignum_from_string(bn_rs, s);
            if (!b) { vm_push(vm, NIL_VAL); break; }
            VM_PUSH_HEAP_OPAQUE(vm, HEAP_BIGNUM, VAL_BIGNUM, b); break; }
        case 352: { Value v = vm_pop(vm);
            if (v.type == VAL_BIGNUM) {
                VmBignum* b = (VmBignum*)vm->heap.objects[v.as.ptr]->opaque.ptr;
                char* s = bignum_to_string(bn_rs, b);
                if (!s) { vm->error = 1; break; }
                VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, s);
            } else {
                char buf[32]; snprintf(buf, sizeof(buf), "%lld", (long long)(int64_t)as_number(v));
                char* s = (char*)vm_alloc(bn_rs, strlen(buf)+1); if (s) strcpy(s, buf);
                if (!s) { vm->error = 1; break; }
                VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, s);
            } break; }
        case 353: { Value v = vm_pop(vm);
            if (v.type == VAL_BIGNUM) { VmBignum* b = (VmBignum*)vm->heap.objects[v.as.ptr]->opaque.ptr; vm_push(vm, FLOAT_VAL(bignum_to_double(b))); }
            else vm_push(vm, FLOAT_VAL(as_number(v))); break; }
        case 354: { Value v = vm_pop(vm);
            if (v.type == VAL_BIGNUM) { VmBignum* b = (VmBignum*)vm->heap.objects[v.as.ptr]->opaque.ptr; int ov=0; vm_push(vm, INT_VAL(bignum_to_int64(b, &ov))); }
            else vm_push(vm, INT_VAL((int64_t)as_number(v))); break; }
        case 355: case 356: case 357: case 358: case 359: {
            Value b_val = vm_pop(vm), a_val = vm_pop(vm);
            VmBignum* a_bn = (a_val.type == VAL_BIGNUM) ? (VmBignum*)vm->heap.objects[a_val.as.ptr]->opaque.ptr : bignum_from_int64(bn_rs, (int64_t)as_number(a_val));
            VmBignum* b_bn = (b_val.type == VAL_BIGNUM) ? (VmBignum*)vm->heap.objects[b_val.as.ptr]->opaque.ptr : bignum_from_int64(bn_rs, (int64_t)as_number(b_val));
            if (!a_bn || !b_bn) { vm_push(vm, NIL_VAL); break; }
            if ((fid == 358 || fid == 359) && bignum_is_zero(b_bn)) {
                vm_raise_error_msg(vm, fid == 358 ? VM_QUOTIENT_DIV_ZERO : VM_REMAINDER_DIV_ZERO);
                break;
            }
            VmBignum* result = NULL;
            switch (fid) { case 355: result=bignum_add(bn_rs,a_bn,b_bn); break; case 356: result=bignum_sub(bn_rs,a_bn,b_bn); break;
                case 357: result=bignum_mul(bn_rs,a_bn,b_bn); break; case 358: result=bignum_div(bn_rs,a_bn,b_bn); break; case 359: result=bignum_mod(bn_rs,a_bn,b_bn); break; }
            if (!result) { vm_push(vm, NIL_VAL); break; }
            VM_PUSH_HEAP_OPAQUE(vm, HEAP_BIGNUM, VAL_BIGNUM, result); break; }
        case 360: { Value v = vm_pop(vm);
            VmBignum* b = (v.type == VAL_BIGNUM) ? (VmBignum*)vm->heap.objects[v.as.ptr]->opaque.ptr : bignum_from_int64(bn_rs, (int64_t)as_number(v));
            if (!b) { vm_push(vm, NIL_VAL); break; }
            VmBignum* result = bignum_neg(bn_rs, b);
            if (!result) { vm_push(vm, NIL_VAL); break; }
            VM_PUSH_HEAP_OPAQUE(vm, HEAP_BIGNUM, VAL_BIGNUM, result); break; }
        case 361: { Value v = vm_pop(vm);
            VmBignum* b = (v.type == VAL_BIGNUM) ? (VmBignum*)vm->heap.objects[v.as.ptr]->opaque.ptr : bignum_from_int64(bn_rs, (int64_t)as_number(v));
            if (!b) { vm_push(vm, NIL_VAL); break; }
            VmBignum* result = bignum_abs_val(bn_rs, b);
            if (!result) { vm_push(vm, NIL_VAL); break; }
            VM_PUSH_HEAP_OPAQUE(vm, HEAP_BIGNUM, VAL_BIGNUM, result); break; }
        case 362: { Value exp_val = vm_pop(vm), base_val = vm_pop(vm);
            VmBignum* base_bn = (base_val.type == VAL_BIGNUM) ? (VmBignum*)vm->heap.objects[base_val.as.ptr]->opaque.ptr : bignum_from_int64(bn_rs, (int64_t)as_number(base_val));
            if (!base_bn) { vm_push(vm, NIL_VAL); break; }
            VmBignum* result = bignum_pow(bn_rs, base_bn, (uint64_t)(int64_t)as_number(exp_val));
            if (!result) { vm_push(vm, NIL_VAL); break; }
            VM_PUSH_HEAP_OPAQUE(vm, HEAP_BIGNUM, VAL_BIGNUM, result); break; }
        case 363: { Value b_val = vm_pop(vm), a_val = vm_pop(vm);
            VmBignum* a_bn = (a_val.type == VAL_BIGNUM) ? (VmBignum*)vm->heap.objects[a_val.as.ptr]->opaque.ptr : bignum_from_int64(bn_rs, (int64_t)as_number(a_val));
            VmBignum* b_bn = (b_val.type == VAL_BIGNUM) ? (VmBignum*)vm->heap.objects[b_val.as.ptr]->opaque.ptr : bignum_from_int64(bn_rs, (int64_t)as_number(b_val));
            if (!a_bn || !b_bn) { vm_push(vm, NIL_VAL); break; }
            vm_push(vm, INT_VAL(bignum_compare(a_bn, b_bn))); break; }
        case 364: { Value b_val = vm_pop(vm), a_val = vm_pop(vm);
            VmBignum* a_bn = (a_val.type == VAL_BIGNUM) ? (VmBignum*)vm->heap.objects[a_val.as.ptr]->opaque.ptr : bignum_from_int64(bn_rs, (int64_t)as_number(a_val));
            VmBignum* b_bn = (b_val.type == VAL_BIGNUM) ? (VmBignum*)vm->heap.objects[b_val.as.ptr]->opaque.ptr : bignum_from_int64(bn_rs, (int64_t)as_number(b_val));
            if (!a_bn || !b_bn) { vm_push(vm, NIL_VAL); break; }
            VmBignum* result = bignum_gcd(bn_rs, a_bn, b_bn);
            if (!result) { vm_push(vm, NIL_VAL); break; }
            VM_PUSH_HEAP_OPAQUE(vm, HEAP_BIGNUM, VAL_BIGNUM, result); break; }
        case 365: case 366: case 367: {
            Value b_val = vm_pop(vm), a_val = vm_pop(vm);
            VmBignum* a_bn = (a_val.type == VAL_BIGNUM) ? (VmBignum*)vm->heap.objects[a_val.as.ptr]->opaque.ptr : bignum_from_int64(bn_rs, (int64_t)as_number(a_val));
            VmBignum* b_bn = (b_val.type == VAL_BIGNUM) ? (VmBignum*)vm->heap.objects[b_val.as.ptr]->opaque.ptr : bignum_from_int64(bn_rs, (int64_t)as_number(b_val));
            if (!a_bn || !b_bn) { vm_push(vm, NIL_VAL); break; }
            VmBignum* result = NULL;
            switch (fid) { case 365: result=bignum_bitwise_and(bn_rs,a_bn,b_bn); break; case 366: result=bignum_bitwise_or(bn_rs,a_bn,b_bn); break; case 367: result=bignum_bitwise_xor(bn_rs,a_bn,b_bn); break; }
            if (!result) { vm_push(vm, NIL_VAL); break; }
            VM_PUSH_HEAP_OPAQUE(vm, HEAP_BIGNUM, VAL_BIGNUM, result); break; }
        case 368: { Value v = vm_pop(vm);
            VmBignum* b = (v.type == VAL_BIGNUM) ? (VmBignum*)vm->heap.objects[v.as.ptr]->opaque.ptr : bignum_from_int64(bn_rs, (int64_t)as_number(v));
            if (!b) { vm_push(vm, NIL_VAL); break; }
            VmBignum* result = bignum_bitwise_not(bn_rs, b);
            if (!result) { vm_push(vm, NIL_VAL); break; }
            VM_PUSH_HEAP_OPAQUE(vm, HEAP_BIGNUM, VAL_BIGNUM, result); break; }
        case 369: { Value shift_val = vm_pop(vm), v = vm_pop(vm);
            VmBignum* b = (v.type == VAL_BIGNUM) ? (VmBignum*)vm->heap.objects[v.as.ptr]->opaque.ptr : bignum_from_int64(bn_rs, (int64_t)as_number(v));
            if (!b) { vm_push(vm, NIL_VAL); break; }
            int shift = (int)as_number(shift_val);
            VmBignum* result = (shift >= 0) ? bignum_shift_left(bn_rs, b, shift) : bignum_shift_right(bn_rs, b, -shift);
            if (!result) { vm_push(vm, NIL_VAL); break; }
            VM_PUSH_HEAP_OPAQUE(vm, HEAP_BIGNUM, VAL_BIGNUM, result); break; }
        default: vm_push(vm, NIL_VAL); break;
        }
        break;
    }

    /* ══════════════════════════════════════════════════════════════════════
     * Dual Number Operations (370-389)
     * ══════════════════════════════════════════════════════════════════════ */
    case 370: case 371: case 372: case 373: case 374: case 375: case 376:
    case 377: case 378: case 379: case 380: case 381: case 382: case 383:
    case 384: case 385: case 386: case 387: case 388: case 389: {
        VmRegionStack* dual_rs = &vm->heap.regions;
        vm->heap.regions.dual_error = NULL;
        switch (fid) {
        case 370: { Value tangent = vm_pop(vm), primal = vm_pop(vm);
            VmDual* d = vm_dual_make(dual_rs, as_number_vm(vm, primal), as_number_vm(vm, tangent));   /* ESH-0410 */
            if (!d) { vm_push(vm, NIL_VAL); break; }
            VM_PUSH_HEAP_OPAQUE(vm, HEAP_DUAL, VAL_DUAL, d); break; }
        case 371: { Value v = vm_pop(vm);
            if (v.type == VAL_DUAL) { VmDual* d = (VmDual*)vm->heap.objects[v.as.ptr]->opaque.ptr; vm_push(vm, FLOAT_VAL(d->primal)); }
            else vm_push(vm, FLOAT_VAL(as_number_vm(vm, v))); break; }   /* ESH-0410 */
        case 372: { Value v = vm_pop(vm);
            if (v.type == VAL_DUAL) { VmDual* d = (VmDual*)vm->heap.objects[v.as.ptr]->opaque.ptr; vm_push(vm, FLOAT_VAL(d->tangent)); }
            else vm_push(vm, FLOAT_VAL(0.0)); break; }
        case 373: case 374: case 375: case 376: {
            /* ESH-0410: as_number() knows only the IMMEDIATE tags, so a
             * VAL_RATIONAL / VAL_BIGNUM operand meeting a live dual silently
             * became 0.0 and `(derivative (lambda (s) (* 1/2 s s)) 0.4)`
             * answered a plausible, wrong number. as_number_vm() is the VM's
             * heap-aware coercion (ESH-0393 already switched the AD point reads
             * to it); the dual arithmetic was simply inconsistent with it. */
            Value b_val = vm_pop(vm), a_val = vm_pop(vm);
            /* vm_dual_operand() IS the heap-aware coercion this comment asks
             * for, and additionally carries the operand's exact rational. */
            VmDual a_d = vm_dual_operand(vm, a_val);
            VmDual b_d = vm_dual_operand(vm, b_val);
            VmDual* result = NULL;
            switch (fid) { case 373: result=vm_dual_add(dual_rs,&a_d,&b_d); break; case 374: result=vm_dual_sub(dual_rs,&a_d,&b_d); break;
                case 375: result=vm_dual_mul(dual_rs,&a_d,&b_d); break; case 376: result=vm_dual_div(dual_rs,&a_d,&b_d); break; }
            if (!result) { vm_push(vm, NIL_VAL); break; }
            VM_PUSH_HEAP_OPAQUE(vm, HEAP_DUAL, VAL_DUAL, result); break; }
        case 377: case 378: case 379: case 380: case 381:
        case 383: case 384: case 385: case 386: case 387: {
            Value v = vm_pop(vm);
            /* First-class transcendental closures use the dual entry IDs
             * (377..), but a nested complex derivative must stay on the
             * complex carrier path instead of vm_dual_operand's scalar
             * coercion.  Inline opcode dispatch already handles this case;
             * mirror it here for the first-class/native closure route. */
            if (v.type == VAL_COMPLEX) {
                VmComplex z = *(VmComplex*)vm->heap.objects[v.as.ptr]->opaque.ptr;
                VmComplex* cz = NULL;
                switch (fid) {
                    case 377: cz = vm_complex_sin(&vm->heap.regions, &z); break;
                    case 378: cz = vm_complex_cos(&vm->heap.regions, &z); break;
                    case 379: cz = vm_complex_exp(&vm->heap.regions, &z); break;
                    case 380: cz = vm_complex_log(&vm->heap.regions, &z); break;
                    case 381: cz = vm_complex_sqrt(&vm->heap.regions, &z); break;
                    default: break;
                }
                vm_push_complex_result(vm, cz);
                break;
            }
            VmDual a_d = vm_dual_operand(vm, v);   /* ESH-0410: heap-aware */
            VmDual* result = NULL;
            switch (fid) { case 377: result=vm_dual_sin(dual_rs,&a_d); break; case 378: result=vm_dual_cos(dual_rs,&a_d); break;
                case 379: result=vm_dual_exp(dual_rs,&a_d); break; case 380: result=vm_dual_log(dual_rs,&a_d); break;
                case 381: result=vm_dual_sqrt(dual_rs,&a_d); break; case 383: result=vm_dual_abs(dual_rs,&a_d); break;
                case 384: result=vm_dual_neg(dual_rs,&a_d); break; case 385: result=vm_dual_relu(dual_rs,&a_d); break;
                case 386: result=vm_dual_sigmoid(dual_rs,&a_d); break; case 387: result=vm_dual_tanh(dual_rs,&a_d); break; }
            if (!result) { vm_push(vm, NIL_VAL); break; }
            VM_PUSH_HEAP_OPAQUE(vm, HEAP_DUAL, VAL_DUAL, result); break; }
        case 382: { Value exp_val = vm_pop(vm), base_val = vm_pop(vm);
            VmDual a_d = vm_dual_operand(vm, base_val);   /* ESH-0410 */
            VmDual b_d = vm_dual_operand(vm, exp_val);
            VmDual* result = vm_dual_pow_active(dual_rs, &a_d, &b_d);
            if (!result) { vm_raise_error_msg(vm, "expt: carrier allocation failed"); break; }
            VM_PUSH_HEAP_OPAQUE(vm, HEAP_DUAL, VAL_DUAL, result); break; }
        case 388: { Value v = vm_pop(vm);
            VmDual* d = vm_dual_from_double(dual_rs, as_number_vm(vm, v));   /* ESH-0410 */
            if (!d) { vm_push(vm, NIL_VAL); break; }
            VM_PUSH_HEAP_OPAQUE(vm, HEAP_DUAL, VAL_DUAL, d); break; }
        case 389: { Value dual_val = vm_pop(vm), scalar_val = vm_pop(vm);
            VmDual a_d = {as_number_vm(vm, dual_val), 0.0};   /* ESH-0410 */
            if (dual_val.type == VAL_DUAL) a_d = *(VmDual*)vm->heap.objects[dual_val.as.ptr]->opaque.ptr;
            VmDual* result = vm_dual_scale(dual_rs, as_number_vm(vm, scalar_val), &a_d);
            if (!result) { vm_push(vm, NIL_VAL); break; }
            VM_PUSH_HEAP_OPAQUE(vm, HEAP_DUAL, VAL_DUAL, result); break; }
        default: vm_push(vm, NIL_VAL); break;
        }
        /* SW-219: an operation with no value (exact division by exact zero,
         * at any depth of a carrier) raises; its placeholder result is
         * discarded. */
        if (vm->heap.regions.dual_error) {
            const char* msg = vm->heap.regions.dual_error;
            vm->heap.regions.dual_error = NULL;
            (void)vm_pop(vm);
            vm_raise_error_msg(vm, msg);
        }
        break;
    }

    /* ══════════════════════════════════════════════════════════════════════
     * Hyper-Dual Numbers (1900-1921) — exact second derivatives
     * ══════════════════════════════════════════════════════════════════════ */
    case 1900: case 1901: case 1902: case 1903: case 1904:
    case 1905: case 1906: case 1907: case 1908: case 1909:
    case 1910: case 1911: case 1912: case 1913: case 1914:
    case 1915: case 1916: case 1917: case 1918: case 1919:
    case 1920: case 1921: {
        VmRegionStack* hd_rs = &vm->heap.regions;
        switch (fid) {
        case 1900: { /* make-hyper-dual(f, f1, f2, f12) */
            Value f12v = vm_pop(vm), f2v = vm_pop(vm), f1v = vm_pop(vm), fv = vm_pop(vm);
            VmHyperDual* h = vm_hd_make(hd_rs, as_number(fv), as_number(f1v), as_number(f2v), as_number(f12v));
            if (!h) { vm_push(vm, NIL_VAL); break; }
            VM_PUSH_HEAP_OPAQUE(vm, HEAP_HYPER_DUAL, VAL_HYPER_DUAL, h); break; }
        case 1901: { Value v = vm_pop(vm); /* f component */
            if (v.type == VAL_HYPER_DUAL) { VmHyperDual* h = (VmHyperDual*)vm->heap.objects[v.as.ptr]->opaque.ptr; vm_push(vm, FLOAT_VAL(h->f)); }
            else vm_push(vm, FLOAT_VAL(as_number(v))); break; }
        case 1902: { Value v = vm_pop(vm); /* f1 component */
            if (v.type == VAL_HYPER_DUAL) { VmHyperDual* h = (VmHyperDual*)vm->heap.objects[v.as.ptr]->opaque.ptr; vm_push(vm, FLOAT_VAL(h->f1)); }
            else vm_push(vm, FLOAT_VAL(0.0)); break; }
        case 1903: { Value v = vm_pop(vm); /* f2 component */
            if (v.type == VAL_HYPER_DUAL) { VmHyperDual* h = (VmHyperDual*)vm->heap.objects[v.as.ptr]->opaque.ptr; vm_push(vm, FLOAT_VAL(h->f2)); }
            else vm_push(vm, FLOAT_VAL(0.0)); break; }
        case 1904: { Value v = vm_pop(vm); /* f12 — the second derivative */
            if (v.type == VAL_HYPER_DUAL) { VmHyperDual* h = (VmHyperDual*)vm->heap.objects[v.as.ptr]->opaque.ptr; vm_push(vm, FLOAT_VAL(h->f12)); }
            else vm_push(vm, FLOAT_VAL(0.0)); break; }
        case 1905: case 1906: case 1907: case 1908: { /* binary: add/sub/mul/div */
            Value b_val = vm_pop(vm), a_val = vm_pop(vm);
            VmHyperDual a_h = {as_number(a_val), 0, 0, 0}, b_h = {as_number(b_val), 0, 0, 0};
            if (a_val.type == VAL_HYPER_DUAL) a_h = *(VmHyperDual*)vm->heap.objects[a_val.as.ptr]->opaque.ptr;
            if (b_val.type == VAL_HYPER_DUAL) b_h = *(VmHyperDual*)vm->heap.objects[b_val.as.ptr]->opaque.ptr;
            VmHyperDual* result = NULL;
            switch (fid) {
                case 1905: result = vm_hd_add(hd_rs, &a_h, &b_h); break;
                case 1906: result = vm_hd_sub(hd_rs, &a_h, &b_h); break;
                case 1907: result = vm_hd_mul(hd_rs, &a_h, &b_h); break;
                case 1908: result = vm_hd_div(hd_rs, &a_h, &b_h); break;
            }
            if (!result) { vm_push(vm, NIL_VAL); break; }
            VM_PUSH_HEAP_OPAQUE(vm, HEAP_HYPER_DUAL, VAL_HYPER_DUAL, result); break; }
        case 1909: case 1910: case 1911: case 1912: case 1913:
        case 1914: case 1916: case 1917: case 1918: case 1919: { /* unary */
            Value v = vm_pop(vm);
            VmHyperDual a_h = {as_number(v), 0, 0, 0};
            if (v.type == VAL_HYPER_DUAL) a_h = *(VmHyperDual*)vm->heap.objects[v.as.ptr]->opaque.ptr;
            VmHyperDual* result = NULL;
            switch (fid) {
                case 1909: result = vm_hd_neg(hd_rs, &a_h); break;
                case 1910: result = vm_hd_sin(hd_rs, &a_h); break;
                case 1911: result = vm_hd_cos(hd_rs, &a_h); break;
                case 1912: result = vm_hd_exp(hd_rs, &a_h); break;
                case 1913: result = vm_hd_log(hd_rs, &a_h); break;
                case 1914: result = vm_hd_sqrt(hd_rs, &a_h); break;
                case 1916: result = vm_hd_abs(hd_rs, &a_h); break;
                case 1917: result = vm_hd_relu(hd_rs, &a_h); break;
                case 1918: result = vm_hd_sigmoid(hd_rs, &a_h); break;
                case 1919: result = vm_hd_tanh(hd_rs, &a_h); break;
            }
            if (!result) { vm_push(vm, NIL_VAL); break; }
            VM_PUSH_HEAP_OPAQUE(vm, HEAP_HYPER_DUAL, VAL_HYPER_DUAL, result); break; }
        case 1915: { /* pow(base, exp) */
            Value exp_val = vm_pop(vm), base_val = vm_pop(vm);
            VmHyperDual a_h = {as_number_vm(vm, base_val), 0, 0, 0};
            if (base_val.type == VAL_HYPER_DUAL) a_h = *(VmHyperDual*)vm->heap.objects[base_val.as.ptr]->opaque.ptr;
            VmHyperDual* result;
            if (exp_val.type == VAL_HYPER_DUAL) {
                VmHyperDual b_h = *(VmHyperDual*)vm->heap.objects[exp_val.as.ptr]->opaque.ptr;
                result = vm_hd_pow_hd(hd_rs, &a_h, &b_h);
            } else {
                result = vm_hd_pow(hd_rs, &a_h, as_number_vm(vm, exp_val));
            }
            if (!result) { vm_push(vm, NIL_VAL); break; }
            VM_PUSH_HEAP_OPAQUE(vm, HEAP_HYPER_DUAL, VAL_HYPER_DUAL, result); break; }
        case 1920: { /* from-double */
            Value v = vm_pop(vm);
            VmHyperDual* h = vm_hd_from_double(hd_rs, as_number(v));
            if (!h) { vm_push(vm, NIL_VAL); break; }
            VM_PUSH_HEAP_OPAQUE(vm, HEAP_HYPER_DUAL, VAL_HYPER_DUAL, h); break; }
        case 1921: { /* scale(scalar, hd) */
            Value hd_val = vm_pop(vm), scalar_val = vm_pop(vm);
            VmHyperDual a_h = {as_number(hd_val), 0, 0, 0};
            if (hd_val.type == VAL_HYPER_DUAL) a_h = *(VmHyperDual*)vm->heap.objects[hd_val.as.ptr]->opaque.ptr;
            VmHyperDual* result = vm_hd_scale(hd_rs, as_number(scalar_val), &a_h);
            if (!result) { vm_push(vm, NIL_VAL); break; }
            VM_PUSH_HEAP_OPAQUE(vm, HEAP_HYPER_DUAL, VAL_HYPER_DUAL, result); break; }
        default: vm_push(vm, NIL_VAL); break;
        }
        break;
    }

    /* ══════════════════════════════════════════════════════════════════════
     * AD Operations (390-409) — reverse-mode tape + forward-mode derivative
     * ══════════════════════════════════════════════════════════════════════ */
    case 2082: { /* ad-reset-counters! */
        vm->ad_primal_calls = 0;
        vm->ad_reverse_passes = 0;
        vm->ad_tape_allocations = 0;
        vm->ad_tape_nodes = 0;
        vm->ad_scalar_ad_nodes = 0;
        vm->ad_tensor_ad_nodes = 0;
        vm->ad_finite_difference_evals = 0;
        vm_push(vm, NIL_VAL);
        break;
    }
    case 2083: { vm_push(vm, INT_VAL((int64_t)vm->ad_primal_calls)); break; }
    case 2084: { vm_push(vm, INT_VAL((int64_t)vm->ad_reverse_passes)); break; }
    case 2085: { vm_push(vm, INT_VAL((int64_t)vm->ad_tape_allocations)); break; }
    case 2089: { vm_push(vm, INT_VAL((int64_t)vm->ad_scalar_ad_nodes)); break; }
    case 2090: { vm_push(vm, INT_VAL((int64_t)vm->ad_tensor_ad_nodes)); break; }
    case 2086: { vm_push(vm, INT_VAL((int64_t)vm->ad_finite_difference_evals)); break; }
    case 2088: { /* ad-note-finite-difference! — report ONE FD perturbation eval */
        vm->ad_finite_difference_evals++;
        vm_push(vm, NIL_VAL);
        break;
    }
    case 2087: { /* ad-counters -> ordered seven-entry association list */
        Value result = NIL_VAL;
        result = vm_cons_value(vm, vm_alist_entry(vm, "finite-difference-evals",
                               INT_VAL((int64_t)vm->ad_finite_difference_evals)), result);
        result = vm_cons_value(vm, vm_alist_entry(vm, "tape-nodes",
                               INT_VAL((int64_t)vm->ad_tape_nodes)), result);
        result = vm_cons_value(vm, vm_alist_entry(vm, "tensor-ad-nodes",
                               INT_VAL((int64_t)vm->ad_tensor_ad_nodes)), result);
        result = vm_cons_value(vm, vm_alist_entry(vm, "scalar-ad-nodes",
                               INT_VAL((int64_t)vm->ad_scalar_ad_nodes)), result);
        result = vm_cons_value(vm, vm_alist_entry(vm, "tape-allocations",
                               INT_VAL((int64_t)vm->ad_tape_allocations)), result);
        result = vm_cons_value(vm, vm_alist_entry(vm, "reverse-passes",
                               INT_VAL((int64_t)vm->ad_reverse_passes)), result);
        result = vm_cons_value(vm, vm_alist_entry(vm, "primal-calls",
                               INT_VAL((int64_t)vm->ad_primal_calls)), result);
        vm_push(vm, result);
        break;
    }
    case 390: { /* ad-tape-new */
        AdTape* tape = ad_tape_new(&vm->heap.regions);
        if (!tape) { vm_push(vm, NIL_VAL); break; }
        VM_PUSH_HEAP_OPAQUE(vm, HEAP_AD_TAPE, VAL_AD_TAPE, tape);
        break;
    }
    case 391: { /* ad-const(tape, value) */
        Value val = vm_pop(vm), tape_val = vm_pop(vm);
        AdTape* tape = vm_ad_tape_from_value(vm, tape_val);
        if (!tape) { vm_push(vm, NIL_VAL); break; }
        vm_push(vm, INT_VAL(ad_const(tape, as_number(val))));
        break;
    }
    case 392: { /* ad-var(tape, value) */
        Value val = vm_pop(vm), tape_val = vm_pop(vm);
        AdTape* tape = vm_ad_tape_from_value(vm, tape_val);
        if (!tape) { vm_push(vm, NIL_VAL); break; }
        vm_push(vm, INT_VAL(ad_var(tape, as_number(val))));
        break;
    }
    case 393: { /* derivative: (derivative f x) → f'(x) using forward-mode dual numbers */
        Value x_val = vm_pop(vm), f_val = vm_pop(vm);
        /* SW-06: `diff` compiles to this same native call (see
         * the retired compiler's historical "diff" entry, both aliased to fid 393), so
         * `(diff '(* x x) 'x)` — a QUOTED s-expression, not a callable —
         * reaches here as f_val. vm_ad_call_closure() -> vm_call_closure_
         * from_native() silently returns NIL_VAL for anything that isn't
         * VAL_CLOSURE, which then falls into "non-dual result = constant
         * function" below and pushes a fabricated 0 — indistinguishable
         * from a correct zero derivative. Symbolic differentiation of
         * already-quoted data is not implemented (v1.3.5 tracker); raise
         * instead of guessing. */
        if (f_val.type != VAL_CLOSURE) {
            vm_raise_error_msg(vm,
                "derivative: the first argument must be a callable function; "
                "symbolic differentiation of a quoted expression (e.g. "
                "(diff '(* x x) 'x)) is not yet implemented on the VM");
            break;
        }
        /* ADR-0027: inside a live pass, or at a point that is already a
         * carrier (a curried `(derivative (derivative f))`, a nested
         * holomorphic derivative), the pass runs as an order-1 level. This
         * replaces the refusal ESH-0369 had to raise for a flat carrier. */
        if (vm_ad_runs_as_level(vm, x_val)) {
            Value d = vm_derivative_level(vm, f_val, x_val);
            if (!vm->error) vm_push(vm, d);
            break;
        }
        /* SW-191: seed a complex evaluation point with the holomorphic unit
         * tangent dz=1, then return the complex tangent of the result. */
        if (x_val.type == VAL_COMPLEX) {
            VmComplex *z = (VmComplex*)vm->heap.objects[x_val.as.ptr]->opaque.ptr;
            VmComplex *seed = vm_complex_new_d(&vm->heap.regions,
                                               z->real, z->imag, 1.0, 0.0);
            if (!seed) { vm_push(vm, NIL_VAL); break; }
            Value complex_arg = vm_complex_value(vm, seed);
            Value result = vm_ad_call_closure(vm, f_val, &complex_arg, 1);
            if (result.type != VAL_COMPLEX || result.as.ptr < 0) {
                vm_raise_error_msg(vm, "derivative: complex function did not return a complex value");
                break;
            }
            Value dz = vm_ad_level_read(vm, result, 0, 1, 1, 0);
            if (!vm->error) vm_push(vm, dz);
            break;
        }
        /* Create dual number: x + 1ε
         *
         * ESH-0393: seeded via as_number_vm(), not as_number(). as_number()
         * knows only the IMMEDIATE tags, so a VAL_RATIONAL point silently
         * became 0.0 and `(derivative (lambda (x) (* x x)) 1/3)` answered 0 on
         * the VM where the native backend answers 0.666…. as_number_vm() is
         * the VM's own heap-aware coercion (it unwraps rationals and duals) and
         * was already what the gradient primitive used — the AD natives here
         * were simply inconsistent with it. Same change applies to the
         * jacobian/hessian/divergence/curl/laplacian/directional-derivative
         * point and direction reads below. */
        /* SW-85: seed EXACTLY when the point is exact. An exact point through
         * exactness-preserving arithmetic must give an exact derivative on
         * every substrate — native's Taylor-tower exact tier (ESH-0394) has
         * answered 2/3 here since #393 while the VM answered
         * 0.6666666666666666, numerically equal and silently less exact.
         * An inexact point takes the unchanged double path below. */
        VmDual* d = NULL;
        VmRational* xr = vm_exact_rational_of(vm, x_val);
        if (xr) d = vm_dual_make_exact_seed(&vm->heap.regions, xr);
        if (!d) d = vm_dual_make(&vm->heap.regions, as_number_vm(vm, x_val), 1.0);
        if (!d) { vm_push(vm, FLOAT_VAL(0)); break; }
        int32_t dptr = heap_alloc(&vm->heap);
        if (dptr < 0) { vm->error = 1; break; }
        vm->heap.objects[dptr]->type = HEAP_DUAL;
        vm->heap.objects[dptr]->opaque.ptr = d;
        Value dual_arg = (Value){.type = VAL_DUAL, .as.ptr = dptr};
        /* Call f(dual) via closure bridge */
        Value result = vm_ad_call_closure(vm, f_val, &dual_arg, 1);
        /* Extract tangent = derivative. An exact tangent survived every
         * operation the function applied, so it is pushed as an exact Value;
         * the moment any transcendental ran, the exact halves are gone and
         * this falls back to the double — R7RS contagion, decided by the
         * carrier rather than re-derived here. */
        {
            Value dv = vm_ad_level_read(vm, result, 0, 1, 1, xr != NULL);
            if (!vm->error) vm_push(vm, dv);
        }
        break;
    }
    case 394: case 395: case 396: case 397: { /* ad-add, ad-sub, ad-mul, ad-div(tape, left, right) */
        Value right = vm_pop(vm), left = vm_pop(vm), tape_val = vm_pop(vm);
        AdTape* tape = vm_ad_tape_from_value(vm, tape_val);
        if (!tape) { vm_push(vm, NIL_VAL); break; }
        int result = -1;
        switch (fid) {
            case 394: result = ad_add(tape, (int)left.as.i, (int)right.as.i); break;
            case 395: result = ad_sub(tape, (int)left.as.i, (int)right.as.i); break;
            case 396: result = ad_mul(tape, (int)left.as.i, (int)right.as.i); break;
            case 397: result = ad_div(tape, (int)left.as.i, (int)right.as.i); break;
        }
        vm_push(vm, INT_VAL(result));
        break;
    }
    case 398: case 399: case 400: case 401: case 402:
    case 403: case 404: case 405: case 406: case 407: { /* ad unary ops(tape, node) */
        Value node = vm_pop(vm), tape_val = vm_pop(vm);
        AdTape* tape = vm_ad_tape_from_value(vm, tape_val);
        if (!tape) { vm_push(vm, NIL_VAL); break; }
        int result = -1;
        int idx = (int)node.as.i;
        switch (fid) {
            case 398: result = ad_sin(tape, idx); break;
            case 399: result = ad_cos(tape, idx); break;
            case 400: result = ad_exp(tape, idx); break;
            case 401: result = ad_log(tape, idx); break;
            case 402: result = ad_sqrt(tape, idx); break;
            case 403: result = ad_neg(tape, idx); break;
            case 404: result = ad_abs(tape, idx); break;
            case 405: result = ad_relu(tape, idx); break;
            case 406: result = ad_sigmoid(tape, idx); break;
            case 407: result = ad_tanh(tape, idx); break;
        }
        vm_push(vm, INT_VAL(result));
        break;
    }
    case 408: { /* ad-backward(tape, output_node) */
        Value node = vm_pop(vm), tape_val = vm_pop(vm);
        AdTape* tape = vm_ad_tape_from_value(vm, tape_val);
        if (!tape) { vm_push(vm, NIL_VAL); break; }
        ad_backward(tape, (int)node.as.i);
        vm_push(vm, NIL_VAL); /* backward is side-effectful */
        break;
    }
    case 409: { /* ad-gradient(tape, node) → gradient value */
        Value node = vm_pop(vm), tape_val = vm_pop(vm);
        AdTape* tape = vm_ad_tape_from_value(vm, tape_val);
        if (!tape) { vm_push(vm, FLOAT_VAL(0.0)); break; }
        int idx = (int)node.as.i;
        if (idx >= 0 && idx < tape->len) {
            vm_push(vm, FLOAT_VAL(tape->nodes[idx].gradient));
        } else {
            vm_push(vm, FLOAT_VAL(0.0));
        }
        break;
    }
    case 1841: { /* ad-tape-release(tape) - VM arena-backed logical release */
        Value tape_val = vm_pop(vm);
        if (tape_val.type == VAL_AD_TAPE && is_heap_type(vm, tape_val, HEAP_AD_TAPE)) {
            vm->heap.objects[tape_val.as.ptr]->opaque.ptr = NULL;
        }
        vm_push(vm, NIL_VAL);
        break;
    }
    case 1842: { /* ad-node-value/ad-value(tape, node) → forward value */
        Value node = vm_pop(vm), tape_val = vm_pop(vm);
        AdTape* tape = vm_ad_tape_from_value(vm, tape_val);
        if (!tape) { vm_push(vm, FLOAT_VAL(0.0)); break; }
        vm_push(vm, FLOAT_VAL(ad_get_value(tape, (int)node.as.i)));
        break;
    }
    case 1843: { /* ad-tape-length(tape) */
        Value tape_val = vm_pop(vm);
        AdTape* tape = vm_ad_tape_from_value(vm, tape_val);
        vm_push(vm, INT_VAL(tape ? tape->len : 0));
        break;
    }
    case 1844: { /* ad-pow(tape, base_node, exponent_node) */
        Value exponent = vm_pop(vm), base = vm_pop(vm), tape_val = vm_pop(vm);
        AdTape* tape = vm_ad_tape_from_value(vm, tape_val);
        if (!tape) { vm_push(vm, NIL_VAL); break; }
        vm_push(vm, INT_VAL(ad_pow(tape, (int)base.as.i, (int)exponent.as.i)));
        break;
    }
    case 1849: { /* dual? */
        Value value = vm_pop(vm);
        vm_push(vm, BOOL_VAL(value.type == VAL_DUAL));
        break;
    }

    /* ══════════════════════════════════════════════════════════════════════
     * Tensor Core Operations (410-420)
     * ══════════════════════════════════════════════════════════════════════ */
    /* ── (tensor ...) constructor (fids 473/474) ───────────────────────────
     *
     * `tensor` is NOT make-tensor. The language spells it variadically, either
     * as leading exact-integer DIMS followed by exactly product(dims) values —
     * (tensor 2 2 1.0 2.0 3.0 4.0) is the 2x2 matrix — or as a bare list of
     * values, (tensor 1.3 -0.7), or as a single rectangular nested collection.
     * The VM's BUILTINS table aliased the name to make-tensor's 2-arg native
     * (fid 410), so it read only the FIRST TWO arguments and every form was
     * silently wrong: (tensor 2 2 1.0 2.0 3.0 4.0) built the 2-element tensor
     * #(2 2), (tensor 4 0.5 -1.0 2.0 1.5) built four copies of 0.5, and a
     * nested list produced (). PARITY.tsv nonetheless claimed vm-supported.
     *
     * Dims-vs-values is resolved exactly as the native path does: take the
     * LONGEST prefix of leading exact integers whose product equals the number
     * of remaining arguments. Nothing matching means the arguments are a flat
     * vector of values. (tensor 1 2) is therefore shape (1) holding 2, while
     * (tensor 2 3) is the flat #(2 3) — 2*3 != 0 and 2 != 1.
     */
    case 473: case 474: {
        /* 473: the (tensor a b c ...) special form passes its arguments as a
         *      list, built by the compiler.
         * 474: the first-class `tensor` closure passes ONE value, which is
         *      treated as that single argument. */
        Value arg_src = vm_pop(vm);
        /* The argument list is sized from the CALL: a variadic constructor's
         * arity must be governed by how many arguments were written, not by a
         * fixed `Value args[N]` (which clamped the walk and silently dropped
         * every argument past N). */
        int n_args = 0;
        Value* args = NULL;
        if (fid == 473) {
            int64_t n_avail = 0;
            for (Value c = arg_src; c.type == VAL_PAIR && is_valid_heap_ptr(vm, c.as.ptr);
                 c = vm->heap.objects[c.as.ptr]->cons.cdr) n_avail++;
            args = vm_ad_arg_slots(vm, n_avail);
            if (n_avail > 0 && !args) { vm_raise_error_msg(vm, "tensor: allocation failed"); break; }
            Value cur = arg_src;
            while (cur.type == VAL_PAIR && n_args < (int)n_avail) {
                args[n_args++] = vm->heap.objects[cur.as.ptr]->cons.car;
                cur = vm->heap.objects[cur.as.ptr]->cons.cdr;
            }
        } else {
            args = vm_ad_arg_slots(vm, 1);
            if (!args) { vm_raise_error_msg(vm, "tensor: allocation failed"); break; }
            args[n_args++] = arg_src;
        }
        if (n_args == 0 || !args) {
            vm_raise_error_msg(vm, "tensor: needs at least one argument");
            break;
        }

        /* A single collection argument is a nested-collection literal. */
        if (n_args == 1 && vm_tensor_collection_len(vm, args[0]) >= 0) {
            const char* nest_err = NULL;
            VmTensor* nested = vm_tensor_from_nested(vm, args[0], &nest_err);
            if (!nested) {
                vm_raise_error_msg(vm, nest_err ? nest_err
                    : "tensor: not a rectangular nested collection");
                break;
            }
            VM_PUSH_TENSOR(vm, nested);
            break;
        }

        /* Longest leading run of exact integers that can serve as dims. */
        int max_dims = n_args - 1;
        if (max_dims > VM_TENSOR_MAX_DIMS) max_dims = VM_TENSOR_MAX_DIMS;
        int n_leading = 0;
        while (n_leading < max_dims && args[n_leading].type == VAL_INT
               && args[n_leading].as.i > 0)
            n_leading++;

        int64_t shape[VM_TENSOR_MAX_DIMS];
        int n_dims = 0, first_value = 0;
        for (int k = n_leading; k >= 1 && n_dims == 0; k--) {
            int64_t product = 1;
            for (int i = 0; i < k; i++) {
                if (product > INT64_MAX / args[i].as.i) { product = -1; break; }
                product *= args[i].as.i;
            }
            if (product != (int64_t)(n_args - k)) continue;
            for (int i = 0; i < k; i++) shape[i] = args[i].as.i;
            n_dims = k;
            first_value = k;
        }
        if (n_dims == 0) { /* flat vector of values */
            shape[0] = n_args; n_dims = 1; first_value = 0;
        }

        VmTensor* t = vm_tensor_new(&vm->heap.regions, shape, n_dims);
        if (!t) { vm_push(vm, NIL_VAL); break; }
        /* Every element goes through the slot store boundary: a derivative
         * carrier is kept whole instead of being read as its primal (SW-197),
         * and a value that is not a number is refused rather than stored as
         * the 0.0 as_number_vm answers for it. */
        int stored = 1;
        for (int64_t i = 0; i < t->total && stored; i++)
            stored = vm_tensor_store_value(vm, t, i, args[first_value + i]);
        if (!stored) {
            vm_raise_error_msg(vm, "tensor: value has no representation in a numeric tensor slot");
            break;
        }
        VM_PUSH_TENSOR(vm, t);
        break;
    }
    case 410: { /* make-tensor(shape, fill) */
        Value fill = vm_pop(vm), shape_val = vm_pop(vm);
        int n_dims = 0;
        /* MS-04 / SW-166: as_number_vm (not the heap-blind as_number) so a
         * fill value that is an exact rational or bignum, e.g.
         * (make-tensor (list 2 2) 1/2), converts to its correctly-rounded
         * double rather than silently reading as 0.0. */
        int64_t* shape = vm_extract_tensor_shape_dyn(vm, shape_val, &n_dims);
        if (!shape || n_dims == 0) {
            vm_raise_error_msg(vm, "make-tensor: invalid shape");
            break;
        }
        VmTensor* t = vm_tensor_fill(&vm->heap.regions, shape, n_dims, as_number_vm(vm, fill));
        if (!t) {
            vm_raise_error_msg(vm, "make-tensor: invalid or overflowing shape");
            break;
        }        VM_PUSH_TENSOR(vm, t);
        break;
    }
    case 478: { /* tensor-apply: ordinary callable invocation per scalar. */
        Value callable = vm_pop(vm), input = vm_pop(vm);
        /* Validate even an empty input. No spelling-based substitutions. */
        if (callable.type != VAL_CLOSURE && callable.type != VAL_PARAMETER_OBJ &&
            callable.type != VAL_CONTINUATION) {
            vm_raise_error_msg(vm, "tensor-apply: expected a callable"); break;
        }
        VmTensor* source = vm_tensor_operand_carrier(vm, input, "tensor-apply");
        if (!source) break;
        VmTensor* output = vm_tensor_new(&vm->heap.regions, source->shape, source->n_dims);
        if (!output) { vm_raise_error_msg(vm, "tensor-apply: allocation failed"); break; }
        for (int64_t i = 0; i < source->total && !vm->error; ++i) {
            Value element = source->dual_data
                ? vm_make_taylor_val(vm, &source->dual_data[i])
                : FLOAT_VAL(source->data[i]);
            Value mapped = vm_call_closure_from_native(vm, callable, &element, 1);
            if (vm->error) break;
            if (mapped.type == VAL_DUAL && !output->dual_data) {
                output->dual_data = (VmDual*)vm_alloc(&vm->heap.regions,
                    (size_t)source->total * sizeof(VmDual));
                if (!output->dual_data) {
                    vm_raise_error_msg(vm, "tensor-apply: allocation failed"); break;
                }
                memset(output->dual_data, 0, (size_t)source->total * sizeof(VmDual));
                for (int64_t j = 0; j < i; ++j)
                    output->dual_data[j].primal = output->data[j];
                output->dtype = VM_TENSOR_DTYPE_DUAL;
            }
            output->data[i] = as_number_vm(vm, mapped);
            if (output->dual_data) output->dual_data[i] = vm_dual_operand(vm, mapped);
        }
        if (!vm->error) VM_PUSH_TENSOR(vm, output);
        break;
    }
    case 411: { /* tensor-ref(tensor, indices) — flat or multi-dim access */
        Value idx_val = vm_pop(vm), t_val = vm_pop(vm);
        VmTensor* t = vm_tensor_operand_carrier(vm, t_val, "tensor-ref");
        if (!t) break;   /* raised: push nothing */
        /* Single int/float index: flat access; list: multi-dim */
        if (idx_val.type == VAL_INT || idx_val.type == VAL_FLOAT) {
            int64_t flat = (int64_t)as_number(idx_val);
            /* Parity contract: out of range is a catchable error (the native
             * codegen has always raised here; the VM used to fabricate 0.0). */
            if (flat < 0 || flat >= t->total) {
                vm_raise_error_msg(vm, "tensor-ref: index out of bounds");
                break;
            }
            vm_push(vm, vm_tensor_element_value(vm, t, flat));
        } else if (idx_val.type == VAL_PAIR || idx_val.type == VAL_VECTOR) {
            /* Multi-dim index, given as a list or a vector.  Same bounds
             * contract as the flat path above: vm_tensor_ref() answers 0.0 for
             * a bad rank or an out-of-range index, which fabricates a value.
             * The index vector is read at its own length, so indexing a
             * rank-N tensor works for every N. */
            int nd = 0;
            int64_t* indices = vm_extract_shape_dyn(vm, idx_val, &nd);
            if (!indices) { vm_raise_error_msg(vm, "tensor-ref: index must be an integer, list or vector"); break; }
            if (!vm_tensor_indices_in_range(t, indices, nd)) {
                vm_raise_error_msg(vm, "tensor-ref: index out of bounds");
                break;
            }
            int64_t flat = vm_tensor_flat_offset(t, indices, nd);
            vm_push(vm, vm_tensor_element_value(vm, t, flat));
        } else {
            /* Anything else is not an index — fabricating 0.0 hid the mistake. */
            vm_raise_error_msg(vm, "tensor-ref: index must be an integer, list or vector");
        }
        break;
    }
    case 412: { /* tensor-set!(tensor, indices, value) — mutates in place, so the
                 * operand must already be a real tensor: coercing a vector here
                 * would silently mutate a throwaway copy and drop the write. */
        Value val = vm_pop(vm), idx_val = vm_pop(vm), t_val = vm_pop(vm);
        if (t_val.type != VAL_TENSOR) {
            fprintf(stderr, "ERROR: tensor-set!: expected a tensor operand\n");
            vm->error = 1; vm_push(vm, NIL_VAL); break;
        }
        VmTensor* t = vm_tensor_operand(vm, t_val, "tensor-set!");
        if (!t) break;   /* raised: push nothing */
        /* Sized from the index itself, so a rank-N index works for every N; a
         * bare scalar still becomes a rank-1 index inside the helper, which is
         * what the fixed `int64_t indices[8]` form did explicitly. */
        int n = 0;
        int64_t* indices = vm_extract_shape_dyn(vm, idx_val, &n);
        if (!indices || n == 0) {
            vm_raise_error_msg(vm, "tensor-set!: index must be an integer, list or vector");
            break;
        }
        /* ADR-0020 slot store boundary: MS-04 / SW-166 made an exact rational
         * or bignum convert to its correctly-rounded double here; a value with
         * no real-number representation is now refused rather than stored as
         * the 0.0 as_number_vm() answers for it. */
        double slot = 0.0;
        if (!vm_tensor_slot_value(vm, val, &slot)) {
            vm_raise_error_msg(vm, "tensor-set!: value has no representation in a numeric "
                                   "tensor slot (a tensor-backed vector holds real numbers only)");
            break;
        }
        /* Bounds contract (#356): an out-of-range write is a catchable error on
         * every substrate.  vm_tensor_set() returns silently instead, so an
         * out-of-range tensor-set! was a NO-OP the program could not detect. */
        if (n == 1 && t->n_dims != 1) {
            /* Single index against a rank>1 tensor is flat addressing, matching
             * tensor-ref's flat path. */
            if (indices[0] < 0 || indices[0] >= t->total) {
                vm_raise_error_msg(vm, "tensor-set!: index out of bounds");
                break;
            }
            t->data[indices[0]] = slot;
            vm_push(vm, NIL_VAL);
            break;
        }
        if (!vm_tensor_indices_in_range(t, indices, n)) {
            vm_raise_error_msg(vm, "tensor-set!: index out of bounds");
            break;
        }
        vm_tensor_set(t, indices, n, slot);
        vm_push(vm, NIL_VAL);
        break;
    }
    case 413: { /* tensor-shape → list */
        Value t_val = vm_pop(vm);
        VmTensor* t = vm_tensor_operand_carrier(vm, t_val, "tensor-shape");
        if (!t) break;   /* raised: push nothing */
        Value result = NIL_VAL;
        for (int i = t->n_dims - 1; i >= 0; i--) {
            int32_t p = heap_alloc(&vm->heap);
            if (p < 0) { vm->error = 1; break; }
            vm->heap.objects[p]->type = HEAP_CONS;
            vm->heap.objects[p]->cons.car = INT_VAL(t->shape[i]);
            vm->heap.objects[p]->cons.cdr = result;
            result = PAIR_VAL(p);
        }
        vm_push(vm, result);
        break;
    }
    case 414: { /* tensor-data → flat list (for small tensors) */
        Value t_val = vm_pop(vm);
        VmTensor* t = vm_tensor_operand_carrier(vm, t_val, "tensor-data");
        if (!t) break;   /* raised: push nothing */
        /* A VECTOR of the elements, matching native — this used to build a
         * LIST, so (tensor-data t) printed (1 2 3 4) against native's
         * #(1 2 3 4) and any vector-ref of the result failed on the VM only.
         * Also drops the silent 1024-element truncation: a large tensor
         * returned a short vector with no diagnostic. */
        int64_t count = t->total < 0 ? 0 : t->total;
        int32_t vp = heap_alloc(&vm->heap);
        if (vp < 0) { vm->error = 1; break; }
        VmVector* vec = (VmVector*)vm_alloc(&vm->heap.regions, sizeof(VmVector));
        if (!vec) { vm->error = 1; break; }
        vec->len = (int)count; vec->cap = (int)count;
        vec->items = (Value*)vm_alloc(&vm->heap.regions,
                                      (size_t)(count > 0 ? count : 1) * sizeof(Value));
        if (!vec->items) { vm->error = 1; break; }
        for (int64_t i = 0; i < count; i++)
            vec->items[i] = t->dual_data ? vm_make_taylor_val(vm, &t->dual_data[i])
                                         : FLOAT_VAL(t->data[i]);
        vm->heap.objects[vp]->type = HEAP_VECTOR;
        vm->heap.objects[vp]->opaque.ptr = vec;
        vm_push(vm, (Value){.type = VAL_VECTOR, .as.ptr = vp});
        break;
    }
    case 415: { /* reshape(tensor, new_shape) */
        Value shape_val = vm_pop(vm), t_val = vm_pop(vm);
        VmTensor* t = vm_tensor_operand_carrier(vm, t_val, "reshape");
        if (!t) break;   /* raised: push nothing */
        int n = 0;
        int64_t* shape = vm_extract_tensor_shape_dyn(vm, shape_val, &n);
        VmTensor* out = shape ? vm_tensor_reshape(&vm->heap.regions, t, shape, n) : NULL;
        if (!out) {
            vm_raise_error_msg(vm, "reshape: invalid shape or element-count mismatch");
            break;
        }
        VM_PUSH_TENSOR(vm, out);
        break;
    }
    case 416: { /* transpose */
        Value t_val = vm_pop(vm);
        VmTensor* t = vm_tensor_operand(vm, t_val, "transpose");
        if (!t) break;   /* raised: push nothing */
        VmTensor* out = vm_gpu_try_transpose(&vm->heap.regions, t);
        if (!out) out = vm_tensor_transpose(&vm->heap.regions, t);
        if (!out) { vm_push(vm, NIL_VAL); break; }
        VM_PUSH_TENSOR(vm, out);
        break;
    }
    case 417: { /* zeros(shape) */
        Value shape_val = vm_pop(vm);
        int n = 0;
        int64_t* shape = vm_extract_tensor_shape_dyn(vm, shape_val, &n);
        if (!shape || n == 0) {
            vm_raise_error_msg(vm, "zeros: invalid shape");
            break;
        }
        VmTensor* t = vm_tensor_zeros(&vm->heap.regions, shape, n);
        if (!t) {
            vm_raise_error_msg(vm, "zeros: invalid or overflowing shape");
            break;
        }
        VM_PUSH_TENSOR(vm, t);
        break;
    }
    case 418: { /* ones(shape) */
        Value shape_val = vm_pop(vm);
        int n = 0;
        int64_t* shape = vm_extract_tensor_shape_dyn(vm, shape_val, &n);
        if (!shape || n == 0) {
            vm_raise_error_msg(vm, "ones: invalid shape");
            break;
        }
        VmTensor* t = vm_tensor_ones(&vm->heap.regions, shape, n);
        if (!t) {
            vm_raise_error_msg(vm, "ones: invalid or overflowing shape");
            break;
        }
        VM_PUSH_TENSOR(vm, t);
        break;
    }
    case 419: { /* arange(start, stop, step) */
        Value step = vm_pop(vm), stop = vm_pop(vm), start = vm_pop(vm);
        VmTensor* t = vm_tensor_arange(&vm->heap.regions, as_number(start), as_number(stop), as_number(step));
        if (!t) { vm_push(vm, NIL_VAL); break; }
        VM_PUSH_TENSOR(vm, t);
        break;
    }
    case 420: { /* flatten */
        Value t_val = vm_pop(vm);
        VmTensor* t = vm_tensor_operand(vm, t_val, "flatten");
        if (!t) break;   /* raised: push nothing */
        VmTensor* out = vm_tensor_flatten(&vm->heap.regions, t);
        if (!out) { vm_push(vm, NIL_VAL); break; }
        VM_PUSH_TENSOR(vm, out);
        break;
    }
    case 421: { /* tensor-dtype(tensor) -> symbol name */
        Value t_val = vm_pop(vm);
        if (!is_heap_type(vm, t_val, HEAP_TENSOR)) { vm_push(vm, NIL_VAL); break; }
        VmTensor* t = (VmTensor*)vm->heap.objects[t_val.as.ptr]->opaque.ptr;
        if (!t) { vm_push(vm, NIL_VAL); break; }
        vm_push(vm, vm_string_value(vm, vm_tensor_dtype_name(t->dtype), -1));
        break;
    }
    case 422: { /* tensor-cast(tensor, dtype) */
        Value dtype_val = vm_pop(vm), t_val = vm_pop(vm);
        if (!is_heap_type(vm, t_val, HEAP_TENSOR)) { vm_push(vm, NIL_VAL); break; }
        VmTensor* t = (VmTensor*)vm->heap.objects[t_val.as.ptr]->opaque.ptr;
        VmString* dtype_name = vm_value_as_string(vm, dtype_val);
        if (!t || !dtype_name) { vm_push(vm, NIL_VAL); break; }
        if (vm_tensor_dtype_name_is_exact(dtype_name->data)) {
            vm_raise_error_msg(vm, "tensor-cast: the exact tensor element type runs on the "
                                   "native engines; it is planned for the bytecode VM in v1.4.1");
            break;
        }
        VmTensor* out = vm_tensor_cast_dtype(&vm->heap.regions, t,
                                             vm_tensor_dtype_from_name(dtype_name->data));
        if (!out) { vm_push(vm, NIL_VAL); break; }
        VM_PUSH_TENSOR(vm, out);
        break;
    }
    case 423: { /* make-tensor(shape, fill, dtype) */
        Value dtype_val = vm_pop(vm), fill = vm_pop(vm), shape_val = vm_pop(vm);
        int n_dims = 0;
        int64_t* shape = vm_extract_tensor_shape_dyn(vm, shape_val, &n_dims);
        VmString* dtype_name = vm_value_as_string(vm, dtype_val);
        if (!shape || n_dims == 0 || !dtype_name) { vm_raise_error_msg(vm, "make-tensor: invalid shape or dtype"); break; }
        if (vm_tensor_dtype_name_is_exact(dtype_name->data)) {
            vm_raise_error_msg(vm, "make-tensor: the exact tensor element type runs on the "
                                   "native engines; it is planned for the bytecode VM in v1.4.1");
            break;
        }
        VmTensor* t = vm_tensor_fill(&vm->heap.regions, shape, n_dims, as_number(fill));
        if (!t) { vm_raise_error_msg(vm, "make-tensor: invalid shape or allocation limit"); break; }
        t->dtype = vm_tensor_dtype_from_name(dtype_name->data);
        for (int64_t i = 0; i < t->total; i++) {
            t->data[i] = vm_tensor_quantize_value(t->data[i], t->dtype);
        }
        VM_PUSH_TENSOR(vm, t);
        break;
    }

    /* ══════════════════════════════════════════════════════════════════════
     * Tensor Operations (440-469)
     * ══════════════════════════════════════════════════════════════════════ */
    case 440: { /* matmul — GPU dispatch if tensor is large enough */
        Value b_val = vm_pop(vm), a_val = vm_pop(vm);
        VmTensor* a = vm_tensor_operand_carrier(vm, a_val, "matmul");
        if (!a) break;   /* raised: push nothing */
        VmTensor* b = vm_tensor_operand_carrier(vm, b_val, "matmul");
        if (!b) break;   /* raised: push nothing */
        vm_push_matmul(vm, a, b);
        break;
    }
    case 441: case 442: case 443: case 444: case 445: case 446: case 447: { /* tensor binary: +,-,*,/,pow,max,min */
        Value b_val = vm_pop(vm), a_val = vm_pop(vm);
        VmTensor* a = vm_tensor_operand_carrier(vm, a_val, "tensor-binary-op");
        if (!a) break;   /* raised: push nothing */
        VmTensor* b = vm_tensor_operand_carrier(vm, b_val, "tensor-binary-op");
        if (!b) break;   /* raised: push nothing */
        const int bin_tangent = vm_tensor_has_tangent(a) || vm_tensor_has_tangent(b);
        int64_t broadcast_shape[16];
        int64_t broadcast_rank = 0;
        int64_t broadcast_total = 0;
        if (!eshkol_tensor_broadcast_shape(a->shape, a->n_dims, b->shape, b->n_dims,
                                           broadcast_shape, &broadcast_rank,
                                           &broadcast_total)) {
            vm_raise_error_msg(vm, "tensor-binary-op: incompatible or overflowing shapes");
            break;
        }
        (void)broadcast_rank;
        (void)broadcast_total;
        /* GPU dispatch for add/sub/mul/div (ops 0-3) */
        VmTensor* out = NULL;
        static const int gpu_binary_ops[] = {0,1,2,3,-1,-1,-1}; /* add,sub,mul,div,pow,max,min */
        int gpu_op = gpu_binary_ops[fid - 441];
        if (gpu_op >= 0) out = vm_gpu_try_binary(&vm->heap.regions, a, b, gpu_op);
        if (!out) switch (fid) {
            case 441: out = vm_tensor_add(&vm->heap.regions, a, b); break;
            case 442: out = vm_tensor_sub(&vm->heap.regions, a, b); break;
            case 443: out = vm_tensor_mul(&vm->heap.regions, a, b); break;
            case 444: out = vm_tensor_div(&vm->heap.regions, a, b); break;
            case 445: out = vm_tensor_pow(&vm->heap.regions, a, b); break;
            case 446: out = vm_tensor_maximum(&vm->heap.regions, a, b); break;
            case 447: out = vm_tensor_minimum(&vm->heap.regions, a, b); break;
        }
        if (!out) { vm_raise_error_msg(vm, "tensor operation: invalid shape or allocation limit"); break; }
        out->dtype = vm_tensor_promote_dtype(a, b);
        if (bin_tangent && fid <= 444) {
            /* d(a+b) = da+db, d(a-b) = da-db, d(ab) = da b + a db,
             * d(a/b) = (da b - a db) / b^2, on the same broadcasting kernels. */
            VmRegionStack* rs = &vm->heap.regions;
            VmTensor* ta = vm_tensor_tangent_of(vm, a, "tensor-binary-op");
            VmTensor* tb = ta ? vm_tensor_tangent_of(vm, b, "tensor-binary-op") : NULL;
            if (!ta || !tb) break;
            VmTensor* tout = NULL;
            switch (fid) {
                case 441: tout = vm_tensor_add(rs, ta, tb); break;
                case 442: tout = vm_tensor_sub(rs, ta, tb); break;
                case 443: {
                    VmTensor* l = vm_tensor_mul(rs, ta, b);
                    VmTensor* r = vm_tensor_mul(rs, a, tb);
                    tout = (l && r) ? vm_tensor_add(rs, l, r) : NULL;
                    break;
                }
                case 444: {
                    VmTensor* l = vm_tensor_mul(rs, ta, b);
                    VmTensor* r = vm_tensor_mul(rs, a, tb);
                    VmTensor* num = (l && r) ? vm_tensor_sub(rs, l, r) : NULL;
                    VmTensor* den = vm_tensor_mul(rs, b, b);
                    tout = (num && den) ? vm_tensor_div(rs, num, den) : NULL;
                    break;
                }
            }
            if (!tout || !vm_tensor_attach_tangent(vm, out, tout)) {
                vm_raise_error_msg(vm, "tensor-binary-op: could not propagate the derivative");
                break;
            }
        } else if (bin_tangent && fid >= 445) {
            out = vm_tensor_binary_special_tangent(vm, a, b, out, fid);
            if (!out) break;
        }
        VM_PUSH_TENSOR(vm, out);
        break;
    }
    case 448: { /* batch-matmul */
        Value b_val = vm_pop(vm), a_val = vm_pop(vm);
        VmTensor* a = vm_tensor_operand(vm, a_val, "batch-matmul");
        if (!a) break;   /* raised: push nothing */
        VmTensor* b = vm_tensor_operand(vm, b_val, "batch-matmul");
        if (!b) break;   /* raised: push nothing */
        VmTensor* out = vm_tensor_batch_matmul(&vm->heap.regions, a, b);
        if (!out) { vm_push(vm, NIL_VAL); break; }
        VM_PUSH_TENSOR(vm, out);
        break;
    }
    case 449: { /* dot */
        Value b_val = vm_pop(vm), a_val = vm_pop(vm);
        VmTensor* a = vm_tensor_operand_carrier(vm, a_val, "tensor-dot");
        if (!a) break;   /* raised: push nothing */
        VmTensor* b = vm_tensor_operand_carrier(vm, b_val, "tensor-dot");
        if (!b) break;   /* raised: push nothing */
        if (a->n_dims != 1 || b->n_dims != 1) {
            char message[128];
            int rank = (a->n_dims != 1 && a->n_dims != 2) ? a->n_dims : b->n_dims;
            if (rank != 1 && rank != 2) {
                snprintf(message, sizeof message,
                         "tensor-dot: only supports 1D and 2D tensors (got %dD)", rank);
                vm_raise_error_msg(vm, message);
                break;
            }
            int64_t inner_a = a->shape[a->n_dims - 1];
            if (inner_a != b->shape[0]) {
                snprintf(message, sizeof message,
                         "tensor-dot: matmul inner dimensions mismatch (%lld vs %lld)",
                         (long long)inner_a, (long long)b->shape[0]);
                vm_raise_error_msg(vm, message);
                break;
            }
            vm_push_matmul(vm, a, b);
            break;
        }
        if (a->total != b->total) {
            int scheme_vector = a_val.type == VAL_VECTOR &&
                vm->heap.objects[a_val.as.ptr]->opaque.subtype != VM_SUBTYPE_TENSOR_LITERAL;
            vm_raise_error_msg(vm, scheme_vector
                ? "tensor-dot: Scheme vector lengths must match"
                : "tensor-dot: tensor ranks and extents must match");
            break;
        }
        double dot_value = vm_tensor_dot(a, b);
        if (vm_tensor_has_tangent(a) || vm_tensor_has_tangent(b)) {
            /* d(a . b) = da . b + a . db */
            VmTensor* ta = vm_tensor_tangent_of(vm, a, "tensor-dot");
            VmTensor* tb = ta ? vm_tensor_tangent_of(vm, b, "tensor-dot") : NULL;
            if (!ta || !tb) break;
            vm_push(vm, vm_real_result(vm, dot_value, vm_tensor_dot(ta, b) + vm_tensor_dot(a, tb)));
        } else {
            vm_push(vm, FLOAT_VAL(dot_value));
        }
        break;
    }
    case 450: case 451: case 452: case 453: case 454: case 455: { /* tensor unary: neg,abs,sqrt,exp,log,sin,cos */
        Value t_val = vm_pop(vm);
        VmTensor* t = vm_tensor_operand_carrier(vm, t_val, "tensor-unary-op");
        if (!t) break;   /* raised: push nothing */
        VmTensor* out = NULL;
        switch (fid) {
            case 450: out = vm_tensor_neg(&vm->heap.regions, t); break;
            case 451: out = vm_tensor_abs(&vm->heap.regions, t); break;
            case 452: out = vm_tensor_sqrt_op(&vm->heap.regions, t); break;
            case 453: out = vm_tensor_exp_op(&vm->heap.regions, t); break;
            case 454: out = vm_tensor_log_op(&vm->heap.regions, t); break;
            case 455: out = vm_tensor_sin_op(&vm->heap.regions, t); break;
        }
        if (!out) { vm_push(vm, NIL_VAL); break; }
        out = vm_tensor_unary_with_tangent(vm, t, out, fid, "tensor-unary-op: could not propagate the derivative");
        if (!out) break;
        VM_PUSH_TENSOR(vm, out);
        break;
    }
    case 456: { /* scale(tensor, scalar) */
        Value scalar = vm_pop(vm), t_val = vm_pop(vm);
        VmTensor* t = vm_tensor_operand_carrier(vm, t_val, "tensor-scale");
        if (!t) break;   /* raised: push nothing */
        double sv, dsv;
        if (!vm_real_with_tangent(vm, scalar, &sv, &dsv, "tensor-scale")) break;
        VmTensor* out = vm_tensor_scale(&vm->heap.regions, t, sv);
        if (!out) { vm_push(vm, NIL_VAL); break; }
        if (dsv != 0.0 || vm_tensor_has_tangent(t)) {
            /* d(s t) = s dt + ds t */
            VmRegionStack* rs = &vm->heap.regions;
            VmTensor* tt = vm_tensor_tangent_of(vm, t, "tensor-scale");
            if (!tt) break;
            VmTensor* l = vm_tensor_scale(rs, tt, sv);
            VmTensor* r = vm_tensor_scale(rs, t, dsv);
            VmTensor* tout = (l && r) ? vm_tensor_add(rs, l, r) : NULL;
            if (!tout || !vm_tensor_attach_tangent(vm, out, tout)) {
                vm_raise_error_msg(vm, "tensor-scale: could not propagate the derivative");
                break;
            }
        }
        VM_PUSH_TENSOR(vm, out);
        break;
    }
    case 457: case 458: case 459: case 460: { /* reduce: sum,mean,max,min (tensor, axis list) */
        Value axis_arg = vm_pop(vm), t_val = vm_pop(vm);
        VmTensor* t = vm_tensor_operand_carrier(vm, t_val, "tensor-reduce");
        if (!t) break;   /* raised: push nothing */
        /* The second operand is the wrappers' optional-argument list (the
         * prelude's tensor-sum/-mean/-max/-min and gpu-reduce): '() means no
         * axis, a FULL reduction to a number, as on native; (axis ...) carries
         * the axis the program wrote, negative ones counted from the last.
         * Because "no axis" is the shape of the list and never a value, every
         * value a program can write -- #f and the unspecified value included
         * -- is an axis operand and is checked as one. A bare value (a direct
         * call of the private name) is taken as the axis itself. */
        int full = axis_arg.type == VAL_NIL;
        Value axis_val = axis_arg;
        if (axis_arg.type == VAL_PAIR && is_valid_heap_ptr(vm, axis_arg.as.ptr)) {
            HeapObject* cell = vm->heap.objects[axis_arg.as.ptr];
            if (cell && cell->type == HEAP_CONS) axis_val = cell->cons.car;
        }
        /* The axis is structural: an exact integer selects it. Any other
         * value is a type error, as on the native engines, never a truncated
         * or ignored axis. */
        if (!full && axis_val.type != VAL_INT) {
            /* The native engines' message: operation, expectation, and the
             * operand's type in the runtime's error vocabulary. */
            char msg[160];
            snprintf(msg, sizeof msg,
                     "Type error in tensor-reduce-axis: expected integer axis, got %s",
                     vm_error_operand_type_word(axis_val));
            vm_raise_error_msg(vm, msg);
            break;
        }
        int64_t axis64 = full ? -1 : axis_val.as.i;
        if (!full && axis64 < 0) axis64 += t->n_dims;
        if (!full && (axis64 < 0 || axis64 >= t->n_dims)) {
            char msg[160];
            snprintf(msg, sizeof msg,
                     "tensor-reduce-axis: axis %lld out of range for rank-%lld tensor",
                     (long long)axis64, (long long)t->n_dims);
            vm_raise_error_msg(vm, msg);
            break;
        }
        int axis = (int)axis64;
        if (!full && t->shape[axis] == 0) {
            vm_raise_error_msg(vm, "tensor-reduce: cannot reduce a zero-length axis");
            break;
        }
        if (vm_tensor_has_tangent(t) && !(full && (fid == 457 || fid == 458))) {
            vm_raise_error_msg(vm, "tensor-reduce: a derivative can pass through a full tensor-sum or tensor-mean only on the VM; use the native backend");
            break;
        }
        /* Higher-order mapping can produce dual tensor elements even from a
         * plain input (a differentiable closure capture). Full reductions
         * must retain their complete scalar carrier through ordinary AD. */
        if (t->dual_data && full && (fid == 457 || fid == 458)) {
            VmDual* acc = vm_dual_make(&vm->heap.regions, 0.0, 0.0);
            for (int64_t i = 0; i < t->total && acc; ++i)
                acc = vm_dual_add(&vm->heap.regions, acc, &t->dual_data[i]);
            if (fid == 458 && acc) {
                VmDual count = {0}; count.primal = (double)t->total;
                acc = vm_dual_div(&vm->heap.regions, acc, &count);
            }
            if (!acc) { vm_raise_error_msg(vm, "tensor-reduce: allocation failed"); break; }
            vm_push(vm, vm_make_taylor_val(vm, acc));
            break;
        }
        static const int gpu_reduce_ops[] = {0, 4, 3, 2}; /* sum=0, mean=4, max=3, min=2 */
        if (full) {
            static const VmReduceOp cpu_reduce_ops[] = {VM_REDUCE_SUM, VM_REDUCE_MEAN,
                                                        VM_REDUCE_MAX, VM_REDUCE_MIN};
            double r = vm_gpu_try_reduce(t, gpu_reduce_ops[fid - 457]);
            if (isnan(r)) r = vm_tensor_reduce_all(t, cpu_reduce_ops[fid - 457]);
            vm_push(vm, FLOAT_VAL(r));
            break;
        }
        /* SW-243: an explicit axis goes to the GPU only when that axis covers
         * every element (every other extent is 1), so the GPU never changes
         * which reduction is computed. The GPU path used to treat axis -1 as
         * "all axes" while vm_tensor_reduce reads it as the last axis. */
        VmTensor* out = NULL;
        int covers_all = 1;
        for (int d = 0; covers_all && d < t->n_dims; d++)
            if (d != axis && t->shape[d] != 1) covers_all = 0;
        if (covers_all) {
            double gpu_result = vm_gpu_try_reduce(t, gpu_reduce_ops[fid - 457]);
            if (!isnan(gpu_result)) {
                /* Same shape as vm_tensor_reduce: the axis removed, or [1]. */
                int64_t shape[16];
                int rank = 0;
                for (int d = 0; d < t->n_dims && rank < 16; d++)
                    if (d != axis) shape[rank++] = t->shape[d];
                if (rank == 0) shape[rank++] = 1;
                out = (t->n_dims <= 17) ? vm_tensor_zeros(&vm->heap.regions, shape, rank) : NULL;
                if (out) {
                    out->data[0] = gpu_result;
                    out->dtype = t->dtype;
                }
            }
        }
        if (!out) switch (fid) {
            case 457: out = vm_tensor_sum(&vm->heap.regions, t, axis); break;
            case 458: out = vm_tensor_mean(&vm->heap.regions, t, axis); break;
            case 459: out = vm_tensor_max(&vm->heap.regions, t, axis); break;
            case 460: out = vm_tensor_min(&vm->heap.regions, t, axis); break;
        }
        if (!out) { vm_push(vm, NIL_VAL); break; }
        VM_PUSH_TENSOR(vm, out);
        break;
    }
    case 461: { /* cos tensor */
        Value t_val = vm_pop(vm);
        VmTensor* t = vm_tensor_operand_carrier(vm, t_val, "tensor-cos");
        if (!t) break;   /* raised: push nothing */
        VmTensor* out = vm_tensor_cos_op(&vm->heap.regions, t);
        if (!out) { vm_push(vm, NIL_VAL); break; }
        out = vm_tensor_unary_with_tangent(vm, t, out, fid, "tensor-cos: could not propagate the derivative");
        if (!out) break;
        VM_PUSH_TENSOR(vm, out);
        break;
    }
    case 462: case 463: case 464: case 465: case 466: case 467: case 468: { /* activations: relu,sigmoid,tanh,leaky_relu,elu,gelu,swish */
        Value t_val = vm_pop(vm);
        if (t_val.type == VAL_DUAL && (fid == 462 || fid == 464)) {
            VmDual* input = (VmDual*)vm->heap.objects[t_val.as.ptr]->opaque.ptr;
            VmDual* output = (fid == 462)
                ? vm_dual_relu(&vm->heap.regions, input)
                : vm_dual_sigmoid(&vm->heap.regions, input);
            if (!output) { vm_push(vm, NIL_VAL); break; }
            VM_PUSH_HEAP_OPAQUE(vm, HEAP_DUAL, VAL_DUAL, output);
            break;
        }
        /* Scalar fallback: tensors now have dedicated VAL_TENSOR type.
         * Plain VAL_INT and VAL_FLOAT are genuine scalars. */
        int is_tensor_or_vector = (t_val.type == VAL_TENSOR || t_val.type == VAL_VECTOR);
        if (!is_tensor_or_vector && (t_val.type == VAL_INT || t_val.type == VAL_FLOAT)) {
            double x = as_number(t_val);
            double r;
            switch (fid) {
                case 462: r = x > 0 ? x : 0; break;            /* relu */
                case 464: r = 1.0 / (1.0 + exp(-x)); break;    /* sigmoid */
                case 465: r = x > 0 ? x : 0.01 * x; break;     /* leaky_relu */
                case 463: case 466: case 467: case 468:
                default:  r = x; break;
            }
            vm_push(vm, (Value){.type = VAL_FLOAT, .as.f = r});
            break;
        }
        if (!is_tensor_or_vector) { vm_push(vm, NIL_VAL); break; }
        VmTensor* t = vm_tensor_operand_carrier(vm, t_val, "tensor-activation");
        if (!t) break;   /* raised: push nothing */
        VmTensor* out = NULL;
        /* GPU dispatch for softmax */
        if (fid == 463) out = vm_gpu_try_softmax(&vm->heap.regions, t);
        if (!out) switch (fid) {
            case 462: out = vm_tensor_relu(&vm->heap.regions, t); break;
            case 463: out = vm_tensor_softmax(&vm->heap.regions, t, t->n_dims - 1); break;
            case 464: out = vm_tensor_sigmoid(&vm->heap.regions, t); break;
            case 465: out = vm_tensor_tanh_act(&vm->heap.regions, t); break;
            case 466: out = vm_tensor_leaky_relu(&vm->heap.regions, t); break;
            case 467: out = vm_tensor_elu(&vm->heap.regions, t); break;
            case 468: out = vm_tensor_gelu(&vm->heap.regions, t); break;
        }
        if (!out) { vm_push(vm, NIL_VAL); break; }
        if (fid == 463)
            out = vm_tensor_softmax_with_tangent(vm, t, out);
        else
            out = vm_tensor_unary_with_tangent(vm, t, out, fid, "tensor-activation: could not propagate the derivative");
        if (!out) break;
        out->dtype = t->dtype;
        VM_PUSH_TENSOR(vm, out);
        break;
    }
    case 469: { /* swish */
        Value t_val = vm_pop(vm);
        VmTensor* t = vm_tensor_operand_carrier(vm, t_val, "swish");
        if (!t) break;   /* raised: push nothing */
        VmTensor* out = vm_tensor_swish(&vm->heap.regions, t);
        if (!out) { vm_push(vm, NIL_VAL); break; }
        out = vm_tensor_unary_with_tangent(vm, t, out, fid, "swish: could not propagate the derivative");
        if (!out) break;
        VM_PUSH_TENSOR(vm, out);
        break;
    }
    case 470: { /* gpu-elementwise(fn, a, b) */
        Value b = vm_pop(vm), a = vm_pop(vm), fn = vm_pop(vm);
        int native_id = vm_closure_native_id(vm, fn);
        int target = -1;
        switch (native_id) {
            case 142: case 441: target = 441; break;
            case 143: case 442: target = 442; break;
            case 144: case 443: target = 443; break;
            case 145: case 444: target = 444; break;
        }
        if (target < 0) { vm_push(vm, NIL_VAL); break; }
        vm_push(vm, a);
        vm_push(vm, b);
        vm_dispatch_native(vm, target);
        break;
    }
    case 471: { /* gpu-reduce(fn, tensor) */
        Value t = vm_pop(vm), fn = vm_pop(vm);
        int native_id = vm_closure_native_id(vm, fn);
        int target = -1;
        switch (native_id) {
            case 457: target = 457; break;
            case 458: target = 458; break;
            case 459: target = 459; break;
            case 460: target = 460; break;
        }
        if (target < 0) { vm_push(vm, NIL_VAL); break; }
        vm_push(vm, t);
        vm_push(vm, BOOL_VAL(0));   /* no axis: a full reduction (SW-202) */
        vm_dispatch_native(vm, target);
        break;
    }

    case 475: { /* layer-norm(tensor, gamma, beta, epsilon) */
        Value eps_val = vm_pop(vm), beta_val = vm_pop(vm), gamma_val = vm_pop(vm);
        Value input_val = vm_pop(vm);
        VmTensor* input = vm_tensor_operand_carrier(vm, input_val, "layer-norm");
        if (!input) break;
        /* The kernel carries the input's tangent; a derivative in the scalar
         * parameters has no rule here and is refused, not read as its primal. */
        if (gamma_val.type == VAL_DUAL || beta_val.type == VAL_DUAL || eps_val.type == VAL_DUAL ||
            gamma_val.type == VAL_HYPER_DUAL || beta_val.type == VAL_HYPER_DUAL || eps_val.type == VAL_HYPER_DUAL) {
            vm_raise_error_msg(vm, "layer-norm: a derivative with respect to gamma, beta or epsilon cannot pass through layer-norm on the VM; use the native backend");
            break;
        }
        VmTensor* out = vm_tensor_layer_norm_scalar(&vm->heap.regions, input,
            as_number_vm(vm, gamma_val), as_number_vm(vm, beta_val),
            as_number_vm(vm, eps_val));
        if (!out) { vm_raise_error_msg(vm, "layer-norm: failed to allocate result"); break; }
        VM_PUSH_TENSOR(vm, out);
        break;
    }

    case 477: { /* scaled-dot-attention(Q, K, V) */
        Value v_val = vm_pop(vm), k_val = vm_pop(vm), q_val = vm_pop(vm);
        VmTensor* q = vm_tensor_operand_carrier(vm, q_val, "scaled-dot-attention");
        if (!q) break;
        VmTensor* k = vm_tensor_operand_carrier(vm, k_val, "scaled-dot-attention");
        if (!k) break;
        VmTensor* v = vm_tensor_operand_carrier(vm, v_val, "scaled-dot-attention");
        if (!v) break;
        VmTensor* out = vm_tensor_scaled_dot_attention(&vm->heap.regions,
                                                       q, k, v, NULL);
        if (!out) {
            vm_raise_error_msg(vm,
                "scaled-dot-attention: expected matching rank-2 Q/K/V tensors");
            break;
        }
        VM_PUSH_TENSOR(vm, out);
        break;
    }

    case 472: { /* linear-solve(A, b) -> x, portable pivoted f64 VM solver */
        Value b_val = vm_pop(vm), a_val = vm_pop(vm);
        VmTensor* A = vm_tensor_operand(vm, a_val, "linear-solve");
        if (!A) break;   /* raised: push nothing */
        VmTensor* b = vm_tensor_operand(vm, b_val, "linear-solve");
        if (!b) break;   /* raised: push nothing */
        if (A->n_dims != 2 || !A->shape || A->shape[0] <= 0 ||
            A->shape[0] != A->shape[1]) {
            vm_raise_error_msg(vm,
                "linear-solve: A must be a non-empty square rank-2 tensor");
            break;
        }
        const int64_t n = A->shape[0];
        if (n > INT64_MAX / n || (uint64_t)n > SIZE_MAX / (uint64_t)n / sizeof(double)) {
            vm_raise_error_msg(vm, "linear-solve: matrix size overflow");
            break;
        }
        const int64_t matrix_count = n * n;
        if (A->total != matrix_count || !A->data || b->n_dims <= 0 ||
            !b->shape || !b->data) {
            vm_raise_error_msg(vm,
                "linear-solve: expected a non-empty RHS tensor with N elements");
            break;
        }
        int64_t rhs_count = 1;
        int bad_rhs_shape = 0;
        for (int i = 0; i < b->n_dims; ++i) {
            if (b->shape[i] < 0 ||
                (b->shape[i] != 0 && rhs_count > INT64_MAX / b->shape[i])) {
                bad_rhs_shape = 1;
                break;
            }
            rhs_count *= b->shape[i];
        }
        if (bad_rhs_shape || rhs_count != n || b->total != n) {
            vm_raise_error_msg(vm,
                "linear-solve: dimension mismatch (b must contain N elements)");
            break;
        }
        if ((uint64_t)n > SIZE_MAX / sizeof(double)) {
            vm_raise_error_msg(vm, "linear-solve: solution size overflow");
            break;
        }
        double* x = (double*)vm_alloc(&vm->heap.regions, (size_t)n * sizeof(double));
        if (!x) {
            vm_raise_error_msg(vm, "linear-solve: allocation failed");
            break;
        }
        const int status = eshkol_linear_solve_portable(A->data, b->data, x, n);
        if (status != ESHKOL_LINEAR_SOLVE_PORTABLE_OK) {
            const char* msg =
                status == ESHKOL_LINEAR_SOLVE_PORTABLE_SINGULAR
                    ? "linear-solve: matrix is singular" :
                status == ESHKOL_LINEAR_SOLVE_PORTABLE_NONFINITE
                    ? "linear-solve: inputs or computed solution must be finite" :
                status == ESHKOL_LINEAR_SOLVE_PORTABLE_OUT_OF_MEMORY
                    ? "linear-solve: workspace allocation failed" :
                status == ESHKOL_LINEAR_SOLVE_PORTABLE_SIZE_OVERFLOW
                    ? "linear-solve: matrix size overflow" :
                      "linear-solve: invalid solver arguments";
            vm_raise_error_msg(vm, msg);
            break;
        }
        int64_t shape[1] = { n };
        VmTensor* out = vm_tensor_from_data(&vm->heap.regions, x, shape, 1);
        if (!out) {
            vm_raise_error_msg(vm, "linear-solve: result allocation failed");
            break;
        }
        VM_PUSH_TENSOR(vm, out);
        break;
    }

    case 479: { /* tensor-inverse(A): checked pivoted elimination, f64 matrix */
        Value av = vm_pop(vm);
        VmTensor* a = vm_tensor_operand(vm, av, "tensor-inverse");
        if (!a) break;
        if (a->n_dims != 2 || a->shape[0] != a->shape[1] || a->shape[0] <= 0) {
            vm_raise_error_msg(vm, "tensor-inverse: expected a non-empty square matrix");
            break;
        }
        int64_t n = a->shape[0];
        if ((uint64_t)n > SIZE_MAX / (uint64_t)n / sizeof(double)) {
            vm_raise_error_msg(vm, "tensor-inverse: matrix size overflow");
            break;
        }
        size_t count = (size_t)n * (size_t)n;
        double* work = (double*)vm_alloc(&vm->heap.regions, count * sizeof(double));
        if (!work) {
            vm_raise_error_msg(vm, "tensor-inverse: allocation failed");
            break;
        }
        int64_t shape[2] = { n, n };
        VmTensor* out = vm_tensor_new(&vm->heap.regions, shape, 2);
        if (!out) {
            vm_raise_error_msg(vm, "tensor-inverse: allocation failed");
            break;
        }
        int status = eshkol_tensor_inverse_checked(a->data, work, out->data, n);
        if (status != ESHKOL_TENSOR_INVERSE_OK) {
            const char* message = status == ESHKOL_TENSOR_INVERSE_SINGULAR
                ? "tensor-inverse: matrix is singular"
                : status == ESHKOL_TENSOR_INVERSE_NONFINITE
                    ? "tensor-inverse: matrix or result is non-finite"
                    : status == ESHKOL_TENSOR_INVERSE_SIZE
                        ? "tensor-inverse: matrix size overflow"
                        : "tensor-inverse: invalid matrix";
            vm_raise_error_msg(vm, message);
            goto tensor_inverse_done;
        }
        VM_PUSH_TENSOR(vm, out);
tensor_inverse_done:
        break;
    }

    case 480: { /* cross-entropy-loss(logits, targets) */
        Value targets_val = vm_pop(vm), logits_val = vm_pop(vm);
        VmTensor* logits = vm_tensor_operand(vm, logits_val, "cross-entropy-loss");
        if (!logits) break;
        VmTensor* targets = vm_tensor_operand(vm, targets_val, "cross-entropy-loss");
        if (!targets) break;
        double loss = 0.0;
        int status = eshkol_cross_entropy_forward(
            logits->data, (const uint64_t*)logits->shape, (uint64_t)logits->n_dims,
            targets->data, (const uint64_t*)targets->shape, (uint64_t)targets->n_dims,
            0, &loss);
        if (status != ESHKOL_CROSS_ENTROPY_OK) {
            vm_raise_error_msg(vm, eshkol_cross_entropy_status_message(status));
            break;
        }
        vm_push(vm, FLOAT_VAL(loss));
        break;
    }

    /* ══════════════════════════════════════════════════════════════════════
     * Model I/O (800-803)
     * ══════════════════════════════════════════════════════════════════════ */
    case 800: { /* model-save(path, entries) */
        Value entries = vm_pop(vm), path = vm_pop(vm);
        vm_push(vm, BOOL_VAL(vm_model_save_model_file(vm, path, entries)));
        break;
    }
    case 801: { /* model-load(path) */
        vm_model_model_load(vm);
        break;
    }
    case 802: { /* tensor-save(path, tensor) */
        Value tensor = vm_pop(vm), path = vm_pop(vm);
        vm_push(vm, BOOL_VAL(vm_model_save_tensor_file(vm, path, tensor)));
        break;
    }
    case 803: { /* tensor-load(path) */
        vm_model_tensor_load(vm);
        break;
    }

    /* ══════════════════════════════════════════════════════════════════════
     * Logic Operations (500-512)
     * ══════════════════════════════════════════════════════════════════════ */
    case 500: { /* make-logic-var(name) → the `?name` logic variable */
        Value name_val = vm_pop(vm);
        const char* text = NULL;
        int len = 0, kind = 0;
        if (vm_logic_text_of(vm, name_val, &text, &len, &kind) && len > 0) {
            char buf[64];
            int off = (text[0] == '?') ? 0 : 1;
            int n = len < (int)sizeof(buf) - 1 - off ? len : (int)sizeof(buf) - 1 - off;
            if (off) buf[0] = '?';
            memcpy(buf + off, text, (size_t)n);
            buf[off + n] = '\0';
            vm_make_logic_var(buf); /* register the name up front */
            vm_push(vm, vm_logic_value_from_text(vm, buf, VM_TERM_KIND_SYMBOL));
        } else {
            vm_push(vm, NIL_VAL);
        }
        break;
    }
    case 501: { /* logic-var? — THE shared predicate (see vm_value_is_logic_var) */
        Value v = vm_pop(vm);
        vm_push(vm, BOOL_VAL(vm_value_is_logic_var(vm, v)));
        break;
    }
    case 502: { /* unify(a, b, subst) → extended substitution, or () on failure */
        Value s_val = vm_pop(vm), b_val = vm_pop(vm), a_val = vm_pop(vm);
        VmSubstitution* subst = NULL;
        if (is_heap_type(vm, s_val, HEAP_SUBST))
            subst = (VmSubstitution*)vm->heap.objects[s_val.as.ptr]->opaque.ptr;
        if (!subst) subst = vm_make_substitution(&vm->heap.regions, 8);

        VmValue t1 = vm_logic_term_from_value(vm, a_val, 0);
        VmValue t2 = vm_logic_term_from_value(vm, b_val, 0);
        vm_logic_push_subst(vm,
            vm_unify(&vm->heap.regions, &t1, &t2, subst));
        break;
    }
    case 505: { /* make-substitution */
        VmSubstitution* s = vm_make_substitution(&vm->heap.regions, 16);
        if (!s) { vm_push(vm, NIL_VAL); break; }
        VM_PUSH_HEAP_OPAQUE(vm, HEAP_SUBST, VAL_SUBST, s);
        break;
    }
    case 506: { /* substitution? */
        Value v = vm_pop(vm);
        int is_subst = (is_heap_type(vm, v, HEAP_SUBST));
        vm_push(vm, BOOL_VAL(is_subst));
        break;
    }
    case 509: { /* make-kb */
        VmKnowledgeBase* kb = vm_make_kb(&vm->heap.regions);
        if (!kb) { vm_push(vm, NIL_VAL); break; }
        VM_PUSH_HEAP_OPAQUE(vm, HEAP_KB, VAL_KB, kb);
        break;
    }
    case 510: { /* kb? */
        Value v = vm_pop(vm);
        int is_kb = (is_heap_type(vm, v, HEAP_KB));
        vm_push(vm, BOOL_VAL(is_kb));
        break;
    }
    case 503: { /* walk(term, subst) — shallow dereference through the chain */
        Value subst_val = vm_pop(vm), term_val = vm_pop(vm);
        if (!is_heap_type(vm, subst_val, HEAP_SUBST)) { vm_push(vm, term_val); break; }
        VmSubstitution* s = (VmSubstitution*)vm->heap.objects[subst_val.as.ptr]->opaque.ptr;
        VmValue term = vm_logic_term_from_value(vm, term_val, 0);
        VmValue walked = vm_walk(&term, s);
        /* An unbound variable walks to itself; hand back the caller's own
         * value so `(walk ?z s)` is `?z`, not a freshly built copy. */
        if (walked.type == VM_VAL_LOGIC_VAR && term.type == VM_VAL_LOGIC_VAR &&
            walked.data.int_val == term.data.int_val) {
            vm_push(vm, term_val);
        } else {
            vm_push(vm, vm_logic_value_from_term(vm, &walked, 0));
        }
        break;
    }
    case 504: { /* walk-deep(term, subst) — resolve variables inside structure too */
        Value subst_val = vm_pop(vm), term_val = vm_pop(vm);
        if (!is_heap_type(vm, subst_val, HEAP_SUBST)) { vm_push(vm, term_val); break; }
        VmSubstitution* s = (VmSubstitution*)vm->heap.objects[subst_val.as.ptr]->opaque.ptr;
        VmValue term = vm_logic_term_from_value(vm, term_val, 0);
        VmValue walked = vm_walk_deep_full(&vm->heap.regions, &term, s, 0);
        if (walked.type == VM_VAL_LOGIC_VAR && term.type == VM_VAL_LOGIC_VAR &&
            walked.data.int_val == term.data.int_val) {
            vm_push(vm, term_val);
        } else {
            vm_push(vm, vm_logic_value_from_term(vm, &walked, 0));
        }
        break;
    }
    case 507: { /* make-fact(datum) — store a list/value as a fact */
        Value datum = vm_pop(vm);
        int32_t ptr = heap_alloc(&vm->heap);
        if (ptr < 0) { vm->error = 1; break; }
        vm->heap.objects[ptr]->type = HEAP_FACT;
        vm->heap.objects[ptr]->cons.car = datum;
        vm->heap.objects[ptr]->cons.cdr = NIL_VAL;
        vm_push(vm, (Value){.type = VAL_PAIR, .as.ptr = ptr});
        break;
    }
    case 508: { /* fact? */
        Value v = vm_pop(vm);
        int is_fact = (is_heap_type(vm, v, HEAP_FACT));
        vm_push(vm, BOOL_VAL(is_fact));
        break;
    }
    case 511: { /* kb-assert!(kb, fact) — store fact in the KB */
        Value fact_val = vm_pop(vm), kb_val = vm_pop(vm);
        if (is_heap_type(vm, kb_val, HEAP_KB)) {
            VmKnowledgeBase* kb_obj = (VmKnowledgeBase*)vm->heap.objects[kb_val.as.ptr]->opaque.ptr;
            Value datum;
            if (kb_obj && vm_kb_extract_fact_datum(vm, fact_val, &datum) &&
                datum.type == VAL_PAIR && is_valid_heap_ptr(vm, datum.as.ptr)) {
                /* Build the unification term form ONCE, here, so a KB scan
                 * does not re-intern every ground argument on every query. */
                VmFact* f = vm_logic_fact_from_datum(vm, datum, 0);
                if (f) {
                    /* Keep the original Scheme list alongside the term form:
                     * kb-retract!/kb-count-predicate and `display` work on the
                     * datum, unification works on the terms. */
                    f->has_datum = 1;
                    f->datum_ptr = datum.as.ptr;
                    /* vm_kb_assert() owns the growth (doubling), the same as
                     * native eshkol_kb_assert().  This dispatch used to guard
                     * on `n_facts < capacity` with no growth of its own, so a
                     * knowledge base stopped accepting facts at 16 and dropped
                     * every later assert without a word. */
                    vm_kb_assert(&vm->heap.regions, kb_obj, f);
                }
            }
        }
        vm_push(vm, NIL_VAL);
        break;
    }
    case 512: { /* kb-query(kb, pattern) -> list of unifying substitutions
                 *
                 * Matches the native engine (eshkol_kb_query): one
                 * substitution per fact that unifies with the pattern, in
                 * KB insertion order.  `?`-prefixed pattern elements bind;
                 * ground elements must unify structurally.  The empty list
                 * means no match. */
        Value pattern = vm_pop(vm), kb_val = vm_pop(vm);
        Value pattern_datum;
        if (!vm_kb_extract_fact_datum(vm, pattern, &pattern_datum))
            pattern_datum = pattern;

        if (is_heap_type(vm, kb_val, HEAP_KB)) {
            VmKnowledgeBase* kb_obj =
                (VmKnowledgeBase*)vm->heap.objects[kb_val.as.ptr]->opaque.ptr;
            VmFact* pat = vm_logic_fact_from_datum(vm, pattern_datum, 0);
            if (kb_obj && pat) {
                /* The scan itself lives in vm_logic.c's vm_kb_query() — the
                 * same engine native eshkol_kb_query() mirrors — so there is
                 * one implementation of predicate/arity filtering and
                 * argument unification, not a second copy here.  All this
                 * dispatch does is lift the resulting term-level cons list
                 * into VM heap values. */
                VmValue solutions = vm_kb_query(&vm->heap.regions, kb_obj, pat, NULL);

                /* vm_kb_query prepends while scanning the KB forward, so its
                 * list runs last-match-first.  Prepending each entry onto the
                 * VM list therefore lands them in KB INSERTION order — no
                 * reversal buffer, and so no cap on how many solutions a
                 * query may return. */
                Value result = NIL_VAL;
                for (VmValue cur = solutions;
                     cur.type == VM_VAL_HEAP_PTR && cur.data.ptr_val; ) {
                    VmConsPair* cell = (VmConsPair*)(uintptr_t)cur.data.ptr_val;
                    VmSubstitution* subst =
                        (VmSubstitution*)(uintptr_t)cell->car.data.ptr_val;
                    cur = cell->cdr;

                    int32_t sp = heap_alloc(&vm->heap);
                    if (sp < 0) break;
                    vm->heap.objects[sp]->type = HEAP_SUBST;
                    vm->heap.objects[sp]->opaque.ptr = subst;
                    Value sv; sv.type = VAL_SUBST; sv.as.ptr = sp;

                    int32_t p = heap_alloc(&vm->heap);
                    if (p < 0) break;
                    vm->heap.objects[p]->type = HEAP_CONS;
                    vm->heap.objects[p]->cons.car = sv;
                    vm->heap.objects[p]->cons.cdr = result;
                    result = PAIR_VAL(p);
                }
                vm_push(vm, result);
                break;
            }
        }
        vm_push(vm, NIL_VAL);
        break;
    }

    /* ══════════════════════════════════════════════════════════════════════
     * Inference Operations (520-526)
     * ══════════════════════════════════════════════════════════════════════ */
    case 520: { /* make-factor-graph(num_vars, var_dims) */
        Value dims_val = vm_pop(vm), nvars_val = vm_pop(vm);
        /* Admission matches eshkol_make_factor_graph_tagged() in
         * lib/core/inference.cpp: a positive integer variable count, one
         * positive integer state count per variable (a bare number gives
         * every variable that many states), each condition catchable. */
        double count = as_number_vm(vm, nvars_val);
        if (!isfinite(count) || count != floor(count) || count < 1 || count > INT_MAX) {
            vm_raise_error_msg(vm, "make-factor-graph: variable count must be a positive integer");
            break;
        }
        int nv = (int)count;
        /* var-dims is read by the one factor-graph sequence reader, so the
         * documented `#(2 2 2)` literal (a VECTOR in the VM, a TENSOR
         * natively), a `(2 2 2)` list and a bare scalar all mean the same
         * thing. */
        int dseq_n = 0;
        const double* dseq = vm_fg_seq_doubles(vm, dims_val, &dseq_n);
        int broadcast = dseq_n == 1 && vm_tensor_collection_len(vm, dims_val) < 0;
        if (!dseq || (dseq_n < nv && !broadcast)) {
            vm_raise_error_msg(vm, "make-factor-graph: supply one dimension per variable");
            break;
        }
        int* var_dims = (int*)vm_alloc(&vm->heap.regions, (size_t)nv * sizeof(int));
        if (!var_dims) {
            vm_raise_error_msg(vm, "make-factor-graph: allocation failed");
            break;
        }
        int valid_dims = 1;
        for (int i = 0; i < nv; ++i) {
            double extent = dseq[broadcast ? 0 : i];
            if (!isfinite(extent) || extent != floor(extent) || extent < 1 || extent > INT_MAX) {
                valid_dims = 0;
                break;
            }
            var_dims[i] = (int)extent;
        }
        if (!valid_dims) {
            vm_raise_error_msg(vm, "make-factor-graph: state counts must be positive integers");
            break;
        }
        VmFactorGraph* fg = vm_make_factor_graph(&vm->heap.regions, nv, var_dims);
        if (!fg) {
            vm_raise_error_msg(vm, "make-factor-graph: allocation failed");
            break;
        }
        VM_PUSH_HEAP_OPAQUE(vm, HEAP_FACTOR_GRAPH, VAL_FACTOR_GRAPH, fg);
        break;
    }
    case 521: { /* factor-graph? */
        Value v = vm_pop(vm);
        vm_push(vm, BOOL_VAL(is_heap_type(vm, v, HEAP_FACTOR_GRAPH)));
        break;
    }
    case 522: { /* fg-add-factor!(fg, var_indices, cpt) */
        Value cpt = vm_pop(vm), vars = vm_pop(vm), fg_val = vm_pop(vm);
        if (is_heap_type(vm, fg_val, HEAP_FACTOR_GRAPH)) {
            VmFactorGraph* fg = (VmFactorGraph*)vm->heap.objects[fg_val.as.ptr]->opaque.ptr;
            if (fg) {
                /* Var indices and CPT both go through the one factor-graph
                 * sequence reader, so the documented `#(0 1)` / `#(0.9 0.1)`
                 * literals (VECTORs in the VM), `(vector ...)` values, lists
                 * and tensors are all read identically.  The tensor-or-list
                 * reader this replaces silently dropped every factor added
                 * with the documented literal form (n_vars stayed 0), which
                 * left beliefs uniform and free-energy at -0.0. */
                int var_idx[VM_FACTOR_MAX_ARITY], n_vars = 0;
                int vseq_n = 0;
                const double* vseq = vm_fg_seq_doubles(vm, vars, &vseq_n);
                if (vseq_n > VM_FACTOR_MAX_ARITY) {
                    vm_raise_error_msg(vm, "fg-add-factor!: supports at most 32 variables per factor");
                    break;
                }
                for (int i = 0; i < vseq_n; ++i) {
                    double index = vseq[i];
                    if (!isfinite(index) || index != floor(index) || index < 0 || index >= fg->num_vars)
                        break;
                    var_idx[n_vars++] = (int)index;
                }
                if (n_vars != vseq_n) {
                    vm_raise_error_msg(vm, "fg-add-factor!: invalid variable index");
                    break;
                }

                int cpt_n = 0;
                const double* cpt_data = vm_fg_seq_doubles(vm, cpt, &cpt_n);

                if (n_vars > 0 && cpt_data) {
                    /* Build dims array from factor graph's var_dims */
                    int dims[VM_FACTOR_MAX_ARITY];
                    int need = 1;
                    for (int i = 0; i < n_vars; i++) {
                        int vi = var_idx[i];
                        if (need > INT_MAX / fg->var_dims[vi]) {
                            need = 0;
                            break;
                        }
                        dims[i] = fg->var_dims[vi];
                        need *= dims[i];
                    }
                    /* vm_make_factor() copies exactly `need` doubles out of
                     * the CPT, so a table shorter than the factor's
                     * configuration space would read past the operand.  The
                     * native runtime requires the length to match EXACTLY and
                     * reports the mismatch without aborting the program
                     * (lib/core/inference.cpp, eshkol_fg_add_factor_tagged);
                     * mirror both halves of that contract. */
                    if (need == 0) {
                        vm_raise_error_msg(vm, "fg-add-factor!: invalid variables or configuration count");
                        break;
                    }
                    if (cpt_n == need) {
                        VmFactor* factor = vm_make_factor(&vm->heap.regions, var_idx, n_vars, cpt_data, dims);
                        if (factor) vm_fg_add_factor(&vm->heap.regions, fg, factor);
                    } else {
                        fprintf(stderr,
                            "ERROR: fg-add-factor!: tensor has %d elements but factor expects %d\n",
                            cpt_n, need);
                    }
                }
            }
        }
        vm_push(vm, NIL_VAL);
        break;
    }
    case 523: { /* fg-infer!(fg, max_iters, tolerance) */
        Value tol = vm_pop(vm), iters = vm_pop(vm), fg_val = vm_pop(vm);
        if (is_heap_type(vm, fg_val, HEAP_FACTOR_GRAPH)) {
            VmFactorGraph* fg = (VmFactorGraph*)vm->heap.objects[fg_val.as.ptr]->opaque.ptr;
            if (fg) {
                vm_fg_infer(&vm->heap.regions, fg, (int)as_number(iters), as_number(tol));
                /* fg-infer! ANSWERS the converged beliefs: a rank-1 tensor of
                 * every variable's per-state probability, var-major, in
                 * probability space (exp of the log-space beliefs) — the same
                 * contract as eshkol_fg_infer_tagged() natively.  The VM used
                 * to answer a bare convergence flag instead, so
                 * `(display (fg-infer! fg 20))` printed #t/#f here and the
                 * belief vector natively.  A tensor stays truthy, so code that
                 * only tested the old flag still takes the same branch. */
                int total_beliefs = 0;
                for (int v = 0; v < fg->num_vars; v++) total_beliefs += fg->var_dims[v];
                if (total_beliefs > 0) {
                    int64_t shape[1] = { total_beliefs };
                    VmTensor* bt = vm_tensor_new(&vm->heap.regions, shape, 1);
                    if (bt) {
                        int idx = 0;
                        for (int v = 0; v < fg->num_vars; v++)
                            for (int s = 0; s < fg->var_dims[v]; s++)
                                bt->data[idx++] = exp(fg->beliefs[v][s]);
                        VM_PUSH_TENSOR(vm, bt);
                        break;
                    }
                }
                vm_push(vm, NIL_VAL);
                break;
            }
        }
        vm_push(vm, NIL_VAL);
        break;
    }
    case 524: { /* fg-update-cpt!(fg, factor_idx, new_cpt_tensor) */
        Value cpt = vm_pop(vm), idx = vm_pop(vm), fg_val = vm_pop(vm);
        if (is_heap_type(vm, fg_val, HEAP_FACTOR_GRAPH)) {
            VmFactorGraph* fg = (VmFactorGraph*)vm->heap.objects[fg_val.as.ptr]->opaque.ptr;
            if (fg) {
                /* Same reader as fg-add-factor!: `#(...)`, `(vector ...)`, a
                 * list or a tensor are all a CPT.  vm_fg_update_cpt() rejects
                 * a length that does not match the factor's table. */
                int cpt_n = 0;
                const double* cpt_data = vm_fg_seq_doubles(vm, cpt, &cpt_n);
                if (cpt_data) vm_fg_update_cpt(fg, (int)as_number(idx), cpt_data, cpt_n);
            }
        }
        vm_push(vm, NIL_VAL);
        break;
    }
    case 525: { /* free-energy(fg, observations) */
        Value obs = vm_pop(vm), fg_val = vm_pop(vm);
        if (is_heap_type(vm, fg_val, HEAP_FACTOR_GRAPH)) {
            VmFactorGraph* fg = (VmFactorGraph*)vm->heap.objects[fg_val.as.ptr]->opaque.ptr;
            if (fg) {
                /* Observations are a FLAT `#(v0 s0 v1 s1 ...)` sequence —
                 * `#()` means no evidence — read by the one factor-graph
                 * sequence reader, so the documented literal (a VECTOR in the
                 * VM), a `(vector ...)`, a flat list and a tensor all work.
                 * A list of (var . state) pairs stays supported for
                 * back-compat and is flattened to the same layout.
                 *
                 * vm_free_energy() takes a flat DOUBLE array of 2*num_obs
                 * elements (identical to eshkol_free_energy() natively).  The
                 * previous call built an `int obs_pairs[32][2]` and passed it
                 * as `const double*`: a strict-aliasing violation that also
                 * mis-strided the buffer (8-byte int pairs read as 16-byte
                 * double pairs), so clamping consumed reinterpreted integer
                 * bit patterns — denormals that truncate to 0 — on every
                 * platform.  Building real doubles removes both faults. */
                const double* obs_data = NULL;
                int n_vals = 0;

                int is_pair_list = 0;
                if (obs.type == VAL_PAIR && is_valid_heap_ptr(vm, obs.as.ptr))
                    is_pair_list = (vm->heap.objects[obs.as.ptr]->cons.car.type == VAL_PAIR);

                if (is_pair_list) {
                    int n_pairs = vm_tensor_collection_len(vm, obs);
                    if (n_pairs > 0) {
                        double* flat = (double*)vm_alloc(&vm->heap.regions,
                            (size_t)n_pairs * 2 * sizeof(double));
                        if (flat) {
                            Value cur = obs;
                            while (cur.type == VAL_PAIR && is_valid_heap_ptr(vm, cur.as.ptr)) {
                                Value pair = vm->heap.objects[cur.as.ptr]->cons.car;
                                if (pair.type == VAL_PAIR && is_valid_heap_ptr(vm, pair.as.ptr) &&
                                    n_vals + 1 < n_pairs * 2) {
                                    Value car = vm->heap.objects[pair.as.ptr]->cons.car;
                                    Value cdr = vm->heap.objects[pair.as.ptr]->cons.cdr;
                                    /* both `(var . state)` and `(var state)` */
                                    if (cdr.type == VAL_PAIR && is_valid_heap_ptr(vm, cdr.as.ptr))
                                        cdr = vm->heap.objects[cdr.as.ptr]->cons.car;
                                    flat[n_vals++] = as_number_vm(vm, car);
                                    flat[n_vals++] = as_number_vm(vm, cdr);
                                }
                                cur = vm->heap.objects[cur.as.ptr]->cons.cdr;
                            }
                            obs_data = flat;
                        }
                    }
                } else {
                    obs_data = vm_fg_seq_doubles(vm, obs, &n_vals);
                }

                /* num_obs counts PAIRS, matching eshkol_free_energy_tagged(). */
                double fe = vm_free_energy(fg, obs_data, n_vals / 2);
                vm_push(vm, FLOAT_VAL(fe));
                break;
            }
        }
        vm_push(vm, FLOAT_VAL(0.0));
        break;
    }
    case 526: { /* expected-free-energy(fg, action_var, action_state) */
        Value state = vm_pop(vm), var = vm_pop(vm), fg_val = vm_pop(vm);
        if (is_heap_type(vm, fg_val, HEAP_FACTOR_GRAPH)) {
            VmFactorGraph* fg = (VmFactorGraph*)vm->heap.objects[fg_val.as.ptr]->opaque.ptr;
            if (fg) {
                double efe = vm_expected_free_energy(&vm->heap.regions, fg, (int)as_number(var), (int)as_number(state));
                vm_push(vm, FLOAT_VAL(efe));
                break;
            }
        }
        vm_push(vm, FLOAT_VAL(0.0));
        break;
    }

    case 527: { /* fg-observe!(fg, var_id, observed_state)
                 * Clamps a variable to an observed state for evidence injection.
                 * After observing, re-run fg-infer! to propagate the evidence.
                 * Ref: Standard factor graph evidence clamping (Kschischang et al. 2001). */
        Value state_val = vm_pop(vm), var_val = vm_pop(vm), fg_val = vm_pop(vm);
        if (is_heap_type(vm, fg_val, HEAP_FACTOR_GRAPH)) {
            VmFactorGraph* fg = (VmFactorGraph*)vm->heap.objects[fg_val.as.ptr]->opaque.ptr;
            if (fg) {
                int var_id = (int)as_number(var_val);
                int obs_state = (int)as_number(state_val);
                if (var_id >= 0 && var_id < fg->num_vars &&
                    obs_state >= 0 && obs_state < fg->var_dims[var_id]) {
                    /* Clamp beliefs: set observed state to probability 1, others to 0 */
                    int dim = fg->var_dims[var_id];
                    for (int s = 0; s < dim; s++) {
                        fg->beliefs[var_id][s] = (s == obs_state) ? 0.0 : -1e30;
                    }
                    /* Mark variable as observed (skip during belief update in fg-infer!).
                     * Allocated via VM arena — lives as long as the factor graph. */
                    if (!fg->observed) {
                        fg->observed = (bool*)vm_alloc(&vm->heap.regions, fg->num_vars * sizeof(bool));
                        if (fg->observed) memset(fg->observed, 0, fg->num_vars * sizeof(bool));
                    }
                    if (fg->observed) {
                        fg->observed[var_id] = true;
                    }
                    vm_push(vm, BOOL_VAL(true));
                    break;
                }
            }
        }
        vm_push(vm, BOOL_VAL(false));
        break;
    }

    /* ══════════════════════════════════════════════════════════════════════
     * Workspace Operations (540-547)
     * ══════════════════════════════════════════════════════════════════════ */
    case 540: { /* make-workspace(dim, max_modules) */
        Value max_m = vm_pop(vm), dim_val = vm_pop(vm);
        VmWorkspace* ws = vm_ws_new(&vm->heap.regions, (int)as_number(dim_val), (int)as_number(max_m));
        if (!ws) { vm_push(vm, NIL_VAL); break; }
        VM_PUSH_HEAP_OPAQUE(vm, HEAP_WORKSPACE, VAL_WORKSPACE, ws);
        break;
    }
    case 541: { /* workspace? */
        Value v = vm_pop(vm);
        vm_push(vm, BOOL_VAL(is_heap_type(vm, v, HEAP_WORKSPACE)));
        break;
    }
    case 542: { /* ws-register!(ws, name, closure) */
        Value closure = vm_pop(vm), name_val = vm_pop(vm), ws_val = vm_pop(vm);
        if (is_heap_type(vm, ws_val, HEAP_WORKSPACE)) {
            VmWorkspace* ws = (VmWorkspace*)vm->heap.objects[ws_val.as.ptr]->opaque.ptr;
            if (ws) {
                const char* name = "module";
                if (name_val.type == VAL_STRING && vm->heap.objects[name_val.as.ptr]->opaque.ptr) {
                    VmString* ns = (VmString*)vm->heap.objects[name_val.as.ptr]->opaque.ptr;
                    name = ns->data;
                }
                /* Allocate stable Value on arena so pointer survives past this scope */
                Value* stable_closure = (Value*)vm_alloc(&vm->heap.regions, sizeof(Value));
                if (stable_closure) {
                    *stable_closure = closure;
                    vm_ws_register(ws, name, stable_closure);
                }
            }
        }
        vm_push(vm, NIL_VAL);
        break;
    }
    case 543: { /* ws-step!(ws) — invoke module closures via closure bridge */
        Value ws_val = vm_pop(vm);
        if (is_heap_type(vm, ws_val, HEAP_WORKSPACE)) {
            VmWorkspace* ws = (VmWorkspace*)vm->heap.objects[ws_val.as.ptr]->opaque.ptr;
            if (ws && ws->content) {
                /* Build content tensor */
                int64_t shape[1] = {ws->dim};
                VmTensor* ct = vm_tensor_from_data(&vm->heap.regions, ws->content, shape, 1);
                int32_t tptr = heap_alloc(&vm->heap);
                if (tptr < 0 || !ct) { vm_push(vm, NIL_VAL); break; }
                vm->heap.objects[tptr]->type = HEAP_TENSOR;
                vm->heap.objects[tptr]->opaque.ptr = ct;
                Value content_val = (Value){.type = VAL_TENSOR, .as.ptr = tptr};

                /* Call each module's closure, collect salience + proposal */
                int n_mod = ws->n_modules;
                if (n_mod > 256) n_mod = 256;
                double* saliences = (double*)vm_alloc(&vm->heap.regions, n_mod * sizeof(double));
                Value* proposals = (Value*)vm_alloc(&vm->heap.regions, n_mod * sizeof(Value));
                if (!saliences || !proposals) { vm_push(vm, NIL_VAL); break; }
                memset(saliences, 0, n_mod * sizeof(double));
                memset(proposals, 0, n_mod * sizeof(Value));
                for (int i = 0; i < n_mod; i++) {
                    Value* closure_ptr = (Value*)ws->modules[i].process_fn;
                    if (closure_ptr && closure_ptr->type == VAL_CLOSURE) {
                        Value result = vm_call_closure_from_native(vm, *closure_ptr, &content_val, 1);
                        if (result.type == VAL_PAIR) {
                            saliences[i] = as_number(vm->heap.objects[result.as.ptr]->cons.car);
                            proposals[i] = vm->heap.objects[result.as.ptr]->cons.cdr;
                        } else {
                            saliences[i] = as_number(result);
                            proposals[i] = content_val;
                        }
                    } else {
                        saliences[i] = 0;
                        proposals[i] = content_val;
                    }
                }
                /* Softmax competition: highest salience wins */
                int winner = 0;
                for (int i = 1; i < n_mod; i++)
                    if (saliences[i] > saliences[winner]) winner = i;
                ws->step_count++;
                Value winner_proposal = proposals[winner];
                vm_push(vm, winner_proposal);
                break;
            }
        }
        vm_push(vm, NIL_VAL);
        break;
    }
    case 544: { /* ws-get-content */
        Value ws_val = vm_pop(vm);
        if (is_heap_type(vm, ws_val, HEAP_WORKSPACE)) {
            VmWorkspace* ws = (VmWorkspace*)vm->heap.objects[ws_val.as.ptr]->opaque.ptr;
            if (ws && ws->content) {
                /* Return content as tensor */
                int64_t shape[1] = {ws->dim};
                VmTensor* t = vm_tensor_from_data(&vm->heap.regions, ws->content, shape, 1);
                if (t) {
                    int32_t ptr = heap_alloc(&vm->heap);
                    if (ptr >= 0) {
                        vm->heap.objects[ptr]->type = HEAP_TENSOR;
                        vm->heap.objects[ptr]->opaque.ptr = t;
                        vm_push(vm, (Value){.type = VAL_TENSOR, .as.ptr = ptr});
                        break;
                    }
                }
            }
        }
        vm_push(vm, NIL_VAL);
        break;
    }
    case 545: { /* ws-set-content!(ws, tensor) */
        Value tensor_val = vm_pop(vm), ws_val = vm_pop(vm);
        if (is_heap_type(vm, ws_val, HEAP_WORKSPACE) &&
            is_heap_type(vm, tensor_val, HEAP_TENSOR)) {
            VmWorkspace* ws = (VmWorkspace*)vm->heap.objects[ws_val.as.ptr]->opaque.ptr;
            VmTensor* t = (VmTensor*)vm->heap.objects[tensor_val.as.ptr]->opaque.ptr;
            if (ws && t && t->data) {
                int copy_dim = (t->total < ws->dim) ? (int)t->total : ws->dim;
                if (copy_dim > 0) memcpy(ws->content, t->data, (size_t)copy_dim * sizeof(double));
                for (int i = copy_dim; i < ws->dim; i++) ws->content[i] = 0.0;
                vm_push(vm, NIL_VAL);
                break;
            }
        }
        vm_push(vm, NIL_VAL);
        break;
    }
    case 546: { /* ws-get-dim */
        Value ws_val = vm_pop(vm);
        if (is_heap_type(vm, ws_val, HEAP_WORKSPACE)) {
            VmWorkspace* ws = (VmWorkspace*)vm->heap.objects[ws_val.as.ptr]->opaque.ptr;
            vm_push(vm, INT_VAL(ws ? ws->dim : 0));
        } else {
            vm_push(vm, INT_VAL(0));
        }
        break;
    }
    case 547: { /* ws-get-step-count */
        Value ws_val = vm_pop(vm);
        if (is_heap_type(vm, ws_val, HEAP_WORKSPACE)) {
            VmWorkspace* ws = (VmWorkspace*)vm->heap.objects[ws_val.as.ptr]->opaque.ptr;
            vm_push(vm, INT_VAL(ws ? ws->step_count : 0));
        } else {
            vm_push(vm, INT_VAL(0));
        }
        break;
    }

    /* ══════════════════════════════════════════════════════════════════════
     * String Operations (550-570) — real VmString dispatch
     * ══════════════════════════════════════════════════════════════════════ */
    case 550: vm_exec_str_len(vm); break; /* string-length */
    case 551: vm_exec_str_ref(vm); break; /* string-ref(str, idx) */
    case 552: { /* string-set!(str, idx, char) → new string */
        Value ch = vm_pop(vm), idx = vm_pop(vm), s_val = vm_pop(vm);
        if (!vm_require_container(vm, s_val, VM_CONTAINER_STRING, "string-set!", "a string")) break;
        if (s_val.type == VAL_STRING && vm->heap.objects[s_val.as.ptr]->opaque.ptr) {
            VmString* s = (VmString*)vm->heap.objects[s_val.as.ptr]->opaque.ptr;
            VmString* result = vm_string_set(&vm->heap.regions, s, (int)as_number(idx), (int)as_number(ch));
            if (result) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, result); }
            else vm_push(vm, NIL_VAL);
        } else vm_push(vm, NIL_VAL);
        break;
    }
    case 553: { /* substring(str, start [, end]) */
        Value end = vm_pop(vm), start = vm_pop(vm), s_val = vm_pop(vm);
        if (s_val.type == VAL_STRING && vm->heap.objects[s_val.as.ptr]->opaque.ptr) {
            VmString* s = (VmString*)vm->heap.objects[s_val.as.ptr]->opaque.ptr;
            /* `(substring s start)` — the documented two-argument call — runs
             * to the end of the string, which is what the native lowering
             * does for the same call (string_io_codegen.cpp). */
            int end_index = vm_native_absent(end) ? s->char_len : (int)as_number(end);
            VmString* result = vm_string_substring(&vm->heap.regions, s, (int)as_number(start), end_index);
            if (result) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, result); }
            else vm_push(vm, NIL_VAL);
        } else vm_push(vm, NIL_VAL);
        break;
    }
    case 554: { /* string-append */
        Value b_val = vm_pop(vm), a_val = vm_pop(vm);
        VmString* a = (a_val.type == VAL_STRING) ? (VmString*)vm->heap.objects[a_val.as.ptr]->opaque.ptr : NULL;
        VmString* b = (b_val.type == VAL_STRING) ? (VmString*)vm->heap.objects[b_val.as.ptr]->opaque.ptr : NULL;
        if (a && b) {
            VmString* result = vm_string_append(&vm->heap.regions, a, b);
            if (result) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, result); break; }
        }
        vm_push(vm, NIL_VAL);
        break;
    }
    case 555: { /* string-contains(str, substr) */
        Value sub_val = vm_pop(vm), s_val = vm_pop(vm);
        VmString* s = (s_val.type == VAL_STRING) ? (VmString*)vm->heap.objects[s_val.as.ptr]->opaque.ptr : NULL;
        VmString* sub = (sub_val.type == VAL_STRING) ? (VmString*)vm->heap.objects[sub_val.as.ptr]->opaque.ptr : NULL;
        int index = vm_string_contains(s, sub);
        if (index < 0) vm_push(vm, BOOL_VAL(false));
        else vm_push(vm, INT_VAL(index));
        break;
    }
    case 556: { /* make-string(n, char) */
        Value ch = vm_pop(vm), n = vm_pop(vm);
        VmString* result = vm_string_make(&vm->heap.regions, (int)as_number(n), (int)as_number(ch));
        if (result) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, result); }
        else vm_push(vm, NIL_VAL);
        break;
    }
    case 557: { /* string-upcase */
        Value s_val = vm_pop(vm);
        VmString* s = (s_val.type == VAL_STRING) ? (VmString*)vm->heap.objects[s_val.as.ptr]->opaque.ptr : NULL;
        if (s) { VmString* r = vm_string_upcase(&vm->heap.regions, s); if (r) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, r); break; } }
        vm_push(vm, NIL_VAL);
        break;
    }
    case 558: { /* string-downcase */
        Value s_val = vm_pop(vm);
        VmString* s = (s_val.type == VAL_STRING) ? (VmString*)vm->heap.objects[s_val.as.ptr]->opaque.ptr : NULL;
        if (s) { VmString* r = vm_string_downcase(&vm->heap.regions, s); if (r) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, r); break; } }
        vm_push(vm, NIL_VAL);
        break;
    }
    case 559: { /* string-contains (duplicate of 555 for compat) */
        Value sub_val = vm_pop(vm), s_val = vm_pop(vm);
        VmString* s = (s_val.type == VAL_STRING) ? (VmString*)vm->heap.objects[s_val.as.ptr]->opaque.ptr : NULL;
        VmString* sub = (sub_val.type == VAL_STRING) ? (VmString*)vm->heap.objects[sub_val.as.ptr]->opaque.ptr : NULL;
        int index = vm_string_contains(s, sub);
        if (index < 0) vm_push(vm, BOOL_VAL(false));
        else vm_push(vm, INT_VAL(index));
        break;
    }
    case 560: { /* string=? */
        Value b_val = vm_pop(vm), a_val = vm_pop(vm);
        VmString* a = (a_val.type == VAL_STRING) ? (VmString*)vm->heap.objects[a_val.as.ptr]->opaque.ptr : NULL;
        VmString* b = (b_val.type == VAL_STRING) ? (VmString*)vm->heap.objects[b_val.as.ptr]->opaque.ptr : NULL;
        vm_push(vm, BOOL_VAL(vm_string_eq(a, b)));
        break;
    }
    case 561: { /* string<? */
        Value b_val = vm_pop(vm), a_val = vm_pop(vm);
        VmString* a = (a_val.type == VAL_STRING) ? (VmString*)vm->heap.objects[a_val.as.ptr]->opaque.ptr : NULL;
        VmString* b = (b_val.type == VAL_STRING) ? (VmString*)vm->heap.objects[b_val.as.ptr]->opaque.ptr : NULL;
        vm_push(vm, BOOL_VAL(vm_string_lt(a, b)));
        break;
    }
    case 562: { /* string-ci=? */
        Value b_val = vm_pop(vm), a_val = vm_pop(vm);
        VmString* a = (a_val.type == VAL_STRING) ? (VmString*)vm->heap.objects[a_val.as.ptr]->opaque.ptr : NULL;
        VmString* b = (b_val.type == VAL_STRING) ? (VmString*)vm->heap.objects[b_val.as.ptr]->opaque.ptr : NULL;
        vm_push(vm, BOOL_VAL(vm_string_ci_eq(a, b)));
        break;
    }
    case 563: case 564: { /* string->number / number->string */
        if (fid == 563) { /* string->number */
            vm_string_to_number_value(vm, vm_pop(vm), 10);
        } else { /* number->string */
            Value n = vm_pop(vm);
            VmString* r = vm_number_value_to_string(vm, n);
            if (r) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, r); }
            else vm_push(vm, NIL_VAL);
        }
        break;
    }
    case 565: vm_exec_string_to_list(vm); break; /* string->list */
    case 566: { /* string-copy */
        Value s_val = vm_pop(vm);
        VmString* s = (s_val.type == VAL_STRING) ? (VmString*)vm->heap.objects[s_val.as.ptr]->opaque.ptr : NULL;
        if (s) { VmString* r = vm_string_copy(&vm->heap.regions, s); if (r) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, r); break; } }
        vm_push(vm, NIL_VAL);
        break;
    }
    case 567: { /* list->string — convert list of character codepoints to string */
        Value lst = vm_pop(vm);
        vm_push(vm, vm_list_to_string_value(vm, lst));
        break;
    }
    case 568: { /* string->number (alt ID) */
        vm_string_to_number_value(vm, vm_pop(vm), 10);
        break;
    }
    case 569: { /* number->string (alt ID) */
        Value n = vm_pop(vm);
        VmString* r = vm_number_value_to_string(vm, n);
        if (r) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, r); }
        else vm_push(vm, NIL_VAL);
        break;
    }
    case 570: { /* string-hash */
        Value s_val = vm_pop(vm);
        VmString* s = (s_val.type == VAL_STRING) ? (VmString*)vm->heap.objects[s_val.as.ptr]->opaque.ptr : NULL;
        vm_push(vm, INT_VAL(s ? (int64_t)vm_string_hash(s) : 0));
        break;
    }
    case 571: { /* string-byte-length */
        Value s_val = vm_pop(vm);
        VmString* s = (s_val.type == VAL_STRING) ? (VmString*)vm->heap.objects[s_val.as.ptr]->opaque.ptr : NULL;
        vm_push(vm, INT_VAL(s ? (int64_t)s->byte_len : 0));
        break;
    }

    /* ══════════════════════════════════════════════════════════════════════
     * I/O Operations (580-602) — port-based I/O
     * ══════════════════════════════════════════════════════════════════════ */
    case 580: { /* open-input-file(path) */
        Value path = vm_pop(vm);
        if (path.type == VAL_STRING && vm->heap.objects[path.as.ptr]->opaque.ptr) {
            VmString* s = (VmString*)vm->heap.objects[path.as.ptr]->opaque.ptr;
            VmPort* p = vm_port_open_input_file(&vm->heap.regions, s->data);
            if (p) {
                int32_t ptr = heap_alloc(&vm->heap);
                if (ptr >= 0) {
                    vm->heap.objects[ptr]->type = HEAP_PORT;
                    vm->heap.objects[ptr]->opaque.ptr = p;
                    vm_push(vm, (Value){.type = VAL_PORT, .as.ptr = ptr});
                    break;
                }
            }
        }
        vm_raise_error_msg(vm, "open-input-file: cannot open file");
        break;
    }
    case 581: { /* open-output-file(path) */
        Value path = vm_pop(vm);
        if (path.type == VAL_STRING && vm->heap.objects[path.as.ptr]->opaque.ptr) {
            VmString* s = (VmString*)vm->heap.objects[path.as.ptr]->opaque.ptr;
            VmPort* p = vm_port_open_output_file(&vm->heap.regions, s->data);
            if (p) {
                int32_t ptr = heap_alloc(&vm->heap);
                if (ptr >= 0) {
                    vm->heap.objects[ptr]->type = HEAP_PORT;
                    vm->heap.objects[ptr]->opaque.ptr = p;
                    vm_push(vm, (Value){.type = VAL_PORT, .as.ptr = ptr});
                    break;
                }
            }
        }
        vm_push(vm, NIL_VAL);
        break;
    }
    case 582: { /* close-port(port) */
        Value port_val = vm_pop(vm);
        VmPort* port = vm_value_as_port(vm, port_val);
        if (port) {
            vm_port_close(port);
        }
        vm_push(vm, (Value){.type = VAL_VOID});
        break;
    }
    case 583: { /* read-char(port) */
        Value port_val = vm_pop(vm);
        VmPort* port = vm_value_as_port(vm, port_val);
        if (!port) port = vm_current_input(vm);
        int ch = vm_port_read_char(port);
        vm_push(vm, ch == EOF ? (Value){.type = VAL_EOF} :
                              (Value){.type = VAL_CHAR, .as.i = ch});
        break;
    }
    case 584: { /* write-char(char, port) */
        Value port_value = vm_pop(vm), ch = vm_pop(vm);
        VmPort* port = vm_value_as_port(vm, port_value);
        if (!port) port = vm_current_output(vm);
        vm_port_write_char(port, (int)as_number(ch));
        vm_push(vm, (Value){.type = VAL_VOID});
        break;
    }
    case 585: { /* read-line([port]) */
        Value port_val = vm_pop(vm);
        /* `(read-line)` reads the current input port, as R7RS specifies and as
         * the native lowering does; only a port argument that is PRESENT and
         * wrong is an error. */
        VmPort* port = vm_native_absent(port_val) ? vm_current_input(vm)
                                                  : vm_value_as_port(vm, port_val);
        if ((!vm_native_absent(port_val) && port_val.type != VAL_PORT) ||
            !port || !port->is_open || port->dir != VM_PORT_INPUT) {
            vm_raise_error_msg(vm, "read-line: expected an open input port");
            break;
        }
        VmString* line = vm_port_read_line(&vm->heap.regions, port);
        if (line) {
            VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, line);
        } else {
            /* End of input is the EOF object, the same answer native gives
             * and the one `(eof-object? (read-line))` is written against. */
            vm_push(vm, (Value){.type = VAL_EOF});
        }
        break;
    }
    case 586: { /* write-char(char, port) — write to stdout if no port */
        Value ch = vm_pop(vm);
        vm_port_write_char(vm_current_output(vm), (int)as_number(ch));
        vm_push(vm, (Value){.type = VAL_VOID});
        break;
    }
    case 587: { /* write-string(str, port) */
        Value port_val = vm_pop(vm);
        Value str_val = vm_pop(vm);
        VmString* str = (str_val.type == VAL_STRING &&
                         str_val.as.ptr >= 0 && str_val.as.ptr < vm->heap.next_free &&
                         vm->heap.objects[str_val.as.ptr]->type == HEAP_STRING)
            ? (VmString*)vm->heap.objects[str_val.as.ptr]->opaque.ptr
            : NULL;
        VmPort* port = vm_value_as_port(vm, port_val);
        if (!port) port = vm_current_output(vm);
        vm_port_write_string(port, str);
        vm_push(vm, (Value){.type = VAL_VOID});
        break;
    }
    case 588: { /* _read0 — complete datum reader over current input */
        vm_push(vm, vm_reader_from_port(vm, vm_current_input(vm)));
        break;
    }
    case 619: { /* _read1(port) — complete datum reader over explicit port */
        Value port_value = vm_pop(vm);
        VmPort* port = vm_value_as_port(vm, port_value);
        if (!port || port->dir != VM_PORT_INPUT) {
            fprintf(stderr, "ERROR: read requires an open input port\n");
            vm->error = 1;
            vm_push(vm, NIL_VAL);
            break;
        }
        vm_push(vm, vm_reader_from_port(vm, port));
        break;
    }
    case 589: { /* write(datum) */
        Value v = vm_pop(vm);
        vm_emit_current(vm, v, 1);
        vm_push(vm, NIL_VAL);
        break;
    }
    case 590: { /* display(datum) — print without quoting (same as write in this VM) */
        Value v = vm_pop(vm);
        vm_emit_current(vm, v, 0);
        vm_push(vm, NIL_VAL);
        break;
    }
    case 591: { /* newline */
        vm_newline_current(vm); vm_push(vm, NIL_VAL); break;
    }
    case 592: { /* eof-object? */
        Value v = vm_pop(vm);
        vm_push(vm, BOOL_VAL(v.type == VAL_EOF));
        break;
    }
    case 593: { /* current-input-port */
        vm_push(vm, NIL_VAL); break;
    }
    case 594: { /* current-output-port */
        vm_push(vm, NIL_VAL); break;
    }
    case 595: { /* current-error-port → just return a sentinel */
        vm_push(vm, INT_VAL(-3)); /* stderr sentinel */
        break;
    }
    case 596: { /* open-input-string */
        Value str = vm_pop(vm);
        VmString* src = (str.type == VAL_STRING && vm->heap.objects[str.as.ptr]->opaque.ptr)
            ? (VmString*)vm->heap.objects[str.as.ptr]->opaque.ptr : NULL;
        VmPort* p = vm_port_open_input_string(&vm->heap.regions, src);
        if (p) {
            int32_t ptr = heap_alloc(&vm->heap);
            if (ptr >= 0) {
                vm->heap.objects[ptr]->type = HEAP_PORT;
                vm->heap.objects[ptr]->opaque.ptr = p;
                vm_push(vm, (Value){.type = VAL_PORT, .as.ptr = ptr});
                break;
            }
        }
        vm_push(vm, NIL_VAL);
        break;
    }
    case 597: { /* open-output-string */
        VmPort* p = vm_port_open_output_string(&vm->heap.regions);
        if (p) {
            int32_t ptr = heap_alloc(&vm->heap);
            if (ptr >= 0) {
                vm->heap.objects[ptr]->type = HEAP_PORT;
                vm->heap.objects[ptr]->opaque.ptr = p;
                vm_push(vm, (Value){.type = VAL_PORT, .as.ptr = ptr});
                break;
            }
        }
        vm_push(vm, NIL_VAL);
        break;
    }
    case 598: { /* get-output-string */
        Value port_val = vm_pop(vm);
        VmPort* p = vm_value_as_port(vm, port_val);
        if (p) {
            VmString* s = vm_port_get_output_string(&vm->heap.regions, p);
            if (s) {
                int32_t ptr = heap_alloc(&vm->heap);
                if (ptr >= 0) {
                    vm->heap.objects[ptr]->type = HEAP_STRING;
                    vm->heap.objects[ptr]->opaque.ptr = s;
                    vm_push(vm, (Value){.type = VAL_STRING, .as.ptr = ptr});
                    break;
                }
            }
        }
        vm_push(vm, NIL_VAL);
        break;
    }
    case 599: { /* file-exists? */
        Value path = vm_pop(vm);
        int exists = 0;
        if (path.type == VAL_STRING && vm->heap.objects[path.as.ptr]->opaque.ptr) {
            VmString* s = (VmString*)vm->heap.objects[path.as.ptr]->opaque.ptr;
            exists = vm_port_file_exists(s->data);
        }
        vm_push(vm, BOOL_VAL(exists));
        break;
    }
    case 600: { /* delete-file */
        Value path = vm_pop(vm);
        if (path.type == VAL_STRING && vm->heap.objects[path.as.ptr]->opaque.ptr) {
            VmString* s = (VmString*)vm->heap.objects[path.as.ptr]->opaque.ptr;
            vm_port_delete_file(s->data);
        }
        vm_push(vm, NIL_VAL);
        break;
    }
    case 601: { /* directory-entries(path) → list of filename strings */
        Value path_val = vm_pop(vm);
#ifdef ESHKOL_VM_WASM
        vm_push(vm, NIL_VAL); break;
#else
        if (path_val.type != VAL_STRING) { vm_push(vm, NIL_VAL); break; }
        VmString* ps = (VmString*)vm->heap.objects[path_val.as.ptr]->opaque.ptr;
        if (!ps) { vm_push(vm, NIL_VAL); break; }
        DIR* dir = opendir(ps->data);
        if (!dir) { vm_push(vm, NIL_VAL); break; }
        Value result601 = NIL_VAL;
        struct dirent* ent;
        while ((ent = readdir(dir)) != NULL) {
            if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0) continue;
            VmString* s = vm_string_from_cstr(&vm->heap.regions, ent->d_name);
            if (!s) continue;
            int32_t sp601 = heap_alloc(&vm->heap); if (sp601 < 0) continue;
            vm->heap.objects[sp601]->type = HEAP_STRING;
            vm->heap.objects[sp601]->opaque.ptr = s;
            int32_t cp601 = heap_alloc(&vm->heap); if (cp601 < 0) continue;
            vm->heap.objects[cp601]->type = HEAP_CONS;
            vm->heap.objects[cp601]->cons.car = (Value){.type = VAL_STRING, .as.ptr = sp601};
            vm->heap.objects[cp601]->cons.cdr = result601;
            result601 = PAIR_VAL(cp601);
        }
        closedir(dir);
        /* reverse to get alphabetical order */
        Value rev601 = NIL_VAL;
        while (result601.type == VAL_PAIR) {
            Value car601 = vm->heap.objects[result601.as.ptr]->cons.car;
            int32_t rp601 = heap_alloc(&vm->heap); if (rp601 < 0) break;
            vm->heap.objects[rp601]->type = HEAP_CONS;
            vm->heap.objects[rp601]->cons.car = car601;
            vm->heap.objects[rp601]->cons.cdr = rev601;
            rev601 = PAIR_VAL(rp601);
            result601 = vm->heap.objects[result601.as.ptr]->cons.cdr;
        }
        vm_push(vm, rev601);
        break;
#endif
    }
    case 602: { /* command-line → list of argv strings */
        Value result602 = NIL_VAL;
        for (int i = g_vm_argc - 1; i >= 0; i--) {
            const char* arg = (g_vm_argv && g_vm_argv[i]) ? g_vm_argv[i] : "";
            VmString* s = vm_string_from_cstr(&vm->heap.regions, arg);
            if (!s) continue;
            int32_t sp602 = heap_alloc(&vm->heap); if (sp602 < 0) continue;
            vm->heap.objects[sp602]->type = HEAP_STRING;
            vm->heap.objects[sp602]->opaque.ptr = s;
            int32_t cp602 = heap_alloc(&vm->heap); if (cp602 < 0) continue;
            vm->heap.objects[cp602]->type = HEAP_CONS;
            vm->heap.objects[cp602]->cons.car = (Value){.type = VAL_STRING, .as.ptr = sp602};
            vm->heap.objects[cp602]->cons.cdr = result602;
            result602 = PAIR_VAL(cp602);
        }
        vm_push(vm, result602);
        break;
    }
    case 2097: { /* exit(code) -> terminate the VM with the requested status */
        Value code_value = vm_pop(vm);
        int status;
        if (code_value.type == VAL_FLOAT) {
            /* Match SystemCodegen::exitProgram: inexact statuses are clamped
             * to the documented libc range before termination. */
            double code = code_value.as.f;
            if (code < 0.0) code = 0.0;
            if (code > 255.0) code = 255.0;
            status = (int)code;
        } else if (code_value.type == VAL_INT) {
            /* Native LLVM truncates exact integers to i32 before libc applies
             * the host exit-status convention. */
            status = (int32_t)code_value.as.i;
        } else if (code_value.type == VAL_BOOL) {
            /* R7RS 6.11, matched by SystemCodegen::boolToExitCodeI32: #t =>
             * successful termination (0), #f => unsuccessful (1). Before this,
             * as_number_vm() answered 0.0 for EITHER boolean (no VAL_BOOL arm),
             * so `(exit #f)` silently exited 0 on the VM while native raised. */
            status = code_value.as.b ? 0 : 1;
        } else {
            /* LE-21: anything else (a pointer, a char, ...) is not a
             * documented exit-code shape. Native's unpackExitCode() raises a
             * catchable error for the same set of types instead of guessing a
             * status (the previous as_number_vm() fallback silently answered
             * 0.0), so mirror that here rather than terminate with an
             * unspecified status. */
            vm_raise_error_msg(vm, "exit: exit code must be an integer, flonum, or boolean");
            break;
        }
        /* `at-exit` is a VM-lifetime facility; explicit exit must drain it just
         * like the normal VM teardown path before libc terminates the process. */
        vm_run_exit_handlers(vm);
        exit(status);
        break; /* unreachable; keeps the dispatcher case structurally complete */
    }
    case 603: { /* term-cursor-pos → (row . col), or (0 . 0) off-TTY */
        int row = 0;
        int col = 0;
        (void)vm_query_terminal_cursor(&row, &col);
        vm_push(vm, vm_int_pair(vm, row, col));
        break;
    }
    case 1930: { /* term-set-scroll-region(top, bottom) → bool */
        Value bottom_val = vm_pop(vm), top_val = vm_pop(vm);
        int top = (int)as_number(top_val);
        int bottom = (int)as_number(bottom_val);
        if (top < 1) top = 1;
        if (bottom >= top) {
            vm_term_printf_tty("\033[%d;%dr", top, bottom);
            vm_push(vm, BOOL_VAL(1));
        } else {
            vm_push(vm, BOOL_VAL(0));
        }
        break;
    }
    case 1931: { /* term-reset-scroll-region() → bool */
        vm_term_write_tty("\033[r");
        vm_push(vm, BOOL_VAL(1));
        break;
    }
    case 1932: { /* term-enable-mouse() → bool */
        vm_term_write_tty("\033[?1000h\033[?1006h");
        vm_push(vm, BOOL_VAL(1));
        break;
    }
    case 1933: { /* term-disable-mouse() → bool */
        vm_term_write_tty("\033[?1006l\033[?1000l");
        vm_push(vm, BOOL_VAL(1));
        break;
    }
    case 1934: { /* term-read-mouse-event(timeout-ms) → (button x y modifiers type) or #f */
        Value timeout_val = vm_pop(vm);
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
        int timeout_ms = (int)as_number(timeout_val);
        if (timeout_ms < 0) timeout_ms = 0;
        if (vm_term_stdin_is_tty()) {
            struct pollfd pfd;
            pfd.fd = STDIN_FILENO;
            pfd.events = POLLIN;
            pfd.revents = 0;
            if (poll(&pfd, 1, timeout_ms) > 0 && (pfd.revents & POLLIN)) {
                char buf[64];
                int old_flags = fcntl(STDIN_FILENO, F_GETFL, 0);
                if (old_flags >= 0 && fcntl(STDIN_FILENO, F_SETFL, old_flags | O_NONBLOCK) == 0) {
                    ssize_t n = read(STDIN_FILENO, buf, sizeof(buf) - 1);
                    (void)fcntl(STDIN_FILENO, F_SETFL, old_flags);
                    if (n > 0) {
                        buf[n] = '\0';
                        int b = 0, x = 0, y = 0;
                        char kind = '\0';
                        if (sscanf(buf, "\033[<%d;%d;%d%c", &b, &x, &y, &kind) == 4) {
                            const char* type = (kind == 'm') ? "release" : "press";
                            int button = b & 3;
                            int modifiers = b & (4 | 8 | 16);
                            Value result = NIL_VAL;
                            result = vm_cons_value(vm, vm_string_value(vm, type, -1), result);
                            result = vm_cons_value(vm, INT_VAL(modifiers), result);
                            result = vm_cons_value(vm, INT_VAL(y), result);
                            result = vm_cons_value(vm, INT_VAL(x), result);
                            result = vm_cons_value(vm, INT_VAL(button), result);
                            vm_push(vm, result);
                            break;
                        }
                    }
                }
            }
        }
#else
        (void)timeout_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 1935: { /* term-enable-alternate-screen() → bool */
        vm_term_write_tty("\033[?1049h");
        vm_push(vm, BOOL_VAL(1));
        break;
    }
    case 1936: { /* term-disable-alternate-screen() → bool */
        vm_term_write_tty("\033[?1049l");
        vm_push(vm, BOOL_VAL(1));
        break;
    }
    case 1937: { /* term-clipboard-write(text) → bool */
        Value text_val = vm_pop(vm);
        VmString* text = vm_value_as_string(vm, text_val);
        if (!text || !text->data) {
            vm_push(vm, BOOL_VAL(0));
            break;
        }
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
        if (vm_term_stdout_is_tty() && text->byte_len <= 4096) {
            static const char table[] =
                "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
            char encoded[5500];
            int pos = 0;
            for (int i = 0; i < text->byte_len; i += 3) {
                unsigned int a = (unsigned char)text->data[i];
                unsigned int b = (i + 1 < text->byte_len) ? (unsigned char)text->data[i + 1] : 0;
                unsigned int c = (i + 2 < text->byte_len) ? (unsigned char)text->data[i + 2] : 0;
                encoded[pos++] = table[(a >> 2) & 63];
                encoded[pos++] = table[((a & 3) << 4) | ((b >> 4) & 15)];
                encoded[pos++] = (i + 1 < text->byte_len) ? table[((b & 15) << 2) | ((c >> 6) & 3)] : '=';
                encoded[pos++] = (i + 2 < text->byte_len) ? table[c & 63] : '=';
            }
            encoded[pos] = '\0';
            fputs("\033]52;c;", stdout);
            fputs(encoded, stdout);
            fputs("\a", stdout);
            fflush(stdout);
        }
#endif
        vm_push(vm, BOOL_VAL(1));
        break;
    }
    case 1938: { /* term-clipboard-read() → string or #f */
        vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 1939: { /* term-hyperlink(url, text) → string */
        Value text_val = vm_pop(vm), url_val = vm_pop(vm);
        VmString* url = vm_value_as_string(vm, url_val);
        VmString* text = vm_value_as_string(vm, text_val);
        if (url && url->data && text && text->data) {
            char buf[8192];
            int n = snprintf(buf, sizeof(buf), "\033]8;;%s\033\\%s\033]8;;\033\\",
                             url->data, text->data);
            if (n >= 0 && n < (int)sizeof(buf)) {
                vm_push(vm, vm_string_value(vm, buf, n));
                break;
            }
        }
        vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 1940: { /* term-detect-capabilities() → alist */
        int color_depth = 8;
        int unicode = 0;
        const char* colorterm = getenv("COLORTERM");
        const char* term = getenv("TERM");
        const char* lang = getenv("LANG");
        if (colorterm && (strstr(colorterm, "truecolor") || strstr(colorterm, "24bit")))
            color_depth = 24;
        else if (term && strstr(term, "256color"))
            color_depth = 8;
        if ((lang && (strstr(lang, "UTF-8") || strstr(lang, "utf8"))) ||
            (term && strstr(term, "utf")))
            unicode = 1;
        Value result = NIL_VAL;
        result = vm_cons_value(vm, vm_alist_entry(vm, "tty", BOOL_VAL(vm_term_stdout_is_tty())), result);
        result = vm_cons_value(vm, vm_alist_entry(vm, "unicode", BOOL_VAL(unicode)), result);
        result = vm_cons_value(vm, vm_alist_entry(vm, "color-depth", INT_VAL(color_depth)), result);
        vm_push(vm, result);
        break;
    }
    case 1941: { /* term-bell() → bool */
        vm_term_write_tty("\a");
        vm_push(vm, BOOL_VAL(1));
        break;
    }
    case 1942: { /* fs-watch-native(path, callback) → watcher or #f */
        Value callback_val = vm_pop(vm), path_val = vm_pop(vm);
        (void)callback_val;
        VmString* path = vm_value_as_string(vm, path_val);
        int handle = path ? vm_file_watch_start(vm, path->data, 0) : -1;
        if (handle > 0) vm_push(vm, INT_VAL((int64_t)handle));
        else vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 1943: { /* fs-watch-recursive(path, callback) → watcher or #f */
        Value callback_val = vm_pop(vm), path_val = vm_pop(vm);
        (void)callback_val;
        VmString* path = vm_value_as_string(vm, path_val);
        int handle = path ? vm_file_watch_start(vm, path->data, 1) : -1;
        if (handle > 0) vm_push(vm, INT_VAL((int64_t)handle));
        else vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 1944: { /* fs-watch-poll(watcher) → "event\tpath" or #f */
        Value handle_val = vm_pop(vm);
        int handle = (int)as_number(handle_val);
        if (handle > 0 && handle < (int)(sizeof(vm->fs_watchers) / sizeof(vm->fs_watchers[0])) &&
            vm->fs_watchers[handle].active) {
            int exists = 0;
            int64_t mtime_ns = 0;
            int64_t size = 0;
            vm_file_watch_signature(vm->fs_watchers[handle].path, &exists, &mtime_ns, &size);
            const char* event = NULL;
            if (vm->fs_watchers[handle].exists && !exists)
                event = "delete";
            else if (!vm->fs_watchers[handle].exists && exists)
                event = "create";
            else if (exists && (mtime_ns != vm->fs_watchers[handle].mtime_ns ||
                               size != vm->fs_watchers[handle].size))
                event = "change";

            vm->fs_watchers[handle].exists = exists;
            vm->fs_watchers[handle].mtime_ns = mtime_ns;
            vm->fs_watchers[handle].size = size;
            if (event) {
                char buf[1200];
                int n = snprintf(buf, sizeof(buf), "%s\t%s", event, vm->fs_watchers[handle].path);
                if (n > 0 && n < (int)sizeof(buf)) {
                    vm_push(vm, vm_string_value(vm, buf, n));
                    break;
                }
            }
        }
        vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 1945: { /* fs-unwatch(watcher) → bool */
        Value handle_val = vm_pop(vm);
        int handle = (int)as_number(handle_val);
        if (handle > 0 && handle < (int)(sizeof(vm->fs_watchers) / sizeof(vm->fs_watchers[0])) &&
            vm->fs_watchers[handle].active) {
            memset(&vm->fs_watchers[handle], 0, sizeof(vm->fs_watchers[handle]));
            vm_push(vm, BOOL_VAL(1));
            break;
        }
        vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 1946: { /* ansi-strip(str) → string or #f */
        Value str_val = vm_pop(vm);
        VmString* s = vm_value_as_string(vm, str_val);
        vm_push(vm, vm_ansi_strip_value(vm, s));
        break;
    }
    case 1947: { /* string-display-width(str) → integer */
        Value str_val = vm_pop(vm);
        VmString* s = vm_value_as_string(vm, str_val);
        vm_push(vm, INT_VAL(s ? vm_string_display_width_bytes(s->data, s->byte_len) : 0));
        break;
    }
    case 1948: { /* string-truncate-display(str, max, suffix) → string */
        Value suffix_val = vm_pop(vm);
        Value max_val = vm_pop(vm);
        Value str_val = vm_pop(vm);
        VmString* s = vm_value_as_string(vm, str_val);
        VmString* suffix = vm_value_as_string(vm, suffix_val);
        vm_push(vm, vm_string_truncate_display_value(vm, s, (int64_t)as_number(max_val), suffix));
        break;
    }
    case 1949: { /* executable-path(name) → string or #f */
        Value name_val = vm_pop(vm);
        VmString* name = vm_value_as_string(vm, name_val);
        vm_push(vm, vm_executable_path_value(vm, name ? name->data : NULL));
        break;
    }
    case 1950: { /* monotonic-time-ms() → integer */
        vm_push(vm, INT_VAL(vm_monotonic_time_ms()));
        break;
    }
    case 1951: { /* temp-directory() → string */
        const char* tmp = vm_temp_directory_path();
        vm_push(vm, vm_string_value(vm, tmp, -1));
        break;
    }
    case 1952: { /* prevent-sleep(reason) → handle or #f */
        Value reason_val = vm_pop(vm);
        (void)reason_val;
        int64_t handle = vm_prevent_sleep_start(vm);
        if (handle > 0) vm_push(vm, INT_VAL(handle));
        else vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 1953: { /* allow-sleep(handle) → bool */
        Value handle_val = vm_pop(vm);
        vm_push(vm, BOOL_VAL(vm_prevent_sleep_stop(vm, (int64_t)as_number(handle_val))));
        break;
    }
    case 1954: { /* url-encode(str) → string */
        Value str_val = vm_pop(vm);
        VmString* s = vm_value_as_string(vm, str_val);
        vm_push(vm, vm_url_encode_value(vm, s));
        break;
    }
    case 1955: { /* url-decode(str) → string */
        Value str_val = vm_pop(vm);
        VmString* s = vm_value_as_string(vm, str_val);
        vm_push(vm, vm_url_decode_value(vm, s));
        break;
    }
    case 1960: { /* url-parse(str) → alist or #f */
        Value str_val = vm_pop(vm);
        VmString* s = vm_value_as_string(vm, str_val);
        vm_push(vm, vm_url_parse_value(vm, s));
        break;
    }
    case 1961: { /* base64url-encode(data) → string */
        Value data_val = vm_pop(vm);
        vm_push(vm, vm_base64url_encode_value(vm, data_val));
        break;
    }
    case 1962: { /* base64url-decode(data) → string or #f */
        Value data_val = vm_pop(vm);
        vm_push(vm, vm_base64url_decode_value(vm, data_val));
        break;
    }
    case 2080: { /* base64-encode-string(data) → padded RFC 4648 string */
        Value data_val = vm_pop(vm);
        vm_push(vm, vm_base64_encode_value(vm, data_val));
        break;
    }
    case 2081: { /* base64-decode-string(data) → decoded string or #f */
        Value data_val = vm_pop(vm);
        vm_push(vm, vm_base64_decode_value(vm, data_val));
        break;
    }
    case 1963: { /* uuid-v4() → string */
        vm_push(vm, vm_uuid_v4_value(vm));
        break;
    }
    case 1964: { /* constant-time-equal?(a, b) → bool */
        Value b_val = vm_pop(vm), a_val = vm_pop(vm);
        vm_push(vm, vm_constant_time_equal_value(vm, a_val, b_val));
        break;
    }
    case 1965: { /* sha256-file(path) → string or #f */
        Value path_val = vm_pop(vm);
        vm_push(vm, vm_sha256_file_value(vm, vm_value_as_string(vm, path_val)));
        break;
    }
    case 1966: { /* regex-compile(pattern) → handle or #f */
        Value pattern_val = vm_pop(vm);
        int handle = vm_regex_compile_handle(vm, vm_value_as_string(vm, pattern_val));
        if (handle > 0) vm_push(vm, INT_VAL((int64_t)handle));
        else vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 1967: { /* regex-free(handle) → bool */
        Value handle_val = vm_pop(vm);
        vm_push(vm, BOOL_VAL(vm_regex_free_handle(vm, handle_val)));
        break;
    }
    case 1968: { /* regex-match(handle, subject) → string or #f */
        Value subject_val = vm_pop(vm), handle_val = vm_pop(vm);
        vm_push(vm, vm_regex_match_value(vm, vm_regex_get(vm, handle_val),
                                         vm_value_as_string(vm, subject_val), 0));
        break;
    }
    case 1969: { /* regex-match?(handle, subject) → bool */
        Value subject_val = vm_pop(vm), handle_val = vm_pop(vm);
        vm_push(vm, vm_regex_match_value(vm, vm_regex_get(vm, handle_val),
                                         vm_value_as_string(vm, subject_val), 1));
        break;
    }
    case 1970: { /* regex-match-groups(handle, subject) → alist or #f */
        Value subject_val = vm_pop(vm), handle_val = vm_pop(vm);
        vm_push(vm, vm_regex_match_groups_value(vm, vm_regex_get(vm, handle_val),
                                                vm_value_as_string(vm, subject_val)));
        break;
    }
    case 1971: { /* regex-split(handle, subject) → list or #f */
        Value subject_val = vm_pop(vm), handle_val = vm_pop(vm);
        vm_push(vm, vm_regex_split_value(vm, vm_regex_get(vm, handle_val),
                                         vm_value_as_string(vm, subject_val)));
        break;
    }
    case 1972: { /* current-timestamp() → seconds since epoch */
        vm_push(vm, FLOAT_VAL((double)vm_current_time_ns_now() / 1000000000.0));
        break;
    }
    case 1973: { /* current-time-ns() → integer nanoseconds since epoch */
        vm_push(vm, INT_VAL(vm_current_time_ns_now()));
        break;
    }
    case 1974: { /* format-iso8601(ns) → string */
        Value ns_val = vm_pop(vm);
        vm_push(vm, vm_format_iso8601_value(vm, ns_val));
        break;
    }
    case 1975: { /* parse-iso8601(str) → integer nanoseconds or #f */
        Value str_val = vm_pop(vm);
        vm_push(vm, vm_parse_iso8601_value(vm, vm_value_as_string(vm, str_val)));
        break;
    }
    case 1976: { /* format-relative(seconds-ago) → string */
        Value seconds_val = vm_pop(vm);
        vm_push(vm, vm_format_relative_value(vm, (int64_t)as_number(seconds_val)));
        break;
    }
    case 1977: { /* local-timezone-offset() → seconds east of UTC */
        vm_push(vm, INT_VAL(vm_local_timezone_offset_seconds()));
        break;
    }
    case 1978: { /* diff-lines(old, new) → list of prefixed lines */
        Value new_val = vm_pop(vm), old_val = vm_pop(vm);
        vm_push(vm, vm_diff_lines_value(vm, vm_value_as_string(vm, old_val),
                                        vm_value_as_string(vm, new_val)));
        break;
    }
    case 1979: { /* fuzzy-match(pattern, candidates, key-fn, max) → ((score . candidate) ...) */
        Value max_val = vm_pop(vm), key_fn_val = vm_pop(vm);
        Value candidates_val = vm_pop(vm), pattern_val = vm_pop(vm);
        vm_push(vm, vm_fuzzy_match_value(vm, vm_value_as_string(vm, pattern_val),
                                         candidates_val, key_fn_val,
                                         (int)as_number(max_val)));
        break;
    }
    case 1980: { /* semver-parse(str) → alist or #f */
        Value str_val = vm_pop(vm);
        vm_push(vm, vm_semver_parse_value(vm, vm_value_as_string(vm, str_val)));
        break;
    }
    case 1981: { /* semver-compare(a, b) → -1, 0, 1, or #f */
        Value b_val = vm_pop(vm), a_val = vm_pop(vm);
        vm_push(vm, vm_semver_compare_value(vm, vm_value_as_string(vm, a_val),
                                            vm_value_as_string(vm, b_val)));
        break;
    }
    case 1982: { /* semver-satisfies?(version, range) → bool */
        Value range_val = vm_pop(vm), version_val = vm_pop(vm);
        vm_push(vm, vm_semver_satisfies_value(vm, vm_value_as_string(vm, version_val),
                                              vm_value_as_string(vm, range_val)));
        break;
    }
    case 1983: { /* make-pipe() → (read-fd . write-fd) or #f */
#if defined(ESHKOL_VM_WASM)
        int r = vm_guest_fd_alloc(vm), w = -1;
        /* Reserve the first slot before looking for the peer; otherwise the
         * allocator returns the same free slot twice and the pipe aliases one
         * writable endpoint (the read side can never become ready). */
        if (r >= 0) {
            vm->guest_fds[r].open = 1;
            w = vm_guest_fd_alloc(vm);
        }
        if (r >= 0 && w >= 0) {
            memset(&vm->guest_fds[r], 0, sizeof(vm->guest_fds[r]));
            memset(&vm->guest_fds[w], 0, sizeof(vm->guest_fds[w]));
            vm->guest_fds[r].open = vm->guest_fds[w].open = 1;
            vm->guest_fds[r].pipe = vm->guest_fds[w].pipe = r;
            vm->guest_fds[r].peer = w;
            vm->guest_fds[w].peer = r;
            vm->guest_fds[w].writable = 1;
            vm_push(vm, vm_cons_value(vm, INT_VAL(r), INT_VAL(w)));
            break;
        }
        if (r >= 0) vm->guest_fds[r].open = 0;
#elif !defined(_WIN32)
        int fds[2];
        if (pipe(fds) == 0) {
            Value pair = vm_cons_value(vm, INT_VAL((int64_t)fds[0]), INT_VAL((int64_t)fds[1]));
            vm_push(vm, pair);
            break;
        }
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 1984: { /* fd-write(fd, string-or-bytevector) → bytes or #f */
        Value data_val = vm_pop(vm), fd_val = vm_pop(vm);
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
        int fd = (int)as_number(fd_val);
        const void* data = NULL;
        size_t len = 0;
        VmString* s = vm_value_as_string(vm, data_val);
        if (s && s->data) {
            data = s->data;
            len = (size_t)s->byte_len;
        } else {
            VmBytevector* bv = vm_value_as_bytevector(vm, data_val);
            if (bv && bv->data) {
                data = bv->data;
                len = (size_t)bv->len;
            }
        }
        if (fd >= 0 && data) {
            ssize_t n = write(fd, data, len);
            if (n >= 0) {
                vm_push(vm, INT_VAL((int64_t)n));
                break;
            }
        }
#elif defined(ESHKOL_VM_WASM)
        int fd = (int)as_number(fd_val);
        VmGuestFd* out = vm_guest_fd_valid(vm, fd) ? &vm->guest_fds[fd] : NULL;
        VmString* s = vm_value_as_string(vm, data_val);
        VmBytevector* bv = s ? NULL : vm_value_as_bytevector(vm, data_val);
        const unsigned char* src = s ? (const unsigned char*)s->data : (bv ? bv->data : NULL);
        size_t len = s ? (size_t)s->byte_len : (bv ? (size_t)bv->len : 0);
        if (out && out->writable && out->peer >= 0 &&
            vm_guest_fd_valid(vm, out->peer) && src) {
            VmGuestFd* in = &vm->guest_fds[out->peer];
            size_t avail = sizeof(in->data) - in->len;
            if (len > avail) len = avail;
            memcpy(in->data + in->len, src, len); in->len += len;
            vm_push(vm, INT_VAL((int64_t)len)); break;
        }
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 1985: { /* make-line-reader(fd, callback) → reader or #f */
        Value callback_val = vm_pop(vm), fd_val = vm_pop(vm);
        (void)callback_val;
        int handle = vm_line_reader_start(vm, (int)as_number(fd_val));
        if (handle > 0) vm_push(vm, INT_VAL((int64_t)handle));
        else vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 1986: { /* line-reader-poll(reader) → line string or #f */
        Value handle_val = vm_pop(vm);
        vm_push(vm, vm_line_reader_poll_value(vm, (int)as_number(handle_val)));
        break;
    }
    case 1987: { /* line-reader-close(reader) → bool */
        Value handle_val = vm_pop(vm);
        int handle = (int)as_number(handle_val);
        if (handle > 0 && handle < (int)(sizeof(vm->line_readers) / sizeof(vm->line_readers[0])) &&
            vm->line_readers[handle].active) {
            memset(&vm->line_readers[handle], 0, sizeof(vm->line_readers[handle]));
            vm_push(vm, BOOL_VAL(1));
            break;
        }
        vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 1988: { /* fd-close(fd) → bool */
        Value fd_val = vm_pop(vm);
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
        int fd = (int)as_number(fd_val);
        if (fd >= 0 && close(fd) == 0) {
            vm_push(vm, BOOL_VAL(1));
            break;
        }
#elif defined(ESHKOL_VM_WASM)
        int fd = (int)as_number(fd_val);
        if (vm_guest_fd_valid(vm, fd)) {
            vm->guest_fds[fd].open = 0;
            vm_guest_loop_forget_fd(vm, fd);
            vm_push(vm, BOOL_VAL(1)); break;
        }
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }
    /* ═══════════════════════════════════════════════════════════════
     * ESH-0011 portable event loop — IDs 2220-2225.
     *
     * These forward straight to lib/core/event_loop.c, so handles, interest
     * bits, poll results and the error contract are byte-identical to the
     * JIT/AOT backends. The contract mirrored here:
     *   • make-event-loop → integer handle, or #f where no loop exists
     *   • use of a closed handle raises catchably (fails closed)
     *   • close of an already-closed handle → #f (observable, not fatal)
     *   • poll timeout → '(), not #f
     * ═══════════════════════════════════════════════════════════════ */
    case 2220: { /* make-event-loop(max-events) → handle or #f */
        Value max_val = vm_pop(vm);
#ifdef ESHKOL_VM_WASM
        int requested = (int)as_number(max_val), slot = -1;
        if (requested <= 0 || requested > VM_GUEST_FD_MAX) {
            vm_raise_error_msg(vm, "make-event-loop: max-events out of range"); break;
        }
        for (int i = 0; i < VM_GUEST_LOOP_MAX; ++i)
            if (!vm->guest_loops[i].open) { slot = i; break; }
        if (slot < 0) { vm_push(vm, BOOL_VAL(0)); break; }
        const uint32_t generation = vm->guest_loops[slot].generation + 1u;
        memset(&vm->guest_loops[slot], 0, sizeof(vm->guest_loops[slot]));
        vm->guest_loops[slot].generation = generation ? generation : 1u;
        vm->guest_loops[slot].open = 1;
        vm->guest_loops[slot].max_fds = requested;
        vm->guest_loops[slot].n_fds = 0;
        vm_push(vm, INT_VAL(((int64_t)vm->guest_loops[slot].generation <<
                             VM_GUEST_LOOP_SLOT_BITS) | (slot + 1)));
#else
        int64_t requested = (int64_t)as_number(max_val);
        if (requested <= 0 || requested > ESHKOL_EVENT_LOOP_MAX_EVENTS) {
            vm_raise_error_msg(vm, "make-event-loop: max-events out of range");
            break;
        }
        int64_t handle = eshkol_event_loop_open_handle((int)requested);
        vm_push(vm, handle > 0 ? INT_VAL(handle) : BOOL_VAL(0));
#endif
        break;
    }
    case 2221: { /* event-loop-add-fd!(loop, fd, events) → #t */
        Value events_val = vm_pop(vm), fd_val = vm_pop(vm), loop_val = vm_pop(vm);
#ifdef ESHKOL_VM_WASM
        int handle = (int)as_number(loop_val), fd = (int)as_number(fd_val);
        VmGuestLoop* loop = vm_guest_loop_valid(vm, handle) ?
            &vm->guest_loops[(handle & VM_GUEST_LOOP_SLOT_MASK) - 1] : NULL;
        if (!loop || !vm_guest_fd_valid(vm, fd) || (events_val.as.i & 3) == 0) {
            vm_raise_error_msg(vm, "event-loop-add-fd!: invalid guest descriptor"); break;
        }
        int found = -1;
        for (int i = 0; i < loop->n_fds; ++i) if (loop->fds[i] == fd) found = i;
        if (found < 0) {
            if (loop->n_fds >= loop->max_fds) { vm_push(vm, BOOL_VAL(0)); break; }
            found = loop->n_fds++;
            loop->fds[found] = fd;
        }
        loop->events[found] = (int)as_number(events_val);
        vm_push(vm, BOOL_VAL(1));
#else
        eshkol_event_loop_t* loop =
            eshkol_event_loop_from_handle((int64_t)as_number(loop_val));
        if (!loop) {
            vm_raise_error_msg(vm, "event-loop-add-fd!: not an open event loop");
            break;
        }
        int fd = (int)as_number(fd_val);
        int events = (int)as_number(events_val);
        if (fd < 0) {
            vm_raise_error_msg(vm, "event-loop-add-fd!: not a file descriptor");
            break;
        }
        if ((events & ESHKOL_EVENT_ALL) == 0) {
            vm_raise_error_msg(vm, "event-loop-add-fd!: interest mask must "
                                   "include 1 (read) and/or 2 (write)");
            break;
        }
        if (eshkol_event_loop_add(loop, fd, events, (uint64_t)fd)
                != ESHKOL_EVENT_LOOP_OK) {
            vm_raise_error_msg(vm, "event-loop-add-fd!: the platform cannot "
                                   "watch that descriptor");
            break;
        }
        vm_push(vm, BOOL_VAL(1));
#endif
        break;
    }
    case 2222: { /* event-loop-remove-fd!(loop, fd) → #t or #f */
        Value fd_val = vm_pop(vm), loop_val = vm_pop(vm);
#ifdef ESHKOL_VM_WASM
        int handle = (int)as_number(loop_val), fd = (int)as_number(fd_val);
        VmGuestLoop* loop = vm_guest_loop_valid(vm, handle) ?
            &vm->guest_loops[(handle & VM_GUEST_LOOP_SLOT_MASK) - 1] : NULL;
        if (!loop) { vm_raise_error_msg(vm, "event-loop-remove-fd!: not an open event loop"); break; }
        int found = -1;
        for (int i = 0; i < loop->n_fds; ++i) if (loop->fds[i] == fd) found = i;
        if (found < 0) { vm_push(vm, BOOL_VAL(0)); break; }
        loop->fds[found] = loop->fds[--loop->n_fds];
        loop->events[found] = loop->events[loop->n_fds];
        vm_push(vm, BOOL_VAL(1));
#else
        eshkol_event_loop_t* loop =
            eshkol_event_loop_from_handle((int64_t)as_number(loop_val));
        if (!loop) {
            vm_raise_error_msg(vm, "event-loop-remove-fd!: not an open event loop");
            break;
        }
        int rc = eshkol_event_loop_remove(loop, (int)as_number(fd_val));
        /* ENOENT is an answer, not a failure: not-watched is the asked-for state. */
        vm_push(vm, BOOL_VAL(rc == ESHKOL_EVENT_LOOP_OK));
#endif
        break;
    }
    case 2223: { /* event-loop-poll(loop, timeout-ms) → ((fd . events) ...) */
        Value timeout_val = vm_pop(vm), loop_val = vm_pop(vm);
#ifdef ESHKOL_VM_WASM
        int handle = (int)as_number(loop_val);
        VmGuestLoop* loop = vm_guest_loop_valid(vm, handle) ?
            &vm->guest_loops[(handle & VM_GUEST_LOOP_SLOT_MASK) - 1] : NULL;
        if (!loop) { vm_raise_error_msg(vm, "event-loop-poll: not an open event loop"); break; }
        const int timeout_ms = (int)as_number(timeout_val);
        Value ready = vm_guest_ready_list(vm, loop);
        if (ready.type == VAL_NIL && timeout_ms > 0 && vm_guest_wait_ms_host(timeout_ms))
            ready = vm_guest_ready_list(vm, loop);
        vm_push(vm, ready);
#else
        eshkol_event_loop_t* loop =
            eshkol_event_loop_from_handle((int64_t)as_number(loop_val));
        if (!loop) {
            vm_raise_error_msg(vm, "event-loop-poll: not an open event loop");
            break;
        }
        const eshkol_event_t* events = NULL;
        int n = 0;
        if (eshkol_event_loop_poll(loop, (int)as_number(timeout_val), &events, &n)
                != ESHKOL_EVENT_LOOP_OK) {
            vm_raise_error_msg(vm, "event-loop-poll: operating system error");
            break;
        }
        /* Built back-to-front so the list preserves the kernel's order. */
        Value list = NIL_VAL;
        for (int i = n - 1; i >= 0; --i) {
            Value entry = vm_cons_value(vm, INT_VAL((int64_t)events[i].fd),
                                        INT_VAL((int64_t)events[i].events));
            list = vm_cons_value(vm, entry, list);
        }
        vm_push(vm, list);
#endif
        break;
    }
    case 2224: { /* event-loop-close(loop) → #t, or #f if already closed */
        Value loop_val = vm_pop(vm);
#ifdef ESHKOL_VM_WASM
        int handle = (int)as_number(loop_val);
        if (!vm_guest_loop_valid(vm, handle)) { vm_push(vm, BOOL_VAL(0)); break; }
        VmGuestLoop* loop = &vm->guest_loops[(handle & VM_GUEST_LOOP_SLOT_MASK) - 1];
        loop->n_fds = 0;
        memset(loop->fds, 0, sizeof(loop->fds));
        memset(loop->events, 0, sizeof(loop->events));
        loop->open = 0;
        vm_push(vm, BOOL_VAL(1));
#else
        vm_push(vm, BOOL_VAL(eshkol_event_loop_close_handle(
                                 (int64_t)as_number(loop_val))
                             == ESHKOL_EVENT_LOOP_OK));
#endif
        break;
    }
    case 2225: { /* event-loop-backend() → backend name string */
#ifdef ESHKOL_VM_WASM
        vm_push(vm, vm_string_value(vm, "guest", -1));
#else
        vm_push(vm, vm_string_value(vm, eshkol_event_loop_backend_name(), -1));
#endif
        break;
    }
    case 1989: { /* make-lru-cache(max-size) → cache or #f */
        Value max_val = vm_pop(vm);
        int handle = vm_lru_create(vm, (int)as_number(max_val));
        if (handle > 0) vm_push(vm, INT_VAL((int64_t)handle));
        else vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 1990: { /* lru-get(cache, key) → value or #f */
        Value key_val = vm_pop(vm), cache_val = vm_pop(vm);
        vm_push(vm, vm_lru_get_value(vm, (int)as_number(cache_val), key_val));
        break;
    }
    case 1991: { /* lru-set!(cache, key, value) → bool */
        Value value_val = vm_pop(vm), key_val = vm_pop(vm), cache_val = vm_pop(vm);
        vm_push(vm, BOOL_VAL(vm_lru_set_value(vm, (int)as_number(cache_val), key_val, value_val)));
        break;
    }
    case 1992: { /* lru-has?(cache, key) → bool */
        Value key_val = vm_pop(vm), cache_val = vm_pop(vm);
        vm_push(vm, BOOL_VAL(vm_lru_find_entry(vm, (int)as_number(cache_val), key_val) >= 0));
        break;
    }
    case 1993: { /* lru-delete!(cache, key) → bool */
        Value key_val = vm_pop(vm), cache_val = vm_pop(vm);
        int handle = (int)as_number(cache_val);
        int idx = vm_lru_find_entry(vm, handle, key_val);
        if (idx >= 0) {
            memset(&vm->lru_caches[handle].entries[idx], 0, sizeof(vm->lru_caches[handle].entries[idx]));
            if (vm->lru_caches[handle].size > 0) vm->lru_caches[handle].size--;
            vm_push(vm, BOOL_VAL(1));
        } else {
            vm_push(vm, BOOL_VAL(0));
        }
        break;
    }
    case 1994: { /* lru-clear!(cache) → bool */
        Value cache_val = vm_pop(vm);
        int handle = (int)as_number(cache_val);
        if (vm_lru_cache_valid(vm, handle)) {
            memset(vm->lru_caches[handle].entries, 0, sizeof(vm->lru_caches[handle].entries));
            vm->lru_caches[handle].size = 0;
            vm_push(vm, BOOL_VAL(1));
        } else {
            vm_push(vm, BOOL_VAL(0));
        }
        break;
    }
    case 1995: { /* lru-size(cache) → integer */
        Value cache_val = vm_pop(vm);
        int handle = (int)as_number(cache_val);
        if (vm_lru_cache_valid(vm, handle))
            vm_push(vm, INT_VAL((int64_t)vm->lru_caches[handle].size));
        else
            vm_push(vm, INT_VAL(0));
        break;
    }
    case 1996: { /* _emit-event(emitter, event, args-list) → invoked-count or #f */
        Value args_val = vm_pop(vm), event_val = vm_pop(vm), emitter_val = vm_pop(vm);
        int invoked = vm_event_emit(vm, (int)as_number(emitter_val), event_val, args_val);
        if (invoked >= 0) vm_push(vm, INT_VAL((int64_t)invoked));
        else vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 1997: { /* make-event-emitter() → emitter or #f */
        int handle = vm_event_emitter_create(vm);
        if (handle > 0) vm_push(vm, INT_VAL((int64_t)handle));
        else vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 1998: { /* on!(emitter, event, handler) → bool */
        Value handler_val = vm_pop(vm), event_val = vm_pop(vm), emitter_val = vm_pop(vm);
        vm_push(vm, BOOL_VAL(vm_event_listener_add(vm, (int)as_number(emitter_val),
                                                   event_val, handler_val, 0)));
        break;
    }
    case 1999: { /* once!(emitter, event, handler) → bool */
        Value handler_val = vm_pop(vm), event_val = vm_pop(vm), emitter_val = vm_pop(vm);
        vm_push(vm, BOOL_VAL(vm_event_listener_add(vm, (int)as_number(emitter_val),
                                                   event_val, handler_val, 1)));
        break;
    }
    case 2000: { /* off!(emitter, event, handler) → removed-count */
        Value handler_val = vm_pop(vm), event_val = vm_pop(vm), emitter_val = vm_pop(vm);
        vm_push(vm, INT_VAL((int64_t)vm_event_listener_remove(vm, (int)as_number(emitter_val),
                                                              event_val, handler_val)));
        break;
    }
    case 2001: { /* make-channel(capacity) → channel or #f */
        Value capacity_val = vm_pop(vm);
        int handle = vm_channel_create(vm, (int)as_number(capacity_val));
        if (handle > 0) vm_push(vm, INT_VAL((int64_t)handle));
        else vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 2002: { /* channel-send!(channel, value) → bool */
        Value value_val = vm_pop(vm), channel_val = vm_pop(vm);
        vm_push(vm, BOOL_VAL(vm_channel_send_value(vm, (int)as_number(channel_val), value_val)));
        break;
    }
    case 2003: { /* channel-receive(channel, timeout-ms) → value or #f */
        Value timeout_val = vm_pop(vm), channel_val = vm_pop(vm);
        (void)timeout_val;
        vm_push(vm, vm_channel_receive_value(vm, (int)as_number(channel_val)));
        break;
    }
    case 2004: { /* channel-try-receive(channel) → value or #f */
        Value channel_val = vm_pop(vm);
        vm_push(vm, vm_channel_receive_value(vm, (int)as_number(channel_val)));
        break;
    }
    case 2005: { /* channel-close!(channel) → bool */
        Value channel_val = vm_pop(vm);
        int handle = (int)as_number(channel_val);
        if (vm_channel_valid(vm, handle)) {
            vm->channels[handle].closed = 1;
            vm_push(vm, BOOL_VAL(1));
        } else {
            vm_push(vm, BOOL_VAL(0));
        }
        break;
    }
    case 2006: { /* make-mutex() → mutex or #f */
        int handle = vm_mutex_create(vm);
        if (handle > 0) vm_push(vm, INT_VAL((int64_t)handle));
        else vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 2007: { /* mutex-lock!(mutex) → bool */
        Value mutex_val = vm_pop(vm);
        vm_push(vm, BOOL_VAL(vm_mutex_lock_handle(vm, (int)as_number(mutex_val))));
        break;
    }
    case 2008: { /* mutex-unlock!(mutex) → bool */
        Value mutex_val = vm_pop(vm);
        vm_push(vm, BOOL_VAL(vm_mutex_unlock_handle(vm, (int)as_number(mutex_val))));
        break;
    }
    case 2009: { /* with-mutex(mutex, thunk) → value or #f */
        Value thunk_val = vm_pop(vm), mutex_val = vm_pop(vm);
        int handle = (int)as_number(mutex_val);
        if (thunk_val.type == VAL_CLOSURE && vm_mutex_lock_handle(vm, handle)) {
            Value result = vm_call_closure_from_native(vm, thunk_val, NULL, 0);
            (void)vm_mutex_unlock_handle(vm, handle);
            vm_push(vm, result);
        } else {
            vm_push(vm, BOOL_VAL(0));
        }
        break;
    }
    case 2010: { /* make-condition-variable() → cv or #f */
        int handle = vm_condvar_create(vm);
        if (handle > 0) vm_push(vm, INT_VAL((int64_t)handle));
        else vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 2011: { /* condition-wait(cv, mutex) → bool */
        Value mutex_val = vm_pop(vm), cv_val = vm_pop(vm);
        int cv = (int)as_number(cv_val);
        int mutex = (int)as_number(mutex_val);
        if (vm_condvar_valid(vm, cv) && vm_mutex_valid(vm, mutex)) {
            (void)vm_mutex_unlock_handle(vm, mutex);
            (void)vm_mutex_lock_handle(vm, mutex);
            vm_push(vm, BOOL_VAL(1));
        } else {
            vm_push(vm, BOOL_VAL(0));
        }
        break;
    }
    case 2012: { /* condition-signal(cv) → bool */
        Value cv_val = vm_pop(vm);
        int cv = (int)as_number(cv_val);
        if (vm_condvar_valid(vm, cv)) {
            vm->condvars[cv].signals++;
            vm_push(vm, BOOL_VAL(1));
        } else {
            vm_push(vm, BOOL_VAL(0));
        }
        break;
    }
    case 2013: { /* condition-broadcast(cv) → bool */
        Value cv_val = vm_pop(vm);
        int cv = (int)as_number(cv_val);
        if (vm_condvar_valid(vm, cv)) {
            vm->condvars[cv].signals++;
            vm_push(vm, BOOL_VAL(1));
        } else {
            vm_push(vm, BOOL_VAL(0));
        }
        break;
    }
    case 2022: { /* make-timer(delay-ms, callback) → timer or #f */
        Value callback_val = vm_pop(vm), delay_val = vm_pop(vm);
        int handle = vm_timer_create(vm, (int64_t)as_number(delay_val), callback_val, 0);
        if (handle > 0) vm_push(vm, INT_VAL((int64_t)handle));
        else vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 2023: { /* timer-cancel!(timer) → bool */
        Value timer_val = vm_pop(vm);
        vm_push(vm, BOOL_VAL(vm_timer_cancel(vm, (int)as_number(timer_val))));
        break;
    }
    case 2024: { /* make-interval(interval-ms, callback) → interval or #f */
        Value callback_val = vm_pop(vm), interval_val = vm_pop(vm);
        int handle = vm_timer_create(vm, (int64_t)as_number(interval_val), callback_val, 1);
        if (handle > 0) vm_push(vm, INT_VAL((int64_t)handle));
        else vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 2025: { /* interval-cancel!(interval) → bool */
        Value interval_val = vm_pop(vm);
        vm_push(vm, BOOL_VAL(vm_timer_cancel(vm, (int)as_number(interval_val))));
        break;
    }
    case 2026: { /* timer-check(timer) → bool */
        Value timer_val = vm_pop(vm);
        int handle = (int)as_number(timer_val);
        if (vm_timer_valid(vm, handle) && vm->timers[handle].fired_count > 0) {
            vm->timers[handle].fired_count--;
            vm_push(vm, BOOL_VAL(1));
        } else {
            vm_push(vm, BOOL_VAL(0));
        }
        break;
    }
    case 2027: { /* db-transaction(db, thunk) → result or #f */
        Value thunk_val = vm_pop(vm), db_val = vm_pop(vm);
        VmSqliteExecFn exec_fn = vm_sqlite_exec_symbol();
        int64_t db = (int64_t)as_number(db_val);
        if (!exec_fn || thunk_val.type != VAL_CLOSURE || db < 0 ||
            exec_fn(db, "BEGIN") != 0) {
            vm_push(vm, BOOL_VAL(0));
            break;
        }
        Value result = vm_call_closure_from_native(vm, thunk_val, NULL, 0);
        if (exec_fn(db, "COMMIT") != 0) {
            (void)exec_fn(db, "ROLLBACK");
            vm_push(vm, BOOL_VAL(0));
        } else {
            vm_push(vm, result);
        }
        break;
    }
    case 2028: { /* db-busy-timeout(db, ms) → bool */
        Value ms_val = vm_pop(vm), db_val = vm_pop(vm);
        VmSqliteExecFn exec_fn = vm_sqlite_exec_symbol();
        int64_t db = (int64_t)as_number(db_val);
        int64_t ms = (int64_t)as_number(ms_val);
        if (ms < 0) ms = 0;
        if (exec_fn && db >= 0) {
            char sql[96];
            snprintf(sql, sizeof(sql), "PRAGMA busy_timeout=%lld", (long long)ms);
            vm_push(vm, BOOL_VAL(exec_fn(db, sql) == 0));
        } else {
            vm_push(vm, BOOL_VAL(0));
        }
        break;
    }
    case 2029: { /* db-last-insert-id(db) → integer or #f */
        Value db_val = vm_pop(vm);
        VmSqliteLastInsertIdFn fn = vm_sqlite_last_insert_id_symbol();
        if (fn) {
            int64_t rowid = fn((int64_t)as_number(db_val));
            if (rowid >= 0) {
                vm_push(vm, INT_VAL(rowid));
                break;
            }
        }
        vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 2030: { /* db-changes(db) → integer or #f */
        Value db_val = vm_pop(vm);
        VmSqliteChangesFn fn = vm_sqlite_changes_symbol();
        if (fn) {
            int changes = fn((int64_t)as_number(db_val));
            if (changes >= 0) {
                vm_push(vm, INT_VAL((int64_t)changes));
                break;
            }
        }
        vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 2031: { /* at-exit(thunk) → bool */
        Value thunk_val = vm_pop(vm);
        vm_push(vm, BOOL_VAL(vm_exit_handler_add(vm, thunk_val)));
        break;
    }
    case 2032: { /* dlopen(path) → handle or #f */
        Value path_val = vm_pop(vm);
        if (vm_capability_denied(vm, "ffi", "dlopen")) break;
#if !defined(_WIN32) && !defined(ESHKOL_VM_WASM)
        VmString* path = vm_value_as_string(vm, path_val);
        if (path && path->data) {
            const char* cpath = (path->byte_len == 0) ? NULL : path->data;
            void* handle = dlopen(cpath, RTLD_LAZY | RTLD_LOCAL);
            int slot = vm_dlopen_store(vm, handle);
            if (slot > 0) {
                vm_push(vm, INT_VAL((int64_t)slot));
                break;
            }
        }
#else
        (void)path_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 2033: { /* dlsym(handle, name) → pointer-integer or #f */
        Value name_val = vm_pop(vm), handle_val = vm_pop(vm);
        if (vm_capability_denied(vm, "ffi", "dlsym")) break;
#if !defined(_WIN32) && !defined(ESHKOL_VM_WASM)
        int handle = (int)as_number(handle_val);
        VmString* name = vm_value_as_string(vm, name_val);
        if (vm_dlopen_valid(vm, handle) && name && name->data && name->byte_len > 0) {
            void* ptr = dlsym(vm->dynamic_libraries[handle].handle, name->data);
            if (ptr) {
                vm_push(vm, INT_VAL((int64_t)(intptr_t)ptr));
                break;
            }
        }
#else
        (void)name_val; (void)handle_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 2034: { /* dlclose(handle) → bool */
        Value handle_val = vm_pop(vm);
#if !defined(_WIN32) && !defined(ESHKOL_VM_WASM)
        int handle = (int)as_number(handle_val);
        if (vm_dlopen_valid(vm, handle) &&
            dlclose(vm->dynamic_libraries[handle].handle) == 0) {
            vm->dynamic_libraries[handle].active = 0;
            vm->dynamic_libraries[handle].handle = NULL;
            vm_push(vm, BOOL_VAL(1));
            break;
        }
#else
        (void)handle_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 2035: { /* _format-list(fmt, args) → string or #f */
        Value args_val = vm_pop(vm), fmt_val = vm_pop(vm);
        vm_push(vm, vm_format_list_value(vm, vm_value_as_string(vm, fmt_val), args_val));
        break;
    }
    case 2036: { /* yoga-node-create() → node or #f */
        VmYogaCreateFn fn = (VmYogaCreateFn)(uintptr_t)
            vm_runtime_symbol("eshkol_yoga_node_create");
        int64_t handle = fn ? fn() : -1;
        if (handle > 0 && handle < (int64_t)(sizeof(vm->yoga_nodes) / sizeof(vm->yoga_nodes[0]))) {
            memset(&vm->yoga_nodes[handle], 0, sizeof(vm->yoga_nodes[handle]));
            vm->yoga_nodes[handle].active = 1;
            vm_push(vm, INT_VAL(handle));
        } else {
            vm_push(vm, BOOL_VAL(0));
        }
        break;
    }
    case 2037: { /* yoga-node-set!(node, prop, value) → bool */
        Value value_val = vm_pop(vm), prop_val = vm_pop(vm), node_val = vm_pop(vm);
        int handle = (int)as_number(node_val);
        VmString* prop = vm_value_as_string(vm, prop_val);
        VmYogaSetFloatFn set_float = (VmYogaSetFloatFn)(uintptr_t)
            vm_runtime_symbol("eshkol_yoga_node_set_float");
        VmYogaSetIntFn set_int = (VmYogaSetIntFn)(uintptr_t)
            vm_runtime_symbol("eshkol_yoga_node_set_int");
        int ok = vm_yoga_valid(vm, handle) && prop && prop->data && set_float && set_int;
        int float_prop = -1;
        int all_start = -1;
        if (ok && vm_yoga_string_eq(prop, "width")) float_prop = 0;
        else if (ok && vm_yoga_string_eq(prop, "height")) float_prop = 1;
        else if (ok && vm_yoga_string_eq(prop, "min-width")) float_prop = 2;
        else if (ok && vm_yoga_string_eq(prop, "min-height")) float_prop = 3;
        else if (ok && vm_yoga_string_eq(prop, "max-width")) float_prop = 4;
        else if (ok && vm_yoga_string_eq(prop, "max-height")) float_prop = 5;
        else if (ok && vm_yoga_string_eq(prop, "flex-grow")) float_prop = 6;
        else if (ok && vm_yoga_string_eq(prop, "flex-shrink")) float_prop = 7;
        else if (ok && vm_yoga_string_eq(prop, "flex-basis")) float_prop = 8;
        else if (ok && vm_yoga_string_eq(prop, "gap")) float_prop = 9;
        else if (ok && vm_yoga_string_eq(prop, "padding")) all_start = 10;
        else if (ok && vm_yoga_string_eq(prop, "padding-left")) float_prop = 10;
        else if (ok && vm_yoga_string_eq(prop, "padding-right")) float_prop = 11;
        else if (ok && vm_yoga_string_eq(prop, "padding-top")) float_prop = 12;
        else if (ok && vm_yoga_string_eq(prop, "padding-bottom")) float_prop = 13;
        else if (ok && vm_yoga_string_eq(prop, "margin")) all_start = 14;
        else if (ok && vm_yoga_string_eq(prop, "margin-left")) float_prop = 14;
        else if (ok && vm_yoga_string_eq(prop, "margin-right")) float_prop = 15;
        else if (ok && vm_yoga_string_eq(prop, "margin-top")) float_prop = 16;
        else if (ok && vm_yoga_string_eq(prop, "margin-bottom")) float_prop = 17;
        else if (ok && vm_yoga_string_eq(prop, "border")) all_start = 18;
        else if (ok && vm_yoga_string_eq(prop, "border-left")) float_prop = 18;
        else if (ok && vm_yoga_string_eq(prop, "border-right")) float_prop = 19;
        else if (ok && vm_yoga_string_eq(prop, "border-top")) float_prop = 20;
        else if (ok && vm_yoga_string_eq(prop, "border-bottom")) float_prop = 21;
        if (float_prop >= 0 || all_start >= 0) {
            double number = as_number(value_val);
            ok = isfinite(number);
            if (ok && all_start >= 0) {
                for (int i = 0; i < 4; ++i) set_float(handle, all_start + i, number);
            } else if (ok) {
                set_float(handle, float_prop, number);
            }
            vm_push(vm, BOOL_VAL(ok));
            break;
        }
        static const char* const flex_direction[] = {"column", "column-reverse", "row", "row-reverse"};
        static const char* const justify[] = {"flex-start", "center", "flex-end", "space-between", "space-around", "space-evenly"};
        static const char* const align[] = {"auto", "flex-start", "center", "flex-end", "stretch", "baseline", "space-between", "space-around", "space-evenly"};
        static const char* const position[] = {"static", "relative", "absolute"};
        static const char* const overflow[] = {"visible", "hidden", "scroll"};
        static const char* const display[] = {"flex", "none", "contents"};
        VmString* enum_string = vm_value_as_string(vm, value_val);
        int int_prop = -1;
        int enum_value = -1;
        if (ok && vm_yoga_string_eq(prop, "flex-direction")) {
            int_prop = 0; ok = vm_yoga_enum_value(enum_string, flex_direction, 4, &enum_value);
        } else if (ok && vm_yoga_string_eq(prop, "justify-content")) {
            int_prop = 1; ok = vm_yoga_enum_value(enum_string, justify, 6, &enum_value);
        } else if (ok && vm_yoga_string_eq(prop, "align-items")) {
            int_prop = 2; ok = vm_yoga_enum_value(enum_string, align, 9, &enum_value);
        } else if (ok && vm_yoga_string_eq(prop, "align-self")) {
            int_prop = 3; ok = vm_yoga_enum_value(enum_string, align, 9, &enum_value);
        } else if (ok && vm_yoga_string_eq(prop, "align-content")) {
            int_prop = 4; ok = vm_yoga_enum_value(enum_string, align, 9, &enum_value);
        } else if (ok && vm_yoga_string_eq(prop, "position-type")) {
            int_prop = 5; ok = vm_yoga_enum_value(enum_string, position, 3, &enum_value);
        } else if (ok && vm_yoga_string_eq(prop, "overflow")) {
            int_prop = 6; ok = vm_yoga_enum_value(enum_string, overflow, 3, &enum_value);
        } else if (ok && vm_yoga_string_eq(prop, "display")) {
            int_prop = 7; ok = vm_yoga_enum_value(enum_string, display, 3, &enum_value);
        } else {
            ok = 0;
        }
        if (ok) set_int(handle, int_prop, enum_value);
        vm_push(vm, BOOL_VAL(ok));
        break;
    }
    case 2038: { /* yoga-node-add-child!(parent, child) → bool */
        Value child_val = vm_pop(vm), parent_val = vm_pop(vm);
        int parent = (int)as_number(parent_val);
        int child = (int)as_number(child_val);
        VmYogaAddChildFn fn = (VmYogaAddChildFn)(uintptr_t)
            vm_runtime_symbol("eshkol_yoga_node_add_child");
        int ok = fn && vm_yoga_valid(vm, parent) && vm_yoga_valid(vm, child) &&
                 parent != child && vm->yoga_nodes[child].parent == 0 &&
                 vm->yoga_nodes[parent].child_count < 511;
        if (ok) {
            for (int ancestor = parent; ancestor != 0;
                 ancestor = vm->yoga_nodes[ancestor].parent) {
                if (ancestor == child) { ok = 0; break; }
            }
        }
        if (ok) {
            int index = vm->yoga_nodes[parent].child_count;
            fn(parent, child, index);
            vm->yoga_nodes[parent].child_count++;
            vm->yoga_nodes[child].parent = parent;
        }
        vm_push(vm, BOOL_VAL(ok));
        break;
    }
    case 2039: { /* yoga-node-calculate!(root, width, height) → bool */
        Value height_val = vm_pop(vm), width_val = vm_pop(vm), root_val = vm_pop(vm);
        int root = (int)as_number(root_val);
        VmYogaCalculateFn fn = (VmYogaCalculateFn)(uintptr_t)
            vm_runtime_symbol("eshkol_yoga_node_calculate");
        double width = as_number(width_val);
        double height = as_number(height_val);
        int ok = fn && vm_yoga_valid(vm, root) && isfinite(width) && isfinite(height) &&
                 width >= 0.0 && height >= 0.0;
        if (ok) fn(root, width, height);
        vm_push(vm, BOOL_VAL(ok));
        break;
    }
    case 2040: { /* yoga-node-get-computed(node, prop) → number or #f */
        Value prop_val = vm_pop(vm), node_val = vm_pop(vm);
        int handle = (int)as_number(node_val);
        VmString* prop = vm_value_as_string(vm, prop_val);
        VmYogaGetComputedFn fn = (VmYogaGetComputedFn)(uintptr_t)
            vm_runtime_symbol("eshkol_yoga_node_get_computed");
        int computed_prop = -1;
        if (vm_yoga_string_eq(prop, "left")) computed_prop = 0;
        else if (vm_yoga_string_eq(prop, "top")) computed_prop = 1;
        else if (vm_yoga_string_eq(prop, "width")) computed_prop = 2;
        else if (vm_yoga_string_eq(prop, "height")) computed_prop = 3;
        else if (vm_yoga_string_eq(prop, "padding-left")) computed_prop = 4;
        else if (vm_yoga_string_eq(prop, "padding-top")) computed_prop = 5;
        else if (vm_yoga_string_eq(prop, "padding-right")) computed_prop = 6;
        else if (vm_yoga_string_eq(prop, "padding-bottom")) computed_prop = 7;
        else if (vm_yoga_string_eq(prop, "margin-left")) computed_prop = 8;
        else if (vm_yoga_string_eq(prop, "margin-top")) computed_prop = 9;
        else if (vm_yoga_string_eq(prop, "margin-right")) computed_prop = 10;
        else if (vm_yoga_string_eq(prop, "margin-bottom")) computed_prop = 11;
        else if (vm_yoga_string_eq(prop, "border-left")) computed_prop = 12;
        else if (vm_yoga_string_eq(prop, "border-top")) computed_prop = 13;
        else if (vm_yoga_string_eq(prop, "border-right")) computed_prop = 14;
        else if (vm_yoga_string_eq(prop, "border-bottom")) computed_prop = 15;
        if (fn && vm_yoga_valid(vm, handle) && computed_prop >= 0)
            vm_push(vm, FLOAT_VAL(fn(handle, computed_prop)));
        else
            vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 2041: { /* yoga-node-free!(node) → bool */
        Value node_val = vm_pop(vm);
        int handle = (int)as_number(node_val);
        VmYogaFreeFn fn = (VmYogaFreeFn)(uintptr_t)
            vm_runtime_symbol("eshkol_yoga_node_free");
        if (fn && vm_yoga_valid(vm, handle)) {
            int parent = vm->yoga_nodes[handle].parent;
            if (vm_yoga_valid(vm, parent) && vm->yoga_nodes[parent].child_count > 0)
                vm->yoga_nodes[parent].child_count--;
            vm_yoga_clear_subtree(vm, handle);
            fn(handle);
            vm_push(vm, BOOL_VAL(1));
            break;
        }
        vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 2042: { /* http-server-create(port) → server or #f */
        Value port_val = vm_pop(vm);
        if (vm_capability_denied(vm, "network", "http-server-create")) break;
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
        int requested_port = (int)as_number(port_val);
        int fd = socket(AF_INET, SOCK_STREAM, 0);
        if (fd >= 0) {
            int opt = 1;
            (void)setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &opt, (socklen_t)sizeof(opt));
            struct sockaddr_in addr;
            memset(&addr, 0, sizeof(addr));
            addr.sin_family = AF_INET;
            addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
            addr.sin_port = htons((uint16_t)requested_port);
            if (bind(fd, (struct sockaddr*)&addr, sizeof(addr)) == 0 &&
                listen(fd, 8) == 0) {
                socklen_t addr_len = (socklen_t)sizeof(addr);
                if (getsockname(fd, (struct sockaddr*)&addr, &addr_len) == 0) {
                    int handle = vm_http_server_store(vm, fd, (int)ntohs(addr.sin_port));
                    if (handle > 0) {
                        vm_push(vm, INT_VAL((int64_t)handle));
                        break;
                    }
                }
            }
            close(fd);
        }
#else
        (void)port_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 2043: { /* http-server-port(server) → integer or #f */
        Value server_val = vm_pop(vm);
        int handle = (int)as_number(server_val);
        if (vm_http_server_valid(vm, handle)) {
            vm_push(vm, INT_VAL((int64_t)vm->http_servers[handle].port));
            break;
        }
        vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 2044: { /* http-server-accept(server, buffer-size, timeout-ms) → request string or #f */
        Value timeout_val = vm_pop(vm), buffer_val = vm_pop(vm), server_val = vm_pop(vm);
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
        int handle = (int)as_number(server_val);
        int buffer_size = (int)as_number(buffer_val);
        int timeout_ms = (int)as_number(timeout_val);
        if (buffer_size < 128) buffer_size = 128;
        if (buffer_size > 65536) buffer_size = 65536;
        if (timeout_ms < 0) timeout_ms = 0;
        if (vm_http_server_valid(vm, handle)) {
            struct pollfd pfd;
            pfd.fd = vm->http_servers[handle].listen_fd;
            pfd.events = POLLIN;
            pfd.revents = 0;
            if (poll(&pfd, 1, timeout_ms) > 0 && (pfd.revents & POLLIN)) {
                int client_fd = accept(vm->http_servers[handle].listen_fd, NULL, NULL);
                if (client_fd >= 0) {
                    if (vm->http_servers[handle].client_fd >= 0)
                        close(vm->http_servers[handle].client_fd);
                    vm->http_servers[handle].client_fd = client_fd;
                    char* buf = (char*)malloc((size_t)buffer_size + 1);
                    if (buf) {
                        int total = 0;
                        while (total < buffer_size) {
                            ssize_t n = recv(client_fd, buf + total, (size_t)(buffer_size - total), 0);
                            if (n <= 0) break;
                            total += (int)n;
                            buf[total] = '\0';
                            if (strstr(buf, "\r\n\r\n") || strstr(buf, "\n\n")) break;
                        }
                        Value request = total > 0 ? vm_string_value(vm, buf, total) : BOOL_VAL(0);
                        free(buf);
                        vm_push(vm, request);
                        break;
                    }
                }
            }
        }
#else
        (void)timeout_val; (void)buffer_val; (void)server_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 2045: { /* http-server-respond(server, status, content-type, body) → bool */
        Value body_val = vm_pop(vm), type_val = vm_pop(vm), status_val = vm_pop(vm), server_val = vm_pop(vm);
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
        int handle = (int)as_number(server_val);
        int status = (int)as_number(status_val);
        VmString* content_type = vm_value_as_string(vm, type_val);
        VmString* body = vm_value_as_string(vm, body_val);
        if (vm_http_server_valid(vm, handle) && vm->http_servers[handle].client_fd >= 0 &&
            body && body->data) {
            if (status <= 0) status = 200;
            const char* reason = status == 404 ? "Not Found" :
                                 status == 500 ? "Internal Server Error" :
                                 status == 400 ? "Bad Request" : "OK";
            const char* ctype = (content_type && content_type->data && content_type->byte_len > 0)
                ? content_type->data : "text/plain";
            char header[512];
            int hlen = snprintf(header, sizeof(header),
                                "HTTP/1.1 %d %s\r\n"
                                "Content-Type: %s\r\n"
                                "Content-Length: %lld\r\n"
                                "Connection: close\r\n\r\n",
                                status, reason, ctype, (long long)body->byte_len);
            if (hlen > 0 && hlen < (int)sizeof(header) &&
                send(vm->http_servers[handle].client_fd, header, (size_t)hlen, 0) == hlen &&
                send(vm->http_servers[handle].client_fd, body->data, (size_t)body->byte_len, 0) == body->byte_len) {
                close(vm->http_servers[handle].client_fd);
                vm->http_servers[handle].client_fd = -1;
                vm_push(vm, BOOL_VAL(1));
                break;
            }
        }
#else
        (void)body_val; (void)type_val; (void)status_val; (void)server_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 2046: { /* http-server-close(server) → bool */
        Value server_val = vm_pop(vm);
        int handle = (int)as_number(server_val);
        if (vm_http_server_valid(vm, handle)) {
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
            if (vm->http_servers[handle].client_fd >= 0) close(vm->http_servers[handle].client_fd);
            if (vm->http_servers[handle].listen_fd >= 0) close(vm->http_servers[handle].listen_fd);
#endif
            memset(&vm->http_servers[handle], 0, sizeof(vm->http_servers[handle]));
            vm_push(vm, BOOL_VAL(1));
            break;
        }
        vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 2047: { /* http-request(method, url, headers, body, timeout-ms) → (status headers body) or #f */
        Value timeout_val = vm_pop(vm), body_val = vm_pop(vm), headers_val = vm_pop(vm);
        Value url_val = vm_pop(vm), method_val = vm_pop(vm);
        if (vm_capability_denied(vm, "network", "http-request")) break;
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
        VmString* method = vm_value_as_string(vm, method_val);
        VmString* url = vm_value_as_string(vm, url_val);
        VmString* headers = vm_value_as_string(vm, headers_val);
        VmString* body = vm_value_as_string(vm, body_val);
        char host[256];
        char path[2048];
        int port = 80;
        int timeout_ms = (int)as_number(timeout_val);
        if (timeout_ms <= 0) timeout_ms = 30000;
        /* The request line and the header block are decided against the
         * protocol grammar before a socket exists; the refusal is an ordinary
         * VM error naming the field that does not fit. */
        char method_text[64];
        if (!method || !method->data || method->byte_len <= 0 ||
            (size_t)method->byte_len >= sizeof(method_text)) {
            vm_raise_error_msg(vm, "http-request: method does not fit the protocol grammar");
            break;
        }
        memcpy(method_text, method->data, (size_t)method->byte_len);
        method_text[method->byte_len] = '\0';
        const char* header_block = (headers && headers->data) ? headers->data : "";
        const char* offending =
            eshkol_http_request_offending_field(method_text, NULL, header_block);
        if (offending) {
            char message[128];
            snprintf(message, sizeof(message),
                     "http-request: %s does not fit the protocol grammar", offending);
            vm_raise_error_msg(vm, message);
            break;
        }
        char rendered_headers[4096];
        if (!eshkol_http_render_header_block(header_block, rendered_headers,
                                             sizeof(rendered_headers), NULL)) {
            vm_raise_error_msg(vm, "http-request: header does not fit the protocol grammar");
            break;
        }
        if (vm_http_parse_url(url, host, sizeof(host), &port, path, sizeof(path))) {
            if (!eshkol_http_valid_request_target(path)) {
                vm_raise_error_msg(vm,
                    "http-request: request-target does not fit the protocol grammar");
                break;
            }
            if (!eshkol_http_valid_authority(host)) {
                vm_raise_error_msg(vm,
                    "http-request: Host header does not fit the protocol grammar");
                break;
            }
            int fd = vm_http_connect(host, port, timeout_ms);
            if (fd >= 0) {
                const char* body_data = (body && body->data) ? body->data : "";
                int64_t body_len = (body && body->data) ? body->byte_len : 0;
                char header[8192];
                int hlen = snprintf(header, sizeof(header),
                                    "%s %s HTTP/1.1\r\n"
                                    "Host: %s\r\n"
                                    "Connection: close\r\n"
                                    "%s"
                                    "Content-Length: %lld\r\n\r\n",
                                    method_text,
                                    path, host,
                                    rendered_headers,
                                    (long long)body_len);
                int ok = hlen > 0 && hlen < (int)sizeof(header);
                if (ok) {
                    ssize_t sent = send(fd, header, (size_t)hlen, 0);
                    ok = sent == hlen;
                }
                if (ok && body_len > 0) {
                    ssize_t sent = send(fd, body_data, (size_t)body_len, 0);
                    ok = sent == body_len;
                }
                if (ok) {
                    size_t cap = 65536;
                    size_t total = 0;
                    int oversized = 0;
                    char* response = (char*)malloc(cap + 1);
                    if (response) {
                        for (;;) {
                            if (total == cap) {
                                if (cap >= ESHKOL_HTTP_RAW_MAX_RESPONSE_BYTES) {
                                    char probe = 0;
                                    ssize_t extra = recv(fd, &probe, 1, 0);
                                    if (extra > 0) oversized = 1;
                                    break;
                                }
                                size_t next_cap = cap * 2;
                                if (next_cap > ESHKOL_HTTP_RAW_MAX_RESPONSE_BYTES)
                                    next_cap = ESHKOL_HTTP_RAW_MAX_RESPONSE_BYTES;
                                char* grown = (char*)realloc(response, next_cap + 1);
                                if (!grown) {
                                    free(response);
                                    response = NULL;
                                    break;
                                }
                                response = grown;
                                cap = next_cap;
                            }
                            ssize_t n = recv(fd, response + total, cap - total, 0);
                            if (n <= 0) break;
                            total += (size_t)n;
                        }
                        close(fd);
                        if (!response) {
                            vm_push(vm, BOOL_VAL(0));
                            break;
                        }
                        if (oversized) {
                            free(response);
                            vm_raise_error_msg(vm,
                                "http-request: oversized HTTP response does not fit the protocol grammar");
                            break;
                        }
                        response[total] = '\0';
                        eshkol_http_parsed_response_t parsed;
                        const char* resp_offending = NULL;
                        if (!eshkol_http_parse_response(response, total, &parsed, &resp_offending)) {
                            char message[160];
                            snprintf(message, sizeof(message),
                                     "http-request: %s does not fit the protocol grammar",
                                     resp_offending ? resp_offending : "response");
                            free(response);
                            vm_raise_error_msg(vm, message);
                            break;
                        }
                        const char* body_ptr = response + parsed.body_offset;
                        size_t body_len = parsed.body_length;
                        char* decoded = NULL;
                        if (parsed.is_chunked) {
                            decoded = (char*)malloc(parsed.body_length + 1);
                            if (!decoded) {
                                free(response);
                                vm_push(vm, BOOL_VAL(0));
                                break;
                            }
                            size_t decoded_len = 0;
                            if (!eshkol_http_decode_chunked(body_ptr, parsed.body_length,
                                                            decoded, parsed.body_length,
                                                            &decoded_len)) {
                                free(decoded);
                                free(response);
                                vm_raise_error_msg(vm,
                                    "http-request: chunked response body does not fit the protocol grammar");
                                break;
                            }
                            decoded[decoded_len] = '\0';
                            body_ptr = decoded;
                            body_len = decoded_len;
                        }
                        Value result = vm_http_response_value(vm, parsed.status,
                                                              response, (int)parsed.header_length,
                                                              body_ptr, (int)body_len);
                        free(decoded);
                        free(response);
                        vm_push(vm, result);
                        break;
                    }
                }
                close(fd);
            }
        }
#else
        (void)timeout_val; (void)body_val; (void)headers_val; (void)url_val; (void)method_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 2048: { /* websocket-connect(url, headers) → ws or #f */
        Value headers_val = vm_pop(vm), url_val = vm_pop(vm);
        if (vm_capability_denied(vm, "network", "websocket-connect")) break;
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
        VmString* url = vm_value_as_string(vm, url_val);
        VmString* headers = vm_value_as_string(vm, headers_val);
        char host[256];
        char path[2048];
        int port = 80;
        const char* ws_header_block = (headers && headers->data) ? headers->data : "";
        const char* ws_offending =
            eshkol_http_request_offending_field_ex("GET", NULL,
                                                   ws_header_block, 1);
        if (ws_offending) {
            char message[128];
            snprintf(message, sizeof(message),
                     "websocket-connect: %s does not fit the protocol grammar",
                     ws_offending);
            vm_raise_error_msg(vm, message);
            break;
        }
        char ws_rendered_headers[2048];
        if (!eshkol_http_render_header_block(ws_header_block, ws_rendered_headers,
                                             sizeof(ws_rendered_headers), NULL)) {
            vm_raise_error_msg(vm,
                "websocket-connect: header does not fit the protocol grammar");
            break;
        }
        if (vm_ws_parse_url(url, host, sizeof(host), &port, path, sizeof(path))) {
            if (!eshkol_http_valid_request_target(path)) {
                vm_raise_error_msg(vm,
                    "websocket-connect: request-target does not fit the protocol grammar");
                break;
            }
            if (!eshkol_http_valid_authority(host)) {
                vm_raise_error_msg(vm,
                    "websocket-connect: Host header does not fit the protocol grammar");
                break;
            }
            /* One key per handshake, from the operating system's
             * cryptographic source; the server's answer is checked against
             * it, so without a key there is no handshake to make. */
            char ws_key[ESHKOL_WS_KEY_CAPACITY];
            if (!eshkol_ws_generate_key(ws_key, sizeof(ws_key))) {
                vm_raise_error_msg(vm,
                    "websocket-connect: the cryptographic source for Sec-WebSocket-Key is unavailable");
                break;
            }
            int fd = vm_http_connect(host, port, 5000);
            if (fd >= 0) {
                char request[4096];
                int n = snprintf(request, sizeof(request),
                                 "GET %s HTTP/1.1\r\n"
                                 "Host: %s\r\n"
                                 "Upgrade: websocket\r\n"
                                 "Connection: Upgrade\r\n"
                                 "Sec-WebSocket-Version: 13\r\n"
                                 "Sec-WebSocket-Key: %s\r\n"
                                 "%s"
                                 "\r\n",
                                 path, host, ws_key, ws_rendered_headers);
                if (n > 0 && n < (int)sizeof(request) &&
                    vm_ws_send_all(fd, request, (size_t)n)) {
                    char response[4096];
                    ssize_t r = recv(fd, response, sizeof(response) - 1, 0);
                    if (r > 0) {
                        response[r] = '\0';
                        /* RFC 6455 section 4.1: 101, the Upgrade and
                         * Connection fields, and a Sec-WebSocket-Accept
                         * equal to the value derived from this key. */
                        if (eshkol_ws_handshake_refusal(response, (size_t)r,
                                                        ws_key) == NULL) {
                            int handle = vm_ws_store(vm, fd);
                            if (handle > 0) {
                                vm_push(vm, INT_VAL((int64_t)handle));
                                break;
                            }
                        }
                    }
                }
                close(fd);
            }
        }
#else
        (void)headers_val; (void)url_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 2049: { /* websocket-send(ws, data) → bool */
        Value data_val = vm_pop(vm), ws_val = vm_pop(vm);
        int handle = (int)as_number(ws_val);
        VmString* data = vm_value_as_string(vm, data_val);
        if (vm_ws_valid(vm, handle) && data && data->data) {
            vm_push(vm, BOOL_VAL(vm_ws_send_frame(vm->websocket_clients[handle].fd, 1,
                                                  data->data, (size_t)data->byte_len)));
            break;
        }
        vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 2050: { /* websocket-send-binary(ws, data) → bool */
        Value data_val = vm_pop(vm), ws_val = vm_pop(vm);
        int handle = (int)as_number(ws_val);
        const void* data = NULL;
        size_t len = 0;
        VmString* s = vm_value_as_string(vm, data_val);
        if (s && s->data) {
            data = s->data;
            len = (size_t)s->byte_len;
        } else {
            VmBytevector* bv = vm_value_as_bytevector(vm, data_val);
            if (bv && bv->data) {
                data = bv->data;
                len = (size_t)bv->len;
            }
        }
        if (vm_ws_valid(vm, handle) && data) {
            vm_push(vm, BOOL_VAL(vm_ws_send_frame(vm->websocket_clients[handle].fd, 2, data, len)));
            break;
        }
        vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 2051: { /* websocket-receive(ws, timeout-ms) → (type . data) or #f */
        Value timeout_val = vm_pop(vm), ws_val = vm_pop(vm);
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
        int handle = (int)as_number(ws_val);
        int timeout_ms = (int)as_number(timeout_val);
        if (timeout_ms < 0) timeout_ms = 0;
        if (vm_ws_valid(vm, handle)) {
            int fd = vm->websocket_clients[handle].fd;
            struct pollfd pfd;
            pfd.fd = fd;
            pfd.events = POLLIN;
            pfd.revents = 0;
            if (poll(&pfd, 1, timeout_ms) > 0 && (pfd.revents & POLLIN)) {
                unsigned char hdr[2];
                if (recv(fd, hdr, 2, MSG_WAITALL) != 2) {
                    vm_ws_fail_connection(vm, handle, 0);
                    vm_push(vm, BOOL_VAL(0));
                    break;
                }
                {
                    int fin = (hdr[0] & 0x80) != 0;
                    int opcode = hdr[0] & 0x0f;
                    uint64_t len = hdr[1] & 0x7f;
                    int short_read = 0;
                    if (len == 126) {
                        unsigned char ext[2];
                        if (recv(fd, ext, 2, MSG_WAITALL) != 2) short_read = 1;
                        else len = ((uint64_t)ext[0] << 8) | ext[1];
                    } else if (len == 127) {
                        unsigned char ext[8];
                        if (recv(fd, ext, 8, MSG_WAITALL) != 8) short_read = 1;
                        else {
                            len = 0;
                            for (int i = 0; i < 8; i++) len = (len << 8) | ext[i];
                        }
                    }
                    if (short_read) {
                        vm_ws_fail_connection(vm, handle, 0);
                        vm_push(vm, BOOL_VAL(0));
                        break;
                    }
                    /* Judged before a byte of payload is read; a refusal fails
                     * the connection rather than leaving the stream mid-frame
                     * with the next frame header under the peer's control. */
                    {
                        const int in_fragment =
                            vm->websocket_clients[handle].fragment_opcode != 0;
                        const eshkol_ws_frame_verdict verdict =
                            eshkol_ws_examine_frame(hdr[0], hdr[1], len,
                                                    in_fragment);
                        if (verdict != ESHKOL_WS_FRAME_OK) {
                            vm_ws_fail_connection(
                                vm, handle, eshkol_ws_frame_close_code(verdict));
                            vm_push(vm, BOOL_VAL(0));
                            break;
                        }
                    }
                    {
                        char* payload = (char*)malloc((size_t)len + 1);
                        if (!payload) {
                            vm_ws_fail_connection(vm, handle, 1011);
                            vm_push(vm, BOOL_VAL(0));
                            break;
                        }
                        if (len > 0 &&
                            recv(fd, payload, (size_t)len, MSG_WAITALL) !=
                                (ssize_t)len) {
                            free(payload);
                            vm_ws_fail_connection(vm, handle, 0);
                            vm_push(vm, BOOL_VAL(0));
                            break;
                        }
                        payload[len] = '\0';
                        if (opcode & 0x08) {
                            const char* control_type =
                                opcode == 9 ? "ping" :
                                opcode == 10 ? "pong" :
                                opcode == 8 ? "close" : "unknown";
                            if (opcode == 9)
                                (void)vm_ws_send_frame(fd, 10, payload,
                                                       (size_t)len);
                            if (opcode == 8)
                                vm->websocket_clients[handle].closed = 1;
                            {
                                Value control = vm_cons_value(vm,
                                    vm_string_value(vm, control_type, -1),
                                    vm_string_value(vm, payload, (int64_t)len));
                                free(payload);
                                vm_push(vm, control);
                            }
                            break;
                        }
                        {
                            int message_opcode =
                                opcode == 0
                                    ? vm->websocket_clients[handle].fragment_opcode
                                    : opcode;
                            size_t total =
                                vm->websocket_clients[handle].fragment_length +
                                (size_t)len;
                            char* gathered;
                            if (total > eshkol_ws_max_frame_bytes()) {
                                free(payload);
                                vm_ws_fail_connection(vm, handle, 1009);
                                vm_push(vm, BOOL_VAL(0));
                                break;
                            }
                            gathered = (char*)realloc(
                                vm->websocket_clients[handle].fragment_data,
                                total + 1);
                            if (!gathered) {
                                free(payload);
                                vm_ws_fail_connection(vm, handle, 1011);
                                vm_push(vm, BOOL_VAL(0));
                                break;
                            }
                            if (len > 0)
                                memcpy(gathered +
                                           vm->websocket_clients[handle]
                                               .fragment_length,
                                       payload, (size_t)len);
                            gathered[total] = '\0';
                            free(payload);
                            vm->websocket_clients[handle].fragment_data = gathered;
                            vm->websocket_clients[handle].fragment_length = total;
                            if (!fin) {
                                vm->websocket_clients[handle].fragment_opcode =
                                    message_opcode;
                                vm_push(vm, BOOL_VAL(0));
                                break;
                            }
                            vm->websocket_clients[handle].fragment_opcode = 0;
                            vm->websocket_clients[handle].fragment_data = NULL;
                            vm->websocket_clients[handle].fragment_length = 0;
                            if (message_opcode == 1 &&
                                !eshkol_ws_valid_utf8(gathered, total)) {
                                free(gathered);
                                vm_ws_fail_connection(vm, handle, 1007);
                                vm_push(vm, BOOL_VAL(0));
                                break;
                            }
                            {
                                Value result = vm_cons_value(vm,
                                    vm_string_value(vm,
                                        message_opcode == 1 ? "text" : "binary",
                                        -1),
                                    vm_string_value(vm, gathered,
                                                    (int64_t)total));
                                free(gathered);
                                vm_push(vm, result);
                            }
                            break;
                        }
                    }
                }
            }
        }
#else
        (void)timeout_val; (void)ws_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 2052: { /* websocket-close(ws) → bool */
        Value ws_val = vm_pop(vm);
        int handle = (int)as_number(ws_val);
        if (vm_ws_valid(vm, handle)) {
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
            (void)vm_ws_send_frame(vm->websocket_clients[handle].fd, 8, "", 0);
            close(vm->websocket_clients[handle].fd);
            if (vm->websocket_clients[handle].fragment_data)
                free(vm->websocket_clients[handle].fragment_data);
#endif
            memset(&vm->websocket_clients[handle], 0, sizeof(vm->websocket_clients[handle]));
            vm_push(vm, BOOL_VAL(1));
            break;
        }
        vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 2053: { /* ts-parser-new(language) → parser or #f */
        Value language_val = vm_pop(vm);
        VmString* language = vm_value_as_string(vm, language_val);
        VmTsParserNewFn new_fn = (VmTsParserNewFn)(uintptr_t)
            vm_ts_symbol("eshkol_ts_parser_new");
        char* language_copy = vm_ts_string_copy(language);
        if (new_fn && language_copy) {
            int64_t handle = new_fn(language_copy);
            free(language_copy);
            if (handle > 0 &&
                handle < (int64_t)(sizeof(vm->ts_parsers) / sizeof(vm->ts_parsers[0]))) {
                vm->ts_parsers[handle].active = 1;
                vm_push(vm, INT_VAL(handle));
                break;
            }
            if (handle > 0) {
                VmTsParserFreeFn free_fn = (VmTsParserFreeFn)(uintptr_t)
                    vm_ts_symbol("eshkol_ts_parser_free");
                if (free_fn) free_fn(handle);
            }
        } else {
            free(language_copy);
        }
        vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 2054: { /* ts-parser-free(parser) → bool */
        Value parser_val = vm_pop(vm);
        int handle = (int)as_number(parser_val);
        if (handle > 0 && handle < (int)(sizeof(vm->ts_parsers) / sizeof(vm->ts_parsers[0])) &&
            vm->ts_parsers[handle].active) {
            VmTsParserFreeFn free_fn = (VmTsParserFreeFn)(uintptr_t)
                vm_ts_symbol("eshkol_ts_parser_free");
            if (!free_fn) { vm_push(vm, BOOL_VAL(0)); break; }
            free_fn(handle);
            memset(&vm->ts_parsers[handle], 0, sizeof(vm->ts_parsers[handle]));
            vm_push(vm, BOOL_VAL(1));
            break;
        }
        vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 2055: { /* ts-parse(parser, source) → tree or #f */
        Value source_val = vm_pop(vm), parser_val = vm_pop(vm);
        int parser = (int)as_number(parser_val);
        VmString* source = vm_value_as_string(vm, source_val);
        if (parser > 0 && parser < (int)(sizeof(vm->ts_parsers) / sizeof(vm->ts_parsers[0])) &&
            vm->ts_parsers[parser].active && source && source->data) {
            VmTsParseFn parse_fn = (VmTsParseFn)(uintptr_t)
                vm_ts_symbol("eshkol_ts_parse");
            if (parse_fn && source->byte_len <= INT32_MAX) {
                int64_t tree = parse_fn(parser, source->data, (int32_t)source->byte_len);
                if (tree > 0 &&
                    tree < (int64_t)(sizeof(vm->ts_trees) / sizeof(vm->ts_trees[0]))) {
                    vm->ts_trees[tree].active = 1;
                    vm_push(vm, INT_VAL(tree));
                    break;
                }
                if (tree > 0) {
                    VmTsTreeFreeFn free_fn = (VmTsTreeFreeFn)(uintptr_t)
                        vm_ts_symbol("eshkol_ts_tree_free");
                    if (free_fn) free_fn(tree);
                }
            }
        }
        vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 2056: { /* ts-tree-free(tree) → bool */
        Value tree_val = vm_pop(vm);
        int handle = (int)as_number(tree_val);
        if (handle > 0 && handle < (int)(sizeof(vm->ts_trees) / sizeof(vm->ts_trees[0])) &&
            vm->ts_trees[handle].active) {
            VmTsTreeFreeFn free_fn = (VmTsTreeFreeFn)(uintptr_t)
                vm_ts_symbol("eshkol_ts_tree_free");
            if (!free_fn) { vm_push(vm, BOOL_VAL(0)); break; }
            free_fn(handle);
            for (int i = 0; i < (int)(sizeof(vm->ts_nodes) / sizeof(vm->ts_nodes[0])); i++) {
                if (vm->ts_nodes[i].active && vm->ts_nodes[i].tree == handle)
                    memset(&vm->ts_nodes[i], 0, sizeof(vm->ts_nodes[i]));
            }
            memset(&vm->ts_trees[handle], 0, sizeof(vm->ts_trees[handle]));
            vm_push(vm, BOOL_VAL(1));
            break;
        }
        vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 2057: { /* ts-node-type(node) → string or #f */
        Value node_val = vm_pop(vm);
        int node = (int)as_number(node_val);
        if (node > 0 && node < (int)(sizeof(vm->ts_nodes) / sizeof(vm->ts_nodes[0])) &&
            vm->ts_nodes[node].active) {
            vm_push(vm, vm_string_value(vm, vm->ts_nodes[node].type, -1));
            break;
        }
        vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 2058: { /* ts-node-text(node, source) → string or #f */
        Value source_val = vm_pop(vm), node_val = vm_pop(vm);
        (void)source_val;
        int node = (int)as_number(node_val);
        if (node > 0 && node < (int)(sizeof(vm->ts_nodes) / sizeof(vm->ts_nodes[0])) &&
            vm->ts_nodes[node].active) {
            VmTsNodeTextFn text_fn = (VmTsNodeTextFn)(uintptr_t)
                vm_ts_symbol("eshkol_ts_node_text");
            uint32_t start = vm->ts_nodes[node].start;
            uint32_t end = vm->ts_nodes[node].end;
            int tree = vm->ts_nodes[node].tree;
            int32_t required = text_fn ? text_fn(tree, start, end, NULL, 0) : -1;
            if (required >= 0) {
                char* buffer = (char*)malloc((size_t)required + 1u);
                if (buffer && text_fn(tree, start, end, buffer, required + 1) == required) {
                    Value text_value = vm_string_value(vm, buffer, required);
                    free(buffer);
                    vm_push(vm, text_value);
                    break;
                }
                free(buffer);
            }
        }
        vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 2059: { /* ts-node-children(node) → list or #f */
        Value node_val = vm_pop(vm);
        vm_push(vm, vm_ts_node_children_value(vm, (int)as_number(node_val)));
        break;
    }
    case 2060: { /* ts-query-new(language, pattern) → query or #f */
        Value pattern_val = vm_pop(vm), language_val = vm_pop(vm);
        VmString* language = vm_value_as_string(vm, language_val);
        VmString* pattern = vm_value_as_string(vm, pattern_val);
        VmTsQueryNewFn new_fn = (VmTsQueryNewFn)(uintptr_t)
            vm_ts_symbol("eshkol_ts_query_new");
        char* language_copy = vm_ts_string_copy(language);
        char* pattern_copy = vm_ts_string_copy(pattern);
        if (new_fn && language_copy && pattern_copy) {
            int64_t query = new_fn(language_copy, pattern_copy);
            free(language_copy);
            free(pattern_copy);
            if (query > 0 &&
                query < (int64_t)(sizeof(vm->ts_queries) / sizeof(vm->ts_queries[0]))) {
                vm->ts_queries[query].active = 1;
                vm_push(vm, INT_VAL(query));
                break;
            }
            if (query > 0) {
                VmTsQueryFreeFn free_fn = (VmTsQueryFreeFn)(uintptr_t)
                    vm_ts_symbol("eshkol_ts_query_free");
                if (free_fn) free_fn(query);
            }
        } else {
            free(language_copy);
            free(pattern_copy);
        }
        vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 2061: { /* ts-query-matches(query, tree, source) → list or #f */
        Value source_val = vm_pop(vm), tree_val = vm_pop(vm), query_val = vm_pop(vm);
        (void)source_val;
        int query = (int)as_number(query_val);
        int tree = (int)as_number(tree_val);
        vm_push(vm, vm_ts_query_matches_value(vm, query, tree));
        break;
    }
    case 2062: { /* ts-query-free(query) → bool */
        Value query_val = vm_pop(vm);
        int handle = (int)as_number(query_val);
        if (handle > 0 && handle < (int)(sizeof(vm->ts_queries) / sizeof(vm->ts_queries[0])) &&
            vm->ts_queries[handle].active) {
            VmTsQueryFreeFn free_fn = (VmTsQueryFreeFn)(uintptr_t)
                vm_ts_symbol("eshkol_ts_query_free");
            if (!free_fn) { vm_push(vm, BOOL_VAL(0)); break; }
            free_fn(handle);
            memset(&vm->ts_queries[handle], 0, sizeof(vm->ts_queries[handle]));
            vm_push(vm, BOOL_VAL(1));
            break;
        }
        vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 2063: { /* ts-available() → bool */
        VmTsAvailableFn available_fn = (VmTsAvailableFn)(uintptr_t)
            vm_ts_symbol("eshkol_ts_available");
        vm_push(vm, BOOL_VAL(available_fn && available_fn() != 0));
        break;
    }
    case 2064: { /* ts-tree-root(tree) → node or #f */
        Value tree_val = vm_pop(vm);
        int tree = (int)as_number(tree_val);
        if (tree > 0 && tree < (int)(sizeof(vm->ts_trees) / sizeof(vm->ts_trees[0])) &&
            vm->ts_trees[tree].active) {
            VmTsTreeRootFn root_fn = (VmTsTreeRootFn)(uintptr_t)
                vm_ts_symbol("eshkol_ts_tree_root");
            int32_t required = root_fn ? root_fn(tree, NULL, 0) : -1;
            if (required >= 0) {
                char* record = (char*)malloc((size_t)required + 1u);
                if (record && root_fn(tree, record, required + 1) == required) {
                    int node = vm_ts_store_node(vm, tree, 1, record);
                    free(record);
                    if (node > 0) {
                        vm_push(vm, INT_VAL((int64_t)node));
                        break;
                    }
                } else {
                    free(record);
                }
            }
        }
        vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 2065: { /* http-set-proxy(url) → bool */
        Value proxy_val = vm_pop(vm);
        VmString* proxy = vm_value_as_string(vm, proxy_val);
        if (proxy && proxy->data && proxy->byte_len < (int64_t)sizeof(vm->http_proxy_url)) {
            snprintf(vm->http_proxy_url, sizeof(vm->http_proxy_url),
                     "%.*s", (int)proxy->byte_len, proxy->data);
            vm_push(vm, BOOL_VAL(1));
            break;
        }
        vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 2066: { /* http-set-tls-client-cert(cert, key, ca) → bool */
        Value ca_val = vm_pop(vm), key_val = vm_pop(vm), cert_val = vm_pop(vm);
        VmString* cert = vm_value_as_string(vm, cert_val);
        VmString* key = vm_value_as_string(vm, key_val);
        VmString* ca = vm_value_as_string(vm, ca_val);
        if (cert && key && ca && cert->data && key->data && ca->data &&
            cert->byte_len < (int64_t)sizeof(vm->http_tls_cert) &&
            key->byte_len < (int64_t)sizeof(vm->http_tls_key) &&
            ca->byte_len < (int64_t)sizeof(vm->http_tls_ca)) {
            snprintf(vm->http_tls_cert, sizeof(vm->http_tls_cert),
                     "%.*s", (int)cert->byte_len, cert->data);
            snprintf(vm->http_tls_key, sizeof(vm->http_tls_key),
                     "%.*s", (int)key->byte_len, key->data);
            snprintf(vm->http_tls_ca, sizeof(vm->http_tls_ca),
                     "%.*s", (int)ca->byte_len, ca->data);
            vm_push(vm, BOOL_VAL(1));
            break;
        }
        vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 2067: { /* display-error(str) → bool */
        Value str_val = vm_pop(vm);
        VmString* str = vm_value_as_string(vm, str_val);
        if (str && str->data) {
            fwrite(str->data, 1, (size_t)str->byte_len, stderr);
            fflush(stderr);
            vm_push(vm, BOOL_VAL(1));
            break;
        }
        vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 2068: { /* open-binary-input-file(path) → port or #f */
        Value path_val = vm_pop(vm);
        VmString* path = vm_value_as_string(vm, path_val);
        VmPort* p = (path && path->data)
            ? vm_port_open_binary_input_file(&vm->heap.regions, path->data)
            : NULL;
        if (p) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_PORT, VAL_PORT, p); break; }
        vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 2069: { /* open-binary-output-file(path) → port or #f */
        Value path_val = vm_pop(vm);
        VmString* path = vm_value_as_string(vm, path_val);
        VmPort* p = (path && path->data)
            ? vm_port_open_binary_output_file(&vm->heap.regions, path->data)
            : NULL;
        if (p) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_PORT, VAL_PORT, p); break; }
        vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 2070: { /* read-u8([port]) → byte or eof */
        Value port_val = vm_pop(vm);
        VmPort* p = vm_native_absent(port_val) ? vm_current_input(vm)
                                               : vm_value_as_port(vm, port_val);
        int b = vm_port_read_u8(p);
        /* END OF INPUT IS THE EOF OBJECT, not the empty list. `read-char`
         * (case 583) has always answered VAL_EOF, tests/io/binary_io_test.esk
         * checks `(eof-object? (read-u8 in))`, and the native engine passes
         * it; the VM answered `()`, so `eof-object?` said #f and a reader
         * loop written against the documented contract never terminated. */
        vm_push(vm, b < 0 ? (Value){.type = VAL_EOF} : INT_VAL(b));
        break;
    }
    case 2071: { /* write-u8(byte [, port]) → void */
        Value port_val = vm_pop(vm), byte_val = vm_pop(vm);
        VmPort* p = vm_native_absent(port_val) ? vm_current_output(vm)
                                               : vm_value_as_port(vm, port_val);
        vm_port_write_u8(p, (int)as_number(byte_val));
        vm_push(vm, NIL_VAL);
        break;
    }
    case 2072: { /* read-bytevector(k [, port]) → bytevector or eof */
        Value port_val = vm_pop(vm), k_val = vm_pop(vm);
        VmPort* p = vm_native_absent(port_val) ? vm_current_input(vm)
                                               : vm_value_as_port(vm, port_val);
        int k = (int)as_number(k_val);
        if (!p || k < 0) { vm_push(vm, NIL_VAL); break; }
        VmBytevector* bv = vm_bv_make(&vm->heap.regions, k, 0);
        if (!bv) { vm_push(vm, NIL_VAL); break; }
        int n = 0;
        for (; n < k; n++) {
            int b = vm_port_read_u8(p);
            if (b < 0) break;
            bv->data[n] = (uint8_t)b;
        }
        /* R7RS: the eof object only when NO bytes could be read; a short
         * read answers the shorter bytevector. */
        if (n == 0 && k > 0) { vm_push(vm, (Value){.type = VAL_EOF}); break; }
        bv->len = n;
        VM_PUSH_HEAP_OPAQUE(vm, HEAP_BYTEVECTOR, VAL_BYTEVECTOR, bv);
        break;
    }
    case 2073: { /* write-bytevector(bv [, port]) → void */
        Value port_val = vm_pop(vm), bv_val = vm_pop(vm);
        VmPort* p = vm_native_absent(port_val) ? vm_current_output(vm)
                                               : vm_value_as_port(vm, port_val);
        VmBytevector* bv = vm_value_as_bytevector(vm, bv_val);
        if (p && bv) vm_port_write_bytevector(p, (const char*)bv->data, bv->len);
        vm_push(vm, NIL_VAL);
        break;
    }
    case 2014: { /* json-get-in(obj, path [, default]) → value; default #f */
        Value default_val = vm_pop(vm), path_val = vm_pop(vm), obj_val = vm_pop(vm);
        if (vm_native_absent(default_val)) default_val = BOOL_VAL(0);
        vm_push(vm, vm_json_get_in_value(vm, obj_val, path_val, default_val));
        break;
    }
    case 2015: { /* json-stringify-pretty(obj, indent) → string or #f */
        Value indent_val = vm_pop(vm), obj_val = vm_pop(vm);
        vm_push(vm, vm_json_stringify_pretty_value(vm, obj_val, (int)as_number(indent_val)));
        break;
    }
    case 2016: { /* json-merge(a, b) → merged alist */
        Value b_val = vm_pop(vm), a_val = vm_pop(vm);
        vm_push(vm, vm_json_merge_value(vm, a_val, b_val));
        break;
    }
    case 2017: { /* compression-available() → bool */
        vm_push(vm, BOOL_VAL(vm_compression_available()));
        break;
    }
    case 2018: { /* deflate(data) → bytevector or #f */
        Value input_val = vm_pop(vm);
        vm_push(vm, vm_compression_call(vm, input_val,
                                        vm_compression_symbol("eshkol_deflate_alloc")));
        break;
    }
    case 2019: { /* inflate(data) → bytevector or #f */
        Value input_val = vm_pop(vm);
        vm_push(vm, vm_compression_call(vm, input_val,
                                        vm_compression_symbol("eshkol_inflate_alloc")));
        break;
    }
    case 2020: { /* gzip(data) → bytevector or #f */
        Value input_val = vm_pop(vm);
        vm_push(vm, vm_compression_call(vm, input_val,
                                        vm_compression_symbol("eshkol_gzip_alloc")));
        break;
    }
    case 2021: { /* gunzip(data) → bytevector or #f */
        Value input_val = vm_pop(vm);
        vm_push(vm, vm_compression_call(vm, input_val,
                                        vm_compression_symbol("eshkol_gunzip_alloc")));
        break;
    }
    case 1956: { /* string-ends-with?(str, suffix) → bool */
        Value suffix_val = vm_pop(vm);
        Value str_val = vm_pop(vm);
        vm_push(vm, BOOL_VAL(vm_string_ends_with_bytes(vm_value_as_string(vm, str_val),
                                                       vm_value_as_string_or_char(vm, suffix_val))));
        break;
    }
    case 1957: { /* string-index-of(str, substr, start) → integer or #f */
        Value start_val = vm_pop(vm);
        Value sub_val = vm_pop(vm);
        Value str_val = vm_pop(vm);
        vm_push(vm, vm_string_index_of_value(vm_value_as_string(vm, str_val),
                                             vm_value_as_string_or_char(vm, sub_val),
                                             (int64_t)as_number(start_val)));
        break;
    }
    case 1958: { /* string-pad-left(str, width, ch) → string */
        Value ch_val = vm_pop(vm);
        Value width_val = vm_pop(vm);
        Value str_val = vm_pop(vm);
        vm_push(vm, vm_string_pad_value(vm, vm_value_as_string(vm, str_val),
                                        (int64_t)as_number(width_val),
                                        (int)as_number(ch_val), 1));
        break;
    }
    case 1959: { /* string-pad-right(str, width, ch) → string */
        Value ch_val = vm_pop(vm);
        Value width_val = vm_pop(vm);
        Value str_val = vm_pop(vm);
        vm_push(vm, vm_string_pad_value(vm, vm_value_as_string(vm, str_val),
                                        (int64_t)as_number(width_val),
                                        (int)as_number(ch_val), 0));
        break;
    }

    /* ══════════════════════════════════════════════════════════════════════
     * Parallel (620-628) — pool-backed scheduling with serialized VM closure calls
     * ══════════════════════════════════════════════════════════════════════ */
    case 620: { /* parallel-map(fn, list) — parallel via thread pool when available */
        Value list = vm_pop(vm), fn = vm_pop(vm);

        /* Count elements */
        int n = 0;
        Value cur = list;
        while (cur.type == VAL_PAIR && n < 4096) {
            n++;
            cur = vm->heap.objects[cur.as.ptr]->cons.cdr;
        }

        if (n == 0) { vm_push(vm, NIL_VAL); break; }

        /* Extract elements into array */
        Value* elems = (Value*)vm_alloc(&vm->heap.regions, (size_t)n * sizeof(Value));
        if (!elems) { vm_push(vm, NIL_VAL); break; }
        cur = list;
        for (int i = 0; i < n; i++) {
            elems[i] = vm->heap.objects[cur.as.ptr]->cons.car;
            cur = vm->heap.objects[cur.as.ptr]->cons.cdr;
        }

        /* Allocate results array */
        Value* results = (Value*)vm_alloc(&vm->heap.regions, (size_t)n * sizeof(Value));
        if (!results) { vm_push(vm, NIL_VAL); break; }

        /* Use thread pool if available and list is large enough.
         * WASM target has no pthread → vm_parallel.c is excluded; always sequential. */
#ifndef ESHKOL_VM_WASM
        VmThreadPool* pool = vm_parallel_ensure_pool();
        if (pool && n >= 4 && vm_closure_is_worker_safe(vm, fn)) {
            VmParMapTask* tasks = (VmParMapTask*)vm_alloc(&vm->heap.regions,
                                      (size_t)n * sizeof(VmParMapTask));
            if (tasks) {
                for (int i = 0; i < n; i++) {
                    tasks[i].main_vm = vm;
                    tasks[i].closure = fn;
                    tasks[i].input = elems[i];
                    tasks[i].output = NIL_VAL;
                    tasks[i].failed = 0;
                }
                for (int i = 0; i < n; i++) {
                    if (vm_pool_submit(pool, vm_parmap_task_fn, &tasks[i], NULL) != 0)
                        tasks[i].failed = 1;
                }
                vm_pool_wait_all(pool);
                if (!vm_parmap_settle_failed(vm, tasks, n)) break;
                for (int i = 0; i < n; i++) results[i] = tasks[i].output;
            } else {
                /* Fallback: sequential */
                for (int i = 0; i < n; i++) {
                    results[i] = vm_call_closure_from_native(vm, fn, &elems[i], 1);
                }
            }
        } else
#endif
        {
            /* Sequential: small list, no pool, or WASM target */
            for (int i = 0; i < n; i++) {
                results[i] = vm_call_closure_from_native(vm, fn, &elems[i], 1);
            }
        }

        /* Build result list from array (reverse order → cons → correct order) */
        Value result = NIL_VAL;
        for (int i = n - 1; i >= 0; i--) {
            int32_t p = heap_alloc(&vm->heap);
            if (p < 0) break;
            vm->heap.objects[p]->type = HEAP_CONS;
            vm->heap.objects[p]->cons.car = results[i];
            vm->heap.objects[p]->cons.cdr = result;
            result = PAIR_VAL(p);
        }
        vm_push(vm, result);
        break;
    }
    case 621: { /* parallel-filter(pred, list) — parallel predicate evaluation */
        Value list = vm_pop(vm), pred = vm_pop(vm);

        /* Count and extract elements */
        int n = 0;
        Value cur = list;
        while (cur.type == VAL_PAIR && n < 4096) { n++; cur = vm->heap.objects[cur.as.ptr]->cons.cdr; }
        if (n == 0) { vm_push(vm, NIL_VAL); break; }

        Value* elems = (Value*)vm_alloc(&vm->heap.regions, (size_t)n * sizeof(Value));
        Value* preds = (Value*)vm_alloc(&vm->heap.regions, (size_t)n * sizeof(Value));
        if (!elems || !preds) { vm_push(vm, NIL_VAL); break; }
        cur = list;
        for (int i = 0; i < n; i++) {
            elems[i] = vm->heap.objects[cur.as.ptr]->cons.car;
            cur = vm->heap.objects[cur.as.ptr]->cons.cdr;
        }

        /* Evaluate predicates (parallel via pool if available; WASM is sequential). */
#ifndef ESHKOL_VM_WASM
        VmThreadPool* pool = vm_parallel_ensure_pool();
        if (pool && n >= 4 && vm_closure_is_worker_safe(vm, pred)) {
            VmParMapTask* tasks = (VmParMapTask*)vm_alloc(&vm->heap.regions,
                                      (size_t)n * sizeof(VmParMapTask));
            if (tasks) {
                for (int i = 0; i < n; i++) {
                    tasks[i].main_vm = vm; tasks[i].closure = pred;
                    tasks[i].input = elems[i]; tasks[i].output = NIL_VAL;
                    tasks[i].failed = 0;
                }
                for (int i = 0; i < n; i++)
                    if (vm_pool_submit(pool, vm_parmap_task_fn, &tasks[i], NULL) != 0)
                        tasks[i].failed = 1;
                vm_pool_wait_all(pool);
                if (!vm_parmap_settle_failed(vm, tasks, n)) break;
                for (int i = 0; i < n; i++) preds[i] = tasks[i].output;
            } else {
                for (int i = 0; i < n; i++)
                    preds[i] = vm_call_closure_from_native(vm, pred, &elems[i], 1);
            }
        } else
#endif
        {
            for (int i = 0; i < n; i++)
                preds[i] = vm_call_closure_from_native(vm, pred, &elems[i], 1);
        }

        /* Build filtered list (correct order) */
        Value result = NIL_VAL;
        for (int i = n - 1; i >= 0; i--) {
            if (is_truthy(preds[i])) {
                int32_t p = heap_alloc(&vm->heap);
                if (p < 0) break;
                vm->heap.objects[p]->type = HEAP_CONS;
                vm->heap.objects[p]->cons.car = elems[i];
                vm->heap.objects[p]->cons.cdr = result;
                result = PAIR_VAL(p);
            }
        }
        vm_push(vm, result);
        break;
    }
    case 622: { /* parallel-fold(fn, init, list) — sequential via closure bridge */
        Value list = vm_pop(vm), init = vm_pop(vm), fn = vm_pop(vm);
        Value acc = init;
        Value cur = list;
        while (cur.type == VAL_PAIR) {
            Value elem = vm->heap.objects[cur.as.ptr]->cons.car;
            Value args[2] = {acc, elem};
            acc = vm_call_closure_from_native(vm, fn, args, 2);
            cur = vm->heap.objects[cur.as.ptr]->cons.cdr;
        }
        vm_push(vm, acc);
        break;
    }
    case 623: { /* parallel-for-each(fn, list) — parallel side-effect execution */
        Value list = vm_pop(vm), fn = vm_pop(vm);

        int n = 0;
        Value cur = list;
        while (cur.type == VAL_PAIR && n < 4096) { n++; cur = vm->heap.objects[cur.as.ptr]->cons.cdr; }
        if (n == 0) { vm_push(vm, NIL_VAL); break; }

        Value* elems = (Value*)vm_alloc(&vm->heap.regions, (size_t)n * sizeof(Value));
        if (!elems) { vm_push(vm, NIL_VAL); break; }
        cur = list;
        for (int i = 0; i < n; i++) {
            elems[i] = vm->heap.objects[cur.as.ptr]->cons.car;
            cur = vm->heap.objects[cur.as.ptr]->cons.cdr;
        }

        /* parallel-for-each: parallel via pool if available; WASM is sequential. */
#ifndef ESHKOL_VM_WASM
        VmThreadPool* pool = vm_parallel_ensure_pool();
        if (pool && n >= 4 && vm_closure_is_worker_safe(vm, fn)) {
            VmParMapTask* tasks = (VmParMapTask*)vm_alloc(&vm->heap.regions,
                                      (size_t)n * sizeof(VmParMapTask));
            if (tasks) {
                for (int i = 0; i < n; i++) {
                    tasks[i].main_vm = vm; tasks[i].closure = fn;
                    tasks[i].input = elems[i]; tasks[i].output = NIL_VAL;
                    tasks[i].failed = 0;
                }
                for (int i = 0; i < n; i++)
                    if (vm_pool_submit(pool, vm_parmap_task_fn, &tasks[i], NULL) != 0)
                        tasks[i].failed = 1;
                vm_pool_wait_all(pool);
                if (!vm_parmap_settle_failed(vm, tasks, n)) break;
            } else {
                for (int i = 0; i < n; i++)
                    vm_call_closure_from_native(vm, fn, &elems[i], 1);
            }
        } else
#endif
        {
            for (int i = 0; i < n; i++)
                vm_call_closure_from_native(vm, fn, &elems[i], 1);
        }
        vm_push(vm, NIL_VAL);
        break;
    }
    case 624: { /* parallel-execute(thunks-list) */
        Value thunks = vm_pop(vm);

        if (thunks.type == VAL_CLOSURE) {
            Value result = vm_call_closure_from_native(vm, thunks, NULL, 0);
            vm_push(vm, result);
            break;
        }

        int n = 0;
        Value cur = thunks;
        while (cur.type == VAL_PAIR && n < 4096) {
            n++;
            cur = vm->heap.objects[cur.as.ptr]->cons.cdr;
        }
        if (n == 0) { vm_push(vm, NIL_VAL); break; }

        Value* closures = (Value*)vm_alloc(&vm->heap.regions, (size_t)n * sizeof(Value));
        Value* results = (Value*)vm_alloc(&vm->heap.regions, (size_t)n * sizeof(Value));
        if (!closures || !results) { vm_push(vm, NIL_VAL); break; }

        cur = thunks;
        for (int i = 0; i < n; i++) {
            closures[i] = vm->heap.objects[cur.as.ptr]->cons.car;
            results[i] = NIL_VAL;
            cur = vm->heap.objects[cur.as.ptr]->cons.cdr;
        }

#ifndef ESHKOL_VM_WASM
        VmThreadPool* pool = vm_parallel_ensure_pool();
        int all_worker_safe = 1;
        for (int i = 0; i < n; i++)
            if (!vm_closure_is_worker_safe(vm, closures[i])) { all_worker_safe = 0; break; }
        if (pool && n >= 2 && all_worker_safe) {
            VmParThunkTask* tasks = (VmParThunkTask*)vm_alloc(&vm->heap.regions,
                                        (size_t)n * sizeof(VmParThunkTask));
            if (tasks) {
                for (int i = 0; i < n; i++) {
                    tasks[i].main_vm = vm;
                    tasks[i].closure = closures[i];
                    tasks[i].output = NIL_VAL;
                    tasks[i].failed = 0;
                }
                for (int i = 0; i < n; i++)
                    if (vm_pool_submit(pool, vm_parthunk_task_fn, &tasks[i], NULL) != 0)
                        tasks[i].failed = 1;
                vm_pool_wait_all(pool);
                if (!vm_parthunk_settle_failed(vm, tasks, n)) break;
                for (int i = 0; i < n; i++) results[i] = tasks[i].output;
            } else {
                for (int i = 0; i < n; i++)
                    results[i] = vm_call_closure_from_native(vm, closures[i], NULL, 0);
            }
        } else
#endif
        {
            for (int i = 0; i < n; i++)
                results[i] = vm_call_closure_from_native(vm, closures[i], NULL, 0);
        }

        Value result = NIL_VAL;
        for (int i = n - 1; i >= 0; i--) {
            int32_t p = heap_alloc(&vm->heap);
            if (p < 0) break;
            vm->heap.objects[p]->type = HEAP_CONS;
            vm->heap.objects[p]->cons.car = results[i];
            vm->heap.objects[p]->cons.cdr = result;
            result = PAIR_VAL(p);
        }
        vm_push(vm, result);
        break;
    }
    case 625: { /* future(thunk-or-value) — async handle when pool is available */
        Value thunk_or_value = vm_pop(vm);
#ifndef ESHKOL_VM_WASM
        VmFuture* fut = vm_future_create(vm, thunk_or_value);
        if (fut) {
            int32_t fut_ptr = heap_alloc(&vm->heap);
            if (fut_ptr < 0) {
                if (thunk_or_value.type == VAL_CLOSURE)
                    thunk_or_value = vm_call_closure_from_native(vm, thunk_or_value, NULL, 0);
                vm_push(vm, thunk_or_value);
                break;
            }
            vm->heap.objects[fut_ptr]->type = HEAP_FUTURE;
            vm->heap.objects[fut_ptr]->opaque.ptr = fut;
            Value fut_value = (Value){.type = VAL_FUTURE, .as.ptr = fut_ptr};

            VmThreadPool* pool = vm_parallel_ensure_pool();
            if (pool && thunk_or_value.type == VAL_CLOSURE &&
                vm_closure_is_worker_safe(vm, thunk_or_value) &&
                vm_pool_submit(pool, vm_future_task_fn, fut, NULL) == 0) {
                vm_push(vm, fut_value);
                break;
            }
            Value result = thunk_or_value;
            if (thunk_or_value.type == VAL_CLOSURE)
                result = vm_call_closure_from_native(vm, thunk_or_value, NULL, 0);
            vm_future_mark_ready(fut, result, 0);
            vm_push(vm, fut_value);
            break;
        }
#endif
        if (thunk_or_value.type == VAL_CLOSURE)
            thunk_or_value = vm_call_closure_from_native(vm, thunk_or_value, NULL, 0);
        vm_push(vm, thunk_or_value);
        break;
    }
    case 626: { /* force-future */
        Value fut = vm_pop(vm);
#ifndef ESHKOL_VM_WASM
        if (fut.type == VAL_FUTURE && fut.as.ptr >= 0 && fut.as.ptr < vm->heap.next_free &&
            vm->heap.objects[fut.as.ptr]->type == HEAP_FUTURE) {
            VmFuture* handle = (VmFuture*)vm->heap.objects[fut.as.ptr]->opaque.ptr;
            Value result;
            if (vm_future_force_on_caller(vm, handle, &result)) vm_push(vm, result);
            break;
        }
#endif
        vm_push(vm, fut); /* compatibility: forcing a plain value returns it */
        break;
    }
    case 627: { /* future-ready? */
        Value fut = vm_pop(vm);
#ifndef ESHKOL_VM_WASM
        if (fut.type == VAL_FUTURE && fut.as.ptr >= 0 && fut.as.ptr < vm->heap.next_free &&
            vm->heap.objects[fut.as.ptr]->type == HEAP_FUTURE) {
            VmFuture* handle = (VmFuture*)vm->heap.objects[fut.as.ptr]->opaque.ptr;
            vm_push(vm, BOOL_VAL(vm_future_is_ready(handle)));
            break;
        }
#endif
        vm_push(vm, BOOL_VAL(1));
        break;
    }
    case 628: { /* thread-pool-info */
#ifndef ESHKOL_VM_WASM
        VmThreadPool* pool = vm_parallel_ensure_pool();
        vm_push(vm, INT_VAL(pool ? vm_pool_thread_count(pool) : 1));
#else
        vm_push(vm, INT_VAL(1));
#endif
        break;
    }

    /* ══════════════════════════════════════════════════════════════════════
     * MultiValue Operations (650-654)
     * ══════════════════════════════════════════════════════════════════════ */
    case 650: { /* pack-values: value... count -> opaque multi-value packet */
        Value count_value = vm_pop(vm);
        int count = (int)as_number(count_value);
        if (count < 0 || count > vm->sp) {
            fprintf(stderr, "ERROR: invalid multiple-values count %d\n", count);
            vm->error = 1;
            break;
        }
        int32_t ptr = heap_alloc(&vm->heap);
        if (ptr < 0) { vm->error = 1; break; }
        VmVector* values = (VmVector*)vm_alloc(&vm->heap.regions, sizeof(VmVector));
        if (!values) { vm->error = 1; break; }
        values->len = count;
        values->cap = count;
        values->items = (Value*)vm_alloc(&vm->heap.regions,
                                         (size_t)(count > 0 ? count : 1) * sizeof(Value));
        if (!values->items) { vm->error = 1; break; }
        for (int i = count - 1; i >= 0; i--) values->items[i] = vm_pop(vm);
        vm->heap.objects[ptr]->type = HEAP_MULTI_VALUE;
        vm->heap.objects[ptr]->opaque.ptr = values;
        vm_push(vm, (Value){.type = VAL_MULTI_VALUE, .as.ptr = ptr});
        break;
    }
    case 651: { /* multi-value-ref(mv, idx) — extract from multi-value container */
        Value idx = vm_pop(vm), mv = vm_pop(vm);
        if (mv.type == VAL_MULTI_VALUE && is_heap_type(vm, mv, HEAP_MULTI_VALUE)) {
            VmVector* mvobj = (VmVector*)vm->heap.objects[mv.as.ptr]->opaque.ptr;
            int i = (int)as_number(idx);
            if (mvobj && i >= 0 && i < mvobj->len) {
                vm_push(vm, mvobj->items[i]);
                break;
            }
        }
        /* Single value: index 0 returns the value itself */
        if ((int)as_number(idx) == 0) { vm_push(vm, mv); }
        else { vm_push(vm, NIL_VAL); }
        break;
    }
    case 652: { /* multi-value-count(mv) — number of values in container */
        Value mv = vm_pop(vm);
        if (mv.type == VAL_MULTI_VALUE && is_heap_type(vm, mv, HEAP_MULTI_VALUE)) {
            VmVector* mvobj = (VmVector*)vm->heap.objects[mv.as.ptr]->opaque.ptr;
            vm_push(vm, INT_VAL(mvobj ? mvobj->len : 0));
        } else {
            vm_push(vm, INT_VAL(1)); /* single value counts as 1 */
        }
        break;
    }
    case 653: { /* multi-value? — check if value is a multi-value container */
        Value v = vm_pop(vm);
        int is_mv = (v.type == VAL_MULTI_VALUE &&
                     is_heap_type(vm, v, HEAP_MULTI_VALUE));
        vm_push(vm, BOOL_VAL(is_mv));
        break;
    }
    case 654: { /* call-with-values(producer, consumer) — via closure bridge */
        Value consumer = vm_pop(vm), producer = vm_pop(vm);
        /* Call producer with 0 args */
        Value produced = vm_call_closure_from_native(vm, producer, NULL, 0);
        Value result;
        if (produced.type == VAL_MULTI_VALUE &&
            is_heap_type(vm, produced, HEAP_MULTI_VALUE)) {
            VmVector* values = (VmVector*)vm->heap.objects[produced.as.ptr]->opaque.ptr;
            result = vm_call_closure_from_native(vm, consumer,
                                                 values ? values->items : NULL,
                                                 values ? values->len : 0);
        } else {
            result = vm_call_closure_from_native(vm, consumer, &produced, 1);
        }
        vm_push(vm, result);
        break;
    }
    case 655: { /* multi-value-rest: packet start -> proper list of remaining values */
        Value start_value = vm_pop(vm), packet = vm_pop(vm);
        int start = (int)as_number(start_value);
        int count = 1;
        Value* items = &packet;
        if (packet.type == VAL_MULTI_VALUE &&
            is_heap_type(vm, packet, HEAP_MULTI_VALUE)) {
            VmVector* values = (VmVector*)vm->heap.objects[packet.as.ptr]->opaque.ptr;
            count = values ? values->len : 0;
            items = values ? values->items : NULL;
        }
        if (start < 0 || start > count) {
            fprintf(stderr, "ERROR: multiple-values rest index %d out of range [0,%d]\n",
                    start, count);
            vm->error = 1;
            break;
        }
        Value result = NIL_VAL;
        for (int i = count - 1; i >= start; i--)
            result = vm_cons_value(vm, items[i], result);
        vm_push(vm, result);
        break;
    }
    case 656: { /* validate-values-arity: packet min max(-1 means unbounded) */
        Value max_value = vm_pop(vm), min_value = vm_pop(vm), packet = vm_pop(vm);
        int min_count = (int)as_number(min_value);
        int max_count = (int)as_number(max_value);
        int count = 1;
        if (packet.type == VAL_MULTI_VALUE &&
            is_heap_type(vm, packet, HEAP_MULTI_VALUE)) {
            VmVector* values = (VmVector*)vm->heap.objects[packet.as.ptr]->opaque.ptr;
            count = values ? values->len : 0;
        }
        if (count < min_count || (max_count >= 0 && count > max_count)) {
            if (max_count < 0)
                fprintf(stderr, "ERROR: expected at least %d values, received %d\n",
                        min_count, count);
            else
                fprintf(stderr, "ERROR: expected %d values, received %d\n",
                        min_count, count);
            vm->error = 1;
            break;
        }
        vm_push(vm, packet);
        break;
    }

    /* ══════════════════════════════════════════════════════════════════════
     * Hash Table Operations (660-670)
     * ══════════════════════════════════════════════════════════════════════ */
    case 660: { /* make-hash-table: keys compared by equal? */
        VmHashTable* ht = vm_ht_make_keyed(&vm->heap.regions, vm_hash_key_hash,
                                           vm_hash_key_equal, vm);
        if (!ht) { vm_push(vm, NIL_VAL); break; }
        VM_PUSH_HEAP_OPAQUE(vm, HEAP_HASH, VAL_HASH, ht);
        break;
    }
    case 661: { /* hash-ref(ht, key, default) */
        Value dflt = vm_pop(vm), key = vm_pop(vm), ht_val = vm_pop(vm);
        /* The compiler pads an omitted optional operand with VAL_VOID. */
        if (vm_native_absent(dflt)) dflt = BOOL_VAL(0);
        if (is_heap_type(vm, ht_val, HEAP_HASH)) {
            VmHashTable* ht = (VmHashTable*)vm->heap.objects[ht_val.as.ptr]->opaque.ptr;
            Value* result = (Value*)vm_ht_ref(ht, &key, NULL);
            vm_push(vm, result ? *result : dflt);
        } else vm_push(vm, dflt);
        break;
    }
    case 662: { /* hash-set!(ht, key, value) */
        Value val = vm_pop(vm), key = vm_pop(vm), ht_val = vm_pop(vm);
        if (is_heap_type(vm, ht_val, HEAP_HASH)) {
            VmHashTable* ht = (VmHashTable*)vm->heap.objects[ht_val.as.ptr]->opaque.ptr;
            Value* stored = (Value*)vm_ht_ref(ht, &key, NULL);
            if (stored) {
                *stored = val;   /* same key: replace the value in place */
            } else {
                Value* kbox = vm_hash_box(vm, key);
                Value* vbox = vm_hash_box(vm, val);
                if (kbox && vbox) vm_ht_set(&vm->heap.regions, ht, kbox, vbox);
            }
        }
        vm_push(vm, NIL_VAL);
        break;
    }
    case 663: { /* hash-delete!(ht, key) */
        Value key = vm_pop(vm), ht_val = vm_pop(vm);
        if (is_heap_type(vm, ht_val, HEAP_HASH)) {
            VmHashTable* ht = (VmHashTable*)vm->heap.objects[ht_val.as.ptr]->opaque.ptr;
            vm_ht_remove(ht, &key);
        }
        vm_push(vm, NIL_VAL);
        break;
    }
    case 664: { /* hash-has-key?(ht, key) */
        Value key = vm_pop(vm), ht_val = vm_pop(vm);
        if (is_heap_type(vm, ht_val, HEAP_HASH)) {
            VmHashTable* ht = (VmHashTable*)vm->heap.objects[ht_val.as.ptr]->opaque.ptr;
            vm_push(vm, BOOL_VAL(vm_ht_has_key(ht, &key)));
        } else vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 665: { /* hash-keys */
        Value ht_val = vm_pop(vm);
        if (is_heap_type(vm, ht_val, HEAP_HASH)) {
            VmHashTable* ht = (VmHashTable*)vm->heap.objects[ht_val.as.ptr]->opaque.ptr;
            if (ht) {
                Value result = NIL_VAL;
                for (int i = ht->capacity - 1; i >= 0; i--) {
                    if (ht->keys[i]) {
                        int32_t p = heap_alloc(&vm->heap);
                        if (p < 0) break;
                        vm->heap.objects[p]->type = HEAP_CONS;
                        vm->heap.objects[p]->cons.car = *(Value*)ht->keys[i];
                        vm->heap.objects[p]->cons.cdr = result;
                        result = PAIR_VAL(p);
                    }
                }
                vm_push(vm, result);
                break;
            }
        }
        /* Non-hash-table operand: raise instead of silently returning '(),
         * matching the native codegen guard (HashCodegen::requireHashTable)
         * so a `guard` around (hash-keys <non-table>) behaves identically on
         * both substrates. */
        vm_raise_error_msg(vm, "hash-keys: expected a hash table");
        break;
    }
    case 666: { /* hash-values */
        Value ht_val = vm_pop(vm);
        if (is_heap_type(vm, ht_val, HEAP_HASH)) {
            VmHashTable* ht = (VmHashTable*)vm->heap.objects[ht_val.as.ptr]->opaque.ptr;
            if (ht) {
                Value result = NIL_VAL;
                for (int i = ht->capacity - 1; i >= 0; i--) {
                    if (ht->keys[i]) {
                        int32_t p = heap_alloc(&vm->heap);
                        if (p < 0) break;
                        vm->heap.objects[p]->type = HEAP_CONS;
                        vm->heap.objects[p]->cons.car = *(Value*)ht->values[i];
                        vm->heap.objects[p]->cons.cdr = result;
                        result = PAIR_VAL(p);
                    }
                }
                vm_push(vm, result);
                break;
            }
        }
        /* Non-hash-table operand: raise (see 665 above for why). */
        vm_raise_error_msg(vm, "hash-values: expected a hash table");
        break;
    }
    case 667: { /* hash-count */
        Value ht_val = vm_pop(vm);
        if (is_heap_type(vm, ht_val, HEAP_HASH)) {
            VmHashTable* ht = (VmHashTable*)vm->heap.objects[ht_val.as.ptr]->opaque.ptr;
            vm_push(vm, INT_VAL(ht ? vm_ht_count(ht) : 0));
        } else vm_push(vm, INT_VAL(0));
        break;
    }
    case 669: { /* hash-clear! */
        Value ht_val = vm_pop(vm);
        if (is_heap_type(vm, ht_val, HEAP_HASH)) {
            VmHashTable* ht = (VmHashTable*)vm->heap.objects[ht_val.as.ptr]->opaque.ptr;
            if (ht) vm_ht_clear(ht);
        }
        vm_push(vm, NIL_VAL);
        break;
    }
    case 670: { /* hash-table? */
        Value v = vm_pop(vm);
        int is_ht = (is_heap_type(vm, v, HEAP_HASH));
        vm_push(vm, BOOL_VAL(is_ht));
        break;
    }

    /* ══════════════════════════════════════════════════════════════════════
     * Bytevector Operations (680-689)
     * ══════════════════════════════════════════════════════════════════════ */
    case 680: { /* make-bytevector(n, fill) */
        Value fill = vm_pop(vm), n = vm_pop(vm);
        VmBytevector* bv = vm_bv_make(&vm->heap.regions, (int)as_number(n), (int)as_number(fill));
        if (!bv) { vm_push(vm, NIL_VAL); break; }
        VM_PUSH_HEAP_OPAQUE(vm, HEAP_BYTEVECTOR, VAL_BYTEVECTOR, bv);
        break;
    }
    case 2250: { /* bytevector(byte...) — rest arguments arrive as a list. */
        Value rest = vm_pop(vm);
        int len = 0;
        int validation_failed = 0;
        Value cur = rest;
        while (cur.type == VAL_PAIR) {
            if (!is_heap_type(vm, cur, HEAP_CONS)) {
                vm_raise_error_msg(vm, "bytevector: expected a proper list of exact integers in [0,255]");
                validation_failed = 1;
                break;
            }
            Value item = vm->heap.objects[cur.as.ptr]->cons.car;
            if (item.type != VAL_INT || item.as.i < 0 || item.as.i > 255) {
                vm_raise_error_msg(vm, "bytevector: expected exact integers in [0,255]");
                validation_failed = 1;
                break;
            }
            if (len == INT_MAX) {
                vm_raise_error_msg(vm, "bytevector: argument list is too long");
                validation_failed = 1;
                break;
            }
            ++len;
            cur = vm->heap.objects[cur.as.ptr]->cons.cdr;
        }
        if (validation_failed) break;
        if (cur.type != VAL_NIL) {
            vm_raise_error_msg(vm, "bytevector: expected a proper list of exact integers in [0,255]");
            break;
        }
        VmBytevector* bv = vm_bv_make(&vm->heap.regions, len, 0);
        if (!bv) {
            vm_raise_error_msg(vm, "bytevector: allocation failed");
            break;
        }
        cur = rest;
        for (int i = 0; i < len; ++i) {
            HeapObject* cell = vm->heap.objects[cur.as.ptr];
            bv->data[i] = (uint8_t)cell->cons.car.as.i;
            cur = cell->cons.cdr;
        }
        VM_PUSH_HEAP_OPAQUE(vm, HEAP_BYTEVECTOR, VAL_BYTEVECTOR, bv);
        break;
    }
    case 2251: { /* VM-local counterpart of eshkol_logic_registry_reset. */
        vm_logic_var_reset();
        vm_push(vm, (Value){.type = VAL_VOID});
        break;
    }
    case 2253: { /* capability-runtime-clear-raw: drop the policy, if allowed.
                  * An active policy refuses: it is not the governed code's to
                  * remove. Answers 1 when no policy is left, 0 when refused. */
        vm_push(vm, INT_VAL((int64_t)eshkol_capability_runtime_clear()));
        break;
    }
    case 2254: { /* capability-runtime-install-raw(names): install the whole set
                  * at once. The runtime intersects it with any active policy
                  * and swaps under one lock, so there is no window in which a
                  * policy is active with its set half-assembled. */
        Value names_val = vm_pop(vm);
        VmString* names = vm_value_as_string(vm, names_val);
        vm_push(vm, INT_VAL((int64_t)eshkol_capability_runtime_install(
            names && names->data ? names->data : "")));
        break;
    }
    case 681: { /* bytevector-length */
        Value bv_val = vm_pop(vm);
        if (!vm_require_container(vm, bv_val, VM_CONTAINER_BYTEVECTOR, "bytevector-length", "a bytevector")) break;
        if (is_heap_type(vm, bv_val, HEAP_BYTEVECTOR)) {
            VmBytevector* bv = (VmBytevector*)vm->heap.objects[bv_val.as.ptr]->opaque.ptr;
            vm_push(vm, INT_VAL(vm_bv_length(bv)));
        } else vm_push(vm, INT_VAL(0));
        break;
    }
    case 682: { /* bytevector-u8-ref(bv, k) */
        Value k = vm_pop(vm), bv_val = vm_pop(vm);
        if (!vm_require_container(vm, bv_val, VM_CONTAINER_BYTEVECTOR, "bytevector-u8-ref", "a bytevector")) break;
        if (is_heap_type(vm, bv_val, HEAP_BYTEVECTOR)) {
            VmBytevector* bv = (VmBytevector*)vm->heap.objects[bv_val.as.ptr]->opaque.ptr;
            int idx = (int)as_number(k);
            /* R7RS 6.9 + parity contract: out of range is a catchable error. */
            if (!bv || idx < 0 || idx >= bv->len) {
                vm_raise_error_msg(vm, "bytevector-u8-ref: index out of bounds");
                break;
            }
            vm_push(vm, INT_VAL(vm_bv_u8_ref(bv, idx)));
        } else vm_push(vm, INT_VAL(0));
        break;
    }
    case 683: { /* bytevector-u8-set!(bv, k, byte) */
        Value byte = vm_pop(vm), k = vm_pop(vm), bv_val = vm_pop(vm);
        if (!vm_require_container(vm, bv_val, VM_CONTAINER_BYTEVECTOR, "bytevector-u8-set!", "a bytevector")) break;
        if (is_heap_type(vm, bv_val, HEAP_BYTEVECTOR)) {
            VmBytevector* bv = (VmBytevector*)vm->heap.objects[bv_val.as.ptr]->opaque.ptr;
            int idx = (int)as_number(k);
            int b = (int)as_number(byte);
            if (!bv || idx < 0 || idx >= bv->len) {
                vm_raise_error_msg(vm, "bytevector-u8-set!: index out of bounds");
                break;
            }
            if (b < 0 || b > 255) {
                vm_raise_error_msg(vm, "bytevector-u8-set!: byte value out of range");
                break;
            }
            vm_bv_u8_set(bv, idx, b);
        }
        vm_push(vm, NIL_VAL);
        break;
    }
    case 684: { /* bytevector-append([a [, b]]) */
        Value b_val = vm_pop(vm), a_val = vm_pop(vm);
        /* The identity is the EMPTY bytevector, which is what the native
         * lowering builds for `num_vars == 0` (llvm_codegen.cpp). An omitted
         * operand contributes nothing to the concatenation. */
        if (vm_native_absent(a_val) || vm_native_absent(b_val)) {
            VmBytevector* empty = vm_bv_make(&vm->heap.regions, 0, 0);
            Value present = vm_native_absent(a_val) ? b_val : a_val;
            if (vm_native_absent(a_val) && vm_native_absent(b_val)) {
                if (empty) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_BYTEVECTOR, VAL_BYTEVECTOR, empty); }
                else vm_push(vm, NIL_VAL);
                break;
            }
            vm_push(vm, present);
            break;
        }
        VmBytevector* a = (is_heap_type(vm, a_val, HEAP_BYTEVECTOR))
            ? (VmBytevector*)vm->heap.objects[a_val.as.ptr]->opaque.ptr : NULL;
        VmBytevector* b = (is_heap_type(vm, b_val, HEAP_BYTEVECTOR))
            ? (VmBytevector*)vm->heap.objects[b_val.as.ptr]->opaque.ptr : NULL;
        if (a && b) {
            VmBytevector* r = vm_bv_append(&vm->heap.regions, a, b);
            if (r) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_BYTEVECTOR, VAL_BYTEVECTOR, r); break; }
        }
        vm_push(vm, NIL_VAL);
        break;
    }
    case 685: { /* bytevector-copy!(to, at, from) — copy bytes from src into dst */
        Value from_val = vm_pop(vm), at_val = vm_pop(vm), to_val = vm_pop(vm);
        if (is_heap_type(vm, to_val, HEAP_BYTEVECTOR) &&
            is_heap_type(vm, from_val, HEAP_BYTEVECTOR)) {
            VmBytevector* to_bv = (VmBytevector*)vm->heap.objects[to_val.as.ptr]->opaque.ptr;
            VmBytevector* from_bv = (VmBytevector*)vm->heap.objects[from_val.as.ptr]->opaque.ptr;
            int at = (int)as_number(at_val);
            if (to_bv && from_bv) {
                /* R7RS 6.9 + parity contract: the source must fit in the
                 * destination at `at`.  Previously the copy length was
                 * silently clamped, truncating the caller's data. */
                if (at < 0 || at + from_bv->len > to_bv->len) {
                    vm_raise_error_msg(vm, "bytevector-copy!: index out of bounds");
                    break;
                }
                if (from_bv->len > 0)
                    memcpy(to_bv->data + at, from_bv->data, (size_t)from_bv->len);
            }
        }
        vm_push(vm, NIL_VAL);
        break;
    }
    /* Range forms of bytevector-copy / bytevector-copy!.  The BUILTINS-table
     * entries are fixed-arity closures (bytevector-copy/1, bytevector-copy!/3),
     * so a call carrying the R7RS optional [start [end]] arguments used to have
     * them silently dropped — (bytevector-copy bv 1 99) returned a full copy
     * where the native codegen raises.  The VM compiler emits these ids for the
     * optional-argument spellings (see vm_compiler.c) so both substrates share
     * one range contract. `end` is always explicit here: 2203/2205 are the
     * "no end supplied" arities, so a negative end is a genuine error rather
     * than an absent-argument sentinel. */
    case 2203:   /* (bytevector-copy bv start) */
    case 2204: { /* (bytevector-copy bv start end) */
        int has_end = (fid == 2204);
        Value end_val = has_end ? vm_pop(vm) : NIL_VAL;
        Value start_val = vm_pop(vm), bv_val = vm_pop(vm);
        if (!is_heap_type(vm, bv_val, HEAP_BYTEVECTOR)) { vm_push(vm, NIL_VAL); break; }
        VmBytevector* bv = (VmBytevector*)vm->heap.objects[bv_val.as.ptr]->opaque.ptr;
        if (!bv) { vm_push(vm, NIL_VAL); break; }
        int start = (int)as_number(start_val);
        int end = has_end ? (int)as_number(end_val) : bv->len;
        if (start < 0 || end < start || end > bv->len) {
            vm_raise_error_msg(vm, "bytevector-copy: index out of bounds");
            break;
        }
        VmBytevector* r = vm_bv_copy(&vm->heap.regions, bv, start, end);
        if (r) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_BYTEVECTOR, VAL_BYTEVECTOR, r); break; }
        vm_push(vm, NIL_VAL);
        break;
    }
    case 2205:   /* (bytevector-copy! to at from start) */
    case 2206: { /* (bytevector-copy! to at from start end) */
        int has_end = (fid == 2206);
        Value end_val = has_end ? vm_pop(vm) : NIL_VAL;
        Value start_val = vm_pop(vm), from_val = vm_pop(vm),
              at_val = vm_pop(vm), to_val = vm_pop(vm);
        if (!is_heap_type(vm, to_val, HEAP_BYTEVECTOR) ||
            !is_heap_type(vm, from_val, HEAP_BYTEVECTOR)) {
            vm_push(vm, NIL_VAL);
            break;
        }
        VmBytevector* to_bv = (VmBytevector*)vm->heap.objects[to_val.as.ptr]->opaque.ptr;
        VmBytevector* from_bv = (VmBytevector*)vm->heap.objects[from_val.as.ptr]->opaque.ptr;
        if (!to_bv || !from_bv) { vm_push(vm, NIL_VAL); break; }
        int at = (int)as_number(at_val);
        int start = (int)as_number(start_val);
        int end = has_end ? (int)as_number(end_val) : from_bv->len;
        if (start < 0 || end < start || end > from_bv->len ||
            at < 0 || at + (end - start) > to_bv->len) {
            vm_raise_error_msg(vm, "bytevector-copy!: index out of bounds");
            break;
        }
        vm_bv_copy_to(to_bv, at, from_bv, start, end);
        vm_push(vm, NIL_VAL);
        break;
    }
    case 686: { /* bytevector? */
        Value v = vm_pop(vm);
        int is_bv = (is_heap_type(vm, v, HEAP_BYTEVECTOR));
        vm_push(vm, BOOL_VAL(is_bv));
        break;
    }
    case 687: { /* bytevector-copy(bv) */
        Value bv_val = vm_pop(vm);
        if (is_heap_type(vm, bv_val, HEAP_BYTEVECTOR)) {
            VmBytevector* bv = (VmBytevector*)vm->heap.objects[bv_val.as.ptr]->opaque.ptr;
            VmBytevector* r = vm_bv_copy(&vm->heap.regions, bv, 0, bv->len);
            if (r) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_BYTEVECTOR, VAL_BYTEVECTOR, r); break; }
        }
        vm_push(vm, NIL_VAL);
        break;
    }
    case 688:   /* utf8->string(bv) */
    case 2217:  /* utf8->string(bv, start) */
    case 2218: { /* utf8->string(bv, start, end) */
        Value end_val = fid == 2218 ? vm_pop(vm) : NIL_VAL;
        Value start_val = fid != 688 ? vm_pop(vm) : INT_VAL(0);
        Value bv_val = vm_pop(vm);
        if (!is_heap_type(vm, bv_val, HEAP_BYTEVECTOR)) {
            vm_raise_error_msg(vm, "utf8->string: expected bytevector"); break;
        }
        VmBytevector* bv = (VmBytevector*)vm->heap.objects[bv_val.as.ptr]->opaque.ptr;
        if (!bv) { vm_raise_error_msg(vm, "utf8->string: expected bytevector"); break; }
        if (start_val.type != VAL_INT || (fid == 2218 && end_val.type != VAL_INT)) {
            vm_raise_error_msg(vm, "utf8->string: expected exact integer index"); break;
        }
        int64_t start = start_val.as.i;
        int64_t end = fid == 2218 ? end_val.as.i : bv->len;
        if (start < 0 || end < start || end > bv->len) {
            vm_raise_error_msg(vm, "utf8->string: index out of bounds"); break;
        }
        if (!vm_bv_utf8_is_valid(bv->data + start, (int)(end - start))) {
            vm_raise_error_msg(vm, "utf8->string: invalid UTF-8 sequence"); break;
        }
        VmString* s = vm_bv_utf8_to_string(&vm->heap.regions, bv, (int)start, (int)end);
        if (s) {
            int32_t ptr = heap_alloc(&vm->heap);
            if (ptr >= 0) {
                vm->heap.objects[ptr]->type = HEAP_STRING;
                vm->heap.objects[ptr]->opaque.ptr = s;
                vm_push(vm, (Value){.type = VAL_STRING, .as.ptr = ptr});
                break;
            }
        }
        vm_raise_error_msg(vm, "utf8->string: allocation failed");
        break;
    }
    case 689:   /* string->utf8(str) */
    case 2215:  /* string->utf8(str, start) */
    case 2216: { /* string->utf8(str, start, end) */
        Value end_val = fid == 2216 ? vm_pop(vm) : NIL_VAL;
        Value start_val = fid != 689 ? vm_pop(vm) : INT_VAL(0);
        Value str_val = vm_pop(vm);
        if (!is_heap_type(vm, str_val, HEAP_STRING)) {
            vm_raise_error_msg(vm, "string->utf8: expected string"); break;
        }
        VmString* s = (VmString*)vm->heap.objects[str_val.as.ptr]->opaque.ptr;
        if (!s) { vm_raise_error_msg(vm, "string->utf8: expected string"); break; }
        if (start_val.type != VAL_INT || (fid == 2216 && end_val.type != VAL_INT)) {
            vm_raise_error_msg(vm, "string->utf8: expected exact integer index"); break;
        }
        int64_t start = start_val.as.i;
        int64_t end = fid == 2216 ? end_val.as.i : s->char_len;
        if (start < 0 || end < start || end > s->char_len) {
            vm_raise_error_msg(vm, "string->utf8: index out of bounds"); break;
        }
        VmBytevector* bv = vm_bv_string_to_utf8(&vm->heap.regions, s, (int)start, (int)end);
        if (bv) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_BYTEVECTOR, VAL_BYTEVECTOR, bv); break; }
        vm_raise_error_msg(vm, "string->utf8: allocation failed");
        break;
    }

    /* ══════════════════════════════════════════════════════════════════════
     * Parameter Operations (700-705)
     * ══════════════════════════════════════════════════════════════════════ */
    case 700: { /* make-parameter(default, converter) */
        Value conv = vm_pop(vm), dflt = vm_pop(vm);
        /* R7RS: the converter is applied to the default during creation. */
        if (conv.type == VAL_CLOSURE) {
            dflt = vm_call_closure_from_native(vm, conv, &dflt, 1);
        }
        VmParameter* p = vm_param_make(&vm->heap.regions, &dflt, &conv);
        if (!p) { vm_push(vm, NIL_VAL); break; }
        VM_PUSH_HEAP_OPAQUE(vm, HEAP_PARAMETER, VAL_PARAMETER_OBJ, p);
        break;
    }
    case 701: { /* parameter-ref */
        Value p_val = vm_pop(vm);
        VmParameter* p = vm_parameter_from_value(vm, p_val);
        if (p) {
            Value value;
            vm_param_ref(p, &value);
            vm_push(vm, value);
        } else vm_push(vm, NIL_VAL);
        break;
    }
    case 702: { /* parameterize-push(param, converted-value) */
        Value val = vm_pop(vm), p_val = vm_pop(vm);
        VmParameter* p = vm_parameter_from_value(vm, p_val);
        if (!p) {
            vm->error = 1;
        } else if (vm->n_winds >=
                   (int)(sizeof(vm->wind_stack) / sizeof(vm->wind_stack[0]))) {
            fprintf(stderr, "ERROR: parameterize dynamic stack overflow\n");
            vm->error = 1;
        } else {
            vm_param_push(&vm->heap.regions, p, &val);
            if (vm_record_parameter_binding(vm, p_val)) {
                vm->wind_stack[vm->n_winds].before = NIL_VAL;
                vm->wind_stack[vm->n_winds].after = p_val;
                vm->n_winds++;
            } else {
                vm_param_pop(p);
            }
        }
        vm_push(vm, NIL_VAL);
        break;
    }
    case 703: { /* parameterize-pop(param) */
        Value p_val = vm_pop(vm);
        if (vm->n_winds > 0 &&
            vm->wind_stack[vm->n_winds - 1].after.type == p_val.type &&
            vm->wind_stack[vm->n_winds - 1].after.as.ptr == p_val.as.ptr) {
            vm->n_winds--;
            vm_pop_parameter_binding(vm, p_val);
        } else {
            /* A malformed bytecode stream must not silently leave a binding
             * active; retain the old direct cleanup behavior and flag it. */
            vm->error = 1;
            vm_pop_parameter_binding(vm, p_val);
        }
        vm_push(vm, NIL_VAL);
        break;
    }
    case 704: { /* parameter? */
        Value v = vm_pop(vm);
        int is_param = (is_heap_type(vm, v, HEAP_PARAMETER));
        vm_push(vm, BOOL_VAL(is_param));
        break;
    }
    case 705: { /* parameter-convert(param, value) */
        Value value = vm_pop(vm), p_val = vm_pop(vm);
        VmParameter* p = vm_parameter_from_value(vm, p_val);
        vm_push(vm, p ? vm_parameter_apply_converter(vm, p, value) : NIL_VAL);
        if (!p) vm->error = 1;
        break;
    }

    /* ══════════════════════════════════════════════════════════════════════
     * Error Operations (710-714)
     * ══════════════════════════════════════════════════════════════════════ */
    case 710: { /* error(type, message) */
        Value msg = vm_pop(vm), type = vm_pop(vm);
        (void)type; (void)msg;
        VmError* e = vm_error_make(&vm->heap.regions, "error", "runtime error", NULL, 0);
        if (!e) { vm_push(vm, NIL_VAL); break; }
        VM_PUSH_HEAP_OPAQUE(vm, HEAP_ERROR, VAL_ERROR_OBJ, e);
        break;
    }
    case 711: { /* error-message */
        Value e_val = vm_pop(vm);
        if (is_heap_type(vm, e_val, HEAP_ERROR)) {
            VmError* e = (VmError*)vm->heap.objects[e_val.as.ptr]->opaque.ptr;
            VmString* s = vm_string_from_cstr(&vm->heap.regions, e ? e->message : "");
            if (s) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, s); break; }
        }
        vm_push(vm, NIL_VAL);
        break;
    }
    case 712: { /* error-type */
        Value e_val = vm_pop(vm);
        if (is_heap_type(vm, e_val, HEAP_ERROR)) {
            VmError* e = (VmError*)vm->heap.objects[e_val.as.ptr]->opaque.ptr;
            VmString* s = vm_string_from_cstr(&vm->heap.regions, e ? e->type : "");
            if (s) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, s); break; }
        }
        vm_push(vm, NIL_VAL);
        break;
    }
    case 713: { /* error-irritants */
        Value e_val = vm_pop(vm);
        if (is_heap_type(vm, e_val, HEAP_ERROR)) {
            VmError* e = (VmError*)vm->heap.objects[e_val.as.ptr]->opaque.ptr;
            const void* raw = vm_error_value_irritants(e);
            if (raw) {
                Value irritants;
                memcpy(&irritants, raw, sizeof(irritants));
                vm_push(vm, irritants);
                break;
            }
        }
        vm_push(vm, NIL_VAL);
        break;
    }
    case 714: { /* error? */
        Value v = vm_pop(vm);
        int is_err = (is_heap_type(vm, v, HEAP_ERROR));
        vm_push(vm, BOOL_VAL(is_err));
        break;
    }

    /* ══════════════════════════════════════════════════════════════════════
     * High-level AD: gradient, jacobian, hessian, divergence, curl,
     *                laplacian, directional-derivative (750-756)
     *
     * Architecture:
     *   Forward-mode AD via dual numbers (VmDual). For multi-variable
     *   functions f(x1,...,xn), we perform N forward passes, each seeding
     *   one variable with tangent=1 and the rest with tangent=0. The
     *   tangent of the result gives the partial derivative ∂f/∂xi.
     *
     *   The scalar Hessian takes an order-two Taylor coefficient. Vector
     *   Hessians take mixed coefficients from nested Taylor levels or
     *   hyper-dual directions according to the carrier and closure arity.
     *
     * Helper: vm_ad_make_dual_val — allocate a dual on the heap, return Value
     * Helper: vm_ad_extract_point — read point from scalar/list/tensor
     * Helper: vm_ad_partial — compute ∂f/∂xi at a multi-variable point
     * Helper: vm_ad_eval_component — call f, extract i-th output component
     * ══════════════════════════════════════════════════════════════════════ */


    /* --- Helper: create a dual number Value on the heap --- */
#define VM_AD_MAKE_DUAL(vm, primal_val, tangent_val, out_val) do { \
    VmDual* _d = vm_dual_new(&(vm)->heap.regions, (primal_val), (tangent_val)); \
    if (!_d) { (out_val) = FLOAT_VAL(0); break; } \
    int32_t _dp = heap_alloc(&(vm)->heap); \
    if (_dp < 0) { (vm)->error = 1; (out_val) = FLOAT_VAL(0); break; } \
    (vm)->heap.objects[_dp]->type = HEAP_DUAL; \
    (vm)->heap.objects[_dp]->opaque.ptr = _d; \
    (out_val) = (Value){.type = VAL_DUAL, .as.ptr = _dp}; \
} while(0)

    case 750: { /* %gradient-direct(f, point): exact forward-mode gradient.
                 *
                 * Arity-resolved to mirror the native codegen path exactly:
                 *   - scalar point           → f'(x), a bare scalar
                 *   - collection, arity == 1 → f takes the whole point as ONE
                 *     vector argument; N dual passes each seed one component
                 *     (a vector of dual elements), read via vref inside f
                 *   - collection, arity != 1 → f takes N scalar arguments; N
                 *     dual passes spread the components into N scalar duals
                 * Returns a Scheme vector `#(∂f/∂x1 …)` (matching native's
                 * `#(...)`).  Forward-mode dual arithmetic is what the native
                 * `-r` path uses for a multi-argument scalar loss, so the two
                 * agree to the last bit; the higher-level currying/spread
                 * wrapper (`gradient` in the prelude) routes every surface
                 * form through this single primitive. */
        Value x_val = vm_pop(vm), f_val = vm_pop(vm);
        vm_push(vm, vm_gradient_compute(vm, f_val, x_val));
        break;
    }

    case 751: { /* jacobian(f, point) -> #(#(dF0/dx0 ...) ...), m rows of n.
                 * ADR-0027: every column is a forward pass of its own (seed
                 * one coordinate, read the derivative of every output), a
                 * level over the components' carriers, so the operator nests
                 * inside and around every other pass and returns the same
                 * row-vector matrix as native. A scalar-valued function is an
                 * error, as on native (use gradient). */
        Value x_val = vm_pop(vm), f_val = vm_pop(vm);
        int64_t point_n = 0;
        int is_collection = 0;
        (void)vm_ad_extract_point(vm, x_val, &point_n, &is_collection);
        int n = (int)point_n;
        if (n <= 0) { vm_push(vm, FLOAT_VAL(0)); break; }
        Value* comps = vm_ad_point_values(vm, x_val, n);
        if (!comps) break;
        int arity = is_collection ? vm_closure_arity(vm, f_val) : -1;
        Value J = vm_ad_level_jacobian(vm, f_val, comps, n, arity);
        if (!vm->error) vm_push(vm, J);
        break;
    }

    case 752: { /* hessian */
#define VM_HD_MAKE(vm, fv, f1v, f2v, f12v, out) do { \
    VmHyperDual* _h = vm_hd_make(&(vm)->heap.regions, (fv), (f1v), (f2v), (f12v)); \
    if (!_h) { (out) = FLOAT_VAL(0); break; } \
    int32_t _hp = heap_alloc(&(vm)->heap); \
    if (_hp < 0) { (vm)->error = 1; (out) = FLOAT_VAL(0); break; } \
    (vm)->heap.objects[_hp]->type = HEAP_HYPER_DUAL; \
    (vm)->heap.objects[_hp]->opaque.ptr = _h; \
    (out) = (Value){.type = VAL_HYPER_DUAL, .as.ptr = _hp}; \
} while(0)
        Value x_val = vm_pop(vm), f_val = vm_pop(vm);

        /* Point extraction is sized by the point (see vm_ad_extract_point):
         * list, vector, tensor of any rank or scalar, with no arity ceiling. */
        int64_t point_n = 0;
        int is_collection = 0;
        double* point = vm_ad_extract_point(vm, x_val, &point_n, &is_collection);
        int n = point ? (int)point_n : 0;

        if (n == 0) { vm_push(vm, FLOAT_VAL(0)); break; }

        if (!is_collection) {
            /* Scalar Hessian is the shared order-two Taylor derivative.
             * Preserve the original exact seed and any outer carrier. */
            Value result = vm_taylor_pass(vm, f_val, x_val, 2, 0);
            if (!vm->error) vm_push(vm, result);
        } else if (vm_ad_vector_op_nested(vm, vm_ad_point_values(vm, x_val, n), n)) {
            /* ADR-0027: nested, every entry is a pair of levels. */
            Value H = vm_ad_level_hessian(vm, f_val, vm_ad_point_values(vm, x_val, n), n,
                                          vm_closure_arity(vm, f_val));
            if (!vm->error) vm_push(vm, H);
        } else {
            /* Multi-variable Hessian via hyper-dual: H[i][j] = ∂²f/∂xᵢ∂xⱼ
             * Seed xₖ = (point[k], δₖᵢ, δₖⱼ, 0) → result.f12 = H[i][j] */
            double* hess_data = (double*)vm_alloc(&vm->heap.regions,
                                                   (size_t)(n * n) * sizeof(double));
            if (!hess_data) { vm_push(vm, NIL_VAL); break; }

            Value* args = vm_ad_arg_slots(vm, n);
            if (!args) { vm_push(vm, NIL_VAL); break; }
            for (int i = 0; i < n; i++) {
                for (int j = i; j < n; j++) {
                    Value r;
                    uint64_t hess_e1 = 0, hess_e2 = 0;
                    if (vm_closure_arity(vm, f_val) == 1) {
                        /* A unary collection loss receives one vector, just
                         * like gradient. Two nested order-1 levels carry the
                         * two directions (ADR-0027): x_k = p_k + d_ki t1 +
                         * d_kj t2, and H_ij is the t2-coefficient of the
                         * t1-coefficient of the result. */
                        uint64_t e1 = vm_dual_next_taylor_epoch();
                        uint64_t e2 = vm_dual_next_taylor_epoch();
                        for (int k = 0; k < n; k++) {
                            VmDual* x = vm_dual_constant(&vm->heap.regions, point[k], NULL);
                            if (x && k == i) x = vm_dual_level_seed(&vm->heap.regions, x, 1, e1);
                            if (x && k == j) x = vm_dual_level_seed(&vm->heap.regions, x, 1, e2);
                            if (!x) { vm_raise_error_msg(vm, "hessian: allocation failed"); break; }
                            args[k] = vm_make_taylor_val(vm, x);
                        }
                        hess_e1 = e1; hess_e2 = e2;
                        VmVector* vector = (VmVector*)vm_alloc(&vm->heap.regions, sizeof(VmVector));
                        int32_t slot = heap_alloc(&vm->heap);
                        if (!vector || slot < 0) { vm_raise_error_msg(vm, "hessian: allocation failed"); break; }
                        vector->len = n; vector->cap = n; vector->items = args;
                        vm->heap.objects[slot]->type = HEAP_VECTOR;
                        vm->heap.objects[slot]->opaque.ptr = vector;
                        Value arg = {.type = VAL_VECTOR, .as.ptr = slot};
                        r = vm_ad_call_closure(vm, f_val, &arg, 1);
                    } else {
                        for (int k = 0; k < n; k++) {
                            VM_HD_MAKE(vm, point[k], (k==i)?1.0:0.0, (k==j)?1.0:0.0, 0.0, args[k]);
                        }
                        r = vm_ad_call_closure(vm, f_val, args, n);
                    }
                    double h_ij = 0.0;
                    if (r.type == VAL_HYPER_DUAL && r.as.ptr >= 0) {
                        VmHyperDual* rh = (VmHyperDual*)vm->heap.objects[r.as.ptr]->opaque.ptr;
                        if (rh) h_ij = rh->f12;
                    }
                    if (r.type == VAL_DUAL && r.as.ptr >= 0 && hess_e2) {
                        VmDual* rd = (VmDual*)vm->heap.objects[r.as.ptr]->opaque.ptr;
                        VmDual* c2 = vm_dual_level_coefficient(&vm->heap.regions, rd, hess_e2, 1);
                        VmDual* c12 = c2 ? vm_dual_level_coefficient(&vm->heap.regions, c2, hess_e1, 1) : NULL;
                        if (c12) h_ij = c12->primal;
                    }
                    hess_data[i * n + j] = h_ij;
                    hess_data[j * n + i] = h_ij;
                }
            }

            int64_t shape[2] = { n, n };
            VmTensor* t = vm_tensor_from_data(&vm->heap.regions, hess_data, shape, 2);
            if (t) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_TENSOR, VAL_TENSOR, t); }
            else { vm_push(vm, NIL_VAL); }
        }
#undef VM_HD_MAKE
        break;
    }

    case 753: { /* divergence(F, point) → scalar
                 * div(F) = ∂F1/∂x1 + ∂F2/∂x2 + ... + ∂Fn/∂xn
                 * F: R^n → R^n (vector field), point: list or tensor */
        Value x_val = vm_pop(vm), f_val = vm_pop(vm);
        {
            int64_t np = 0; int coll = 0;
            (void)vm_ad_extract_point(vm, x_val, &np, &coll);
            Value* comps = np > 0 ? vm_ad_point_values(vm, x_val, np) : NULL;
            if (comps && vm_ad_vector_op_nested(vm, comps, (int)np)) {
                Value d = vm_ad_level_divergence(vm, f_val, comps, (int)np,
                                                 coll ? vm_closure_arity(vm, f_val) : -1);
                if (!vm->error) vm_push(vm, d);
                break;
            }
        }

        /* Point extraction is sized by the point (see vm_ad_extract_point):
         * list, vector, tensor of any rank or scalar, with no arity ceiling. */
        int64_t point_n = 0;
        double* point = vm_ad_extract_point(vm, x_val, &point_n, NULL);
        int n = point ? (int)point_n : 0;

        if (n == 0) { vm_push(vm, FLOAT_VAL(0)); break; }

        /* Sum of ∂Fi/∂xi: for each i, seed variable i, read the tangent of
         * output component i. EXACT — one forward dual pass per variable, no
         * step size anywhere. Every per-pass buffer is allocated once at the
         * point's arity. */
        double div = 0;
        Value* args = vm_ad_arg_slots(vm, n);
        if (!args) { vm_push(vm, FLOAT_VAL(0)); break; }
        int div_ok = 1;
        /* LE-12: arity-resolved, same rule as gradient and curl — the
         * documented field is arity-1 and could not be called here before. */
        int div_arity = vm_closure_arity(vm, f_val);
        for (int i = 0; i < n; i++) {
            Value result;
            if (div_arity == 1) {
                Value arg = vm_ad_make_dual_vector(vm, point, n, i);
                if (vm->error) { div_ok = 0; break; }
                result = vm_ad_call_closure(vm, f_val, &arg, 1);
            } else {
                for (int j = 0; j < n; j++) {
                    VM_AD_MAKE_DUAL(vm, point[j], (j == i) ? 1.0 : 0.0, args[j]);
                }
                result = vm_ad_call_closure(vm, f_val, args, n);
            }
            double partial = 0.0;
            if (!vm_ad_field_component_tangent(vm, result, i, &partial)) {
                vm_ad_raise_tensor_field_unsupported(vm, "divergence");
                div_ok = 0;
                break;
            }
            div += partial;
        }
        if (!div_ok) break;
        vm_push(vm, FLOAT_VAL(div));
        break;
    }

    case 754: { /* curl(F, point) → 3D vector
                 * curl(F) = (∂F3/∂y - ∂F2/∂z, ∂F1/∂z - ∂F3/∂x, ∂F2/∂x - ∂F1/∂y)
                 * F: R^3 → R^3, point must have exactly 3 components */
        Value x_val = vm_pop(vm), f_val = vm_pop(vm);
        {
            int64_t np = 0; int coll = 0;
            (void)vm_ad_extract_point(vm, x_val, &np, &coll);
            Value* comps = np >= 2 ? vm_ad_point_values(vm, x_val, np) : NULL;
            if (comps && vm_ad_vector_op_nested(vm, comps, (int)np)) {
                Value c = vm_ad_level_curl(vm, f_val, comps, (int)np, vm_closure_arity(vm, f_val));
                if (!vm->error) vm_push(vm, c);
                break;
            }
        }

        /* LE-12: use the SHARED point extractor every sibling operator uses.
         * Curl had its own inline block that recognized only VAL_PAIR and
         * VAL_TENSOR, so a genuine VAL_VECTOR point — which is what both
         * `(vector 1.0 2.0 3.0)` and the reader literal `#(1.0 2.0 3.0)`
         * evaluate to (vm_compiler.c's "vector" form emits OP_VEC_CREATE, NOT
         * a tensor) — matched neither branch, left n at 0, and fell into the
         * `n != 3` arm to return a silent `()`. Both of those point forms are
         * documented as accepted (docs/reference/ad/operators.md's accepted-
         * point-types table) and both appear in the existing test corpus. */
        int64_t curl_point_n = 0;
        double* curl_pt = vm_ad_extract_point(vm, x_val, &curl_point_n, NULL);
        int n = curl_pt ? (int)curl_point_n : 0;

        /* n >= 2 mirrors the native operator, which admits the generalized
         * exterior derivative for n != 3 ("Works for n>=2 (differential
         * 2-forms)", docs/API_REFERENCE.md). A 2-D field is embedded in
         * 3-space as F3 == 0 with no z-dependence: every partial naming index
         * 2 is exactly zero, so the Jacobian rows/columns that do not exist
         * stay zero and curl reduces to (0, 0, dF2/dx - dF1/dy) — the same
         * value the native path now produces. */
        if (n < 2) {
            vm_push(vm, NIL_VAL);
            break;
        }
        int curl_nc = n < 3 ? n : 3;
        double point[3] = { 0.0, 0.0, 0.0 };
        for (int i = 0; i < curl_nc; i++) point[i] = curl_pt[i];

        /* Compute the 3×3 Jacobian by EXACT forward-mode AD:
         *   J[i][j] = ∂Fi/∂xj
         *   curl    = (J[2][1] - J[1][2], J[0][2] - J[2][0], J[1][0] - J[0][1])
         *
         * One dual pass per input variable j, seeding xj with tangent 1 and
         * the other two with 0; the tangent of output component i is J[i][j].
         * Three closure calls total, against the six a central difference
         * needed — and every entry is the derivative rather than a quotient
         * of nearby values. On a gradient field this now returns exactly
         * #(0 0 0) where the difference quotient returned
         * #(1.1102230246251565e-09 -3.3306690738754696e-09 0). */
        /* Zero-initialized so that for a 2-D field every entry naming index 2 —
         * the row F3 and the column d/dz, neither of which exists — is already
         * the exact 0.0 the embedding gives it, with no read past the point. */
        double jac[3][3] = {{0}};
        int curl_ok = 1;

        /* LE-12: resolve the field's ARITY, by the same rule the gradient path
         * uses. The DOCUMENTED field shape is arity-1 — `(lambda (v) (vector
         * (vref v 1) …))` in every worked example in every doc file — and this
         * operator could not call one at all: it spread the point into three
         * scalar arguments unconditionally, so the documented program was an
         * arity error on the VM while the native compiler accepted only the
         * arity-1 form and rejected the spread. Both engines now accept both,
         * and pick between them the same way. */
        int curl_arity = vm_closure_arity(vm, f_val);

        for (int j = 0; j < curl_nc && curl_ok; j++) {
            Value args[3];
            Value result;
            if (curl_arity == 1) {
                Value arg = vm_ad_make_dual_vector(vm, point, curl_nc, j);
                if (vm->error) { curl_ok = 0; break; }
                result = vm_ad_call_closure(vm, f_val, &arg, 1);
            } else {
                for (int k = 0; k < curl_nc; k++) {
                    VM_AD_MAKE_DUAL(vm, point[k], (k == j) ? 1.0 : 0.0, args[k]);
                }
                result = vm_ad_call_closure(vm, f_val, args, curl_nc);
            }

            for (int i = 0; i < curl_nc; i++) {
                double partial = 0.0;
                if (!vm_ad_field_component_tangent(vm, result, i, &partial)) {
                    vm_ad_raise_tensor_field_unsupported(vm, "curl");
                    curl_ok = 0;
                    break;
                }
                jac[i][j] = partial;
            }
        }
        if (!curl_ok) break;

        /* curl = (∂F3/∂y - ∂F2/∂z, ∂F1/∂z - ∂F3/∂x, ∂F2/∂x - ∂F1/∂y) */
        double curl_data[3] = {
            jac[2][1] - jac[1][2],  /* ∂F3/∂y - ∂F2/∂z */
            jac[0][2] - jac[2][0],  /* ∂F1/∂z - ∂F3/∂x */
            jac[1][0] - jac[0][1]   /* ∂F2/∂x - ∂F1/∂y */
        };
        int64_t shape[1] = { 3 };
        VmTensor* t = vm_tensor_from_data(&vm->heap.regions, curl_data, shape, 1);
        if (t) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_TENSOR, VAL_TENSOR, t); }
        else { vm_push(vm, NIL_VAL); }
        break;
    }

    case 755: { /* laplacian(f, point) → scalar
                 * ∇²f = ∂²f/∂x1² + ∂²f/∂x2² + … + ∂²f/∂xn²
                 *     = trace of the Hessian matrix
                 *
                 * Exact via hyper-dual numbers — NO finite differences.
                 * For each i, seed xi with (value, 1, 1, 0) and every
                 * other xk with (value, 0, 0, 0); the returned
                 * hyper-dual's f12 component is ∂²f/∂xi². Sum over i. */
#define VM_HD_MAKE_L(vm, fv, f1v, f2v, f12v, out) do { \
    VmHyperDual* _h = vm_hd_make(&(vm)->heap.regions, (fv), (f1v), (f2v), (f12v)); \
    if (!_h) { (out) = FLOAT_VAL(0); break; } \
    int32_t _hp = heap_alloc(&(vm)->heap); \
    if (_hp < 0) { (vm)->error = 1; (out) = FLOAT_VAL(0); break; } \
    (vm)->heap.objects[_hp]->type = HEAP_HYPER_DUAL; \
    (vm)->heap.objects[_hp]->opaque.ptr = _h; \
    (out) = (Value){.type = VAL_HYPER_DUAL, .as.ptr = _hp}; \
} while(0)
        Value x_val = vm_pop(vm), f_val = vm_pop(vm);
        {
            int64_t np = 0; int coll = 0;
            (void)vm_ad_extract_point(vm, x_val, &np, &coll);
            Value* comps = np > 0 ? vm_ad_point_values(vm, x_val, np) : NULL;
            if (comps && vm_ad_vector_op_nested(vm, comps, (int)np)) {
                Value l = vm_ad_level_laplacian(vm, f_val, comps, (int)np,
                                                coll ? vm_closure_arity(vm, f_val) : -1);
                if (!vm->error) vm_push(vm, l);
                break;
            }
        }

        /* Point extraction is sized by the point (see vm_ad_extract_point):
         * list, vector, tensor of any rank or scalar, with no arity ceiling. */
        int64_t point_n = 0;
        double* point = vm_ad_extract_point(vm, x_val, &point_n, NULL);
        int n = point ? (int)point_n : 0;

        if (n == 0) { vm_push(vm, FLOAT_VAL(0)); break; }

        double laplacian = 0;
        Value* args = vm_ad_arg_slots(vm, n);
        if (!args) { vm_push(vm, FLOAT_VAL(0)); break; }
        for (int i = 0; i < n; i++) {
            for (int k = 0; k < n; k++) {
                VM_HD_MAKE_L(vm, point[k],
                             (k == i) ? 1.0 : 0.0,
                             (k == i) ? 1.0 : 0.0,
                             0.0,
                             args[k]);
            }
            /* LE-12: an arity-1 field receives the point as one vector. */
            Value r = vm_ad_call_components(vm, f_val, args, n,
                                            vm_closure_arity(vm, f_val) == 1 &&
                                            (x_val.type == VAL_VECTOR || x_val.type == VAL_PAIR ||
                                             x_val.type == VAL_TENSOR) ? 1 : -1);
            if (r.type == VAL_HYPER_DUAL && r.as.ptr >= 0) {
                VmHyperDual* rh = (VmHyperDual*)vm->heap.objects[r.as.ptr]->opaque.ptr;
                if (rh) laplacian += rh->f12;
            }
        }
#undef VM_HD_MAKE_L

        vm_push(vm, FLOAT_VAL(laplacian));
        break;
    }

    case 756: { /* directional-derivative(f, point, direction) → scalar
                 * D_v(f) = ∇f · v = Σ (∂f/∂xi * vi)
                 * Uses a single forward pass with tangent = direction vector */
        Value dir_val = vm_pop(vm), x_val = vm_pop(vm), f_val = vm_pop(vm);
        {
            int64_t np = 0, nd = 0; int coll = 0;
            (void)vm_ad_extract_point(vm, x_val, &np, &coll);
            (void)vm_ad_extract_point(vm, dir_val, &nd, NULL);
            Value* comps = np > 0 && nd == np ? vm_ad_point_values(vm, x_val, np) : NULL;
            Value* dirs = comps ? vm_ad_point_values(vm, dir_val, nd) : NULL;
            if (comps && dirs && (vm_ad_vector_op_nested(vm, comps, (int)np) ||
                                  vm_ad_values_carry(dirs, (int)nd))) {
                Value d = vm_ad_level_directional(vm, f_val, comps, dirs, (int)np,
                                                  coll ? vm_closure_arity(vm, f_val) : -1);
                if (!vm->error) vm_push(vm, d);
                break;
            }
        }

        /* Both the point and the direction are extracted at their true
         * lengths (see vm_ad_extract_point); a mismatch is still rejected
         * below, but neither side is ever silently clipped to fit. */
        int64_t point_n = 0, dir_n = 0;
        double* point = vm_ad_extract_point(vm, x_val, &point_n, NULL);
        double* dir = vm_ad_extract_point(vm, dir_val, &dir_n, NULL);
        int n = point ? (int)point_n : 0;
        int nd = dir ? (int)dir_n : 0;

        if (n == 0 || nd != n) {
            vm_push(vm, FLOAT_VAL(0));
            break;
        }

        /* Single forward pass: seed tangent = direction vector
         * D_v(f)(x) = Σ vi * ∂f/∂xi = tangent when all tangents are vi
         * This is the efficient approach — one pass instead of n+1 */
        Value* args = vm_ad_arg_slots(vm, n);
        if (!args) { vm_push(vm, FLOAT_VAL(0)); break; }
        for (int j = 0; j < n; j++) {
            VM_AD_MAKE_DUAL(vm, point[j], dir[j], args[j]);
        }
        Value result = vm_ad_call_closure(vm, f_val, args, n);
        if (result.type == VAL_DUAL && result.as.ptr >= 0) {
            VmDual* rd = (VmDual*)vm->heap.objects[result.as.ptr]->opaque.ptr;
            vm_push(vm, FLOAT_VAL(rd ? rd->tangent : 0));
        } else {
            vm_push(vm, FLOAT_VAL(0));
        }
        break;
    }

    case 757: case 758: { /* taylor / derivative-n (VM Taylor carrier) */
        Value order_val = vm_pop(vm), point_val = vm_pop(vm), f_val = vm_pop(vm);
        double order_d = as_number_vm(vm, order_val);
        if (order_d < 0.0 || order_d != floor(order_d) || order_d > 4096.0) {
            vm_raise_error_msg(vm,
                "taylor/derivative-n: order must be an integer in the range 0..4096");
            break;
        }
        uint32_t order = (uint32_t)order_d;
        Value result = vm_taylor_pass(vm, f_val, point_val, order, fid == 757);
        if (!vm->error) vm_push(vm, result);
        break;
    }

#undef VM_AD_MAKE_DUAL


    /* ══════════════════════════════════════════════════════════════════════
     * VM native-call handlers, including code historically shared with the retired compiler
     * ══════════════════════════════════════════════════════════════════════ */

    case 100: /* build-string-from-packed: TOS has packed chars, below that length */
    case 101: { /* build-symbol-from-packed: same payload, distinct Scheme type */
        /* Stack: [len, pack0, pack1, ..., packN-1] where N = (len+7)/8 */
        /* Peek down to find the length */
        int n_packs_guess = 0;
        int slen = 0;
        int found_nonzero_length = 0;
        int found_zero_length = 0;
        /* The compiler pushes: CONST(len), CONST(pack0), ..., CONST(packN-1), NATIVE_CALL 100 */
        /* So TOS-N = len, TOS-(N-1) through TOS-0 = packs, where N = (len+7)/8 */
        /* We need to scan backwards from TOS to find the length */
        for (int try_n = 0; try_n <= vm->sp; try_n++) {
            int len_pos = vm->sp - try_n - 1;
            if (len_pos >= 0 && vm->stack[len_pos].type == VAL_INT) {
                int candidate = (int)vm->stack[len_pos].as.i;
                int expected_packs = candidate >= 0 &&
                    candidate <= VM_READER_MAX_TOKEN ? (candidate + 7) / 8 : -1;
                /* A zero-filled pack is also a valid candidate length of 0.
                 * Prefer the nearest positive-length match, which is the
                 * actual call's length for legacy ESKB, and only use a zero
                 * length when no positive match exists. New bytecode carries
                 * the exact count in its reserved fid and does not use this
                 * compatibility heuristic. */
                if (expected_packs == try_n && candidate == 0 && try_n == 0) {
                    found_zero_length = 1;
                } else if (expected_packs == try_n && !found_nonzero_length) {
                    slen = candidate;
                    n_packs_guess = try_n;
                    found_nonzero_length = 1;
                }
            }
        }
        if (!found_nonzero_length && !found_zero_length) {
            vm->error = 1;
            vm_push(vm, NIL_VAL);
            break;
        }
        char* buf = (char*)malloc((size_t)slen + 1);
        if (!buf) {
            vm->error = 1;
            vm_push(vm, NIL_VAL);
            break;
        }
        for (int p = n_packs_guess - 1; p >= 0; p--) {
            Value pack_v = vm_pop(vm);
            int64_t pack = pack_v.as.i;
            for (int b = 0; b < 8 && p * 8 + b < slen; b++)
                buf[p * 8 + b] = (char)((pack >> (b * 8)) & 0xFF);
        }
        vm_pop(vm); /* pop length */
        buf[slen] = 0;
        if (fid == 101) {
            int cache_hit = 0;
            for (int i = 0; i < 64; i++) {
                VmSymbolCacheEntry* cached = &vm->symbol_cache[i];
                if (cached->active && cached->len == slen &&
                    memcmp(cached->text, buf, (size_t)slen) == 0) {
                    vm_push(vm, (Value){.type = VAL_SYMBOL, .as.ptr = cached->ptr});
                    cache_hit = 1;
                    break;
                }
            }
            if (cache_hit) { free(buf); break; }
        }
        VmString* s = vm_string_new(&vm->heap.regions, buf, slen);
        if (s) {
            int32_t ptr = heap_alloc(&vm->heap);
            if (ptr >= 0) {
                vm->heap.objects[ptr]->type = HEAP_STRING;
                vm->heap.objects[ptr]->opaque.ptr = s;
                vm_push(vm, (Value){.type = fid == 101 ? VAL_SYMBOL : VAL_STRING,
                                    .as.ptr = ptr});
                if (fid == 101 && slen < (int)sizeof(vm->symbol_cache[0].text) && vm->heap.regions.depth == 0) {
                    for (int i = 0; i < 64; i++) {
                        VmSymbolCacheEntry* cached = &vm->symbol_cache[i];
                        if (!cached->active) {
                            cached->active = 1;
                            cached->ptr = ptr;
                            cached->len = slen;
                            memcpy(cached->text, buf, (size_t)slen + 1);
                            break;
                        }
                    }
                }
                free(buf);
                break;
            }
        }
        free(buf);
        vm_push(vm, NIL_VAL);
        break;
    }

    case 131: { /* letrec_patch_upvalue(closure, upvalue_index, slot) — snapshot
                 * ONE upvalue of a letrec-bound closure from the CURRENT value
                 * of its sibling binding's stack slot.
                 *
                 * Formerly open_upvalues(closure, count, base_slot): it wrote
                 * closure.upvalues[i] = stack[base+i] for i in [0, min(n_upvalues,
                 * count)), i.e. it assumed a closure's j-th upvalue always
                 * corresponds to the j-th letrec binding in declaration order.
                 * That is only true when a closure captures every sibling
                 * binding, in order, starting from the first. A closure that
                 * captures a SUBSET of the siblings — e.g. `is-even?`, which
                 * captures only `is-odd?` (binding index 1) as its lone
                 * upvalue (index 0) — got patched from binding index 0's slot
                 * instead: `is-even?`'s call to `is-odd?` silently resolved to
                 * `is-even?` itself. The compiler already knows, per upvalue,
                 * exactly which enclosing slot it must read (func.upvalues[i]
                 * .enclosing_slot); this call now takes that index and slot
                 * explicitly instead of reconstructing them positionally. See
                 * compile_form_lambda_2()/compile_form_lambda()'s letrec-range
                 * patch loop in vm_compiler.c.
                 *
                 * A VALUE snapshot (not an open/live stack-slot alias, unlike
                 * native call 151) is used deliberately: a letrec-bound
                 * closure can escape its defining frame (be returned, stored,
                 * etc.), and an open alias into that frame's stack slot would
                 * dangle once the frame is popped and its slots reused. */
        Value slot_v = vm_pop(vm), idx_v = vm_pop(vm), cl_val = vm_pop(vm);
        if (cl_val.type == VAL_CLOSURE) {
            HeapObject* cl = vm->heap.objects[cl_val.as.ptr];
            int idx = (int)as_number(idx_v);
            int slot = (int)as_number(slot_v);
            int absolute_slot = vm->fp + slot;
            if (idx >= 0 && idx < cl->closure.n_upvalues &&
                absolute_slot >= 0 && absolute_slot < vm->sp)
                cl->closure.upvalues[idx] = vm->stack[absolute_slot];
        }
        vm_push(vm, NIL_VAL);
        break;
    }

    case VM_NATIVE_MATCH_LITERAL: {
        /* A literal pattern matches a value equal to it: equal?, which
         * compares numbers, characters, booleans and symbols by eqv? and
         * strings and quoted compound data by structure. Native match uses
         * the same rule through the runtime equal? routine. */
        Value literal = vm_pop(vm), subject = vm_pop(vm);
        vm_push(vm, BOOL_VAL(vm_deep_equal(vm, subject, literal)));
        break;
    }
    case 133: { /* eq?: identity equality */
        Value b = vm_pop(vm), a = vm_pop(vm);
        vm_push(vm, BOOL_VAL(vm_identity_equal(vm, a, b)));
        break;
    }

    case 134: { /* equal?: deep structural equality (pairs, vectors, strings, numbers) */
        Value b = vm_pop(vm), a = vm_pop(vm);
        vm_push(vm, BOOL_VAL(vm_deep_equal(vm, a, b)));
        break;
    }

    /* The first-class procedures + - * / (and the variadic prelude folds over
     * them). They run the opcode implementation itself, so a first-class `+`
     * and an inline `+` cannot disagree about any operand type (SW-183). */
    case 142: vm_op_arith(vm, '+'); break; /* add2 */
    case 143: vm_op_arith(vm, '-'); break; /* sub2 */
    case 144: vm_op_arith(vm, '*'); break; /* mul2 */
    case 145: vm_op_arith(vm, '/'); break; /* div2 */

    case 146: { Value b = vm_pop(vm), a = vm_pop(vm); if (vm_either_ad_carrier(a,b)) { vm_push(vm, BOOL_VAL(as_number_vm(vm,a) <  as_number_vm(vm,b))); break; } if (vm_either_exact_wide(a,b)) { vm_push(vm, BOOL_VAL(vm_bignum_compare_vals(vm,a,b) <  0)); break; } vm_push(vm, BOOL_VAL(as_number_vm(vm,a) < as_number_vm(vm,b))); break; }  /* < */
    case 147: { Value b = vm_pop(vm), a = vm_pop(vm); if (vm_either_ad_carrier(a,b)) { vm_push(vm, BOOL_VAL(as_number_vm(vm,a) >  as_number_vm(vm,b))); break; } if (vm_either_exact_wide(a,b)) { vm_push(vm, BOOL_VAL(vm_bignum_compare_vals(vm,a,b) >  0)); break; } vm_push(vm, BOOL_VAL(as_number_vm(vm,a) > as_number_vm(vm,b))); break; }  /* > */
    case 148: { Value b = vm_pop(vm), a = vm_pop(vm); if (vm_either_ad_carrier(a,b)) { vm_push(vm, BOOL_VAL(as_number_vm(vm,a) <= as_number_vm(vm,b))); break; } if (vm_either_exact_wide(a,b)) { vm_push(vm, BOOL_VAL(vm_bignum_compare_vals(vm,a,b) <= 0)); break; } vm_push(vm, BOOL_VAL(as_number_vm(vm,a) <= as_number_vm(vm,b))); break; } /* <= */
    case 149: { Value b = vm_pop(vm), a = vm_pop(vm); if (vm_either_ad_carrier(a,b)) { vm_push(vm, BOOL_VAL(as_number_vm(vm,a) >= as_number_vm(vm,b))); break; } if (vm_either_exact_wide(a,b)) { vm_push(vm, BOOL_VAL(vm_bignum_compare_vals(vm,a,b) >= 0)); break; } vm_push(vm, BOOL_VAL(as_number_vm(vm,a) >= as_number_vm(vm,b))); break; } /* >= */
    case 150: { Value b = vm_pop(vm), a = vm_pop(vm); if (vm_either_ad_carrier(a,b)) { vm_push(vm, BOOL_VAL(as_number_vm(vm,a) == as_number_vm(vm,b))); break; } if (vm_either_exact_wide(a,b)) { vm_push(vm, BOOL_VAL(vm_bignum_compare_vals(vm,a,b) == 0)); break; } vm_push(vm, BOOL_VAL(as_number_vm(vm,a) == as_number_vm(vm,b))); break; } /* = */

    /* Core operations as first-class native functions (IDs 200-226) */
    case 200: { Value a = vm_pop(vm); /* car */
        if (a.type == VAL_PAIR) { HeapObject* o = vm->heap.objects[a.as.ptr];
            if (vm->sp >= 0 && vm->sp < STACK_SIZE)
                vm->ad_node_map[vm->sp] = vm->active_tape
                    ? heap_ad_pair_field_node(&vm->heap, a.as.ptr, vm->ad_tape_generation, 0) : -1;
            vm_push(vm, o->cons.car); }
        else { fprintf(stderr, "CAR on non-pair\n"); vm_push(vm, NIL_VAL); } break; }
    case 201: { Value a = vm_pop(vm); /* cdr */
        if (a.type == VAL_PAIR) { HeapObject* o = vm->heap.objects[a.as.ptr];
            if (vm->sp >= 0 && vm->sp < STACK_SIZE)
                vm->ad_node_map[vm->sp] = vm->active_tape
                    ? heap_ad_pair_field_node(&vm->heap, a.as.ptr, vm->ad_tape_generation, 1) : -1;
            vm_push(vm, o->cons.cdr); }
        else { fprintf(stderr, "CDR on non-pair\n"); vm_push(vm, NIL_VAL); } break; }
    /* Native calls push arguments left-to-right, so unlike OP_CONS the cdr
     * is on top and the car is one slot below it. */
    case 202: { int car_node = vm->active_tape ? vm->ad_node_map[vm->sp - 2] : -1;
        int cdr_node = vm->active_tape ? vm->ad_node_map[vm->sp - 1] : -1;
        Value b = vm_pop(vm), a = vm_pop(vm); /* cons */
        int32_t p = heap_alloc(&vm->heap); if (p < 0) { vm->error = 1; break; }
        vm->heap.objects[p]->type = HEAP_CONS;
        vm->heap.objects[p]->cons.car = a; vm->heap.objects[p]->cons.cdr = b;
        if (vm->active_tape && !heap_ad_pair_nodes_set(&vm->heap, p,
                vm->ad_tape_generation, car_node, cdr_node)) {
            vm_raise_error_msg(vm, "reverse-gradient: pair metadata allocation failed");
            break;
        }
        if (vm->sp >= 0 && vm->sp < STACK_SIZE) vm->ad_node_map[vm->sp] = -1;
        vm_push(vm, (Value){VAL_PAIR, {.ptr = p}}); break; }
    case 203: { Value a = vm_pop(vm); vm_push(vm, BOOL_VAL(a.type == VAL_NIL)); break; }  /* null? */
    case 204: { Value a = vm_pop(vm); vm_push(vm, BOOL_VAL(a.type == VAL_PAIR)); break; } /* pair? */
    case 205: { Value a = vm_pop(vm); vm_push(vm, BOOL_VAL(!is_truthy(a))); break; }      /* not */
    case 206: { Value a = vm_pop(vm); vm_push(vm, BOOL_VAL(vm_tag_is_number(a))); break; } /* number? (SW-31) */
    case 207: { Value a = vm_pop(vm); vm_push(vm, BOOL_VAL(a.type == VAL_STRING)); break; } /* string? */
    case 208: { Value a = vm_pop(vm); vm_push(vm, BOOL_VAL(a.type == VAL_BOOL)); break; }   /* boolean? */
    case 209: { Value a = vm_pop(vm); vm_push(vm, BOOL_VAL(a.type == VAL_CLOSURE)); break; }/* procedure? */
    case 210: { Value a = vm_pop(vm); vm_push(vm, BOOL_VAL(a.type == VAL_VECTOR)); break; } /* vector? */
    case 211: { Value a = vm_pop(vm); vm_emit_current(vm, a, 0); vm_push(vm, (Value){.type = VAL_VOID}); break; } /* display */
    case 212: { /* _write1(value) */
        Value a = vm_pop(vm);
        vm_emit_current(vm, a, 1);
        fflush(stdout);
        vm_push(vm, (Value){.type = VAL_VOID});
        break;
    }
    case 618: { /* _write2(value, port) */
        Value port_value = vm_pop(vm);
        Value value = vm_pop(vm);
        VmPort* port = vm_value_as_port(vm, port_value);
        if (!port || port->dir != VM_PORT_OUTPUT) {
            /* Catchable, and the same condition native codegen raises
             * (StringIOCodegen::portFile). */
            vm_raise_error_msg(vm, "Type error in write: expected output port");
            break;
        }
        vm_write_value_port(vm, value, port, 1);
        vm_push(vm, (Value){.type = VAL_VOID});
        break;
    }
    case 2226: { /* _display2(value, port) -- the `display` counterpart to
                  * _write2/618. `display` had no 2-argument (explicit port)
                  * form at all on the VM: the compiler's only `display`
                  * special case matches exactly 1 argument (OP_PRINT, always
                  * to current-output-port), so `(display x port)` fell
                  * through to the arity-1 BUILTINS preamble closure called
                  * with 2 arguments -- an arity mismatch that silently wrote
                  * to stdout instead of `port` and left the evaluation stack
                  * one slot off, corrupting whatever the call's result fed
                  * into. write_syntax=0 here is the only difference from
                  * _write2: display never adds quotes/bars. */
        Value port_value = vm_pop(vm);
        Value value = vm_pop(vm);
        VmPort* port = vm_value_as_port(vm, port_value);
        if (!port || port->dir != VM_PORT_OUTPUT) {
            /* Catchable, and the same condition native codegen raises
             * (StringIOCodegen::portFile). */
            vm_raise_error_msg(vm, "Type error in display: expected output port");
            break;
        }
        vm_write_value_port(vm, value, port, 0);
        vm_push(vm, (Value){.type = VAL_VOID});
        break;
    }
    case 2230: { /* newline(port) */
        Value port_value = vm_pop(vm);
        VmPort* port = vm_value_as_port(vm, port_value);
        if (!port || port->dir != VM_PORT_OUTPUT) {
            /* An argument that is not an output port is an error, as on the
             * native backend -- never a silent fallback to stdout. */
            vm_raise_error_msg(vm, "Type error in newline: expected output port");
            break;
        }
        vm_port_newline(port);
        vm_push(vm, (Value){.type = VAL_VOID});
        break;
    }
    case 213: { Value a = vm_pop(vm);   /* exact->inexact, inexact */
        /* A carrier stays a carrier: multiplying by an inexact 1.0 demotes
         * every exact coefficient (contagion) instead of dropping the
         * derivative, which reading its primal did. */
        if (a.type == VAL_DUAL) { vm_push(vm, vm_math_bin(vm, a, FLOAT_VAL(1.0), '*')); break; }
        if (a.type == VAL_COMPLEX || a.type == VAL_HYPER_DUAL) { vm_push(vm, a); break; }
        vm_push(vm, FLOAT_VAL(as_number_vm(vm, a))); break; }
    case 214: { /* inexact->exact */
        Value a = vm_pop(vm);
        /* Already exact tags pass through unchanged — truncating them to an
         * int64 was how (inexact->exact 1/2) used to become 0. */
        if (a.type == VAL_INT || a.type == VAL_RATIONAL || a.type == VAL_BIGNUM) {
            vm_push(vm, a); break;
        }
        double d214 = as_number_vm(vm, a);
        if (d214 == 0.0) { vm_push(vm, INT_VAL(0)); break; }
        if (!isfinite(d214)) {
            fprintf(stderr, "ERROR: inexact->exact: no exact representation for %s\n",
                    isnan(d214) ? "+nan.0" : (d214 > 0 ? "+inf.0" : "-inf.0"));
            vm->error = 1; break;
        }
        /* Exact expansion: a finite double IS odd_mantissa * 2^exp2. Shared,
         * digit for digit, with lib/core/rational.cpp — see the comment there
         * for what the old `(int64_t)as_number(...)` truncation cost. */
        int e214 = 0;
        double frac214 = frexp(d214 < 0 ? -d214 : d214, &e214);
        uint64_t mant214 = (uint64_t)ldexp(frac214, 53);
        int exp214 = e214 - 53;
        while (mant214 && (mant214 & 1u) == 0u) { mant214 >>= 1; exp214 += 1; }
        int64_t num214 = (d214 < 0) ? -(int64_t)mant214 : (int64_t)mant214;
        {
            VmRegionStack* i2e_rs = &vm->heap.regions;
            VmBignum* numerator = bignum_from_uint64(i2e_rs, mant214);
            VmBignum* denominator = NULL;
            VmRational* i2e_r = NULL;

            /* The exact value is mantissa * 2^exponent. Keep the mantissa
             * as a bignum throughout: native and VM must agree even when a
             * finite double is outside int64 or its denominator exceeds the
             * old int64-only rational representation. */
            if (!numerator) { vm->error = 1; break; }
            if (d214 < 0) numerator = bignum_neg(i2e_rs, numerator);
            if (!numerator) { vm->error = 1; break; }

            if (exp214 >= 0) {
                VmBignum* whole = bignum_shift_left(i2e_rs, numerator, exp214);
                if (!whole) { vm->error = 1; break; }
                vm_push_bignum_norm(vm, whole);
                break;
            }

            denominator = bignum_from_uint64(i2e_rs, 1);
            if (!denominator) { vm->error = 1; break; }
            denominator = bignum_shift_left(i2e_rs, denominator, -exp214);
            if (!denominator) { vm->error = 1; break; }
            i2e_r = vm_rational_alloc_bn(i2e_rs, numerator, denominator);
            if (!i2e_r) { vm->error = 1; break; }
            vm_push_rational_norm(vm, i2e_r);
        }
        break; }
    case 215: { /* string->number */
        vm_string_to_number_value(vm, vm_pop(vm), 10);
        break; }
    case 216: { Value a = vm_pop(vm); vm_push(vm, INT_VAL((int64_t)as_number(a))); break; } /* char->integer */
    case 217: { Value a = vm_pop(vm); vm_push(vm, (Value){.type = VAL_CHAR, .as.i = (int64_t)as_number(a)}); break; } /* integer->char */
    case 218: { /* make-vector(k [, fill]) */
        Value fill = vm_pop(vm), size_v = vm_pop(vm);
        /* `(make-vector 3)` fills with 0 on native (collection_codegen.cpp). */
        if (vm_native_absent(fill)) fill = INT_VAL(0);
        double requested_size = as_number(size_v);
        if (!isfinite(requested_size) || requested_size < 0.0 ||
            requested_size >= (double)ESHKOL_MAX_VECTOR_CAPACITY ||
            requested_size > (double)INT_MAX) {
            vm_raise_error_msg(vm, "make-vector: size is outside the representable range");
            break;
        }
        int sz = (int)requested_size;
        int32_t p = heap_alloc(&vm->heap); if (p < 0) { vm->error = 1; break; }
        vm->heap.objects[p]->type = HEAP_VECTOR;
        VmVector* v = (VmVector*)vm_alloc(&vm->heap.regions, sizeof(VmVector));
        v->len = sz; v->cap = sz;
        v->items = (Value*)vm_alloc(&vm->heap.regions, sz * sizeof(Value));
        for (int i = 0; i < sz; i++) v->items[i] = fill;
        vm->heap.objects[p]->opaque.ptr = v;
        vm_push(vm, (Value){VAL_VECTOR, {.ptr = p}}); break; }
    /* vector-ref / vector-set! / vector-length as first-class natives run the
     * same implementation as the inline opcodes, container boundary included. */
    case 219: vm_exec_vec_ref(vm); break; /* vector-ref */
    case 220: vm_exec_vec_set(vm); break; /* vector-set! */
    case 221: vm_exec_vec_len(vm); break; /* vector-length */
    case 222: vm_exec_string_to_list(vm); break; /* string->list */
    case 223: { /* list->string */
        Value lst = vm_pop(vm);
        vm_push(vm, vm_list_to_string_value(vm, lst));
        break;
    }
    case 224: { /* gcd([a [, b]]) */
        Value b = vm_pop(vm), a = vm_pop(vm);
        /* R7RS 6.2.6: `(gcd)` is 0 and `(gcd n)` is |n| — the identity for the
         * fold, which is what codegenGCD answers for `num_vars == 0` and why
         * the row declares itself variadic. */
        int64_t x = vm_native_absent(a) ? 0 : llabs((int64_t)as_number(a));
        int64_t y = vm_native_absent(b) ? 0 : llabs((int64_t)as_number(b));
        while (y != 0) { int64_t t = y; y = x % y; x = t; }
        vm_push(vm, INT_VAL(x)); break;
    }
    case 225: { /* lcm([a [, b]]) */
        Value b = vm_pop(vm), a = vm_pop(vm);
        /* R7RS 6.2.6: `(lcm)` is 1 and `(lcm n)` is |n|, so an omitted operand
         * is the multiplicative identity rather than a zero that would collapse
         * the fold. codegenLCM answers the same for `num_vars == 0`. */
        int64_t x = vm_native_absent(a) ? 1 : llabs((int64_t)as_number(a));
        int64_t y = vm_native_absent(b) ? 1 : llabs((int64_t)as_number(b));
        if (x == 0 || y == 0) { vm_push(vm, INT_VAL(0)); break; }
        int64_t g = x, h = y;
        while (h != 0) { int64_t t = h; h = g % h; g = t; }
        vm_push(vm, INT_VAL(x / g * y)); break;
    }
    case 226: { /* make-string(k [char]) -- the rules and messages of the
                 * native runtime (eshkol_make_string_checked): k an exact
                 * non-negative integer, the fill a character written as
                 * UTF-8, a space when absent. */
        Value ch = vm_pop(vm), n = vm_pop(vm);
        if (n.type != VAL_INT || n.as.i < 0) {
            vm_raise_error_msg(vm, "Type error in make-string: expected non-negative exact integer");
            break;
        }
        int cp = ' ';
        if (!vm_native_absent(ch)) {
            if (ch.type != VAL_CHAR || ch.as.i < 0 || ch.as.i > 0x10FFFF ||
                (ch.as.i >= 0xD800 && ch.as.i <= 0xDFFF)) {
                vm_raise_error_msg(vm, "Type error in make-string: expected character");
                break;
            }
            cp = (int)ch.as.i;
        }
        char enc[4];
        int width = vm_utf8_encode(cp, enc);
        if (width <= 0) { width = 1; enc[0] = ' '; }
        if ((uint64_t)n.as.i > (UINT32_MAX - 1u) / (uint64_t)width) {
            vm_raise_error_msg(vm, "make-string: length is too large for a string");
            break;
        }
        size_t bytes = (size_t)n.as.i * (size_t)width;
        char* buf = (char*)malloc(bytes + 1);
        if (!buf) { vm_raise_error_msg(vm, "make-string: cannot allocate the string"); break; }
        for (size_t i = 0; i < (size_t)n.as.i; i++) memcpy(buf + i * (size_t)width, enc, (size_t)width);
        buf[bytes] = 0;
        VmString* s = vm_string_new(&vm->heap.regions, buf, (int)bytes);
        free(buf);
        if (!s) { vm_raise_error_msg(vm, "make-string: cannot allocate the string"); break; }
        VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, s);
        break;
    }

    case 152: { /* close a closure's open upvalue slots.
                 * Snapshots each open slot's CURRENT stack value into the
                 * closure's own upvalue storage and drops the by-reference
                 * alias.  Emitted at named-let exit for a loop closure that
                 * opened slots into the enclosing (non-top-level) frame: the
                 * references are valid for the whole synchronous loop, but if
                 * the loop closure is leaked out of the named let (e.g. by
                 * `(set! g loop)`) the frame is gone afterwards, and reading
                 * or writing a dead slot would corrupt an unrelated live
                 * value.  Closing degrades a leaked closure to by-value
                 * capture instead. */
        Value cl_val = vm_pop(vm);
        if (cl_val.type == VAL_CLOSURE && cl_val.as.ptr >= 0 &&
            cl_val.as.ptr < vm->heap.next_free) {
            HeapObject* cl = vm->heap.objects[cl_val.as.ptr];
            if (cl && cl->type == HEAP_CLOSURE) {
                for (int i = 0; i < cl->closure.n_upvalues; i++) {
                    int32_t open_slot = cl->closure.open_slots[i];
                    if (open_slot < 0) continue;
                    if (open_slot < STACK_SIZE)
                        cl->closure.upvalues[i] = vm->stack[open_slot];
                    cl->closure.open_slots[i] = -1;
                }
            }
        }
        vm_push(vm, NIL_VAL);
        break;
    }

    case 151: { /* direct open slot: set closure upvalue to reference a stack slot */
        Value slot_v = vm_pop(vm), uv_idx_v = vm_pop(vm), cl_val = vm_pop(vm);
        if (cl_val.type == VAL_CLOSURE) {
            HeapObject* cl = vm->heap.objects[cl_val.as.ptr];
            int uv_idx = (int)as_number(uv_idx_v);
            int slot = (int)as_number(slot_v);
            int absolute_slot = vm->fp + slot;
            if (uv_idx >= 0 && uv_idx < cl->closure.n_upvalues &&
                absolute_slot >= 0 && absolute_slot < vm->sp) {
                cl->closure.open_slots[uv_idx] = absolute_slot;
                vm_register_open_upvalue(vm, cl_val.as.ptr, uv_idx, absolute_slot);
            }
        }
        vm_push(vm, NIL_VAL);
        break;
    }

    case 130: { /* raise: dispatch to handler or error */
        Value exn = vm_pop(vm);
        vm_dispatch_exception(vm, exn);
        break;
    }

    /* raise-continuable (R7RS 6.11). with-exception-handler pushes its
     * handler procedure, then PUSH_HANDLER, then native 2244 marks the frame
     * as having a procedure at stack[frame.sp - 1]. (raise-continuable obj)
     * compiles to: obj, native 2245, CALL 1, native 2246. */
    case 2244: { /* %handler-procedure!: the innermost frame has a procedure */
        if (vm->n_handlers > 0) vm->handler_stack[vm->n_handlers - 1].has_proc = 1;
        vm_push(vm, (Value){.type = VAL_VOID});
        break;
    }
    case 2245: { /* %raise-continuable-begin(obj) */
        Value obj = vm_pop(vm);
        int h = vm->n_handlers - 1;
        while (h >= 0 && vm->handler_stack[h].running) h--;
        VmExceptionHandler* frame = h >= 0 ? &vm->handler_stack[h] : NULL;
        if (!frame || !frame->has_proc || frame->sp < 1) {
            /* A guard, or no handler: raised as `raise` raises it. */
            vm_dispatch_exception(vm, obj);
            break;
        }
        frame->running = 1;
        vm_push(vm, INT_VAL(h));                      /* token for 2246 */
        vm_push(vm, vm->stack[frame->sp - 1]);         /* the handler */
        vm_push(vm, obj);
        break;
    }
    case 2246: { /* %raise-continuable-end(token, result) -> result */
        Value result = vm_pop(vm);
        Value token = vm_pop(vm);
        if (token.type == VAL_INT && token.as.i >= 0 && token.as.i < vm->n_handlers)
            vm->handler_stack[token.as.i].running = 0;
        vm_push(vm, result);
        break;
    }

    case 132: { /* force: force a promise (thunk memoization) */
        Value promise = vm_pop(vm);
#ifndef ESHKOL_VM_WASM
        if (promise.type == VAL_FUTURE && promise.as.ptr >= 0 &&
            promise.as.ptr < vm->heap.next_free &&
            vm->heap.objects[promise.as.ptr]->type == HEAP_FUTURE) {
            VmFuture* handle = (VmFuture*)vm->heap.objects[promise.as.ptr]->opaque.ptr;
            Value result;
            if (vm_future_force_on_caller(vm, handle, &result)) vm_push(vm, result);
            break;
        }
#endif
        vm_push(vm, vm_force_promise_value(vm, promise));
        break;
    }

    case VM_NATIVE_PROMISE_CREATE: {
        Value promise = vm_pop(vm);
        if (promise.type != VAL_VECTOR ||
            !is_valid_heap_ptr(vm, promise.as.ptr) ||
            !vm->heap.objects[promise.as.ptr] ||
            vm->heap.objects[promise.as.ptr]->type != HEAP_VECTOR) {
            fprintf(stderr, "ERROR: promise constructor received invalid storage\n");
            vm->error = 1;
            vm_push(vm, NIL_VAL);
            break;
        }
        VmVector* slots =
            (VmVector*)vm->heap.objects[promise.as.ptr]->opaque.ptr;
        if (!slots || slots->len != 3) {
            fprintf(stderr, "ERROR: promise constructor requires three slots\n");
            vm->error = 1;
            vm_push(vm, NIL_VAL);
            break;
        }
        vm->heap.objects[promise.as.ptr]->type = HEAP_PROMISE;
        vm_push(vm, promise);
        break;
    }

    case VM_NATIVE_PROMISE_P: {
        Value value = vm_pop(vm);
        vm_push(vm, BOOL_VAL(vm_is_promise_value(vm, value, NULL)));
        break;
    }

    case 135: { /* append(a [, b]) */
        Value b = vm_pop(vm), a = vm_pop(vm);
        /* R7RS 6.4: `(append)` is `()` and `(append lst)` is lst. Both omitted
         * operands are the empty list, so the copy below terminates on `()`
         * instead of splicing the absent marker in as the final cdr. The
         * native engine reaches the same two answers through the core module
         * that defines it — `(define (append . lists) (cond ((null? lists)
         * '()) ...))` in lib/core/list/transform.esk. */
        if (vm_native_absent(a)) a = NIL_VAL;
        if (vm_native_absent(b)) b = NIL_VAL;
        if (a.type == VAL_NIL) { vm_push(vm, b); break; }
        if (a.type != VAL_PAIR) { vm_push(vm, b); break; }
        /* Copy list a, set last cdr to b */
        Value head = NIL_VAL, tail = NIL_VAL;
        Value cur = a;
        while (cur.type == VAL_PAIR) {
            int32_t p = heap_alloc(&vm->heap);
            if (p < 0) { vm->error = 1; break; }
            vm->heap.objects[p]->type = HEAP_CONS;
            vm->heap.objects[p]->cons.car = vm->heap.objects[cur.as.ptr]->cons.car;
            vm->heap.objects[p]->cons.cdr = NIL_VAL;
            Value node = PAIR_VAL(p);
            if (head.type == VAL_NIL) head = node;
            else vm->heap.objects[tail.as.ptr]->cons.cdr = node;
            tail = node;
            cur = vm->heap.objects[cur.as.ptr]->cons.cdr;
        }
        if (tail.type == VAL_PAIR) vm->heap.objects[tail.as.ptr]->cons.cdr = b;
        vm_push(vm, head);
        break;
    }
    case 136: { /* reverse */
        Value lst = vm_pop(vm);
        Value result = NIL_VAL;
        while (lst.type == VAL_PAIR) {
            int32_t p = heap_alloc(&vm->heap);
            if (p < 0) { vm->error = 1; break; }
            vm->heap.objects[p]->type = HEAP_CONS;
            vm->heap.objects[p]->cons.car = vm->heap.objects[lst.as.ptr]->cons.car;
            vm->heap.objects[p]->cons.cdr = result;
            result = PAIR_VAL(p);
            lst = vm->heap.objects[lst.as.ptr]->cons.cdr;
        }
        vm_push(vm, result);
        break;
    }

    case 240: { /* display (native) */
        Value v = vm_pop(vm);
        vm_emit_current(vm, v, 0);
        vm_push(vm, NIL_VAL);
        break;
    }
    case 241: { /* write (native) */
        Value v = vm_pop(vm);
        vm_emit_current(vm, v, 1);
        vm_push(vm, NIL_VAL);
        break;
    }
    case 250: { /* atan2 */
        if (vm_ad_reject_untraced_input(vm, vm->sp - 2, "atan2") ||
            vm_ad_reject_untraced_input(vm, vm->sp - 1, "atan2")) break;
        Value x = vm_pop(vm), y = vm_pop(vm);
        if ((x.type == VAL_DUAL || y.type == VAL_DUAL) &&
            as_number_vm(vm, x) == 0.0 && as_number_vm(vm, y) == 0.0) {
            vm_raise_error_msg(vm, "atan2: not differentiable at (0, 0)");
            break;
        }
        if ((x.type == VAL_DUAL || y.type == VAL_DUAL)) {
            VmDual* r = vm_dual_atan2(&vm->heap.regions, vm_real_carrier(vm, y),
                                      vm_real_carrier(vm, x));
            if (!r) { vm_raise_error_msg(vm, "atan2: carrier allocation failed"); break; }
            vm_push(vm, vm_ad_coeff_value(vm, r));
            break;
        }
        /* d atan2(y, x) = (x dy - y dx) / (x^2 + y^2) */
        double xv, dx, yv, dy;
        if (!vm_real_with_tangent(vm, y, &yv, &dy, "atan2") ||
            !vm_real_with_tangent(vm, x, &xv, &dx, "atan2")) break;
        double r2 = xv * xv + yv * yv;
        if ((dx != 0.0 || dy != 0.0) && r2 == 0.0) {
            vm_raise_error_msg(vm, "atan2: not differentiable at (0, 0)");
            break;
        }
        vm_push(vm, vm_real_result(vm, atan2(yv, xv),
                                   (dx != 0.0 || dy != 0.0) ? (xv * dy - yv * dx) / r2 : 0.0));
        break;
    }
    /* Directed rounding (certified enclosures, docs/reference/stdlib/
     * certified-enclosures.md): nextafter(x, +-infinity), matching
     * lib/backend/llvm_codegen.cpp's codegenNextafter exactly, including
     * the reject list -- as_number_vm silently reads VAL_DUAL as its
     * primal and everything else it does not know as 0.0, either of which
     * would be a silently-wrong (not merely imprecise) directed-rounding
     * result, so complex/dual/tensor/closure operands are refused here
     * rather than coerced. */
    case 2228: { /* fl-next-up */
        Value a = vm_pop(vm);
        if (a.type == VAL_COMPLEX || a.type == VAL_DUAL ||
            a.type == VAL_TENSOR || a.type == VAL_CLOSURE) {
            vm_raise_error_msg(vm, "fl-next-up: argument must be a real number "
                "(int, flonum, exact rational, or bignum)");
            break;
        }
        vm_push(vm, FLOAT_VAL(nextafter(as_number_vm(vm, a), INFINITY)));
        break;
    }
    case 2229: { /* fl-next-down */
        Value a = vm_pop(vm);
        if (a.type == VAL_COMPLEX || a.type == VAL_DUAL ||
            a.type == VAL_TENSOR || a.type == VAL_CLOSURE) {
            vm_raise_error_msg(vm, "fl-next-down: argument must be a real number "
                "(int, flonum, exact rational, or bignum)");
            break;
        }
        vm_push(vm, FLOAT_VAL(nextafter(as_number_vm(vm, a), -INFINITY)));
        break;
    }
    case 2252: { /* stop-gradient (ADR-0049): the value of a number with
                  * every derivative carrier removed, mirroring native
                  * eshkol_stop_gradient_tagged. A dual (scalar, Taylor tower
                  * or level) answers its primal, exact when the carrier
                  * holds it exactly; anything else passes through. */
        Value a = vm_pop(vm);
        if (a.type == VAL_DUAL) {
            VmDual* d = (VmDual*)vm->heap.objects[a.as.ptr]->opaque.ptr;
            VmRational* ex = vm_dual_exact_value(d);
            if (ex && vm_push_exact_rational(vm, ex)) break;
            vm_push(vm, FLOAT_VAL(as_number_vm(vm, a)));
            break;
        }
        if (a.type == VAL_HYPER_DUAL) {
            vm_push(vm, FLOAT_VAL(as_number_vm(vm, a)));
            break;
        }
        vm_push(vm, a);
        break;
    }
    case 251: { /* call-with-values-apply: unpack multi-value result */
        Value consumer = vm_pop(vm), result = vm_pop(vm);
        if (consumer.type == VAL_CLOSURE) {
            /* Only an opaque multiple-values packet is unpacked.  An ordinary
             * Scheme vector is one value and must be passed as one argument. */
            if (result.type == VAL_MULTI_VALUE &&
                is_heap_type(vm, result, HEAP_MULTI_VALUE)) {
                VmVector* mv = (VmVector*)vm->heap.objects[result.as.ptr]->opaque.ptr;
                if (mv && mv->len > 0) {
                    Value r = vm_call_closure_from_native(vm, consumer, mv->items, mv->len);
                    vm_push(vm, r);
                } else {
                    Value r = vm_call_closure_from_native(vm, consumer, NULL, 0);
                    vm_push(vm, r);
                }
            } else {
                Value args[1] = {result};
                Value r = vm_call_closure_from_native(vm, consumer, args, 1);
                vm_push(vm, r);
            }
        } else vm_push(vm, result);
        break;
    }
    case 252: { /* propagate a parent's open upvalue slot into a child closure */
        Value slot_v = vm_pop(vm), uv_idx_v = vm_pop(vm), cl_val = vm_pop(vm);
        if (cl_val.type == VAL_CLOSURE) {
            HeapObject* cl = vm->heap.objects[cl_val.as.ptr];
            int uv_idx = (int)as_number(uv_idx_v);
            int slot = (int)as_number(slot_v);
            if (vm->fp > 0) {
                Value parent_val = vm->stack[vm->fp - 1];
                if (parent_val.type == VAL_CLOSURE) {
                    HeapObject* parent_cl = vm->heap.objects[parent_val.as.ptr];
                    if (uv_idx >= 0 && uv_idx < cl->closure.n_upvalues &&
                        slot >= 0 && slot < parent_cl->closure.n_upvalues) {
                        int32_t parent_open = parent_cl->closure.open_slots[slot];
                        if (parent_open >= 0)
                            cl->closure.open_slots[uv_idx] = parent_open;
                        else
                            cl->closure.upvalues[uv_idx] = parent_cl->closure.upvalues[slot];
                    }
                }
            }
        }
        vm_push(vm, NIL_VAL);
        break;
    }

    case 237: case VM_NATIVE_ERROR_WITH_IRRITANTS: { /* error */
        /* Raise it as a catchable condition, like (error msg) on every other
         * substrate, and keep the text on STDERR. It used to print through
         * print_value(), which writes to stdout, so a failing run appended its
         * error text to the PROGRAM's output — and it set vm->error directly,
         * so no `guard` could intercept `(error ...)` at all. */
        Value irritants = fid == VM_NATIVE_ERROR_WITH_IRRITANTS ? vm_pop(vm) : NIL_VAL;
        Value msg = vm_pop(vm);
        const char* text = NULL;
        if ((msg.type == VAL_STRING || msg.type == VAL_SYMBOL)
            && is_valid_heap_ptr(vm, msg.as.ptr)) {
            VmString* s = (VmString*)vm->heap.objects[msg.as.ptr]->opaque.ptr;
            if (s && s->data) text = s->data;
        }
        vm_raise_error_msg_with_irritants(vm, text ? text : "error", irritants);
        break;
    }
    case 238: { /* void */
        vm_push(vm, NIL_VAL);
        break;
    }
    case 235: { /* not */
        Value v = vm_pop(vm);
        vm_push(vm, BOOL_VAL(!is_truthy(v)));
        break;
    }

    /* ══════════════════════════════════════════════════════════════════════
     * Character operations (1680-1691)
     * ══════════════════════════════════════════════════════════════════════ */
    case 1680: { Value a = vm_pop(vm); vm_push(vm, BOOL_VAL(eshkol_unicode_is_alphabetic((int64_t)as_number(a)) != 0)); break; }
    case 1681: { Value a = vm_pop(vm); vm_push(vm, BOOL_VAL(eshkol_unicode_is_numeric((int64_t)as_number(a)) != 0)); break; }
    case 1682: { Value a = vm_pop(vm); vm_push(vm, BOOL_VAL(eshkol_unicode_is_whitespace((int64_t)as_number(a)) != 0)); break; }
    case 1683: { Value a = vm_pop(vm); vm_push(vm, BOOL_VAL(eshkol_unicode_is_uppercase((int64_t)as_number(a)) != 0)); break; }
    case 1684: { Value a = vm_pop(vm); vm_push(vm, BOOL_VAL(eshkol_unicode_is_lowercase((int64_t)as_number(a)) != 0)); break; }
    case 1685: { Value a = vm_pop(vm); int c = (int)as_number(a); vm_push(vm, (Value){.type = VAL_CHAR, .as.i = toupper(c)}); break; }
    case 1686: { Value a = vm_pop(vm); int c = (int)as_number(a); vm_push(vm, (Value){.type = VAL_CHAR, .as.i = tolower(c)}); break; }
    case 1687: { Value b = vm_pop(vm), a = vm_pop(vm); vm_push(vm, BOOL_VAL((int)as_number(a) == (int)as_number(b))); break; }
    case 1688: { Value b = vm_pop(vm), a = vm_pop(vm); vm_push(vm, BOOL_VAL((int)as_number(a) < (int)as_number(b))); break; }
    case 1689: { Value b = vm_pop(vm), a = vm_pop(vm); vm_push(vm, BOOL_VAL((int)as_number(a) > (int)as_number(b))); break; }

    case 184: /* symbol->string */
    case 185: { /* string->symbol */
        Value input = vm_pop(vm);
        if (fid == 185 &&
            !vm_require_container(vm, input, VM_CONTAINER_STRING, "string->symbol", "a string"))
            break;
        VmString* spelling = vm_value_as_string(vm, input);
        if (!spelling || (fid == 184 && input.type != VAL_SYMBOL)) {
            vm_push(vm, BOOL_VAL(0));
            break;
        }
        /* Mutating either string must never change the symbol's spelling.
         * Preserve the full UTF-8 byte range, including embedded NULs. */
        Value copy = vm_string_value(vm, spelling->data, spelling->byte_len);
        if (copy.type != VAL_STRING) {
            vm_raise_error_msg(vm, "could not allocate symbol spelling");
            break;
        }
        if (fid == 185) copy.type = VAL_SYMBOL;
        vm_push(vm, copy);
        break;
    }
    case 2227: { /* gensym */
        char buf[22] = "G";
        eshkol_gensym_suffix(buf + 1);
        VmString* s = vm_string_from_cstr(&vm->heap.regions, buf);
        if (s) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_SYMBOL, s); }
        else vm_push(vm, NIL_VAL);
        break;
    }

    /* ══════════════════════════════════════════════════════════════════════
     * Bitwise operations (1692-1696)
     * ══════════════════════════════════════════════════════════════════════ */
    case 1692: { Value b = vm_pop(vm), a = vm_pop(vm); vm_push(vm, INT_VAL((int64_t)as_number(a) & (int64_t)as_number(b))); break; }
    case 1693: { Value b = vm_pop(vm), a = vm_pop(vm); vm_push(vm, INT_VAL((int64_t)as_number(a) | (int64_t)as_number(b))); break; }
    case 1694: { Value b = vm_pop(vm), a = vm_pop(vm); vm_push(vm, INT_VAL((int64_t)as_number(a) ^ (int64_t)as_number(b))); break; }
    case 1695: { Value a = vm_pop(vm); vm_push(vm, INT_VAL(~(int64_t)as_number(a))); break; }
    case 1696: { /* arithmetic-shift */
        Value b = vm_pop(vm), a = vm_pop(vm);
        vm_push_shift_exact(vm, a, (int64_t)as_number(b)); break; }
    /* Directional shift spellings + population count — documented in
     * docs/tutorials/20_BITWISE_AND_SYSTEM.md and docs/API_REFERENCE.md.
     * bit-shift-left n k === arithmetic-shift n k;
     * bit-shift-right n k === arithmetic-shift n (- k). */
    case 2200: { /* bit-shift-left */
        Value b = vm_pop(vm), a = vm_pop(vm);
        vm_push_shift_exact(vm, a, (int64_t)as_number(b)); break; }
    case 2201: { /* bit-shift-right */
        Value b = vm_pop(vm), a = vm_pop(vm);
        vm_push_shift_exact(vm, a, -(int64_t)as_number(b)); break; }
    case 2202: { /* popcount / bit-count */
        Value a = vm_pop(vm);
        if (a.type == VAL_BIGNUM) {
            /* Exact operand: count over the magnitude limbs, using the same
             * R6RS convention as the int64 path for negative values. */
            VmBignum* b = (VmBignum*)vm->heap.objects[a.as.ptr]->opaque.ptr;
            vm_push(vm, INT_VAL(vm_bignum_popcount(b)));
        } else if (a.type == VAL_INT) {
            vm_push(vm, INT_VAL(vm_popcount_i64((int64_t)as_number(a))));
        } else {
            /* Non-integer operand: raise instead of silently popcounting
             * as_number()'s 0.0 fallback (or, for a heap-boxed non-integer,
             * reinterpreting an unrelated bit pattern). Matches the native
             * codegen guard added alongside this (llvm_codegen.cpp
             * codegenPopcount's pc_error_bb), so `(popcount "x")` raises
             * catchably on both substrates. */
            vm_raise_error_msg(vm, "popcount: expected an integer");
        }
        break; }

    /* ══════════════════════════════════════════════════════════════════════
     * Type predicates (1697-1699)
     * ══════════════════════════════════════════════════════════════════════ */
    /* SW-31: real?/rational?/integer? route through the shared tower
     * classification. real? used to omit BIGNUM, rational? answered only for a
     * boxed ratnum (so (rational? 5) and (rational? 5.0) were #f), and
     * integer? did not exist as a native at all — the compiler aliased it to
     * the number? opcode, which is why (integer? 5.5) answered #t. */
    case 1697: { Value a = vm_pop(vm); vm_push(vm, BOOL_VAL(vm_tag_is_real(a))); break; }
    case 1698: { Value a = vm_pop(vm); vm_push(vm, BOOL_VAL(vm_num_is_rational(a))); break; }
    case 1717: { Value a = vm_pop(vm); vm_push(vm, BOOL_VAL(vm_num_is_integer(vm, a))); break; }
    case 1699: { Value a = vm_pop(vm);
        int is_tensor = a.type == VAL_TENSOR;
        if (a.type == VAL_VECTOR && is_valid_heap_ptr(vm, a.as.ptr) &&
            vm->heap.objects[a.as.ptr] &&
            vm->heap.objects[a.as.ptr]->type == HEAP_VECTOR &&
            vm->heap.objects[a.as.ptr]->opaque.subtype == VM_SUBTYPE_TENSOR_LITERAL)
            is_tensor = 1;
        vm_push(vm, BOOL_VAL(is_tensor)); break; }

    /* ══════════════════════════════════════════════════════════════════════
     * Additional predicates (160-166)
     * ══════════════════════════════════════════════════════════════════════ */
    case 160: { Value a = vm_pop(vm); vm_push(vm, BOOL_VAL(a.type == VAL_SYMBOL)); break; } /* symbol? */
    case 161: { Value a = vm_pop(vm); vm_push(vm, BOOL_VAL(a.type == VAL_CHAR)); break; } /* char? */
    /* exact? must answer for every EXACT tag, not just the two it listed: a
     * bignum and an i128 are exact integers, so (exact? (expt 10 30)) was #f
     * on the VM against #t natively. */
    case 162: { Value a = vm_pop(vm); vm_push(vm, BOOL_VAL(a.type == VAL_INT || a.type == VAL_RATIONAL ||
                                                           a.type == VAL_BIGNUM || a.type == VAL_I128)); break; } /* exact? */
    case 163: { Value a = vm_pop(vm); vm_push(vm, BOOL_VAL(a.type == VAL_FLOAT || a.type == VAL_COMPLEX)); break; } /* inexact? (SW-31: complex is inexact) */
    case 164: { Value a = vm_pop(vm); vm_push(vm, BOOL_VAL(a.type == VAL_FLOAT && isnan(a.as.f))); break; } /* nan? */
    case 165: { Value a = vm_pop(vm); vm_push(vm, BOOL_VAL(a.type == VAL_FLOAT && isinf(a.as.f))); break; } /* infinite? */
    case 166: { Value a = vm_pop(vm); vm_push(vm, BOOL_VAL(a.type != VAL_FLOAT || isfinite(a.as.f))); break; } /* finite? */

    /* ══════════════════════════════════════════════════════════════════════
     * Additional list ops (186-189)
     * ══════════════════════════════════════════════════════════════════════ */
    case 186: { /* list-ref */
        Value idx = vm_pop(vm), lst = vm_pop(vm);
        int n = (int)as_number(idx);
        while (n > 0 && lst.type == VAL_PAIR) { lst = vm->heap.objects[lst.as.ptr]->cons.cdr; n--; }
        vm_push(vm, (lst.type == VAL_PAIR) ? vm->heap.objects[lst.as.ptr]->cons.car : NIL_VAL);
        break; }
    case 187: { /* list-tail */
        Value idx = vm_pop(vm), lst = vm_pop(vm);
        int n = (int)as_number(idx);
        while (n > 0 && lst.type == VAL_PAIR) { lst = vm->heap.objects[lst.as.ptr]->cons.cdr; n--; }
        vm_push(vm, lst); break; }
    case 188: { /* last-pair */
        Value lst = vm_pop(vm);
        if (lst.type != VAL_PAIR) { vm_push(vm, lst); break; }
        while (vm->heap.objects[lst.as.ptr]->cons.cdr.type == VAL_PAIR)
            lst = vm->heap.objects[lst.as.ptr]->cons.cdr;
        vm_push(vm, lst); break; }
    case 189: { /* list? */
        Value lst = vm_pop(vm);
        int is_list = (lst.type == VAL_NIL);
        if (!is_list) {
            Value cur = lst; int limit = 10000;
            while (cur.type == VAL_PAIR && limit-- > 0) cur = vm->heap.objects[cur.as.ptr]->cons.cdr;
            is_list = (cur.type == VAL_NIL);
        }
        vm_push(vm, BOOL_VAL(is_list)); break; }

    /* Complex ops 300-319 already implemented above (line ~218) */

    /* ══════════════════════════════════════════════════════════════════════
     * Math extensions (720-746)
     * ══════════════════════════════════════════════════════════════════════ */
    case 731: case 732: case 733: case 734: case 735: case 736: case 737: case 738: {
        Value a = vm_pop(vm);
        vm_math_ext(vm, a, fid - 731);
        break;
    }
    case 720: { Value a = vm_pop(vm); if (vm_math_complex_dispatch(vm, a, 720)) break; vm_push_real_unary(vm, a, cosh, vm_d_cosh, "cosh", vm_dual_hyperbolic, 0); break; }
    case 721: { Value a = vm_pop(vm); if (vm_math_complex_dispatch(vm, a, 721)) break; vm_push_real_unary(vm, a, sinh, vm_d_sinh, "sinh", vm_dual_hyperbolic, 1); break; }
    case 722: { Value a = vm_pop(vm); if (vm_math_complex_dispatch(vm, a, 722)) break;
        if (a.type == VAL_DUAL) { vm_push(vm, a); vm_dispatch_native(vm, 387); break; }
        vm_push(vm, FLOAT_VAL(tanh(as_number(a)))); break; }
    case 726: { /* write-line */
        Value s = vm_pop(vm);
        if (s.type == VAL_STRING) { VmString* vs = (VmString*)vm->heap.objects[s.as.ptr]->opaque.ptr;
            if (vs) { printf("%.*s\n", vs->byte_len, vs->data); fflush(stdout); } }
        vm_push(vm, NIL_VAL); break; }
    case 728: { /* input-port? */
        Value a = vm_pop(vm);
        VmPort* p = vm_value_as_port(vm, a);
        int is_ip = (p && p->dir == VM_PORT_INPUT);
        vm_push(vm, BOOL_VAL(is_ip)); break; }
    case 729: { /* output-port? */
        Value a = vm_pop(vm);
        VmPort* p = vm_value_as_port(vm, a);
        int is_op = (p && p->dir == VM_PORT_OUTPUT);
        vm_push(vm, BOOL_VAL(is_op)); break; }
    case 730: { /* port? */
        Value a = vm_pop(vm);
        vm_push(vm, BOOL_VAL(vm_value_as_port(vm, a) != NULL)); break; }
    case 740: { /* type-of */
        Value a = vm_pop(vm);
        const char* t = "unknown";
        switch ((int)a.type) {
            case VAL_NIL: t = "nil"; break; case VAL_INT: t = "integer"; break;
            case VAL_FLOAT: t = "float"; break; case VAL_BOOL: t = "boolean"; break;
            case VAL_PAIR: t = "pair"; break; case VAL_CLOSURE: t = "procedure"; break;
            case VAL_STRING: t = "string"; break; case VAL_SYMBOL: t = "symbol"; break;
            case VAL_VECTOR: t = "vector"; break;
            case VAL_COMPLEX: t = "complex"; break; case VAL_RATIONAL: t = "rational"; break;
            case VAL_FUTURE: t = "future"; break;
        }
        VmString* s = vm_string_from_cstr(&vm->heap.regions, t);
        if (s) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, s); }
        else vm_push(vm, NIL_VAL); break; }
    case 743: { Value a = vm_pop(vm); double v = as_number(a);
        vm_push(vm, INT_VAL(v > 0 ? 1 : (v < 0 ? -1 : 0))); break; }
    case 745: { /* eye(n) — identity matrix as n×n tensor */
        Value n_val = vm_pop(vm);
        int n = (int)as_number(n_val);
        if (n <= 0 || n > 1024) { vm_push(vm, NIL_VAL); break; }
        int64_t shape[2] = {n, n};
        VmTensor* t = vm_tensor_zeros(&vm->heap.regions, shape, 2);
        if (!t) { vm_push(vm, NIL_VAL); break; }
        for (int i = 0; i < n; i++) t->data[i * n + i] = 1.0;
        VM_PUSH_HEAP_OPAQUE(vm, HEAP_TENSOR, VAL_TENSOR, t);
        break; }
    case 746: { /* linspace(start, stop, n) — n evenly spaced points */
        Value n_val = vm_pop(vm), stop_val = vm_pop(vm), start_val = vm_pop(vm);
        double s = as_number(start_val), e = as_number(stop_val);
        int n = (int)as_number(n_val);
        if (n <= 0 || n > 100000) { vm_push(vm, NIL_VAL); break; }
        int64_t shape[1] = {n};
        VmTensor* t = vm_tensor_zeros(&vm->heap.regions, shape, 1);
        if (!t) { vm_push(vm, NIL_VAL); break; }
        double step = (n > 1) ? (e - s) / (n - 1) : 0;
        for (int i = 0; i < n; i++) t->data[i] = s + i * step;
        VM_PUSH_HEAP_OPAQUE(vm, HEAP_TENSOR, VAL_TENSOR, t);
        break; }

    /* ══════════════════════════════════════════════════════════════════════
     * Higher-order native accelerated (900-910)
     * ══════════════════════════════════════════════════════════════════════ */
    case 900: { /* any(pred, list) */
        Value lst = vm_pop(vm), pred = vm_pop(vm);
        int found = 0;
        while (lst.type == VAL_PAIR) {
            Value car = vm->heap.objects[lst.as.ptr]->cons.car;
            Value r = vm_call_closure_from_native(vm, pred, &car, 1);
            if (is_truthy(r)) { found = 1; break; }
            lst = vm->heap.objects[lst.as.ptr]->cons.cdr;
        }
        vm_push(vm, BOOL_VAL(found)); break; }
    case 901: { /* every(pred, list) */
        Value lst = vm_pop(vm), pred = vm_pop(vm);
        int all = 1;
        while (lst.type == VAL_PAIR) {
            Value car = vm->heap.objects[lst.as.ptr]->cons.car;
            Value r = vm_call_closure_from_native(vm, pred, &car, 1);
            if (!is_truthy(r)) { all = 0; break; }
            lst = vm->heap.objects[lst.as.ptr]->cons.cdr;
        }
        vm_push(vm, BOOL_VAL(all)); break; }
    case 902: { /* find(pred, list) */
        Value lst = vm_pop(vm), pred = vm_pop(vm);
        while (lst.type == VAL_PAIR) {
            Value car = vm->heap.objects[lst.as.ptr]->cons.car;
            Value r = vm_call_closure_from_native(vm, pred, &car, 1);
            if (is_truthy(r)) { vm_push(vm, car); goto done_find; }
            lst = vm->heap.objects[lst.as.ptr]->cons.cdr;
        }
        vm_push(vm, BOOL_VAL(0));
        done_find: break; }
    case 903: { /* take(n, list) */
        Value lst = vm_pop(vm), n_val = vm_pop(vm);
        int n = (int)as_number(n_val);
        Value result = NIL_VAL;
        while (n > 0 && lst.type == VAL_PAIR) {
            Value car = vm->heap.objects[lst.as.ptr]->cons.car;
            int32_t p = heap_alloc(&vm->heap); if (p < 0) break;
            vm->heap.objects[p]->type = HEAP_CONS;
            vm->heap.objects[p]->cons.car = car; vm->heap.objects[p]->cons.cdr = result;
            result = PAIR_VAL(p);
            lst = vm->heap.objects[lst.as.ptr]->cons.cdr; n--;
        }
        /* reverse */
        Value rev = NIL_VAL;
        while (result.type == VAL_PAIR) {
            Value car = vm->heap.objects[result.as.ptr]->cons.car;
            int32_t rp = heap_alloc(&vm->heap); if (rp < 0) break;
            vm->heap.objects[rp]->type = HEAP_CONS;
            vm->heap.objects[rp]->cons.car = car; vm->heap.objects[rp]->cons.cdr = rev;
            rev = PAIR_VAL(rp);
            result = vm->heap.objects[result.as.ptr]->cons.cdr;
        }
        vm_push(vm, rev); break; }
    case 904: { /* drop(n, list) */
        Value lst = vm_pop(vm), n_val = vm_pop(vm);
        int n = (int)as_number(n_val);
        while (n > 0 && lst.type == VAL_PAIR) { lst = vm->heap.objects[lst.as.ptr]->cons.cdr; n--; }
        vm_push(vm, lst); break; }
    case 905: { /* string-reverse */
        Value s_val = vm_pop(vm);
        if (s_val.type == VAL_STRING) {
            VmString* s = (VmString*)vm->heap.objects[s_val.as.ptr]->opaque.ptr;
            if (s && s->byte_len > 0) {
                char* buf = (char*)vm_alloc(&vm->heap.regions, (size_t)(s->byte_len + 1));
                if (buf) { for (int i = 0; i < s->byte_len; i++) buf[i] = s->data[s->byte_len - 1 - i]; buf[s->byte_len] = 0;
                    VmString* r = vm_string_from_cstr(&vm->heap.regions, buf);
                    if (r) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, r); break; } } }
        }
        vm_push(vm, s_val); break; }
    case 906: { /* string-repeat(str, n) */
        Value n_val = vm_pop(vm), s_val = vm_pop(vm);
        if (s_val.type == VAL_STRING) {
            VmString* s = (VmString*)vm->heap.objects[s_val.as.ptr]->opaque.ptr;
            int n = (int)as_number(n_val);
            if (s && n > 0 && n < 10000 && s->byte_len > 0) {
                /* P1: byte_len * n overflows int32 for a large string even with
                   n < 10000 (byte_len can be ~2^31), giving an undersized alloc
                   then a memcpy overflow. Compute in int64 and bound to 64 MiB. */
                int64_t total64 = (int64_t)s->byte_len * (int64_t)n;
                if (total64 > 0 && total64 <= (int64_t)64 * 1024 * 1024) {
                    int total = (int)total64;
                    char* buf = (char*)vm_alloc(&vm->heap.regions, (size_t)(total + 1));
                    if (buf) { for (int i = 0; i < n; i++) memcpy(buf + i * s->byte_len, s->data, s->byte_len); buf[total] = 0;
                        VmString* r = vm_string_from_cstr(&vm->heap.regions, buf);
                        if (r) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, r); break; } }
                }
            }
        }
        vm_push(vm, s_val); break; }
    case 907: { /* string-trim */
        Value s_val = vm_pop(vm);
        if (s_val.type == VAL_STRING) {
            VmString* s = (VmString*)vm->heap.objects[s_val.as.ptr]->opaque.ptr;
            if (s) { int start = 0, end = s->byte_len;
                while (start < end && isspace((unsigned char)s->data[start])) start++;
                while (end > start && isspace((unsigned char)s->data[end-1])) end--;
                VmString* r = vm_string_new(&vm->heap.regions, s->data + start, end - start);
                if (r) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, r); break; } } }
        vm_push(vm, s_val); break; }
    case 908: { /* string-split(str, delim) */
        Value d_val = vm_pop(vm), s_val = vm_pop(vm);
        Value result = NIL_VAL;
        if (s_val.type == VAL_STRING &&
            (d_val.type == VAL_STRING || d_val.type == VAL_CHAR)) {
            VmString* s = vm_value_as_string(vm, s_val);
            VmString* d = vm_value_as_string_or_char(vm, d_val);
            if (s && d) {
                int slen = s->byte_len, dlen = d->byte_len;
                int failed = 0;
                int pos = 0;
                /* The empty delimiter follows the native string-split rule:
                 * return one element containing the original string. */
                while (!failed) {
                    int found = -1;
                    if (dlen > 0 && pos <= slen - dlen) {
                        for (int i = pos; i <= slen - dlen; ++i) {
                            if (memcmp(s->data + i, d->data, (size_t)dlen) == 0) {
                                found = i;
                                break;
                            }
                        }
                    }
                    int end = found >= 0 ? found : slen;
                    VmString* seg = vm_string_new(&vm->heap.regions,
                                                   s->data + pos, end - pos);
                    int32_t sp2 = seg ? heap_alloc(&vm->heap) : -1;
                    int32_t cp2 = sp2 >= 0 ? heap_alloc(&vm->heap) : -1;
                    if (!seg || sp2 < 0 || cp2 < 0) {
                        failed = 1;
                        break;
                    }
                    vm->heap.objects[sp2]->type = HEAP_STRING;
                    vm->heap.objects[sp2]->opaque.ptr = seg;
                    vm->heap.objects[cp2]->type = HEAP_CONS;
                    vm->heap.objects[cp2]->cons.car =
                        (Value){.type = VAL_STRING, .as.ptr = sp2};
                    vm->heap.objects[cp2]->cons.cdr = result;
                    result = PAIR_VAL(cp2);
                    if (found < 0 || dlen == 0) break;
                    pos = found + dlen;
                }
                if (failed) {
                    vm_raise_error_msg(vm, "string-split: cannot allocate result");
                    break;
                }
                /* reverse */
                Value rev2 = NIL_VAL;
                while (result.type == VAL_PAIR) {
                    Value car2 = vm->heap.objects[result.as.ptr]->cons.car;
                    int32_t rp2 = heap_alloc(&vm->heap);
                    if (rp2 < 0) { failed = 1; break; }
                    vm->heap.objects[rp2]->type = HEAP_CONS;
                    vm->heap.objects[rp2]->cons.car = car2; vm->heap.objects[rp2]->cons.cdr = rev2;
                    rev2 = PAIR_VAL(rp2); result = vm->heap.objects[result.as.ptr]->cons.cdr;
                }
                if (failed) vm_raise_error_msg(vm, "string-split: cannot allocate result");
                else vm_push(vm, rev2);
                break;
            }
        }
        vm_push(vm, NIL_VAL); break; }
    case 909: { /* string-join(list, delim) */
        Value d_val = vm_pop(vm), lst = vm_pop(vm);
        char buf[8192]; int pos = 0; int first = 1;
        const char* delim = "";  int dlen = 0;
        if (d_val.type == VAL_STRING) { VmString* ds = (VmString*)vm->heap.objects[d_val.as.ptr]->opaque.ptr;
            if (ds) { delim = ds->data; dlen = ds->byte_len; } }
        while (lst.type == VAL_PAIR && pos < 8000) {
            Value car = vm->heap.objects[lst.as.ptr]->cons.car;
            if (!first && dlen > 0 && pos + dlen < 8000) { memcpy(buf + pos, delim, dlen); pos += dlen; }
            first = 0;
            if (car.type == VAL_STRING) { VmString* cs = (VmString*)vm->heap.objects[car.as.ptr]->opaque.ptr;
                if (cs && pos + cs->byte_len < 8000) { memcpy(buf + pos, cs->data, cs->byte_len); pos += cs->byte_len; } }
            lst = vm->heap.objects[lst.as.ptr]->cons.cdr;
        }
        buf[pos] = 0;
        VmString* r = vm_string_from_cstr(&vm->heap.regions, buf);
        if (r) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, r); }
        else vm_push(vm, NIL_VAL); break; }

    /* ══════════════════════════════════════════════════════════════════════
     * System Information (1700-1719)
     * ══════════════════════════════════════════════════════════════════════ */

    case 1700: { /* os-type → "darwin", "linux", "windows", etc. */
#ifdef __APPLE__
        const char* os = "darwin";
#elif defined(_WIN32)
        const char* os = "windows";
#elif defined(__linux__)
        const char* os = "linux";
#elif defined(__FreeBSD__)
        const char* os = "freebsd";
#else
        const char* os = "unknown";
#endif
        VmString* s = vm_string_from_cstr(&vm->heap.regions, os);
        if (s) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, s); }
        else { vm_push(vm, NIL_VAL); }
        break;
    }

    case 1701: { /* os-arch → "arm64", "x86_64", etc. */
#if defined(__aarch64__) || defined(_M_ARM64)
        const char* arch = "arm64";
#elif defined(__x86_64__) || defined(_M_X64)
        const char* arch = "x86_64";
#elif defined(__i386__) || defined(_M_IX86)
        const char* arch = "x86";
#elif defined(__riscv)
        const char* arch = "riscv64";
#else
        const char* arch = "unknown";
#endif
        VmString* s = vm_string_from_cstr(&vm->heap.regions, arch);
        if (s) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, s); }
        else { vm_push(vm, NIL_VAL); }
        break;
    }

    case 1702: { /* home-directory → "/Users/foo" or "/home/foo" */
#ifndef ESHKOL_VM_WASM
        const char* home = getenv("HOME");
#ifdef _WIN32
        if (!home) home = getenv("USERPROFILE");
#endif
        if (home) {
            VmString* s = vm_string_from_cstr(&vm->heap.regions, home);
            if (s) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, s); break; }
        }
#endif
        vm_push(vm, NIL_VAL);
        break;
    }

    case 1703: { /* current-directory → cwd string */
#ifndef ESHKOL_VM_WASM
        char cwd[4096];
        if (getcwd(cwd, sizeof(cwd))) {
            VmString* s = vm_string_from_cstr(&vm->heap.regions, cwd);
            if (s) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, s); break; }
        }
#endif
        vm_push(vm, NIL_VAL);
        break;
    }

    case 1704: { /* set-current-directory!(path) → #t or #f */
#ifndef ESHKOL_VM_WASM
        Value path_val = vm_pop(vm);
        if (path_val.type == VAL_STRING) {
            VmString* ps = (VmString*)vm->heap.objects[path_val.as.ptr]->opaque.ptr;
            if (ps && chdir(ps->data) == 0) { vm_push(vm, BOOL_VAL(1)); break; }
        }
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    case 1705: { /* hostname → string */
#ifndef ESHKOL_VM_WASM
        char hostname[256];
        if (gethostname(hostname, sizeof(hostname)) == 0) {
            VmString* s = vm_string_from_cstr(&vm->heap.regions, hostname);
            if (s) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, s); break; }
        }
#endif
        vm_push(vm, NIL_VAL);
        break;
    }

    case 1706: { /* username → string */
#ifndef ESHKOL_VM_WASM
        const char* user = getenv("USER");
#ifdef _WIN32
        if (!user) user = getenv("USERNAME");
#endif
        if (user) {
            VmString* s = vm_string_from_cstr(&vm->heap.regions, user);
            if (s) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, s); break; }
        }
#endif
        vm_push(vm, NIL_VAL);
        break;
    }

    case 1707: { /* cpu-count → integer */
#ifndef ESHKOL_VM_WASM
#ifdef _WIN32
        SYSTEM_INFO si; GetSystemInfo(&si);
        vm_push(vm, INT_VAL(si.dwNumberOfProcessors));
#elif defined(_SC_NPROCESSORS_ONLN)
        long n = sysconf(_SC_NPROCESSORS_ONLN);
        vm_push(vm, INT_VAL(n > 0 ? n : 1));
#else
        vm_push(vm, INT_VAL(1));
#endif
#else
        vm_push(vm, INT_VAL(1));
#endif
        break;
    }

    case 1708: { /* executable-exists?(name) → #t or #f */
        Value name_val = vm_pop(vm);
#ifndef ESHKOL_VM_WASM
        if (name_val.type == VAL_STRING) {
            VmString* ns = (VmString*)vm->heap.objects[name_val.as.ptr]->opaque.ptr;
            if (ns) {
                /* Search PATH for the executable */
                const char* path_env = getenv("PATH");
                if (path_env) {
                    char buf[4096];
                    strncpy(buf, path_env, sizeof(buf) - 1); buf[sizeof(buf) - 1] = 0;
                    char* dir = strtok(buf, ":");
                    while (dir) {
                        char full[4096];
                        snprintf(full, sizeof(full), "%s/%s", dir, ns->data);
                        if (access(full, X_OK) == 0) {
                            vm_push(vm, BOOL_VAL(1)); goto done_1708;
                        }
                        dir = strtok(NULL, ":");
                    }
                }
            }
        }
#else
        (void)name_val;
#endif
        vm_push(vm, BOOL_VAL(0));
#ifndef ESHKOL_VM_WASM
        done_1708:
#endif
        break;
    }

    case 1709: { /* current-time-ms → integer (milliseconds since epoch) */
#ifndef ESHKOL_VM_WASM
        struct timeval tv;
        gettimeofday(&tv, NULL);
        int64_t ms = (int64_t)tv.tv_sec * 1000 + (int64_t)tv.tv_usec / 1000;
        vm_push(vm, INT_VAL(ms));
#else
        vm_push(vm, INT_VAL(0));
#endif
        break;
    }

    case 1710: { /* getpid → integer */
#ifndef ESHKOL_VM_WASM
        vm_push(vm, INT_VAL((int64_t)getpid()));
#else
        vm_push(vm, INT_VAL(0));
#endif
        break;
    }

    case 1711: { /* sleep-ms(milliseconds) → void */
        Value ms_val = vm_pop(vm);
        /* ESH-0228: type-check the argument. as_number() silently returns 0.0
         * for non-numeric values, so a bad argument used to no-op instead of
         * signalling an error; match the AOT/JIT path and reject non-numbers
         * cleanly (the VM's runtime-error idiom: message + vm->error = 1). */
        if (ms_val.type != VAL_INT && ms_val.type != VAL_FLOAT) {
            fprintf(stderr, "ERROR: sleep-ms: expected a number\n");
            vm->error = 1;
            break;
        }
#ifndef ESHKOL_VM_WASM
        int64_t ms = (int64_t)as_number(ms_val);
        if (ms > 0) {
            struct timespec ts;
            ts.tv_sec = ms / 1000;
            ts.tv_nsec = (ms % 1000) * 1000000L;
            nanosleep(&ts, NULL);
        }
#else
        (void)ms_val;
#endif
        vm_push(vm, NIL_VAL);
        break;
    }

    case 1712: { /* setenv(name, value) → #t or #f */
        Value val_v = vm_pop(vm), name_v = vm_pop(vm);
#ifndef ESHKOL_VM_WASM
        if (name_v.type == VAL_STRING && val_v.type == VAL_STRING) {
            VmString* ns = (VmString*)vm->heap.objects[name_v.as.ptr]->opaque.ptr;
            VmString* vs = (VmString*)vm->heap.objects[val_v.as.ptr]->opaque.ptr;
            if (ns && vs && setenv(ns->data, vs->data, 1) == 0) {
                vm_push(vm, BOOL_VAL(1)); break;
            }
        }
#else
        (void)val_v; (void)name_v;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    case 1713: { /* unsetenv(name) → #t or #f */
        Value name_v = vm_pop(vm);
#ifndef ESHKOL_VM_WASM
        if (name_v.type == VAL_STRING) {
            VmString* ns = (VmString*)vm->heap.objects[name_v.as.ptr]->opaque.ptr;
            if (ns && unsetenv(ns->data) == 0) {
                vm_push(vm, BOOL_VAL(1)); break;
            }
        }
#else
        (void)name_v;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    case VM_NATIVE_CHECK_ASCRIPTION: {
        Value mask = vm_pop(vm);
        Value value = vm_pop(vm);
        if (mask.type != VAL_INT ||
            !((uint64_t)mask.as.i & eshkol_tag_bit(vm_value_type_name_id(vm, value)))) {
            vm_raise_error_msg(vm, "the: value does not satisfy the ascribed type");
        } else {
            vm_push(vm, value);
        }
        break;
    }

    case 2243: { /* type-name(v): the value's type as a symbol */
        Value v = vm_pop(vm);
        VmString* name = vm_string_from_cstr(&vm->heap.regions,
            eshkol_type_name_spelling(vm_value_type_name_id(vm, v)));
        if (name) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_SYMBOL, name); }
        else vm_push(vm, NIL_VAL);
        break;
    }

    case 2242: { /* _std-port-parameter(which): the standard port parameter
                  * object -- 0 input, 1 output, 2 error (R7RS 6.13.1) */
        Value which = vm_pop(vm);
        Value parameter = vm_std_port_parameter(vm, which.type == VAL_INT ? (int)which.as.i : -1);
        if (parameter.type != VAL_PARAMETER_OBJ) {
            vm_raise_error_msg(vm, "_std-port-parameter: expected 0, 1 or 2");
            break;
        }
        vm_push(vm, parameter);
        break;
    }

    case 1714: { /* current-error-port → port for stderr */
        VM_PUSH_HEAP_OPAQUE(vm, HEAP_PORT, VAL_PORT, vm_port_current_error());
        break;
    }

    case 1715: { /* get-environment-variable(name) → string or #f */
        Value name_val = vm_pop(vm);
#ifndef ESHKOL_VM_WASM
        if (name_val.type == VAL_STRING) {
            VmString* ns = (VmString*)vm->heap.objects[name_val.as.ptr]->opaque.ptr;
            if (ns) {
                const char* val = getenv(ns->data);
                if (val) {
                    VmString* s = vm_string_from_cstr(&vm->heap.regions, val);
                    if (s) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, s); break; }
                }
            }
        }
#else
        (void)name_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    case 1716: { /* delete-file(path) — alias for 600 but with proper registration */
        Value path_val = vm_pop(vm);
#ifndef ESHKOL_VM_WASM
        if (path_val.type == VAL_STRING) {
            VmString* ps = (VmString*)vm->heap.objects[path_val.as.ptr]->opaque.ptr;
            if (ps && unlink(ps->data) == 0) { vm_push(vm, BOOL_VAL(1)); break; }
        }
#else
        (void)path_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    /* ══════════════════════════════════════════════════════════════════════
     * Path Manipulation (1720-1739)
     * ══════════════════════════════════════════════════════════════════════ */

    case 1720: { /* path-join(a, b) → string */
        Value b_val = vm_pop(vm), a_val = vm_pop(vm);
        if (a_val.type == VAL_STRING && b_val.type == VAL_STRING) {
            VmString* as = (VmString*)vm->heap.objects[a_val.as.ptr]->opaque.ptr;
            VmString* bs = (VmString*)vm->heap.objects[b_val.as.ptr]->opaque.ptr;
            if (as && bs) {
                char buf[4096];
                int alen = (int)strlen(as->data);
                if (alen > 0 && vm_path_is_separator(as->data[alen - 1]))
                    snprintf(buf, sizeof(buf), "%s%s", as->data, bs->data);
                else
                    snprintf(buf, sizeof(buf), "%s%c%s", as->data, vm_path_separator(), bs->data);
                VmString* s = vm_string_from_cstr(&vm->heap.regions, buf);
                if (s) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, s); break; }
            }
        }
        vm_push(vm, NIL_VAL);
        break;
    }

    case 1721: { /* path-dirname(path) → string */
        Value path_val = vm_pop(vm);
        if (path_val.type == VAL_STRING) {
            VmString* ps = (VmString*)vm->heap.objects[path_val.as.ptr]->opaque.ptr;
            if (ps) {
                char buf[4096];
                strncpy(buf, ps->data, sizeof(buf) - 1); buf[sizeof(buf) - 1] = 0;
                /* Find last path separator. */
                char* last_slash = (char*)vm_path_last_separator(buf);
                if (last_slash) {
#ifdef _WIN32
                    if (last_slash == buf ||
                        (last_slash == buf + 2 && isalpha((unsigned char)buf[0]) && buf[1] == ':')) {
                        last_slash[1] = 0; /* root "\\" or "C:\\" */
                    } else {
                        *last_slash = 0;
                    }
#else
                    if (last_slash == buf) buf[1] = 0; /* root "/" */
                    else *last_slash = 0;
#endif
                } else {
                    strcpy(buf, ".");
                }
                VmString* s = vm_string_from_cstr(&vm->heap.regions, buf);
                if (s) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, s); break; }
            }
        }
        vm_push(vm, NIL_VAL);
        break;
    }

    case 1722: { /* path-basename(path) → string */
        Value path_val = vm_pop(vm);
        if (path_val.type == VAL_STRING) {
            VmString* ps = (VmString*)vm->heap.objects[path_val.as.ptr]->opaque.ptr;
            if (ps) {
                const char* last_slash = vm_path_last_separator(ps->data);
                const char* base = last_slash ? last_slash + 1 : ps->data;
                VmString* s = vm_string_from_cstr(&vm->heap.regions, base);
                if (s) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, s); break; }
            }
        }
        vm_push(vm, NIL_VAL);
        break;
    }

    case 1723: { /* path-extname(path) → string (e.g., ".txt") or "" */
        Value path_val = vm_pop(vm);
        if (path_val.type == VAL_STRING) {
            VmString* ps = (VmString*)vm->heap.objects[path_val.as.ptr]->opaque.ptr;
            if (ps) {
                const char* base = vm_path_last_separator(ps->data);
                if (!base) base = ps->data; else base++;
                const char* dot = strrchr(base, '.');
                const char* ext = (dot && dot != base) ? dot : "";
                VmString* s = vm_string_from_cstr(&vm->heap.regions, ext);
                if (s) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, s); break; }
            }
        }
        vm_push(vm, NIL_VAL);
        break;
    }

    case 1724: { /* path-is-absolute?(path) → #t or #f */
        Value path_val = vm_pop(vm);
        if (path_val.type == VAL_STRING) {
            VmString* ps = (VmString*)vm->heap.objects[path_val.as.ptr]->opaque.ptr;
            if (ps && vm_path_is_absolute_native(ps->data)) {
                vm_push(vm, BOOL_VAL(1)); break;
            }
        }
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    case 1725: { /* path-normalize(path) → string with resolved . and .. */
        Value path_val = vm_pop(vm);
        if (path_val.type == VAL_STRING) {
            VmString* ps = (VmString*)vm->heap.objects[path_val.as.ptr]->opaque.ptr;
            if (ps) {
                char result[4096];
                if (vm_path_normalize_cstr(ps->data, result, sizeof(result))) {
                    VmString* s = vm_string_from_cstr(&vm->heap.regions, result);
                    if (s) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, s); break; }
                }
            }
        }
        vm_push(vm, NIL_VAL);
        break;
    }

    case 1726: { /* realpath(path) → resolved absolute path string */
        Value path_val = vm_pop(vm);
#ifndef ESHKOL_VM_WASM
        if (path_val.type == VAL_STRING) {
            VmString* ps = (VmString*)vm->heap.objects[path_val.as.ptr]->opaque.ptr;
            if (ps) {
#ifdef _WIN32
                char resolved[4096];
                DWORD written = GetFullPathNameA(ps->data, (DWORD)sizeof(resolved), resolved, NULL);
                if (written > 0 && written < (DWORD)sizeof(resolved)) {
                    VmString* s = vm_string_from_cstr(&vm->heap.regions, resolved);
                    if (s) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, s); break; }
                }
#else
                char resolved[4096];
                if (realpath(ps->data, resolved)) {
                    VmString* s = vm_string_from_cstr(&vm->heap.regions, resolved);
                    if (s) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, s); break; }
                }
#endif
            }
        }
#else
        (void)path_val;
#endif
        vm_push(vm, NIL_VAL);
        break;
    }

    case 1727: { /* path-relative(from, to) → string */
        Value to_val = vm_pop(vm), from_val = vm_pop(vm);
        if (from_val.type == VAL_STRING && to_val.type == VAL_STRING) {
            VmString* fs = (VmString*)vm->heap.objects[from_val.as.ptr]->opaque.ptr;
            VmString* ts = (VmString*)vm->heap.objects[to_val.as.ptr]->opaque.ptr;
            if (fs && ts) {
                char result[4096];
                if (vm_path_relative_cstr(fs->data, ts->data, result, sizeof(result))) {
                    VmString* s = vm_string_from_cstr(&vm->heap.regions, result);
                    if (s) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, s); break; }
                }
            }
        }
        vm_push(vm, NIL_VAL);
        break;
    }

    case 1728: { /* path-resolve(base, rel) → normalized absolute/relative path */
        Value rel_val = vm_pop(vm), base_val = vm_pop(vm);
        if (base_val.type == VAL_STRING && rel_val.type == VAL_STRING) {
            VmString* bs = (VmString*)vm->heap.objects[base_val.as.ptr]->opaque.ptr;
            VmString* rs = (VmString*)vm->heap.objects[rel_val.as.ptr]->opaque.ptr;
            if (bs && rs) {
                char joined[4096];
                char result[4096];
                const char* input = rs->data;
                if (!vm_path_is_absolute_native(rs->data)) {
                    int n = snprintf(joined, sizeof(joined), "%s%c%s",
                                     bs->data, vm_path_separator(), rs->data);
                    if (n <= 0 || n >= (int)sizeof(joined)) {
                        vm_push(vm, NIL_VAL);
                        break;
                    }
                    input = joined;
                }
                if (vm_path_normalize_cstr(input, result, sizeof(result))) {
                    VmString* s = vm_string_from_cstr(&vm->heap.regions, result);
                    if (s) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, s); break; }
                }
            }
        }
        vm_push(vm, NIL_VAL);
        break;
    }

    /* ══════════════════════════════════════════════════════════════════════
     * Filesystem Operations (1740-1769)
     * ══════════════════════════════════════════════════════════════════════ */

    case 1740: { /* file-size(path) → integer (bytes) or #f */
        Value path_val = vm_pop(vm);
#ifndef ESHKOL_VM_WASM
        if (path_val.type == VAL_STRING) {
            VmString* ps = (VmString*)vm->heap.objects[path_val.as.ptr]->opaque.ptr;
            if (ps) {
                struct stat st;
                if (stat(ps->data, &st) == 0) {
                    vm_push(vm, INT_VAL((int64_t)st.st_size));
                    break;
                }
            }
        }
#else
        (void)path_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    case 1741: { /* file-stat(path) → list: (size mtime-sec type-char) or #f
                  * type-char: 'f' = regular, 'd' = directory, 'l' = symlink, '?' = other */
        Value path_val = vm_pop(vm);
#ifndef ESHKOL_VM_WASM
        if (path_val.type == VAL_STRING) {
            VmString* ps = (VmString*)vm->heap.objects[path_val.as.ptr]->opaque.ptr;
            if (ps) {
                struct stat st;
                if (lstat(ps->data, &st) == 0) {
                    char type_ch = '?';
                    if (S_ISREG(st.st_mode)) type_ch = 'f';
                    else if (S_ISDIR(st.st_mode)) type_ch = 'd';
                    else if (S_ISLNK(st.st_mode)) type_ch = 'l';

                    /* Preserve the original (size seconds type) prefix and
                     * append (mtime-ns device inode), matching the native
                     * system builtin's file-stat contract. */
                    char type_str[2] = { type_ch, 0 };
                    VmString* ts = vm_string_from_cstr(&vm->heap.regions, type_str);
                    if (!ts) { vm_push(vm, BOOL_VAL(0)); break; }

                    int64_t mtime_ns;
#ifdef __APPLE__
                    mtime_ns = (int64_t)st.st_mtimespec.tv_sec * 1000000000LL +
                               (int64_t)st.st_mtimespec.tv_nsec;
#else
                    mtime_ns = (int64_t)st.st_mtim.tv_sec * 1000000000LL +
                               (int64_t)st.st_mtim.tv_nsec;
#endif
                    int32_t t_sp = heap_alloc(&vm->heap); if (t_sp < 0) { vm_push(vm, BOOL_VAL(0)); break; }
                    vm->heap.objects[t_sp]->type = HEAP_STRING;
                    vm->heap.objects[t_sp]->opaque.ptr = ts;

                    int32_t c6 = heap_alloc(&vm->heap); if (c6 < 0) { vm_push(vm, BOOL_VAL(0)); break; }
                    vm->heap.objects[c6]->type = HEAP_CONS;
                    vm->heap.objects[c6]->cons.car = INT_VAL((int64_t)st.st_ino);
                    vm->heap.objects[c6]->cons.cdr = NIL_VAL;

                    int32_t c5 = heap_alloc(&vm->heap); if (c5 < 0) { vm_push(vm, BOOL_VAL(0)); break; }
                    vm->heap.objects[c5]->type = HEAP_CONS;
                    vm->heap.objects[c5]->cons.car = INT_VAL((int64_t)st.st_dev);
                    vm->heap.objects[c5]->cons.cdr = PAIR_VAL(c6);

                    int32_t c4 = heap_alloc(&vm->heap); if (c4 < 0) { vm_push(vm, BOOL_VAL(0)); break; }
                    vm->heap.objects[c4]->type = HEAP_CONS;
                    vm->heap.objects[c4]->cons.car = INT_VAL(mtime_ns);
                    vm->heap.objects[c4]->cons.cdr = PAIR_VAL(c5);

                    int32_t c3 = heap_alloc(&vm->heap); if (c3 < 0) { vm_push(vm, BOOL_VAL(0)); break; }
                    vm->heap.objects[c3]->type = HEAP_CONS;
                    vm->heap.objects[c3]->cons.car = (Value){.type = VAL_STRING, .as.ptr = t_sp};
                    vm->heap.objects[c3]->cons.cdr = PAIR_VAL(c4);

                    int32_t c2 = heap_alloc(&vm->heap); if (c2 < 0) { vm_push(vm, BOOL_VAL(0)); break; }
                    vm->heap.objects[c2]->type = HEAP_CONS;
                    vm->heap.objects[c2]->cons.car = INT_VAL((int64_t)st.st_mtime);
                    vm->heap.objects[c2]->cons.cdr = PAIR_VAL(c3);

                    int32_t c1 = heap_alloc(&vm->heap); if (c1 < 0) { vm_push(vm, BOOL_VAL(0)); break; }
                    vm->heap.objects[c1]->type = HEAP_CONS;
                    vm->heap.objects[c1]->cons.car = INT_VAL((int64_t)st.st_size);
                    vm->heap.objects[c1]->cons.cdr = PAIR_VAL(c2);

                    vm_push(vm, PAIR_VAL(c1));
                    break;
                }
            }
        }
#else
        (void)path_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    case 1742: { /* file-rename(old, new) → #t or #f */
        Value new_val = vm_pop(vm), old_val = vm_pop(vm);
#ifndef ESHKOL_VM_WASM
        if (old_val.type == VAL_STRING && new_val.type == VAL_STRING) {
            VmString* os = (VmString*)vm->heap.objects[old_val.as.ptr]->opaque.ptr;
            VmString* ns = (VmString*)vm->heap.objects[new_val.as.ptr]->opaque.ptr;
            if (os && ns) {
#ifdef _WIN32
                if (MoveFileExA(os->data, ns->data, MOVEFILE_REPLACE_EXISTING | MOVEFILE_COPY_ALLOWED)) {
                    vm_push(vm, BOOL_VAL(1)); break;
                }
#else
                if (rename(os->data, ns->data) == 0) {
                    vm_push(vm, BOOL_VAL(1)); break;
                }
#endif
            }
        }
#else
        (void)new_val; (void)old_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    case 1743: { /* file-copy(src, dst) → #t or #f */
        Value dst_val = vm_pop(vm), src_val = vm_pop(vm);
#ifndef ESHKOL_VM_WASM
        if (src_val.type == VAL_STRING && dst_val.type == VAL_STRING) {
            VmString* ss = (VmString*)vm->heap.objects[src_val.as.ptr]->opaque.ptr;
            VmString* ds = (VmString*)vm->heap.objects[dst_val.as.ptr]->opaque.ptr;
            if (ss && ds) {
                FILE* fin = fopen(ss->data, "rb");
                FILE* fout = fin ? fopen(ds->data, "wb") : NULL;
                if (fin && fout) {
                    char cbuf[8192];
                    size_t n;
                    while ((n = fread(cbuf, 1, sizeof(cbuf), fin)) > 0)
                        fwrite(cbuf, 1, n, fout);
                    fclose(fin); fclose(fout);
                    vm_push(vm, BOOL_VAL(1)); break;
                }
                if (fin) fclose(fin);
                if (fout) fclose(fout);
            }
        }
#else
        (void)dst_val; (void)src_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    case 1744: { /* mkdir-recursive(path) → #t or #f */
        Value path_val = vm_pop(vm);
#ifndef ESHKOL_VM_WASM
        if (path_val.type == VAL_STRING) {
            VmString* ps = (VmString*)vm->heap.objects[path_val.as.ptr]->opaque.ptr;
            if (ps) {
                char buf[4096];
                strncpy(buf, ps->data, sizeof(buf) - 1); buf[sizeof(buf) - 1] = 0;
                /* Create each component */
                int ok = 1;
                for (char* p = buf + 1; *p; p++) {
                    if (*p == '/') {
                        *p = 0;
                        if (mkdir(buf, 0755) != 0 && errno != EEXIST) { ok = 0; break; }
                        *p = '/';
                    }
                }
                if (ok && mkdir(buf, 0755) != 0 && errno != EEXIST) ok = 0;
                if (ok || errno == EEXIST) { vm_push(vm, BOOL_VAL(1)); break; }
            }
        }
#else
        (void)path_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    case 1745: { /* file-chmod(path, mode) → #t or #f (mode is integer, e.g. 0o755 = 493) */
        Value mode_val = vm_pop(vm), path_val = vm_pop(vm);
#ifndef ESHKOL_VM_WASM
        if (path_val.type == VAL_STRING) {
            VmString* ps = (VmString*)vm->heap.objects[path_val.as.ptr]->opaque.ptr;
            if (ps && chmod(ps->data, (mode_t)as_number(mode_val)) == 0) {
                vm_push(vm, BOOL_VAL(1)); break;
            }
        }
#else
        (void)mode_val; (void)path_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    case 1746: { /* symlink-create(target, linkpath) → #t or #f */
        Value link_val = vm_pop(vm), target_val = vm_pop(vm);
#ifndef ESHKOL_VM_WASM
        if (target_val.type == VAL_STRING && link_val.type == VAL_STRING) {
            VmString* ts = (VmString*)vm->heap.objects[target_val.as.ptr]->opaque.ptr;
            VmString* ls = (VmString*)vm->heap.objects[link_val.as.ptr]->opaque.ptr;
            if (ts && ls && symlink(ts->data, ls->data) == 0) {
                vm_push(vm, BOOL_VAL(1)); break;
            }
        }
#else
        (void)link_val; (void)target_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    case 1747: { /* symlink-read(linkpath) → target string or #f */
        Value path_val = vm_pop(vm);
#ifndef ESHKOL_VM_WASM
        if (path_val.type == VAL_STRING) {
            VmString* ps = (VmString*)vm->heap.objects[path_val.as.ptr]->opaque.ptr;
            if (ps) {
                char buf[4096];
                ssize_t len = readlink(ps->data, buf, sizeof(buf) - 1);
                if (len > 0) {
                    buf[len] = 0;
                    VmString* s = vm_string_from_cstr(&vm->heap.regions, buf);
                    if (s) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, s); break; }
                }
            }
        }
#else
        (void)path_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    case 1748: { /* directory-walk(path) → flat list of all file paths (recursive) */
        Value path_val = vm_pop(vm);
#ifndef ESHKOL_VM_WASM
        if (path_val.type == VAL_STRING) {
            VmString* ps = (VmString*)vm->heap.objects[path_val.as.ptr]->opaque.ptr;
            if (ps) {
                /* BFS using a simple stack of directories to visit */
                Value result = NIL_VAL;
                /* This dispatcher also runs on small pthread stacks. */
                char (*dirs)[4096] = malloc(256 * sizeof(*dirs));
                if (!dirs) {
                    vm_raise_error_msg(vm, "directory-walk: allocation failed");
                    break;
                }
                int dir_count = 0;
                strncpy(dirs[0], ps->data, 4095); dirs[0][4095] = 0;
                dir_count = 1;
                int dir_idx = 0;
                while (dir_idx < dir_count && dir_count < 256) {
                    DIR* d = opendir(dirs[dir_idx]);
                    dir_idx++;
                    if (!d) continue;
                    struct dirent* ent;
                    while ((ent = readdir(d)) != NULL) {
                        if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0) continue;
                        char full[4096];
                        snprintf(full, sizeof(full), "%s/%s", dirs[dir_idx - 1], ent->d_name);
                        struct stat st;
                        if (stat(full, &st) == 0 && S_ISDIR(st.st_mode) && dir_count < 256) {
                            strncpy(dirs[dir_count], full, 4095);
                            dirs[dir_count][4095] = 0;
                            dir_count++;
                        }
                        /* Add to result list */
                        VmString* s = vm_string_from_cstr(&vm->heap.regions, full);
                        if (!s) continue;
                        int32_t sp = heap_alloc(&vm->heap); if (sp < 0) continue;
                        vm->heap.objects[sp]->type = HEAP_STRING;
                        vm->heap.objects[sp]->opaque.ptr = s;
                        int32_t cp = heap_alloc(&vm->heap); if (cp < 0) continue;
                        vm->heap.objects[cp]->type = HEAP_CONS;
                        vm->heap.objects[cp]->cons.car = (Value){.type = VAL_STRING, .as.ptr = sp};
                        vm->heap.objects[cp]->cons.cdr = result;
                        result = PAIR_VAL(cp);
                    }
                    closedir(d);
                }
                free(dirs);
                vm_push(vm, result);
                break;
            }
        }
#else
        (void)path_val;
#endif
        vm_push(vm, NIL_VAL);
        break;
    }

    case 1749: { /* directory-delete-recursive(path) → #t or #f */
        Value path_val = vm_pop(vm);
#ifndef ESHKOL_VM_WASM
        if (path_val.type == VAL_STRING) {
            VmString* ps = (VmString*)vm->heap.objects[path_val.as.ptr]->opaque.ptr;
            if (ps) {
                if (!vm_directory_delete_forbidden_root(ps->data) &&
                    vm_directory_delete_recursive_posix(ps->data, 0)) {
                    vm_push(vm, BOOL_VAL(1));
                    break;
                }
            }
        }
#else
        (void)path_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    case 1750: { /* mkstemp(template) → (fd . path) or #f
                  * Template should end with XXXXXX */
        Value tmpl_val = vm_pop(vm);
#ifndef ESHKOL_VM_WASM
        if (tmpl_val.type == VAL_STRING) {
            VmString* ts = (VmString*)vm->heap.objects[tmpl_val.as.ptr]->opaque.ptr;
            if (ts) {
                char buf[4096];
                strncpy(buf, ts->data, sizeof(buf) - 1); buf[sizeof(buf) - 1] = 0;
                int fd = mkstemp(buf);
                if (fd >= 0) {
                    VmString* ps = vm_string_from_cstr(&vm->heap.regions, buf);
                    if (ps) {
                        int32_t sp = heap_alloc(&vm->heap); if (sp >= 0) {
                            vm->heap.objects[sp]->type = HEAP_STRING;
                            vm->heap.objects[sp]->opaque.ptr = ps;
                            int32_t cp = heap_alloc(&vm->heap); if (cp >= 0) {
                                vm->heap.objects[cp]->type = HEAP_CONS;
                                vm->heap.objects[cp]->cons.car = INT_VAL(fd);
                                vm->heap.objects[cp]->cons.cdr = (Value){.type = VAL_STRING, .as.ptr = sp};
                                vm_push(vm, PAIR_VAL(cp)); break;
                            }
                        }
                    }
                    close(fd);
                }
            }
        }
#else
        (void)tmpl_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    case 1751: { /* mkdtemp(template) → path string or #f */
        Value tmpl_val = vm_pop(vm);
#ifndef ESHKOL_VM_WASM
        if (tmpl_val.type == VAL_STRING) {
            VmString* ts = (VmString*)vm->heap.objects[tmpl_val.as.ptr]->opaque.ptr;
            if (ts) {
                char buf[4096];
                strncpy(buf, ts->data, sizeof(buf) - 1); buf[sizeof(buf) - 1] = 0;
                if (mkdtemp(buf)) {
                    VmString* s = vm_string_from_cstr(&vm->heap.regions, buf);
                    if (s) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, s); break; }
                }
            }
        }
#else
        (void)tmpl_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    case 1752: { /* file-mtime(path) → integer seconds or #f */
        Value path_val = vm_pop(vm);
#ifndef ESHKOL_VM_WASM
        if (path_val.type == VAL_STRING) {
            VmString* ps = (VmString*)vm->heap.objects[path_val.as.ptr]->opaque.ptr;
            if (ps) {
                struct stat st;
                if (stat(ps->data, &st) == 0) {
                    vm_push(vm, INT_VAL((int64_t)st.st_mtime));
                    break;
                }
            }
        }
#else
        (void)path_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    case 1753: { /* file-atime(path) → integer seconds or #f */
        Value path_val = vm_pop(vm);
#ifndef ESHKOL_VM_WASM
        if (path_val.type == VAL_STRING) {
            VmString* ps = (VmString*)vm->heap.objects[path_val.as.ptr]->opaque.ptr;
            if (ps) {
                struct stat st;
                if (stat(ps->data, &st) == 0) {
                    vm_push(vm, INT_VAL((int64_t)st.st_atime));
                    break;
                }
            }
        }
#else
        (void)path_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    case 1754: { /* file-lock(fd) → #t or #f */
        Value fd_val = vm_pop(vm);
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
        struct flock fl;
        memset(&fl, 0, sizeof(fl));
        fl.l_type = F_WRLCK;
        fl.l_whence = SEEK_SET;
        if (fcntl((int)as_number(fd_val), F_SETLK, &fl) != -1) {
            vm_push(vm, BOOL_VAL(1));
            break;
        }
#else
        (void)fd_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    case 1755: { /* file-unlock(fd) → #t or #f */
        Value fd_val = vm_pop(vm);
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
        struct flock fl;
        memset(&fl, 0, sizeof(fl));
        fl.l_type = F_UNLCK;
        fl.l_whence = SEEK_SET;
        if (fcntl((int)as_number(fd_val), F_SETLK, &fl) != -1) {
            vm_push(vm, BOOL_VAL(1));
            break;
        }
#else
        (void)fd_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    case 1756: { /* glob-expand(pattern) → newline-separated string or nil */
        Value pattern_val = vm_pop(vm);
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
        if (pattern_val.type == VAL_STRING) {
            VmString* ps = (VmString*)vm->heap.objects[pattern_val.as.ptr]->opaque.ptr;
            if (ps) {
                glob_t g;
                memset(&g, 0, sizeof(g));
                int rc = glob(ps->data, GLOB_NOSORT | GLOB_TILDE, NULL, &g);
                if (rc == 0 && g.gl_pathc > 0) {
                    size_t total = 0;
                    for (size_t i = 0; i < g.gl_pathc; i++)
                        total += strlen(g.gl_pathv[i]) + 1;
                    char* buf = (char*)malloc(total + 1);
                    if (buf) {
                        char* p = buf;
                        for (size_t i = 0; i < g.gl_pathc; i++) {
                            size_t len = strlen(g.gl_pathv[i]);
                            memcpy(p, g.gl_pathv[i], len);
                            p += len;
                            *p++ = '\n';
                        }
                        if (p > buf) p[-1] = 0;
                        else *p = 0;
                        VmString* s = vm_string_from_cstr(&vm->heap.regions, buf);
                        free(buf);
                        globfree(&g);
                        if (s) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, s); break; }
                    } else {
                        globfree(&g);
                    }
                } else {
                    globfree(&g);
                }
            }
        }
#else
        (void)pattern_val;
#endif
        vm_push(vm, NIL_VAL);
        break;
    }

    case 1757: { /* glob-match(pattern, path) → #t or #f */
        Value path_val = vm_pop(vm), pattern_val = vm_pop(vm);
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
        if (pattern_val.type == VAL_STRING && path_val.type == VAL_STRING) {
            VmString* ps = (VmString*)vm->heap.objects[pattern_val.as.ptr]->opaque.ptr;
            VmString* ss = (VmString*)vm->heap.objects[path_val.as.ptr]->opaque.ptr;
            if (ps && ss && fnmatch(ps->data, ss->data, 0) == 0) {
                vm_push(vm, BOOL_VAL(1));
                break;
            }
        }
#else
        (void)path_val; (void)pattern_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    case 1758: { /* file-mmap(path, offset, length) → bytevector or #f */
        Value len_val = vm_pop(vm), offset_val = vm_pop(vm), path_val = vm_pop(vm);
        int64_t offset = (int64_t)as_number(offset_val);
        int64_t len = (int64_t)as_number(len_val);
        if (path_val.type == VAL_STRING) {
            HeapObject* obj = VM_VALIDATE_HEAP(vm, path_val);
            VmString* ps = (obj && obj->type == HEAP_STRING)
                ? (VmString*)obj->opaque.ptr
                : NULL;
            if (ps) {
                VmBytevector* bv = vm_file_mmap_copy_to_bytevector(vm, ps->data, offset, len);
                if (bv) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_BYTEVECTOR, VAL_BYTEVECTOR, bv); break; }
            }
        }
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    case 1759: { /* file-munmap(bytevector) → void
                  * The standalone VM returns arena-owned bytevectors from
                  * file-mmap after copying mapped bytes, so unmap is a no-op. */
        (void)vm_pop(vm);
        vm_push(vm, (Value){.type = VAL_VOID});
        break;
    }

    case 1760: { /* make-temp-file(prefix, suffix, dir) → path or #f */
        Value dir_val = vm_pop(vm), suffix_val = vm_pop(vm), prefix_val = vm_pop(vm);
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
        VmString* prefix = vm_value_as_string(vm, prefix_val);
        VmString* suffix = vm_value_as_string(vm, suffix_val);
        VmString* dir = vm_value_as_string(vm, dir_val);
        const char* dir_path = (dir && dir->data && dir->byte_len > 0) ? dir->data : getenv("TMPDIR");
        if (!dir_path || !*dir_path) dir_path = "/tmp";
        if (prefix && prefix->data && suffix && suffix->data) {
            const char* sep = (dir_path[strlen(dir_path) - 1] == '/') ? "" : "/";
            struct timeval tv;
            int created = 0;
            gettimeofday(&tv, NULL);
            for (int i = 0; i < 128; i++) {
                char path[4096];
                uint64_t nonce = ((uint64_t)(uint32_t)getpid() << 32) ^
                                 (uint64_t)tv.tv_usec ^ ((uint64_t)i * 0x9e3779b97f4a7c15ULL);
                int n = snprintf(path, sizeof(path), "%s%s%s%016llx%s",
                                 dir_path, sep, prefix->data,
                                 (unsigned long long)nonce, suffix->data);
                if (n <= 0 || n >= (int)sizeof(path)) break;
                int fd = open(path, O_CREAT | O_EXCL | O_RDWR, 0600);
                if (fd >= 0) {
                    close(fd);
                    Value path_value = vm_string_value(vm, path, -1);
                    if (path_value.type == VAL_STRING) {
                        vm_push(vm, path_value);
                        created = 1;
                    } else {
                        (void)unlink(path);
                    }
                    break;
                }
                if (errno != EEXIST) break;
            }
            if (created) break;
        }
#else
        (void)dir_val; (void)suffix_val; (void)prefix_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    case 1761: { /* make-temp-dir(prefix, dir) → path or #f */
        Value dir_val = vm_pop(vm), prefix_val = vm_pop(vm);
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
        VmString* prefix = vm_value_as_string(vm, prefix_val);
        VmString* dir = vm_value_as_string(vm, dir_val);
        const char* dir_path = (dir && dir->data && dir->byte_len > 0) ? dir->data : getenv("TMPDIR");
        if (!dir_path || !*dir_path) dir_path = "/tmp";
        if (prefix && prefix->data) {
            const char* sep = (dir_path[strlen(dir_path) - 1] == '/') ? "" : "/";
            struct timeval tv;
            int created = 0;
            gettimeofday(&tv, NULL);
            for (int i = 0; i < 128; i++) {
                char path[4096];
                uint64_t nonce = ((uint64_t)(uint32_t)getpid() << 32) ^
                                 (uint64_t)tv.tv_usec ^ ((uint64_t)i * 0x9e3779b97f4a7c15ULL);
                int n = snprintf(path, sizeof(path), "%s%s%s%016llx",
                                 dir_path, sep, prefix->data,
                                 (unsigned long long)nonce);
                if (n <= 0 || n >= (int)sizeof(path)) break;
                if (mkdir(path, 0700) == 0) {
                    Value path_value = vm_string_value(vm, path, -1);
                    if (path_value.type == VAL_STRING) {
                        vm_push(vm, path_value);
                        created = 1;
                    } else {
                        (void)rmdir(path);
                    }
                    break;
                }
                if (errno != EEXIST) break;
            }
            if (created) break;
        }
#else
        (void)dir_val; (void)prefix_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    /* ══════════════════════════════════════════════════════════════════════
     * Shell Utilities (1770-1779)
     * ══════════════════════════════════════════════════════════════════════ */

    case 1770: { /* shell-quote(str) → single-quoted shell-safe string */
        Value str_val = vm_pop(vm);
        if (str_val.type == VAL_STRING) {
            VmString* ss = (VmString*)vm->heap.objects[str_val.as.ptr]->opaque.ptr;
            if (ss) {
                /* POSIX shell quoting: wrap in single quotes, escape internal ' as '\'' */
                char buf[8192];
                int pos = 0;
                buf[pos++] = '\'';
                for (const char* c = ss->data; *c && pos < 8180; c++) {
                    if (*c == '\'') {
                        buf[pos++] = '\''; buf[pos++] = '\\';
                        buf[pos++] = '\''; buf[pos++] = '\'';
                    } else {
                        buf[pos++] = *c;
                    }
                }
                buf[pos++] = '\'';
                buf[pos] = 0;
                VmString* s = vm_string_from_cstr(&vm->heap.regions, buf);
                if (s) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, s); break; }
            }
        }
        vm_push(vm, NIL_VAL);
        break;
    }

    case 1771: { /* shell-split(str) → list of strings (basic word splitting) */
        Value str_val = vm_pop(vm);
        if (str_val.type == VAL_STRING) {
            VmString* ss = (VmString*)vm->heap.objects[str_val.as.ptr]->opaque.ptr;
            if (ss) {
                Value result = NIL_VAL;
                char buf[4096];
                strncpy(buf, ss->data, sizeof(buf) - 1); buf[sizeof(buf) - 1] = 0;
                /* Collect words in reverse, then reverse the list */
                char* words[256]; int nwords = 0;
                char* p = buf;
                while (*p && nwords < 256) {
                    while (*p == ' ' || *p == '\t') p++;
                    if (!*p) break;
                    char quote = 0;
                    if (*p == '\'' || *p == '"') { quote = *p; p++; }
                    char* start = p;
                    if (quote) {
                        while (*p && *p != quote) p++;
                        if (*p) *p++ = 0;
                    } else {
                        while (*p && *p != ' ' && *p != '\t') p++;
                        if (*p) *p++ = 0;
                    }
                    words[nwords++] = start;
                }
                /* Build list in order */
                for (int i = nwords - 1; i >= 0; i--) {
                    VmString* ws = vm_string_from_cstr(&vm->heap.regions, words[i]);
                    if (!ws) continue;
                    int32_t sp = heap_alloc(&vm->heap); if (sp < 0) continue;
                    vm->heap.objects[sp]->type = HEAP_STRING;
                    vm->heap.objects[sp]->opaque.ptr = ws;
                    int32_t cp = heap_alloc(&vm->heap); if (cp < 0) continue;
                    vm->heap.objects[cp]->type = HEAP_CONS;
                    vm->heap.objects[cp]->cons.car = (Value){.type = VAL_STRING, .as.ptr = sp};
                    vm->heap.objects[cp]->cons.cdr = result;
                    result = PAIR_VAL(cp);
                }
                vm_push(vm, result);
                break;
            }
        }
        vm_push(vm, NIL_VAL);
        break;
    }

    /* ══════════════════════════════════════════════════════════════════════
     * Process Management (1780-1799)
     * ══════════════════════════════════════════════════════════════════════ */

    /* ══════════════════════════════════════════════════════════════════════
     * Knowledge Base Extensions (1800-1809)
     * ══════════════════════════════════════════════════════════════════════ */

    case 1800: { /* kb-count(kb) → integer (number of facts) */
        Value kb_val = vm_pop(vm);
        if (is_heap_type(vm, kb_val, HEAP_KB)) {
            VmKnowledgeBase* kb = (VmKnowledgeBase*)vm->heap.objects[kb_val.as.ptr]->opaque.ptr;
            if (kb) { vm_push(vm, INT_VAL(kb->n_facts)); break; }
        }
        vm_push(vm, INT_VAL(0));
        break;
    }

    case 1801: { /* kb-retract!(kb, fact) -> #t or #f
                  * Remove first structurally matching fact from KB. */
        Value fact_val = vm_pop(vm), kb_val = vm_pop(vm);
        if (is_heap_type(vm, kb_val, HEAP_KB)) {
            VmKnowledgeBase* kb = (VmKnowledgeBase*)vm->heap.objects[kb_val.as.ptr]->opaque.ptr;
            Value target_datum;
            int has_target_datum = vm_kb_extract_fact_datum(vm, fact_val, &target_datum);
            if (kb && has_target_datum) {
                for (int i = 0; i < kb->n_facts; i++) {
                    Value stored_datum;
                    if (vm_kb_stored_fact_datum(vm, kb->facts[i], &stored_datum) &&
                        vm_values_equal_deep(vm, stored_datum, target_datum, 0)) {
                        kb->facts[i] = kb->facts[kb->n_facts - 1];
                        kb->n_facts--;
                        vm_push(vm, BOOL_VAL(1));
                        goto done_1801;
                    }
                }
            }
        }
        vm_push(vm, BOOL_VAL(0));
        done_1801:
        break;
    }

    case 1802: { /* kb-count-predicate(kb, predicate) -> integer */
        Value predicate = vm_pop(vm), kb_val = vm_pop(vm);
        int count = 0;
        if (is_heap_type(vm, kb_val, HEAP_KB)) {
            VmKnowledgeBase* kb = (VmKnowledgeBase*)vm->heap.objects[kb_val.as.ptr]->opaque.ptr;
            if (kb) {
                for (int i = 0; i < kb->n_facts; i++)
                    if (vm_kb_fact_predicate_matches(vm, kb->facts[i], predicate)) count++;
            }
        }
        vm_push(vm, INT_VAL(count));
        break;
    }

    /* ══════════════════════════════════════════════════════════════════════
     * Factor Graph Extensions (1810-1819)
     * ══════════════════════════════════════════════════════════════════════ */

    case 1810: { /* fg-marginal(fg, var-idx) -> tensor of belief probabilities */
        Value idx_val = vm_pop(vm), fg_val = vm_pop(vm);
        if (is_heap_type(vm, fg_val, HEAP_FACTOR_GRAPH)) {
            VmFactorGraph* fg = (VmFactorGraph*)vm->heap.objects[fg_val.as.ptr]->opaque.ptr;
            int var = (int)as_number(idx_val);
            if (fg && var >= 0 && var < fg->num_vars) {
                int dim = fg->var_dims[var];
                int64_t shape[1] = { dim };
                VmTensor* t = vm_tensor_zeros(&vm->heap.regions, shape, 1);
                if (t) {
                    double sum = 0.0;
                    for (int i = 0; i < dim; i++) {
                        t->data[i] = exp(fg->beliefs[var][i]);
                        sum += t->data[i];
                    }
                    if (sum > 0.0) for (int i = 0; i < dim; i++) t->data[i] /= sum;
                    VM_PUSH_HEAP_OPAQUE(vm, HEAP_TENSOR, VAL_TENSOR, t);
                    break;
                }
            }
        }
        vm_push(vm, NIL_VAL);
        break;
    }

    case 1811: { /* fg-entropy(fg, var-idx) -> scalar entropy H = -sum p*log(p) */
        Value idx_val = vm_pop(vm), fg_val = vm_pop(vm);
        if (is_heap_type(vm, fg_val, HEAP_FACTOR_GRAPH)) {
            VmFactorGraph* fg = (VmFactorGraph*)vm->heap.objects[fg_val.as.ptr]->opaque.ptr;
            int var = (int)as_number(idx_val);
            if (fg && var >= 0 && var < fg->num_vars) {
                int dim = fg->var_dims[var];
                double entropy = 0.0;
                for (int i = 0; i < dim; i++) {
                    double p = exp(fg->beliefs[var][i]);
                    if (p > 1e-15) entropy -= p * log(p);
                }
                vm_push(vm, FLOAT_VAL(entropy));
                break;
            }
        }
        vm_push(vm, FLOAT_VAL(0));
        break;
    }

    case 1812: { /* fg-total-entropy(fg) -> sum of variable marginal entropies */
        Value fg_val = vm_pop(vm);
        if (is_heap_type(vm, fg_val, HEAP_FACTOR_GRAPH)) {
            VmFactorGraph* fg = (VmFactorGraph*)vm->heap.objects[fg_val.as.ptr]->opaque.ptr;
            if (fg) {
                double entropy = 0.0;
                for (int var = 0; var < fg->num_vars; var++) {
                    for (int s = 0; s < fg->var_dims[var]; s++) {
                        double p = exp(fg->beliefs[var][s]);
                        if (p > 1e-15) entropy -= p * log(p);
                    }
                }
                vm_push(vm, FLOAT_VAL(entropy));
                break;
            }
        }
        vm_push(vm, FLOAT_VAL(0));
        break;
    }

    case 1822: { /* kb-save(path, kb) → #t or #f
                  * Serializes KB: writes fact count + predicate hashes + arities as binary.
                  * For facts with datum (list), writes the list repr.
                  * Format: [magic:4][version:4][n_facts:4][per fact: predicate_hash:8, arity:4, datum_ptr:4] */
        Value kb_val = vm_pop(vm), path_val = vm_pop(vm);
#ifndef ESHKOL_VM_WASM
        if (path_val.type == VAL_STRING && kb_val.as.ptr >= 0 &&
            vm->heap.objects[kb_val.as.ptr]->type == HEAP_KB) {
            VmString* ps = (VmString*)vm->heap.objects[path_val.as.ptr]->opaque.ptr;
            VmKnowledgeBase* kb = (VmKnowledgeBase*)vm->heap.objects[kb_val.as.ptr]->opaque.ptr;
            if (ps && kb && eshkol_capability_require("file-write")) {
                FILE* f = fopen(ps->data, "wb");
                if (f) {
                    uint32_t magic = 0x45534B42; /* "ESKB" */
                    uint32_t version = 1;
                    uint32_t nf = (uint32_t)kb->n_facts;
                    fwrite(&magic, 4, 1, f);
                    fwrite(&version, 4, 1, f);
                    fwrite(&nf, 4, 1, f);
                    for (int i = 0; i < kb->n_facts; i++) {
                        VmFact* fact = kb->facts[i];
                        if (!fact) { uint64_t z = 0; fwrite(&z, 8, 1, f); uint32_t za = 0; fwrite(&za, 4, 1, f); continue; }
                        fwrite(&fact->predicate, 8, 1, f);
                        uint32_t ar = (uint32_t)fact->arity;
                        fwrite(&ar, 4, 1, f);
                        /* Write each arg's type byte + data */
                        for (int j = 0; j < fact->arity; j++) {
                            fwrite(&fact->args[j].type, 1, 1, f);
                            fwrite(&fact->args[j].data, 8, 1, f);
                        }
                    }
                    fclose(f);
                    vm_push(vm, BOOL_VAL(1));
                    break;
                }
            }
        }
#else
        (void)kb_val; (void)path_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    /* ══════════════════════════════════════════════════════════════════════
     * Image I/O (1850-1859) — native platform/system codec based
     * ══════════════════════════════════════════════════════════════════════ */

    case 1850: { /* image-read(path) → tensor (H,W,C) or #f */
        Value path_val = vm_pop(vm);
#ifndef ESHKOL_VM_WASM
        if (path_val.type == VAL_STRING) {
            VmString* ps = (VmString*)vm->heap.objects[path_val.as.ptr]->opaque.ptr;
            if (ps) {
                int w, h, c;
                extern double* eshkol_image_read(const char*, int*, int*, int*);
                double* data = eshkol_image_read(ps->data, &w, &h, &c);
                if (data) {
                    int64_t shape[3] = { h, w, c };
                    int ndims = (c == 1) ? 2 : 3;
                    if (c == 1) { shape[0] = h; shape[1] = w; }
                    VmTensor* t = vm_tensor_from_data(&vm->heap.regions, data, shape, ndims);
                    /* image_io returns global-arena storage; ownership stays
                     * with that arena after the VM copies the pixels. */
                    if (t) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_TENSOR, VAL_TENSOR, t); break; }
                }
            }
        }
#else
        (void)path_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    case 1851: { /* image-write(path, tensor, format) → #t or #f */
        Value fmt_val = vm_pop(vm), tensor_val = vm_pop(vm), path_val = vm_pop(vm);
#ifndef ESHKOL_VM_WASM
        if (path_val.type == VAL_STRING && tensor_val.type == VAL_TENSOR) {
            VmString* ps = (VmString*)vm->heap.objects[path_val.as.ptr]->opaque.ptr;
            VmTensor* t = (VmTensor*)vm->heap.objects[tensor_val.as.ptr]->opaque.ptr;
            const char* fmt = "png";
            if (fmt_val.type == VAL_STRING) {
                VmString* fs = (VmString*)vm->heap.objects[fmt_val.as.ptr]->opaque.ptr;
                if (fs) fmt = fs->data;
            }
            if (ps && t && t->data && t->n_dims >= 2) {
                int h = (int)t->shape[0], w = (int)t->shape[1];
                int c = (t->n_dims >= 3) ? (int)t->shape[2] : 1;
                extern int eshkol_image_write(const char*, const double*, int, int, int, const char*);
                if (eshkol_image_write(ps->data, t->data, w, h, c, fmt) == 0) {
                    vm_push(vm, BOOL_VAL(1)); break;
                }
            }
        }
#else
        (void)fmt_val; (void)tensor_val; (void)path_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    case 1852: { /* image-to-grayscale(tensor) → tensor (H,W) or #f */
        Value tensor_val = vm_pop(vm);
#ifndef ESHKOL_VM_WASM
        if (tensor_val.type == VAL_TENSOR) {
            VmTensor* t = (VmTensor*)vm->heap.objects[tensor_val.as.ptr]->opaque.ptr;
            if (t && t->data && t->n_dims >= 2) {
                int h = (int)t->shape[0], w = (int)t->shape[1];
                int c = (t->n_dims >= 3) ? (int)t->shape[2] : 1;
                extern double* eshkol_image_to_grayscale(const double*, int, int, int);
                double* gray = eshkol_image_to_grayscale(t->data, w, h, c);
                if (gray) {
                    int64_t shape[2] = { h, w };
                    VmTensor* gt = vm_tensor_from_data(&vm->heap.regions, gray, shape, 2);
                    /* `gray` is global-arena-owned; never free it directly. */
                    if (gt) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_TENSOR, VAL_TENSOR, gt); break; }
                }
            }
        }
#else
        (void)tensor_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    case 1853: { /* image-resize(tensor, new-h, new-w) → tensor or #f */
        Value nw_val = vm_pop(vm), nh_val = vm_pop(vm), tensor_val = vm_pop(vm);
#ifndef ESHKOL_VM_WASM
        if (tensor_val.type == VAL_TENSOR) {
            VmTensor* t = (VmTensor*)vm->heap.objects[tensor_val.as.ptr]->opaque.ptr;
            int new_h = (int)as_number(nh_val), new_w = (int)as_number(nw_val);
            if (t && t->data && t->n_dims >= 2 && new_h > 0 && new_w > 0) {
                int h = (int)t->shape[0], w = (int)t->shape[1];
                int c = (t->n_dims >= 3) ? (int)t->shape[2] : 1;
                extern double* eshkol_image_resize(const double*, int, int, int, int, int);
                double* resized = eshkol_image_resize(t->data, w, h, c, new_w, new_h);
                if (resized) {
                    int64_t shape[3] = { new_h, new_w, c };
                    int ndims = (c == 1) ? 2 : 3;
                    if (c == 1) { shape[0] = new_h; shape[1] = new_w; }
                    VmTensor* rt = vm_tensor_from_data(&vm->heap.regions, resized, shape, ndims);
                    /* `resized` is global-arena-owned; never free it directly. */
                    if (rt) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_TENSOR, VAL_TENSOR, rt); break; }
                }
            }
        }
#else
        (void)nw_val; (void)nh_val; (void)tensor_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    /* ══════════════════════════════════════════════════════════════════════
     * Seeded pseudorandom numbers (1863-1865). Native VM uses the same
     * runtime state as AOT/JIT; rand is compiled as a variadic shape form.
     * ══════════════════════════════════════════════════════════════════════ */
    case 1866: { /* make-prng: backend-owned leaf state */
        Value seed = vm_pop(vm);
        if (seed.type != VAL_INT) { vm_raise_error_msg(vm, "make-prng: expected an int64 seed"); break; }
        int32_t ptr = heap_alloc(&vm->heap);
        if (ptr < 0) { vm_raise_error_msg(vm, "make-prng: allocation failed"); break; }
        vm->heap.objects[ptr]->type = HEAP_PRNG;
        vm->heap.objects[ptr]->prng.state = eshkol_prng_state_seed(seed.as.i);
        Value result = NIL_VAL; result.type = VAL_PRNG; result.as.ptr = ptr;
        vm_push(vm, result); break;
    }
    case 1867: {
        Value p = vm_pop(vm);
        vm_push(vm, BOOL_VAL(p.type == VAL_PRNG && is_valid_heap_ptr(vm, p.as.ptr) &&
                            vm->heap.objects[p.as.ptr]->type == HEAP_PRNG));
        break;
    }
    case 1868: case 1869: {
        Value bound = INT_VAL(0);
        if (fid == 1869) bound = vm_pop(vm);
        Value p = vm_pop(vm);
        if (p.type != VAL_PRNG || !is_valid_heap_ptr(vm, p.as.ptr) ||
            vm->heap.objects[p.as.ptr]->type != HEAP_PRNG) {
            vm_raise_error_msg(vm, "prng draw: expected an isolated PRNG"); break;
        }
        if (fid == 1869 && bound.type != VAL_INT) {
            vm_raise_error_msg(vm, "prng-random-integer: expected an int64 bound"); break;
        }
        uint64_t* state = &vm->heap.objects[p.as.ptr]->prng.state;
        if (fid == 1868) vm_push(vm, FLOAT_VAL(eshkol_prng_state_random(state)));
        else vm_push(vm, INT_VAL(eshkol_prng_state_integer(state, bound.as.i)));
        break;
    }
    case 1863: { /* random() -> double in [0, 1) */
        vm_push(vm, FLOAT_VAL(vm_prng_next()));
        break;
    }
    case 1864: { /* srand48(seed) -> unspecified */
        Value seed = vm_pop(vm);
        if (seed.type != VAL_INT && seed.type != VAL_FLOAT) {
            vm_raise_error_msg(vm, "srand48: expected a number");
            break;
        }
        if (seed.type == VAL_FLOAT && !isfinite(seed.as.f)) {
            vm_raise_error_msg(vm, "srand48: expected a finite number");
            break;
        }
        vm_prng_seed((int64_t)as_number_vm(vm, seed));
        vm_push(vm, FLOAT_VAL(0.0));
        break;
    }
    case 1865: { /* rand(dim1, dim2, ...) -> uniformly filled tensor */
        Value dims_val = vm_pop(vm);
        int64_t n_dims = 0;
        for (Value cur = dims_val;
             cur.type == VAL_PAIR && is_valid_heap_ptr(vm, cur.as.ptr);
             cur = vm->heap.objects[cur.as.ptr]->cons.cdr) {
            n_dims++;
        }
        if (dims_val.type != VAL_PAIR || n_dims <= 0) {
            vm_raise_error_msg(vm, "rand: expected at least one positive integer dimension");
            break;
        }
        Value tail = dims_val;
        int64_t* shape = (int64_t*)vm_alloc(&vm->heap.regions,
                                            (size_t)n_dims * sizeof(int64_t));
        if (!shape) {
            vm_raise_error_msg(vm, "rand: allocation failed");
            break;
        }
        int64_t total = 1;
        for (int64_t i = 0; i < n_dims; i++) {
            if (tail.type != VAL_PAIR || !is_valid_heap_ptr(vm, tail.as.ptr)) {
                vm_raise_error_msg(vm, "rand: expected a proper dimension list");
                break;
            }
            Value dim = vm->heap.objects[tail.as.ptr]->cons.car;
            if (dim.type != VAL_INT || dim.as.i <= 0 ||
                total > INT64_MAX / dim.as.i) {
                vm_raise_error_msg(vm, "rand: dimensions must be positive integers without overflow");
                break;
            }
            shape[i] = dim.as.i;
            total *= dim.as.i;
            tail = vm->heap.objects[tail.as.ptr]->cons.cdr;
        }
        if (vm->error || tail.type != VAL_NIL) break;
        VmTensor* t = vm_tensor_new(&vm->heap.regions, shape, (int)n_dims);
        if (!t) {
            vm_raise_error_msg(vm, "rand: tensor allocation failed");
            break;
        }
        for (int64_t i = 0; i < total; i++) t->data[i] = vm_prng_next();
        VM_PUSH_TENSOR(vm, t);
        break;
    }

    /* ══════════════════════════════════════════════════════════════════════
     * `quantum-random` family (1860-1862). Routed through eshkol_qrng_* (see
     * the honesty notice above this dispatch block's case labels) so the VM
     * and LLVM AOT/JIT backends agree on both the numbers and the entropy
     * source instead of each running its own generator.
     * ══════════════════════════════════════════════════════════════════════ */
    case 1860: { /* quantum-random() -> double in [0, 1) */
        vm_push(vm, FLOAT_VAL(eshkol_qrng_double()));
        break;
    }
    case 1861: { /* quantum-random-int(bound) -> integer in [0, bound) */
        Value bound_val = vm_pop(vm);
        int64_t bound = (int64_t)as_number(bound_val);
        if (bound <= 1) {
            vm_push(vm, INT_VAL(0));
        } else {
            vm_push(vm, INT_VAL((int64_t)(eshkol_qrng_uint64() % (uint64_t)bound)));
        }
        break;
    }
    case 1862: { /* quantum-random-range(min, max) */
        Value max_val = vm_pop(vm), min_val = vm_pop(vm);
        double lo = as_number(min_val);
        double hi = as_number(max_val);
        if (hi <= lo) {
            vm_push(vm, (min_val.type == VAL_INT && max_val.type == VAL_INT) ? INT_VAL((int64_t)lo) : FLOAT_VAL(lo));
            break;
        }
        if (min_val.type == VAL_INT && max_val.type == VAL_INT) {
            int64_t ilo = min_val.as.i;
            int64_t ihi = max_val.as.i;
            uint64_t span = (uint64_t)(ihi - ilo + 1);
            vm_push(vm, INT_VAL(ilo + (int64_t)(eshkol_qrng_uint64() % span)));
        } else {
            vm_push(vm, FLOAT_VAL(lo + eshkol_qrng_double() * (hi - lo)));
        }
        break;
    }

    /* ── User-reachable region handles (#341), IDs 2210-2212 ──────────────
     *
     * These call the SAME implementation the native backend does
     * (lib/core/runtime_regions.cpp), with reclaim = 0: the handle protocol,
     * its generation-tagged validation and its error text are byte-identical
     * across substrates, but a close here reclaims no VM heap: the Stage-1
     * evacuator brackets `with-region`, whose lexical extent tells the teardown
     * where the region ends, and a handle — closable out of order, from another
     * dynamic extent, or never — is Stage-2. Errors are raised through
     * vm_raise_error_msg with the shared message text, so a `guard` around a
     * misused handle observes identical output on both substrates.
     * See tests/vm_parity/PARITY.tsv. */
    case 2210: { /* _region-open(name-or-#f, size-or-#f) -> handle token */
        vm_region_reclaim_notice();   /* Stage-2: the close will reclaim nothing */
        Value size_val = vm_pop(vm), name_val = vm_pop(vm);
        const char* name = NULL;
        uint64_t size_hint = 0;
        const int have_size = (size_val.type != VAL_BOOL || size_val.as.b) &&
                              size_val.type != VAL_NIL;
        const int have_name = (name_val.type != VAL_BOOL || name_val.as.b) &&
                              name_val.type != VAL_NIL;
        if (have_size) {
            const double d = as_number(size_val);
            size_hint = d > 0 ? (uint64_t)d : 0;
        }
        if (have_name) {
            if (!have_size && (name_val.type == VAL_INT || name_val.type == VAL_FLOAT)) {
                /* Same rule as the native backend: a lone numeric argument is
                 * the size hint, not the name. */
                const double d = as_number(name_val);
                size_hint = d > 0 ? (uint64_t)d : 0;
            } else {
                VmString* s = vm_value_as_string(vm, name_val);
                if (s) name = s->data;
            }
        }
        int status = ESHKOL_RH_OK;
        const int64_t token = eshkol_region_handle_open(name, size_hint, 0, &status);
        if (status != ESHKOL_RH_OK) {
            vm_raise_error_msg(vm, eshkol_region_handle_status_message(status));
            break;
        }
        vm_push(vm, INT_VAL(token));
        break;
    }

    case 2211: { /* _region-close-list(handle, keeps) -> keep | list | '() */
        Value keeps = vm_pop(vm), handle = vm_pop(vm);
        if (handle.type != VAL_INT) {
            vm_raise_error_msg(vm,
                eshkol_region_handle_status_message(ESHKOL_RH_ERR_STALE));
            break;
        }
        /* No promotion: a bookkeeping-only close reclaims nothing, so every
         * kept value is already where it will stay. */
        const int status = eshkol_region_handle_close(handle.as.i, NULL, 0);
        if (status != ESHKOL_RH_OK) {
            vm_raise_error_msg(vm, eshkol_region_handle_status_message(status));
            break;
        }
        /* Return shape must match the native backend exactly: '() for no keeps,
         * the single value for one, the list for several. */
        if (keeps.type != VAL_PAIR) {
            vm_push(vm, NIL_VAL);
        } else if (vm->heap.objects[keeps.as.ptr]->cons.cdr.type != VAL_PAIR) {
            vm_push(vm, vm->heap.objects[keeps.as.ptr]->cons.car);
        } else {
            vm_push(vm, keeps);
        }
        break;
    }

    case 2212: { /* region-open?(handle) -> boolean; never raises */
        Value handle = vm_pop(vm);
        vm_push(vm, BOOL_VAL(handle.type == VAL_INT &&
                             eshkol_region_handle_live(handle.as.i) != 0));
        break;
    }

    /* ── `with-region` bracket (2213/2214), compiler-emitted only ──────────
     *
     * These have no BUILTINS[] spelling on purpose: they are the VM
     * counterpart of the native `region_push` / `eshkol_region_unwind_to`
     * pair, and only compile_form_with_region() emits them. Keeping the
     * bracket in bytecode rather than around the whole body in C is what lets
     * a raise or a continuation transfer out of the body find the region stack
     * in a defined state (vm_dispatch_exception unwinds it by mark, exactly as
     * the native raise path does).
     *
     * The pair is stack-neutral in the compiler's accounting: 2213 consumes
     * its size-hint operand and pushes the unspecified value (which the
     * compiler discards), 2214 touches nothing at all — the body result must
     * stay ON the operand stack across the pop, because that is what makes it
     * a mark root and therefore what promotes it out. */
    case 2213: { /* _region-evac-push(size-hint-or-#f) */
        Value size_val = vm_pop(vm);
        size_t hint = 0;
        if (size_val.type == VAL_INT && size_val.as.i > 0)
            hint = (size_t)size_val.as.i;
        vm_evac_assert_table_total();
        int mark = -1;   /* -1 records "this bracket owns no region" */
        if (vm->n_region_brackets < VM_ARENA_MAX_REGIONS &&
            heap_region_push(&vm->heap, NULL, hint)) {
            mark = vm->heap.regions.depth;
        }
        /* A failed push (region-stack overflow, already reported by
         * vm_region_push) runs the body UNBRACKETED rather than failing the
         * program, and the matching 2214 becomes a no-op — never a pop of
         * somebody else's region. */
        if (vm->n_region_brackets < VM_ARENA_MAX_REGIONS)
            vm->region_bracket_marks[vm->n_region_brackets++] = mark;
        vm_push(vm, (Value){.type = VAL_VOID});
        break;
    }

    case 2214: { /* _region-evac-pop() — body result stays on the stack */
        vm_region_bracket_unwind_to(vm, vm->n_region_brackets - 1);
        break;
    }

    case 1840: { /* reverse-gradient(f, point) → tensor of gradients
                  * Uses reverse-mode AD via Wengert tape tracing.
                  * Activates the tape, calls f with traced inputs,
                  * runs backward pass, returns gradient tensor.
                  * This VM convenience differentiates real scalar arithmetic. */
        Value x_val = vm_pop(vm), f_val = vm_pop(vm);
        if (vm->sp >= 0 && vm->sp < STACK_SIZE) vm->ad_node_map[vm->sp] = -1;
        if (vm->active_tape) {
            vm_raise_error_msg(vm, "reverse-gradient: nested reverse tapes are unsupported");
            break;
        }
        if (!vm_ad_real_point_value(vm, x_val)) {
            vm_raise_error_msg(vm, "reverse-gradient: point must contain only real scalar values");
            break;
        }

        /* Points are classified by runtime value, never by construction form:
         * a scheme (vector ...) point behaves exactly like the equivalent
         * #(...) tensor or list point, and the buffers are sized by the point
         * (see vm_ad_extract_point) so a >64-parameter reverse gradient is
         * differentiated in full rather than on a truncated prefix. */
        int64_t point_n = 0;
        double* point = vm_ad_extract_point(vm, x_val, &point_n, NULL);
        int n = point ? (int)point_n : 0;

        if (n == 0) { vm_push(vm, FLOAT_VAL(0)); break; }

        /* Create tape and variable nodes */
        AdTape* tape = ad_tape_new(&vm->heap.regions);
        if (!tape) { vm_raise_error_msg(vm, "reverse-gradient: tape allocation failed"); break; }
        vm->ad_tape_allocations++;

        int* var_nodes = (int*)vm_alloc(&vm->heap.regions, (size_t)n * sizeof(int));
        Value* args = vm_ad_arg_slots(vm, n);
        if (!var_nodes || !args) {
            vm_raise_error_msg(vm, "reverse-gradient: workspace allocation failed");
            break;
        }
        for (int i = 0; i < n; i++) {
            var_nodes[i] = ad_var(tape, point[i]);
            args[i] = FLOAT_VAL(point[i]);
        }

        /* Activate tape tracing on VM */
        void* saved_tape = vm->active_tape;
        /* Stack slots and persistent globals may still hold node indices from
         * an earlier reverse-gradient call. A fresh tape starts with no such
         * edges; only the argument slots below become variables. */
        memset(vm->ad_node_map, -1, sizeof(vm->ad_node_map));
        vm->ad_tape_generation++;
        if (vm->ad_tape_generation == 0) vm->ad_tape_generation = 1;
        vm->active_tape = tape;

        /* Set up ad_node_map for the argument slots.
         * The closure bridge pushes: closure, arg0, arg1, ..., argN-1
         * at stack positions sp, sp+1, ..., sp+N.
         * After frame setup, locals start at fp = sp+N-N = sp.
         * So arg[i] is at stack position (current_sp + 1 + i). */
        int base_sp = vm->sp + 1; /* +1 for closure push */
        if (vm->sp >= 0 && vm->sp < STACK_SIZE) vm->ad_node_map[vm->sp] = -1;
        for (int i = 0; i < n; i++) {
            if (base_sp + i >= 0 && base_sp + i < STACK_SIZE)
                vm->ad_node_map[base_sp + i] = var_nodes[i];
        }

        /* Capture the mapping of the actual returned stack slot. Appended tape
         * nodes may be dead computations or constants discarded by the body. */
        int output_node = -1;
        Value output_value = vm_ad_call_closure_traced(vm, f_val, args, n, &output_node);
        vm->active_tape = saved_tape;
        if (vm->error) break;
        if (!vm_ad_real_scalar_value(vm, output_value)) {
            vm_raise_error_msg(vm,
                "reverse-gradient: expected a real scalar result; complex, dual, hyper-dual and container outputs are unsupported");
            break;
        }
        if (output_node == -1) {
            /* A real constant result (including a body whose differentiable
             * work was discarded) has zero gradient. Record that exact output
             * value rather than selecting the tape's unrelated final node. */
            output_node = ad_const(tape, as_number_vm(vm, output_value));
        }
        if (output_node < 0 || output_node >= tape->len) {
            vm_raise_error_msg(vm, "reverse-gradient: invalid output tape mapping");
            break;
        }
        vm->ad_tape_nodes += (uint64_t)tape->len;
        vm->ad_scalar_ad_nodes += (uint64_t)tape->len;

        /* Run backward pass */
        ad_backward(tape, output_node);
        vm->ad_reverse_passes++;

        /* Collect gradients from variable nodes */
        if (n == 1) {
            vm_push(vm, FLOAT_VAL(ad_gradient(tape, var_nodes[0])));
        } else {
            double* grads = vm_ad_double_buf(vm, n);
            if (!grads) { vm_raise_error_msg(vm, "reverse-gradient: gradient allocation failed"); break; }
            for (int i = 0; i < n; i++)
                grads[i] = ad_gradient(tape, var_nodes[i]);
            int64_t shape[1] = { n };
            VmTensor* t = vm_tensor_from_data(&vm->heap.regions, grads, shape, 1);
            if (t) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_TENSOR, VAL_TENSOR, t); }
            else { vm_raise_error_msg(vm, "reverse-gradient: gradient allocation failed"); }
        }
        break;
    }

    case 1830: { /* tensor-from-stack(v0, v1, ..., vN-1, count) → tensor
                  * Internal: compiler emits this for all-numeric #(...) literals.
                  * Stack layout (bottom → top): [val0, val1, ..., valN-1, count].
                  * The count is the top-of-stack and is popped first, so the
                  * element count is exact (no stack-distance heuristic — that
                  * mis-fired on literals like #(2 2 2) where an element value
                  * equalled its distance from TOS).
                  *
                  * The staging buffer is arena-allocated at the literal's own
                  * length: a literal's member count must be governed by the
                  * literal, not by how many doubles happen to fit in a fixed
                  * C array (the previous `double vals[1024]` silently returned
                  * nil for anything longer). */
        Value count_val = vm_pop(vm);
        int64_t n = (count_val.type == VAL_INT) ? count_val.as.i
                                                : (int64_t)as_number(count_val);
        if (n < 0) { vm_push(vm, NIL_VAL); break; }
        if (n > 0) {
            double* vals = vm_ad_double_buf(vm, n);
            if (!vals) { vm_push(vm, NIL_VAL); break; }
            for (int64_t i = n - 1; i >= 0; i--)
                vals[i] = as_number(vm_pop(vm));
            int64_t shape[1] = { n };
            VmTensor* t = vm_tensor_from_data(&vm->heap.regions, vals, shape, 1);
            if (t) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_TENSOR, VAL_TENSOR, t); break; }
        }
        vm_push(vm, NIL_VAL);
        break;
    }

    case 1780: { /* process-spawn(cmd, args-list, env-alist) → pid or #f
                  * cmd: string, args: list of strings, env: alist of (name . value) or #f
                  * Returns child PID on success, #f on failure.
                  * The process-spawn-argv-env alias passes (argv, cwd, env)
                  * through this same implementation; its list-valued first
                  * argument selects direct argv mode and its second argument
                  * is the child's working directory. */
        Value env_val = vm_pop(vm), args_val = vm_pop(vm), cmd_val = vm_pop(vm);
        if (vm_capability_denied(vm, "subprocess", "process-spawn")) break;
        int argv_mode = (cmd_val.type == VAL_PAIR);
        /* A command given as a string is the shell-shaped form of this call,
         * and asks for `shell` on every engine, so a program gets the same
         * answer from the policy whichever one runs it. A list first argument
         * is an argv, which reaches no interpreter. */
        if (!argv_mode && vm_capability_denied(vm, "shell", "process-spawn")) break;
        Value program_val = cmd_val;
        Value command_args = args_val;
        const char* cwd_path = NULL;
        if (argv_mode) {
            if (!is_valid_heap_ptr(vm, cmd_val.as.ptr)) {
                vm_push(vm, BOOL_VAL(0));
                break;
            }
            HeapObject* argv_head = vm->heap.objects[cmd_val.as.ptr];
            program_val = argv_head->cons.car;
            command_args = argv_head->cons.cdr;
            if (args_val.type == VAL_STRING && is_valid_heap_ptr(vm, args_val.as.ptr)) {
                VmString* cwd_string = (VmString*)vm->heap.objects[args_val.as.ptr]->opaque.ptr;
                if (cwd_string) cwd_path = cwd_string->data;
            }
        }
#if !defined(ESHKOL_VM_WASM)
        if (program_val.type == VAL_STRING && is_valid_heap_ptr(vm, program_val.as.ptr)) {
            HeapObject* cmd_obj = vm->heap.objects[program_val.as.ptr];
            VmString* cs = cmd_obj ? (VmString*)cmd_obj->opaque.ptr : NULL;
            if (cs && cs->data) {
                char* argv_buf[256];
                int argc_local = 0;
                argv_buf[argc_local++] = cs->data;
                Value acur = command_args;
                while (acur.type == VAL_PAIR && argc_local < 255 && is_valid_heap_ptr(vm, acur.as.ptr)) {
                    HeapObject* node = vm->heap.objects[acur.as.ptr];
                    Value elem = node->cons.car;
                    if (elem.type == VAL_STRING && is_valid_heap_ptr(vm, elem.as.ptr)) {
                        HeapObject* elem_obj = vm->heap.objects[elem.as.ptr];
                        VmString* es = elem_obj ? (VmString*)elem_obj->opaque.ptr : NULL;
                        if (es && es->data) argv_buf[argc_local++] = es->data;
                    }
                    acur = node->cons.cdr;
                }
                argv_buf[argc_local] = NULL;

#ifdef _WIN32
                char cmdline[32768];
                if (vm_win_build_process_command_line(cmdline, sizeof(cmdline), argv_buf, argc_local)) {
                    char env_block[32768];
                    char* env_block_ptr = NULL;
                    size_t env_pos = 0;
                    Value ecur = env_val;
                    while (ecur.type == VAL_PAIR && env_pos + 2 < sizeof(env_block) &&
                           is_valid_heap_ptr(vm, ecur.as.ptr)) {
                        HeapObject* list_node = vm->heap.objects[ecur.as.ptr];
                        Value pair = list_node->cons.car;
                        if (pair.type == VAL_PAIR && is_valid_heap_ptr(vm, pair.as.ptr)) {
                            HeapObject* pair_obj = vm->heap.objects[pair.as.ptr];
                            Value key = pair_obj->cons.car;
                            Value val = pair_obj->cons.cdr;
                            if (key.type == VAL_STRING && val.type == VAL_STRING &&
                                is_valid_heap_ptr(vm, key.as.ptr) &&
                                is_valid_heap_ptr(vm, val.as.ptr)) {
                                VmString* ks = (VmString*)vm->heap.objects[key.as.ptr]->opaque.ptr;
                                VmString* vs = (VmString*)vm->heap.objects[val.as.ptr]->opaque.ptr;
                                if (ks && ks->data && vs && vs->data) {
                                    int n = snprintf(env_block + env_pos,
                                                     sizeof(env_block) - env_pos,
                                                     "%s=%s", ks->data, vs->data);
                                    if (n < 0 || (size_t)n + 2 > sizeof(env_block) - env_pos) {
                                        env_pos = 0;
                                        break;
                                    }
                                    env_pos += (size_t)n + 1;
                                    env_block_ptr = env_block;
                                }
                            }
                        }
                        ecur = list_node->cons.cdr;
                    }
                    if (env_block_ptr) env_block[env_pos++] = '\0';

                    STARTUPINFOA si;
                    PROCESS_INFORMATION pi;
                    memset(&si, 0, sizeof(si));
                    memset(&pi, 0, sizeof(pi));
                    si.cb = sizeof(si);
                    if (CreateProcessA(NULL, cmdline, NULL, NULL, FALSE,
                                       CREATE_NEW_PROCESS_GROUP,
                                       env_block_ptr, NULL, &si, &pi)) {
                        CloseHandle(pi.hThread);
                        DWORD pid = pi.dwProcessId;
                        CloseHandle(pi.hProcess);
                        vm_push(vm, INT_VAL((int64_t)pid));
                        break;
                    }
                }
#else
                /* The child installs the requested environment below. */
                pid_t pid = fork();
                if (pid == 0) {
                    /* Child */
                    (void)setpgid(0, 0);
                    if (cwd_path && chdir(cwd_path) != 0) _exit(126);
                    if (env_val.type == VAL_PAIR) {
                        Value ecur = env_val;
                        while (ecur.type == VAL_PAIR && is_valid_heap_ptr(vm, ecur.as.ptr)) {
                            HeapObject* node = vm->heap.objects[ecur.as.ptr];
                            Value entry = node->cons.car;
                            if (entry.type == VAL_PAIR && is_valid_heap_ptr(vm, entry.as.ptr)) {
                                HeapObject* pair = vm->heap.objects[entry.as.ptr];
                                if (pair->cons.car.type == VAL_STRING && pair->cons.cdr.type == VAL_STRING &&
                                    is_valid_heap_ptr(vm, pair->cons.car.as.ptr) &&
                                    is_valid_heap_ptr(vm, pair->cons.cdr.as.ptr)) {
                                    VmString* key = (VmString*)vm->heap.objects[pair->cons.car.as.ptr]->opaque.ptr;
                                    VmString* val = (VmString*)vm->heap.objects[pair->cons.cdr.as.ptr]->opaque.ptr;
                                    if (key && val) (void)setenv(key->data, val->data, 1);
                                }
                            }
                            ecur = node->cons.cdr;
                        }
                    }
                    execvp(argv_buf[0], argv_buf);
                    _exit(127);
                } else if (pid > 0) {
                    (void)setpgid(pid, pid);
                    vm_push(vm, INT_VAL((int64_t)pid));
                    break;
                }
#endif
            }
        }
#else
        (void)env_val; (void)args_val; (void)cmd_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    case 1803: { /* process-spawn-argv-options(argv, options) → pid or #f */
        Value options = vm_pop(vm), argv = vm_pop(vm);
        if (vm_capability_denied(vm, "subprocess", "process-spawn-argv-options")) break;
        Value cwd = vm_string_value(vm, ".", 1);
        Value env = NIL_VAL;
        int valid = 1;
        if (options.type != VAL_NIL && options.type != VAL_PAIR) valid = 0;
        Value cursor = options;
        while (cursor.type == VAL_PAIR && is_valid_heap_ptr(vm, cursor.as.ptr)) {
            HeapObject* node = vm->heap.objects[cursor.as.ptr];
            Value entry = node->cons.car;
            if (entry.type != VAL_PAIR || !is_valid_heap_ptr(vm, entry.as.ptr)) {
                valid = 0;
                break;
            }
            HeapObject* pair = vm->heap.objects[entry.as.ptr];
            VmString* key = vm_value_as_string(vm, pair->cons.car);
            Value value = pair->cons.cdr;
            if (!key || !key->data) {
                valid = 0;
                break;
            }
            if (strcmp(key->data, "cwd") == 0) cwd = value;
            else if (strcmp(key->data, "env") == 0) env = value;
            else if (strcmp(key->data, "stdin") == 0) {
                VmString* stdin_mode = vm_value_as_string(vm, value);
                if (!stdin_mode || (strcmp(stdin_mode->data, "pipe") != 0 &&
                                    strcmp(stdin_mode->data, "null") != 0)) valid = 0;
            } else if (strcmp(key->data, "process-group") != 0) {
                valid = 0;
            }
            cursor = node->cons.cdr;
        }
        if (cursor.type != VAL_NIL) valid = 0;
        if (!valid) {
            fprintf(stderr, "process-spawn-argv-options: invalid options alist\n");
            vm_push(vm, BOOL_VAL(0));
            break;
        }
        vm_push(vm, argv);
        vm_push(vm, cwd);
        vm_push(vm, env);
        vm_dispatch_native(vm, 1780);
        break;
    }

    case 1781: { /* process-wait(pid) → exit-status integer */
        Value pid_val = vm_pop(vm);
#if defined(_WIN32) && !defined(ESHKOL_VM_WASM)
        DWORD pid = (DWORD)vm_process_pid_from_value(vm, pid_val);
        HANDLE proc = OpenProcess(SYNCHRONIZE | PROCESS_QUERY_INFORMATION, FALSE, pid);
        if (proc) {
            DWORD code = 0;
            DWORD wait_rc = WaitForSingleObject(proc, INFINITE);
            int ok = wait_rc == WAIT_OBJECT_0 && GetExitCodeProcess(proc, &code);
            CloseHandle(proc);
            if (ok) {
                vm_process_forget_pty(vm, (int64_t)pid, 1);
                vm_push(vm, INT_VAL((int64_t)code));
                break;
            }
        }
#elif !defined(ESHKOL_VM_WASM)
        int status = 0;
        pid_t pid = (pid_t)vm_process_pid_from_value(vm, pid_val);
        if (waitpid(pid, &status, 0) >= 0) {
            vm_process_forget_pty(vm, (int64_t)pid, 1);
            vm_push(vm, INT_VAL(WIFEXITED(status) ? WEXITSTATUS(status) : -1));
            break;
        }
#else
        (void)pid_val;
#endif
        vm_push(vm, INT_VAL(-1));
        break;
    }

    case 1782: { /* process-kill(pid, signal) → #t or #f */
        Value sig_val = vm_pop(vm), pid_val = vm_pop(vm);
        if (vm_capability_denied(vm, "subprocess", "process-kill")) break;
#if defined(_WIN32) && !defined(ESHKOL_VM_WASM)
        DWORD pid = (DWORD)vm_process_pid_from_value(vm, pid_val);
        UINT exit_code = (UINT)((int)as_number(sig_val) > 0 ? (int)as_number(sig_val) : 1);
        HANDLE proc = OpenProcess(PROCESS_TERMINATE, FALSE, pid);
        if (proc) {
            int ok = TerminateProcess(proc, exit_code) != 0;
            CloseHandle(proc);
            if (ok) { vm_push(vm, BOOL_VAL(1)); break; }
        }
#elif !defined(ESHKOL_VM_WASM)
        pid_t pid = (pid_t)vm_process_pid_from_value(vm, pid_val);
        int sig = (int)as_number(sig_val);
        if (kill(pid, sig) == 0) { vm_push(vm, BOOL_VAL(1)); break; }
#else
        (void)sig_val; (void)pid_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    case 1783: { /* io-poll(fd-list, timeout-ms) → list of ready fds or empty
                  * fd-list: list of integer file descriptors
                  * timeout-ms: integer (-1 = block forever, 0 = non-blocking) */
        Value timeout_val = vm_pop(vm), fds_val = vm_pop(vm);
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
        /* Count fds */
        int nfds = 0;
        Value cur = fds_val;
        while (cur.type == VAL_PAIR && nfds < 256) {
            nfds++;
            cur = vm->heap.objects[cur.as.ptr]->cons.cdr;
        }
        if (nfds > 0) {
            struct pollfd pfds[256];
            cur = fds_val;
            for (int i = 0; i < nfds; i++) {
                pfds[i].fd = vm_process_fd_from_value(vm, vm->heap.objects[cur.as.ptr]->cons.car);
                pfds[i].events = POLLIN;
                pfds[i].revents = 0;
                cur = vm->heap.objects[cur.as.ptr]->cons.cdr;
            }
            int timeout_ms = (int)as_number(timeout_val);
            int ret = poll(pfds, (nfds_t)nfds, timeout_ms);
            if (ret > 0) {
                Value result = NIL_VAL;
                for (int i = nfds - 1; i >= 0; i--) {
                    if (pfds[i].revents & (POLLIN | POLLHUP | POLLERR)) {
                        int32_t cp = heap_alloc(&vm->heap); if (cp < 0) continue;
                        vm->heap.objects[cp]->type = HEAP_CONS;
                        vm->heap.objects[cp]->cons.car = INT_VAL(pfds[i].fd);
                        vm->heap.objects[cp]->cons.cdr = result;
                        result = PAIR_VAL(cp);
                    }
                }
                vm_push(vm, result);
                break;
            }
        }
#else
        (void)timeout_val; (void)fds_val;
#endif
        vm_push(vm, NIL_VAL);
        break;
    }

    case 1784: { /* process-pid() → current process id */
#if defined(_WIN32) && !defined(ESHKOL_VM_WASM)
        vm_push(vm, INT_VAL((int64_t)GetCurrentProcessId()));
#elif !defined(ESHKOL_VM_WASM)
        vm_push(vm, INT_VAL((int64_t)getpid()));
#else
        vm_push(vm, INT_VAL(0));
#endif
        break;
    }

    case 1785: { /* process-setpgid(pid, pgid) → #t or #f */
        Value pgid_val = vm_pop(vm), pid_val = vm_pop(vm);
        if (vm_capability_denied(vm, "subprocess", "process-setpgid")) break;
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
        pid_t pid = (pid_t)vm_process_pid_from_value(vm, pid_val);
        pid_t pgid = (pid_t)as_number(pgid_val);
        if (pid > 0 && pgid >= 0 && setpgid(pid, pgid) == 0) {
            vm_push(vm, BOOL_VAL(1));
            break;
        }
#else
        (void)pgid_val; (void)pid_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    case 1786: { /* process-kill-tree(pid, signal) → #t or #f
                  * process-spawn creates a new process group for each child.
                  * Killing -pid therefore reaches the child and descendants
                  * that stay in that group; direct kill is the fallback for
                  * externally supplied non-group-leader PIDs. */
        Value sig_val = vm_pop(vm), pid_val = vm_pop(vm);
        if (vm_capability_denied(vm, "subprocess", "process-kill-tree")) break;
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
        pid_t pid = (pid_t)vm_process_pid_from_value(vm, pid_val);
        int sig = (int)as_number(sig_val);
        if (pid > 1 && sig > 0) {
            int ok = 0;
            if (getpgid(pid) == pid && kill(-pid, sig) == 0)
                ok = 1;
            if (!ok && kill(pid, sig) == 0)
                ok = 1;
            if (ok) {
                vm_push(vm, BOOL_VAL(1));
                break;
            }
        }
#else
        (void)sig_val; (void)pid_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    case 1787: { /* process-spawn-pty(command) → (pid . master-fd) or #f */
        Value cmd_val = vm_pop(vm);
        if (vm_capability_denied(vm, "subprocess", "process-spawn-pty")) break;
        if (vm_capability_denied(vm, "shell", "process-spawn-pty")) break;
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
        if (cmd_val.type == VAL_STRING && is_valid_heap_ptr(vm, cmd_val.as.ptr)) {
            VmString* cmd = (VmString*)vm->heap.objects[cmd_val.as.ptr]->opaque.ptr;
            if (cmd && cmd->data) {
                int master_fd = -1;
                pid_t pid = forkpty(&master_fd, NULL, NULL, NULL);
                if (pid == 0) {
                    (void)setpgid(0, 0);
                    execlp("/bin/sh", "sh", "-c", cmd->data, (char*)NULL);
                    _exit(127);
                }
                if (pid > 0 && master_fd >= 0) {
                    (void)setpgid(pid, pid);
                    Value handle = vm_int_pair(vm, (int64_t)pid, (int64_t)master_fd);
                    if (handle.type != VAL_NIL) {
                        vm_process_track_pty(vm, (int64_t)pid, master_fd);
                        vm_push(vm, handle);
                        break;
                    }
                    close(master_fd);
                    (void)kill(pid, SIGTERM);
                }
                if (master_fd >= 0) close(master_fd);
            }
        }
#else
        (void)cmd_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    case 1788: { /* process-read-nonblocking(proc-or-fd, max-bytes) → string or #f */
        Value max_val = vm_pop(vm), proc_val = vm_pop(vm);
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
        int fd = vm_process_fd_from_value(vm, proc_val);
        int max_bytes = (int)as_number(max_val);
        if (fd >= 0 && max_bytes > 0) {
            char buf[8192];
            if (max_bytes > (int)sizeof(buf) - 1) max_bytes = (int)sizeof(buf) - 1;
            int flags = fcntl(fd, F_GETFL, 0);
            if (flags >= 0 && fcntl(fd, F_SETFL, flags | O_NONBLOCK) == 0) {
                ssize_t n = read(fd, buf, (size_t)max_bytes);
                (void)fcntl(fd, F_SETFL, flags);
                if (n > 0) {
                    buf[n] = '\0';
                    VmString* s = vm_string_new(&vm->heap.regions, buf, (int64_t)n);
                    if (s) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, s); break; }
                }
            }
        }
#else
        (void)max_val; (void)proc_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    case 1789: { /* fork() → 0 in child, child pid in parent, or #f */
        if (vm_capability_denied(vm, "subprocess", "fork")) break;
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
        pid_t pid = fork();
        if (pid >= 0) {
            vm_push(vm, INT_VAL((int64_t)pid));
            break;
        }
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    case 1790: { /* unix-socket-connect(path) → fd or #f */
        Value path_val = vm_pop(vm);
        if (vm_capability_denied(vm, "network", "unix-socket-connect")) break;
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
        VmString* path = vm_value_as_string(vm, path_val);
        if (path && path->data && path->byte_len > 0 &&
            (size_t)path->byte_len < sizeof(((struct sockaddr_un*)0)->sun_path)) {
            int fd = socket(AF_UNIX, SOCK_STREAM, 0);
            if (fd >= 0) {
#ifdef SO_NOSIGPIPE
                int no_sigpipe = 1;
                (void)setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE,
                                 &no_sigpipe, (socklen_t)sizeof(no_sigpipe));
#endif
                struct sockaddr_un addr;
                memset(&addr, 0, sizeof(addr));
                addr.sun_family = AF_UNIX;
                memcpy(addr.sun_path, path->data, (size_t)path->byte_len);
                addr.sun_path[path->byte_len] = '\0';
                if (connect(fd, (struct sockaddr*)&addr, sizeof(addr)) == 0) {
                    vm_push(vm, INT_VAL((int64_t)fd));
                    break;
                }
                close(fd);
            }
        }
#else
        (void)path_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    case 1791: { /* socket-send(fd, string-or-bytevector) → bytes-written or #f */
        Value data_val = vm_pop(vm), fd_val = vm_pop(vm);
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
        int fd = vm_process_fd_from_value(vm, fd_val);
        const void* data = NULL;
        size_t len = 0;
        VmString* s = vm_value_as_string(vm, data_val);
        if (s && s->data) {
            data = s->data;
            len = (size_t)s->byte_len;
        } else {
            VmBytevector* bv = vm_value_as_bytevector(vm, data_val);
            if (bv && bv->data) {
                data = bv->data;
                len = (size_t)bv->len;
            }
        }
        if (fd >= 0 && data) {
            int flags = 0;
#ifdef MSG_NOSIGNAL
            flags |= MSG_NOSIGNAL;
#endif
            ssize_t n = send(fd, data, len, flags);
            if (n >= 0) {
                vm_push(vm, INT_VAL((int64_t)n));
                break;
            }
        }
#else
        (void)data_val; (void)fd_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    case 1792: { /* socket-recv(fd, max-bytes) → string or #f */
        Value max_val = vm_pop(vm), fd_val = vm_pop(vm);
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
        int fd = vm_process_fd_from_value(vm, fd_val);
        int max_bytes = (int)as_number(max_val);
        if (fd >= 0 && max_bytes > 0) {
            char buf[8192];
            if (max_bytes > (int)sizeof(buf) - 1) max_bytes = (int)sizeof(buf) - 1;
            int old_flags = fcntl(fd, F_GETFL, 0);
            if (old_flags >= 0 && fcntl(fd, F_SETFL, old_flags | O_NONBLOCK) == 0) {
                ssize_t n = recv(fd, buf, (size_t)max_bytes, 0);
                (void)fcntl(fd, F_SETFL, old_flags);
                if (n > 0) {
                    buf[n] = '\0';
                    VmString* s = vm_string_new(&vm->heap.regions, buf, (int64_t)n);
                    if (s) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, s); break; }
                }
            }
        }
#else
        (void)max_val; (void)fd_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    case 1793: { /* socket-close(fd) → bool */
        Value fd_val = vm_pop(vm);
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
        int fd = vm_process_fd_from_value(vm, fd_val);
        if (fd >= 0 && close(fd) == 0) {
            vm_push(vm, BOOL_VAL(1));
            break;
        }
#else
        (void)fd_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    case 1794: { /* signal-install(signum) → bool */
        Value sig_val = vm_pop(vm);
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
        int signum = (int)as_number(sig_val);
        if (signum > 0) {
            struct sigaction sa;
            memset(&sa, 0, sizeof(sa));
            sa.sa_handler = vm_signal_handler;
            sa.sa_flags = SA_RESTART;
            sigemptyset(&sa.sa_mask);
            if (sigaction(signum, &sa, NULL) == 0) {
                vm_push(vm, BOOL_VAL(1));
                break;
            }
        }
#else
        (void)sig_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    case 1795: { /* signal-check() → signum or 0; consumes pending signal */
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
        int signum = (int)vm_last_signal;
        if (signum != 0) vm_last_signal = 0;
        vm_push(vm, INT_VAL((int64_t)signum));
#else
        vm_push(vm, INT_VAL(0));
#endif
        break;
    }

    case 1796: { /* signal-reset(signum) → bool */
        Value sig_val = vm_pop(vm);
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
        int signum = (int)as_number(sig_val);
        if (signum > 0) {
            struct sigaction sa;
            memset(&sa, 0, sizeof(sa));
            sa.sa_handler = SIG_DFL;
            sigemptyset(&sa.sa_mask);
            if (sigaction(signum, &sa, NULL) == 0) {
                vm_push(vm, BOOL_VAL(1));
                break;
            }
        }
#else
        (void)sig_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    case 1797: { /* signal-ignore(signum) → bool */
        Value sig_val = vm_pop(vm);
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
        int signum = (int)as_number(sig_val);
        if (signum > 0) {
            struct sigaction sa;
            memset(&sa, 0, sizeof(sa));
            sa.sa_handler = SIG_IGN;
            sigemptyset(&sa.sa_mask);
            if (sigaction(signum, &sa, NULL) == 0) {
                vm_push(vm, BOOL_VAL(1));
                break;
            }
        }
#else
        (void)sig_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    case 1798: { /* signal-count() → total handled signals */
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
        vm_push(vm, INT_VAL((int64_t)vm_signal_count));
#else
        vm_push(vm, INT_VAL(0));
#endif
        break;
    }

    case 1799: { /* execv(path, argv) → does not return on success, #f on error */
        Value argv_val = vm_pop(vm), path_val = vm_pop(vm);
        if (vm_capability_denied(vm, "subprocess", "execv")) break;
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
        VmString* path = vm_value_as_string(vm, path_val);
        if (path && path->data && path->byte_len > 0) {
            char* argv_buf[256];
            int argc = 0;
            Value cur = argv_val;
            while (cur.type == VAL_PAIR && argc < 255 && is_valid_heap_ptr(vm, cur.as.ptr)) {
                HeapObject* node = vm->heap.objects[cur.as.ptr];
                if (!node || node->type != HEAP_CONS) break;
                VmString* arg = vm_value_as_string(vm, node->cons.car);
                if (!arg || !arg->data) {
                    argc = -1;
                    break;
                }
                argv_buf[argc++] = arg->data;
                cur = node->cons.cdr;
            }
            if (argc >= 0 && cur.type == VAL_NIL) {
                if (argc == 0) argv_buf[argc++] = path->data;
                argv_buf[argc] = NULL;
                execv(path->data, argv_buf);
            }
        }
#else
        (void)argv_val; (void)path_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    default:
        /* Check Wave 2A portable tensor linalg & manipulation ops (2500-2549) */
        if (vm_tensor_linalg_ext_dispatch_stack(vm, fid)) break;
        /* Check Wave 1B extended char, string, and hash-table ops (2400-2449) */
        if (vm_char_string_ext_dispatch_stack(vm, fid)) break;
        /* Check Wave 2B portable ML/NN/loss/opt/dataloader ops (2550-2629) */
        if (vm_ml_ext_dispatch_stack(vm, fid)) break;
        /* Check Wave 2C differentiable external memory & SDNC ops (2630-2679) */
        if (vm_dnc_ext_dispatch_stack(vm, fid)) break;
        /* Check geometric manifold operations (804-861) */
        if (fid >= 804 && fid <= 861) {
            vm_dispatch_geometric(vm, fid);
            break;
        }
        /* Check ADR-0018 curvature externs and Wave 1 reflection (2350-2399) */
        if (fid >= 2350 && fid <= 2399) {
            vm_dispatch_curvature_ext(vm, fid);
            break;
        }
        /* Unknown native ID — warn but don't crash */
        fprintf(stderr, "WARNING: unhandled native call ID %d\n", fid);
        vm_push(vm, NIL_VAL);
        break;
    }
}

/*******************************************************************************
 * VM Execution
 ******************************************************************************/
