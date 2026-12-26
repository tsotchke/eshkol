#include "eshkol/backend/vm_limits.h"
#include "eshkol/backend/vm_func_arity.h"
#include "eshkol/eshkol.h"
#include <limits.h>

/* Private packed-tail error ABI. Native 237 keeps its historical one-message
 * argument contract so existing ESKB modules cannot consume an unrelated slot. */
#define VM_NATIVE_ERROR_WITH_IRRITANTS 2231
#define VM_NATIVE_APPLY_PACKED 2232
#define VM_NATIVE_MATCH_LITERAL 2233
/* Reverses the operand list the compiler just consed, into fresh cells: a
 * list this form has already returned is never rewritten, which an operand
 * that captures a continuation would otherwise observe. */
#define VM_NATIVE_REVERSE_FRESH_LIST 2234

/* Pack a function's declared arity (a fixed count of any size, or
 * VM_FUNC_ARITY_VARIADIC) into the high bits of its func-PC constant; see
 * eshkol/backend/vm_func_arity.h for both encodings. */
#ifndef VM_PACK_FUNC_ARITY
#define VM_PACK_FUNC_ARITY(pc, arity) vm_func_arity_pack((int32_t)(pc), (int32_t)(arity))
#endif

#ifndef ESHKOL_VM_NATIVE_POLICY_DESKTOP
#define ESHKOL_VM_NATIVE_POLICY_DESKTOP 0
#endif

/*******************************************************************************
 * Instruction Set
 ******************************************************************************/

typedef enum {
    /* Constants & Stack */
    OP_NOP = 0,
    OP_CONST = 1,       /* operand = constant pool index */
    OP_NIL = 2,
    OP_TRUE = 3,
    OP_FALSE = 4,
    OP_POP = 5,
    OP_DUP = 6,

    /* Arithmetic */
    OP_ADD = 7,
    OP_SUB = 8,
    OP_MUL = 9,
    OP_DIV = 10,
    OP_MOD = 11,
    OP_NEG = 12,
    OP_ABS = 13,

    /* Comparison (push boolean) */
    OP_EQ = 14,
    OP_LT = 15,
    OP_GT = 16,
    OP_LE = 17,
    OP_GE = 18,
    OP_NOT = 19,

    /* Variables */
    OP_GET_LOCAL = 20,   /* operand = slot offset from FP */
    OP_SET_LOCAL = 21,
    OP_GET_UPVALUE = 22, /* operand = upvalue index */
    OP_SET_UPVALUE = 23,

    /* Functions */
    OP_CLOSURE = 24,     /* operand = func constant index + 8-bit capture count */
    OP_CALL = 25,        /* operand = argument count */
    OP_TAIL_CALL = 26,
    OP_RETURN = 27,

    /* Control Flow */
    OP_JUMP = 28,        /* operand = absolute target */
    OP_JUMP_IF_FALSE = 29,
    OP_LOOP = 30,        /* operand = backward target */

    /* Pairs & Lists */
    OP_CONS = 31,
    OP_CAR = 32,
    OP_CDR = 33,
    OP_NULL_P = 34,

    /* I/O */
    OP_PRINT = 35,
    OP_HALT = 36,
    OP_NATIVE_CALL = 37, /* operand = native function ID */

    OP_CLOSE_UPVALUE = 38,
    /* Vectors */
    OP_VEC_CREATE = 39,   /* operand = count; pops count values, creates vector */
    OP_VEC_REF = 40,      /* TOS=index, SOS=vector -> push vector[index] */
    OP_VEC_SET = 41,      /* TOS=value, SOS=index, TOS-2=vector -> set */
    OP_VEC_LEN = 42,      /* TOS=vector -> push length */
    /* Strings */
    OP_STR_REF = 43,      /* TOS=index, SOS=string -> push char */
    OP_STR_LEN = 44,      /* TOS=string -> push length */
    /* Type checks */
    OP_PAIR_P = 45,       /* TOS -> push (pair? TOS) */
    OP_NUM_P = 46,        /* TOS -> push (number? TOS) */
    OP_STR_P = 47,        /* TOS -> push (string? TOS) */
    OP_BOOL_P = 48,       /* TOS -> push (boolean? TOS) */
    OP_PROC_P = 49,       /* TOS -> push (procedure? TOS) */
    OP_VEC_P = 50,        /* TOS -> push (vector? TOS) */
    /* Set mutations */
    OP_SET_CAR = 51,      /* TOS=val, SOS=pair -> set car */
    OP_SET_CDR = 52,      /* TOS=val, SOS=pair -> set cdr */
    OP_POPN = 53,         /* operand=N: pop N values below TOS, keeping TOS */
    OP_OPEN_CLOSURE = 54,
    OP_CALLCC = 55,       /* call/cc: capture continuation, call TOS with it */
    OP_INVOKE_CC = 56,    /* invoke a captured continuation with a value */
    OP_PUSH_HANDLER = 57, /* operand=handler_pc: save continuation, push exception handler */
    OP_POP_HANDLER = 58,  /* remove topmost exception handler */
    OP_GET_EXN = 59,      /* push current exception value */
    OP_PACK_REST = 60,    /* operand=n_fixed: pack args into list */
    OP_WIND_PUSH = 61,    /* push after thunk onto wind stack */
    OP_WIND_POP = 62,     /* pop from wind stack */
    OP_VOID = 63,         /* push unspecified void value (return of display/newline) */

    /* Opt-in metadata immediately preceding OP_NATIVE_CALL. Its operand is a
     * BUILTINS[] index. The native-call handler validates that the named
     * builtin and native ID agree before emitting exact VM dispatch evidence.
     * Normal compilation never emits this opcode. */
    OP_LANGUAGE_COVERAGE = 64,
    /* Stable-hash marker immediately preceding a direct Scheme CALL/TCALL. */
    OP_LANGUAGE_COVERAGE_CALL = 65,

    /* operand = number of top-level binding slots established so far.
     * Emitted before the first user form and after every top-level form.
     * Commits the bindings the form established to the store, the stack
     * slots below vm->global_top, which a continuation never captures and a
     * re-entry never rolls back: running forward the boundary rises over
     * them, and in a re-entered form the new values are stored into the
     * bindings' own slots (vm_exec_global_mark() in vm_control.c). */
    OP_GLOBAL_MARK = 66,

    /* Version 2 closure encoding. The first instruction carries the full
     * constant index and the immediately following OP_CLOSURE_COUNT carries
     * the capture count losslessly. Keeping OP_CLOSURE preserves hand-built
     * chunks while allowing source closures beyond 255 captures. */
    OP_CLOSURE_LONG = 67,
    OP_CLOSURE_COUNT = 68,

    /* A non-continuable with-exception-handler must not accept a returned
     * handler value. This opcode raises the R7RS secondary condition after
     * the handler has been removed, so an enclosing handler receives it. */
    OP_RAISE_SECONDARY = 69,

    OP_TAIL_CALL_POPN = 70,

    /* Opt-in EXECUTION marker at the head of a compiled `(name ...)` form.
     * Its operand is the same stable 31-bit FNV-1a hash of the head symbol
     * that OP_LANGUAGE_COVERAGE_CALL carries. OP_LANGUAGE_COVERAGE and
     * OP_LANGUAGE_COVERAGE_CALL only ever fire from builtin dispatch, so the
     * arithmetic/comparison opcode fast paths and every inline special form
     * emitted no VM evidence at all and could never earn cross-engine
     * differential credit. This marker is what the VM compiler emits for
     * every lowered form; reaching it is execution evidence for that
     * construct. Normal compilation never emits this opcode. */
    OP_LANGUAGE_COVERAGE_FORM = 71,
    OP_LANGUAGE_COVERAGE_READ = 72, /* follows an executed binding load */
    OP_COUNT = 73
} OpCode;

typedef struct { uint8_t op; int32_t operand; } Instr;

/*******************************************************************************
 * Value Representation (tagged values)
 ******************************************************************************/

typedef enum {
    VAL_NIL = 0,
    VAL_INT = 1,
    VAL_FLOAT = 2,
    VAL_BOOL = 3,
    VAL_PAIR = 4,       /* heap pointer to cons cell */
    VAL_CLOSURE = 5,    /* heap pointer to closure */
    VAL_STRING = 6,     /* heap pointer to string */
    VAL_VECTOR = 7,     /* heap pointer to vector */
    VAL_CONTINUATION = 15, /* heap pointer to saved continuation */
} ValType;

typedef struct {
    ValType type;
    union {
        int64_t i;
        double  f;
        int     b;       /* boolean */
        int32_t ptr;     /* heap pointer (index into heap array) */
    } as;
} Value;

/* vm_error.c precedes Value in the unity build; its byte-copy carrier must
 * remain layout-compatible. No access through an aliased Value pointer. */
typedef char VmErrorValueSizeCheck[
    sizeof(((VmError*)0)->value_irritants) == sizeof(Value) ? 1 : -1];
typedef char VmErrorValuePayloadOffsetCheck[
    offsetof(Value, as) == offsetof(VmErrorValueMirror, as) ? 1 : -1];
typedef char VmErrorValueTagSizeCheck[
    sizeof(((Value*)0)->type) == sizeof(((VmErrorValueMirror*)0)->type) ? 1 : -1];

#define NIL_VAL    ((Value){.type = VAL_NIL})
#define INT_VAL(v) ((Value){.type = VAL_INT, .as.i = (v)})
#define FLOAT_VAL(v) ((Value){.type = VAL_FLOAT, .as.f = (v)})
#define BOOL_VAL(v) ((Value){.type = VAL_BOOL, .as.b = (v)})
#define PAIR_VAL(p) ((Value){.type = VAL_PAIR, .as.ptr = (p)})
#define CLOSURE_VAL(p) ((Value){.type = VAL_CLOSURE, .as.ptr = (p)})

/** @brief R7RS truthiness: only `#f` is false, everything else — including
 *         '(), 0 and "" — is truthy.
 *
 *  The `VAL_NIL` line below used to return 0, contradicting this very
 *  comment: `(if '() 'T 'F)` was `F` on the VM and `T` natively, and with it
 *  `not`/`and`/`or`/`cond`/`when`/`unless` and every `assq`/`memq`-style
 *  "did it find anything" idiom inverted.  R7RS 6.3.1 is unambiguous, and
 *  the native engine has always been right, so this is the VM's bug. */
static int is_truthy(Value v) {
    if (v.type == VAL_BOOL) return v.as.b;
    return 1;  /* everything that is not #f is true */
}

/** @brief Coerce a plain (non-heap-boxed) numeric Value to a double; 0.0
 *         for non-numeric types. See as_number_vm() for the heap-aware
 *         version that also handles rationals/bignums. */
static double as_number(Value v) {
    if (v.type == VAL_INT) return (double)v.as.i;
    if (v.type == VAL_FLOAT) return v.as.f;
    if (v.type == VAL_CHAR) return (double)v.as.i; /* codepoint (char->integer, char comparisons) */
    return 0.0;
}

/* as_number_vm defined after VM struct (needs heap access for rationals) */

/** @brief Wrap a double as an INT Value if it's an exact, small
 *         (< 1e15 in magnitude) integer, else as a FLOAT Value.
 *
 * This classifies by the result's VALUE SHAPE and therefore may only be used
 * where the operation is known to be in the EXACT domain (an exact-integer
 * fold, `inexact->exact`, an exact-integer builtin).  For anything derived
 * from operands whose exactness must be respected, use the tag-driven
 * number_val_contagious() / number_val_contagious1() below — see the comment
 * there for the class of silent wrong answers this distinction prevents. */
static Value number_val(double d) {
    /* A negative zero must stay INEXACT.  IEEE-754 makes (* -1.0 0.0) = -0.0,
     * but the integer collapse below treats -0.0 == 0 and turned it into the
     * exact integer 0, discarding the sign bit — so the VM printed 0 where
     * native prints -0, and a printed -0.0 could not round-trip. */
    if (d == 0.0 && signbit(d)) return FLOAT_VAL(d);
    if (d == (int64_t)d && fabs(d) < 1e15) return INT_VAL((int64_t)d);
    return FLOAT_VAL(d);
}

/** @brief Does @p v carry the INEXACT runtime tag?
 *
 * VAL_FLOAT is the VM's only inexact representation; VAL_INT, VAL_BIGNUM,
 * VAL_RATIONAL, VAL_I128 and VAL_CHAR are all exact.  Exactness is a property
 * of the operand's TAG, never of a result's value shape. */
static inline int vm_is_inexact_tag(Value v) { return v.type == VAL_FLOAT; }

/** @brief Wrap the double result of a BINARY numeric operation, preserving
 *         R7RS inexact contagion (R7RS 6.2.2: an operation with any inexact
 *         argument yields an inexact result).
 *
 * Classifying the result by value shape alone (bare number_val) collapsed an
 * integral-valued flonum result to the EXACT integer, which then re-entered
 * dispatch in the wrong numeric domain:
 *
 *     (- 2.0 1.0)              → exact 1  (must be inexact 1.0)
 *     (/ (- 2.0 1.0) (+ 2.0 1.0))
 *                              → 1/3      (must be 0.3333333333333333)
 *
 * The exactness of a flonum-domain result is decided HERE, by the operand
 * tags, so no downstream dispatch can mistake it for an exact integer. */
static inline Value number_val_contagious(Value a, Value b, double d) {
    if (vm_is_inexact_tag(a) || vm_is_inexact_tag(b)) return FLOAT_VAL(d);
    return number_val(d);
}

/** @brief Unary form of number_val_contagious(): (abs -2.0), (- 2.0),
 *         (floor 2.5) and (max 1.0 2.0) are inexact because their argument
 *         is, not because the value happens to be non-integral. */
static inline Value number_val_contagious1(Value a, double d) {
    if (vm_is_inexact_tag(a)) return FLOAT_VAL(d);
    return number_val(d);
}

/*******************************************************************************
 * Heap (arena-based, OALR)
 ******************************************************************************/

typedef enum {
    HEAP_CONS = 0,
    HEAP_CLOSURE = 1,
    HEAP_STRING = 2,
    HEAP_VECTOR = 3,
    HEAP_MULTI_VALUE = 4,
    HEAP_COMPLEX = 5,
    HEAP_RATIONAL = 6,
    HEAP_BIGNUM = 7,
    HEAP_DUAL = 8,
    HEAP_TENSOR = 9,
    HEAP_LOGIC_VAR = 10,
    HEAP_SUBST = 11,
    HEAP_FACT = 12,
    HEAP_KB = 13,
    HEAP_FACTOR_GRAPH = 14,
    HEAP_WORKSPACE = 15,
    HEAP_PORT = 16,
    HEAP_AD_TAPE = 17,
    HEAP_PROMISE = 18,
    HEAP_CONTINUATION = 19,
    HEAP_HASH = 20,
    HEAP_ERROR = 21,
    HEAP_BYTEVECTOR = 22,
    HEAP_PARAMETER = 23,
    HEAP_HYPER_DUAL = 24,
    HEAP_RIEMANNIAN_ADAM_STATE = 25,
    HEAP_FUTURE = 26,
    HEAP_I128 = 27,
    HEAP_PRNG = 28,
} HeapType;

typedef struct {
    HeapType type;
    union {
        struct { Value car; Value cdr; } cons;
        struct {
            int32_t func_pc;
            /* Declared fixed-argument arity of the function, packed into the
             * high bits of the func-PC constant at compile time and unpacked by
             * OP_CLOSURE — so it survives ESKB serialization (the entry table's
             * offsets don't, since bodies are re-laid-out on load).  -1 means
             * unknown (an anonymous/synthesized closure); a variadic function
             * records VM_FUNC_ARITY_VARIADIC.  Read via vm_closure_arity() so `gradient` can
             * expand a point to a callable's true signature. */
            int32_t arity;
            int32_t n_upvalues;
            /* These arrays are allocated with the closure's actual capture
             * count by vm_exec_closure(). Keeping the storage out of the
             * fixed HeapObject layout prevents a large closure from
             * overwriting neighboring fields or losing captures. */
            Value* upvalues;
            /* -1 means closed/captured-by-value; otherwise this is an
             * absolute VM stack slot shared by every closure that captures
             * the same live top-level binding. */
            int32_t* open_slots;
        } closure;
        struct { void* ptr; int subtype; } opaque;  /* for complex, rational, tensor, logic, etc. */
        struct { uint64_t state; } prng; /* leaf, no pointers or external allocation */
    };
} HeapObject;

typedef struct {
    int active;
    int32_t ptr;
    int len;
    char text[256];
} VmSymbolCacheEntry;

/** @brief Per-open-region bookkeeping for the Stage-1 region evacuator.
 *
 * `slots` records, in allocation order, every heap-object index handed out
 * while this region was the innermost open one.  It is the ONLY authority on
 * region membership: `next_free` cannot be used as a base pointer once the
 * evacuator recycles index-space, because a later region can be handed an
 * index below its own start.
 *
 * `pinned` marks a region that must NOT be reclaimed — a region that allocated
 * an object of a subtype the evacuator does not deep-walk, or one that had a
 * continuation captured inside it.  A pinned region promotes wholesale into its
 * parent (exactly the pre-evacuator behaviour) instead of freeing anything, so
 * an uncovered case degrades to a leak and never to a dangling index.
 */
typedef struct {
    int32_t* slots;
    int32_t  n_slots;
    int32_t  cap_slots;
    int      pinned;
    const char* pin_reason;
    /* Objects of a subtype classified VM_EVAC_ROOT (ports, futures,
     * manifolds) allocated in, or inherited by, this region. They are mark
     * roots at the region's exit; listing them at creation is what lets the
     * exit find them without walking every slot the region allocated. */
    int32_t* roots;
    int32_t  n_roots;
    int32_t  cap_roots;
    /* Remembered set: objects owned by an OLDER region (or the global heap)
     * into which a store put a reference to an object of this region. With
     * the root set, these are the only places a reference into this region
     * can come from, so the exit marks from them instead of from the whole
     * heap (heap_write_barrier, vm_evac_mark_roots). */
    int32_t* remembered;
    int32_t  n_remembered;
    int32_t  cap_remembered;
    uint32_t region_id;          /* stamp for remembered-set deduplication */
    uint64_t unbarriered_at_push; /* Heap.unbarriered_events when pushed */
} VmHeapRegionSlots;

/** @brief A run of free object-table indices handed over in one piece.
 *
 * A region's membership list, once its survivors are taken out of it, holds
 * exactly the indices the region frees. Leaving the region pushes that array
 * onto this stack as it stands instead of copying it index by index, so the
 * cost of returning the indices does not depend on how many there are. */
typedef struct VmFreeSlotChunk {
    int32_t* slots;
    int32_t  n_slots;
    int32_t  cap_slots;
    struct VmFreeSlotChunk* next;
} VmFreeSlotChunk;

typedef struct {
    uint64_t generation;
    int32_t car_node;
    int32_t cdr_node;
    int* captures;
    int capture_count;
} VmAdPairNodes;

typedef struct {
    VmRegionStack regions;
    HeapObject** objects;    /* array of pointers to arena-allocated objects */
    int32_t next_free;
    int32_t capacity;
    /* Lazily allocated, heap-indexed reverse-tape metadata for pair fields.
     * Kept out of HeapObject so ordinary VM objects pay no size overhead. */
    VmAdPairNodes* ad_pair_nodes;
    int32_t ad_nodes_capacity;
    /* SW-14 growth watchdog. Before the Stage-1 evacuator the VM heap had no
     * reclamation of any kind and this watchdog was the whole story; it is kept
     * because `with-region` is opt-in and a workload that never opens a region
     * still grows monotonically. These two fields turn that growth into a NAMED
     * diagnostic at a budget. */
    uint32_t alloc_tick;         /* allocations since the last budget probe */
    int      budget_reported;    /* the budget diagnostic is emitted once */

    /* ── Stage-1 region evacuator state (SW-14 close) ────────────────────── */
    VmHeapRegionSlots region_slots[VM_ARENA_MAX_REGIONS];
    unsigned char* markbits;     /* 1 bit per object index; grown with `objects` */
    int32_t markbits_cap;        /* indices covered by `markbits` */
    int32_t* mark_stack;         /* worklist of object indices during a mark   */
    int32_t  mark_stack_n;
    int32_t  mark_stack_cap;
    int32_t* free_slots;         /* recycled object-table indices              */
    int32_t  n_free_slots;
    int32_t  cap_free_slots;
    /* Further free indices, one array per region exit that returned them in
     * bulk. heap_alloc() takes from free_slots first and adopts the next
     * chunk's array when free_slots runs dry. */
    VmFreeSlotChunk* free_chunks;
    /* Position of each index in its owning region's membership list (valid
     * only while the index is listed there), so a survivor can be taken out
     * of the list in O(1). Sized with `objects`. */
    int32_t* slot_pos;
    /* Work counters of the most recent region exit, read by the count-based
     * scaling tests: objects the mark visited, region objects that survived,
     * and object-table entries the exit touched one by one. */
    uint64_t last_exit_marked;
    uint64_t last_exit_survivors;
    uint64_t last_exit_slot_ops;
    uint64_t last_exit_freed;
    uint64_t last_exit_cleared; /* object-table entries the exit stored NULL into */
    int      last_exit_bulk;     /* 1 when the exit returned its indices in bulk */
    /* Owning region depth of each object (0 = global heap), sized with
     * `objects`: set at allocation, lowered when an exit promotes the object.
     * NULL after an allocation failure, which disables the remembered-set
     * mark. */
    uint8_t*  slot_depth;
    uint32_t* rem_stamp;         /* region_id an object was last remembered in */
    uint32_t  next_region_id;
    /* Mutations the write barrier did not see: a native call outside the
     * audited list, a store whose value could not be classified, or a
     * remembered-set entry that could not be recorded. A region whose exit
     * sees this counter changed since its push marks from the whole heap. */
    uint64_t  unbarriered_events;
    int       evac_mark_depth;   /* nonzero: the mark follows only this depth */
    int       last_exit_remembered; /* 1 when the last exit used the remembered set */
    /* Cumulative account of how region exits were marked, reported under
     * ESHKOL_VM_REGION_STATS=1. The fallback reasons are disjoint and are
     * recorded in the order tested, so they sum with exits_remembered to
     * exits_total. */
    uint64_t exits_total;
    uint64_t exits_remembered;      /* marked from roots + remembered set */
    uint64_t exits_audited;         /* remembered mark checked against a whole-heap mark */
    uint64_t exits_full_disabled;   /* ESHKOL_VM_REGION_REMEMBERED=0 */
    uint64_t exits_full_no_state;   /* the per-object depth or stamp table is missing */
    uint64_t exits_full_unbarriered;/* a native outside the audited list ran */
    uint64_t exits_full_pinned;     /* the exit could not evacuate at all */
    int32_t* evac_survivors;     /* region objects found live by the mark */
    int32_t  n_evac_survivors;
    int32_t  cap_evac_survivors;
    int      evac_survivors_failed;
    /* Cumulative evacuator metrics, reported by `(vm-region-stats)`-style
     * diagnostics and asserted by tests/memory/vm_region_evacuator_test.sh. */
    uint64_t regions_reclaimed;
    uint64_t regions_pinned;
    uint64_t objects_reclaimed;
    uint64_t objects_promoted;
    uint64_t bytes_reclaimed;
    uint64_t bytes_promoted;
    uint64_t continuation_pinned_bytes;
    int continuation_pin_failed;
    uint64_t handler_regions_opened;
    uint64_t handler_regions_closed;
} Heap;

#ifndef ESHKOL_VM_CONTINUATION_PIN_BUDGET
#define ESHKOL_VM_CONTINUATION_PIN_BUDGET (64ULL * 1024ULL * 1024ULL)
#endif

/** @return the VM arena budget in bytes past which the growth watchdog speaks,
 *          or 0 when the watchdog is disabled.
 *
 * `ESHKOL_VM_HEAP_BUDGET_MB` overrides the default; `0` disables the watchdog
 * entirely. The default is deliberately far above any test or ordinary
 * program, so the diagnostic means "this workload really is growing without
 * bound", never "this program is big".
 */
static size_t vm_heap_budget_bytes(void) {
    static size_t cached = (size_t)-1;
    if (cached != (size_t)-1) return cached;
    cached = (size_t)vm_host_env_long("ESHKOL_VM_HEAP_BUDGET_MB", 1024)
             * 1024u * 1024u;
    return cached;
}

/** @return 1 when crossing the budget must be fatal rather than advisory
 *          (`ESHKOL_VM_HEAP_BUDGET_FATAL=1`), so a CI lane can gate on it. */
static int vm_heap_budget_fatal(void) {
    return vm_host_env_flag("ESHKOL_VM_HEAP_BUDGET_FATAL");
}

/** @brief Initialize the VM heap: sets up its arena region stack and the
 *         object-pointer table (fixed capacity HEAP_SIZE). */
static void heap_init(Heap* h) {
    h->ad_pair_nodes = NULL;
    h->ad_nodes_capacity = 0;
    vm_region_stack_init(&h->regions);
    h->capacity = HEAP_SIZE;
    h->objects = (HeapObject**)calloc(h->capacity, sizeof(HeapObject*));
    h->next_free = 0;
    h->alloc_tick = 0;
    h->budget_reported = 0;
    memset(h->region_slots, 0, sizeof(h->region_slots));
    h->markbits = NULL;
    h->markbits_cap = 0;
    h->mark_stack = NULL;
    h->mark_stack_n = 0;
    h->mark_stack_cap = 0;
    h->free_slots = NULL;
    h->n_free_slots = 0;
    h->cap_free_slots = 0;
    h->free_chunks = NULL;
    h->slot_pos = (int32_t*)malloc((size_t)h->capacity * sizeof(int32_t));
    if (h->slot_pos) memset(h->slot_pos, 0xff, (size_t)h->capacity * sizeof(int32_t));
    h->last_exit_marked = h->last_exit_survivors = 0;
    h->last_exit_slot_ops = h->last_exit_freed = h->last_exit_cleared = 0;
    h->last_exit_bulk = 0;
    h->evac_survivors = NULL;
    h->n_evac_survivors = h->cap_evac_survivors = 0;
    h->evac_survivors_failed = 0;
    h->slot_depth = (uint8_t*)calloc((size_t)h->capacity, 1);
    h->rem_stamp = (uint32_t*)calloc((size_t)h->capacity, sizeof(uint32_t));
    h->next_region_id = 1;
    h->unbarriered_events = 0;
    h->evac_mark_depth = 0;
    h->last_exit_remembered = 0;
    h->exits_total = h->exits_remembered = h->exits_audited = 0;
    h->exits_full_disabled = h->exits_full_no_state = 0;
    h->exits_full_unbarriered = h->exits_full_pinned = 0;
    h->regions_reclaimed = 0;
    h->regions_pinned = 0;
    h->objects_reclaimed = 0;
    h->objects_promoted = 0;
    h->bytes_reclaimed = 0;
    h->bytes_promoted = 0;
    h->continuation_pinned_bytes = 0;
    h->continuation_pin_failed = 0;
    h->handler_regions_opened = 0;
    h->handler_regions_closed = 0;
}

/** @return total bytes the VM's arenas hold: the global arena plus every open
 *          region's arena. This is the VM's real memory footprint: the Stage-1
 *          evacuator returns a popped region's dead blocks to the allocator,
 *          but the global arena itself is never released. */
static size_t heap_arena_bytes(const Heap* h) {
    size_t total = h->regions.global_arena.total_allocated;
    for (int i = 0; i < h->regions.depth; i++)
        if (h->regions.stack[i]) total += h->regions.stack[i]->arena.total_allocated;
    return total;
}

/**
 * @brief Growth watchdog: name the VM's unbounded heap growth once it crosses
 *        the configured budget, instead of letting it stay silent.
 *
 * This outlived the SW-14 close. `with-region` reclaims now, but OUTSIDE a
 * region the VM heap has no reclamation of any kind — no collector, no
 * per-loop nursery — so a workload that never opens a region still grows
 * monotonically, and should be told so.
 *
 * Sampled every 4096 allocations so the per-allocation cost is a counter
 * increment and a compare. The message is deliberately specific: it names the
 * mechanism that DOES reclaim on this substrate, so a reader who is growing
 * without bound is told what to reach for rather than left to rediscover it.
 */
static void heap_check_budget(Heap* h) {
    if (h->budget_reported) return;
    if (++h->alloc_tick < 4096u) return;
    h->alloc_tick = 0;
    size_t budget = vm_heap_budget_bytes();
    if (budget == 0) return;
    size_t used = heap_arena_bytes(h);
    if (used < budget) return;
    h->budget_reported = 1;
    fprintf(stderr,
            "eshkol-vm: heap budget exceeded — %.1f MB of arena allocated "
            "(budget %.0f MB, ESHKOL_VM_HEAP_BUDGET_MB).\n"
            "  Outside a region the bytecode VM does not reclaim heap memory: the "
            "global arena grows monotonically. `(with-region ...)` is the "
            "mechanism that returns memory here — it reclaims as of the Stage-1 "
            "evacuator (docs/reference/runtime/memory-model.md).\n"
            "  Wrap the allocating step in `(with-region ('step SIZE) ...)`, or "
            "set ESHKOL_VM_HEAP_BUDGET_MB=0 to silence this, or "
            "ESHKOL_VM_HEAP_BUDGET_FATAL=1 to make it fail closed. "
            "handler_regions_open=%llu closed=%llu reclaimed=%llu promoted=%llu.\n",
            (double)used / (1024.0 * 1024.0),
            (double)budget / (1024.0 * 1024.0),
            (unsigned long long)h->handler_regions_opened,
            (unsigned long long)h->handler_regions_closed,
            (unsigned long long)h->regions_reclaimed,
            (unsigned long long)h->bytes_promoted);
    if (vm_heap_budget_fatal()) {
        fprintf(stderr, "eshkol-vm: ERROR: heap budget is fatal "
                        "(ESHKOL_VM_HEAP_BUDGET_FATAL=1); terminating.\n");
        exit(1);
    }
}

/**
 * @brief One-time notice that the region HANDLE surface on the bytecode VM
 *        reclaims nothing (Stage-2).
 *
 * `region-open` and `region-close` resolve and behave identically on both
 * substrates — same handle protocol, same validation, same error messages —
 * but on the VM a close reclaims no VM heap. `with-region` DOES reclaim here
 * as of the Stage-1 evacuator (lib/backend/vm_region_evac.c), which is why
 * this notice fires only on the handle surface: a user who reached for the
 * memory tool and silently got no memory back is the thing worth saying, and
 * saying it about `with-region` would now be false. Emitted at most once per
 * process, on stderr, and suppressed by `ESHKOL_VM_REGION_QUIET=1`.
 */
static void vm_region_reclaim_notice(void) {
    static int said = 0;
    if (said) return;
    said = 1;
    if (vm_host_env_flag("ESHKOL_VM_REGION_QUIET")) return;
    fprintf(stderr,
            "eshkol-vm: note: the region HANDLE surface (region-open / "
            "region-close) is bookkeeping-only on the bytecode VM — the handle "
            "protocol, its validation and its errors are identical to native, "
            "but a close reclaims no VM heap. `(with-region ...)` DOES reclaim "
            "here as of the Stage-1 evacuator; the handle surface is Stage-2 "
            "(docs/reference/runtime/memory-model.md). Set "
            "ESHKOL_VM_REGION_QUIET=1 to silence this note.\n");
}

/** @brief Record heap index @p slot as belonging to the innermost open region.
 *
 * Membership is recorded explicitly rather than inferred from an index range,
 * because index recycling means a region's slots are not contiguous and not
 * necessarily above the region's start. On allocation failure the region is
 * PINNED: an incomplete membership list must never let the evacuator conclude
 * that an object it forgot about is dead.
 */
static void heap_region_record_slot(Heap* h, int32_t slot) {
    int d = h->regions.depth - 1;
    if (d < 0 || d >= VM_ARENA_MAX_REGIONS) return;
    VmHeapRegionSlots* rs = &h->region_slots[d];
    if (rs->n_slots >= rs->cap_slots) {
        int32_t cap = rs->cap_slots > 0 ? rs->cap_slots * 2 : 256;
        int32_t* grown = (int32_t*)realloc(rs->slots, (size_t)cap * sizeof(int32_t));
        if (!grown) {
            rs->pinned = 1;
            rs->pin_reason = "region membership list could not grow";
            return;
        }
        rs->slots = grown;
        rs->cap_slots = cap;
    }
    if (h->slot_pos && slot >= 0 && slot < h->capacity) h->slot_pos[slot] = rs->n_slots;
    rs->slots[rs->n_slots++] = slot;
}

/** @return 1 for the heap tags whose instances own a resource whose lifetime
 *          is not a region's (the VM_EVAC_ROOT rows of the evacuator's
 *          coverage table; vm_evac_assert_table_total() checks the two agree). */
static inline int heap_type_is_region_root(int type) {
    return type == HEAP_PORT || type == HEAP_FUTURE || type == 30 /* manifold */;
}

/** @brief Register @p slot, just typed @p type, with the innermost open region
 *         if its subtype must survive that region's exit.
 *
 * Every site that gives a heap object a VM_EVAC_ROOT subtype calls this right
 * after setting the type. A registration that cannot be recorded pins the
 * region, so a missing entry can only cost reclamation. */
static void heap_note_object_type(Heap* h, int32_t slot, int type) {
    if (!heap_type_is_region_root(type)) return;
    int d = h->regions.depth - 1;
    if (d < 0 || d >= VM_ARENA_MAX_REGIONS) return;
    VmHeapRegionSlots* rs = &h->region_slots[d];
    if (rs->n_roots >= rs->cap_roots) {
        int32_t cap = rs->cap_roots > 0 ? rs->cap_roots * 2 : 16;
        int32_t* grown = (int32_t*)realloc(rs->roots, (size_t)cap * sizeof(int32_t));
        if (!grown) {
            rs->pinned = 1;
            rs->pin_reason = "region root list could not grow";
            return;
        }
        rs->roots = grown;
        rs->cap_roots = cap;
    }
    rs->roots[rs->n_roots++] = slot;
}

/** @brief Grow the object table (and the per-index side arrays sized with it)
 *         to @p new_cap entries. @return 0 on allocation failure, leaving the
 *         table as it was. */
static int heap_grow_table(Heap* h, int32_t new_cap) {
    if (new_cap <= h->capacity) return 1;
    HeapObject** grown =
        (HeapObject**)realloc(h->objects, (size_t)new_cap * sizeof(HeapObject*));
    if (!grown) return 0;
    memset(grown + h->capacity, 0,
           (size_t)(new_cap - h->capacity) * sizeof(HeapObject*));
    h->objects = grown;
    if (h->slot_pos) {
        int32_t* pos = (int32_t*)realloc(h->slot_pos, (size_t)new_cap * sizeof(int32_t));
        if (pos) {
            memset(pos + h->capacity, 0xff, (size_t)(new_cap - h->capacity) * sizeof(int32_t));
            h->slot_pos = pos;
        } else {
            /* Without positions a survivor cannot be taken out of its list in
             * O(1); region exits fall back to walking the list. */
            free(h->slot_pos);
            h->slot_pos = NULL;
        }
    }
    if (h->slot_depth) {
        uint8_t* d = (uint8_t*)realloc(h->slot_depth, (size_t)new_cap);
        if (d) {
            memset(d + h->capacity, 0, (size_t)(new_cap - h->capacity));
            h->slot_depth = d;
        } else {
            free(h->slot_depth);
            h->slot_depth = NULL;
        }
    }
    if (h->rem_stamp) {
        uint32_t* r = (uint32_t*)realloc(h->rem_stamp, (size_t)new_cap * sizeof(uint32_t));
        if (r) {
            memset(r + h->capacity, 0, (size_t)(new_cap - h->capacity) * sizeof(uint32_t));
            h->rem_stamp = r;
        } else {
            free(h->rem_stamp);
            h->rem_stamp = NULL;
        }
    }
    h->capacity = new_cap;
    return 1;
}

/** @brief Make the next bulk-returned run of free indices the active free
 *         list once the current one is empty. @return 1 if one was adopted. */
static int heap_adopt_free_chunk(Heap* h) {
    VmFreeSlotChunk* c = h->free_chunks;
    if (!c || h->n_free_slots > 0) return 0;
    h->free_chunks = c->next;
    free(h->free_slots);                 /* empty: every entry was handed out */
    h->free_slots = c->slots;
    h->n_free_slots = c->n_slots;
    h->cap_free_slots = c->cap_slots;
    free(c);
    return 1;
}

/** @brief Fold every bulk-returned run back into the flat free list, for the
 *         callers that snapshot and restore `free_slots` by position. */
static int heap_flatten_free_chunks(Heap* h) {
    while (h->free_chunks) {
        VmFreeSlotChunk* c = h->free_chunks;
        if (h->n_free_slots == 0) { heap_adopt_free_chunk(h); continue; }
        int64_t need = (int64_t)h->n_free_slots + c->n_slots;
        if (need > INT32_MAX) return 0;
        if (need > h->cap_free_slots) {
            int32_t* grown = (int32_t*)realloc(h->free_slots, (size_t)need * sizeof(int32_t));
            if (!grown) return 0;
            h->free_slots = grown;
            h->cap_free_slots = (int32_t)need;
        }
        memcpy(h->free_slots + h->n_free_slots, c->slots, (size_t)c->n_slots * sizeof(int32_t));
        h->n_free_slots += c->n_slots;
        h->free_chunks = c->next;
        free(c->slots);
        free(c);
    }
    return 1;
}

/** @brief Allocate a new (zeroed) HeapObject slot from the arena and
 *         register it in the object table.
 * @return The new object's heap index, or -1 on capacity/allocation
 *         failure.
 */
static int32_t heap_alloc(Heap* h) {
    if (h->n_free_slots == 0) heap_adopt_free_chunk(h);
    if (h->n_free_slots == 0 && h->next_free >= h->capacity) {
        /* The object table is a growable pointer array, not a fixed pool.
         * It used to be sized once at HEAP_SIZE, which turned any workload
         * whose live-object count exceeded that (e.g. an N-parameter
         * forward-mode gradient, which boxes N duals per pass for N passes)
         * into a hard "HEAP OVERFLOW" instead of a slower-but-correct run.
         * Grow geometrically up to ESHKOL_VM_HEAP_MAX_SIZE, which is the one
         * remaining bound and is reported by name when it is reached. */
        if (h->capacity >= ESHKOL_VM_HEAP_MAX_SIZE) {
            fprintf(stderr, "ERROR: VM heap object limit reached "
                            "(ESHKOL_VM_HEAP_MAX_SIZE=%d objects)\n",
                    (int)ESHKOL_VM_HEAP_MAX_SIZE);
            return -1;
        }
        int32_t new_cap = (h->capacity > 0) ? h->capacity * 2 : 1024;
        if (new_cap > ESHKOL_VM_HEAP_MAX_SIZE || new_cap < 0)
            new_cap = ESHKOL_VM_HEAP_MAX_SIZE;
        if (!heap_grow_table(h, new_cap)) {
            fprintf(stderr, "ERROR: VM heap object table growth to %d objects failed\n",
                    (int)new_cap);
            return -1;
        }
    }
    HeapObject* obj = (HeapObject*)vm_alloc(&h->regions, sizeof(HeapObject));
    if (!obj) { fprintf(stderr, "ARENA OOM\n"); return -1; }
    memset(obj, 0, sizeof(HeapObject));

    /* Prefer a slot recycled by a previous region pop over growing the table;
     * the index space is a monotone counter otherwise, and a `with-region`
     * loop that reclaimed its arena but not its indices would still climb
     * (ledger SW-14, item 4 of scope_of_the_real_fix). Recycling is disabled
     * under ESHKOL_VM_REGION_RECYCLE=0 and under poison mode, where a freed
     * slot is deliberately left NULL forever so a missed reference faults
     * instead of aliasing a fresh object. */
    int32_t slot;
    if (h->n_free_slots > 0) {
        slot = h->free_slots[--h->n_free_slots];
    } else {
        slot = h->next_free++;
    }
    h->objects[slot] = obj;
    if (slot >= 0 && slot < h->ad_nodes_capacity) {
        free(h->ad_pair_nodes[slot].captures);
        h->ad_pair_nodes[slot] = (VmAdPairNodes){0, -1, -1, NULL, 0};
    }
    if (h->slot_depth) h->slot_depth[slot] = (uint8_t)h->regions.depth;
    if (h->rem_stamp) h->rem_stamp[slot] = 0;
    if (h->regions.depth > 0) heap_region_record_slot(h, slot);
    heap_check_budget(h);
    return slot;
}

/** @return 1 and the heap index when @p v names a heap object, 0 for an
 *          immediate, -1 for a ValType this classification does not know.
 *
 * TOTAL over ValType, shared by the write barrier and the region evacuator
 * (vm_evac_value_ref). A new ValType falls to -1, which both treat as "could
 * be a reference": the barrier counts an unbarriered event, the evacuator
 * pins. */
static int heap_value_ref(Value v, int32_t* out_index) {
    switch ((int)v.type) {
    case VAL_NIL: case VAL_INT: case VAL_FLOAT: case VAL_BOOL:
    case VAL_VOID: case VAL_CHAR: case VAL_EOF:
        return 0;
    case VAL_PAIR: case VAL_CLOSURE: case VAL_STRING: case VAL_VECTOR:
    case VAL_TENSOR: case VAL_KB: case VAL_COMPLEX: case VAL_RATIONAL:
    case VAL_BIGNUM: case VAL_DUAL: case VAL_FACTOR_GRAPH: case VAL_CONTINUATION:
    case VAL_WORKSPACE: case VAL_SUBST: case VAL_HASH: case VAL_BYTEVECTOR:
    case VAL_PARAMETER_OBJ: case VAL_AD_TAPE: case VAL_ERROR_OBJ:
    case VAL_MANIFOLD: case VAL_PORT: case VAL_HYPER_DUAL:
    case VAL_RIEMANNIAN_ADAM_STATE: case VAL_FUTURE: case VAL_MULTI_VALUE:
    case VAL_SYMBOL: case VAL_I128: case VAL_PRNG:
        *out_index = v.as.ptr;
        return 1;
    default:
        return -1;
    }
}

/** @brief Record a mutation the write barrier could not account for, so the
 *         exit of every region open now marks from the whole heap. */
static inline void heap_note_unbarriered(Heap* h) {
    if (h->regions.depth > 0) h->unbarriered_events++;
}

/** @brief Add @p container to the remembered set of the region at depth
 *         @p depth (1-based), once per region. */
static void heap_remember(Heap* h, int depth, int32_t container) {
    VmHeapRegionSlots* rs = &h->region_slots[depth - 1];
    if (h->rem_stamp[container] == rs->region_id) return;
    if (rs->n_remembered >= rs->cap_remembered) {
        int32_t cap = rs->cap_remembered > 0 ? rs->cap_remembered * 2 : 64;
        int32_t* grown = (int32_t*)realloc(rs->remembered, (size_t)cap * sizeof(int32_t));
        if (!grown) { h->unbarriered_events++; return; }
        rs->remembered = grown;
        rs->cap_remembered = cap;
    }
    rs->remembered[rs->n_remembered++] = container;
    h->rem_stamp[container] = rs->region_id;
}

/** @brief Region write barrier: @p v has just been stored into heap object
 *         @p container.
 *
 * When the stored object belongs to a younger region than the container, the
 * container is remembered by that region: at its exit the region marks from
 * the container's fields as well as from the root set. Stores into the
 * operand stack need no barrier (the stack is a root). Every store into an
 * existing heap object made by VM opcodes goes through here; native calls
 * outside the audited list count as unbarriered instead
 * (vm_native_store_audited). */
static void heap_write_barrier(Heap* h, int32_t container, Value v) {
    if (h->regions.depth <= 0) return;
    int32_t vi = -1;
    int kind = heap_value_ref(v, &vi);
    if (kind == 0) return;
    if (kind < 0 || !h->slot_depth || !h->rem_stamp) { h->unbarriered_events++; return; }
    if (vi < 0 || vi >= h->capacity || container < 0 || container >= h->capacity) return;
    int dv = h->slot_depth[vi], dc = h->slot_depth[container];
    if (dv <= dc) return;                      /* value lives at least as long */
    if (dv > h->regions.depth) { h->unbarriered_events++; return; }
    heap_remember(h, dv, container);
}

/** @brief Push a new arena region scope onto the heap (see OALR — objects
 *         allocated after this call are freed in bulk by the matching
 *         heap_region_pop(), minus whatever escapes). */
static int heap_region_push(Heap* h, const char* name, size_t size_hint) {
    if (!vm_region_push(&h->regions, name, size_hint)) return 0;
    int d = h->regions.depth - 1;
    if (d >= 0 && d < VM_ARENA_MAX_REGIONS) {
        h->region_slots[d].n_slots = 0;
        h->region_slots[d].n_roots = 0;
        h->region_slots[d].n_remembered = 0;
        h->region_slots[d].pinned = 0;
        h->region_slots[d].pin_reason = NULL;
        h->region_slots[d].unbarriered_at_push = h->unbarriered_events;
        if (h->next_region_id == 0) {
            /* The stamp space wrapped: forget every stamp so no object reads
             * as already remembered by a region that merely reuses an id. */
            if (h->rem_stamp) memset(h->rem_stamp, 0, (size_t)h->capacity * sizeof(uint32_t));
            for (int i = 0; i < VM_ARENA_MAX_REGIONS; i++) h->region_slots[i].region_id = 0;
            h->next_region_id = 1;
            for (int i = 0; i <= d; i++) h->region_slots[i].region_id = h->next_region_id++;
        } else {
            h->region_slots[d].region_id = h->next_region_id++;
        }
    }
    return 1;
}

/** @brief Mark the innermost open region as un-reclaimable, naming why.
 *
 * A pinned region promotes wholesale into its parent on pop: nothing is freed
 * and no object slot is retired. Every case the evacuator is not certain it can
 * walk goes through here, so an uncovered case degrades to the pre-evacuator
 * leak instead of to a dangling heap index. */
static void heap_region_pin(Heap* h, const char* reason) {
    int d = h->regions.depth - 1;
    if (d < 0 || d >= VM_ARENA_MAX_REGIONS) return;
    if (h->region_slots[d].pinned) return;
    h->region_slots[d].pinned = 1;
    h->region_slots[d].pin_reason = reason;
}

/** @brief Pin every currently-open region (used when a captured continuation
 *         could resurrect a region body that a pop would otherwise free). */
static int heap_region_pin_all(Heap* h, const char* reason) {
    uint64_t additional = 0;
    for (int d = 0; d < h->regions.depth && d < VM_ARENA_MAX_REGIONS; d++) {
        VmHeapRegionSlots* rs = &h->region_slots[d];
        if (!rs->pinned)
            /* A region can retain substantial out-of-line payloads (vectors,
             * strings, continuations, ...), which do not have one heap slot
             * per byte. Charge the arena's actual used bytes, matching the
             * native pin budget, rather than only the fixed object headers. */
            additional += (uint64_t)h->regions.stack[d]->arena.total_used;
    }
    if (additional > ESHKOL_VM_CONTINUATION_PIN_BUDGET -
                    (h->continuation_pinned_bytes < ESHKOL_VM_CONTINUATION_PIN_BUDGET
                         ? h->continuation_pinned_bytes : ESHKOL_VM_CONTINUATION_PIN_BUDGET)) {
        fprintf(stderr,
                "eshkol-vm: ERROR: continuation region-pin budget exceeded "
                "(%llu bytes); capture rejected to prevent an unbounded pinned-region leak\n",
                (unsigned long long)ESHKOL_VM_CONTINUATION_PIN_BUDGET);
        h->continuation_pin_failed = 1;
        return 0;
    }
    for (int d = 0; d < h->regions.depth && d < VM_ARENA_MAX_REGIONS; d++) {
        if (!h->region_slots[d].pinned) {
            h->region_slots[d].pinned = 1;
            h->region_slots[d].pin_reason = reason;
            h->continuation_pinned_bytes +=
                (uint64_t)h->regions.stack[d]->arena.total_used;
        }
    }
    return 1;
}

/* Defined in vm_region_evac.c (after every heap payload type is in scope).
 *
 * vm_region_evacuate_pop() pops the innermost region, promoting whatever is
 * still reachable and returning the rest to the allocator.
 *
 * vm_region_bracket_unwind_to() is the SINGLE teardown entry point, the VM
 * counterpart of native's eshkol_region_unwind_to(): normal `with-region`
 * exit, a raise crossing a region, and a continuation transfer all go through
 * it, so the structured and unstructured paths cannot drift apart. */
static void vm_region_evacuate_pop(VM* vm);
static void vm_region_bracket_unwind_to(VM* vm, int target_brackets);
static int vm_region_bracket_unwind_pinned(VM* vm, int target_brackets);
/* Fails the process if the evacuator's subtype coverage table has a hole. */
static void vm_evac_assert_table_total(void);

/**
 * @brief Report how this process's region exits were marked
 *        (ESHKOL_VM_REGION_STATS=1).
 *
 * The point of the line is non-vacuity: a run that reports exits_audited=0 has
 * audited nothing, whatever else it checked, and a run whose exits are mostly
 * full=... does not exercise the remembered path at all. Lanes that mean to
 * audit the remembered set require a nonzero audited count from this line.
 */
static void heap_report_exit_stats(const Heap* h) {
    if (!vm_host_env_flag("ESHKOL_VM_REGION_STATS")) return;
    fprintf(stderr,
            "eshkol-vm: region exits: total=%llu remembered=%llu audited=%llu "
            "full=%llu (disabled=%llu no-state=%llu unbarriered=%llu pinned=%llu)\n",
            (unsigned long long)h->exits_total,
            (unsigned long long)h->exits_remembered,
            (unsigned long long)h->exits_audited,
            (unsigned long long)(h->exits_full_disabled + h->exits_full_no_state +
                                 h->exits_full_unbarriered + h->exits_full_pinned),
            (unsigned long long)h->exits_full_disabled,
            (unsigned long long)h->exits_full_no_state,
            (unsigned long long)h->exits_full_unbarriered,
            (unsigned long long)h->exits_full_pinned);
}

/** @brief Tear down the heap's arena region stack and free its object
 *         table. */
static void heap_destroy(Heap* h) {
    heap_report_exit_stats(h);
    vm_region_stack_destroy(&h->regions);
    for (int i = 0; i < VM_ARENA_MAX_REGIONS; i++) {
        free(h->region_slots[i].slots);
        free(h->region_slots[i].roots);
        free(h->region_slots[i].remembered);
    }
    free(h->slot_depth); h->slot_depth = NULL;
    free(h->rem_stamp); h->rem_stamp = NULL;
    memset(h->region_slots, 0, sizeof(h->region_slots));
    while (h->free_chunks) {
        VmFreeSlotChunk* c = h->free_chunks;
        h->free_chunks = c->next;
        free(c->slots);
        free(c);
    }
    free(h->slot_pos); h->slot_pos = NULL;
    free(h->evac_survivors); h->evac_survivors = NULL;
    h->n_evac_survivors = h->cap_evac_survivors = 0;
    free(h->markbits);   h->markbits = NULL;   h->markbits_cap = 0;
    free(h->mark_stack); h->mark_stack = NULL; h->mark_stack_n = h->mark_stack_cap = 0;
    free(h->free_slots); h->free_slots = NULL; h->n_free_slots = h->cap_free_slots = 0;
    for (int32_t i = 0; i < h->ad_nodes_capacity; ++i)
        free(h->ad_pair_nodes[i].captures);
    free(h->ad_pair_nodes); h->ad_pair_nodes = NULL; h->ad_nodes_capacity = 0;
    free(h->objects);
    h->objects = NULL;
}

static int heap_ad_pair_nodes_set(Heap* h, int32_t ptr, uint64_t generation,
                                  int car_node, int cdr_node) {
    if (!h || ptr < 0) return 0;
    if (car_node == -1 && cdr_node == -1 && ptr >= h->ad_nodes_capacity) return 1;
    if (ptr >= h->ad_nodes_capacity) {
        int32_t capacity = h->capacity;
        if (capacity <= ptr) capacity = ptr + 1;
        if ((size_t)capacity > SIZE_MAX / sizeof(VmAdPairNodes)) return 0;
        VmAdPairNodes* nodes = (VmAdPairNodes*)malloc((size_t)capacity * sizeof(VmAdPairNodes));
        if (!nodes) return 0;
        for (int32_t i = 0; i < capacity; ++i)
            nodes[i] = (VmAdPairNodes){0, -1, -1, NULL, 0};
        if (h->ad_nodes_capacity > 0) {
            memcpy(nodes, h->ad_pair_nodes,
                   (size_t)h->ad_nodes_capacity * sizeof(VmAdPairNodes));
        }
        free(h->ad_pair_nodes);
        h->ad_pair_nodes = nodes;
        h->ad_nodes_capacity = capacity;
    }
    free(h->ad_pair_nodes[ptr].captures);
    h->ad_pair_nodes[ptr] = (VmAdPairNodes){generation, car_node, cdr_node, NULL, 0};
    return 1;
}

static int heap_ad_pair_field_node(const Heap* h, int32_t ptr,
                                   uint64_t generation, int cdr) {
    if (!h || ptr < 0 || ptr >= h->ad_nodes_capacity) return -1;
    if (h->ad_pair_nodes[ptr].generation != generation) return -1;
    return cdr ? h->ad_pair_nodes[ptr].cdr_node : h->ad_pair_nodes[ptr].car_node;
}

static int heap_ad_pair_field_set(Heap* h, int32_t ptr, uint64_t generation,
                                  int cdr, int node) {
    int car_node = heap_ad_pair_field_node(h, ptr, generation, 0);
    int cdr_node = heap_ad_pair_field_node(h, ptr, generation, 1);
    if (cdr) cdr_node = node;
    else car_node = node;
    return heap_ad_pair_nodes_set(h, ptr, generation, car_node, cdr_node);
}

/* Closure captures and vector elements keep their tape nodes outside HeapObject. The table
 * is indexed by stable heap slots; reuse and heap teardown release each array. */
static int heap_ad_indexed_node_set(Heap* h, int32_t ptr, uint64_t generation,
                                    int index, int count, int node) {
    if (!h || ptr < 0 || index < 0 || index >= count || count <= 0 ||
        (size_t)count > SIZE_MAX / sizeof(int)) return 0;
    if (ptr < h->ad_nodes_capacity && h->ad_pair_nodes[ptr].generation == generation &&
        h->ad_pair_nodes[ptr].captures && h->ad_pair_nodes[ptr].capture_count == count) {
        h->ad_pair_nodes[ptr].captures[index] = node;
        return 1;
    }
    if (node == -1) return 1;
    int* nodes = (int*)malloc((size_t)count * sizeof(int));
    if (!nodes) return 0;
    for (int i = 0; i < count; ++i) nodes[i] = -1;
    nodes[index] = node;
    // A real node forces lazy table allocation (an empty pair needs none).
    if (!heap_ad_pair_nodes_set(h, ptr, generation, node, -1)) { free(nodes); return 0; }
    h->ad_pair_nodes[ptr].car_node = -1;
    h->ad_pair_nodes[ptr].captures = nodes;
    h->ad_pair_nodes[ptr].capture_count = count;
    return 1;
}
static int heap_ad_indexed_node(const Heap* h, int32_t ptr, uint64_t generation, int index) {
    if (!h || ptr < 0 || ptr >= h->ad_nodes_capacity || index < 0) return -1;
    const VmAdPairNodes* row = &h->ad_pair_nodes[ptr];
    return row->generation == generation && row->captures && index < row->capture_count
        ? row->captures[index] : -1;
}

/*******************************************************************************
 * Call Frame
 ******************************************************************************/

typedef struct {
    int32_t return_pc;
    int32_t return_fp;
    int32_t func_pc;     /* for debugging */
    uint64_t generation; /* identity of this logical activation */
    uint8_t exception_handler_frame;
    int32_t handler_region_bracket_mark;
    uint8_t handler_region_active;
} CallFrame;

typedef struct {
    int pc;
    int sp;
    int fp;
    int frame_count;
    int n_winds;
    int n_parameter_bindings;
    Value promise_mark;
    uint64_t region_handle_mark;
    int region_bracket_mark;
    Value* saved_values;
    int saved_value_base;
    int saved_value_count;
    uint64_t owner_generation;
    uint8_t tail_retained;
    /* with-exception-handler: the handler procedure sits on the operand
     * stack at stack[sp - 1], below this frame's sp. raise-continuable calls
     * it in place instead of transferring control here. A guard has none. */
    uint8_t has_proc;
    /* Set while that procedure runs for a raise-continuable (R7RS 6.11: a
     * handler runs with the outer handlers installed). A raise inside it
     * passes over this frame and, leaving its extent, retires it. */
    uint8_t running;
} VmExceptionHandler;

#define VM_INITIAL_HANDLER_CAP 16

/* One active dynamic-wind extent (or parameterize binding, whose `after`
 * names the parameter object). The stack grows with nesting depth; the
 * ceiling only bounds memory, and reaching it raises a catchable error. */
typedef struct { Value before; Value after; } VmWindEntry;
#define VM_INITIAL_WIND_CAP 32
#define VM_MAX_WIND_DEPTH (1 << 22)

/*******************************************************************************
 * VM State
 ******************************************************************************/

/* One native escape destination per active interpreter invocation. A nested
 * callback's local handler must resume that callback, not unwind the caller's
 * native operation. Frame generations distinguish re-entered continuations
 * from a different activation at the same stack depth. */
typedef struct VmNativeEscape {
    jmp_buf destination;
    struct VmNativeEscape* previous;
    int frame_floor;
    uint64_t frame_generation;
    int native_depth;
    int ad_live_passes;   /* forward passes live at the escape point (ADR-0027) */
    void* active_tape;    /* reverse tape owned by the surviving interpreter */
} VmNativeEscape;

struct VmCoroutine;
struct VmCoroutineRuntime;
#if defined(ESHKOL_VM_WASM)
/* Guest-only, bounded pipe/event-loop state.  Descriptors are opaque indices
 * and never escape the VM into the browser host. */
#define VM_GUEST_FD_MAX 64
#define VM_GUEST_PIPE_MAX 32
#define VM_GUEST_LOOP_MAX 16
typedef struct {
    int open;
    int pipe;
    int peer;
    int writable;
    size_t len;
    unsigned char data[4096];
} VmGuestFd;
typedef struct {
    int open;
    uint32_t generation;
    int max_fds;
    int fds[VM_GUEST_FD_MAX];
    int events[VM_GUEST_FD_MAX];
    int n_fds;
} VmGuestLoop;
#endif
typedef struct VM {
    struct VmCoroutineRuntime* coroutines;
    void* eval_chunk;
    int effect_context_slot_plus1; /* 1-based stack slot of __eshkol-effect-context (0 = unset) */
    const VmHostOps *host_ops;
    VmHostPolicy host_policy;
    VmGuestFilesystem guest_filesystem;
    VmHostPrng host_prng;
    int host_prng_initialized;

    /* Program */
    Instr* code;
    int code_len;
    /* Growable constant pool. It used to be a fixed `Value[MAX_CONSTS]` while
     * the copy-in loops clamped at MAX_CONSTS and still set n_constants to the
     * chunk's full count — so a program with more constants than the pool (a
     * multi-thousand-member literal is the easy way to get there) executed
     * OP_CONST against uninitialized slots. Capacity now grows with the
     * program, up to ESHKOL_VM_MAX_CONSTS_CEILING. */
    Value* constants;
    int n_constants;
    int const_cap;

    /* Execution state */
    int32_t pc;
    Value stack[STACK_SIZE];
    int32_t sp;           /* stack pointer (next free slot) */

    /* Call frames */
    CallFrame* frames;
    int frame_cap;
    int32_t fp;           /* frame pointer (base of current frame's locals) */
    int frame_count;
    uint64_t next_frame_generation;

    /* Heap */
    Heap heap;

    /* Output */
    Value outputs[256];
    int n_outputs;

    /* Exception handling */
    /* Exception handlers are growable because a VM self-tail loop inside a
     * guard retains one live handler per collapsed activation. The array is
     * VM-owned heap storage, while the operand stack and call-frame depth stay
     * constant under OP_TAIL_CALL. */
    VmExceptionHandler* handler_stack;
    int n_handlers;
    int handler_cap;
    int handler_call_pending;
    int handler_region_bracket_mark;
    Value current_exception;
    VmSymbolCacheEntry symbol_cache[64];

    /* Dynamic-wind stack */
    VmWindEntry* wind_stack;
    int n_winds;
    int wind_cap;

    /* STORE/CONTROL boundary: stack slots [0, global_top) hold top-level
     * bindings (the store), everything at or above is operand/frame state
     * (the control stack). Raised monotonically by OP_GLOBAL_MARK. A
     * continuation captures and restores only the control side. */
    int global_top;

    /* Top-level code addresses its own operand and `let` slots relative to
     * the store boundary it was compiled against. control_shift is the
     * distance from that boundary to global_top: 0 while a program runs
     * forward, and the number of binding slots established since when a
     * continuation re-enters an earlier top-level form. In the root frame a
     * local operand below (global_top - control_shift) names a binding slot
     * and is used as written; any other is a control slot and lies
     * control_shift higher (vm_root_local_index). OP_GLOBAL_MARK lowers the
     * shift as the re-entered code re-executes its definitions. */
    int control_shift;
    /* Set by the first OP_GLOBAL_MARK. A continuation captured earlier still
     * holds binding slots in its image and is restored in place. */
    int store_committed;

    /* Runaway-instruction budget. This lives on the VM, not in a vm_run()
     * local, so it accumulates across nested vm_run() calls (native->closure
     * callbacks) and across the native-escape longjmp a continuation invoke
     * performs. As a vm_run() local it was reset to zero on every
     * continuation invocation, so an infinite continuation loop never tripped
     * the guard and hung silently instead of failing loudly. */
    uint64_t insns_executed;

    /* Dynamic parameter bindings parallel dynamic-wind for VM exception
     * unwinding.  Each entry names a VmParameter whose stack received an
     * actual native 702 push; normal 703 and exceptional exits pop LIFO. */
    Value* parameter_bindings;
    int n_parameter_bindings;
    int parameter_binding_cap;

    /* The standard port parameter objects current-input-port (0),
     * current-output-port (1) and current-error-port (2), made on first use
     * by vm_std_port_parameter(). Every read or write that names no port
     * goes to the port the matching parameter currently holds. */
    Value std_port_params[3];

    /* `with-region` brackets currently open, innermost last. Each entry is the
     * heap region depth the matching push established, or -1 for a bracket
     * whose push was refused (region-stack overflow) and which must therefore
     * pop nothing. Tracked separately from heap.regions.depth so a bracket can
     * never close a region it did not open. */
    int region_bracket_marks[VM_ARENA_MAX_REGIONS];
    int n_region_brackets;

    /* Status */
    int halted;
    int error;
    int native_policy;
#if defined(ESHKOL_VM_WASM)
    VmGuestFd guest_fds[VM_GUEST_FD_MAX];
    VmGuestLoop guest_loops[VM_GUEST_LOOP_MAX];
#endif

    /* Promise evaluation is an intrusive chain stored in each evaluating
     * promise's cached slot.  Nonlocal control rolls this chain back to the
     * mark captured by its handler/continuation, keeping failed promises
     * retryable without allocating an auxiliary stack. */
    Value promise_eval_head;

    /* Scheme closures invoked by a C native recursively enter vm_run().
     * A handled raise or continuation transfer must escape every intervening
     * C helper frame and resume the owning interpreter loop at the restored
     * VM state, rather than letting the nested loop consume the handler. */
    int native_call_depth;
    VmNativeEscape* native_escape_context;

    /* Set on the isolated VM a pool worker runs a callback in (vm_parallel.c).
     * Such a VM has no handlers of its own: an unhandled raise there is not the
     * program's failure but a task failure the caller settles by re-running the
     * callback on its own interpreter, which reports it if it is truly
     * unhandled. The worker therefore stays silent about it. */
    int isolated_worker;

    uint32_t language_coverage_call_hash;
    int32_t language_coverage_call_pc;
    int32_t language_coverage_load_pc; /* only the immediately executed load */

    /* Reverse-mode AD tracing context.
     * When active_tape != NULL, arithmetic operations (+,-,*,/,sin,cos,...)
     * record on the tape. Each stack value that flows through tape-aware ops
     * gets tracked via ad_node_map: maps stack slot → tape node index.
     * This enables transparent reverse-mode gradient computation. */
    void* active_tape;                /* AdTape* or NULL */
    int   ad_node_map[STACK_SIZE];    /* stack slot → tape node index (-1 = not tracked) */

    /* Backend-local AD instrumentation.  These mirror the public native
     * `(ad-*-counters)` contract, but count the VM's own exact/finite-
     * difference work instead of reporting the LLVM runtime's globals. */
    /* ADR-0027 section 3: forward differentiation passes currently live
     * (derivative, derivative-n, taylor and every operator built on them).
     * A pass that opens while one is live runs as a level carrier. */
    int ad_live_passes;
    uint64_t ad_primal_calls;
    uint64_t ad_reverse_passes;
    uint64_t ad_tape_allocations;
    uint64_t ad_tape_nodes;
    uint64_t ad_tape_generation;
    uint64_t ad_scalar_ad_nodes;
    uint64_t ad_tensor_ad_nodes;
    uint64_t ad_finite_difference_evals;

    /* Per-VM last-error text for ADR-0018 core.curvature typed externs. */
    const char* curvature_last_error;


    /* VM-lifetime process handles.  A PTY process is exposed to Scheme as
     * (pid . master-fd), while these slots let native wait/kill/read accept
     * either that handle or the pid directly. */
    struct { int64_t pid; int fd; } pty_handles[64];
    int n_pty_handles;

    /* VM-lifetime file watchers.  The standalone VM uses stat-based polling
     * for deterministic, dependency-free watcher handles. */
    struct {
        int active;
        int recursive;
        int exists;
        int64_t mtime_ns;
        int64_t size;
        char path[1024];
    } fs_watchers[32];

    struct {
        int active;
        int64_t handle;
    } sleep_inhibitors[16];
    int64_t next_sleep_inhibitor;

    struct {
        int active;
        void* regex;
    } regex_handles[32];

    struct {
        int active;
        int fd;
        int len;
        char buffer[4096];
    } line_readers[32];

    struct {
        int active;
        int max_size;
        int size;
        int64_t tick;
        struct {
            int active;
            int64_t tick;
            Value key;
            Value value;
        } entries[64];
    } lru_caches[16];

    struct {
        int active;
        struct {
            int active;
            int once;
            Value event;
            Value handler;
        } listeners[64];
    } event_emitters[16];

    struct {
        int active;
        int capacity;
        int head;
        int tail;
        int count;
        int closed;
        Value buffer[64];
    } channels[16];

    struct {
        int active;
        int locked;
        int recursion;
    } mutexes[16];

    struct {
        int active;
        int signals;
    } condvars[16];

    struct {
        int allocated;
        int active;
        int repeating;
        int fired_count;
        int64_t next_due_ms;
        int64_t interval_ms;
        Value callback;
    } timers[32];
    int polling_timers;

    Value exit_handlers[32];
    int n_exit_handlers;
    int exit_handlers_drained;

    struct {
        int active;
        void* handle;
    } dynamic_libraries[32];

    struct {
        int active;
        int parent;
        int child_count;
    } yoga_nodes[512];

    struct {
        int active;
        int listen_fd;
        int client_fd;
        int port;
    } http_servers[8];

    struct {
        int active;
        int fd;
        int closed;
        /* An open fragment sequence: the data opcode it began with and the
         * bytes gathered so far. A fragment is never surfaced as a whole
         * frame; the message is delivered on FIN (RFC 6455 section 5.4). */
        int fragment_opcode;
        char* fragment_data;
        size_t fragment_length;
    } websocket_clients[16];

    char http_proxy_url[512];
    char http_tls_cert[512];
    char http_tls_key[512];
    char http_tls_ca[512];

    struct {
        int active;
    } ts_parsers[32];

    struct {
        int active;
    } ts_trees[64];

    struct {
        int active;
        int tree;
        uint32_t start;
        uint32_t end;
        int root;
        char type[128];
    } ts_nodes[4096];

    struct {
        int active;
    } ts_queries[32];
    /* Open upvalues (SW-190). Every (closure, upvalue) that native 151 pointed
     * at a top-level stack slot, so the scope that retires the slot (OP_POPN,
     * OP_TAIL_CALL_POPN) can CLOSE the capture -- copy the slot's last value
     * into the closure -- instead of leaving it pointing at a slot the next
     * top-level define reuses. */
    struct VmOpenUpvalue { int32_t obj; int32_t uv; int32_t slot; }* open_uvs;
    int n_open_uvs;
    int cap_open_uvs;
    struct { int64_t token; int depth; } region_handle_marks[VM_ARENA_MAX_REGIONS];
    int n_region_handle_marks;
    VmLowLevelMem llmem;
} VM;

/* Stack index of root-frame local @p operand. Binding slots are absolute;
 * a control slot of a re-entered top-level form lies control_shift above the
 * index its bytecode names. Procedure frames (fp > 0) address their slots
 * relative to fp and are never shifted. */
static inline int vm_root_local_index(const VM* vm, int operand) {
    if (vm->control_shift != 0 && vm->fp == 0 &&
        operand >= vm->global_top - vm->control_shift)
        return operand + vm->control_shift;
    return operand;
}

/* The open-upvalue table is kept in ascending slot order, so retiring the
 * top of the stack (a scope's POPN, a frame's return or tail call, an
 * exception unwind) closes exactly the entries at the end of the table and
 * costs nothing when no entry reaches the retired slots. */
static void vm_open_upvalue_remove_at(VM* vm, int i) {
    memmove(&vm->open_uvs[i], &vm->open_uvs[i + 1],
            (size_t)(vm->n_open_uvs - i - 1) * sizeof(vm->open_uvs[0]));
    vm->n_open_uvs--;
}

/* Drop entries whose closure no longer reads the recorded slot: it was
 * closed, or the heap object is no longer that closure. Keeps the table
 * bounded by the number of LIVE captures (a procedure called a million times,
 * each making a closure over the same enclosing variable, leaves a million
 * dead entries otherwise). Order is preserved, so the table stays ascending
 * in slot and closing from the end stays correct. */
static void vm_compact_open_upvalues(VM* vm) {
    int out = 0;
    for (int i = 0; i < vm->n_open_uvs; i++) {
        struct VmOpenUpvalue e = vm->open_uvs[i];
        HeapObject* cl = (e.obj >= 0 && e.obj < vm->heap.next_free)
            ? vm->heap.objects[e.obj] : NULL;
        int live = cl && cl->type == HEAP_CLOSURE && cl->closure.open_slots &&
                   e.uv >= 0 && e.uv < cl->closure.n_upvalues &&
                   cl->closure.open_slots[e.uv] == e.slot;
        if (live) vm->open_uvs[out++] = e;
    }
    vm->n_open_uvs = out;
}

static void vm_open_upvalue_insert(VM* vm, int32_t obj, int32_t uv, int32_t slot) {
    if (vm->n_open_uvs == vm->cap_open_uvs) {
        vm_compact_open_upvalues(vm);
    }
    if (vm->n_open_uvs == vm->cap_open_uvs) {
        int cap = vm->cap_open_uvs ? vm->cap_open_uvs * 2 : 64;
        struct VmOpenUpvalue* grown = (struct VmOpenUpvalue*)realloc(
            vm->open_uvs, (size_t)cap * sizeof(struct VmOpenUpvalue));
        if (!grown) return;  /* the capture stays open; the old behaviour */
        vm->open_uvs = grown;
        vm->cap_open_uvs = cap;
    }
    int at = vm->n_open_uvs;
    while (at > 0 && vm->open_uvs[at - 1].slot > slot) at--;
    memmove(&vm->open_uvs[at + 1], &vm->open_uvs[at],
            (size_t)(vm->n_open_uvs - at) * sizeof(vm->open_uvs[0]));
    vm->open_uvs[at] = (struct VmOpenUpvalue){obj, uv, slot};
    vm->n_open_uvs++;
}

/* Record that upvalue @p uv of closure object @p obj reads stack slot @p slot. */
static void vm_register_open_upvalue(VM* vm, int32_t obj, int32_t uv, int32_t slot) {
    for (int i = 0; i < vm->n_open_uvs; i++) {
        if (vm->open_uvs[i].obj == obj && vm->open_uvs[i].uv == uv) {
            if (vm->open_uvs[i].slot == slot) return;
            vm_open_upvalue_remove_at(vm, i);
            break;
        }
    }
    vm_open_upvalue_insert(vm, obj, uv, slot);
}

/* Record a capture that a freshly created closure took over from its parent's
 * open upvalue (native 252). The closure is new, so no entry for it can be
 * current. EVERY depth is recorded, a top-level scope's slots included:
 * closing is per (closure, upvalue), so the parent's own entry does not cover
 * the child's, and a child that kept reading a retired top-level `let` slot
 * read whatever the next scope put there. The table stays bounded because a
 * full table is compacted of dead entries before it grows. */
static void vm_register_relayed_open_upvalue(VM* vm, int32_t obj, int32_t uv, int32_t slot) {
    if (slot < 0 || slot >= STACK_SIZE) return;
    vm_open_upvalue_insert(vm, obj, uv, slot);
}

/* Close every open upvalue whose slot is at or above @p first_dead_slot: the
 * slot is about to be retired, so the closure keeps its last value. */
static void vm_close_open_upvalues_from(VM* vm, int first_dead_slot) {
    while (vm->n_open_uvs > 0 && vm->open_uvs[vm->n_open_uvs - 1].slot >= first_dead_slot) {
        struct VmOpenUpvalue e = vm->open_uvs[--vm->n_open_uvs];
        HeapObject* cl = (e.obj >= 0 && e.obj < vm->heap.next_free) ? vm->heap.objects[e.obj] : NULL;
        if (cl && cl->type == HEAP_CLOSURE && e.uv >= 0 && e.uv < cl->closure.n_upvalues &&
            cl->closure.open_slots && cl->closure.open_slots[e.uv] == e.slot) {
            if (e.slot >= 0 && e.slot < vm->sp) {
                cl->closure.upvalues[e.uv] = vm->stack[e.slot];
                heap_write_barrier(&vm->heap, e.obj, vm->stack[e.slot]);
                if (vm->active_tape && !heap_ad_indexed_node_set(&vm->heap, e.obj,
                        vm->ad_tape_generation, e.uv, cl->closure.n_upvalues,
                        vm->ad_node_map[e.slot])) {
                    fprintf(stderr, "ERROR: reverse-gradient capture metadata allocation failed\n");
                    vm->error = 1;
                }
            }
            cl->closure.open_slots[e.uv] = -1;
        }
    }
}

/* The values in stack slots [from, from + count) are moving to
 * [to, to + count), and the slots above them, up to the stack top, slide down
 * to start at @p from. Every open capture follows its value, and the table
 * stays in ascending slot order. Called before the values move. If the
 * bookkeeping cannot be allocated the affected captures are closed instead,
 * each keeping the value it reads now. */
static void vm_retarget_open_upvalues(VM* vm, int from, int count, int to) {
    int first = vm->n_open_uvs;
    while (first > 0 && vm->open_uvs[first - 1].slot >= from) first--;
    int n = vm->n_open_uvs - first;
    if (n <= 0) return;
    struct VmOpenUpvalue* moved =
        (struct VmOpenUpvalue*)malloc((size_t)n * sizeof(struct VmOpenUpvalue));
    if (!moved) {
        vm_close_open_upvalues_from(vm, from);
        return;
    }
    memcpy(moved, &vm->open_uvs[first], (size_t)n * sizeof(struct VmOpenUpvalue));
    vm->n_open_uvs = first;
    for (int i = 0; i < n; i++) {
        struct VmOpenUpvalue e = moved[i];
        HeapObject* cl = (e.obj >= 0 && e.obj < vm->heap.next_free)
            ? vm->heap.objects[e.obj] : NULL;
        if (!cl || cl->type != HEAP_CLOSURE || !cl->closure.open_slots ||
            e.uv < 0 || e.uv >= cl->closure.n_upvalues ||
            cl->closure.open_slots[e.uv] != e.slot)
            continue;   /* no longer reads this slot */
        int32_t slot = e.slot < from + count ? to + (e.slot - from)
                                             : e.slot - count;
        cl->closure.open_slots[e.uv] = slot;
        vm_open_upvalue_insert(vm, e.obj, e.uv, slot);
    }
    free(moved);
}

/* A call frame whose slots start at @p first_dead_slot is going away (return,
 * tail call, exception unwind): every capture still reading one of its slots
 * keeps the slot's last value. */
static inline void vm_close_frame_upvalues(VM* vm, int first_dead_slot) {
    if (vm->n_open_uvs > 0 && vm->open_uvs[vm->n_open_uvs - 1].slot >= first_dead_slot)
        vm_close_open_upvalues_from(vm, first_dead_slot);
}

/* Validate fixed-arity closure calls at the common dispatch boundary. Native
 * builtin closures are ordinary VM closures, so checking only user lambdas
 * would leave the exact bug this contract covers: `(car)` and `(car 1 2)`
 * would still enter a one-argument builtin body and silently discard stack
 * values. Unknown and variadic closures deliberately remain unchecked. */

/* Command-line arguments (set in main, read by native 602) */
static int g_vm_argc = 0;
static char** g_vm_argv = NULL;
/** @brief Stash the process's argc/argv for later retrieval by native call
 *         602 (`command-line`). */
static void vm_set_command_line(int argc, char** argv) { g_vm_argc = argc; g_vm_argv = argv; }

static uint64_t vm_new_frame_generation(VM* vm) {
    if (!vm) return 0;
    vm->next_frame_generation++;
    if (vm->next_frame_generation == 0) vm->next_frame_generation++;
    return vm->next_frame_generation;
}

static uint64_t vm_current_frame_generation(const VM* vm) {
    if (!vm || vm->frame_count <= 0) return 0;
    return vm->frames[vm->frame_count - 1].generation;
}

static int vm_ensure_handler_capacity(VM* vm, int need) {
    if (!vm || need < 0) return 0;
    if (need <= vm->handler_cap) return 1;
    int cap = vm->handler_cap > 0 ? vm->handler_cap : VM_INITIAL_HANDLER_CAP;
    while (cap < need) {
        if (cap > INT_MAX / 2) { cap = need; break; }
        cap *= 2;
    }
    VmExceptionHandler* grown = (VmExceptionHandler*)realloc(
        vm->handler_stack, (size_t)cap * sizeof(*grown));
    if (!grown) {
        fprintf(stderr, "ERROR: exception handler stack growth to %d entries failed\n", cap);
        return 0;
    }
    vm->handler_stack = grown;
    vm->handler_cap = cap;
    return 1;
}

/* Grow a dynamic-extent array (wind entries, parameter bindings) to hold
 * @p need elements. Returns 0 past VM_MAX_WIND_DEPTH or when memory runs out;
 * the caller raises a catchable error in that case. */
static int vm_grow_extent_array(void** items, int* cap, int need, size_t elem,
                                int initial) {
    if (need < 0 || need > VM_MAX_WIND_DEPTH) return 0;
    if (need <= *cap) return 1;
    int grown_cap = *cap > 0 ? *cap : initial;
    while (grown_cap < need) grown_cap *= 2;
    if (grown_cap > VM_MAX_WIND_DEPTH) grown_cap = VM_MAX_WIND_DEPTH;
    void* grown = realloc(*items, (size_t)grown_cap * elem);
    if (!grown) return 0;
    *items = grown;
    *cap = grown_cap;
    return 1;
}

static int vm_ensure_wind_capacity(VM* vm, int need) {
    return vm && vm_grow_extent_array((void**)&vm->wind_stack, &vm->wind_cap, need,
                                      sizeof(*vm->wind_stack), VM_INITIAL_WIND_CAP);
}

static int vm_ensure_parameter_binding_capacity(VM* vm, int need) {
    return vm && vm_grow_extent_array((void**)&vm->parameter_bindings,
                                      &vm->parameter_binding_cap, need,
                                      sizeof(*vm->parameter_bindings),
                                      VM_INITIAL_WIND_CAP);
}

static void vm_release_handler(VmExceptionHandler* handler) {
    if (!handler) return;
    free(handler->saved_values);
    handler->saved_values = NULL;
    handler->saved_value_count = 0;
}

static void vm_pop_handler(VM* vm) {
    if (!vm || vm->n_handlers <= 0) return;
    vm_release_handler(&vm->handler_stack[vm->n_handlers - 1]);
    vm->n_handlers--;
}

/* A tail call replaces the current logical activation. Only handlers owned by
 * that activation may survive the transfer, and only an explicit tail
 * transfer may make them eligible for return cleanup. The owner generation is
 * deliberately distinct from frame_count: an enclosing handler can have the
 * same depth after a tail call has collapsed a frame. */
static void vm_mark_tail_retained_handlers(VM* vm) {
    uint64_t generation = vm_current_frame_generation(vm);
    for (int i = 0; i < vm->n_handlers; i++) {
        if (vm->handler_stack[i].owner_generation == generation) {
            vm->handler_stack[i].tail_retained = 1;
        }
    }
}

static void vm_pop_tail_retained_handlers(VM* vm) {
    if (!vm) return;
    uint64_t generation = vm_current_frame_generation(vm);
    while (vm->n_handlers > 0) {
        VmExceptionHandler* handler = &vm->handler_stack[vm->n_handlers - 1];
        if (handler->owner_generation != generation || !handler->tail_retained) break;
        vm_pop_handler(vm);
    }
}

/* A compiler-generated guard handler closure is live only for the duration of
 * one handler invocation. Put that closure and any temporary values it creates
 * in a VM region so a tail transfer can promote its arguments and reclaim the
 * rest before replacing the handler frame. The ordinary global VM arena is
 * intentionally monotonic outside explicit regions; this boundary is the
 * implicit region for the handler's dynamic extent. */
static int vm_open_handler_region(VM* vm) {
    if (!vm) return -1;
    if (vm->n_region_brackets >= VM_ARENA_MAX_REGIONS) return -1;
    int mark = vm->n_region_brackets;
    if (!heap_region_push(&vm->heap, "guard-handler", 4096)) return -1;
    vm->region_bracket_marks[vm->n_region_brackets] = vm->heap.regions.depth;
    vm->n_region_brackets++;
    vm->heap.handler_regions_opened++;
    vm->handler_region_bracket_mark = mark;
    return mark;
}

static void vm_close_handler_region(VM* vm, CallFrame* frame) {
    if (!vm || !frame || !frame->handler_region_active) return;
    vm_region_bracket_unwind_to(vm, frame->handler_region_bracket_mark);
    frame->handler_region_active = 0;
    frame->handler_region_bracket_mark = -1;
    vm->heap.handler_regions_closed++;
}

/* A guard raise restores the caller frame before entering the handler
 * closure. A tail call from that closure must replace the caller's logical
 * activation, not reuse the handler closure's frame: otherwise the next
 * guard records the extra handler frame in its saved frame_count, and every
 * handler-tail iteration adds one more frame. */
static int vm_tail_call_from_exception_handler(VM* vm, int argc, Value* func) {
    if (!vm || vm->frame_count <= 0) return 0;
    CallFrame* handler_frame = &vm->frames[vm->frame_count - 1];
    if (!handler_frame->exception_handler_frame) return 0;
    int target_fp = handler_frame->return_fp;
    int target_frame_count = vm->frame_count - 1;
    if (target_fp < 0 || target_fp + argc > STACK_SIZE) return 0;
    /* The replaced frames' slots are retired before the arguments move. */
    vm_close_frame_upvalues(vm, target_fp);
    if (handler_frame->handler_region_active) {
        /* Compact the callee and its arguments into the replacement frame
         * before evacuation. This removes the compiler-generated handler
         * closure from the root range while keeping every tail argument live. */
        for (int i = 0; i < argc; i++)
            vm->stack[target_fp + i] = vm->stack[vm->sp - argc + i];
        if (vm->active_tape)
            memmove(&vm->ad_node_map[target_fp], &vm->ad_node_map[vm->sp - argc],
                    (size_t)argc * sizeof(int));
        if (target_fp > 0 && func) vm->stack[target_fp - 1] = *func;
        vm->sp = target_fp + argc;
        vm->fp = target_fp;
        vm_close_handler_region(vm, handler_frame);
        /* Region evacuation keeps indices stable, but reload from the compacted
         * root range so the callee value follows the same root protocol. */
        if (func && target_fp > 0) *func = vm->stack[target_fp - 1];
    }
    for (int i = 0; i < argc; i++)
        vm->stack[target_fp + i] = vm->stack[vm->sp - argc + i];
    if (vm->active_tape)
        memmove(&vm->ad_node_map[target_fp], &vm->ad_node_map[vm->sp - argc],
                (size_t)argc * sizeof(int));
    vm->sp = target_fp + argc;
    vm->fp = target_fp;
    vm->frame_count = target_frame_count;
    if (target_fp > 0 && func) vm->stack[target_fp - 1] = *func;
    return 1;
}

static void vm_clear_handlers(VM* vm) {
    if (!vm) return;
    while (vm->n_handlers > 0) vm_pop_handler(vm);
}

static int vm_capture_handler_values(VM* vm, VmExceptionHandler* handler) {
    if (!vm || !handler) return 0;
    // A top-level VM frame has no lexical locals to snapshot. Its fp is zero
    // even though the operand stack already contains the top-level store, so
    // using fp here would roll back global set! mutations when a nested native
    // call raises. The current sp is the control-stack boundary at a top-level
    // handler push; nested frames still snapshot their locals from fp.
    int base = vm->frame_count > 0 ? vm->fp : vm->sp;
    if (base < 0) base = 0;
    if (base > vm->sp) base = vm->sp;
    int count = vm->sp - base;
    if (count < 0) count = 0;
    handler->saved_value_base = base;
    handler->saved_values = NULL;
    handler->saved_value_count = count;
    if (count == 0) return 1;
    handler->saved_values = (Value*)malloc((size_t)count * sizeof(Value));
    if (!handler->saved_values) {
        handler->saved_value_count = 0;
        return 0;
    }
    memcpy(handler->saved_values, vm->stack + vm->fp,
           (size_t)count * sizeof(Value));
    return 1;
}

/** @brief Zero-initialize a VM instance: clears all state, initializes the
 *         heap, sets the default native policy, and marks the AD tape
 *         inactive with an empty node map. */
/** @brief Ensure the constant pool can hold at least @p need entries, growing
 *         it geometrically. Returns 0 (and reports the ceiling by name) when
 *         @p need exceeds ESHKOL_VM_MAX_CONSTS_CEILING or on allocation
 *         failure. */
static int vm_ensure_const_cap(VM* vm, int need) {
    if (!vm || need < 0) return 0;
    if (need <= vm->const_cap) return 1;
    if (need > ESHKOL_VM_MAX_CONSTS_CEILING) {
        fprintf(stderr, "ERROR: constant pool limit reached "
                        "(need %d, ESHKOL_VM_MAX_CONSTS_CEILING=%d)\n",
                need, (int)ESHKOL_VM_MAX_CONSTS_CEILING);
        return 0;
    }
    int cap = vm->const_cap > 0 ? vm->const_cap : MAX_CONSTS;
    while (cap < need) {
        if (cap > ESHKOL_VM_MAX_CONSTS_CEILING / 2) { cap = ESHKOL_VM_MAX_CONSTS_CEILING; break; }
        cap *= 2;
    }
    Value* grown = (Value*)realloc(vm->constants, (size_t)cap * sizeof(Value));
    if (!grown) {
        fprintf(stderr, "ERROR: constant pool growth to %d entries failed\n", cap);
        return 0;
    }
    memset(grown + vm->const_cap, 0, (size_t)(cap - vm->const_cap) * sizeof(Value));
    vm->constants = grown;
    vm->const_cap = cap;
    return 1;
}

static void vm_init(VM* vm) {
    memset(vm, 0, sizeof(VM));
#if defined(ESHKOL_VM_WASM) || defined(__EMSCRIPTEN__)
    vm->host_ops = &vm_host_ops_wasm;
#else
    vm->host_ops = &vm_host_ops_hosted;
#endif
    vm->host_policy = *vm->host_ops->policy;
    (void)vm_guest_filesystem_init(&vm->host_policy, &vm->guest_filesystem);
    heap_init(&vm->heap);
    vm->handler_region_bracket_mark = -1;
    vm->constants = NULL;
    vm->const_cap = 0;
    (void)vm_ensure_const_cap(vm, MAX_CONSTS);
    vm->frame_cap = MAX_FRAMES;
    vm->frames = (CallFrame*)calloc((size_t)vm->frame_cap, sizeof(CallFrame));
    if (!vm->frames) vm->frame_cap = 0;
    vm->handler_cap = VM_INITIAL_HANDLER_CAP;
    vm->handler_stack = (VmExceptionHandler*)calloc(
        (size_t)vm->handler_cap, sizeof(*vm->handler_stack));
    if (!vm->handler_stack) vm->handler_cap = 0;
    vm->wind_stack = NULL;
    vm->wind_cap = 0;
    (void)vm_ensure_wind_capacity(vm, VM_INITIAL_WIND_CAP);
    vm->parameter_bindings = NULL;
    vm->parameter_binding_cap = 0;
    (void)vm_ensure_parameter_binding_capacity(vm, VM_INITIAL_WIND_CAP);
    vm->native_policy = ESHKOL_VM_NATIVE_POLICY_DESKTOP;
    vm->active_tape = NULL;
    memset(vm->ad_node_map, -1, sizeof(vm->ad_node_map));
}

/* All frame pushes and continuation restores use this single capacity gate.
 * Frame indices remain stable when the allocation moves. */
static int vm_ensure_frame_capacity(VM* vm, int need) {
    if (!vm || need < 0) return 0;
    if (need <= vm->frame_cap) return 1;
    if (need > ESHKOL_VM_MAX_FRAMES_CEILING) {
        fprintf(stderr, "FRAME OVERFLOW: frame ceiling %d reached\n",
                (int)ESHKOL_VM_MAX_FRAMES_CEILING);
        vm->error = 1;
        return 0;
    }
    int cap = vm->frame_cap > 0 ? vm->frame_cap : MAX_FRAMES;
    while (cap < need) {
        if (cap > ESHKOL_VM_MAX_FRAMES_CEILING / 2) {
            cap = ESHKOL_VM_MAX_FRAMES_CEILING;
            break;
        }
        cap *= 2;
    }
    CallFrame* grown = (CallFrame*)realloc(vm->frames,
                                           (size_t)cap * sizeof(CallFrame));
    if (!grown) {
        fprintf(stderr, "ERROR: call frame growth to %d entries failed\n", cap);
        vm->error = 1;
        return 0;
    }
    memset(grown + vm->frame_cap, 0,
           (size_t)(cap - vm->frame_cap) * sizeof(CallFrame));
    vm->frames = grown;
    vm->frame_cap = cap;
    return 1;
}

/** @brief Bounds-check a heap object index against the live-object range
 *         [0, next_free). */
static inline int is_valid_heap_ptr(VM* vm, int32_t ptr) {
    /* The NULL-slot test is load-bearing since the Stage-1 region evacuator:
     * a reclaimed index keeps its place in the table but its pointer is
     * cleared, so a stale reference reads as an INVALID heap pointer (which
     * every caller already handles) instead of dereferencing freed arena
     * memory. Without it a missed reference would be a silent aliasing bug
     * rather than a loud type error — the exact failure mode SW-14's ruling
     * called strictly worse than the leak it replaces. */
    return ptr >= 0 && ptr < vm->heap.next_free && vm->heap.objects[ptr] != NULL;
}

/** @brief VM-aware coercion of a Value to a double, extending as_number()
 *         to unwrap heap-boxed rationals (num/denom), bignums and duals
 *         (primal component) via the VM's heap.
 *
 * Every numeric tag must be covered here: a tag this function does not know
 * reads the Value's .as union as an int64 heap index and answers 0.0, which
 * is how a heap-boxed operand reaching a plain-double path turns into a
 * silent zero rather than an error. */
static double as_number_vm(VM* vm, Value v) {
    if (v.type == VAL_INT) return (double)v.as.i;
    if (v.type == VAL_FLOAT) return v.as.f;
    if (v.type == VAL_CHAR) return (double)v.as.i; /* codepoint */
    if (v.type == VAL_RATIONAL && vm && is_valid_heap_ptr(vm, v.as.ptr)) {
        VmRational* r = (VmRational*)vm->heap.objects[v.as.ptr]->opaque.ptr;
        /* SW-18: a bignum-backed rational has num/denom = 0/1, so reading the
         * int64 halves unconditionally answered 0.0 for every big rational. */
        if (r && r->is_big) return vm_rational_to_double(r);
        if (r && r->denom != 0) return (double)r->num / (double)r->denom;
    }
    if (v.type == VAL_BIGNUM && vm && is_valid_heap_ptr(vm, v.as.ptr)) {
        VmBignum* b = (VmBignum*)vm->heap.objects[v.as.ptr]->opaque.ptr;
        if (b) return bignum_to_double(b);
    }
    if (v.type == VAL_DUAL && vm && is_valid_heap_ptr(vm, v.as.ptr)) {
        VmDual* d = (VmDual*)vm->heap.objects[v.as.ptr]->opaque.ptr;
        if (d) return d->primal;
    }
    if (v.type == VAL_HYPER_DUAL && vm && is_valid_heap_ptr(vm, v.as.ptr)) {
        VmHyperDual* hd = (VmHyperDual*)vm->heap.objects[v.as.ptr]->opaque.ptr;
        if (hd) return hd->f;
    }
    return 0.0;
}

/** @brief The VM half of the container slot store boundary (ADR-0020).
 *
 * A tensor slot holds a real number. Every VM mutator that writes a Scheme
 * value into a tensor -- vector-set! on a tensor operand and both tensor-set!
 * forms -- obtains the slot's double here. A value with no real-number
 * representation is refused: the caller raises a catchable error instead of
 * storing the 0.0 that as_number_vm() answers for an unknown tag. Characters
 * are refused too; as_number_vm() reads one as its code point, which is an
 * index convenience, not a numeric value.
 *
 * @return 1 and the slot value in @p out, or 0 when the value is refused. */
static int vm_tensor_slot_value(VM* vm, Value v, double* out) {
    switch ((int)v.type) {
    case VAL_INT: case VAL_FLOAT: case VAL_RATIONAL: case VAL_BIGNUM:
    case VAL_DUAL: case VAL_HYPER_DUAL:
        *out = as_number_vm(vm, v);
        return 1;
    default:
        return 0;
    }
}

/** @brief Return non-zero iff @p t is a heap-backed ValType tag whose payload
 *         lives in Value.as.ptr (rejecting immediate tags such as VAL_INT,
 *         VAL_FLOAT, VAL_BOOL, VAL_NIL, VAL_VOID, VAL_CHAR, VAL_EOF). */
static inline int is_heap_value_tag(ValType t) {
    switch ((int)t) {
    case VAL_PAIR:
    case VAL_CLOSURE:
    case VAL_STRING:
    case VAL_VECTOR:
    case VAL_TENSOR:
    case VAL_KB:
    case VAL_COMPLEX:
    case VAL_RATIONAL:
    case VAL_BIGNUM:
    case VAL_DUAL:
    case VAL_FACTOR_GRAPH:
    case VAL_CONTINUATION:
    case VAL_WORKSPACE:
    case VAL_SUBST:
    case VAL_HASH:
    case VAL_BYTEVECTOR:
    case VAL_PARAMETER_OBJ:
    case VAL_AD_TAPE:
    case VAL_ERROR_OBJ:
    case VAL_MANIFOLD:
    case VAL_PORT:
    case VAL_HYPER_DUAL:
    case VAL_RIEMANNIAN_ADAM_STATE:
    case VAL_FUTURE:
    case VAL_MULTI_VALUE:
    case VAL_SYMBOL:
    case VAL_I128:
    case VAL_PRNG:
    case 35: /* VAL_DNC */
    case 36: /* VAL_SDNC */
    case 37: /* VAL_COROUTINE */
    case VAL_ENV:
        return 1;
    default:
        return 0;
    }
}

/** @brief Validate that @p v carries a heap-backed tag, its heap pointer is
 *         in range, AND its object header matches @p type. */
static inline int is_heap_type(VM* vm, Value v, HeapType type) {
    return is_heap_value_tag(v.type) &&
           is_valid_heap_ptr(vm, v.as.ptr) &&
           vm->heap.objects[v.as.ptr]->type == type;
}

/** @brief Push @p v onto the VM's value stack, setting vm->error on
 *         overflow.
 *
 * The operand stack is this VM profile's one fixed capacity, so the report
 * names it and says how it is set: a datum nested deeper than the stack is
 * wide is answered here, in words, rather than by the process ending.  Reading
 * such a datum has no depth limit of its own
 * (inc/eshkol/core/reader_limits.h); it is building the value on the operand
 * stack that this ceiling governs. */
static void vm_push(VM* vm, Value v) {
    if (vm->sp >= STACK_SIZE) {
        fprintf(stderr,
                "ERROR: the operand stack is full at its %d slots "
                "(ESHKOL_VM_STACK_SIZE): the expression or datum being built "
                "needs more nesting than this VM profile carries\n",
                (int)STACK_SIZE);
        vm->error = 1;
        return;
    }
    vm->stack[vm->sp++] = v;
}

/** @brief Pop and return the top of the VM's value stack, setting
 *         vm->error and returning NIL on underflow. */
static Value vm_pop(VM* vm) {
    if (vm->sp <= 0) { fprintf(stderr, "STACK UNDERFLOW\n"); vm->error = 1; return NIL_VAL; }
    return vm->stack[--vm->sp];
}

/** @brief Read the value @p offset slots below the top of the VM's value
 *         stack without popping (offset 0 = TOS). */
static Value vm_peek(VM* vm, int offset) {
    int idx = vm->sp - 1 - offset;
    if (idx < 0 || idx >= vm->sp) { fprintf(stderr, "PEEK OUT OF BOUNDS\n"); return NIL_VAL; }
    return vm->stack[idx];
}

/** @brief Append @p v to the VM's constant pool, growing it as needed.
 * @return The new constant's index, or -1 if the pool cannot grow.
 */
static int add_constant(VM* vm, Value v) {
    if (!vm_ensure_const_cap(vm, vm->n_constants + 1)) return -1;
    vm->constants[vm->n_constants] = v;
    return vm->n_constants++;
}

/*******************************************************************************
 * Print value
 ******************************************************************************/

/* Forward declarations for print_value */
typedef struct { Value* items; int len; int cap; } VmVector;

static void print_value_mode(VM* vm, Value v, int write_syntax);

/* A procedure prints as #<procedure>, as native prints a procedure that
 * carries no source datum. Display and write agree. */
static void vm_print_closure(VM* vm, Value v, VmPort* port, int write_syntax) {
    (void)vm; (void)v; (void)write_syntax;
    static const char text[] = "#<procedure>";
    if (port) vm_port_write_cstr(port, text);
    else printf("%s", text);
}
static void print_value(VM* vm, Value v);

/**
 * @brief ESH-0226: print an N-dimensional tensor as nested vector literal
 *        syntax (#(...) for 1D, #((...) (...)) for 2D, etc.), matching the
 *        native/LLVM runtime's display_tensor()/display_tensor_recursive()
 *        (lib/core/runtime_display_hosted.cpp) so `(display
 *        (tensor-matmul ...))` renders identically on both the bytecode VM
 *        and the native compiler.
 */
static void vm_write_tensor_level(VmPort* port, const VmTensor* t, int dim, int64_t offset) {
    vm_port_write_cstr(port, "(");
    if (dim + 1 == t->n_dims) {
        for (int64_t i = 0; i < t->shape[dim]; ++i) {
            char number[48];
            if (i) vm_port_write_cstr(port, " ");
            eshkol_dtoa_shortest(number, sizeof(number), t->data[offset + i]);
            vm_port_write_cstr(port, number);
        }
    } else {
        int64_t stride = 1;
        for (int k = dim + 1; k < t->n_dims; ++k) stride *= t->shape[k];
        for (int64_t i = 0; i < t->shape[dim]; ++i) {
            if (i) vm_port_write_cstr(port, " ");
            vm_write_tensor_level(port, t, dim + 1, offset + i * stride);
        }
    }
    vm_port_write_cstr(port, ")");
}

static void vm_write_tensor(VM* vm, Value value, VmPort* port) {
    HeapObject* obj = vm->heap.objects[value.as.ptr];
    const VmTensor* t = obj ? (const VmTensor*)obj->opaque.ptr : NULL;
    if (!t || t->n_dims == 0 || t->total == 0) {
        vm_port_write_cstr(port, "#()");
        return;
    }
    if (!t->shape || !t->data) {
        vm_port_write_cstr(port, "#<invalid-tensor>");
        return;
    }
    vm_port_write_cstr(port, "#");
    vm_write_tensor_level(port, t, 0, 0);
}


/**
 * @brief Recursively print a runtime Value for `display`/`write`: dispatches
 *        on @p v's type tag, unwrapping heap-boxed objects (pairs, strings,
 *        vectors, complex/rational/tensor/factor-graph/workspace/etc.) via
 *        the VM's heap. Most opaque heap types not yet given a full
 *        printer render as a `<type-name>` placeholder.
 */
/* ───────────────────────────────────────────────────────────────────────────
 * Printing carries its own stack
 *
 * A list's spine was already walked iteratively here; a datum nests in the
 * CAR, and a datum nests as deeply as the reader could read it, so the car
 * descent and the vector-element descent are carried on an explicit work
 * stack too.  A million-level quoted datum prints in full, on a constant
 * number of native frames.
 *
 * A work item is one step of the output: a value to print, the remainder of a
 * list body or of a vector body, or a piece of literal text.  Items are
 * pushed in reverse, so popping replays the output order exactly.  A list or
 * vector body carries its cursor rather than being expanded up front, so a
 * long list still costs one item, not one per element.
 * ─────────────────────────────────────────────────────────────────────────── */

typedef enum { PV_VALUE, PV_LIST_REST, PV_VECTOR_REST, PV_TEXT } PrintWorkKind;

typedef struct {
    PrintWorkKind kind;
    Value         value;
    int           index;      /* vector cursor, or "not the first element" */
    const char*   text;
} PrintWork;

typedef struct {
    PrintWork  inline_slots[64];
    PrintWork* slots;
    size_t     n;
    size_t     cap;
    int        heap;
    int        failed;
} PrintWorkStack;

static void pv_stack_init(PrintWorkStack* st) {
    st->slots = st->inline_slots;
    st->n = 0;
    st->cap = sizeof(st->inline_slots) / sizeof(st->inline_slots[0]);
    st->heap = 0;
    st->failed = 0;
}

static void pv_stack_free(PrintWorkStack* st) {
    if (st->heap) free(st->slots);
    st->slots = st->inline_slots;
    st->heap = 0;
}

static void pv_push(PrintWorkStack* st, PrintWork w) {
    if (st->failed) return;
    if (st->n == st->cap) {
        const size_t next = st->cap * 2;
        PrintWork* grown;
        if (st->heap) {
            grown = (PrintWork*)realloc(st->slots, next * sizeof(PrintWork));
        } else {
            grown = (PrintWork*)malloc(next * sizeof(PrintWork));
            if (grown) memcpy(grown, st->slots, st->n * sizeof(PrintWork));
        }
        if (!grown) { st->failed = 1; return; }
        st->slots = grown;
        st->cap = next;
        st->heap = 1;
    }
    st->slots[st->n++] = w;
}

static void pv_push_value(PrintWorkStack* st, Value v) {
    PrintWork w; memset(&w, 0, sizeof(w));
    w.kind = PV_VALUE; w.value = v;
    pv_push(st, w);
}

static void pv_push_rest(PrintWorkStack* st, PrintWorkKind kind, Value v, int index) {
    PrintWork w; memset(&w, 0, sizeof(w));
    w.kind = kind; w.value = v; w.index = index;
    pv_push(st, w);
}

static void pv_push_text(PrintWorkStack* st, const char* text) {
    PrintWork w; memset(&w, 0, sizeof(w));
    w.kind = PV_TEXT; w.text = text;
    pv_push(st, w);
}

/* Emits one value, queueing the parts of it that are themselves values. */
static void print_value_step(VM* vm, Value v, int write_syntax, PrintWorkStack* st) {
    switch ((int)v.type) {
        case VAL_NIL:   printf("()"); break;
        case VAL_INT:   printf("%lld", (long long)v.as.i); break;
        case VAL_FLOAT: { char fbuf[48]; eshkol_dtoa_shortest(fbuf, sizeof(fbuf), v.as.f); fputs(fbuf, stdout); break; }
        case VAL_CHAR: {
            if (write_syntax) {
                if (v.as.i == ' ') { fputs("#\\space", stdout); break; }
                if (v.as.i == '\n') { fputs("#\\newline", stdout); break; }
                if (v.as.i == '\t') { fputs("#\\tab", stdout); break; }
                fputs("#\\", stdout);
            }
            char buf[4];
            int n = vm_utf8_encode((int)v.as.i, buf);
            if (n > 0) printf("%.*s", n, buf);
            break;
        }
        case VAL_BOOL:  printf("%s", v.as.b ? "#t" : "#f"); break;
        case VAL_PAIR: {
            /* A fact is a heap wrapper around its `(predicate arg ...)`
             * datum; print the datum, not the wrapper, so `(display
             * (make-fact 'p 'a 'b))` is `(p a b)` on both substrates
             * (native eshkol_display_fact prints the same). */
            if (v.as.ptr >= 0 && vm->heap.objects[v.as.ptr] &&
                vm->heap.objects[v.as.ptr]->type == HEAP_FACT) {
                pv_push_value(st, vm->heap.objects[v.as.ptr]->cons.car);
                break;
            }
            printf("(");
            pv_push_rest(st, PV_LIST_REST, v, 0 /* this is the first element */);
            break;
        }
        case VAL_STRING: {
            HeapObject* obj = vm->heap.objects[v.as.ptr];
            if (obj && obj->opaque.ptr) {
                VmString* s = (VmString*)obj->opaque.ptr;
                if (!write_syntax) {
                    printf("%.*s", s->byte_len, s->data);
                } else {
                    fputc('"', stdout);
                    for (int i = 0; i < s->byte_len; ++i) {
                        unsigned char ch = (unsigned char)s->data[i];
                        switch (ch) {
                            case '"': fputs("\\\"", stdout); break;
                            case '\\': fputs("\\\\", stdout); break;
                            case '\n': fputs("\\n", stdout); break;
                            case '\r': fputs("\\r", stdout); break;
                            case '\t': fputs("\\t", stdout); break;
                            default: fputc((int)ch, stdout); break;
                        }
                    }
                    fputc('"', stdout);
                }
            }
            break;
        }
        case VAL_SYMBOL: {
            HeapObject* obj = vm->heap.objects[v.as.ptr];
            if (obj && obj->opaque.ptr) {
                VmString* s = (VmString*)obj->opaque.ptr;
                printf("%.*s", s->byte_len, s->data);
            }
            break;
        }
        case VAL_VECTOR: {
            HeapObject* obj = vm->heap.objects[v.as.ptr];
            printf("#(");
            if (obj && obj->opaque.ptr) {
                pv_push_rest(st, PV_VECTOR_REST, v, 0);
            } else {
                printf(")");
            }
            break;
        }
        case VAL_CLOSURE: vm_print_closure(vm, v, NULL, write_syntax); break;
        case VAL_COMPLEX: {
            VmComplex* z = (VmComplex*)vm->heap.objects[v.as.ptr]->opaque.ptr;
            if (z) {
                char rb[48], ib[48];
                eshkol_dtoa_shortest(rb, sizeof(rb), z->real);
                eshkol_dtoa_shortest(ib, sizeof(ib), z->imag);
                if (z->imag == 0.0) { printf("%s", rb); break; }
                /* R7RS external representation: omit a zero real part and
                 * use the canonical +/-i shorthand for a unit imaginary
                 * part, matching the native hosted serializer. */
                if (z->real != 0.0) printf("%s", rb);
                if (z->imag == 1.0) printf("+i");
                else if (z->imag == -1.0) printf("-i");
                else if (ib[0] == '+' || ib[0] == '-') printf("%si", ib);
                else printf("+%si", ib);
            }
            else printf("<complex>");
            break;
        }
        case VAL_RATIONAL: {
            HeapObject* obj = vm->heap.objects[v.as.ptr];
            if (obj && obj->opaque.ptr) {
                VmRational* r = (VmRational*)obj->opaque.ptr;
                if (r->is_big) {
                    /* SW-18: print the exact bignum halves, not the int64
                     * shadow (which is 0/1 on the big path). */
                    char* ns = bignum_to_string(&vm->heap.regions, r->big_num);
                    char* ds = bignum_to_string(&vm->heap.regions, r->big_den);
                    if (ns && ds) printf("%s/%s", ns, ds);
                    else printf("<rational>");
                }
                else if (r->denom == 1) printf("%lld", (long long)r->num);
                else printf("%lld/%lld", (long long)r->num, (long long)r->denom);
            } else printf("<rational>");
            break;
        }
        case VAL_BIGNUM: {
            HeapObject* obj = vm->heap.objects[v.as.ptr];
            if (obj && obj->opaque.ptr) {
                VmBignum* b = (VmBignum*)obj->opaque.ptr;
                char* s = bignum_to_string(&vm->heap.regions, b);
                if (s) printf("%s", s);
                else printf("<bignum>");
            } else printf("<bignum>");
            break;
        }
        case VAL_I128: {
            HeapObject* obj = vm->heap.objects[v.as.ptr];
            if (obj && obj->opaque.ptr) {
                char buf[ESHKOL_I128_STR_MAX];
                __int128 x = eshkol_i128_from_abi(*(eshkol_i128_abi*)obj->opaque.ptr);
                eshkol_i128_format(x, buf);
                printf("%s", buf);
            } else printf("<i128>");
            break;
        }
        case VAL_DUAL: printf("<dual>"); break;
        case VAL_TENSOR:
            vm_write_tensor(vm, v, vm_port_current_output());
            break;
        case VAL_FACTOR_GRAPH: {
            HeapObject* obj = vm->heap.objects[v.as.ptr];
            if (obj && obj->opaque.ptr) {
                VmFactorGraph* fg = (VmFactorGraph*)obj->opaque.ptr;
                printf("<factor-graph: %d vars, %d factors>",
                       fg->num_vars, fg->num_factors);
            } else printf("<factor-graph>");
            break;
        }
        case VAL_WORKSPACE: {
            HeapObject* obj = vm->heap.objects[v.as.ptr];
            if (obj && obj->opaque.ptr) {
                VmWorkspace* ws = (VmWorkspace*)obj->opaque.ptr;
                /* Same external form as the native runtime's
                 * eshkol_display_workspace. The VM printed a differently
                 * ordered, differently punctuated summary that also omitted
                 * step_count, so any program displaying a workspace read
                 * differently on the two engines. */
                printf("#<workspace: dim=%d, %d modules, step=%d>",
                       ws->dim, ws->n_modules, ws->step_count);
            } else printf("#<workspace: empty>");
            break;
        }
        case VAL_KB: {
            /* Same external form as the native runtime's eshkol_display_kb:
             * `#<knowledge-base: N facts>`. The VM printed a bare
             * `<knowledge-base>`, so every program that displayed a KB read
             * differently on the two engines. */
            HeapObject* obj = vm->heap.objects[v.as.ptr];
            VmKnowledgeBase* kb = (obj && obj->opaque.ptr)
                ? (VmKnowledgeBase*)obj->opaque.ptr : NULL;
            if (kb) printf("#<knowledge-base: %d facts>", kb->n_facts);
            else    printf("#<knowledge-base: empty>");
            break;
        }
        case VAL_SUBST: {
            HeapObject* obj = vm->heap.objects[v.as.ptr];
            vm_print_substitution(obj ? (const VmSubstitution*)obj->opaque.ptr : NULL);
            break;
        }
        case VAL_HASH:        printf("<hash-table>"); break;
        case VAL_BYTEVECTOR:  printf("<bytevector>"); break;
        case VAL_PARAMETER_OBJ: printf("<parameter>"); break;
        case VAL_AD_TAPE:     printf("<ad-tape>"); break;
        case VAL_ERROR_OBJ:   printf("<error-object>"); break;
        case VAL_MANIFOLD:    printf("<manifold>"); break;
        case VAL_RIEMANNIAN_ADAM_STATE: printf("<riemannian-adam-state>"); break;
        case VAL_PORT:        printf("<port>"); break;
        case VAL_PRNG:        printf("#<prng>"); break;
        case VAL_FUTURE:      printf("<future>"); break;
        case VAL_EOF:         printf("#<eof>"); break;
        case VAL_VOID:        break; /* unspecified — produces no output */
        default: printf("<unknown>"); break;
    }
}

/**
 * @brief Prints a value, in display form (@p write_syntax 0) or write form.
 *
 * Native stack use is constant in how deeply the value nests.  When the work
 * stack cannot grow, the remaining structure is elided rather than the
 * process ending: output already written stays written, and the elision is
 * visible in it.
 */
static void print_value_mode(VM* vm, Value v, int write_syntax) {
    PrintWorkStack st;
    pv_stack_init(&st);
    print_value_step(vm, v, write_syntax, &st);
    while (st.n > 0 && !st.failed) {
        const PrintWork w = st.slots[--st.n];
        switch (w.kind) {
            case PV_VALUE:
                print_value_step(vm, w.value, write_syntax, &st);
                break;
            case PV_TEXT:
                fputs(w.text, stdout);
                break;
            case PV_LIST_REST: {
                Value cur = w.value;
                if (cur.type == VAL_PAIR) {
                    if (w.index) printf(" ");
                    HeapObject* obj = vm->heap.objects[cur.as.ptr];
                    pv_push_rest(&st, PV_LIST_REST, obj->cons.cdr, 1);
                    pv_push_value(&st, obj->cons.car);
                } else if (cur.type != VAL_NIL) {
                    printf(" . ");
                    pv_push_text(&st, ")");
                    pv_push_value(&st, cur);
                } else {
                    printf(")");
                }
                break;
            }
            case PV_VECTOR_REST: {
                HeapObject* obj = vm->heap.objects[w.value.as.ptr];
                VmVector* vec = (obj && obj->opaque.ptr) ? (VmVector*)obj->opaque.ptr : NULL;
                if (vec && w.index < vec->len) {
                    if (w.index) printf(" ");
                    pv_push_rest(&st, PV_VECTOR_REST, w.value, w.index + 1);
                    pv_push_value(&st, vec->items[w.index]);
                } else {
                    printf(")");
                }
                break;
            }
        }
    }
    if (st.failed) printf(" ...");
    pv_stack_free(&st);
}

/** Display-style printer used by diagnostics and the `display` primitive. */
static void print_value(VM* vm, Value v) {
    print_value_mode(vm, v, 0);
}

/*******************************************************************************
 * Forward declaration for vm_run (needed by closure bridge below)
 ******************************************************************************/

static void vm_run(VM* vm);
/* The one implementation of + - * / (vm_ops.c); the first-class natives call it. */
static void vm_op_arith(VM* vm, char op);

/* Validate fixed-arity closures at the call boundary, before their body can
 * read argument locals. Unknown metadata remains permissive for legacy
 * anonymous closures; variadic closures check their own minimum when they
 * pack the rest list. */
static void vm_raise_error_msg(VM* vm, const char* msg);   /* vm_native.c */

/* The one closure admission rule for argument count (SW-217): a closure is
 * entered only with exactly its declared arity (a variadic closure is checked
 * by its own rest-packing prologue). A mismatch raises a catchable condition with the
 * shared "Arity mismatch: " wording (arity_contract.h), the same one native
 * raises at its closure call boundary; with no handler it is fatal as before.
 * Returns 0 on a mismatch: the caller does not enter the closure, and resumes
 * dispatch at the handler when one took the condition (vm->error stays 0). */
static int vm_check_closure_arity(VM* vm, const HeapObject* cl, int argc) {
    if (!cl || cl->type != HEAP_CLOSURE) return 0;
    const int expected = cl->closure.arity;
    if (expected >= 0 && expected != argc) {
        char msg[192];
        eshkol_format_arity_mismatch(msg, sizeof(msg), "<procedure>", expected, argc);
        if (vm) vm_raise_error_msg(vm, msg);
        return 0;
    }
    return 1;
}

/**
 * @brief Call a VM closure from native C code — the critical bridge that
 *        lets native functions (ws-step!, parallel-map,
 *        call-with-values, etc.) invoke user-defined closures.
 *
 * Protocol:
 *   1. Save entire VM state (pc, fp, sp, frame_count, halted)
 *   2. Push closure + args, set up frame with return_pc = -1 as sentinel
 *   3. Run vm_run — OP_RETURN detects sentinel, halts, pushes result
 *   4. Capture result, restore VM state, return it
 */
/* One closure admission contract for bytecode OP_CALL and higher-order natives.
 * Builtin references are compiler-created closures and use this same path. */
static HeapObject* vm_callable_closure(VM* vm, Value callable, int argc) {
    if (callable.type != VAL_CLOSURE) {
        /* Applying a non-procedure is a catchable error, as native raises it
         * at its closure call boundary (SW-204). */
        vm_raise_error_msg(vm, "Type error in apply: expected procedure");
        return NULL;
    }
    if (callable.as.ptr < 0 ||
        callable.as.ptr >= vm->heap.capacity || !vm->heap.objects[callable.as.ptr]) {
        fprintf(stderr, "ERROR: calling non-function at pc=%d argc=%d type=%d\n",
                vm->pc - 1, argc, (int)callable.type);
        vm->error = 1;
        return NULL;
    }
    HeapObject* closure = vm->heap.objects[callable.as.ptr];
    if (!vm_check_closure_arity(vm, closure, argc)) return NULL;
    return closure;
}

/* Defined with the interpreter: the same entry used by OP_CALL. */
static int vm_enter_call(VM* vm, int argc, int32_t return_pc);

static Value vm_call_closure_from_native_impl(VM* vm, Value closure, Value* args,
                                              const int* arg_ad_nodes, int argc,
                                              int* result_ad_node) {
    if (result_ad_node) *result_ad_node = -1;

    /* Save VM state */
    int32_t saved_pc = vm->pc;
    int32_t saved_fp = vm->fp;
    int32_t saved_sp = vm->sp;
    int saved_frame_count = vm->frame_count;
    int saved_halted = vm->halted;
    int saved_error = vm->error;

    /* Push closure below args (calling convention: func at sp-argc-1).
     * Only overwrite ad_node_map slots when arg_ad_nodes is explicitly
     * supplied; callers such as vm_reverse_gradient pre-seed ad_node_map
     * before calling vm_call_closure_from_native_traced with arg_ad_nodes=NULL. */
    if (arg_ad_nodes && vm->active_tape && vm->sp >= 0 && vm->sp < STACK_SIZE)
        vm->ad_node_map[vm->sp] = -1;
    vm_push(vm, closure);
    for (int i = 0; i < argc; i++) {
        if (arg_ad_nodes && vm->active_tape && vm->sp >= 0 && vm->sp < STACK_SIZE)
            vm->ad_node_map[vm->sp] = arg_ad_nodes[i];
        vm_push(vm, args[i]);
    }

    /* Enter through OP_CALL's dispatch, including parameters/continuations. */
    vm->halted = 0;
    vm->error = 0;
    vm->native_call_depth++;
    const int entered = vm_enter_call(vm, argc, -1);
    if (entered > 0) vm_run(vm);
    vm->native_call_depth--;

    const int callee_error = vm->error;

    /* Capture result (should be on stack) */
    Value result = NIL_VAL;
    if (vm->sp > saved_sp) {
        result = vm->stack[vm->sp - 1];
        if (result_ad_node && !callee_error && vm->active_tape &&
            vm->sp - 1 >= 0 && vm->sp - 1 < STACK_SIZE)
            *result_ad_node = vm->ad_node_map[vm->sp - 1];
    }

    /* Restore VM state */
    vm->pc = saved_pc;
    vm->fp = saved_fp;
    vm->sp = saved_sp;
    vm->frame_count = saved_frame_count;
    vm->halted = saved_halted;
    vm->error = saved_error || callee_error;

    return result;
}

static Value vm_call_closure_from_native(VM* vm, Value closure, Value* args, int argc) {
    return vm_call_closure_from_native_impl(vm, closure, args, NULL, argc, NULL);
}

/* Traced variant used by VM reverse-gradient. It captures the map attached to
 * the actual returned stack slot before restoring the caller's stack; tape
 * length is not a proxy for output identity. */
static Value vm_call_closure_from_native_traced(VM* vm, Value closure,
        Value* args, int argc, int* result_ad_node) {
    return vm_call_closure_from_native_impl(vm, closure, args, NULL, argc, result_ad_node);
}

static Value vm_call_closure_from_native_traced_args(VM* vm, Value closure,
        Value* args, const int* arg_ad_nodes, int argc, int* result_ad_node) {
    return vm_call_closure_from_native_impl(vm, closure, args, arg_ad_nodes, argc, result_ad_node);
}

/*******************************************************************************
 * Shape extraction helper: parse a Value into an int64_t shape array.
 * Handles both list (VAL_PAIR) and scalar (VAL_INT/VAL_FLOAT) shapes.
 * Returns number of dimensions filled (0 on error).
 ******************************************************************************/

/**
 * @brief Extract a tensor shape from a Scheme Value that may be either a
 *        proper list of dimension sizes or a single scalar dimension
 *        (treated as a 1-D shape), writing up to @p max_dims entries into
 *        @p shape.
 * @return The number of dimensions written.
 */
static int vm_extract_shape(VM* vm, Value shape_val, int64_t* shape, int max_dims) {
    int n_dims = 0;
    if (shape_val.type == VAL_PAIR) {
        Value cur = shape_val;
        while (cur.type == VAL_PAIR && n_dims < max_dims) {
            shape[n_dims++] = (int64_t)as_number(vm->heap.objects[cur.as.ptr]->cons.car);
            cur = vm->heap.objects[cur.as.ptr]->cons.cdr;
        }
    } else {
        shape[0] = (int64_t)as_number(shape_val);
        n_dims = 1;
    }
    return n_dims;
}

/* Continuation: saved VM state for call/cc */
typedef struct {
    /* stack_base: the STORE/CONTROL boundary at capture time (vm->global_top).
     * saved_stack holds slots [stack_base, sp) only. Slots below it are
     * top-level bindings — the store — which R7RS `call/cc` does not capture
     * and a re-entry must therefore never roll back (SW-52). */
    struct VmCoroutine* coroutine_owner;
    int stack_base;
    /* vm->control_shift and vm->store_committed at capture: where the
     * captured top-level code finds its control slots relative to
     * stack_base, and whether stack_base was a committed store boundary. */
    int control_shift;
    int store_committed;
    int pc, fp, sp, frame_count, n_handlers, n_winds, n_parameter_bindings;
    /* `with-region` brackets open at capture. Invoking the continuation closes
     * every bracket entered since, exactly as native's
     * eshkol_region_unwind_for_continuation() does. */
    int n_region_brackets;
    Value promise_mark;
    Value* saved_stack;
    CallFrame* saved_frames;
    VmExceptionHandler* saved_handlers;
    Value* saved_wind_befores;
    Value* saved_wind_afters;
    Value* saved_parameter_bindings;
    Value* saved_parameter_values;
} VmContinuation;

/* Simple vector for VEC_CREATE/VEC_REF/VEC_SET/VEC_LEN opcodes */
/* VmVector defined earlier (before print_value) */

/* Macro: allocate heap object, set type, set opaque ptr, push result */
#define VM_PUSH_HEAP_OPAQUE(vm, heap_type, val_type, ptr_val) do { \
    int32_t _hp = heap_alloc(&(vm)->heap); \
    if (_hp < 0) { (vm)->error = 1; break; } \
    (vm)->heap.objects[_hp]->type = (heap_type); \
    heap_note_object_type(&(vm)->heap, _hp, (heap_type)); \
    (vm)->heap.objects[_hp]->opaque.ptr = (ptr_val); \
    vm_push((vm), (Value){.type = (val_type), .as.ptr = _hp}); \
} while(0)

#define VM_PUSH_TENSOR(vm, tptr) VM_PUSH_HEAP_OPAQUE(vm, HEAP_TENSOR, VAL_TENSOR, tptr)

/*******************************************************************************
 * vm_dispatch_native — ALL native function dispatch in one place.
 *
 * Both the computed-goto and switch paths call this, eliminating duplication.
 ******************************************************************************/
