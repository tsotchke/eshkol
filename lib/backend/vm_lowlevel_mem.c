/**
 * @file vm_lowlevel_mem.c
 * @brief Safe, bounds-checked, generation-tagged Guest Linear Memory & Atomic
 *        Cell subsystem for the Eshkol bytecode VM.
 *
 * Implements the 21 low-level memory, pointer, volatile, atomic, fence, and
 * target-intrinsic parity operations matching the native LLVM backend
 * (lib/backend/llvm_codegen.cpp):
 *
 *   Pointer / Address (7):
 *     null-ptr, addr-of, ptr->usize, usize->ptr, ptr-add,
 *     ptr->string, ptr->string-n
 *
 *   Volatile (2):
 *     volatile-load, volatile-store!
 *
 *   Atomics (9):
 *     atomic-load, atomic-store!, atomic-exchange!, atomic-compare-exchange!,
 *     atomic-fetch-add!, atomic-fetch-sub!, atomic-fetch-and!,
 *     atomic-fetch-or!, atomic-fetch-xor!
 *
 *   Fences (2):
 *     compiler-fence, memory-fence
 *
 *   Target Intrinsic (1):
 *     target-intrinsic
 *
 * Handle layout (64-bit, always non-negative as signed int64_t):
 *   Bit  [63]    : 0 (sign bit always clear so (> (ptr->usize p) 0) is true)
 *   Bits [62:48] : 15-bit generation (1..32767 for live slots; 0 is invalid)
 *   Bits [47:32] : 16-bit slot index (0..65535)
 *   Bits [31:0]  : 32-bit byte offset within the slot's linear buffer
 *   Value 0      : null-ptr (VM_LLPTR_NULL)
 *
 * Backing storage:
 *   Every live slot is backed by an 8-byte-aligned array of C11
 *   `_Atomic int64_t` words stored in little-endian byte order. All byte,
 *   sub-word, 64-bit, volatile, and atomic accesses operate through portable
 *   C11 `<stdatomic.h>` operations with zero pointer punning, zero strict-
 *   aliasing UB, and full compatibility with both native C11 and Emscripten
 *   WASM (`-D__EMSCRIPTEN__`).
 *
 * Copyright (C) Tsotchke Corporation. MIT License.
 */

#ifndef VM_LOWLEVEL_MEM_C_INCLUDED
#define VM_LOWLEVEL_MEM_C_INCLUDED

#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* ── Constants & Handle Encoding ── */

#define VM_LLPTR_NULL          ((uint64_t)0)
#define VM_LLMEM_MAX_SLOTS     ((size_t)65536)
#define VM_LLMEM_INIT_SLOT_CAP ((size_t)64)
#define VM_LLMEM_MAX_GEN       ((uint16_t)0x7FFFu) /* 15-bit: 1..32767 */
#define VM_LLMEM_MAX_OFFSET    ((uint64_t)0xFFFFFFFFu)

#define VM_LLPTR_GEN_SHIFT     48
#define VM_LLPTR_SLOT_SHIFT    32
#define VM_LLPTR_GEN_MASK      ((uint64_t)0x7FFFu)
#define VM_LLPTR_SLOT_MASK     ((uint64_t)0xFFFFu)
#define VM_LLPTR_OFF_MASK      ((uint64_t)0xFFFFFFFFu)

static inline uint64_t vm_llptr_pack(uint16_t gen, uint16_t slot, uint32_t off) {
    return (((uint64_t)(gen & VM_LLMEM_MAX_GEN)) << VM_LLPTR_GEN_SHIFT) |
           (((uint64_t)slot) << VM_LLPTR_SLOT_SHIFT) |
           ((uint64_t)off);
}

static inline uint16_t vm_llptr_gen(uint64_t ptr) {
    return (uint16_t)((ptr >> VM_LLPTR_GEN_SHIFT) & VM_LLPTR_GEN_MASK);
}

static inline uint16_t vm_llptr_slot(uint64_t ptr) {
    return (uint16_t)((ptr >> VM_LLPTR_SLOT_SHIFT) & VM_LLPTR_SLOT_MASK);
}

static inline uint32_t vm_llptr_offset(uint64_t ptr) {
    return (uint32_t)(ptr & VM_LLPTR_OFF_MASK);
}

static inline bool vm_llptr_has_sign_bit(uint64_t ptr) {
    return (ptr >> 63) != 0;
}

/* ── Error Codes ── */

typedef enum VmLowLevelErr {
    VM_LLMEM_OK = 0,
    VM_LLMEM_ERR_NULL_PTR,
    VM_LLMEM_ERR_INVALID_PTR,
    VM_LLMEM_ERR_STALE_PTR,
    VM_LLMEM_ERR_OUT_OF_BOUNDS,
    VM_LLMEM_ERR_UNALIGNED,
    VM_LLMEM_ERR_INVALID_TYPE,
    VM_LLMEM_ERR_INVALID_ORDER,
    VM_LLMEM_ERR_NEGATIVE_LENGTH,
    VM_LLMEM_ERR_OOM,
    VM_LLMEM_ERR_ARITY,
    VM_LLMEM_ERR_TYPE_MISMATCH,
    VM_LLMEM_ERR_UNKNOWN_INTRINSIC,
    VM_LLMEM_ERR_TRAP,
    VM_LLMEM_ERR_UNSAFE_ASM_TRAP
} VmLowLevelErr;

static inline const char* vm_llmem_err_str(VmLowLevelErr err) {
    switch (err) {
        case VM_LLMEM_OK:                    return "ok";
        case VM_LLMEM_ERR_NULL_PTR:          return "null pointer dereference";
        case VM_LLMEM_ERR_INVALID_PTR:       return "invalid pointer handle";
        case VM_LLMEM_ERR_STALE_PTR:         return "stale pointer (use after free/reset)";
        case VM_LLMEM_ERR_OUT_OF_BOUNDS:     return "pointer access out of bounds";
        case VM_LLMEM_ERR_UNALIGNED:         return "unaligned atomic memory access";
        case VM_LLMEM_ERR_INVALID_TYPE:      return "unsupported low-level machine type";
        case VM_LLMEM_ERR_INVALID_ORDER:     return "invalid memory ordering";
        case VM_LLMEM_ERR_NEGATIVE_LENGTH:   return "length must be nonnegative";
        case VM_LLMEM_ERR_OOM:               return "low-level memory allocation failed";
        case VM_LLMEM_ERR_ARITY:             return "wrong number of arguments";
        case VM_LLMEM_ERR_TYPE_MISMATCH:     return "intrinsic signature type mismatch";
        case VM_LLMEM_ERR_UNKNOWN_INTRINSIC: return "unknown target intrinsic";
        case VM_LLMEM_ERR_TRAP:              return "target-intrinsic llvm.trap executed";
        case VM_LLMEM_ERR_UNSAFE_ASM_TRAP:   return "unsafe-asm: privileged or host-only instruction trapped in VM";
        default:                             return "unknown low-level memory error";
    }
}

/* ── Low-Level Machine Types ── */

typedef enum VmLowLevelType {
    VM_LLTYPE_INVALID = 0,
    VM_LLTYPE_I8,
    VM_LLTYPE_I16,
    VM_LLTYPE_I32,
    VM_LLTYPE_I64,
    VM_LLTYPE_ISIZE,
    VM_LLTYPE_U8,
    VM_LLTYPE_U16,
    VM_LLTYPE_U32,
    VM_LLTYPE_U64,
    VM_LLTYPE_USIZE,
    VM_LLTYPE_PTR,
    VM_LLTYPE_F32,
    VM_LLTYPE_F64,
    VM_LLTYPE_NULL
} VmLowLevelType;

static inline size_t vm_llmem_type_size(VmLowLevelType t) {
    switch (t) {
        case VM_LLTYPE_I8:
        case VM_LLTYPE_U8:    return 1;
        case VM_LLTYPE_I16:
        case VM_LLTYPE_U16:   return 2;
        case VM_LLTYPE_I32:
        case VM_LLTYPE_U32:
        case VM_LLTYPE_F32:   return 4;
        case VM_LLTYPE_I64:
        case VM_LLTYPE_ISIZE:
        case VM_LLTYPE_U64:
        case VM_LLTYPE_USIZE:
        case VM_LLTYPE_PTR:
        case VM_LLTYPE_F64:   return 8;
        case VM_LLTYPE_NULL:
        default:              return 0;
    }
}

static inline bool vm_llmem_type_is_signed(VmLowLevelType t) {
    switch (t) {
        case VM_LLTYPE_I8:
        case VM_LLTYPE_I16:
        case VM_LLTYPE_I32:
        case VM_LLTYPE_I64:
        case VM_LLTYPE_ISIZE: return true;
        default:              return false;
    }
}

static inline bool vm_llmem_type_is_pointer(VmLowLevelType t) {
    return t == VM_LLTYPE_PTR;
}

static inline bool vm_llmem_type_is_float(VmLowLevelType t) {
    return t == VM_LLTYPE_F32 || t == VM_LLTYPE_F64;
}

static inline bool vm_llmem_type_is_integer(VmLowLevelType t) {
    switch (t) {
        case VM_LLTYPE_I8:
        case VM_LLTYPE_I16:
        case VM_LLTYPE_I32:
        case VM_LLTYPE_I64:
        case VM_LLTYPE_ISIZE:
        case VM_LLTYPE_U8:
        case VM_LLTYPE_U16:
        case VM_LLTYPE_U32:
        case VM_LLTYPE_U64:
        case VM_LLTYPE_USIZE: return true;
        default:              return false;
    }
}

static inline bool vm_llmem_type_is_memory_scalar(VmLowLevelType t) {
    return vm_llmem_type_is_integer(t) || t == VM_LLTYPE_PTR;
}

static inline bool vm_llmem_type_is_layout_scalar(VmLowLevelType t) {
    return vm_llmem_type_is_memory_scalar(t) || vm_llmem_type_is_float(t);
}

static int vm_llmem_ascii_tolower(int c) {
    if (c >= 'A' && c <= 'Z') return c + ('a' - 'A');
    return c;
}

static bool vm_llmem_streq_nocase(const char* a, const char* b) {
    if (!a || !b) return false;
    while (*a && *b) {
        if (vm_llmem_ascii_tolower((unsigned char)*a) !=
            vm_llmem_ascii_tolower((unsigned char)*b)) {
            return false;
        }
        a++;
        b++;
    }
    return *a == '\0' && *b == '\0';
}

/**
 * @brief Parse an Eshkol low-level machine type spelling (case-insensitive,
 *        matching TypeEnvironment::lookupType in lib/types/hott_types.cpp).
 */
static VmLowLevelErr vm_llmem_parse_type(const char* name, bool allow_null,
                                         VmLowLevelType* out_type) {
    if (!name || !out_type) return VM_LLMEM_ERR_INVALID_TYPE;
    *out_type = VM_LLTYPE_INVALID;

    if (vm_llmem_streq_nocase(name, "i8") || vm_llmem_streq_nocase(name, "int8")) {
        *out_type = VM_LLTYPE_I8;
        return VM_LLMEM_OK;
    }
    if (vm_llmem_streq_nocase(name, "i16") || vm_llmem_streq_nocase(name, "int16")) {
        *out_type = VM_LLTYPE_I16;
        return VM_LLMEM_OK;
    }
    if (vm_llmem_streq_nocase(name, "i32") || vm_llmem_streq_nocase(name, "int32")) {
        *out_type = VM_LLTYPE_I32;
        return VM_LLMEM_OK;
    }
    if (vm_llmem_streq_nocase(name, "i64") || vm_llmem_streq_nocase(name, "int64") ||
        vm_llmem_streq_nocase(name, "int") || vm_llmem_streq_nocase(name, "integer")) {
        *out_type = VM_LLTYPE_I64;
        return VM_LLMEM_OK;
    }
    if (vm_llmem_streq_nocase(name, "isize")) {
        *out_type = VM_LLTYPE_ISIZE;
        return VM_LLMEM_OK;
    }
    if (vm_llmem_streq_nocase(name, "u8") || vm_llmem_streq_nocase(name, "uint8")) {
        *out_type = VM_LLTYPE_U8;
        return VM_LLMEM_OK;
    }
    if (vm_llmem_streq_nocase(name, "u16") || vm_llmem_streq_nocase(name, "uint16")) {
        *out_type = VM_LLTYPE_U16;
        return VM_LLMEM_OK;
    }
    if (vm_llmem_streq_nocase(name, "u32") || vm_llmem_streq_nocase(name, "uint32")) {
        *out_type = VM_LLTYPE_U32;
        return VM_LLMEM_OK;
    }
    if (vm_llmem_streq_nocase(name, "u64") || vm_llmem_streq_nocase(name, "uint64")) {
        *out_type = VM_LLTYPE_U64;
        return VM_LLMEM_OK;
    }
    if (vm_llmem_streq_nocase(name, "usize")) {
        *out_type = VM_LLTYPE_USIZE;
        return VM_LLMEM_OK;
    }
    if (vm_llmem_streq_nocase(name, "ptr") || vm_llmem_streq_nocase(name, "pointer")) {
        *out_type = VM_LLTYPE_PTR;
        return VM_LLMEM_OK;
    }
    if (vm_llmem_streq_nocase(name, "f32") || vm_llmem_streq_nocase(name, "float32")) {
        *out_type = VM_LLTYPE_F32;
        return VM_LLMEM_OK;
    }
    if (vm_llmem_streq_nocase(name, "f64") || vm_llmem_streq_nocase(name, "float64") ||
        vm_llmem_streq_nocase(name, "double")) {
        *out_type = VM_LLTYPE_F64;
        return VM_LLMEM_OK;
    }
    if (vm_llmem_streq_nocase(name, "null") || vm_llmem_streq_nocase(name, "nil")) {
        if (allow_null) {
            *out_type = VM_LLTYPE_NULL;
            return VM_LLMEM_OK;
        }
        return VM_LLMEM_ERR_INVALID_TYPE;
    }
    return VM_LLMEM_ERR_INVALID_TYPE;
}

/* ── Memory Ordering ── */

typedef enum VmMemoryOrder {
    VM_MEMORDER_INVALID = 0,
    VM_MEMORDER_RELAXED,
    VM_MEMORDER_ACQUIRE,
    VM_MEMORDER_RELEASE,
    VM_MEMORDER_ACQ_REL,
    VM_MEMORDER_SEQ_CST
} VmMemoryOrder;

static inline memory_order vm_llmem_to_c11_order(VmMemoryOrder order) {
    switch (order) {
        case VM_MEMORDER_RELAXED: return memory_order_relaxed;
        case VM_MEMORDER_ACQUIRE: return memory_order_acquire;
        case VM_MEMORDER_RELEASE: return memory_order_release;
        case VM_MEMORDER_ACQ_REL: return memory_order_acq_rel;
        case VM_MEMORDER_SEQ_CST: return memory_order_seq_cst;
        default:                  return memory_order_seq_cst;
    }
}

static VmLowLevelErr vm_llmem_parse_order(const char* name, VmMemoryOrder* out_order) {
    if (!name || !out_order) return VM_LLMEM_ERR_INVALID_ORDER;
    *out_order = VM_MEMORDER_INVALID;

    if (strcmp(name, "relaxed") == 0) {
        *out_order = VM_MEMORDER_RELAXED;
        return VM_LLMEM_OK;
    }
    if (strcmp(name, "acquire") == 0) {
        *out_order = VM_MEMORDER_ACQUIRE;
        return VM_LLMEM_OK;
    }
    if (strcmp(name, "release") == 0) {
        *out_order = VM_MEMORDER_RELEASE;
        return VM_LLMEM_OK;
    }
    if (strcmp(name, "acq-rel") == 0) {
        *out_order = VM_MEMORDER_ACQ_REL;
        return VM_LLMEM_OK;
    }
    if (strcmp(name, "seq-cst") == 0) {
        *out_order = VM_MEMORDER_SEQ_CST;
        return VM_LLMEM_OK;
    }
    return VM_LLMEM_ERR_INVALID_ORDER;
}

static inline bool vm_llmem_order_valid_for_fence(VmMemoryOrder order) {
    return order == VM_MEMORDER_ACQUIRE ||
           order == VM_MEMORDER_RELEASE ||
           order == VM_MEMORDER_ACQ_REL ||
           order == VM_MEMORDER_SEQ_CST;
}

static inline bool vm_llmem_order_valid_for_load(VmMemoryOrder order) {
    return order == VM_MEMORDER_RELAXED ||
           order == VM_MEMORDER_ACQUIRE ||
           order == VM_MEMORDER_SEQ_CST;
}

static inline bool vm_llmem_order_valid_for_store(VmMemoryOrder order) {
    return order == VM_MEMORDER_RELAXED ||
           order == VM_MEMORDER_RELEASE ||
           order == VM_MEMORDER_SEQ_CST;
}

static inline bool vm_llmem_order_valid_for_rmw(VmMemoryOrder order) {
    return order == VM_MEMORDER_RELAXED ||
           order == VM_MEMORDER_ACQUIRE ||
           order == VM_MEMORDER_RELEASE ||
           order == VM_MEMORDER_ACQ_REL ||
           order == VM_MEMORDER_SEQ_CST;
}

static inline bool vm_llmem_cmpxchg_failure_order_allowed(VmMemoryOrder succ,
                                                          VmMemoryOrder fail) {
    switch (succ) {
        case VM_MEMORDER_RELAXED:
            return fail == VM_MEMORDER_RELAXED;
        case VM_MEMORDER_ACQUIRE:
            return fail == VM_MEMORDER_RELAXED || fail == VM_MEMORDER_ACQUIRE;
        case VM_MEMORDER_RELEASE:
            return fail == VM_MEMORDER_RELAXED;
        case VM_MEMORDER_ACQ_REL:
            return fail == VM_MEMORDER_RELAXED || fail == VM_MEMORDER_ACQUIRE;
        case VM_MEMORDER_SEQ_CST:
            return fail == VM_MEMORDER_RELAXED ||
                   fail == VM_MEMORDER_ACQUIRE ||
                   fail == VM_MEMORDER_SEQ_CST;
        default:
            return false;
    }
}

/* ── Guest Linear Memory State ── */

typedef enum VmLowLevelSlotKind {
    VM_LLSLOT_BUFFER = 0,
    VM_LLSLOT_VAR_CELL = 1,
    VM_LLSLOT_BYTES = 2
} VmLowLevelSlotKind;

typedef struct VmLowLevelSlot {
    _Atomic int64_t* words;       /* 8-byte aligned atomic storage */
    size_t           byte_size;   /* logical byte capacity of allocation */
    size_t           word_cap;    /* number of _Atomic int64_t words */
    uint64_t         var_key;     /* variable identity for addr-of lookup */
    uint16_t         generation;  /* 1..32767; bumped on free/reset */
    uint8_t          in_use;      /* 1 = live, 0 = free */
    uint8_t          kind;        /* VmLowLevelSlotKind */
} VmLowLevelSlot;

typedef struct VmLowLevelMem {
    VmLowLevelSlot* slots;
    size_t          slot_count;
    size_t          slot_cap;
    size_t          live_count;
    size_t          total_bytes;
    uint64_t        cycle_counter;
} VmLowLevelMem;

static inline uint16_t vm_llmem_next_gen(uint16_t cur) {
    uint16_t next = (uint16_t)((cur + 1u) & VM_LLMEM_MAX_GEN);
    return next == 0 ? 1u : next;
}

/** @brief Initialize a VmLowLevelMem instance (no heap allocation yet). */
static void vm_llmem_init(VmLowLevelMem* mem) {
    if (!mem) return;
    memset(mem, 0, sizeof(*mem));
}

/**
 * @brief Reset all live allocations, freeing their backing buffers and bumping
 *        generations so previously issued handles fail with STALE_PTR.
 */
static void vm_llmem_reset(VmLowLevelMem* mem) {
    if (!mem) return;
    for (size_t i = 0; i < mem->slot_count; i++) {
        VmLowLevelSlot* s = &mem->slots[i];
        if (s->words) {
            free(s->words);
            s->words = NULL;
        }
        if (s->in_use) {
            s->generation = vm_llmem_next_gen(s->generation);
            s->in_use = 0;
        }
        s->byte_size = 0;
        s->word_cap = 0;
        s->var_key = 0;
        s->kind = VM_LLSLOT_BUFFER;
    }
    mem->live_count = 0;
    mem->total_bytes = 0;
    mem->cycle_counter = 0;
}

/** @brief Release all memory owned by VmLowLevelMem (call from vm_free). */
static void vm_llmem_destroy(VmLowLevelMem* mem) {
    if (!mem) return;
    vm_llmem_reset(mem);
    if (mem->slots) {
        free(mem->slots);
        mem->slots = NULL;
    }
    mem->slot_count = 0;
    mem->slot_cap = 0;
}

/* ── Internal Slot Resolution & Scalar Narrowing/Widening ── */

static VmLowLevelErr vm_llmem_resolve(const VmLowLevelMem* mem, uint64_t ptr,
                                      size_t access_bytes,
                                      VmLowLevelSlot** out_slot,
                                      uint32_t* out_offset) {
    if (!mem) return VM_LLMEM_ERR_INVALID_PTR;
    if (ptr == VM_LLPTR_NULL) return VM_LLMEM_ERR_NULL_PTR;
    if (vm_llptr_has_sign_bit(ptr)) return VM_LLMEM_ERR_INVALID_PTR;

    uint16_t gen = vm_llptr_gen(ptr);
    uint16_t idx = vm_llptr_slot(ptr);
    uint32_t off = vm_llptr_offset(ptr);

    if (gen == 0 || (size_t)idx >= mem->slot_count) {
        return VM_LLMEM_ERR_INVALID_PTR;
    }

    VmLowLevelSlot* slot = &mem->slots[idx];
    if (!slot->in_use || slot->generation != gen || !slot->words) {
        return VM_LLMEM_ERR_STALE_PTR;
    }

    if (access_bytes > slot->byte_size ||
        (size_t)off > slot->byte_size - access_bytes) {
        return VM_LLMEM_ERR_OUT_OF_BOUNDS;
    }

    if (out_slot) *out_slot = slot;
    if (out_offset) *out_offset = off;
    return VM_LLMEM_OK;
}

static inline uint64_t vm_llmem_type_mask(VmLowLevelType t) {
    switch (vm_llmem_type_size(t)) {
        case 1:  return 0xFFULL;
        case 2:  return 0xFFFFULL;
        case 4:  return 0xFFFFFFFFULL;
        case 8:  return 0xFFFFFFFFFFFFFFFFULL;
        default: return 0ULL;
    }
}

static inline int64_t vm_llmem_extend_scalar(uint64_t raw_bits, VmLowLevelType t) {
    switch (t) {
        case VM_LLTYPE_I8:    return (int64_t)(int8_t)(uint8_t)raw_bits;
        case VM_LLTYPE_I16:   return (int64_t)(int16_t)(uint16_t)raw_bits;
        case VM_LLTYPE_I32:   return (int64_t)(int32_t)(uint32_t)raw_bits;
        case VM_LLTYPE_U8:    return (int64_t)(uint8_t)raw_bits;
        case VM_LLTYPE_U16:   return (int64_t)(uint16_t)raw_bits;
        case VM_LLTYPE_U32:   return (int64_t)(uint32_t)raw_bits;
        case VM_LLTYPE_I64:
        case VM_LLTYPE_ISIZE:
        case VM_LLTYPE_U64:
        case VM_LLTYPE_USIZE:
        case VM_LLTYPE_PTR:   return (int64_t)raw_bits;
        default:              return 0;
    }
}

static inline uint8_t vm_llmem_read_byte_relaxed(const VmLowLevelSlot* slot,
                                                 size_t byte_index) {
    size_t word_idx = byte_index / 8;
    unsigned shift = (unsigned)((byte_index % 8) * 8);
    _Atomic int64_t* word_ptr = &slot->words[word_idx];
    uint64_t word = (uint64_t)atomic_load_explicit(word_ptr, memory_order_relaxed);
    return (uint8_t)((word >> shift) & 0xFFu);
}

static inline void vm_llmem_write_byte_relaxed(VmLowLevelSlot* slot,
                                               size_t byte_index,
                                               uint8_t byte_val) {
    size_t word_idx = byte_index / 8;
    unsigned shift = (unsigned)((byte_index % 8) * 8);
    uint64_t mask = (uint64_t)0xFFu << shift;
    uint64_t shifted = ((uint64_t)byte_val) << shift;
    _Atomic int64_t* word_ptr = &slot->words[word_idx];
    int64_t cur = atomic_load_explicit(word_ptr, memory_order_relaxed);
    for (;;) {
        uint64_t next_u = (((uint64_t)cur) & ~mask) | shifted;
        int64_t next = (int64_t)next_u;
        if (atomic_compare_exchange_weak_explicit(word_ptr, &cur, next,
                                                  memory_order_relaxed,
                                                  memory_order_relaxed)) {
            break;
        }
    }
}

/* ── Slot Allocation & Deallocation ── */

static VmLowLevelErr vm_llmem_alloc_slot(VmLowLevelMem* mem, size_t byte_size,
                                         VmLowLevelSlotKind kind,
                                         uint64_t var_key,
                                         uint64_t* out_ptr) {
    if (!mem || !out_ptr) return VM_LLMEM_ERR_OOM;
    *out_ptr = VM_LLPTR_NULL;

    if (byte_size > SIZE_MAX - 8 || (uint64_t)byte_size > VM_LLMEM_MAX_OFFSET - 8) {
        return VM_LLMEM_ERR_OOM;
    }

    /* Find a free reusable slot first. */
    size_t slot_idx = mem->slot_count;
    for (size_t i = 0; i < mem->slot_count; i++) {
        if (!mem->slots[i].in_use) {
            slot_idx = i;
            break;
        }
    }

    if (slot_idx == mem->slot_count) {
        if (mem->slot_count >= VM_LLMEM_MAX_SLOTS) {
            return VM_LLMEM_ERR_OOM;
        }
        if (mem->slot_count == mem->slot_cap) {
            size_t new_cap = mem->slot_cap == 0 ? VM_LLMEM_INIT_SLOT_CAP
                                                : mem->slot_cap * 2;
            if (new_cap > VM_LLMEM_MAX_SLOTS) new_cap = VM_LLMEM_MAX_SLOTS;
            VmLowLevelSlot* grown = (VmLowLevelSlot*)realloc(
                mem->slots, new_cap * sizeof(VmLowLevelSlot));
            if (!grown) return VM_LLMEM_ERR_OOM;
            memset(grown + mem->slot_cap, 0,
                   (new_cap - mem->slot_cap) * sizeof(VmLowLevelSlot));
            mem->slots = grown;
            mem->slot_cap = new_cap;
        }
        mem->slot_count++;
    }

    size_t alloc_bytes = byte_size == 0 ? 8 : byte_size;
    size_t word_cap = (alloc_bytes + 7) / 8;
    _Atomic int64_t* words = (_Atomic int64_t*)calloc(word_cap, sizeof(_Atomic int64_t));
    if (!words) return VM_LLMEM_ERR_OOM;
    for (size_t w = 0; w < word_cap; w++) {
        atomic_init(&words[w], 0);
    }

    VmLowLevelSlot* s = &mem->slots[slot_idx];
    s->words = words;
    s->byte_size = byte_size;
    s->word_cap = word_cap;
    s->var_key = var_key;
    s->generation = vm_llmem_next_gen(s->generation);
    s->in_use = 1;
    s->kind = (uint8_t)kind;

    mem->live_count++;
    mem->total_bytes += byte_size;

    *out_ptr = vm_llptr_pack(s->generation, (uint16_t)slot_idx, 0u);
    return VM_LLMEM_OK;
}

/** @brief Allocate a zero-initialized guest linear memory buffer. */
static VmLowLevelErr vm_llmem_alloc(VmLowLevelMem* mem, size_t byte_size,
                                    uint64_t* out_ptr) {
    return vm_llmem_alloc_slot(mem, byte_size, VM_LLSLOT_BUFFER, 0, out_ptr);
}

/**
 * @brief Allocate a guest buffer initialized with @p data[0..len-1],
 *        optionally appending a NUL terminator byte.
 */
static VmLowLevelErr vm_llmem_alloc_bytes(VmLowLevelMem* mem,
                                          const uint8_t* data, size_t len,
                                          bool nul_terminate,
                                          uint64_t* out_ptr) {
    if (len >= SIZE_MAX) {
        return VM_LLMEM_ERR_OOM;
    }
    size_t total = len + (nul_terminate ? 1u : 0u);
    VmLowLevelErr err = vm_llmem_alloc_slot(mem, total, VM_LLSLOT_BYTES, 0, out_ptr);
    if (err != VM_LLMEM_OK) return err;

    if (data && len > 0) {
        VmLowLevelSlot* slot = &mem->slots[vm_llptr_slot(*out_ptr)];
        for (size_t i = 0; i < len; i++) {
            vm_llmem_write_byte_relaxed(slot, i, data[i]);
        }
    }
    return VM_LLMEM_OK;
}

/** @brief Free a guest allocation, invalidating all existing handles to it. */
static VmLowLevelErr vm_llmem_free(VmLowLevelMem* mem, uint64_t ptr) {
    VmLowLevelSlot* slot = NULL;
    uint32_t off = 0;
    VmLowLevelErr err = vm_llmem_resolve(mem, ptr, 0, &slot, &off);
    if (err != VM_LLMEM_OK) return err;
    if (off != 0) return VM_LLMEM_ERR_INVALID_PTR;

    if (slot->words) {
        free(slot->words);
        slot->words = NULL;
    }
    if (mem->total_bytes >= slot->byte_size) {
        mem->total_bytes -= slot->byte_size;
    }
    if (mem->live_count > 0) {
        mem->live_count--;
    }
    slot->generation = vm_llmem_next_gen(slot->generation);
    slot->in_use = 0;
    slot->byte_size = 0;
    slot->word_cap = 0;
    slot->var_key = 0;
    return VM_LLMEM_OK;
}

/** @brief Validate whether @p ptr is live and has at least @p access_bytes available. */
static VmLowLevelErr vm_llmem_validate(const VmLowLevelMem* mem, uint64_t ptr,
                                       size_t access_bytes) {
    return vm_llmem_resolve(mem, ptr, access_bytes, NULL, NULL);
}

/* ── Group A: Pointer / Address Operations (7 ops) ── */

/** @brief (null-ptr) -> 0 */
static inline uint64_t vm_llmem_null_ptr(void) {
    return VM_LLPTR_NULL;
}

/**
 * @brief (addr-of var) -> stable 8-byte addressable cell for @p var_key.
 *        If a live cell already exists for @p var_key, returns its handle;
 *        otherwise allocates a new cell initialized to @p initial_val.
 */
static VmLowLevelErr vm_llmem_addr_of_var(VmLowLevelMem* mem, uint64_t var_key,
                                          int64_t initial_val,
                                          uint64_t* out_ptr) {
    if (!mem || !out_ptr) return VM_LLMEM_ERR_OOM;
    *out_ptr = VM_LLPTR_NULL;

    if (var_key != 0) {
        for (size_t i = 0; i < mem->slot_count; i++) {
            VmLowLevelSlot* s = &mem->slots[i];
            if (s->in_use && s->kind == VM_LLSLOT_VAR_CELL && s->var_key == var_key) {
                *out_ptr = vm_llptr_pack(s->generation, (uint16_t)i, 0u);
                return VM_LLMEM_OK;
            }
        }
    }

    VmLowLevelErr err = vm_llmem_alloc_slot(mem, 8, VM_LLSLOT_VAR_CELL, var_key, out_ptr);
    if (err != VM_LLMEM_OK) return err;

    VmLowLevelSlot* slot = &mem->slots[vm_llptr_slot(*out_ptr)];
    atomic_store_explicit(&slot->words[0], initial_val, memory_order_relaxed);
    return VM_LLMEM_OK;
}

/** @brief (ptr->usize p) -> integer address bits */
static inline VmLowLevelErr vm_llmem_ptr_to_usize(uint64_t ptr, uint64_t* out_usize) {
    if (!out_usize) return VM_LLMEM_ERR_INVALID_PTR;
    *out_usize = ptr;
    return VM_LLMEM_OK;
}

/** @brief (usize->ptr u) -> pointer handle (validated on dereference) */
static inline VmLowLevelErr vm_llmem_usize_to_ptr(uint64_t addr, uint64_t* out_ptr) {
    if (!out_ptr) return VM_LLMEM_ERR_INVALID_PTR;
    *out_ptr = addr;
    return VM_LLMEM_OK;
}

/** @brief (ptr-add base offset) -> byte-offset pointer handle */
static VmLowLevelErr vm_llmem_ptr_add(uint64_t base_ptr, int64_t byte_offset,
                                      uint64_t* out_ptr) {
    if (!out_ptr) return VM_LLMEM_ERR_INVALID_PTR;
    *out_ptr = VM_LLPTR_NULL;

    if (base_ptr == VM_LLPTR_NULL) {
        if (byte_offset == 0) {
            *out_ptr = VM_LLPTR_NULL;
            return VM_LLMEM_OK;
        }
        return VM_LLMEM_ERR_NULL_PTR;
    }
    if (vm_llptr_has_sign_bit(base_ptr)) {
        return VM_LLMEM_ERR_INVALID_PTR;
    }

    uint16_t gen = vm_llptr_gen(base_ptr);
    uint16_t slot = vm_llptr_slot(base_ptr);
    uint64_t off = (uint64_t)vm_llptr_offset(base_ptr);

    if (gen == 0) return VM_LLMEM_ERR_INVALID_PTR;

    uint64_t new_off = 0;
    if (byte_offset >= 0) {
        uint64_t delta = (uint64_t)byte_offset;
        if (delta > VM_LLMEM_MAX_OFFSET - off) {
            return VM_LLMEM_ERR_OUT_OF_BOUNDS;
        }
        new_off = off + delta;
    } else {
        uint64_t mag = (uint64_t)(-(byte_offset + 1)) + 1u;
        if (mag > off) {
            return VM_LLMEM_ERR_OUT_OF_BOUNDS;
        }
        new_off = off - mag;
    }

    *out_ptr = vm_llptr_pack(gen, slot, (uint32_t)new_off);
    return VM_LLMEM_OK;
}

/**
 * @brief (ptr->string p) -> copy NUL-terminated guest bytes into a newly
 *        malloc'd C string (caller frees *out_str). Null pointer yields "".
 */
static VmLowLevelErr vm_llmem_ptr_to_string(const VmLowLevelMem* mem,
                                            uint64_t ptr,
                                            char** out_str,
                                            size_t* out_len) {
    if (!out_str || !out_len) return VM_LLMEM_ERR_INVALID_PTR;
    *out_str = NULL;
    *out_len = 0;

    if (ptr == VM_LLPTR_NULL) {
        char* empty = (char*)malloc(1);
        if (!empty) return VM_LLMEM_ERR_OOM;
        empty[0] = '\0';
        *out_str = empty;
        *out_len = 0;
        return VM_LLMEM_OK;
    }

    VmLowLevelSlot* slot = NULL;
    uint32_t off = 0;
    VmLowLevelErr err = vm_llmem_resolve(mem, ptr, 0, &slot, &off);
    if (err != VM_LLMEM_OK) return err;

    size_t max_avail = slot->byte_size - (size_t)off;
    size_t len = 0;
    while (len < max_avail) {
        if (vm_llmem_read_byte_relaxed(slot, (size_t)off + len) == 0) {
            break;
        }
        len++;
    }

    char* buf = (char*)malloc(len + 1);
    if (!buf) return VM_LLMEM_ERR_OOM;
    for (size_t i = 0; i < len; i++) {
        buf[i] = (char)vm_llmem_read_byte_relaxed(slot, (size_t)off + i);
    }
    buf[len] = '\0';
    *out_str = buf;
    *out_len = len;
    return VM_LLMEM_OK;
}

/**
 * @brief (ptr->string-n p n) -> copy exact @p length bytes (preserving embedded
 *        NULs) into a newly malloc'd buffer with trailing NUL. Rejects negative
 *        lengths with VM_LLMEM_ERR_NEGATIVE_LENGTH. Null ptr or length 0 yields "".
 */
static VmLowLevelErr vm_llmem_ptr_to_string_n(const VmLowLevelMem* mem,
                                              uint64_t ptr,
                                              int64_t length,
                                              char** out_str,
                                              size_t* out_len) {
    if (!out_str || !out_len) return VM_LLMEM_ERR_INVALID_PTR;
    *out_str = NULL;
    *out_len = 0;

    if (length < 0) {
        return VM_LLMEM_ERR_NEGATIVE_LENGTH;
    }
    if (ptr == VM_LLPTR_NULL || length == 0) {
        char* empty = (char*)malloc(1);
        if (!empty) return VM_LLMEM_ERR_OOM;
        empty[0] = '\0';
        *out_str = empty;
        *out_len = 0;
        return VM_LLMEM_OK;
    }

    if ((uint64_t)length >= (uint64_t)SIZE_MAX) {
        return VM_LLMEM_ERR_OUT_OF_BOUNDS;
    }
    size_t n = (size_t)length;
    VmLowLevelSlot* slot = NULL;
    uint32_t off = 0;
    VmLowLevelErr err = vm_llmem_resolve(mem, ptr, n, &slot, &off);
    if (err != VM_LLMEM_OK) return err;

    if (n >= SIZE_MAX) {
        return VM_LLMEM_ERR_OOM;
    }
    char* buf = (char*)malloc(n + 1);
    if (!buf) return VM_LLMEM_ERR_OOM;
    for (size_t i = 0; i < n; i++) {
        buf[i] = (char)vm_llmem_read_byte_relaxed(slot, (size_t)off + i);
    }
    buf[n] = '\0';
    *out_str = buf;
    *out_len = n;
    return VM_LLMEM_OK;
}

/* ── Group B: Volatile Operations (2 ops) ── */

/** @brief (volatile-load type ptr) */
static VmLowLevelErr vm_llmem_volatile_load(const VmLowLevelMem* mem,
                                            VmLowLevelType type,
                                            uint64_t ptr,
                                            int64_t* out_val) {
    if (!out_val) return VM_LLMEM_ERR_INVALID_PTR;
    *out_val = 0;
    if (!vm_llmem_type_is_memory_scalar(type)) return VM_LLMEM_ERR_INVALID_TYPE;

    size_t sz = vm_llmem_type_size(type);
    VmLowLevelSlot* slot = NULL;
    uint32_t off = 0;
    VmLowLevelErr err = vm_llmem_resolve(mem, ptr, sz, &slot, &off);
    if (err != VM_LLMEM_OK) return err;

    atomic_signal_fence(memory_order_seq_cst);
    uint64_t raw = 0;
    if ((off % sz) == 0) {
        size_t word_idx = (size_t)off / 8;
        unsigned shift = (unsigned)((off % 8) * 8);
        uint64_t word = (uint64_t)atomic_load_explicit(&slot->words[word_idx],
                                                       memory_order_relaxed);
        raw = (word >> shift) & vm_llmem_type_mask(type);
    } else {
        for (size_t i = 0; i < sz; i++) {
            raw |= ((uint64_t)vm_llmem_read_byte_relaxed(slot, (size_t)off + i)) << (i * 8);
        }
    }
    atomic_signal_fence(memory_order_seq_cst);

    *out_val = vm_llmem_extend_scalar(raw, type);
    return VM_LLMEM_OK;
}

/** @brief (volatile-store! type ptr value) */
static VmLowLevelErr vm_llmem_volatile_store(VmLowLevelMem* mem,
                                             VmLowLevelType type,
                                             uint64_t ptr,
                                             int64_t value) {
    if (!vm_llmem_type_is_memory_scalar(type)) return VM_LLMEM_ERR_INVALID_TYPE;

    size_t sz = vm_llmem_type_size(type);
    VmLowLevelSlot* slot = NULL;
    uint32_t off = 0;
    VmLowLevelErr err = vm_llmem_resolve(mem, ptr, sz, &slot, &off);
    if (err != VM_LLMEM_OK) return err;

    atomic_signal_fence(memory_order_seq_cst);
    if (sz == 8 && (off % 8) == 0) {
        size_t word_idx = (size_t)off / 8;
        atomic_store_explicit(&slot->words[word_idx], value, memory_order_relaxed);
    } else if ((off % sz) == 0) {
        size_t word_idx = (size_t)off / 8;
        unsigned shift = (unsigned)((off % 8) * 8);
        uint64_t field_mask = vm_llmem_type_mask(type);
        uint64_t word_mask = field_mask << shift;
        uint64_t shifted = (((uint64_t)value) & field_mask) << shift;
        _Atomic int64_t* word_ptr = &slot->words[word_idx];
        int64_t cur = atomic_load_explicit(word_ptr, memory_order_relaxed);
        for (;;) {
            int64_t next = (int64_t)((((uint64_t)cur) & ~word_mask) | shifted);
            if (atomic_compare_exchange_weak_explicit(word_ptr, &cur, next,
                                                      memory_order_relaxed,
                                                      memory_order_relaxed)) {
                break;
            }
        }
    } else {
        uint64_t uval = (uint64_t)value;
        for (size_t i = 0; i < sz; i++) {
            vm_llmem_write_byte_relaxed(slot, (size_t)off + i,
                                        (uint8_t)((uval >> (i * 8)) & 0xFFu));
        }
    }
    atomic_signal_fence(memory_order_seq_cst);
    return VM_LLMEM_OK;
}

/* ── Group C: Atomic Operations (9 ops) ── */

/** @brief (atomic-load type ptr ordering) */
static VmLowLevelErr vm_llmem_atomic_load(const VmLowLevelMem* mem,
                                          VmLowLevelType type,
                                          uint64_t ptr,
                                          VmMemoryOrder order,
                                          int64_t* out_val) {
    if (!out_val) return VM_LLMEM_ERR_INVALID_PTR;
    *out_val = 0;
    if (!vm_llmem_type_is_memory_scalar(type)) return VM_LLMEM_ERR_INVALID_TYPE;
    if (!vm_llmem_order_valid_for_load(order)) return VM_LLMEM_ERR_INVALID_ORDER;

    size_t sz = vm_llmem_type_size(type);
    VmLowLevelSlot* slot = NULL;
    uint32_t off = 0;
    VmLowLevelErr err = vm_llmem_resolve(mem, ptr, sz, &slot, &off);
    if (err != VM_LLMEM_OK) return err;
    if ((off % sz) != 0) return VM_LLMEM_ERR_UNALIGNED;

    size_t word_idx = (size_t)off / 8;
    unsigned shift = (unsigned)((off % 8) * 8);
    memory_order c11_ord = vm_llmem_to_c11_order(order);
    uint64_t word = (uint64_t)atomic_load_explicit(&slot->words[word_idx], c11_ord);
    uint64_t raw = (word >> shift) & vm_llmem_type_mask(type);
    *out_val = vm_llmem_extend_scalar(raw, type);
    return VM_LLMEM_OK;
}

/** @brief (atomic-store! type ptr value ordering) */
static VmLowLevelErr vm_llmem_atomic_store(VmLowLevelMem* mem,
                                           VmLowLevelType type,
                                           uint64_t ptr,
                                           int64_t value,
                                           VmMemoryOrder order) {
    if (!vm_llmem_type_is_memory_scalar(type)) return VM_LLMEM_ERR_INVALID_TYPE;
    if (!vm_llmem_order_valid_for_store(order)) return VM_LLMEM_ERR_INVALID_ORDER;

    size_t sz = vm_llmem_type_size(type);
    VmLowLevelSlot* slot = NULL;
    uint32_t off = 0;
    VmLowLevelErr err = vm_llmem_resolve(mem, ptr, sz, &slot, &off);
    if (err != VM_LLMEM_OK) return err;
    if ((off % sz) != 0) return VM_LLMEM_ERR_UNALIGNED;

    size_t word_idx = (size_t)off / 8;
    memory_order c11_ord = vm_llmem_to_c11_order(order);

    if (sz == 8) {
        atomic_store_explicit(&slot->words[word_idx], value, c11_ord);
        return VM_LLMEM_OK;
    }

    unsigned shift = (unsigned)((off % 8) * 8);
    uint64_t field_mask = vm_llmem_type_mask(type);
    uint64_t word_mask = field_mask << shift;
    uint64_t shifted = (((uint64_t)value) & field_mask) << shift;
    _Atomic int64_t* word_ptr = &slot->words[word_idx];

    int64_t cur = atomic_load_explicit(word_ptr, memory_order_relaxed);
    for (;;) {
        int64_t next = (int64_t)((((uint64_t)cur) & ~word_mask) | shifted);
        if (atomic_compare_exchange_weak_explicit(word_ptr, &cur, next,
                                                  c11_ord,
                                                  memory_order_relaxed)) {
            break;
        }
    }
    return VM_LLMEM_OK;
}

/** @brief (atomic-exchange! type ptr value ordering) -> previous value */
static VmLowLevelErr vm_llmem_atomic_exchange(VmLowLevelMem* mem,
                                              VmLowLevelType type,
                                              uint64_t ptr,
                                              int64_t value,
                                              VmMemoryOrder order,
                                              int64_t* out_prev) {
    if (!out_prev) return VM_LLMEM_ERR_INVALID_PTR;
    *out_prev = 0;
    if (!vm_llmem_type_is_memory_scalar(type)) return VM_LLMEM_ERR_INVALID_TYPE;
    if (!vm_llmem_order_valid_for_rmw(order)) return VM_LLMEM_ERR_INVALID_ORDER;

    size_t sz = vm_llmem_type_size(type);
    VmLowLevelSlot* slot = NULL;
    uint32_t off = 0;
    VmLowLevelErr err = vm_llmem_resolve(mem, ptr, sz, &slot, &off);
    if (err != VM_LLMEM_OK) return err;
    if ((off % sz) != 0) return VM_LLMEM_ERR_UNALIGNED;

    size_t word_idx = (size_t)off / 8;
    memory_order c11_ord = vm_llmem_to_c11_order(order);

    if (sz == 8) {
        *out_prev = atomic_exchange_explicit(&slot->words[word_idx], value, c11_ord);
        return VM_LLMEM_OK;
    }

    unsigned shift = (unsigned)((off % 8) * 8);
    uint64_t field_mask = vm_llmem_type_mask(type);
    uint64_t word_mask = field_mask << shift;
    uint64_t shifted = (((uint64_t)value) & field_mask) << shift;
    _Atomic int64_t* word_ptr = &slot->words[word_idx];

    int64_t cur = atomic_load_explicit(word_ptr, memory_order_relaxed);
    for (;;) {
        uint64_t old_field = (((uint64_t)cur) >> shift) & field_mask;
        int64_t next = (int64_t)((((uint64_t)cur) & ~word_mask) | shifted);
        if (atomic_compare_exchange_weak_explicit(word_ptr, &cur, next,
                                                  c11_ord,
                                                  memory_order_relaxed)) {
            *out_prev = vm_llmem_extend_scalar(old_field, type);
            return VM_LLMEM_OK;
        }
    }
}

/**
 * @brief (atomic-compare-exchange! type ptr expected desired succ fail)
 *        Returns the observed prior value in @p out_observed (matching LLVM's
 *        cmpxchg extractvalue 0). Optionally reports success in @p out_exchanged.
 */
static VmLowLevelErr vm_llmem_atomic_compare_exchange(VmLowLevelMem* mem,
                                                      VmLowLevelType type,
                                                      uint64_t ptr,
                                                      int64_t expected,
                                                      int64_t desired,
                                                      VmMemoryOrder success_order,
                                                      VmMemoryOrder failure_order,
                                                      int64_t* out_observed,
                                                      bool* out_exchanged) {
    if (!out_observed) return VM_LLMEM_ERR_INVALID_PTR;
    *out_observed = 0;
    if (out_exchanged) *out_exchanged = false;

    if (!vm_llmem_type_is_memory_scalar(type)) return VM_LLMEM_ERR_INVALID_TYPE;
    if (!vm_llmem_order_valid_for_rmw(success_order)) return VM_LLMEM_ERR_INVALID_ORDER;
    if (!vm_llmem_cmpxchg_failure_order_allowed(success_order, failure_order)) {
        return VM_LLMEM_ERR_INVALID_ORDER;
    }

    size_t sz = vm_llmem_type_size(type);
    VmLowLevelSlot* slot = NULL;
    uint32_t off = 0;
    VmLowLevelErr err = vm_llmem_resolve(mem, ptr, sz, &slot, &off);
    if (err != VM_LLMEM_OK) return err;
    if ((off % sz) != 0) return VM_LLMEM_ERR_UNALIGNED;

    size_t word_idx = (size_t)off / 8;
    memory_order c11_succ = vm_llmem_to_c11_order(success_order);
    memory_order c11_fail = vm_llmem_to_c11_order(failure_order);

    if (sz == 8) {
        int64_t exp_copy = expected;
        bool ok = atomic_compare_exchange_strong_explicit(
            &slot->words[word_idx], &exp_copy, desired, c11_succ, c11_fail);
        *out_observed = exp_copy;
        if (out_exchanged) *out_exchanged = ok;
        return VM_LLMEM_OK;
    }

    unsigned shift = (unsigned)((off % 8) * 8);
    uint64_t field_mask = vm_llmem_type_mask(type);
    uint64_t word_mask = field_mask << shift;
    uint64_t exp_field = ((uint64_t)expected) & field_mask;
    uint64_t des_shifted = (((uint64_t)desired) & field_mask) << shift;
    _Atomic int64_t* word_ptr = &slot->words[word_idx];

    int64_t cur = atomic_load_explicit(word_ptr, c11_fail);
    for (;;) {
        uint64_t cur_field = (((uint64_t)cur) >> shift) & field_mask;
        if (cur_field != exp_field) {
            *out_observed = vm_llmem_extend_scalar(cur_field, type);
            if (out_exchanged) *out_exchanged = false;
            return VM_LLMEM_OK;
        }
        int64_t next = (int64_t)((((uint64_t)cur) & ~word_mask) | des_shifted);
        if (atomic_compare_exchange_weak_explicit(word_ptr, &cur, next,
                                                  c11_succ, c11_fail)) {
            *out_observed = vm_llmem_extend_scalar(cur_field, type);
            if (out_exchanged) *out_exchanged = true;
            return VM_LLMEM_OK;
        }
    }
}

typedef enum VmAtomicRmwOp {
    VM_RMW_ADD = 0,
    VM_RMW_SUB,
    VM_RMW_AND,
    VM_RMW_OR,
    VM_RMW_XOR
} VmAtomicRmwOp;

static VmLowLevelErr vm_llmem_atomic_fetch_op(VmLowLevelMem* mem,
                                              VmAtomicRmwOp op,
                                              VmLowLevelType type,
                                              uint64_t ptr,
                                              int64_t operand,
                                              VmMemoryOrder order,
                                              int64_t* out_prev) {
    if (!out_prev) return VM_LLMEM_ERR_INVALID_PTR;
    *out_prev = 0;
    /* LLVM backend rejects pointer and null types for atomic-fetch-{add,sub,and,or,xor}! */
    if (!vm_llmem_type_is_integer(type)) return VM_LLMEM_ERR_INVALID_TYPE;
    if (!vm_llmem_order_valid_for_rmw(order)) return VM_LLMEM_ERR_INVALID_ORDER;

    size_t sz = vm_llmem_type_size(type);
    VmLowLevelSlot* slot = NULL;
    uint32_t off = 0;
    VmLowLevelErr err = vm_llmem_resolve(mem, ptr, sz, &slot, &off);
    if (err != VM_LLMEM_OK) return err;
    if ((off % sz) != 0) return VM_LLMEM_ERR_UNALIGNED;

    size_t word_idx = (size_t)off / 8;
    memory_order c11_ord = vm_llmem_to_c11_order(order);

    if (sz == 8) {
        _Atomic int64_t* cell = &slot->words[word_idx];
        switch (op) {
            case VM_RMW_ADD:
                *out_prev = atomic_fetch_add_explicit(cell, operand, c11_ord);
                break;
            case VM_RMW_SUB:
                *out_prev = atomic_fetch_sub_explicit(cell, operand, c11_ord);
                break;
            case VM_RMW_AND:
                *out_prev = atomic_fetch_and_explicit(cell, operand, c11_ord);
                break;
            case VM_RMW_OR:
                *out_prev = atomic_fetch_or_explicit(cell, operand, c11_ord);
                break;
            case VM_RMW_XOR:
                *out_prev = atomic_fetch_xor_explicit(cell, operand, c11_ord);
                break;
        }
        return VM_LLMEM_OK;
    }

    unsigned shift = (unsigned)((off % 8) * 8);
    uint64_t field_mask = vm_llmem_type_mask(type);
    uint64_t word_mask = field_mask << shift;
    uint64_t op_bits = ((uint64_t)operand) & field_mask;
    _Atomic int64_t* word_ptr = &slot->words[word_idx];

    int64_t cur = atomic_load_explicit(word_ptr, memory_order_relaxed);
    for (;;) {
        uint64_t old_field = (((uint64_t)cur) >> shift) & field_mask;
        uint64_t new_field = old_field;
        switch (op) {
            case VM_RMW_ADD: new_field = (old_field + op_bits) & field_mask; break;
            case VM_RMW_SUB: new_field = (old_field - op_bits) & field_mask; break;
            case VM_RMW_AND: new_field = (old_field & op_bits) & field_mask; break;
            case VM_RMW_OR:  new_field = (old_field | op_bits) & field_mask; break;
            case VM_RMW_XOR: new_field = (old_field ^ op_bits) & field_mask; break;
        }
        int64_t next = (int64_t)((((uint64_t)cur) & ~word_mask) | (new_field << shift));
        if (atomic_compare_exchange_weak_explicit(word_ptr, &cur, next,
                                                  c11_ord,
                                                  memory_order_relaxed)) {
            *out_prev = vm_llmem_extend_scalar(old_field, type);
            return VM_LLMEM_OK;
        }
    }
}

/** @brief (atomic-fetch-add! type ptr delta ordering) -> previous value */
static inline VmLowLevelErr vm_llmem_atomic_fetch_add(VmLowLevelMem* mem,
                                                      VmLowLevelType type,
                                                      uint64_t ptr,
                                                      int64_t delta,
                                                      VmMemoryOrder order,
                                                      int64_t* out_prev) {
    return vm_llmem_atomic_fetch_op(mem, VM_RMW_ADD, type, ptr, delta, order, out_prev);
}

/** @brief (atomic-fetch-sub! type ptr delta ordering) -> previous value */
static inline VmLowLevelErr vm_llmem_atomic_fetch_sub(VmLowLevelMem* mem,
                                                      VmLowLevelType type,
                                                      uint64_t ptr,
                                                      int64_t delta,
                                                      VmMemoryOrder order,
                                                      int64_t* out_prev) {
    return vm_llmem_atomic_fetch_op(mem, VM_RMW_SUB, type, ptr, delta, order, out_prev);
}

/** @brief (atomic-fetch-and! type ptr mask ordering) -> previous value */
static inline VmLowLevelErr vm_llmem_atomic_fetch_and(VmLowLevelMem* mem,
                                                      VmLowLevelType type,
                                                      uint64_t ptr,
                                                      int64_t mask,
                                                      VmMemoryOrder order,
                                                      int64_t* out_prev) {
    return vm_llmem_atomic_fetch_op(mem, VM_RMW_AND, type, ptr, mask, order, out_prev);
}

/** @brief (atomic-fetch-or! type ptr mask ordering) -> previous value */
static inline VmLowLevelErr vm_llmem_atomic_fetch_or(VmLowLevelMem* mem,
                                                     VmLowLevelType type,
                                                     uint64_t ptr,
                                                     int64_t mask,
                                                     VmMemoryOrder order,
                                                     int64_t* out_prev) {
    return vm_llmem_atomic_fetch_op(mem, VM_RMW_OR, type, ptr, mask, order, out_prev);
}

/** @brief (atomic-fetch-xor! type ptr mask ordering) -> previous value */
static inline VmLowLevelErr vm_llmem_atomic_fetch_xor(VmLowLevelMem* mem,
                                                      VmLowLevelType type,
                                                      uint64_t ptr,
                                                      int64_t mask,
                                                      VmMemoryOrder order,
                                                      int64_t* out_prev) {
    return vm_llmem_atomic_fetch_op(mem, VM_RMW_XOR, type, ptr, mask, order, out_prev);
}

/* ── Group D: Fence Operations (2 ops) ── */

/** @brief (compiler-fence ordering) */
static VmLowLevelErr vm_llmem_compiler_fence(VmMemoryOrder order) {
    if (!vm_llmem_order_valid_for_fence(order)) {
        return VM_LLMEM_ERR_INVALID_ORDER;
    }
    atomic_signal_fence(vm_llmem_to_c11_order(order));
    return VM_LLMEM_OK;
}

/** @brief (memory-fence ordering) */
static VmLowLevelErr vm_llmem_memory_fence(VmMemoryOrder order) {
    if (!vm_llmem_order_valid_for_fence(order)) {
        return VM_LLMEM_ERR_INVALID_ORDER;
    }
    atomic_thread_fence(vm_llmem_to_c11_order(order));
    return VM_LLMEM_OK;
}

/* ── Group E: Target Intrinsic (1 op) ── */

static uint64_t vm_llmem_bswap_u(uint64_t x, size_t bytes) {
    switch (bytes) {
        case 2:
            return ((x & 0x00FFULL) << 8) | ((x & 0xFF00ULL) >> 8);
        case 4:
            return ((x & 0x000000FFULL) << 24) |
                   ((x & 0x0000FF00ULL) << 8)  |
                   ((x & 0x00FF0000ULL) >> 8)  |
                   ((x & 0xFF000000ULL) >> 24);
        case 8:
            return ((x & 0x00000000000000FFULL) << 56) |
                   ((x & 0x000000000000FF00ULL) << 40) |
                   ((x & 0x0000000000FF0000ULL) << 24) |
                   ((x & 0x00000000FF000000ULL) << 8)  |
                   ((x & 0x000000FF00000000ULL) >> 8)  |
                   ((x & 0x0000FF0000000000ULL) >> 24) |
                   ((x & 0x00FF000000000000ULL) >> 40) |
                   ((x & 0xFF00000000000000ULL) >> 56);
        default:
            return x;
    }
}

static uint64_t vm_llmem_bitreverse_u(uint64_t x, unsigned bits) {
    uint64_t out = 0;
    for (unsigned i = 0; i < bits; i++) {
        out = (out << 1) | ((x >> i) & 1ULL);
    }
    return out;
}

static unsigned vm_llmem_ctpop_u(uint64_t x, unsigned bits) {
    unsigned count = 0;
    for (unsigned i = 0; i < bits; i++) {
        count += (unsigned)((x >> i) & 1ULL);
    }
    return count;
}

static unsigned vm_llmem_ctlz_u(uint64_t x, unsigned bits) {
    unsigned count = 0;
    for (unsigned i = bits; i > 0; i--) {
        if ((x >> (i - 1)) & 1ULL) break;
        count++;
    }
    return count;
}

static unsigned vm_llmem_cttz_u(uint64_t x, unsigned bits) {
    unsigned count = 0;
    for (unsigned i = 0; i < bits; i++) {
        if ((x >> i) & 1ULL) break;
        count++;
    }
    return count;
}

/**
 * @brief (target-intrinsic ret-type "llvm.<name>" [arg-type arg-val]...)
 *
 * Portable, fail-closed software implementation of standard LLVM intrinsics
 * used in Eshkol low-level code. Unknown intrinsics or mismatched signatures
 * fail closed with VM_LLMEM_ERR_UNKNOWN_INTRINSIC / VM_LLMEM_ERR_TYPE_MISMATCH.
 */
static VmLowLevelErr vm_llmem_target_intrinsic(VmLowLevelMem* mem,
                                               VmLowLevelType ret_type,
                                               const char* intrinsic_name,
                                               size_t num_args,
                                               const VmLowLevelType* arg_types,
                                               const int64_t* arg_vals,
                                               int64_t* out_val) {
    if (!intrinsic_name || !out_val) return VM_LLMEM_ERR_INVALID_TYPE;
    *out_val = 0;

    if (ret_type == VM_LLTYPE_INVALID) return VM_LLMEM_ERR_INVALID_TYPE;
    if (num_args > 0 && (!arg_types || !arg_vals)) return VM_LLMEM_ERR_ARITY;
    for (size_t i = 0; i < num_args; i++) {
        if (!vm_llmem_type_is_memory_scalar(arg_types[i])) {
            return VM_LLMEM_ERR_INVALID_TYPE;
        }
    }

    /* Normalize optional LLVM overloaded type suffix (e.g. "llvm.ctpop.i64" -> "llvm.ctpop") */
    char base_name_buf[128];
    if (strncmp(intrinsic_name, "llvm.", 5) == 0) {
        const char* second_dot = strchr(intrinsic_name + 5, '.');
        if (second_dot && (size_t)(second_dot - intrinsic_name) < sizeof(base_name_buf)) {
            size_t blen = (size_t)(second_dot - intrinsic_name);
            memcpy(base_name_buf, intrinsic_name, blen);
            base_name_buf[blen] = '\0';
            intrinsic_name = base_name_buf;
        }
    }

    /* Zero-argument void/null intrinsics */
    if (strcmp(intrinsic_name, "llvm.trap") == 0) {
        if (num_args != 0) return VM_LLMEM_ERR_ARITY;
        if (ret_type != VM_LLTYPE_NULL) return VM_LLMEM_ERR_TYPE_MISMATCH;
        return VM_LLMEM_ERR_TRAP;
    }
    if (strcmp(intrinsic_name, "llvm.debugtrap") == 0 ||
        strcmp(intrinsic_name, "llvm.donothing") == 0) {
        if (num_args != 0) return VM_LLMEM_ERR_ARITY;
        if (ret_type != VM_LLTYPE_NULL) return VM_LLMEM_ERR_TYPE_MISMATCH;
        return VM_LLMEM_OK;
    }

    /* Cycle counter */
    if (strcmp(intrinsic_name, "llvm.readcyclecounter") == 0) {
        if (num_args != 0) return VM_LLMEM_ERR_ARITY;
        if (!vm_llmem_type_is_integer(ret_type) || vm_llmem_type_size(ret_type) != 8) {
            return VM_LLMEM_ERR_TYPE_MISMATCH;
        }
        uint64_t c = mem ? ++mem->cycle_counter : 0;
        *out_val = (int64_t)c;
        return VM_LLMEM_OK;
    }

    /* Frame / return address intrinsics (safe null in VM) */
    if (strcmp(intrinsic_name, "llvm.frameaddress") == 0 ||
        strcmp(intrinsic_name, "llvm.returnaddress") == 0) {
        if (num_args != 1) return VM_LLMEM_ERR_ARITY;
        if (ret_type != VM_LLTYPE_PTR ||
            !vm_llmem_type_is_integer(arg_types[0]) ||
            vm_llmem_type_size(arg_types[0]) != 4) {
            return VM_LLMEM_ERR_TYPE_MISMATCH;
        }
        *out_val = (int64_t)VM_LLPTR_NULL;
        return VM_LLMEM_OK;
    }

    /* llvm.assume / llvm.prefetch (no-ops in VM) */
    if (strcmp(intrinsic_name, "llvm.assume") == 0) {
        if (num_args != 1) return VM_LLMEM_ERR_ARITY;
        if (ret_type != VM_LLTYPE_NULL || !vm_llmem_type_is_integer(arg_types[0])) {
            return VM_LLMEM_ERR_TYPE_MISMATCH;
        }
        return VM_LLMEM_OK;
    }
    if (strcmp(intrinsic_name, "llvm.prefetch") == 0) {
        if (num_args != 4) return VM_LLMEM_ERR_ARITY;
        if (ret_type != VM_LLTYPE_NULL || arg_types[0] != VM_LLTYPE_PTR) {
            return VM_LLMEM_ERR_TYPE_MISMATCH;
        }
        return VM_LLMEM_OK;
    }

    /* llvm.bswap: 16/32/64-bit integer byte swap */
    if (strcmp(intrinsic_name, "llvm.bswap") == 0) {
        if (num_args != 1) return VM_LLMEM_ERR_ARITY;
        size_t sz = vm_llmem_type_size(ret_type);
        if (!vm_llmem_type_is_integer(ret_type) ||
            !vm_llmem_type_is_integer(arg_types[0]) ||
            vm_llmem_type_size(arg_types[0]) != sz ||
            (sz != 2 && sz != 4 && sz != 8)) {
            return VM_LLMEM_ERR_TYPE_MISMATCH;
        }
        uint64_t masked = ((uint64_t)arg_vals[0]) & vm_llmem_type_mask(ret_type);
        *out_val = vm_llmem_extend_scalar(vm_llmem_bswap_u(masked, sz), ret_type);
        return VM_LLMEM_OK;
    }

    /* llvm.bitreverse / llvm.ctpop */
    if (strcmp(intrinsic_name, "llvm.bitreverse") == 0 ||
        strcmp(intrinsic_name, "llvm.ctpop") == 0) {
        if (num_args != 1) return VM_LLMEM_ERR_ARITY;
        size_t sz = vm_llmem_type_size(ret_type);
        if (!vm_llmem_type_is_integer(ret_type) ||
            !vm_llmem_type_is_integer(arg_types[0]) ||
            vm_llmem_type_size(arg_types[0]) != sz) {
            return VM_LLMEM_ERR_TYPE_MISMATCH;
        }
        unsigned bits = (unsigned)(sz * 8);
        uint64_t masked = ((uint64_t)arg_vals[0]) & vm_llmem_type_mask(ret_type);
        uint64_t res = (intrinsic_name[5] == 'b')
                           ? vm_llmem_bitreverse_u(masked, bits)
                           : (uint64_t)vm_llmem_ctpop_u(masked, bits);
        *out_val = vm_llmem_extend_scalar(res, ret_type);
        return VM_LLMEM_OK;
    }

    /* llvm.ctlz / llvm.cttz */
    if (strcmp(intrinsic_name, "llvm.ctlz") == 0 ||
        strcmp(intrinsic_name, "llvm.cttz") == 0) {
        if (num_args != 2) return VM_LLMEM_ERR_ARITY;
        size_t sz = vm_llmem_type_size(ret_type);
        if (!vm_llmem_type_is_integer(ret_type) ||
            !vm_llmem_type_is_integer(arg_types[0]) ||
            vm_llmem_type_size(arg_types[0]) != sz ||
            !vm_llmem_type_is_integer(arg_types[1])) {
            return VM_LLMEM_ERR_TYPE_MISMATCH;
        }
        unsigned bits = (unsigned)(sz * 8);
        uint64_t masked = ((uint64_t)arg_vals[0]) & vm_llmem_type_mask(ret_type);
        uint64_t res = (intrinsic_name[7] == 'l')
                           ? (uint64_t)vm_llmem_ctlz_u(masked, bits)
                           : (uint64_t)vm_llmem_cttz_u(masked, bits);
        *out_val = vm_llmem_extend_scalar(res, ret_type);
        return VM_LLMEM_OK;
    }

    /* llvm.abs */
    if (strcmp(intrinsic_name, "llvm.abs") == 0) {
        if (num_args != 2) return VM_LLMEM_ERR_ARITY;
        size_t sz = vm_llmem_type_size(ret_type);
        if (!vm_llmem_type_is_integer(ret_type) ||
            !vm_llmem_type_is_integer(arg_types[0]) ||
            vm_llmem_type_size(arg_types[0]) != sz ||
            !vm_llmem_type_is_integer(arg_types[1])) {
            return VM_LLMEM_ERR_TYPE_MISMATCH;
        }
        /* Compute signed magnitude in unsigned two's complement to avoid UB on INT_MIN */
        uint64_t mask = vm_llmem_type_mask(ret_type);
        uint64_t sign_bit = 1ULL << (sz * 8 - 1);
        uint64_t v = ((uint64_t)arg_vals[0]) & mask;
        if (v & sign_bit) {
            v = ((~v) + 1ULL) & mask;
        }
        *out_val = vm_llmem_extend_scalar(v, ret_type);
        return VM_LLMEM_OK;
    }

    /* llvm.expect */
    if (strcmp(intrinsic_name, "llvm.expect") == 0) {
        if (num_args != 2) return VM_LLMEM_ERR_ARITY;
        size_t sz = vm_llmem_type_size(ret_type);
        if (!vm_llmem_type_is_integer(ret_type) ||
            !vm_llmem_type_is_integer(arg_types[0]) ||
            !vm_llmem_type_is_integer(arg_types[1]) ||
            vm_llmem_type_size(arg_types[0]) != sz ||
            vm_llmem_type_size(arg_types[1]) != sz) {
            return VM_LLMEM_ERR_TYPE_MISMATCH;
        }
        *out_val = vm_llmem_extend_scalar((uint64_t)arg_vals[0], ret_type);
        return VM_LLMEM_OK;
    }

    /* llvm.smax / llvm.smin / llvm.umax / llvm.umin */
    if (strcmp(intrinsic_name, "llvm.smax") == 0 ||
        strcmp(intrinsic_name, "llvm.smin") == 0 ||
        strcmp(intrinsic_name, "llvm.umax") == 0 ||
        strcmp(intrinsic_name, "llvm.umin") == 0) {
        if (num_args != 2) return VM_LLMEM_ERR_ARITY;
        size_t sz = vm_llmem_type_size(ret_type);
        if (!vm_llmem_type_is_integer(ret_type) ||
            !vm_llmem_type_is_integer(arg_types[0]) ||
            !vm_llmem_type_is_integer(arg_types[1]) ||
            vm_llmem_type_size(arg_types[0]) != sz ||
            vm_llmem_type_size(arg_types[1]) != sz) {
            return VM_LLMEM_ERR_TYPE_MISMATCH;
        }
        uint64_t mask = vm_llmem_type_mask(ret_type);
        bool is_signed = (intrinsic_name[5] == 's');
        bool is_max = (intrinsic_name[7] == 'a');
        uint64_t res = 0;
        if (is_signed) {
            VmLowLevelType signed_t = (sz == 1) ? VM_LLTYPE_I8
                                    : (sz == 2) ? VM_LLTYPE_I16
                                    : (sz == 4) ? VM_LLTYPE_I32
                                                : VM_LLTYPE_I64;
            int64_t a = vm_llmem_extend_scalar((uint64_t)arg_vals[0], signed_t);
            int64_t b = vm_llmem_extend_scalar((uint64_t)arg_vals[1], signed_t);
            res = (uint64_t)(is_max ? (a > b ? a : b) : (a < b ? a : b));
        } else {
            uint64_t a = ((uint64_t)arg_vals[0]) & mask;
            uint64_t b = ((uint64_t)arg_vals[1]) & mask;
            res = is_max ? (a > b ? a : b) : (a < b ? a : b);
        }
        *out_val = vm_llmem_extend_scalar(res & mask, ret_type);
        return VM_LLMEM_OK;
    }

    /* llvm.fshl / llvm.fshr */
    if (strcmp(intrinsic_name, "llvm.fshl") == 0 ||
        strcmp(intrinsic_name, "llvm.fshr") == 0) {
        if (num_args != 3) return VM_LLMEM_ERR_ARITY;
        size_t sz = vm_llmem_type_size(ret_type);
        if (!vm_llmem_type_is_integer(ret_type) ||
            !vm_llmem_type_is_integer(arg_types[0]) ||
            !vm_llmem_type_is_integer(arg_types[1]) ||
            !vm_llmem_type_is_integer(arg_types[2]) ||
            vm_llmem_type_size(arg_types[0]) != sz ||
            vm_llmem_type_size(arg_types[1]) != sz ||
            vm_llmem_type_size(arg_types[2]) != sz) {
            return VM_LLMEM_ERR_TYPE_MISMATCH;
        }
        unsigned bits = (unsigned)(sz * 8);
        uint64_t mask = vm_llmem_type_mask(ret_type);
        uint64_t a = ((uint64_t)arg_vals[0]) & mask;
        uint64_t b = ((uint64_t)arg_vals[1]) & mask;
        unsigned sh = (unsigned)(((uint64_t)arg_vals[2]) % bits);
        uint64_t res = 0;
        if (intrinsic_name[8] == 'l') {
            res = (sh == 0) ? a : (((a << sh) | (b >> (bits - sh))) & mask);
        } else {
            res = (sh == 0) ? b : (((a << (bits - sh)) | (b >> sh)) & mask);
        }
        *out_val = vm_llmem_extend_scalar(res, ret_type);
        return VM_LLMEM_OK;
    }

    return VM_LLMEM_ERR_UNKNOWN_INTRINSIC;
}

/* ── Group F: Hardware Layout Field Access (field-ref / field-set! / volatile-*) ── */

static VmLowLevelErr vm_llmem_read_raw_bits(const VmLowLevelMem* mem,
                                            uint64_t ptr,
                                            size_t sz,
                                            bool is_volatile,
                                            uint64_t* out_bits) {
    if (!out_bits) return VM_LLMEM_ERR_INVALID_PTR;
    *out_bits = 0;
    if (sz != 1 && sz != 2 && sz != 4 && sz != 8) return VM_LLMEM_ERR_INVALID_TYPE;

    VmLowLevelSlot* slot = NULL;
    uint32_t off = 0;
    VmLowLevelErr err = vm_llmem_resolve(mem, ptr, sz, &slot, &off);
    if (err != VM_LLMEM_OK) return err;

    if (is_volatile) atomic_signal_fence(memory_order_seq_cst);
    uint64_t raw = 0;
    uint64_t sz_mask = (sz == 8) ? ~0ULL : ((1ULL << (sz * 8)) - 1ULL);
    if ((off % sz) == 0) {
        size_t word_idx = (size_t)off / 8;
        unsigned shift = (unsigned)((off % 8) * 8);
        uint64_t word = (uint64_t)atomic_load_explicit(&slot->words[word_idx],
                                                       memory_order_relaxed);
        raw = (word >> shift) & sz_mask;
    } else {
        for (size_t i = 0; i < sz; i++) {
            raw |= ((uint64_t)vm_llmem_read_byte_relaxed(slot, (size_t)off + i)) << (i * 8);
        }
    }
    if (is_volatile) atomic_signal_fence(memory_order_seq_cst);

    *out_bits = raw;
    return VM_LLMEM_OK;
}

static VmLowLevelErr vm_llmem_write_raw_bits(VmLowLevelMem* mem,
                                             uint64_t ptr,
                                             size_t sz,
                                             uint64_t raw_bits,
                                             bool is_volatile) {
    if (sz != 1 && sz != 2 && sz != 4 && sz != 8) return VM_LLMEM_ERR_INVALID_TYPE;

    VmLowLevelSlot* slot = NULL;
    uint32_t off = 0;
    VmLowLevelErr err = vm_llmem_resolve(mem, ptr, sz, &slot, &off);
    if (err != VM_LLMEM_OK) return err;

    if (is_volatile) atomic_signal_fence(memory_order_seq_cst);
    if (sz == 8 && (off % 8) == 0) {
        size_t word_idx = (size_t)off / 8;
        atomic_store_explicit(&slot->words[word_idx], (int64_t)raw_bits, memory_order_relaxed);
    } else if ((off % sz) == 0) {
        size_t word_idx = (size_t)off / 8;
        unsigned shift = (unsigned)((off % 8) * 8);
        uint64_t field_mask = (sz == 8) ? ~0ULL : ((1ULL << (sz * 8)) - 1ULL);
        uint64_t word_mask = field_mask << shift;
        uint64_t shifted = (raw_bits & field_mask) << shift;
        _Atomic int64_t* word_ptr = &slot->words[word_idx];
        int64_t cur = atomic_load_explicit(word_ptr, memory_order_relaxed);
        for (;;) {
            int64_t next = (int64_t)((((uint64_t)cur) & ~word_mask) | shifted);
            if (atomic_compare_exchange_weak_explicit(word_ptr, &cur, next,
                                                      memory_order_relaxed,
                                                      memory_order_relaxed)) {
                break;
            }
        }
    } else {
        for (size_t i = 0; i < sz; i++) {
            vm_llmem_write_byte_relaxed(slot, (size_t)off + i,
                                        (uint8_t)((raw_bits >> (i * 8)) & 0xFFu));
        }
    }
    if (is_volatile) atomic_signal_fence(memory_order_seq_cst);
    return VM_LLMEM_OK;
}

/**
 * @brief Read a scalar or unsigned LSB-first bitfield from a layout field address.
 */
static VmLowLevelErr vm_llmem_layout_field_load(const VmLowLevelMem* mem,
                                                uint64_t ptr,
                                                VmLowLevelType type,
                                                uint32_t bit_offset,
                                                uint32_t bit_width,
                                                bool is_bitfield,
                                                bool is_volatile,
                                                int64_t* out_int,
                                                double* out_float,
                                                bool* out_is_float) {
    if (!out_int || !out_float || !out_is_float) return VM_LLMEM_ERR_INVALID_PTR;
    *out_int = 0;
    *out_float = 0.0;
    *out_is_float = false;

    if (!vm_llmem_type_is_layout_scalar(type)) return VM_LLMEM_ERR_INVALID_TYPE;
    size_t sz = vm_llmem_type_size(type);
    uint64_t raw = 0;
    VmLowLevelErr err = vm_llmem_read_raw_bits(mem, ptr, sz, is_volatile, &raw);
    if (err != VM_LLMEM_OK) return err;

    if (is_bitfield) {
        if (bit_offset >= 64 || bit_width == 0 || bit_width > 64 ||
            (uint64_t)bit_offset + (uint64_t)bit_width > (uint64_t)sz * 8u) {
            return VM_LLMEM_ERR_INVALID_TYPE;
        }
        uint64_t shifted = raw >> bit_offset;
        uint64_t mask = (bit_width >= 64) ? ~0ULL : ((1ULL << bit_width) - 1ULL);
        *out_int = (int64_t)(shifted & mask);
        *out_is_float = false;
        return VM_LLMEM_OK;
    }

    if (type == VM_LLTYPE_F32) {
        uint32_t u32 = (uint32_t)(raw & 0xFFFFFFFFULL);
        float f = 0.0f;
        memcpy(&f, &u32, sizeof(f));
        *out_float = (double)f;
        *out_is_float = true;
        return VM_LLMEM_OK;
    }
    if (type == VM_LLTYPE_F64) {
        double d = 0.0;
        memcpy(&d, &raw, sizeof(d));
        *out_float = d;
        *out_is_float = true;
        return VM_LLMEM_OK;
    }

    *out_int = vm_llmem_extend_scalar(raw, type);
    *out_is_float = false;
    return VM_LLMEM_OK;
}

/**
 * @brief Write a scalar or unsigned LSB-first bitfield (RMW) at a layout field address.
 */
static VmLowLevelErr vm_llmem_layout_field_store(VmLowLevelMem* mem,
                                                 uint64_t ptr,
                                                 VmLowLevelType type,
                                                 uint32_t bit_offset,
                                                 uint32_t bit_width,
                                                 bool is_bitfield,
                                                 bool is_volatile,
                                                 int64_t int_val,
                                                 double float_val) {
    if (!vm_llmem_type_is_layout_scalar(type)) return VM_LLMEM_ERR_INVALID_TYPE;
    size_t sz = vm_llmem_type_size(type);

    if (is_bitfield) {
        if (bit_offset >= 64 || bit_width == 0 || bit_width > 64 ||
            (uint64_t)bit_offset + (uint64_t)bit_width > (uint64_t)sz * 8u) {
            return VM_LLMEM_ERR_INVALID_TYPE;
        }
        uint64_t cur = 0;
        VmLowLevelErr err = vm_llmem_read_raw_bits(mem, ptr, sz, is_volatile, &cur);
        if (err != VM_LLMEM_OK) return err;

        uint64_t mask = (bit_width >= 64) ? ~0ULL : ((1ULL << bit_width) - 1ULL);
        uint64_t clear_mask = ~(mask << bit_offset);
        uint64_t new_bits = (((uint64_t)int_val) & mask) << bit_offset;
        uint64_t updated = (cur & clear_mask) | new_bits;
        return vm_llmem_write_raw_bits(mem, ptr, sz, updated, is_volatile);
    }

    if (type == VM_LLTYPE_F32) {
        float f = (float)float_val;
        uint32_t u32 = 0;
        memcpy(&u32, &f, sizeof(u32));
        return vm_llmem_write_raw_bits(mem, ptr, 4, (uint64_t)u32, is_volatile);
    }
    if (type == VM_LLTYPE_F64) {
        double d = float_val;
        uint64_t u64 = 0;
        memcpy(&u64, &d, sizeof(u64));
        return vm_llmem_write_raw_bits(mem, ptr, 8, u64, is_volatile);
    }

    return vm_llmem_write_raw_bits(mem, ptr, sz, (uint64_t)int_val, is_volatile);
}

/* ── Group G: Inline Assembly (unsafe-asm) ── */

/**
 * @brief Portable C11 VM execution for `(unsafe-asm ret-type template constraints [arg-type arg-val]...)`.
 *
 * Known portable/harmless instructions (`""`, `nop`, `pause`, `yield`, memory
 * fences, and cycle-counter reads) are emulated deterministically in C11.
 * Privileged or host-ISA-only instructions fail closed with
 * VM_LLMEM_ERR_UNSAFE_ASM_TRAP rather than invoking undefined behavior.
 */
static VmLowLevelErr vm_llmem_unsafe_asm(VmLowLevelMem* mem,
                                         VmLowLevelType ret_type,
                                         const char* asm_template,
                                         const char* constraints,
                                         size_t num_args,
                                         const VmLowLevelType* arg_types,
                                         const int64_t* arg_vals,
                                         int64_t* out_val) {
    if (!asm_template || !constraints || !out_val) return VM_LLMEM_ERR_INVALID_TYPE;
    *out_val = 0;

    if (ret_type == VM_LLTYPE_INVALID) return VM_LLMEM_ERR_INVALID_TYPE;
    if (num_args > 0 && (!arg_types || !arg_vals)) return VM_LLMEM_ERR_ARITY;
    for (size_t i = 0; i < num_args; i++) {
        if (!vm_llmem_type_is_memory_scalar(arg_types[i])) {
            return VM_LLMEM_ERR_INVALID_TYPE;
        }
    }

    /* Trim leading/trailing ASCII whitespace and lowercase for matching. */
    const char* p = asm_template;
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
    size_t len = strlen(p);
    while (len > 0 && (p[len - 1] == ' ' || p[len - 1] == '\t' ||
                       p[len - 1] == '\r' || p[len - 1] == '\n' ||
                       p[len - 1] == ';')) {
        len--;
    }

    char norm[128];
    if (len >= sizeof(norm)) {
        return VM_LLMEM_ERR_UNSAFE_ASM_TRAP;
    }
    for (size_t i = 0; i < len; i++) {
        norm[i] = (char)vm_llmem_ascii_tolower((unsigned char)p[i]);
    }
    norm[len] = '\0';

    /* Compiler barrier / no-op / spin-wait hints */
    if (norm[0] == '\0' ||
        strcmp(norm, "nop") == 0 ||
        strcmp(norm, "pause") == 0 ||
        strcmp(norm, "rep; nop") == 0 ||
        strcmp(norm, "yield") == 0 ||
        strcmp(norm, "wfe") == 0 ||
        strcmp(norm, "sev") == 0 ||
        strcmp(norm, "isb") == 0 ||
        strcmp(norm, "hint") == 0) {
        atomic_signal_fence(memory_order_seq_cst);
        *out_val = 0;
        return VM_LLMEM_OK;
    }

    /* Portable memory fences */
    if (strcmp(norm, "mfence") == 0 ||
        strcmp(norm, "sfence") == 0 ||
        strcmp(norm, "lfence") == 0 ||
        strncmp(norm, "fence", 5) == 0 ||
        strncmp(norm, "dmb", 3) == 0 ||
        strncmp(norm, "dsb", 3) == 0 ||
        strncmp(norm, "lock addl", 9) == 0) {
        atomic_thread_fence(memory_order_seq_cst);
        *out_val = 0;
        return VM_LLMEM_OK;
    }

    /* Cycle / timestamp counter reads */
    if (strcmp(norm, "rdtsc") == 0 ||
        strcmp(norm, "rdtscp") == 0 ||
        strstr(norm, "cntvct_el0") != NULL ||
        strncmp(norm, "rdcycle", 7) == 0 ||
        (strstr(norm, "csrr") != NULL &&
         (strstr(norm, "cycle") != NULL || strstr(norm, "time") != NULL))) {
        uint64_t c = mem ? ++mem->cycle_counter : 0;
        *out_val = (ret_type == VM_LLTYPE_NULL) ? 0 : vm_llmem_extend_scalar(c, ret_type);
        return VM_LLMEM_OK;
    }

    /* Privileged or host-ISA-specific instruction: fail closed cleanly. */
    return VM_LLMEM_ERR_UNSAFE_ASM_TRAP;
}

#endif /* VM_LOWLEVEL_MEM_C_INCLUDED */
