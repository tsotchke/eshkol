/**
 * @file vm_arena.h
 * @brief OALR-aligned arena memory for bytecode VMs.
 *
 * Implements Ownership-Aware Lexical Regions for the bytecode VM:
 *   - Arena: linked-list of 8KB blocks, bump-pointer O(1) allocation
 *   - Region: lexical scope with its own arena, auto-freed on pop
 *   - Region stack: max 64 deep (matching Eshkol's arena_memory.h)
 *
 * No garbage collection. Deterministic cleanup at region exit.
 *
 * Copyright (C) Tsotchke Corporation. MIT License.
 */

#ifndef VM_ARENA_H
#define VM_ARENA_H

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <limits.h>
#include <string.h>
#include <stdio.h>
#include "../../inc/eshkol/core/object_limits.h"

/* ── Configuration ── */
#define VM_ARENA_DEFAULT_BLOCK_SIZE  8192  /* 8KB blocks (matches Eshkol's arena_memory.h) */
#define VM_ARENA_MAX_REGIONS         64    /* Max region nesting depth */
#define VM_ARENA_ALIGNMENT           8     /* 8-byte alignment */
/* Growth blocks double the current (bump) block, up to this ceiling, so an
 * arena that allocated N bytes holds O(log N) blocks and every walk or sort of
 * the block chain (region evacuation, teardown) stays proportional to that, not
 * to N. A request larger than half the next growth block (and larger than
 * VM_ARENA_DEDICATED_MIN) gets a dedicated block of its own size, linked behind
 * the bump block: it neither sets the growth size nor ends the bump block. */
#define VM_ARENA_GROWTH_BLOCK_CEILING ((size_t)64 << 20)
#define VM_ARENA_DEDICATED_MIN        ((size_t)64 << 10)

/* ── Poison (ADR-0010 gap A12) ──
 *
 * The native engine stamps 0xCB over arena bytes it is about to free or reuse
 * whenever ESHKOL_ARENA_POISON is set (lib/core/runtime_arena_core.cpp's
 * arena_destroy / arena_pop_scope, lib/core/runtime_regions.cpp's nursery
 * recycle), so a stale pointer into reclaimed storage reads an obviously wrong
 * value instead of whatever happened to land there next. The VM's *evacuator*
 * grew the same treatment in lib/backend/vm_region_evac.c, but the arena
 * primitives underneath it — the ones every non-evacuated VM path goes through
 * — did not, so the coverage stopped at the one route that had a ledger entry.
 *
 * vm_arena_reset() is the sharp case. It keeps one block and rewinds
 * `used` to 0 without touching the bytes, so the very next bump allocation
 * hands the same addresses to a new object: a missed reference does not read
 * garbage, it silently aliases live data. That is the shape the poison byte
 * exists to make loud.
 *
 * Same environment variable as the native engine and the VM evacuator, so one
 * switch arms every route. The lookup is cached per translation unit; the
 * value cannot change during a run.
 *
 * This is the ONE place the bytecode VM reads ESHKOL_ARENA_POISON.
 * vm_region_evac.c's evacuator calls this function directly rather than
 * re-reading the variable itself, so the VM side can never disagree with
 * itself about whether poisoning is on. The native engine
 * (lib/core/runtime_arena_diagnostics_hosted.cpp) is a separate hosted
 * component that cannot see this freestanding header, so it keeps its own
 * accessor — but that accessor uses the identical "set and not exactly `0`"
 * rule below, so the two substrates agree on every value, including the
 * `ESHKOL_ARENA_POISON=01` case that used to arm only this one.
 */
#define VM_ARENA_POISON_BYTE 0xCB

static inline int vm_arena_poison_enabled(void) {
    static int cached = -1;
    if (cached < 0) {
        const char* v = getenv("ESHKOL_ARENA_POISON");
        cached = (v && *v && strcmp(v, "0") != 0) ? 1 : 0;
    }
    return cached;
}

/** @brief Stamp the poison byte over @p len bytes of dead storage.
 *
 * A no-op unless poisoning is armed, so the release path pays one
 * perfectly-predicted branch. */
static inline void vm_arena_poison_range(void* p, size_t len) {
    if (p && len && vm_arena_poison_enabled()) memset(p, VM_ARENA_POISON_BYTE, len);
}

/* ── VM-Private Object Header (8 bytes; intentionally independent of native
 *    eshkol_object_header_active_t per ADR-0012 Stage 4) ──
 *
 * The bytecode VM manages its own region-allocated heap objects and NEVER
 * exchanges raw VmObjectHeader pointers with the native LLVM runtime arena.
 * Native/VM boundaries always serialize or copy through explicit bridge
 * helpers (e.g., vm_subtype_to_heap_subtype / heap_subtype_to_vm_subtype
 * below and VmSqliteStringHeader in vm_native_ad_io.c). */
typedef struct {
    uint8_t  subtype;     /* VM-private subtype tag (see VM_SUBTYPE_* below) */
    uint8_t  flags;       /* LINEAR, BORROWED, SHARED, etc. */
    uint16_t ref_count;   /* Reference count (0 = not ref-counted) */
    uint32_t size;        /* Object size in bytes (excluding header) */
} VmObjectHeader;

#if defined(__cplusplus)
static_assert(sizeof(VmObjectHeader) == 8, "VmObjectHeader must remain 8 bytes (VM-private ABI)");
#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
_Static_assert(sizeof(VmObjectHeader) == 8, "VmObjectHeader must remain 8 bytes (VM-private ABI)");
#endif

/* VM-private subtype tags (intentionally independent of HEAP_SUBTYPE_* in
 * inc/eshkol/eshkol.h — e.g. VM_SUBTYPE_STRING is 2 while HEAP_SUBTYPE_STRING
 * is 1; use vm_subtype_to_heap_subtype / heap_subtype_to_vm_subtype at any
 * native/VM boundary). */
#define VM_SUBTYPE_CONS     0
#define VM_SUBTYPE_CLOSURE  1
#define VM_SUBTYPE_STRING   2
#define VM_SUBTYPE_VECTOR   3
#define VM_SUBTYPE_CONT     4

/* Explicit boundary mapping between VM-private subtypes and canonical native
 * HEAP_SUBTYPE_* tags (ADR-0012 Stage 4). Returns 0xFF when a VM subtype has
 * no 1:1 native HEAP_SUBTYPE_* counterpart (e.g. VM_SUBTYPE_CLOSURE maps to
 * CALLABLE_SUBTYPE_CLOSURE on the native side). */
static inline uint8_t vm_subtype_to_heap_subtype(uint8_t vm_subtype) {
    switch (vm_subtype) {
        case VM_SUBTYPE_CONS:   return 0u; /* HEAP_SUBTYPE_CONS */
        case VM_SUBTYPE_STRING: return 1u; /* HEAP_SUBTYPE_STRING */
        case VM_SUBTYPE_VECTOR: return 2u; /* HEAP_SUBTYPE_VECTOR */
        case VM_SUBTYPE_CONT:   return 4u; /* HEAP_SUBTYPE_MULTI_VALUE */
        default:                return 0xFFu;
    }
}

static inline uint8_t heap_subtype_to_vm_subtype(uint8_t heap_subtype) {
    switch (heap_subtype) {
        case 0u: return VM_SUBTYPE_CONS;   /* HEAP_SUBTYPE_CONS */
        case 1u: return VM_SUBTYPE_STRING; /* HEAP_SUBTYPE_STRING */
        case 2u: return VM_SUBTYPE_VECTOR; /* HEAP_SUBTYPE_VECTOR */
        case 4u: return VM_SUBTYPE_CONT;   /* HEAP_SUBTYPE_MULTI_VALUE */
        default: return 0xFFu;
    }
}

/* Flags */
#define VM_FLAG_LINEAR   0x01
#define VM_FLAG_BORROWED 0x02
#define VM_FLAG_SHARED   0x04

/* ── Arena Block ── */
typedef struct VmArenaBlock {
    uint8_t* data;
    size_t   size;
    size_t   used;
    struct VmArenaBlock* next;  /* next block in chain */
} VmArenaBlock;

/* ── Arena ── */
/* Blocks a region exit released, kept for the next region's growth instead of
 * being returned to the system allocator. Only power-of-two sizes from the
 * default block size up to the growth ceiling are kept, one list per size, so
 * a lookup is O(1); the total is bounded by VM_ARENA_POOL_BYTES, the same
 * bound the native runtime keeps after a region exit. Owned by one
 * VmRegionStack and never shared between threads. */
#define VM_ARENA_POOL_CLASSES 40
#ifndef VM_ARENA_POOL_BYTES
#define VM_ARENA_POOL_BYTES ((size_t)128 << 20)
#endif
typedef struct {
    struct VmArenaBlock* free_list[VM_ARENA_POOL_CLASSES];
    size_t bytes;
    uint64_t reused;     /* blocks handed out from the pool */
    uint64_t released;   /* blocks the pool returned to the allocator */
} VmArenaBlockPool;

typedef struct {
    VmArenaBlock* current;
    size_t        default_block_size;
    size_t        total_allocated;
    size_t        total_used;
    int           n_blocks;
    VmArenaBlockPool* pool;   /* NULL: blocks come from and go to malloc */
} VmArena;

/* ── Region ── */
typedef struct VmRegion {
    VmArena          arena;
    struct VmRegion* parent;
    size_t           escape_count;
    const char*      name;  /* optional, for debugging */
} VmRegion;

/* ── Region Stack (global, matches thread_local pattern from Eshkol) ── */
typedef struct {
    VmRegion* stack[VM_ARENA_MAX_REGIONS];
    int       depth;
    VmArena   global_arena;  /* fallback when no region is active */
    VmArenaBlockPool pool;   /* shared by global_arena and every region arena */

    /* Pending numeric conditions belong to the VM that owns these carriers. */
    const char* dual_error;
    const char* complex_error;

    /* Metrics */
    size_t    peak_allocated;
    int       peak_depth;
    int       total_regions_pushed;
} VmRegionStack;

/*******************************************************************************
 * Arena Operations
 ******************************************************************************/

static inline VmArenaBlock* vm_arena_block_create(size_t size) {
    VmArenaBlock* b = (VmArenaBlock*)malloc(sizeof(VmArenaBlock));
    if (!b) return NULL;
    b->data = (uint8_t*)malloc(size);
    if (!b->data) { free(b); return NULL; }
    b->size = size;
    b->used = 0;
    b->next = NULL;
    return b;
}

static inline void vm_arena_block_destroy(VmArenaBlock* b) {
    if (!b) return;
    /* Poison the live prefix before the allocator can hand it back out. */
    vm_arena_poison_range(b->data, b->used);
    free(b->data);
    free(b);
}

/** @return the pool class of a block of @p size, or -1 if it is not kept. */
static inline int vm_arena_pool_class(size_t size) {
    if (size < VM_ARENA_DEFAULT_BLOCK_SIZE || size > VM_ARENA_GROWTH_BLOCK_CEILING ||
        (size & (size - 1)) != 0) return -1;
    int c = 0;
    while (((size_t)1 << c) < size) c++;
    return c < VM_ARENA_POOL_CLASSES ? c : -1;
}

/** @brief A block of exactly @p size: from @p pool when it holds one. */
static inline VmArenaBlock* vm_arena_block_obtain(VmArenaBlockPool* pool, size_t size) {
    int c = pool ? vm_arena_pool_class(size) : -1;
    if (c >= 0 && pool->free_list[c]) {
        VmArenaBlock* b = pool->free_list[c];
        pool->free_list[c] = b->next;
        pool->bytes -= b->size;
        pool->reused++;
        b->used = 0;
        b->next = NULL;
        return b;
    }
    return vm_arena_block_create(size);
}

/** @brief Give a block nothing points into back: to @p pool while it has room
 *         for a block of this size, otherwise to the allocator. Poison mode
 *         never pools, so a released block is stamped and freed as before. */
static inline void vm_arena_block_release(VmArenaBlockPool* pool, VmArenaBlock* b) {
    if (!b) return;
    int c = pool ? vm_arena_pool_class(b->size) : -1;
    if (c >= 0 && !vm_arena_poison_enabled() &&
        b->size <= VM_ARENA_POOL_BYTES - pool->bytes) {
        b->used = 0;
        b->next = pool->free_list[c];
        pool->free_list[c] = b;
        pool->bytes += b->size;
        return;
    }
    if (pool) pool->released++;
    vm_arena_block_destroy(b);
}

static inline void vm_arena_pool_destroy(VmArenaBlockPool* pool) {
    for (int c = 0; c < VM_ARENA_POOL_CLASSES; c++) {
        while (pool->free_list[c]) {
            VmArenaBlock* b = pool->free_list[c];
            pool->free_list[c] = b->next;
            vm_arena_block_destroy(b);
        }
    }
    pool->bytes = 0;
}

static inline void vm_arena_init_pooled(VmArena* a, size_t block_size, VmArenaBlockPool* pool) {
    a->pool = pool;
    a->default_block_size = block_size ? block_size : VM_ARENA_DEFAULT_BLOCK_SIZE;
    a->current = vm_arena_block_obtain(pool, a->default_block_size);
    a->total_allocated = a->current ? a->current->size : 0;
    a->total_used = 0;
    a->n_blocks = a->current ? 1 : 0;
}

static inline void vm_arena_init(VmArena* a, size_t block_size) {
    vm_arena_init_pooled(a, block_size, NULL);
}

static inline void vm_arena_destroy(VmArena* a) {
    VmArenaBlock* b = a->current;
    while (b) {
        VmArenaBlock* next = b->next;
        vm_arena_block_destroy(b);
        b = next;
    }
    a->current = NULL;
    a->total_allocated = 0;
    a->total_used = 0;
    a->n_blocks = 0;
}

/* O(1) bump-pointer allocation */
static inline void* vm_arena_alloc(VmArena* a, size_t size) {
    if (!a || size > SIZE_MAX - (VM_ARENA_ALIGNMENT - 1)) return NULL;
    /* Align to VM_ARENA_ALIGNMENT */
    size = (size + VM_ARENA_ALIGNMENT - 1) & ~(VM_ARENA_ALIGNMENT - 1);
    if (a->total_used > SIZE_MAX - size) return NULL;
    if (a->current && a->current->used > a->current->size) return NULL;

    if (!a->current || size > a->current->size - a->current->used) {
        /* Need new block */
        size_t block_size = a->default_block_size;
        if (a->current) {
            size_t doubled = (a->current->size < VM_ARENA_GROWTH_BLOCK_CEILING / 2)
                           ? a->current->size * 2 : VM_ARENA_GROWTH_BLOCK_CEILING;
            if (doubled > block_size) block_size = doubled;
        }
        if (a->current && size > block_size / 2 && size > VM_ARENA_DEDICATED_MIN) {
            if (a->total_allocated > SIZE_MAX - size || a->n_blocks == INT_MAX) return NULL;
            VmArenaBlock* db = vm_arena_block_create(size);
            if (!db) return NULL;
            db->used = size;
            db->next = a->current->next;
            a->current->next = db;
            a->total_allocated += size;
            a->total_used += size;
            a->n_blocks++;
            return db->data;
        }
        if (size > block_size) block_size = size;
        if (a->total_allocated > SIZE_MAX - block_size ||
            a->n_blocks == INT_MAX) return NULL;
        VmArenaBlock* nb = vm_arena_block_obtain(a->pool, block_size);
        if (!nb) return NULL;
        nb->next = a->current;
        a->current = nb;
        a->total_allocated += block_size;
        a->n_blocks++;
    }

    void* ptr = a->current->data + a->current->used;
    a->current->used += size;
    a->total_used += size;
    return ptr;
}

/* Allocate object with header (matches Eshkol's pattern: header at offset -8) */
static inline void* vm_arena_alloc_object(VmArena* a, uint8_t subtype, size_t data_size) {
    if (!eshkol_object_payload_fits(data_size) ||
        data_size > SIZE_MAX - sizeof(VmObjectHeader)) {
        fprintf(stderr, "ERROR: VM object payload %zu exceeds uint32_t header limit\n",
                data_size);
        return NULL;
    }
    size_t total = sizeof(VmObjectHeader) + data_size;
    uint8_t* raw = (uint8_t*)vm_arena_alloc(a, total);
    if (!raw) return NULL;

    VmObjectHeader* hdr = (VmObjectHeader*)raw;
    hdr->subtype = subtype;
    hdr->flags = 0;
    hdr->ref_count = 0;
    hdr->size = (uint32_t)data_size;

    return raw + sizeof(VmObjectHeader);  /* return pointer past header */
}

/* Reset arena: release every block except the smallest one, and rewind that.
 *
 * Growth blocks double from the base size, so the newest (head) block of a
 * busy arena can be as large as VM_ARENA_GROWTH_BLOCK_CEILING. A reset keeps
 * the smallest block instead -- the base-size block the arena started with --
 * so what a reset retains is bounded by the base size, never by the largest
 * request seen, and the next growth block starts again from the base size
 * (vm_arena_alloc doubles the bump block's size). This is the VM side of the
 * native rule that region exit leaves at most a bounded amount resident
 * (ARENA_BLOCK_POOL_REGION_EXIT_RETAIN in lib/core/arena_memory.h). */
static inline void vm_arena_reset(VmArena* a) {
    if (!a->current) return;
    VmArenaBlock* keep = a->current;
    for (VmArenaBlock* b = a->current->next; b; b = b->next)
        if (b->size < keep->size) keep = b;
    VmArenaBlock* b = a->current;
    while (b) {
        VmArenaBlock* next = b->next;
        if (b != keep) vm_arena_block_destroy(b);
        b = next;
    }
    /* The retained block's bytes are about to be re-handed out by the bump
     * pointer, so they must be poisoned BEFORE `used` is rewound -- this is
     * the aliasing case, not the use-after-free case. */
    vm_arena_poison_range(keep->data, keep->used);
    keep->used = 0;
    keep->next = NULL;
    a->current = keep;
    a->total_used = 0;
    a->n_blocks = 1;
    a->total_allocated = keep->size;
}

/*******************************************************************************
 * Region Operations
 ******************************************************************************/

static inline void vm_region_stack_init(VmRegionStack* rs) {
    memset(rs, 0, sizeof(*rs));
    vm_arena_init_pooled(&rs->global_arena, VM_ARENA_DEFAULT_BLOCK_SIZE, &rs->pool);
}

static inline void vm_region_stack_destroy(VmRegionStack* rs) {
    /* Pop all regions */
    while (rs->depth > 0) {
        rs->depth--;
        VmRegion* r = rs->stack[rs->depth];
        vm_arena_destroy(&r->arena);
        vm_arena_poison_range(r, sizeof(*r));
        free(r);
        rs->stack[rs->depth] = NULL;
    }
    vm_arena_destroy(&rs->global_arena);
    vm_arena_pool_destroy(&rs->pool);
}

/* Get the active arena (current region's, or global) */
static inline VmArena* vm_active_arena(VmRegionStack* rs) {
    if (rs->depth > 0) return &rs->stack[rs->depth - 1]->arena;
    return &rs->global_arena;
}

/* Push a new region */
static inline VmRegion* vm_region_push(VmRegionStack* rs, const char* name, size_t size_hint) {
    if (rs->depth >= VM_ARENA_MAX_REGIONS) {
        fprintf(stderr, "ERROR: region stack overflow (max %d)\n", VM_ARENA_MAX_REGIONS);
        return NULL;
    }

    VmRegion* r = (VmRegion*)malloc(sizeof(VmRegion));
    if (!r) return NULL;
    vm_arena_init_pooled(&r->arena, size_hint ? size_hint : VM_ARENA_DEFAULT_BLOCK_SIZE,
                         &rs->pool);
    r->parent = rs->depth > 0 ? rs->stack[rs->depth - 1] : NULL;
    r->escape_count = 0;
    r->name = name;

    rs->stack[rs->depth++] = r;
    rs->total_regions_pushed++;
    if (rs->depth > rs->peak_depth) rs->peak_depth = rs->depth;

    return r;
}

/* Pop current region — frees all memory allocated in it */
static inline void vm_region_pop(VmRegionStack* rs) {
    if (rs->depth <= 0) {
        fprintf(stderr, "ERROR: region stack underflow\n");
        return;
    }
    rs->depth--;
    VmRegion* r = rs->stack[rs->depth];
    vm_arena_destroy(&r->arena);
    vm_arena_poison_range(r, sizeof(*r));
    free(r);
    rs->stack[rs->depth] = NULL;
}

/* Allocate in the active region (or global arena) */
static inline void* vm_alloc(VmRegionStack* rs, size_t size) {
    VmArena* a = vm_active_arena(rs);
    void* ptr = vm_arena_alloc(a, size);
    size_t total = a->total_allocated;
    if (total > rs->peak_allocated) rs->peak_allocated = total;
    return ptr;
}

/* Allocate object with header in active region */
static inline void* vm_alloc_object(VmRegionStack* rs, uint8_t subtype, size_t data_size) {
    VmArena* a = vm_active_arena(rs);
    void* ptr = vm_arena_alloc_object(a, subtype, data_size);
    size_t total = a->total_allocated;
    if (total > rs->peak_allocated) rs->peak_allocated = total;
    return ptr;
}

/* Print metrics */
static inline void vm_arena_print_metrics(const VmRegionStack* rs) {
    const VmArena* a = rs->depth > 0 ? &rs->stack[rs->depth - 1]->arena : &rs->global_arena;
    printf("  [arena] %zu bytes used / %zu allocated (%d blocks), "
           "peak=%zu, regions_pushed=%d, peak_depth=%d\n",
           a->total_used, a->total_allocated, a->n_blocks,
           rs->peak_allocated, rs->total_regions_pushed, rs->peak_depth);
}

#endif /* VM_ARENA_H */
