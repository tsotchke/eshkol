/*
 * Copyright (C) tsotchke
 *
 * SPDX-License-Identifier: MIT
 *
 * Raw arena block, scope, statistics, and legacy list allocation runtime.
 */

#include "arena_memory.h"
#include "../../inc/eshkol/logger.h"
#include <eshkol/core/resource_limits.h>

#include <assert.h>
#include <stdlib.h>
#include <string.h>

#ifdef __cplusplus
#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>
#endif

void* eshkol_arena_mutex_create(void);
void eshkol_arena_mutex_destroy(void* mutex);
void eshkol_arena_mutex_lock(void* mutex);
void eshkol_arena_mutex_unlock(void* mutex);
void eshkol_arena_block_pool_lock(void);
void eshkol_arena_block_pool_unlock(void);

extern "C" int eshkol_arena_poison_enabled(void);
extern "C" bool eshkol_track_arena_allocation(size_t bytes, bool* breach);
extern "C" size_t eshkol_arena_block_pool_cap(void);

// AddressSanitizer builds mark a pooled block's memory as unaddressable for as
// long as it sits in the large-block pool, so a read or write through a pointer
// into a released region is still reported, as it would be had the block gone
// back to free().
#if defined(__has_feature)
#  if __has_feature(address_sanitizer)
#    define ESHKOL_ARENA_POOL_ASAN 1
#  endif
#endif
#if !defined(ESHKOL_ARENA_POOL_ASAN) && defined(__SANITIZE_ADDRESS__)
#  define ESHKOL_ARENA_POOL_ASAN 1
#endif
#if defined(ESHKOL_ARENA_POOL_ASAN)
#include <sanitizer/asan_interface.h>
#  define ESHKOL_POOL_POISON(ptr, size) ASAN_POISON_MEMORY_REGION((ptr), (size))
#  define ESHKOL_POOL_UNPOISON(ptr, size) ASAN_UNPOISON_MEMORY_REGION((ptr), (size))
#else
#  define ESHKOL_POOL_POISON(ptr, size) ((void)(ptr), (void)(size))
#  define ESHKOL_POOL_UNPOISON(ptr, size) ((void)(ptr), (void)(size))
#endif

// Default alignment for memory allocations
#define DEFAULT_ALIGNMENT 8

// Blocks grow geometrically. An arena allocates from GROWTH blocks: each new
// growth block is twice the size of the newest growth block still in the chain,
// from the arena's default size up to kArenaGrowthBlockCeiling. An arena that
// has allocated N bytes therefore holds O(log N) growth blocks (plus N / ceiling
// once the ceiling is reached) instead of N / default_block_size. Every
// operation that walks the block chain -- loop-scope span measurement, scope
// pops, region teardown -- costs that block count. The ladder is derived from
// the chain, so a scope pop that frees growth blocks restarts it from the
// scope's block.
//
// A request larger than half the next growth block (and larger than
// kArenaDedicatedMinBytes) gets a DEDICATED block of exactly its size. A
// dedicated block never sets the growth size, so one large object does not make
// every later small allocation reserve a large block, and repeated large
// requests each cost their own size. When no scope mark lies in the current
// block the dedicated block is linked directly behind it and bump allocation
// continues in the current block; otherwise it is linked in front, full, so
// that popping the innermost scope frees it like any other post-mark block.
static constexpr size_t kArenaGrowthBlockCeiling = (size_t)64 << 20;
static constexpr size_t kArenaDedicatedMinBytes = (size_t)64 << 10;

static size_t arena_next_growth_size(const arena_t* arena) {
    size_t grown = arena->default_block_size;
    const arena_block_t* g = arena->current_block;
    while (g && g->dedicated) g = g->next;
    if (g) {
        const size_t doubled = (g->size < kArenaGrowthBlockCeiling / 2)
                             ? g->size * 2 : kArenaGrowthBlockCeiling;
        if (doubled > grown) grown = doubled;
    }
    return grown;
}

// Global shared arena for REPL mode (persistent across evaluations)
// Atomic to synchronize writes (REPL init) and reads (runtime exception handlers)
extern "C" std::atomic<arena_t*> __repl_shared_arena{nullptr};

// Global command-line arguments (for (command-line) procedure)
// In REPL mode, these remain zero/null since there's no real main()
// Use weak linkage where object format support lets standalone code override.
ESHKOL_RUNTIME_WEAK int32_t __eshkol_argc = 0;
ESHKOL_RUNTIME_WEAK char** __eshkol_argv = nullptr;

// Utility function to align size to boundary
static size_t align_size(size_t size, size_t alignment) {
    return (size + alignment - 1) & ~(alignment - 1);
}

static size_t align_block_offset(const arena_block_t* block, size_t used, size_t alignment) {
    uintptr_t raw_addr = (uintptr_t)(block->memory + used);
    uintptr_t aligned_addr = (raw_addr + alignment - 1) & ~(uintptr_t)(alignment - 1);
    return (size_t)(aligned_addr - (uintptr_t)block->memory);
}

// Create a new arena block
// ── Allocation failpoints (see arena_memory.h) ───────────────────────────
namespace {
struct AllocFailpoints {
    int armed_site = -1;
    uint64_t countdown = 0;
    uint64_t hits[ESHKOL_ALLOC_FAILPOINT_COUNT] = {};
};
thread_local AllocFailpoints t_failpoints;
}  // namespace

extern "C" void eshkol_alloc_failpoint_arm(int site, uint64_t nth) {
    t_failpoints = AllocFailpoints{};
    if (site < 0 || site >= ESHKOL_ALLOC_FAILPOINT_COUNT) return;
    t_failpoints.armed_site = site;
    t_failpoints.countdown = nth;
}

extern "C" void eshkol_alloc_failpoint_disarm(void) {
    t_failpoints.armed_site = -1;
}

extern "C" uint64_t eshkol_alloc_failpoint_hits(int site) {
    if (site < 0 || site >= ESHKOL_ALLOC_FAILPOINT_COUNT) return 0;
    return t_failpoints.hits[site];
}

extern "C" int eshkol_alloc_failpoint_fire(int site) {
    AllocFailpoints& f = t_failpoints;
    if (f.armed_site < 0) return 0;          // disarmed: the only cost
    f.hits[site]++;
    if (site != f.armed_site) return 0;
    if (f.countdown > 0) { f.countdown--; return 0; }
    f.armed_site = -1;                       // fire exactly once
    return 1;
}


// ---------------------------------------------------------------------------
// Large-block pool.
//
// Region teardown frees every block of the region's arena. Blocks of a
// megabyte or more come straight from mmap in glibc and go straight back, so a
// loop that makes large temporaries (tensor arithmetic inside `with-region`,
// the per-step pattern) faults every page of every result in afresh, forever:
// a 32 MB tensor is 8192 page faults, which costs more than the arithmetic.
// Keeping recently freed large blocks, up to a cap, and handing them to the
// next arena that needs a block of about that size keeps those pages mapped.
//
// Accounting is unchanged: a pooled block is deallocated in the heap tracker
// when it enters the pool and allocated again when it leaves, so heap limits
// and reports measure what arenas hold, not what the pool keeps warm.
// ESHKOL_ARENA_BLOCK_POOL_MB sets the cap (default 1024; 0 disables). The pool
// is off under ESHKOL_ARENA_POISON, whose point is that freed memory is not
// reused; under AddressSanitizer a pooled block is poisoned until it is reused.
// ---------------------------------------------------------------------------
namespace {
constexpr size_t kBlockPoolMinSize = (size_t)1 << 20;
arena_block_t* g_block_pool = nullptr;
size_t g_block_pool_bytes = 0;

size_t block_pool_cap() {
    return eshkol_arena_block_pool_cap();
}

struct BlockPoolLock {
    BlockPoolLock() { eshkol_arena_block_pool_lock(); }
    ~BlockPoolLock() { eshkol_arena_block_pool_unlock(); }
    BlockPoolLock(const BlockPoolLock&) = delete;
    BlockPoolLock& operator=(const BlockPoolLock&) = delete;
};

// Best fit among pooled blocks of at least `size` and at most twice it.
arena_block_t* block_pool_take(size_t size) {
    if (size < kBlockPoolMinSize || block_pool_cap() == 0) return nullptr;
    BlockPoolLock lock;
    arena_block_t** best = nullptr;
    for (arena_block_t** link = &g_block_pool; *link; link = &(*link)->next) {
        size_t bs = (*link)->size;
        if (bs >= size && bs / 2 <= size && (!best || bs < (*best)->size)) best = link;
    }
    if (!best) return nullptr;
    arena_block_t* b = *best;
    *best = b->next;
    g_block_pool_bytes -= b->size;
    b->next = nullptr;
    b->used = 0;
    b->dedicated = false;
    ESHKOL_POOL_UNPOISON(b->memory, b->size);
    return b;
}

bool block_pool_put(arena_block_t* b) {
    if (b->size < kBlockPoolMinSize || block_pool_cap() == 0 ||
        eshkol_arena_poison_enabled() != 0) {
        return false;
    }
    BlockPoolLock lock;
    if (g_block_pool_bytes + b->size > block_pool_cap()) return false;
    b->used = 0;
    b->next = g_block_pool;
    g_block_pool = b;
    g_block_pool_bytes += b->size;
    ESHKOL_POOL_POISON(b->memory, b->size);
    return true;
}
}  // namespace

/* Release pooled blocks until the pool holds at most @p keep_bytes, keeping
 * the most recently pooled ones. Pooled blocks are already off the heap
 * tracker (free_arena_block deallocated them on entry), so this only returns
 * memory to the C allocator. */
size_t arena_block_pool_trim(size_t keep_bytes) {
    arena_block_t* release = nullptr;
    {
        BlockPoolLock lock;
        size_t kept = 0;
        for (arena_block_t** link = &g_block_pool; *link;) {
            arena_block_t* b = *link;
            if (kept + b->size <= keep_bytes) {
                kept += b->size;
                link = &b->next;
                continue;
            }
            *link = b->next;
            g_block_pool_bytes -= b->size;
            b->next = release;
            release = b;
        }
    }
    size_t released = 0;
    while (release) {
        arena_block_t* next = release->next;
        released += release->size;
        ESHKOL_POOL_UNPOISON(release->memory, release->size);
        free(release->memory);
        free(release);
        release = next;
    }
    return released;
}

size_t arena_block_pool_bytes(void) {
    BlockPoolLock lock;
    return g_block_pool_bytes;
}

// ---------------------------------------------------------------------------
// Eshkol OS Phase U3: OALR backing page hooks.
//
// When installed via eshkol_os_install_page_hooks(), every OALR arena control
// struct, inline/overflow scope frame, and arena block is backed strictly by
// zeroed, page-aligned spans from alloc_pages/free_pages with zero fallback to
// malloc/free.
// ---------------------------------------------------------------------------
namespace {

struct OsPageHookRegistry {
    std::mutex mu;
    bool installed = false;
    eshkol_os_page_hooks_t hooks{};
};

struct OsOalrAtomicStats {
    std::atomic<uint64_t> alloc_calls{0};
    std::atomic<uint64_t> free_calls{0};
    std::atomic<uint64_t> pages_allocated{0};
    std::atomic<uint64_t> pages_freed{0};
    std::atomic<uint64_t> live_pages{0};
    std::atomic<uint64_t> peak_live_pages{0};
    std::atomic<uint64_t> oom_failures{0};
    std::atomic<uint64_t> contract_violations{0};
};

OsPageHookRegistry g_os_page_registry;
OsOalrAtomicStats g_os_oalr_stats;
thread_local eshkol_os_page_status_t t_last_os_page_error = ESHKOL_OS_PAGE_OK;

bool os_page_hooks_snapshot(eshkol_os_page_hooks_t* out) {
    std::lock_guard<std::mutex> lock(g_os_page_registry.mu);
    if (!g_os_page_registry.installed) return false;
    if (out) *out = g_os_page_registry.hooks;
    return true;
}

bool os_span_is_zeroed(const void* ptr, size_t byte_len) {
    const uint8_t* p = static_cast<const uint8_t*>(ptr);
    size_t i = 0;
    for (; i + sizeof(uint64_t) <= byte_len; i += sizeof(uint64_t)) {
        uint64_t word = 0;
        std::memcpy(&word, p + i, sizeof(word));
        if (word != 0) return false;
    }
    for (; i < byte_len; ++i) {
        if (p[i] != 0) return false;
    }
    return true;
}

void* os_alloc_pages_checked(size_t num_pages, size_t* out_page_size) {
    eshkol_os_page_hooks_t hooks{};
    if (!os_page_hooks_snapshot(&hooks)) {
        t_last_os_page_error = ESHKOL_OS_PAGE_ERR_UNREGISTERED;
        return nullptr;
    }
    if (num_pages == 0 || hooks.page_size == 0 ||
        num_pages > SIZE_MAX / hooks.page_size) {
        t_last_os_page_error = ESHKOL_OS_PAGE_ERR_INVALID_ARG;
        return nullptr;
    }

    g_os_oalr_stats.alloc_calls.fetch_add(1, std::memory_order_relaxed);
    void* ptr = hooks.alloc_pages(num_pages, ESHKOL_OS_PAGE_FLAG_ZEROED, hooks.user_ctx);
    if (!ptr) {
        g_os_oalr_stats.oom_failures.fetch_add(1, std::memory_order_relaxed);
        t_last_os_page_error = ESHKOL_OS_PAGE_ERR_OOM;
        return nullptr;
    }

    if (((uintptr_t)ptr & (hooks.page_size - 1)) != 0) {
        g_os_oalr_stats.contract_violations.fetch_add(1, std::memory_order_relaxed);
        (void)hooks.free_pages(ptr, num_pages, hooks.user_ctx);
        t_last_os_page_error = ESHKOL_OS_PAGE_ERR_ALIGNMENT;
        return nullptr;
    }

    const size_t total_bytes = num_pages * hooks.page_size;
    if (hooks.verify_zero_on_alloc != 0 && !os_span_is_zeroed(ptr, total_bytes)) {
        g_os_oalr_stats.contract_violations.fetch_add(1, std::memory_order_relaxed);
        (void)hooks.free_pages(ptr, num_pages, hooks.user_ctx);
        t_last_os_page_error = ESHKOL_OS_PAGE_ERR_NOT_ZEROED;
        return nullptr;
    }

    g_os_oalr_stats.pages_allocated.fetch_add(num_pages, std::memory_order_relaxed);
    uint64_t live = g_os_oalr_stats.live_pages.fetch_add(num_pages, std::memory_order_relaxed) + num_pages;
    uint64_t prev_peak = g_os_oalr_stats.peak_live_pages.load(std::memory_order_relaxed);
    while (live > prev_peak &&
           !g_os_oalr_stats.peak_live_pages.compare_exchange_weak(
               prev_peak, live, std::memory_order_relaxed)) {
    }

    t_last_os_page_error = ESHKOL_OS_PAGE_OK;
    if (out_page_size) *out_page_size = hooks.page_size;
    return ptr;
}

void os_free_pages_checked(void* base, size_t num_pages) {
    if (!base || num_pages == 0) return;
    eshkol_os_page_hooks_t hooks{};
    if (!os_page_hooks_snapshot(&hooks) || !hooks.free_pages) {
        t_last_os_page_error = ESHKOL_OS_PAGE_ERR_UNREGISTERED;
        return;
    }
    g_os_oalr_stats.free_calls.fetch_add(1, std::memory_order_relaxed);
    const int rc = hooks.free_pages(base, num_pages, hooks.user_ctx);
    if (rc != 0) {
        g_os_oalr_stats.contract_violations.fetch_add(1, std::memory_order_relaxed);
        t_last_os_page_error = ESHKOL_OS_PAGE_ERR_FREE_FAILED;
        return;
    }
    g_os_oalr_stats.pages_freed.fetch_add(num_pages, std::memory_order_relaxed);
    g_os_oalr_stats.live_pages.fetch_sub(num_pages, std::memory_order_relaxed);
}

static inline bool scope_is_inline(const arena_t* arena, const arena_scope_t* scope) {
    if (!arena || !arena->inline_scopes || arena->inline_scope_capacity == 0) return false;
    return scope >= arena->inline_scopes &&
           scope < (arena->inline_scopes + arena->inline_scope_capacity);
}

static arena_scope_t* alloc_arena_scope(arena_t* arena) {
    if (!arena) return nullptr;
    if (arena->page_backed) {
        if (arena->inline_scopes && arena->inline_scope_used < arena->inline_scope_capacity) {
            return &arena->inline_scopes[arena->inline_scope_used++];
        }
        return static_cast<arena_scope_t*>(os_alloc_pages_checked(1, nullptr));
    }
    return static_cast<arena_scope_t*>(malloc(sizeof(arena_scope_t)));
}

static void release_arena_scope(arena_t* arena, arena_scope_t* scope) {
    if (!scope) return;
    if (arena && scope_is_inline(arena, scope)) {
        if (arena->inline_scope_used > 0) {
            arena->inline_scope_used--;
        }
        return;
    }
    if (arena && arena->page_backed) {
        os_free_pages_checked(scope, 1);
        return;
    }
    free(scope);
}

}  // namespace

extern "C" int eshkol_os_install_page_hooks(const eshkol_os_page_hooks_t* hooks) {
    std::lock_guard<std::mutex> lock(g_os_page_registry.mu);
    if (!hooks) {
        g_os_page_registry.installed = false;
        g_os_page_registry.hooks = {};
        t_last_os_page_error = ESHKOL_OS_PAGE_OK;
        return ESHKOL_OS_PAGE_OK;
    }
    const bool pow2 = hooks->page_size >= 4096 &&
                      (hooks->page_size & (hooks->page_size - 1)) == 0;
    if (!pow2 || !hooks->alloc_pages || !hooks->free_pages) {
        t_last_os_page_error = ESHKOL_OS_PAGE_ERR_INVALID_ARG;
        return ESHKOL_OS_PAGE_ERR_INVALID_ARG;
    }
    g_os_page_registry.hooks = *hooks;
    g_os_page_registry.installed = true;
    t_last_os_page_error = ESHKOL_OS_PAGE_OK;
    return ESHKOL_OS_PAGE_OK;
}

extern "C" int eshkol_os_page_hooks_installed(void) {
    std::lock_guard<std::mutex> lock(g_os_page_registry.mu);
    return g_os_page_registry.installed ? 1 : 0;
}

extern "C" size_t eshkol_os_page_size(void) {
    std::lock_guard<std::mutex> lock(g_os_page_registry.mu);
    return g_os_page_registry.installed ? g_os_page_registry.hooks.page_size : 0;
}

extern "C" eshkol_os_page_status_t eshkol_os_oalr_last_error(void) {
    return t_last_os_page_error;
}

extern "C" void eshkol_os_oalr_clear_error(void) {
    t_last_os_page_error = ESHKOL_OS_PAGE_OK;
}

extern "C" void eshkol_os_oalr_get_stats(eshkol_os_oalr_stats_t* out) {
    if (!out) return;
    out->alloc_calls = g_os_oalr_stats.alloc_calls.load(std::memory_order_relaxed);
    out->free_calls = g_os_oalr_stats.free_calls.load(std::memory_order_relaxed);
    out->pages_allocated = g_os_oalr_stats.pages_allocated.load(std::memory_order_relaxed);
    out->pages_freed = g_os_oalr_stats.pages_freed.load(std::memory_order_relaxed);
    out->live_pages = g_os_oalr_stats.live_pages.load(std::memory_order_relaxed);
    out->peak_live_pages = g_os_oalr_stats.peak_live_pages.load(std::memory_order_relaxed);
    out->oom_failures = g_os_oalr_stats.oom_failures.load(std::memory_order_relaxed);
    out->contract_violations = g_os_oalr_stats.contract_violations.load(std::memory_order_relaxed);
}

extern "C" void eshkol_os_oalr_reset_stats(void) {
    g_os_oalr_stats.alloc_calls.store(0, std::memory_order_relaxed);
    g_os_oalr_stats.free_calls.store(0, std::memory_order_relaxed);
    g_os_oalr_stats.pages_allocated.store(0, std::memory_order_relaxed);
    g_os_oalr_stats.pages_freed.store(0, std::memory_order_relaxed);
    g_os_oalr_stats.live_pages.store(0, std::memory_order_relaxed);
    g_os_oalr_stats.peak_live_pages.store(0, std::memory_order_relaxed);
    g_os_oalr_stats.oom_failures.store(0, std::memory_order_relaxed);
    g_os_oalr_stats.contract_violations.store(0, std::memory_order_relaxed);
}

static bool reserve_arena_bytes(size_t bytes, const char* detail) {
    bool breach;
    const bool reserved = eshkol_track_arena_allocation(bytes, &breach);
    if (breach) eshkol_limit_enforce(ESHKOL_LIMIT_HEAP_HARD, detail);
    return reserved;
}

static void release_hosted_block(arena_block_t* block) {
    if (block_pool_put(block)) return;
#if ESHKOL_MEMORY_ABI_ACTIVE == ESHKOL_MEMORY_ABI_V2 && defined(_WIN32)
    _aligned_free(block->memory);
#else
    free(block->memory);
#endif
    free(block);
}

static arena_block_t* create_arena_block(size_t size) {
    if (eshkol_alloc_failpoint_fire(ESHKOL_ALLOC_FAILPOINT_ARENA_BLOCK)) {
        eshkol_error("Failed to allocate arena block memory of size %zu", size);
        return nullptr;
    }
    // SW-10: the process heap ceiling (ESHKOL_MAX_HEAP) is enforced here
    // because this is the ONE place the arena asks the OS for memory — every
    // other allocation is a bump of a pointer inside a block that already
    // exists. Checking here therefore costs one comparison per block (a
    // megabyte at a time by default), never one per object, and leaves the
    // bump-pointer fast path in arena_allocate_aligned() byte-for-byte as it
    // was. It cannot perturb any computation: it either admits the block or
    // ends the process.
    // An advisory breach still reserves the bytes. A counter overflow cannot.
    if (!reserve_arena_bytes(size, "arena block")) return nullptr;

    // Eshkol OS Phase U3: when OS page hooks are installed, allocate strictly
    // from zeroed OS pages with zero block-pool retention and zero malloc
    // fallback on exhaustion.
    eshkol_os_page_hooks_t page_hooks{};
    if (os_page_hooks_snapshot(&page_hooks)) {
        const size_t header_bytes = align_size(sizeof(arena_block_t), 16);
        if (size > SIZE_MAX - header_bytes ||
            (size + header_bytes) > SIZE_MAX - (page_hooks.page_size - 1)) {
            t_last_os_page_error = ESHKOL_OS_PAGE_ERR_INVALID_ARG;
            eshkol_track_deallocation(size);
            return nullptr;
        }
        const size_t total_needed = header_bytes + size;
        const size_t num_pages = (total_needed + page_hooks.page_size - 1) / page_hooks.page_size;
        size_t active_page_size = page_hooks.page_size;
        void* base = os_alloc_pages_checked(num_pages, &active_page_size);
        if (!base) {
            eshkol_track_deallocation(size);
            return nullptr;
        }
        const size_t usable_size = num_pages * active_page_size - header_bytes;
        if (usable_size > size &&
            !reserve_arena_bytes(usable_size - size, "os page arena block")) {
            os_free_pages_checked(base, num_pages);
            eshkol_track_deallocation(size);
            return nullptr;
        }
        arena_block_t* block = static_cast<arena_block_t*>(base);
        block->memory = static_cast<uint8_t*>(base) + header_bytes;
        block->size = usable_size;
        block->used = 0;
        block->next = nullptr;
        block->backing_base = base;
        block->backing_pages = num_pages;
        block->page_backed = true;
        block->dedicated = false;
        return block;
    }

    if (arena_block_t* pooled = block_pool_take(size)) {
        // Charged at the requested size above; charge the difference too, so
        // the tracker sees the block's true size (and the matching
        // deallocation in free_arena_block balances).
        if (pooled->size > size &&
            !reserve_arena_bytes(pooled->size - size, "pooled arena block")) {
            release_hosted_block(pooled);
            eshkol_track_deallocation(size);
            return nullptr;
        }
        return pooled;
    }

    arena_block_t* block = (arena_block_t*)malloc(sizeof(arena_block_t));
    if (!block) {
        eshkol_error("Failed to allocate arena block structure");
        eshkol_track_deallocation(size);
        return nullptr;
    }

#if ESHKOL_MEMORY_ABI_ACTIVE == ESHKOL_MEMORY_ABI_V2
    void* aligned_mem = nullptr;
#ifdef _WIN32
    aligned_mem = _aligned_malloc(size, 16);
#else
    if (posix_memalign(&aligned_mem, 16, size) != 0) aligned_mem = nullptr;
#endif
    block->memory = static_cast<uint8_t*>(aligned_mem);
#else
    block->memory = (uint8_t*)malloc(size);
#endif
    if (!block->memory) {
        eshkol_error("Failed to allocate arena block memory of size %zu", size);
        free(block);
        eshkol_track_deallocation(size);
        return nullptr;
    }

    block->size = size;
    block->used = 0;
    block->next = nullptr;
    block->backing_base = nullptr;
    block->backing_pages = 0;
    block->page_backed = false;
    block->dedicated = false;

    return block;
}

// Free an arena block
static void free_arena_block(arena_block_t* block) {
    if (block) {
        // Mirror of the create_arena_block() accounting, so a program that
        // allocates and releases in a loop is measured by what it HOLDS rather
        // than by everything it has ever touched. Without this pairing the
        // heap ceiling would degrade into a cap on cumulative allocation.
        eshkol_track_deallocation(block->size);
        if (block->page_backed) {
            void* base = block->backing_base;
            const size_t pages = block->backing_pages;
            os_free_pages_checked(base, pages);
            return;
        }
        release_hosted_block(block);
    }
}

// Arena creation and destruction
arena_t* arena_create(size_t default_block_size) {
    if (default_block_size < 1024) {
        default_block_size = 1024; // Minimum block size
    }

    arena_t* arena = nullptr;
    void* arena_page = nullptr;
    size_t arena_page_size = 0;
    const bool use_page_hooks = (eshkol_os_page_hooks_installed() != 0);

    if (use_page_hooks) {
        arena_page = os_alloc_pages_checked(1, &arena_page_size);
        if (!arena_page) {
            return nullptr;
        }
        arena = static_cast<arena_t*>(arena_page);
    } else {
        arena = (arena_t*)malloc(sizeof(arena_t));
        if (!arena) {
            eshkol_error("Failed to allocate arena structure");
            return nullptr;
        }
    }

    arena->current_block = create_arena_block(default_block_size);
    if (!arena->current_block) {
        if (use_page_hooks) {
            os_free_pages_checked(arena_page, 1);
        } else {
            free(arena);
        }
        return nullptr;
    }

    arena->adopted_blocks = nullptr;   // SW-74: filled only by arena_adopt_blocks()
    arena->current_scope = nullptr;
    arena->default_block_size = default_block_size;
    // The block's real size: one reused from the large-block pool can be
    // bigger than requested, and every release subtracts block->size.
    arena->total_allocated = arena->current_block->size;
    arena->alignment = DEFAULT_ALIGNMENT;
    arena->mutex = nullptr;
    arena->thread_safe = false;
    arena->bounded = false;
    arena->tape_parent = nullptr;
    arena->first_tape_child = nullptr;
    arena->next_tape_sibling = nullptr;
    arena->is_tape_arena = false;
    if (use_page_hooks) {
        arena->arena_backing_base = arena_page;
        arena->arena_backing_pages = 1;
        const size_t scope_off = align_size(sizeof(arena_t), alignof(arena_scope_t));
        if (arena_page_size > scope_off) {
            arena->inline_scopes = reinterpret_cast<arena_scope_t*>(
                static_cast<uint8_t*>(arena_page) + scope_off);
            arena->inline_scope_capacity = (arena_page_size - scope_off) / sizeof(arena_scope_t);
        } else {
            arena->inline_scopes = nullptr;
            arena->inline_scope_capacity = 0;
        }
        arena->inline_scope_used = 0;
        arena->page_backed = true;
    } else {
        arena->arena_backing_base = nullptr;
        arena->arena_backing_pages = 0;
        arena->inline_scopes = nullptr;
        arena->inline_scope_capacity = 0;
        arena->inline_scope_used = 0;
        arena->page_backed = false;
    }
    arena->chain_epoch = 0;
    arena->block_index = nullptr;

    eshkol_debug("Created arena with default block size %zu", default_block_size);
    return arena;
}

// ESH-0039 / v1.8: bounded, no-grow arena.
// Single fixed-capacity block; allocation never grows the arena. When the
// capacity is exhausted, arena_allocate* returns NULL (see the `bounded` guard
// in arena_allocate_aligned) rather than malloc'ing a new block. This is the
// embedded / hard-ceiling seam for v1.8; the hosted impl simply reuses
// arena_create for the one-shot backing block.
arena_t* arena_create_bounded(size_t capacity) {
    if (capacity < 1024) capacity = 1024;
    arena_t* arena = arena_create(capacity);
    if (!arena) return nullptr;
    arena->bounded = true;
    eshkol_debug("Created bounded arena with capacity %zu", capacity);
    return arena;
}

// Thread-safe arena creation
arena_t* arena_create_threadsafe(size_t default_block_size) {
    arena_t* arena = arena_create(default_block_size);
    if (!arena) {
        return nullptr;
    }

    void* mutex = eshkol_arena_mutex_create();
    if (!mutex) {
        eshkol_error("Failed to create mutex for thread-safe arena");
        arena_destroy(arena);
        return nullptr;
    }

    arena->mutex = mutex;
    arena->thread_safe = true;
    arena->bounded = false;

    eshkol_debug("Created thread-safe arena with default block size %zu", default_block_size);
    return arena;
}

// Thread-safety control functions
void arena_lock(arena_t* arena) {
    if (arena && arena->thread_safe && arena->mutex) {
        eshkol_arena_mutex_lock(arena->mutex);
    }
}

void arena_unlock(arena_t* arena) {
    if (arena && arena->thread_safe && arena->mutex) {
        eshkol_arena_mutex_unlock(arena->mutex);
    }
}

extern "C" void eshkol_string_invalidate_cache(void);
void arena_destroy(arena_t* arena) {
    if (!arena) return;

    while (arena->first_tape_child) {
        arena_t* child = arena->first_tape_child;
        arena->first_tape_child = child->next_tape_sibling;
        child->tape_parent = nullptr;
        child->next_tape_sibling = nullptr;
        arena_destroy(child);
    }
    if (arena->tape_parent) arena_unregister_tape_child(arena);

    // Destroy mutex if thread-safe
    if (arena->thread_safe && arena->mutex) {
        eshkol_arena_mutex_destroy(arena->mutex);
    }

    // Free all blocks. When arena poisoning is enabled (ESHKOL_ARENA_POISON),
    // fill each block's live bytes with the 0xCB sentinel BEFORE releasing it.
    // arena_destroy() is the teardown path for region arenas (region_pop ->
    // region_destroy -> arena_destroy), which — unlike scope pops — otherwise
    // hand memory back to the allocator untouched, so a stale interior pointer
    // into a popped region would silently read valid-looking data. Poisoning
    // here turns any such region use-after-free into an immediate crash at an
    // obvious 0xCB.. address, which is what the region-escape evacuator gates
    // rely on to distinguish a real fix from working by luck.
    const bool poison = eshkol_arena_poison_enabled() != 0;
    arena_block_t* block = arena->current_block;
    while (block) {
        arena_block_t* next = block->next;
        if (poison && block->memory && block->used > 0) {
            std::memset(block->memory, 0xCB, block->used);
        }
        free_arena_block(block);
        block = next;
    }

    // SW-74: blocks promoted into this arena from a pinned region
    // (arena_adopt_blocks) are owned here and die here. They are poisoned on
    // the same terms as the allocation chain, which is what makes a stale
    // continuation-held pointer into a promoted region read as 0xCB rather
    // than as plausible data once the enclosing scope has ended.
    block = arena->adopted_blocks;
    while (block) {
        arena_block_t* next = block->next;
        if (poison && block->memory && block->used > 0) {
            std::memset(block->memory, 0xCB, block->used);
        }
        free_arena_block(block);
        block = next;
    }
    arena->adopted_blocks = nullptr;

    // Free all scopes
    arena_scope_t* scope = arena->current_scope;
    while (scope) {
        arena_scope_t* parent = scope->parent;
        release_arena_scope(arena, scope);
        scope = parent;
    }
    arena->current_scope = nullptr;
    arena->inline_scope_used = 0;

    free(arena->block_index);
    arena->block_index = nullptr;

    eshkol_debug("Destroyed arena, freed %zu bytes", arena->total_allocated);
    if (arena->page_backed) {
        void* base = arena->arena_backing_base;
        const size_t pages = arena->arena_backing_pages;
        os_free_pages_checked(base, pages);
    } else {
        free(arena);
    }
    eshkol_string_invalidate_cache();
}

// Defined with the scope helpers below; allocation calls it while holding the
// arena mutex so worker ownership is recorded atomically with the bump.
static inline void arena_note_foreign_allocation(arena_t* arena);

// Core allocation function (thread-safe if arena was created with arena_create_threadsafe)
void* arena_allocate_aligned(arena_t* arena, size_t size, size_t alignment) {
    if (!arena || size == 0) return nullptr;

    // Lock if thread-safe arena
    arena_lock(arena);

    if (alignment == 0) alignment = DEFAULT_ALIGNMENT;
    if ((alignment & (alignment - 1)) != 0) {
        eshkol_error("Invalid arena alignment %zu: alignment must be a power of two", alignment);
        arena_unlock(arena);
        return nullptr;
    }
    if (size > SIZE_MAX - (alignment - 1)) {
        eshkol_error("Arena allocation size overflow: size=%zu alignment=%zu", size, alignment);
        arena_unlock(arena);
        return nullptr;
    }

    // Align the requested size and the absolute returned pointer address.
    size_t aligned_size = align_size(size, alignment);
    if (aligned_size > SIZE_MAX - (alignment - 1)) {
        eshkol_error("Arena allocation block size overflow: size=%zu alignment=%zu", size, alignment);
        arena_unlock(arena);
        return nullptr;
    }

    // Check if current block has enough space
    arena_block_t* block = arena->current_block;
    size_t current_used = align_block_offset(block, block->used, alignment);

    if (current_used + aligned_size > block->size) {
        // ESH-0039 / v1.8: bounded arenas never grow — a request that overflows
        // the fixed capacity fails instead of malloc'ing a new block.
        if (arena->bounded) {
            eshkol_warn("Bounded arena exhausted: request %zu bytes exceeds remaining capacity",
                        aligned_size);
            arena_unlock(arena);
            return nullptr;
        }
        // Need a new block (see kArenaGrowthBlockCeiling above).
        const size_t min_block_size = aligned_size + alignment - 1;
        const size_t growth_size = arena_next_growth_size(arena);
        const bool dedicated = min_block_size > growth_size / 2 &&
                               min_block_size > kArenaDedicatedMinBytes;
        const size_t new_block_size = dedicated ? min_block_size
                                    : (min_block_size > growth_size ? min_block_size
                                                                    : growth_size);

        arena_block_t* new_block = create_arena_block(new_block_size);
        if (!new_block) {
            eshkol_error("Failed to allocate new arena block of size %zu", new_block_size);
            arena_unlock(arena);
            return nullptr;
        }
        new_block->dedicated = dedicated;
        arena->total_allocated += new_block->size;  // see arena_create

        if (dedicated) {
            const size_t off = align_block_offset(new_block, 0, alignment);
            void* ptr = new_block->memory + off;
            const arena_scope_t* top = arena->current_scope;
            if (!top || top->block != arena->current_block) {
                // Every scope mark is older than current_block, so the slot
                // directly behind it is still inside every scope's span.
                new_block->used = off + aligned_size;
                new_block->next = arena->current_block->next;
                arena->current_block->next = new_block;
            } else {
                new_block->used = new_block->size;   // full: bump moves on
                new_block->next = arena->current_block;
                arena->current_block = new_block;
            }
            arena_chain_changed(arena);
            arena_note_foreign_allocation(arena);
            arena_unlock(arena);
            return ptr;
        }

        // Link the new growth block to the front
        new_block->next = arena->current_block;
        arena->current_block = new_block;
        arena_chain_changed(arena);

        block = new_block;
        current_used = align_block_offset(block, 0, alignment);
    }

    // Allocate from current block
    void* ptr = block->memory + current_used;
    block->used = current_used + aligned_size;

    // Unlock if thread-safe arena
    arena_note_foreign_allocation(arena);
    arena_unlock(arena);

    return ptr;
}

void* arena_allocate(arena_t* arena, size_t size) {
    return arena_allocate_aligned(arena, size, DEFAULT_ALIGNMENT);
}

void* arena_allocate_zeroed(arena_t* arena, size_t size) {
    void* ptr = arena_allocate(arena, size);
    if (ptr) {
        memset(ptr, 0, size);
    }
    return ptr;
}

// ─────────────────────────────────────────────────────────────────────────
// Concurrency invariant for scope-based reclamation
// ─────────────────────────────────────────────────────────────────────────
// A bump-allocator arena's scope stack (push mark / pop-rewind / commit) is
// intrinsically single-threaded: it is one per-arena LIFO of (block, used)
// marks, and a pop rewinds the arena's shared bump pointer and frees/poisons
// every block allocated since the matching push.
//
// While a work-stealing construct is active (parallel-map/-fold/-filter/
// -execute and async futures) every pool worker is pinned to the SAME
// thread-safe process arena (the #217 parallel-scope pin), so concurrent
// workers would push/pop/rewind that single scope stack simultaneously. That
// is doubly broken: (a) a data race on current_block / current_block->used /
// current_scope, and (b) a cross-thread LIFO violation — worker A's pop
// rewinds (and poisons/frees) memory worker B is still using, handing B a
// dangling / overlapping cons cell. Symptom: nondeterministic "car/cdr:
// argument is not a pair", SIGSEGV/SIGBUS, or a hang, but only once the input
// crosses the parallel threshold and the closure body uses scope-based
// reclamation (an internal named-let loop's per-iteration scope, or a builtin
// such as memv that brackets scratch in a push/pop pair). Per-op locking would
// fix (a) but not (b); the scope stack simply cannot be shared.
//
// Fix: on a pool worker operating on a thread-safe (shared) arena, scope
// operations degrade to COMMIT-ONLY — allocations are retained and the shared
// scope stack is left untouched. This is exactly ESH-0214b's documented safe
// fallback ("commit = correctness over reclamation"): per-iteration reclamation
// is deferred for the duration of parallel execution (the shared arena keeps
// the memory, released at its normal lifetime), which is correct and bounded by
// the parallel construct. Single-threaded arenas (main thread; the flat-RSS
// loop path) and non-thread-safe per-worker/region arenas are unaffected, so
// ESH-0214b reclamation is preserved everywhere it is actually safe.
static inline bool arena_scope_ops_are_commit_only(const arena_t* arena) {
    return arena && arena->thread_safe && arena_is_worker_thread();
}

/* A worker can allocate in the process-shared arena while the spawning thread
 * owns a destructive scope. Mark every enclosing scope before the allocation
 * is published; a later pop must then commit the span instead of rewinding
 * over the worker's live objects. The arena lock is held by the caller. */
static inline void arena_note_foreign_allocation(arena_t* arena) {
    if (!arena || !arena->thread_safe || !arena_is_worker_thread()) return;
    for (arena_scope_t* scope = arena->current_scope; scope; scope = scope->parent)
        scope->foreign_allocations = true;
}

// Scope management
bool arena_try_push_scope(arena_t* arena) {
    if (!arena) return false;
    // Concurrent pool worker on the shared arena: do not touch the shared scope
    // stack (see arena_scope_ops_are_commit_only). The matching pop/commit is
    // likewise a no-op, so push/pop stay balanced.
    if (arena_scope_ops_are_commit_only(arena)) return false;

    arena_lock(arena);

    arena_scope_t* scope = alloc_arena_scope(arena);
    if (!scope) {
        eshkol_error("Failed to allocate arena scope");
        arena_unlock(arena);
        return false;
    }

    scope->block = arena->current_block;
    scope->used = arena->current_block->used;
    scope->parent = arena->current_scope;
    scope->foreign_allocations = false;
    arena->current_scope = scope;

    arena_unlock(arena);

    eshkol_debug("Pushed arena scope");
    return true;
}

void arena_push_scope(arena_t* arena) {
    (void)arena_try_push_scope(arena);
}

// Internal pop returning 1 when the scope was actually rewound, or 0 when
// the span was committed/retained (foreign allocations, remembered refs, or
// commit-only mode) so surviving pointers remain valid at their original addresses.
static int arena_pop_scope_internal(arena_t* arena) {
    // Concurrent pool worker on the shared arena: commit-only. Retain the
    // iteration's allocations and leave the shared scope stack/bump pointer
    // untouched — rewinding here would free/poison memory a sibling worker is
    // still using (see arena_scope_ops_are_commit_only). Balances the no-op
    // push above.
    if (arena_scope_ops_are_commit_only(arena)) return 0;

    arena_lock(arena);

    if (!arena || !arena->current_scope) {
        eshkol_error("Attempted to pop arena scope with no matching push - "
                     "unbalanced scope operations risk memory corruption");
        if (arena) arena_unlock(arena);
        return 0;  // Graceful: skip the pop rather than kill the process
    }

    // Deferred store promotion: a slot outside this span still points into it
    // (its region has not yet discharged the record). Rewinding would leave the
    // slot dangling; retain the span instead.
    if (eshkol_region_remembered_in_span(arena, arena->current_scope)) {
        arena_commit_scope(arena);
        return 0;
    }

    arena_scope_t* scope = arena->current_scope;

    /* A worker allocation landed in this scope's span. Retain the whole span
     * and propagate the ownership fact outward; rewinding would invalidate a
     * live object that another thread may still read or extend. */
    if (scope->foreign_allocations) {
        if (scope->parent) scope->parent->foreign_allocations = true;
        arena->current_scope = scope->parent;
        release_arena_scope(arena, scope);
        arena_unlock(arena);
        return 0;
    }

    /* Bug-BB-class diagnostic: when the hosted poison hook is enabled, fill
     * the popped region with a recognisable sentinel byte (0xCB) before
     * releasing it. Any later dereference of a stale pointer into that region
     * will crash with an address that contains the byte 0xCB in obvious
     * positions, turning a silent SEGV at a random-looking mangled address
     * into a clear "this was an arena UAF" diagnosis.
     *
     * The hook is profile-provided: hosted builds currently back it with
     * ESHKOL_ARENA_POISON, while freestanding profiles can provide a target
     * policy without making runtime-core read process environment variables.
     */
    if (eshkol_arena_poison_enabled()) {
        // Poison anything between scope's saved-used and current block's
        // current-used, plus any blocks beyond scope->block.
        if (scope->block && scope->block == arena->current_block) {
            char* base = (char*)scope->block->memory + scope->used;
            size_t len = (arena->current_block->used > scope->used)
                       ? (arena->current_block->used - scope->used) : 0;
            std::memset(base, 0xCB, len);
        }
        // Walk extra blocks added after the scope and poison their used range.
        for (arena_block_t* b = arena->current_block; b && b != scope->block; b = b->next) {
            std::memset(b->memory, 0xCB, b->used);
        }
    }

    // Restore arena state to scope start
    const bool reclaimed_bytes =
        (arena->current_block != scope->block) ||
        (arena->current_block && arena->current_block->used > scope->used);

    // Free any blocks allocated after this scope
    arena_block_t* block = arena->current_block;
    while (block && block != scope->block) {
        arena_block_t* next = block->next;
        arena->total_allocated -= block->size;
        free_arena_block(block);
        block = next;
    }

    if (arena->current_block != scope->block) arena_chain_changed(arena);
    arena->current_block = scope->block;
    if (arena->current_block) {
        arena->current_block->used = scope->used;
    }

    arena->current_scope = scope->parent;
    release_arena_scope(arena, scope);
    if (reclaimed_bytes) {
        eshkol_string_invalidate_cache();
    }

    arena_unlock(arena);

    eshkol_debug("Popped arena scope");
    return 1;
}

void arena_pop_scope(arena_t* arena) {
    (void)arena_pop_scope_internal(arena);
}

// ═════════════════════════════════════════════════════════════════════════
// ESH-0214b: automatic per-iteration loop scope reclamation primitives
// ═════════════════════════════════════════════════════════════════════════

/* Discard the innermost scope record WITHOUT rewinding the arena: every
 * allocation made since the matching arena_push_scope is kept ("committed"
 * to the enclosing scope). This is the safe fallback the per-iteration loop
 * scoping uses when a loop-carried value was allocated inside the iteration
 * and therefore must survive it: the memory is retained (same behavior as
 * before this feature existed), but the scope stack stays balanced so
 * enclosing push/pop pairs keep their LIFO discipline. */
void arena_commit_scope(arena_t* arena) {
    // Concurrent pool worker on the shared arena: the no-op push left nothing on
    // the shared scope stack, and commit already means "retain allocations", so
    // there is nothing to do (see arena_scope_ops_are_commit_only).
    if (arena_scope_ops_are_commit_only(arena)) return;

    arena_lock(arena);
    if (!arena || !arena->current_scope) {
        eshkol_error("Attempted to commit arena scope with no matching push");
        if (arena) arena_unlock(arena);
        return;
    }
    arena_scope_t* scope = arena->current_scope;
    if (scope->parent && scope->foreign_allocations)
        scope->parent->foreign_allocations = true;
    arena->current_scope = scope->parent;
    release_arena_scope(arena, scope);
    arena_unlock(arena);
    eshkol_debug("Committed arena scope (allocations kept)");
}

/* SW-164: end the innermost scope, retaining the named header-prefixed objects.
 *
 * See arena_memory.h for the contract. The implementation is a two-phase copy
 * because a bump allocator cannot allocate BELOW its own high-water mark: the
 * survivors are staged out of the dying span into a reusable thread-local
 * buffer, the scope is popped (which rewinds the bump pointer and frees every
 * block added since the mark), and the survivors are then re-allocated at the
 * rewound mark and copied back. Cost is O(size of the RESULT), paid once per
 * bracketed operation — against a scratch footprint that is O(the operation's
 * intermediate work), which is the whole point.
 *
 * The staging buffer is thread-local and grows monotonically to the largest
 * retained set a thread has seen, so the steady state does no malloc at all. */
namespace {

struct RetainStagingBuffer {
    std::vector<uint8_t> bytes;
};

// One reusable staging buffer per thread. Retention brackets are strictly
// LIFO and never nest across a retention (the staged copy is consumed before
// the primitive returns), so a single buffer per thread is sufficient.
static RetainStagingBuffer& retain_staging() {
    static thread_local RetainStagingBuffer buf;
    return buf;
}

} // namespace

int arena_scope_end_retaining(arena_t* arena, void** objects, size_t n) {
    if (!arena) return 0;

    // Concurrent pool worker on the shared arena: the matching push was a
    // no-op and rewinding would free memory a sibling worker may still be
    // using, so this degenerates to a commit — retain everything, move no
    // pointers (see arena_scope_ops_are_commit_only).
    if (arena_scope_ops_are_commit_only(arena)) return 0;

    if (!arena->current_scope) {
        eshkol_error("arena_scope_end_retaining with no active arena scope - "
                     "unbalanced scope operations risk memory corruption");
        return 0;
    }

    // Phase 1 — stage. Read every survivor's header BEFORE the pop, because
    // the pop is what makes those bytes reusable. Objects that already live
    // below the scope mark are not staged: they outlive the rewind untouched,
    // and copying them would needlessly break pointer identity.
    RetainStagingBuffer& staging = retain_staging();
    staging.bytes.clear();

    // offsets[i] is the staged copy's offset into staging.bytes, or SIZE_MAX
    // for an entry that is not being moved (NULL, or already below the mark).
    size_t stack_offsets[8];
    void*  stack_old_payloads[8];
    std::vector<size_t> heap_offsets;
    std::vector<void*>  heap_old_payloads;
    size_t* offsets = stack_offsets;
    void** old_payloads = stack_old_payloads;
    if (n > (sizeof(stack_offsets) / sizeof(stack_offsets[0]))) {
        heap_offsets.resize(n);
        heap_old_payloads.resize(n);
        offsets = heap_offsets.data();
        old_payloads = heap_old_payloads.data();
    }

    bool any_staged = false;
    for (size_t i = 0; i < n; ++i) {
        offsets[i] = SIZE_MAX;
        old_payloads[i] = nullptr;
        void* payload = objects ? objects[i] : nullptr;
        if (!payload) continue;
        if (!arena_top_scope_contains(arena, payload)) continue;

        // Layout is read through the ESHKOL_GET_* accessor family, never
        // recomputed here: the object header is scheduled to change, and a
        // site that derives the offset itself is a site the migration can
        // miss (see scripts/abi_header_inventory.py).
        const uint8_t* base = (const uint8_t*)ESHKOL_GET_OBJECT_BASE(payload);
        const size_t total = ESHKOL_GET_OBJECT_TOTAL_SIZE(payload);
        const size_t off = staging.bytes.size();
        staging.bytes.insert(staging.bytes.end(), base, base + total);
        offsets[i] = off;
        old_payloads[i] = payload;
        any_staged = true;
    }

    if (!any_staged) {
        // Nothing to move: the plain rewind is the whole operation.
        arena_pop_scope(arena);
        return 1;
    }

    // Phase 2 — rewind. If the scope was committed/retained instead of rewound
    // (foreign allocations, remembered refs, or commit-only mode), all staged
    // survivors remain live at their original addresses; do not duplicate them.
    if (!arena_pop_scope_internal(arena)) {
        return 1;
    }

    // Phase 3 — re-allocate the survivors at the rewound mark and copy back.
    // All-or-nothing: if any survivor fails to re-allocate, clear every entry
    // and return 0 so callers never observe a partially reconstructed aggregate.
    for (size_t i = 0; i < n; ++i) {
        if (offsets[i] == SIZE_MAX) continue;
        uint8_t* staged = staging.bytes.data() + offsets[i];
        void* staged_payload = ESHKOL_GET_DATA_PTR(staged);
        const size_t total = ESHKOL_GET_OBJECT_TOTAL_SIZE(staged_payload);

        void* raw = arena_allocate_aligned(arena, total, ESHKOL_OBJECT_PAYLOAD_ALIGN);
        if (!raw) {
            eshkol_error("arena_scope_end_retaining: failed to re-allocate a "
                         "retained object of %zu bytes after rewind", total);
            for (size_t j = 0; j < n; ++j) {
                if (offsets[j] != SIZE_MAX) objects[j] = nullptr;
            }
            return 0;
        }
        std::memcpy(raw, staged, total);
        objects[i] = ESHKOL_GET_DATA_PTR(raw);
    }

    // Interior references BETWEEN retained objects are the CALLER's to
    // repair, and deliberately so: this primitive will not scan a retained
    // payload for word-sized values that look like old addresses. A bignum's
    // limb array is arbitrary 64-bit arithmetic data, and rewriting a limb
    // that merely collided with a stale address would corrupt a number with
    // no diagnostic — exactly the silent-wrong outcome the memory model must
    // not produce. Callers declare the whole retained set in one call, so
    // objects[] gives them every new address they need to re-point.

    return 1;
}

/* Does ptr point into memory allocated AFTER the innermost scope mark?
 * Blocks are head-inserted (arena->current_block is the newest), so the
 * post-mark span is: every block from current_block down to (but excluding)
 * scope->block, plus [scope->used, used) within scope->block itself. */
int arena_top_scope_contains(const arena_t* arena, const void* ptr) {
    if (!arena || !arena->current_scope || !ptr) return 0;
    const arena_scope_t* scope = arena->current_scope;
    const uint8_t* p = (const uint8_t*)ptr;
    for (const arena_block_t* b = arena->current_block; b; b = b->next) {
        if (b == scope->block) {
            return (p >= b->memory + scope->used) && (p < b->memory + b->used);
        }
        if (p >= b->memory && p < b->memory + b->used) return 1;
    }
    return 0;
}

/* SW-164: generalization of arena_top_scope_contains to an arbitrary scope
 * mark. Same block walk — blocks are head-inserted, so the post-mark span is
 * every block from current_block down to (but excluding) scope->block, plus
 * [scope->used, used) inside scope->block itself — but starting from a scope
 * the caller names rather than the innermost one. That is what lets a loop ask
 * "would popping the LOOP's scope reclaim this?" while an iteration scope is
 * still open inside it. A NULL scope degenerates to whole-arena containment. */
int arena_scope_span_contains(const arena_t* arena, const arena_scope_t* scope,
                              const void* ptr) {
    if (!arena || !ptr) return 0;
    if (!scope) return arena_contains(arena, ptr);
    const uint8_t* p = (const uint8_t*)ptr;
    for (const arena_block_t* b = arena->current_block; b; b = b->next) {
        if (b == scope->block) {
            return (p >= b->memory + scope->used) && (p < b->memory + b->used);
        }
        if (p >= b->memory && p < b->memory + b->used) return 1;
    }
    return 0;
}

/* Does ptr point into ANY live allocation of this arena?
 *
 * Scope-independent companion to arena_top_scope_contains: walks every block in
 * the chain and asks whether ptr lies below that block's high-water mark. This
 * is the residency test a caller needs BEFORE dereferencing an integer that
 * might be an arena pointer — see eshkol_ad_node_probe(), where the integer in
 * question may equally well be the bit pattern of a subnormal double. */
int arena_contains(const arena_t* arena, const void* ptr) {
    if (!arena || !ptr) return 0;
    const uint8_t* p = (const uint8_t*)ptr;
    for (const arena_block_t* b = arena->current_block; b; b = b->next) {
        if (p >= b->memory && p < b->memory + b->used) return 1;
    }
    return 0;
}

/* ═══════════════════════════════════════════════════════════════════════
 * SW-164: the per-iteration loop scope PROMOTES; it no longer gives up.
 *
 * ESH-0214b gave a self-tail loop a per-iteration arena scope so its transient
 * garbage is reclaimed at every back edge. It reclaimed only when NOTHING
 * flowing into the next iteration pointed into the ending iteration's span; if
 * anything did, it committed — retained the whole iteration, exactly as if the
 * feature were switched off — because there was no way to move a survivor out
 * of a span that was about to be rewound.
 *
 * That fallback is the common case, not the rare one: any loop that ACCUMULATES
 * builds its accumulator inside the iteration, so the accumulator always points
 * into the span, so the scope always commits and the loop always retains every
 * iteration. It happened to be invisible for loops whose accumulator is a
 * machine word or a small bignum (a few hundred bytes an iteration), and very
 * visible for one whose accumulator is an exact rational.
 *
 * The fix is to promote instead of to give up. A loop now opens a LOOP scope
 * once at entry (eshkol_arena_loop_scope_begin), outside the per-iteration
 * scope, and an escaping back edge:
 *
 *   1. deep-evacuates the loop-carried out-values out of everything above the
 *      LOOP mark — which is this iteration's garbage AND the previous
 *      iteration's promoted, now-dead accumulator — into a scratch arena;
 *   2. pops the iteration scope and the loop scope, rewinding the arena all the
 *      way back to the loop's entry mark;
 *   3. reopens the loop scope and copies the survivors back in.
 *
 * The arena and the scratch arena are the two halves of a semispace: the live
 * loop-carried set ping-pongs between them and everything else dies each pass,
 * so resident size is bounded by (live set × 2) instead of growing with the
 * iteration count. Cost is one deep copy of the LIVE set per escaping back
 * edge — proportional to what the iteration produced, never to what it
 * allocated to get there.
 *
 * The no-escape fast path is untouched: a plain pop, no copy, no scratch arena.
 * Soundness rests on the same codegen-side precondition the whole feature has
 * always rested on (loopBodyIterScopeSafe): a loop body admitted here cannot
 * leak a value into pre-existing structure, so the loop-carried out-values are
 * the ONLY roots into the span and moving them moves everything reachable.
 * ═══════════════════════════════════════════════════════════════════════ */

/* Deep evacuation lives with the region evacuator (lib/core/runtime_regions.cpp)
 * so there is exactly one copier, one forwarding map and one per-subtype
 * interior walk in the runtime. */
extern "C" int eshkol_arena_span_evacuate(eshkol_tagged_value_t* vals, uint64_t n,
                                          arena_t* target,
                                          const arena_t* span_arena,
                                          const arena_scope_t* span_scope);

namespace {

/* The registered LOOP scope for each arena with a loop currently running on
 * this thread. A stack, because loops nest. Thread-local because arena scopes
 * are: a worker thread's loop must never see the main thread's mark. */
struct LoopScopeRecord {
    arena_t* arena;
    arena_scope_t* scope;
    /* Bytes the last promotion had to copy — this loop's live set as most
     * recently measured. Drives the amortization rule below. */
    size_t last_live_bytes;
};

static std::vector<LoopScopeRecord>& loop_scopes() {
    static thread_local std::vector<LoopScopeRecord> stack;
    return stack;
}

/* The other half of the semispace: one scratch arena per thread, created on
 * the first escaping back edge and reused (arena_reset keeps its first block,
 * so the steady state does no malloc) until the thread ends. */
struct IterStagingArena {
    arena_t* arena = nullptr;
    ~IterStagingArena() { if (arena) arena_destroy(arena); }
};

static arena_t* iter_staging_arena() {
    static thread_local IterStagingArena holder;
    if (!holder.arena) holder.arena = arena_create(64 * 1024);
    return holder.arena;
}

/* Could any out-value point into the ending iteration's span?
 *
 * Deliberately conservative in the safe direction: only provably pointer-free
 * immediates (null / int64 / double / bool / char, plus the pointer-free
 * eof-object) skip the pointer check; every other type tag is treated as
 * potentially pointer-carrying. Misclassifying a non-pointer as a pointer costs
 * a promotion that was not needed, never a use-after-free. */
static bool iter_values_escape(const arena_t* arena,
                               const eshkol_tagged_value_t* vals, uint64_t n) {
    for (uint64_t i = 0; i < n; ++i) {
        const uint8_t t = vals[i].type;
        if (t <= ESHKOL_VALUE_CHAR || t == 0xFF) continue;
        const void* p = (const void*)(uintptr_t)vals[i].data.ptr_val;
        if (p && arena_top_scope_contains(arena, p)) return true;
    }
    return false;
}

/* Does the span above @p scope's mark (the innermost scope when @p scope is
 * NULL) hold state of the AD tape that is recording into @p arena?
 *
 * The recording tape is a root the loop-carried values do not show. Every node
 * it records stays reachable from tape->nodes[] for the tape's whole lifetime,
 * whatever the loop does with the node's VALUE afterwards: the value may be
 * consumed, or stored only in a structure that lives in another arena (a cons
 * cell from the global arena holding a node from the tape's arena), and either
 * way the out-values point nowhere near the node. Rewinding a span with such a
 * node recycles its address, the next iteration reallocates there, and every
 * earlier tape entry then aliases the newest node: the primal values stay
 * right, the gradient does not match the reference.
 *
 * Nodes are appended to the tape in creation order and allocated bump-ordered
 * from tape->owner_arena, so the span holds a recorded node exactly when it
 * holds the LAST recorded node. The node array grows from the same arena, so a
 * growth during the span leaves the array itself inside the span. */
static bool iter_span_holds_live_tape(const arena_t* arena, const arena_scope_t* scope) {
    const ad_tape_t* tape = __current_ad_tape;
    if (!tape || tape->owner_arena != arena) return false;
    const arena_scope_t* mark = scope ? scope : arena->current_scope;
    if (!mark) return false;
    if (tape->num_nodes > 0 && tape->nodes &&
        arena_scope_span_contains(arena, mark, tape->nodes[tape->num_nodes - 1])) {
        return true;
    }
    return tape->nodes && arena_scope_span_contains(arena, mark, tape->nodes);
}

/* Bytes @p arena has allocated above @p scope's mark: this loop's whole
 * footprint since it started, live and dead together. Same block walk as
 * arena_scope_span_contains. */
static size_t arena_span_bytes(const arena_t* arena, const arena_scope_t* scope) {
    if (!arena || !scope) return 0;
    size_t total = 0;
    for (const arena_block_t* b = arena->current_block; b; b = b->next) {
        if (b == scope->block) {
            return total + (b->used > scope->used ? b->used - scope->used : 0);
        }
        total += b->used;
    }
    return total;
}

/* Bytes currently held in @p arena's blocks. Used to measure a promotion's
 * live set after the fact: what landed in the scratch arena IS the live set. */
static size_t arena_used_bytes(const arena_t* arena) {
    if (!arena) return 0;
    size_t total = 0;
    for (const arena_block_t* b = arena->current_block; b; b = b->next) total += b->used;
    return total;
}

/* ─── When promotion is worth its cost ──────────────────────────────────────
 *
 * Promotion buys reclamation with a copy of the LIVE set, so it pays only when
 * the span it reclaims is bigger than the live set it copies. For a loop whose
 * accumulator is a value — an exact rational, a bignum, a string — that is
 * true almost every iteration: the span holds every superseded accumulator and
 * the live set is one of them.
 *
 * For a loop whose accumulator GROWS BY ACCRETION — consing onto a list,
 * extending a vector — it is not. There the span IS the live set: nothing in it
 * is garbage, and promoting on every back edge would copy the whole structure
 * every iteration and turn a linear loop into a quadratic one. That is a far
 * worse failure than the retention it would be curing.
 *
 * So promotion is gated the way a copying collector gates a minor collection:
 * only when the span has grown to a multiple of the last measured live set,
 * which makes the copying amortize to O(total allocation) — each promotion
 * copies at most half of what it reclaims. An accretion loop measures span
 * ≈ live on its first promotion and then never qualifies again, falling back
 * to exactly the pre-SW-164 retention. A value-accumulator loop qualifies every
 * few iterations and stays flat. The floor keeps very small loops from paying
 * for any of this. */
static const size_t kIterPromoteMinSpanBytes = 64u * 1024u;
static const size_t kIterPromoteSpanOverLive = 2u;

static bool iter_promotion_is_worthwhile(const arena_t* arena,
                                         const LoopScopeRecord& rec) {
    const size_t span = arena_span_bytes(arena, rec.scope);
    if (span < kIterPromoteMinSpanBytes) return false;
    if (rec.last_live_bytes == 0) return true;
    if (rec.last_live_bytes > span / kIterPromoteSpanOverLive) return false;
    return true;
}

/* The LOOP scope registered for @p arena, if the innermost one belongs to it
 * AND is exactly the parent of the scope now ending. Anything else means the
 * codegen did not open a loop scope for this loop (or the scope stack is not in
 * the shape this expects), in which case the caller falls back to the old
 * commit — retaining memory, which is always the safe direction. */
/* Drop registrations whose scope is no longer live on the arena.
 *
 * eshkol_arena_loop_scope_begin() runs once per loop activation and
 * eshkol_arena_iter_scope_finish() balances it on every exit the codegen
 * emits — but a NON-LOCAL exit (a raise unwinding through the loop, a guard
 * transferring out) reaches neither. Without this the abandoned record stays on
 * top of the stack forever, so every later loop on the thread compares its own
 * scope against a stale one, mismatches, and silently falls back to retention:
 * the reclamation would switch itself off for the rest of the run and say
 * nothing. Walking the arena's live scope chain and dropping records that are
 * no longer on it makes the registry self-healing. A freed scope record whose
 * address malloc has since reused reads as live here; that only costs the
 * mismatch check below, which then retains rather than rewinds. */
static void prune_dead_loop_scopes(const arena_t* arena) {
    std::vector<LoopScopeRecord>& stack = loop_scopes();
    while (!stack.empty()) {
        const LoopScopeRecord& top = stack.back();
        if (top.arena != arena) break;   /* another arena's loop: leave it */
        bool live = false;
        for (const arena_scope_t* sc = arena->current_scope; sc; sc = sc->parent) {
            if (sc == top.scope) { live = true; break; }
        }
        if (live) break;
        stack.pop_back();
    }
}

static arena_scope_t* registered_loop_scope(const arena_t* arena) {
    std::vector<LoopScopeRecord>& stack = loop_scopes();
    if (stack.empty()) return nullptr;
    const LoopScopeRecord& top = stack.back();
    if (top.arena != arena) return nullptr;
    return top.scope;
}

/* Steps 1-3 of the block comment above. @p reopen distinguishes a back edge
 * (reopen the loop scope for the next iteration) from the loop's exit (do not;
 * the survivors land in the scope that encloses the whole loop). */
static void iter_retain(arena_t* arena, bool reopen) {
    /* Give up on reclaiming this iteration, keeping the scope stack balanced —
     * the pre-SW-164 behavior. At a loop exit the loop scope is committed too
     * and unregistered, so the survivors keep their addresses in the scope that
     * encloses the whole loop. */
    arena_commit_scope(arena);
    if (!reopen) {
        arena_commit_scope(arena);
        if (!loop_scopes().empty()) loop_scopes().pop_back();
    }
}

/* Returns false only when the copy BACK out of the staging arena could not be
 * allocated (#713). vals then name complete copies in the staging arena, which
 * is left intact, and the caller raises the allocation error: the loop is
 * abandoned, so nothing reads those values after the raise, and the staging
 * arena is reset by the next loop that promotes. */
static bool iter_promote_and_rewind(arena_t* arena, arena_scope_t* loop_scope,
                                    eshkol_tagged_value_t* vals, uint64_t n,
                                    bool reopen) {
    arena_t* staging = iter_staging_arena();
    if (!staging) {
        iter_retain(arena, reopen);
        return true;
    }

    /* Stage into a COPY of the out-values. Nothing in the arena has moved yet,
     * so when the evacuator refuses (see EvacState::refuse — something in the
     * span must not be moved, a live AD tape node above all) the staged bytes
     * are simply dropped and the caller's values are still the originals. */
    std::vector<eshkol_tagged_value_t> staged(vals, vals + n);
    /* 1 = staged; 0 = refused; -1 = the staging copy could not be allocated
     * (#713) -- also a refusal: nothing has moved yet, so retaining the span
     * is complete recovery. */
    const int ok = eshkol_arena_span_evacuate(staged.data(), n, staging,
                                              arena, loop_scope);
    if (ok != 1) {
        arena_reset(staging);
        iter_retain(arena, reopen);
        return true;
    }

    /* What landed in the scratch arena IS this loop's live set; remember it so
     * the amortization gate above can compare the next span against it. */
    if (!loop_scopes().empty()) {
        loop_scopes().back().last_live_bytes = arena_used_bytes(staging);
    }

    arena_pop_scope(arena);   /* the ending iteration */
    arena_pop_scope(arena);   /* the loop scope: back to the loop's entry mark */

    if (reopen) {
        arena_push_scope(arena);
        loop_scopes().back().scope = arena->current_scope;
    } else {
        loop_scopes().pop_back();
    }

    /* Past the point of no return: the span is gone, so this copy back cannot
     * be refused — and cannot need to be. Everything now being copied was
     * produced by the copy OUT, which already accepted every object in it.
     * It CAN fail to allocate (#713): each value's copy back is a transaction,
     * so a value whose copy failed still names its complete staging copy. */
    const int back = eshkol_arena_span_evacuate(staged.data(), n, arena, staging, nullptr);
    for (uint64_t i = 0; i < n; ++i) vals[i] = staged[i];
    if (back == -1) return false;
    arena_reset(staging);
    return true;
}

} // namespace

/* Open a loop's LOOP scope. Called once per loop activation, in the setup block
 * that dominates the loop header, for a loop lowered onto the per-iteration
 * arena scope. Balanced by eshkol_arena_iter_scope_finish on every exit path. */
void eshkol_arena_loop_scope_begin(arena_t* arena) {
    if (!arena) return;
    /* Concurrent pool worker on the shared arena: scope ops are commit-only,
     * so there is no mark to register and nothing will ever be rewound. */
    if (arena_scope_ops_are_commit_only(arena)) return;
    /* A loop abandoned by a non-local exit never reached its finish; clear any
     * such record before registering this one (see prune_dead_loop_scopes). */
    prune_dead_loop_scopes(arena);
    arena_push_scope(arena);
    LoopScopeRecord rec;
    rec.arena = arena;
    rec.scope = arena->current_scope;
    rec.last_live_bytes = 0;
    loop_scopes().push_back(rec);
}

/* End a per-iteration loop scope at a TAIL-CALL BACK EDGE.
 *
 * vals/n are the values that flow OUT of the ending iteration: the freshly
 * evaluated loop arguments. They are rewritten IN PLACE when a promotion moves
 * them, so the caller must store the values back into the loop's parameter
 * slots after this returns — the originals no longer exist. */
void eshkol_arena_iter_scope_end(arena_t* arena, eshkol_tagged_value_t* vals, uint64_t n) {
    if (!arena) return;
    /* Concurrent pool worker on the shared arena: commit-only. The loop-entry
     * arena_push_scope was a no-op, so there is no per-iteration scope to end;
     * retain this iteration's allocations and never rewind the shared arena
     * (see arena_scope_ops_are_commit_only). Skips the escape test entirely,
     * which is the conservative (always-commit) direction anyway. */
    if (arena_scope_ops_are_commit_only(arena)) return;
    if (!arena->current_scope) {
        eshkol_error("iter_scope_end with no active arena scope - unbalanced loop scoping");
        return;
    }

    /* The recording tape holds nodes this iteration created: retain them
     * (see iter_span_holds_live_tape). Nothing in the span may be rewound. */
    if (iter_span_holds_live_tape(arena, nullptr)) {
        arena_commit_scope(arena);
        return;
    }

    if (!iter_values_escape(arena, vals, n)) {
        arena_pop_scope(arena);
        return;
    }

    arena_scope_t* loop_scope = registered_loop_scope(arena);
    if (!loop_scope || loop_scope != arena->current_scope->parent) {
        /* No loop scope in the expected shape: fall back to the pre-SW-164
         * behavior — retain this iteration, keep the scope stack balanced. */
        arena_commit_scope(arena);
        return;
    }

    /* Promotion rewinds the whole LOOP span, earlier iterations included. */
    if (iter_span_holds_live_tape(arena, loop_scope)) {
        arena_commit_scope(arena);
        return;
    }

    if (!iter_promotion_is_worthwhile(arena, loop_scopes().back())) {
        /* Not yet worth a copy of the live set (see the note above). Retain
         * this iteration; a later back edge, with more garbage behind it, will
         * reclaim these bytes too. */
        arena_commit_scope(arena);
        return;
    }

    if (!iter_promote_and_rewind(arena, loop_scope, vals, n, /*reopen=*/true)) {
        eshkol_raise_allocation_failure("loop reclamation", 0);
    }
}

/* End the FINAL iteration and close the loop: pops both the iteration scope and
 * the loop scope, promoting the loop's result out of them first. vals/n are the
 * values flowing out of the loop (its result); they are rewritten in place, so
 * the caller must use the values this leaves behind. */
void eshkol_arena_iter_scope_finish(arena_t* arena, eshkol_tagged_value_t* vals, uint64_t n) {
    if (!arena) return;
    if (arena_scope_ops_are_commit_only(arena)) return;
    if (!arena->current_scope) {
        eshkol_error("iter_scope_finish with no active arena scope - unbalanced loop scoping");
        return;
    }

    arena_scope_t* loop_scope = registered_loop_scope(arena);
    if (!loop_scope || loop_scope != arena->current_scope->parent) {
        /* Unexpected shape: end the iteration the old way. This loop is
         * leaving, so drop its registration if it is the one on top —
         * otherwise the abandoned record would disable promotion for every
         * later loop on this thread. */
        if (iter_values_escape(arena, vals, n) || iter_span_holds_live_tape(arena, nullptr))
            arena_commit_scope(arena);
        else arena_pop_scope(arena);
        std::vector<LoopScopeRecord>& stack = loop_scopes();
        if (!stack.empty() && stack.back().arena == arena &&
            stack.back().scope == loop_scope) {
            stack.pop_back();
        }
        return;
    }

    /* Nodes the recording tape holds anywhere in the loop's span keep the
     * whole span: commit both scopes instead of rewinding them. */
    if (iter_span_holds_live_tape(arena, loop_scope)) {
        iter_retain(arena, /*reopen=*/false);
        return;
    }

    /* Unlike a back edge there is no fast path here: even when nothing points
     * into the FINAL iteration, the loop scope still holds whatever earlier
     * back edges promoted into it, and the result is very often one of those.
     * It has to be staged out before the loop scope is rewound. */
    if (!iter_promote_and_rewind(arena, loop_scope, vals, n, /*reopen=*/false)) {
        eshkol_raise_allocation_failure("loop reclamation", 0);
    }
}

void arena_reset(arena_t* arena) {
    if (!arena) return;

    while (arena->first_tape_child) {
        arena_t* child = arena->first_tape_child;
        arena->first_tape_child = child->next_tape_sibling;
        child->tape_parent = nullptr;
        child->next_tape_sibling = nullptr;
        arena_destroy(child);
    }

    // SW-74: a reset discards everything this arena holds, and adopted blocks
    // (promoted from a pinned region) are held by this arena, so they go too.
    // Keeping them would make reset a partial rewind and leave the promoted
    // bytes unreachable but still charged.
    {
        arena_block_t* adopted = arena->adopted_blocks;
        while (adopted) {
            arena_block_t* next = adopted->next;
            arena->total_allocated -= adopted->size;
            free_arena_block(adopted);
            adopted = next;
        }
        arena->adopted_blocks = nullptr;
    }

    // Reset all blocks except the first one
    arena_block_t* first_block = nullptr;
    arena_block_t* block = arena->current_block;

    // Keep the oldest growth block (the arena's first block). A dedicated
    // block linked behind the first block can sit at the tail; it is freed.
    while (block) {
        if (!block->dedicated) first_block = block;
        block = block->next;
    }

    // Free all blocks except the first
    block = arena->current_block;
    while (block) {
        arena_block_t* next = block->next;
        if (block != first_block) {
            arena->total_allocated -= block->size;
            free_arena_block(block);
        }
        block = next;
    }

    arena_chain_changed(arena);

    // Reset first block
    if (first_block) {
        first_block->used = 0;
        first_block->next = nullptr;
        arena->current_block = first_block;
    }

    // Clear all scopes
    arena_scope_t* scope = arena->current_scope;
    while (scope) {
        arena_scope_t* parent = scope->parent;
        release_arena_scope(arena, scope);
        scope = parent;
    }
    arena->current_scope = nullptr;
    arena->inline_scope_used = 0;
    eshkol_string_invalidate_cache();

    eshkol_debug("Reset arena");
}

void arena_register_tape_child(arena_t* parent, arena_t* child) {
    if (!parent || !child || parent == child) return;
    arena_lock(parent);
    child->tape_parent = parent;
    child->next_tape_sibling = parent->first_tape_child;
    parent->first_tape_child = child;
    child->is_tape_arena = true;
    arena_unlock(parent);
}

void arena_unregister_tape_child(arena_t* child) {
    if (!child || !child->tape_parent) return;
    arena_t* parent = child->tape_parent;
    arena_lock(parent);
    arena_t** cursor = &parent->first_tape_child;
    while (*cursor && *cursor != child) cursor = &(*cursor)->next_tape_sibling;
    if (*cursor == child) *cursor = child->next_tape_sibling;
    arena_unlock(parent);
    child->tape_parent = nullptr;
    child->next_tape_sibling = nullptr;
}

// SW-74: zero-copy promotion of a pinned region's arena into the arena that
// encloses it. See arena_memory.h for the contract and the VM analogue
// (vm_evac_promote_all_blocks, lib/backend/vm_region_evac.c).
//
// The moved chain is spliced onto dst->adopted_blocks rather than onto
// dst->current_block for one reason that matters: dst is usually still being
// allocated into, and both allocation (arena_allocate_aligned) and rewind
// (arena_pop_scope, arena_reset) walk the current_block chain. Splicing there
// would either hand a later allocation a pointer INTO memory a live
// continuation still reads, or let a scope pop free it early. The adopted list
// is walked by nothing but teardown.
size_t arena_adopt_blocks(arena_t* dst, arena_t* src) {
    if (!dst || !src || dst == src) return 0;

    arena_lock(src);
    arena_block_t* chain = src->current_block;
    arena_block_t* also = src->adopted_blocks;
    src->current_block = nullptr;
    src->adopted_blocks = nullptr;
    arena_chain_changed(src);
    arena_unlock(src);

    if (!chain && !also) return 0;

    // A region that was itself a promotion target (nested pinned regions pop
    // innermost-first) carries adopted blocks of its own; they promote onward
    // in the same move, so an N-deep pinned nest costs one splice per level and
    // never a copy.
    arena_block_t* tail = chain;
    if (tail) {
        while (tail->next) tail = tail->next;
        tail->next = also;
    } else {
        chain = also;
    }

    size_t moved = 0;
    arena_block_t* last = chain;
    for (arena_block_t* b = chain; b; b = b->next) {
        moved += b->size;
        last = b;
    }

    arena_lock(dst);
    last->next = dst->adopted_blocks;
    dst->adopted_blocks = chain;
    dst->total_allocated += moved;
    arena_unlock(dst);

    // src->total_allocated is deliberately left alone: src is on its way to
    // arena_destroy(), and decrementing it would only make the debug line
    // printed there disagree with what the arena actually held.
    return moved;
}

// ─── Ownership index ──────────────────────────────────────────────────────
// A sorted array of the chain's block ranges. Blocks never overlap, so the
// block that can hold p is the last one starting at or below p; whether p is
// inside a live allocation is then read from that block's CURRENT `used`
// (bump allocation advances `used` without changing the chain, so it is not
// copied into the index). Arenas whose control page comes from OS page hooks
// keep the walk: the index would need a heap allocation they never make.
namespace {
struct ArenaIndexEntry {
    uintptr_t lo;
    const arena_block_t* block;
};
struct ArenaBlockIndex {
    uint64_t epoch;
    size_t n;
    size_t cap;
    ArenaIndexEntry e[1];
};
std::atomic<uint64_t> g_arena_index_rebuilds{0};

ArenaBlockIndex* arena_index_current(arena_t* arena) {
    ArenaBlockIndex* idx = static_cast<ArenaBlockIndex*>(arena->block_index);
    if (idx && idx->epoch == arena->chain_epoch) return idx;
    size_t n = 0;
    for (const arena_block_t* b = arena->current_block; b; b = b->next) ++n;
    if (!idx || idx->cap < n) {
        const size_t cap = n < 8 ? 8 : n * 2;
        auto* grown = static_cast<ArenaBlockIndex*>(
            std::malloc(sizeof(ArenaBlockIndex) + (cap - 1) * sizeof(ArenaIndexEntry)));
        if (!grown) return nullptr;
        std::free(idx);
        idx = grown;
        idx->cap = cap;
        arena->block_index = idx;
    }
    size_t i = 0;
    for (const arena_block_t* b = arena->current_block; b; b = b->next) {
        idx->e[i].lo = reinterpret_cast<uintptr_t>(b->memory);
        idx->e[i].block = b;
        ++i;
    }
    idx->n = n;
    std::sort(idx->e, idx->e + n, [](const ArenaIndexEntry& a, const ArenaIndexEntry& b) {
        return a.lo < b.lo;
    });
    idx->epoch = arena->chain_epoch;
    g_arena_index_rebuilds.fetch_add(1, std::memory_order_relaxed);
    return idx;
}
}  // namespace

int arena_owns_ptr(arena_t* arena, const void* p) {
    if (!arena || !p) return 0;
    if (arena->page_backed) return arena_contains(arena, p);
    const ArenaBlockIndex* idx = arena_index_current(arena);
    if (!idx) return arena_contains(arena, p);
    const uintptr_t q = reinterpret_cast<uintptr_t>(p);
    size_t lo = 0, hi = idx->n;   // first entry with e.lo > q
    while (lo < hi) {
        const size_t mid = lo + (hi - lo) / 2;
        if (idx->e[mid].lo <= q) lo = mid + 1; else hi = mid;
    }
    if (lo == 0) return 0;
    const ArenaIndexEntry& cand = idx->e[lo - 1];
    return q < cand.lo + cand.block->used ? 1 : 0;
}

uint64_t arena_owns_ptr_index_rebuilds(void) {
    return g_arena_index_rebuilds.load(std::memory_order_relaxed);
}

// Statistics
size_t arena_get_used_memory(const arena_t* arena) {
    if (!arena) return 0;

    size_t used = 0;
    arena_block_t* block = arena->current_block;
    while (block) {
        used += block->used;
        block = block->next;
    }
    return used;
}

size_t arena_get_total_memory(const arena_t* arena) {
    return arena ? arena->total_allocated : 0;
}

size_t arena_get_block_count(const arena_t* arena) {
    if (!arena) return 0;

    size_t count = 0;
    arena_block_t* block = arena->current_block;
    while (block) {
        count++;
        block = block->next;
    }
    return count;
}

// List-specific allocation functions
arena_cons_cell_t* arena_allocate_cons_cell(arena_t* arena) {
    return (arena_cons_cell_t*)arena_allocate_aligned(arena, sizeof(arena_cons_cell_t),
                                                     alignof(arena_cons_cell_t));
}

void* arena_allocate_list_node(arena_t* arena, size_t element_size, size_t count) {
    if (count != 0 && element_size > SIZE_MAX / count) {
        eshkol_error("Arena list-node allocation overflow: element_size=%zu count=%zu",
                     element_size, count);
        return nullptr;
    }
    return arena_allocate(arena, element_size * count);
}
