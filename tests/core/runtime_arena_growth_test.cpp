// Arena block growth, dedicated large blocks, the large-block pool bound at
// region exit, and the indexed ownership test. Every check counts blocks,
// bytes or index rebuilds: nothing here depends on timing.

#include "../../lib/core/arena_memory.h"

#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

namespace {

int fail(const char* message) {
    std::cerr << "FAIL: " << message << '\n';
    return 1;
}

void pass(const char* message) { std::cout << "PASS: " << message << '\n'; }

constexpr size_t kMiB = (size_t)1 << 20;

size_t log2_ceil(size_t v) {
    size_t r = 0;
    while (((size_t)1 << r) < v) ++r;
    return r;
}

// Build a list of n cons cells (car = 1..n) in arena a.
eshkol_tagged_value_t build_list(arena_t* a, int64_t n) {
    eshkol_tagged_value_t tail{};
    tail.type = ESHKOL_VALUE_NULL;
    for (int64_t i = n; i >= 1; --i) {
        arena_tagged_cons_cell_t* c = arena_allocate_cons_with_header(a);
        if (!c) { tail.type = ESHKOL_VALUE_NULL; return tail; }
        c->car.type = ESHKOL_VALUE_INT64;
        c->car.flags = 0;
        c->car.reserved = 0;
        c->car.data.int_val = i;
        c->cdr = tail;
        tail = eshkol_tagged_value_t{};
        tail.type = ESHKOL_VALUE_HEAP_PTR;
        tail.data.ptr_val = reinterpret_cast<uint64_t>(c);
    }
    return tail;
}

int64_t sum_list(eshkol_tagged_value_t v) {
    int64_t s = 0;
    while (v.type == ESHKOL_VALUE_HEAP_PTR && v.data.ptr_val) {
        auto* c = reinterpret_cast<arena_tagged_cons_cell_t*>(v.data.ptr_val);
        s += c->car.data.int_val;
        v = c->cdr;
    }
    return s;
}

// One `with-region` exit: R result pairs and G garbage pairs in a region with
// the default block size. Reports the region's block count at exit, the
// index rebuilds the exit's evacuation performed, and the result checksum.
struct ExitProbe {
    size_t blocks;
    uint64_t rebuilds;
    int64_t sum;
};

ExitProbe region_exit(int64_t result_pairs, int64_t garbage_pairs) {
    ExitProbe p{};
    eshkol_region_t* r = region_create("exit_probe", 0);
    region_push(r);
    eshkol_tagged_value_t kept = build_list(r->arena, result_pairs);
    eshkol_tagged_value_t dropped = build_list(r->arena, garbage_pairs);
    (void)dropped;
    p.blocks = arena_get_block_count(r->arena);
    const uint64_t before = arena_owns_ptr_index_rebuilds();
    eshkol_tagged_value_t out = region_escape_tagged_value(kept);
    p.rebuilds = arena_owns_ptr_index_rebuilds() - before;
    region_pop();
    p.sum = sum_list(out);
    return p;
}

}  // namespace

int main() {
    // ─── 1. Growth: O(log N) blocks for N bytes of small allocations ────────
    {
        arena_t* a = arena_create(8192);
        const size_t n = 1600000, bytes = 32;
        for (size_t i = 0; i < n; ++i) {
            if (!arena_allocate(a, bytes)) return fail("growth: allocation failed");
        }
        const size_t blocks = arena_get_block_count(a);
        const size_t bound = log2_ceil(n * bytes / 8192) + 2;
        std::cout << "growth: " << n * bytes << " bytes in " << blocks << " blocks\n";
        if (blocks > bound) return fail("growth: block count not logarithmic in bytes allocated");
        if (arena_get_total_memory(a) > 2 * n * bytes + 64 * kMiB)
            return fail("growth: reserved more than twice the bytes used");
        arena_destroy(a);
        pass("block count logarithmic in bytes allocated");
    }

    // ─── 2. Dedicated blocks: large requests cost their own size ────────────
    {
        arena_t* a = arena_create(8192);
        auto* first = static_cast<uint8_t*>(arena_allocate(a, 16));
        const size_t before = arena_get_total_memory(a);
        for (int i = 0; i < 4; ++i) {
            if (!arena_allocate(a, 40 * kMiB)) return fail("dedicated: large allocation failed");
        }
        const size_t large_cost = arena_get_total_memory(a) - before;
        if (large_cost > 4 * (40 * kMiB + 4096))
            return fail("dedicated: a 40 MiB request reserved more than its own size");
        // No scope mark lies in the current block, so the dedicated blocks sit
        // behind it and small allocations continue where they left off.
        auto* next = static_cast<uint8_t*>(arena_allocate(a, 16));
        if (next != first + 16) return fail("dedicated: bump allocation did not continue in the current block");
        // The growth size ignores the large blocks: filling the current block
        // starts a growth block of twice the default size, not 64 MiB.
        const size_t mid = arena_get_total_memory(a);
        for (int i = 0; i < 1024; ++i) arena_allocate(a, 16);
        if (arena_get_total_memory(a) - mid > 2 * 8192 + 64)
            return fail("dedicated: a large block set the next growth block's size");
        arena_destroy(a);

        // Under a scope whose mark is in the current block, the dedicated block
        // is freed by the scope pop like any other allocation inside the scope.
        arena_t* b = arena_create(8192);
        arena_allocate(b, 16);
        const size_t held = arena_get_total_memory(b);
        arena_push_scope(b);
        void* big = arena_allocate(b, 8 * kMiB);
        if (!big || !arena_owns_ptr(b, big)) return fail("dedicated: scoped large allocation not owned");
        arena_allocate(b, 16);
        arena_pop_scope(b);
        if (arena_get_total_memory(b) != held) return fail("dedicated: scope pop did not free the dedicated block");
        arena_destroy(b);
        pass("large requests get dedicated blocks of their own size");
    }

    // ─── 3. Indexed ownership agrees with the chain walk ───────────────────
    {
        arena_t* a = arena_create(8192);
        std::vector<uint8_t*> ptrs;
        for (int i = 0; i < 200000; ++i) {
            auto* p = static_cast<uint8_t*>(arena_allocate(a, (i % 97 == 0) ? 100000 : 24));
            if (!p) return fail("index: allocation failed");
            if (i % 50 == 0) ptrs.push_back(p);
        }
        std::mt19937_64 rng(997);
        uint8_t* foreign = new uint8_t[64];
        for (uint8_t* p : ptrs) {
            const uint8_t* probes[] = {p, p + 8, p - 1, foreign, p + (rng() % 4096)};
            for (const uint8_t* q : probes) {
                if ((arena_owns_ptr(a, q) != 0) != (arena_contains(a, q) != 0))
                    return fail("index: indexed ownership disagrees with the chain walk");
            }
        }
        delete[] foreign;
        // Lookups between chain changes reuse the index.
        const uint64_t r0 = arena_owns_ptr_index_rebuilds();
        for (int i = 0; i < 1000; ++i) arena_owns_ptr(a, ptrs[i % ptrs.size()]);
        if (arena_owns_ptr_index_rebuilds() != r0) return fail("index: rebuilt without a chain change");
        // A new block is seen by the next lookup.
        void* fresh = arena_allocate(a, 1 << 20);
        if (!arena_owns_ptr(a, fresh)) return fail("index: newly linked block not owned");
        arena_destroy(a);
        pass("indexed ownership matches the block chain");
    }

    // ─── 4. Region exit: cost set by the result, not the garbage ───────────
    {
        const ExitProbe small = region_exit(10000, 0);
        const ExitProbe large = region_exit(10000, 1600000);
        std::cout << "exit: blocks " << small.blocks << " -> " << large.blocks
                  << ", index rebuilds during exit " << small.rebuilds << " -> " << large.rebuilds << '\n';
        if (small.sum != 50005000 || large.sum != 50005000) return fail("exit: result checksum");
        if (large.rebuilds > 1 || small.rebuilds > 1)
            return fail("exit: evacuation rebuilt the ownership index more than once");
        if (large.blocks > small.blocks + log2_ceil(1600000ull * 48 / 8192) + 2)
            return fail("exit: region block count not logarithmic in the garbage");
        pass("region exit performs a bounded number of index builds");
    }

    // ─── 5. The large-block pool is bounded after a region exits ───────────
    {
        eshkol_region_t* r = region_create("pool_probe", 0);
        region_push(r);
        for (size_t i = 0; i < 12000000; ++i) {
            if (!region_allocate(32)) return fail("pool: allocation failed");
        }
        region_pop();
        const size_t pooled = arena_block_pool_bytes();
        std::cout << "pool: " << pooled / kMiB << " MiB retained after region exit\n";
        if (pooled > ARENA_BLOCK_POOL_REGION_EXIT_RETAIN)
            return fail("pool: region exit left more than the retained bound in the pool");
        pass("block pool trimmed at region exit");
    }

    std::cout << "RESULT: PASS\n";
    return 0;
}
