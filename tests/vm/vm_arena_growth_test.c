/* VM arena block growth and dedicated large blocks: block counts and bytes,
 * never timing. */
#include "../../lib/backend/vm_arena.h"

static int fail(const char* m) {
    fprintf(stderr, "FAIL: %s\n", m);
    return 1;
}

static size_t log2_ceil(size_t v) {
    size_t r = 0;
    while (((size_t)1 << r) < v) ++r;
    return r;
}

int main(void) {
    const size_t mib = (size_t)1 << 20;

    /* Growth: O(log N) blocks for N bytes of small allocations. */
    VmArena a;
    vm_arena_init(&a, VM_ARENA_DEFAULT_BLOCK_SIZE);
    const size_t n = 1600000, bytes = 48;
    for (size_t i = 0; i < n; ++i)
        if (!vm_arena_alloc(&a, bytes)) return fail("growth: allocation failed");
    printf("growth: %zu bytes in %d blocks\n", n * bytes, a.n_blocks);
    if ((size_t)a.n_blocks > log2_ceil(n * bytes / VM_ARENA_DEFAULT_BLOCK_SIZE) + 2)
        return fail("growth: block count not logarithmic in bytes allocated");
    vm_arena_destroy(&a);
    puts("PASS: VM block count logarithmic in bytes allocated");

    /* Dedicated: a large request costs its own size, leaves the bump block in
     * place, and does not set the next growth block's size. */
    VmArena b;
    vm_arena_init(&b, VM_ARENA_DEFAULT_BLOCK_SIZE);
    unsigned char* first = (unsigned char*)vm_arena_alloc(&b, 16);
    size_t before = b.total_allocated;
    for (int i = 0; i < 4; ++i)
        if (!vm_arena_alloc(&b, 40 * mib)) return fail("dedicated: large allocation failed");
    if (b.total_allocated - before != 4 * 40 * mib)
        return fail("dedicated: a 40 MiB request reserved more than its own size");
    unsigned char* next = (unsigned char*)vm_arena_alloc(&b, 16);
    if (next != first + 16) return fail("dedicated: bump allocation did not continue");
    size_t mid = b.total_allocated;
    for (int i = 0; i < 1024; ++i) vm_arena_alloc(&b, 16);
    if (b.total_allocated - mid > 2 * VM_ARENA_DEFAULT_BLOCK_SIZE)
        return fail("dedicated: a large block set the next growth block's size");
    vm_arena_destroy(&b);
    puts("PASS: VM large requests get dedicated blocks of their own size");

    /* Reset: after growing to the 64 MiB block ceiling, a reset retains one
     * base-size block, and growth starts again from the base size -- every
     * round, so repeated resets never hold or resume from the largest block. */
    VmArena c;
    vm_arena_init(&c, VM_ARENA_DEFAULT_BLOCK_SIZE);
    for (int round = 0; round < 3; ++round) {
        while (c.current->size < VM_ARENA_GROWTH_BLOCK_CEILING)
            if (!vm_arena_alloc(&c, 4096)) return fail("reset: growth allocation failed");
        if (!vm_arena_alloc(&c, 40 * mib)) return fail("reset: dedicated allocation failed");
        vm_arena_reset(&c);
        if (c.n_blocks != 1 || c.total_allocated != VM_ARENA_DEFAULT_BLOCK_SIZE ||
            c.current->size != VM_ARENA_DEFAULT_BLOCK_SIZE || c.total_used != 0)
            return fail("reset: retained more than one base-size block");
        if (round == 0)
            printf("reset: %zu bytes retained in %d block\n", c.total_allocated, c.n_blocks);
        for (size_t used = 0; used < 3 * VM_ARENA_DEFAULT_BLOCK_SIZE; used += 64)
            if (!vm_arena_alloc(&c, 64)) return fail("reset: allocation after reset failed");
        if (c.total_allocated > 8 * VM_ARENA_DEFAULT_BLOCK_SIZE)
            return fail("reset: growth after a reset did not restart from the base size");
    }
    vm_arena_destroy(&c);
    puts("PASS: VM arena reset retains one base-size block and restarts growth");
    puts("RESULT: PASS");
    return 0;
}
