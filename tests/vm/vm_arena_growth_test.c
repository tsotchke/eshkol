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
    puts("RESULT: PASS");
    return 0;
}
