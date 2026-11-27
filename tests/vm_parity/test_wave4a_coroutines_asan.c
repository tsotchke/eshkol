/* Standalone C11 ownership and stack-image lifecycle checks.
 * clang -std=c11 -Wall -Wextra -Werror -fsanitize=address,undefined -g \
 *   tests/vm_parity/test_wave4a_coroutines_asan.c -o <out>/coroutines-asan
 * The differential corpus additionally exercises the full VM dispatcher.
 */
#include <assert.h>
#include <stdio.h>
#define VM_COROUTINE_ENGINE_ONLY 1
#include "../../lib/backend/vm_coroutine_ext.c"

/* A saved operand/frame/handler/wind image with a multi-step program counter.
 * The engine owns opaque images; the VM adapter uses VmContinuation here. */
typedef struct {
    int pc, frames, handlers, winds;
    int64_t operands[64];
} TestImage;

static void lifecycle(void) {
    VmCoroutineRuntime rt = {0};
    assert(!rt.current);
    VmCoroutine* co = vm_co_create(&rt, 11);
    assert(co && vm_co_find(&rt, co->handle) == co);
    assert(co->state == VM_CO_SUSPENDED && rt.created == 1 && rt.handles_open == 1);
    assert(vm_co_reserve(co, sizeof(TestImage)));
    TestImage* image = (TestImage*)co->image;
    memset(image, 0, sizeof(*image));
    image->frames = 12; image->handlers = 2; image->winds = 3;
    vm_co_enter(&rt, co);
    assert(rt.current == co && co->state == VM_CO_RUNNING);
    assert(rt.live == 1 && rt.peak_live == 1);
    for (int i = 0; i < 64; ++i) {
        image->pc = i;
        image->operands[i] = i * 7;
        vm_co_leave(&rt, VM_CO_SUSPENDED);
        assert(!rt.current && co->state == VM_CO_SUSPENDED);
        assert(vm_co_release(&rt, co) == -1);
        vm_co_enter(&rt, co);
        assert(image->pc == i && image->operands[i] == i * 7);
        assert(image->frames == 12 && image->handlers == 2 && image->winds == 3);
    }
    VmCoroutine* child = vm_co_create(&rt, 12);
    assert(child && vm_co_reserve(child, sizeof(TestImage)));
    vm_co_enter(&rt, child);
    assert(rt.current == child && child->resumer == co && co->state == VM_CO_NORMAL);
    assert(vm_co_release(&rt, co) == -1 && vm_co_release(&rt, child) == -1);
    vm_co_leave(&rt, VM_CO_FAILED);
    assert(rt.current == co && co->state == VM_CO_RUNNING);
    assert(child->state == VM_CO_FAILED && !child->image && rt.live == 1);
    assert(vm_co_release(&rt, child) == 1);
    vm_co_leave(&rt, VM_CO_DONE);
    assert(rt.live == 0 && rt.peak_live == 2 && !rt.current && !co->image);
    assert(vm_co_release(&rt, co) == 1);
    assert(vm_co_release(&rt, co) == 0 && !vm_co_find(&rt, co->handle));
    assert(rt.handles_open == 0);
    VmCoroutine* early = vm_co_create(&rt, 13);
    assert(early);
    early->state = VM_CO_FAILED;
    assert(vm_co_release(&rt, early) == 1);
    vm_co_dispose(&rt);
    assert(!rt.head && !rt.live && !rt.handles_open);
}

static void abandoned_images(void) {
    for (int pass = 0; pass < 16; ++pass) {
        VmCoroutineRuntime rt = {0};
        assert(vm_co_reserve(&rt.root, 2048));
        for (int i = 0; i < 128; ++i) {
            VmCoroutine* co = vm_co_create(&rt, i);
            assert(co);
            if (i % 3 == 0) continue; /* never resumed */
            assert(vm_co_reserve(co, sizeof(TestImage)));
            memset(co->image, 0x5a, sizeof(TestImage));
            size_t old = co->capacity;
            assert(!vm_co_reserve(co, SIZE_MAX));
            assert(co->capacity == old);
            assert(vm_co_reserve(co, old + 1));
            assert(((unsigned char*)co->image)[0] == 0x5a);
            vm_co_enter(&rt, co);
            vm_co_leave(&rt, VM_CO_SUSPENDED); /* abandoned mid-yield */
        }
        vm_co_dispose(&rt); /* VM teardown owns every outstanding image. */
    }
}

int main(void) {
    lifecycle();
    abandoned_images();
    puts("PASS: coroutine image lifecycle and abandoned-stack ownership");
    return 0;
}
