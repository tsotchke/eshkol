/* C11 sanitizer coverage for the compact prelude codec and 35 tensor entries.
 * clang -std=c11 -Wall -Wextra -Werror -fsanitize=address,undefined -g \
 *   -Iinc -Ilib/backend tests/vm_parity/test_wave2a_asan.c -lm -o <output>
 * SPDX-License-Identifier: MIT */
#include <assert.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "vm_prelude_cache.c"
#include "../../lib/core/kernels/kernels_tensor_linalg.c"

typedef struct { void *items[4096]; size_t count, remaining; } TestArena;
static void *test_alloc(void *context, size_t bytes) {
    TestArena *a = context;
    if (!a->remaining || a->count == 4096) return NULL;
    --a->remaining;
    void *p = malloc(bytes);
    assert(p); a->items[a->count++] = p; return p;
}
static void release(TestArena *a) {
    for (size_t i = 0; i < a->count; ++i) free(a->items[i]);
    a->count = 0; a->remaining = SIZE_MAX;
}
static int near(double a, double b) { return fabs(a-b) <= 1e-11*(1+fabs(b)); }
static void tensor_is(const EshkolKernelTensor *t, size_t rank, const int64_t *shape, const double *values, size_t count) {
    assert(eshkol_kernel_validate(t) == 0);
    assert(t->rank == rank && t->count == count);
    for (size_t i = 0; i < rank; ++i) assert(t->shape[i] == shape[i]);
    for (size_t i = 0; i < count; ++i) assert(near(t->data[i], values[i]));
}
static void test_codec(void) {
    const int64_t cases[] = {0,1,-1,63,-64,64,-65,127,128,INT32_MIN,INT32_MAX,INT64_MIN,INT64_MAX};
    uint8_t bytes[128]; size_t used = 0;
    for (size_t i = 0; i < sizeof(cases)/sizeof(*cases); ++i) used += prelude_put_integer(bytes+used, cases[i]);
    const uint8_t *p = bytes;
    for (size_t i = 0; i < sizeof(cases)/sizeof(*cases); ++i) {
        int64_t value; assert(prelude_get_integer(&p, bytes+used, &value)); assert(value == cases[i]);
    }
    assert(p == bytes+used);
    uint64_t random = 17;
    for (size_t i = 0; i < 10000; ++i) {
        random ^= random << 13; random ^= random >> 7; random ^= random << 17;
        int64_t in; memcpy(&in, &random, sizeof(in));
        size_t n = prelude_put_integer(bytes, in); int64_t out = 7;
        p = bytes; assert(prelude_get_integer(&p, bytes+n, &out)); assert(in == out && p == bytes+n);
        for (size_t cut = 0; cut < n; ++cut) {
            p = bytes; out = 7; assert(!prelude_get_integer(&p, bytes+cut, &out)); assert(p == bytes && out == 7);
        }
    }
    const uint8_t bad[][10] = {{128,0},{129,0},{255,255,255,255,255,255,255,255,255,2},{128,128,128,128,128,128,128,128,128,128}};
    const size_t lengths[] = {2,2,10,10};
    for (size_t i = 0; i < 4; ++i) { p = bad[i]; int64_t out = 9; assert(!prelude_get_integer(&p, bad[i]+lengths[i], &out)); assert(p == bad[i] && out == 9); }
    const uint64_t floats[] = {0,UINT64_C(0x8000000000000000),UINT64_C(0x3ff0000000000000),1,UINT64_C(0x7ff0000000000000),UINT64_C(0xfff0000000000000),UINT64_C(0x7ff8000000001234),UINT64_C(0x7fefffffffffffff)};
    for (size_t i = 0; i < sizeof(floats)/sizeof(*floats); ++i) {
        double in, out; uint64_t bits; memcpy(&in, floats+i, 8); prelude_put_float(bytes, in);
        for (size_t j = 0; j < 8; ++j) assert(bytes[j] == (uint8_t)(floats[i]>>(8*j)));
        p = bytes; assert(prelude_get_float(&p, bytes+8, &out)); memcpy(&bits, &out, 8); assert(bits == floats[i]);
        for (size_t cut = 0; cut < 8; ++cut) { p = bytes; assert(!prelude_get_float(&p, bytes+cut, &out)); assert(p == bytes); }
    }
}
static void test_kernels(EshkolKernelArena arena, TestArena *storage) {
    uint64_t covered = 0;
#define COVER(n) (covered |= UINT64_C(1) << (n))
    int64_t md[] = {2,2}, vd[] = {4}, pair[] = {2};
    double mv[] = {4,2,2,3}, vv[] = {1,2,3,4}, rhs[] = {6,5};
    EshkolKernelTensor m = {2,4,md,mv}, x = {1,4,vd,vv}, b = {1,2,pair,rhs};
    EshkolKernelTensor out = {0}, q = {0}, r = {0}, s = {0}, *parts = NULL;
    double number; int64_t integer, *pivots, sign;
    assert(!eshkol_kernel_det(arena,&m,&number) && near(number,8)); COVER(0); COVER(1);
    assert(!eshkol_kernel_norm(&x,&number) && near(number,sqrt(30))); COVER(2); COVER(3);
    assert(!eshkol_kernel_outer(arena,&b,&b,&out));
    tensor_is(&out,2,md,(double[]){36,30,30,25},4); COVER(4);
    assert(!eshkol_kernel_einsum(arena,"ij,jk->ik",&m,&m,&out));
    tensor_is(&out,2,md,(double[]){20,14,14,13},4);
    assert(!eshkol_kernel_einsum(arena,"ii->",&m,NULL,&out) && out.rank == 0 && near(out.data[0],7));
    assert(!eshkol_kernel_einsum(arena,"i,i->",&x,&x,&out) && near(out.data[0],30));
    assert(!eshkol_kernel_einsum(arena,"ij,ij->",&m,&m,&out) && near(out.data[0],33));
    assert(!eshkol_kernel_einsum(arena,"ij->ji",&m,NULL,&out)); tensor_is(&out,2,md,mv,4); COVER(5);
    assert(!eshkol_kernel_pad(arena,&x,(int64_t[]){1},-1,&out));
    tensor_is(&out,1,(int64_t[]){6},(double[]){-1,1,2,3,4,-1},6);
    assert(!eshkol_kernel_pad(arena,&m,(int64_t[]){1,1},0,&out));
    assert(out.shape[0] == 4 && out.shape[1] == 4 && out.data[1] == 4 && out.data[4] == 3); COVER(6);
    assert(!eshkol_kernel_slice(arena,&x,1,3,&out)); tensor_is(&out,1,pair,(double[]){2,3},2);
    assert(out.data == vv+1); COVER(7);
    assert(!eshkol_kernel_split(arena,&m,2,1,&parts));
    tensor_is(parts,2,(int64_t[]){2,1},(double[]){4,2},2); assert(parts[1].data == mv+2); COVER(8);
    EshkolKernelTensor ones = {3,4,(int64_t[]){1,4,1},vv};
    assert(!eshkol_kernel_squeeze(arena,&ones,&out)); tensor_is(&out,1,vd,vv,4); assert(out.data == vv); COVER(9);
    assert(!eshkol_kernel_unsqueeze(arena,&x,1,&out)); tensor_is(&out,2,(int64_t[]){4,1},vv,4); COVER(10);
    EshkolKernelTensor items[] = {b,b,b};
    assert(!eshkol_kernel_stack(arena,items,3,1,&out));
    tensor_is(&out,2,(int64_t[]){2,3},(double[]){6,5,6,5,6,5},6); COVER(11);
    assert(!eshkol_kernel_tile(arena,&m,(int64_t[]){1,2},&out));
    tensor_is(&out,2,(int64_t[]){2,4},(double[]){4,2,2,3,4,2,2,3},8);
    assert(!eshkol_kernel_tile(arena,&x,(int64_t[]){0},&out)); tensor_is(&out,1,vd,vv,4); COVER(12);
    assert(!eshkol_kernel_vector(arena,&m,&out)); tensor_is(&out,1,vd,mv,4); assert(out.data != mv); COVER(13);
    assert(!eshkol_kernel_vector(arena,&x,&out)); tensor_is(&out,1,vd,vv,4); COVER(14);
    assert(!eshkol_kernel_length(&m,&integer) && integer == 4); COVER(15);
    assert(!eshkol_kernel_set(&out,(int64_t[]){1},1,12) && out.data[1] == 12 && vv[1] == 2); COVER(16);
    assert(!eshkol_kernel_reduce(arena,&m,ESHKOL_REDUCE_ARGMAX,-1,0,&out) && out.data[0] == 0); COVER(17);
    assert(!eshkol_kernel_reduce(arena,&m,ESHKOL_REDUCE_ARGMIN,0,0,&out)); tensor_is(&out,1,pair,(double[]){1,0},2); COVER(18);
    assert(!eshkol_kernel_reduce(arena,&m,ESHKOL_REDUCE_SUM,0,10,&out)); tensor_is(&out,1,pair,(double[]){16,15},2); COVER(19);
    assert(!eshkol_kernel_reduce(arena,&x,ESHKOL_REDUCE_PRODUCT,-1,2,&out) && out.data[0] == 48); COVER(20);
    assert(!eshkol_kernel_reduce_all(&x,ESHKOL_REDUCE_SUM,10,&number) && number == 20);
    assert(!eshkol_kernel_reduce_all(&x,ESHKOL_REDUCE_PRODUCT,2,&number) && number == 48);
    assert(!eshkol_kernel_reduce_all(&x,ESHKOL_REDUCE_MAX,-9,&number) && number == 4);
    assert(!eshkol_kernel_reduce_all(&x,ESHKOL_REDUCE_MIN,9,&number) && number == 1);
    assert(!eshkol_kernel_moments(&x,NULL,1,&number) && near(number,sqrt(1.25))); COVER(21);
    assert(!eshkol_kernel_moments(&x,NULL,0,&number) && near(number,1.25)); COVER(22);
    assert(!eshkol_kernel_moments(&x,&x,2,&number) && near(number,1.25)); COVER(23);
    assert(!eshkol_kernel_moments(&x,&x,3,&number) && near(number,1)); COVER(24);
    assert(!eshkol_kernel_cholesky(arena,&m,&out)); tensor_is(&out,2,md,(double[]){2,0,1,sqrt(2)},4); COVER(25);
    assert(!eshkol_kernel_lu(arena,&m,&out,&pivots,&sign));
    tensor_is(&out,2,md,(double[]){4,2,0.5,2},4); assert(sign == 1 && pivots[0] == 0 && pivots[1] == 1); COVER(26);
    assert(!eshkol_kernel_qr(arena,&m,&q,&r));
    assert(q.rank == 2 && q.shape[0] == 2 && q.shape[1] == 2);
    for (size_t i = 0; i < 2; ++i) for (size_t j = 0; j < 2; ++j) {
        assert(near(q.data[i*2]*r.data[j]+q.data[i*2+1]*r.data[2+j], mv[i*2+j]));
        assert(near(q.data[i]*q.data[j]+q.data[2+i]*q.data[2+j],i == j ? 1 : 0));
    } COVER(27);
    assert(!eshkol_kernel_solve(arena,&m,&b,&out)); tensor_is(&out,1,pair,(double[]){1,1},2); COVER(28);
    assert(!eshkol_kernel_svd(arena,&m,&q,&s,&r));
    assert(s.rank == 1 && s.count == 2 && s.data[0] >= s.data[1]);
    for (size_t i = 0; i < 2; ++i) for (size_t j = 0; j < 2; ++j)
        assert(near(q.data[i*2]*s.data[0]*r.data[j*2]+q.data[i*2+1]*s.data[1]*r.data[j*2+1],mv[i*2+j]));
    COVER(29);
    assert(!eshkol_kernel_tensor(arena,3,(int64_t[]){3,3,2},&out));
    assert(!eshkol_kernel_fill(&out,1,(int64_t[]){1,1,0},(double[]){7},1));
    assert(out.data[8] == 7 && out.data[9] == 7 && out.data[0] == 0); COVER(30);
    assert(!eshkol_kernel_fill(&out,0,(int64_t[]){2,2,-4,-4},(double[]){3,4},2));
    assert(out.data[0] == 3 && out.data[1] == 4 && out.data[8] == 3 && out.data[16] == 0); COVER(31);
    assert(!eshkol_kernel_token_estimate(&m,&integer) && integer == 52); COVER(32);
    char *text;
    assert(!eshkol_kernel_string(arena,&m,1,&text) && !strcmp(text,"[[4, 2], [2, 3]]")); COVER(33);
    assert(!eshkol_kernel_string(arena,&x,0,&text) && !strcmp(text,"[1, 2, 3, 4]")); COVER(34);
    assert(covered == (UINT64_C(1)<<35)-1);

    /* Rectangular decompositions, ties, empties, bounds and arena exhaustion. */
    EshkolKernelTensor tall = {2,6,(int64_t[]){3,2},(double[]){1,0,0,2,0,0}};
    assert(!eshkol_kernel_qr(arena,&tall,&q,&r)); assert(q.count == 9 && r.count == 6);
    assert(!eshkol_kernel_svd(arena,&tall,&q,&s,&r)); assert(q.count == 6 && s.count == 2 && r.count == 4);
    EshkolKernelTensor wide = {2,6,(int64_t[]){2,3},(double[]){1,0,0,0,2,0}};
    assert(!eshkol_kernel_svd(arena,&wide,&q,&s,&r)); assert(q.count == 4 && s.count == 2 && r.count == 9);
    EshkolKernelTensor singular = {2,4,md,(double[]){1,2,2,4}};
    assert(!eshkol_kernel_det(arena,&singular,&number) && number == 0);
    assert(!eshkol_kernel_solve(arena,&singular,&b,&out) && !isfinite(out.data[0]));
    assert(eshkol_kernel_cholesky(arena,&singular,&out) == ESHKOL_KERNEL_DOMAIN);
    EshkolKernelTensor pivot = {2,4,md,(double[]){0,2,1,3}};
    assert(!eshkol_kernel_lu(arena,&pivot,&out,&pivots,&sign) && sign == -1 && pivots[0] == 1);
    assert(!eshkol_kernel_det(arena,&pivot,&number) && number == -2);
    assert(eshkol_kernel_det(arena,&x,&number) == ESHKOL_KERNEL_ARGUMENT);
    assert(eshkol_kernel_tensor(arena,2,(int64_t[]){INT64_MAX,2},&out) == ESHKOL_KERNEL_SIZE);
    assert(eshkol_kernel_tensor(arena,1,(int64_t[]){-1},&out) == ESHKOL_KERNEL_ARGUMENT);
    assert(eshkol_kernel_validate(&(EshkolKernelTensor){1,3,vd,vv}) == ESHKOL_KERNEL_ARGUMENT);
    assert(eshkol_kernel_slice(arena,&x,-1,2,&out) == ESHKOL_KERNEL_ARGUMENT);
    assert(eshkol_kernel_slice(arena,&x,0,5,&out) == ESHKOL_KERNEL_ARGUMENT);
    assert(eshkol_kernel_split(arena,&x,0,0,&parts) == ESHKOL_KERNEL_ARGUMENT);
    assert(!eshkol_kernel_split(arena,&x,3,0,&parts) && parts[2].data[0] == 3);
    assert(eshkol_kernel_unsqueeze(arena,&x,2,&out) == ESHKOL_KERNEL_ARGUMENT);
    assert(eshkol_kernel_pad(arena,&x,(int64_t[]){INT64_MAX},0,&out) == ESHKOL_KERNEL_ARGUMENT);
    assert(eshkol_kernel_tile(arena,&x,(int64_t[]){INT64_MAX},&out) == ESHKOL_KERNEL_SIZE);
    assert(eshkol_kernel_set(&x,(int64_t[]){4},1,0) == ESHKOL_KERNEL_ARGUMENT);
    assert(eshkol_kernel_einsum(arena,"unsupported",&x,&x,&out) == ESHKOL_KERNEL_ARGUMENT);
    assert(eshkol_kernel_moments(&x,&b,2,&number) == ESHKOL_KERNEL_ARGUMENT);
    assert(eshkol_kernel_string(arena,&x,1,&text) == ESHKOL_KERNEL_ARGUMENT);
    assert(eshkol_kernel_reduce(arena,&x,ESHKOL_REDUCE_SUM,1,0,&out) == ESHKOL_KERNEL_ARGUMENT);
    assert(!eshkol_kernel_reduce(arena,&x,ESHKOL_REDUCE_MEAN,0,0,&out) && out.data[0] == 2.5);
    assert(!eshkol_kernel_reduce(arena,&x,ESHKOL_REDUCE_MAX,0,9,&out) && out.data[0] == 9);
    assert(!eshkol_kernel_reduce(arena,&x,ESHKOL_REDUCE_MIN,0,-9,&out) && out.data[0] == -9);
    assert(!eshkol_kernel_reduce(arena,&x,ESHKOL_REDUCE_ARGMAX,0,0,&out) && out.rank == 0 && out.data[0] == 3);
    assert(!eshkol_kernel_solve(arena,&m,&(EshkolKernelTensor){2,2,(int64_t[]){2,1},rhs},&out));
    tensor_is(&out,1,pair,(double[]){1,1},2);
    EshkolKernelTensor empty = {1,0,(int64_t[]){0},NULL};
    assert(!eshkol_kernel_norm(&empty,&number) && number == 0);
    assert(!eshkol_kernel_moments(&empty,NULL,0,&number) && isnan(number));
    assert(!eshkol_kernel_reduce(arena,&empty,ESHKOL_REDUCE_SUM,0,7,&out) && out.data[0] == 7);
    assert(!eshkol_kernel_tile(arena,&empty,(int64_t[]){2},&out) && out.count == 0);
    assert(!eshkol_kernel_squeeze(arena,&(EshkolKernelTensor){2,1,(int64_t[]){1,1},vv},&out) && out.rank == 1);
    EshkolKernelTensor zero = {2,0,(int64_t[]){0,2},NULL};
    assert(!eshkol_kernel_fill(&zero,1,(int64_t[]){INT64_MIN,INT64_MAX,INT64_MAX},vv,1));
    assert(!eshkol_kernel_tensor(arena,1,(int64_t[]){2600},&out));
    assert(!eshkol_kernel_string(arena,&out,0,&text) && strstr(text,", ...]"));
    storage->remaining = 0;
    assert(eshkol_kernel_tensor(arena,1,vd,&out) == ESHKOL_KERNEL_MEMORY);
    assert(eshkol_kernel_qr(arena,&m,&q,&r) == ESHKOL_KERNEL_MEMORY);
    assert(eshkol_kernel_svd(arena,&m,&q,&s,&r) == ESHKOL_KERNEL_MEMORY);
    assert(eshkol_kernel_slice(arena,&x,0,2,&out) == ESHKOL_KERNEL_MEMORY);
    assert(eshkol_kernel_string(arena,&x,0,&text) == ESHKOL_KERNEL_MEMORY);
#undef COVER
}
int main(void) {
    test_codec();
    TestArena arena = {.remaining=SIZE_MAX};
    test_kernels((EshkolKernelArena){test_alloc,&arena}, &arena);
    release(&arena);
    puts("PASS compact codec (10000 integer round trips, floating bit patterns, malformed input); 35 tensor operations and boundary cases");
    return 0;
}
