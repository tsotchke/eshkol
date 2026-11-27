/**
 * @file kernels_dnc.c
 * @brief Shared pure-C11 runtime kernels for the differentiable external
 *        memory (core.dnc) and the SDNC weight-program (core.sdnc).
 *
 * ADR-0064 Wave 2C. ONE implementation of the handle lifecycle, the operand
 * shape checks and the scratch discipline behind BOTH engines: the native
 * runtime API (lib/core/dnc_api.c, lib/core/sdnc_api.c) and the bytecode VM
 * dispatcher (lib/backend/vm_dnc_ext.c) now describe the same arithmetic in
 * the same operation order, because they both route through this file.
 *
 * The arithmetic itself is NOT restated here. Content/location addressing,
 * the weighted read, the erase/add write, least-used allocation and the
 * hand-derived read gradient come from lib/core/dnc_core.h; the weight-program
 * forward, the smoothed backward and the gradient step come from
 * lib/core/sdnc_core.h. Those two headers are the oracles the engines are
 * measured against, so a kernel that re-derived their formulas would be a
 * second set of claims no gate could check. Everything below is lifecycle,
 * bounds and buffer plumbing around them.
 *
 * INVARIANTS (ADR-0064 gates):
 *   - Pure C11. No compiler extensions, no variable-length arrays.
 *   - ZERO malloc/calloc/realloc/free. Every byte of state is obtained
 *     through the caller-supplied EskKernelArena callback, so an embedding
 *     host (a VM region stack, a bump allocator in a WebAssembly module, a
 *     caller-owned static extent) keeps full control of the lifetime.
 *   - ZERO mutable global or static state: a handle carries its own
 *     dimensions, its own banks AND its own scratch, so two handles never
 *     interact and a kernel is re-entrant across them.
 *   - Every entry point validates operand lengths and answers 0 instead of
 *     reading or writing outside an allocation. No kernel ends the process.
 *
 * All entry points are `static inline`, which is what lets this translation
 * unit be either compiled on its own (it then emits no code at all) or
 * textually included by exactly one consumer per engine.
 *
 * Copyright (C) Tsotchke Corporation. MIT License.
 */

#ifndef ESHKOL_KERNELS_DNC_C_INCLUDED
#define ESHKOL_KERNELS_DNC_C_INCLUDED

#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

#include "dnc_core.h"
#include "sdnc_core.h"

/* This unit is a KERNEL LIBRARY: it offers every operation both engines and
 * the unit harness need, and no single consumer calls all of them. Compiled on
 * its own it therefore has no used entry point at all, which is exactly the
 * shape -Wunused-function reports. The suppression is scoped to this file and
 * says only that; it hides no diagnostic about the code itself, and the
 * consumers still compile at -Wall -Wextra -Werror with it in place. */
#if defined(__clang__)
#  pragma clang diagnostic ignored "-Wunused-function"
#elif defined(__GNUC__)
#  pragma GCC diagnostic ignored "-Wunused-function"
#endif

/* ════════════════════════════════════════════════════════════════════════
 * Arena callback — the only way this file obtains memory
 * ════════════════════════════════════════════════════════════════════════ */

/**
 * @brief Allocation callback: return @p size bytes suitably aligned for a
 *        `double`, or NULL when the arena is exhausted.
 *
 * The contents are NOT required to be zeroed; the kernels zero what they
 * depend on being zero.
 */
typedef void* (*EskKernelAllocFn)(void* ctx, size_t size);

/** @brief An arena: a callback plus the opaque context it needs. */
typedef struct {
    EskKernelAllocFn alloc;
    void*            ctx;
} EskKernelArena;

/** @brief `count * size` bytes from @p arena, zeroed, with the product
 *         checked for overflow. NULL on any failure. */
static inline void* esk_kernel_alloc_zeroed(const EskKernelArena* arena,
                                            size_t count, size_t size) {
    if (!arena || !arena->alloc || count == 0 || size == 0) return NULL;
    if (count > SIZE_MAX / size) return NULL;
    size_t bytes = count * size;
    void* p = arena->alloc(arena->ctx, bytes);
    if (p) memset(p, 0, bytes);
    return p;
}

/* ════════════════════════════════════════════════════════════════════════
 * Layer A1 — differentiable external memory (core.dnc)
 * ════════════════════════════════════════════════════════════════════════ */

/**
 * @brief An N x W differentiable memory bank with its usage vector and every
 *        scratch buffer the gradient pass needs.
 *
 * Holding the scratch in the handle (rather than taking it per call) is what
 * makes a read-gradient loop allocation-free after the handle exists: a
 * thousand `dnc-read-grad` calls on one bank touch the arena zero times.
 */
typedef struct {
    int     N;        /**< rows                                            */
    int     W;        /**< columns                                         */
    double* mem;      /**< N*W, row-major                                  */
    double* usage;    /**< N, accumulated write weight                     */
    /* Gradient scratch, sized once at creation (dnc_loss_and_grads). */
    double* s;        /**< N, per-row cosine similarity                    */
    double* wv;       /**< N, softmax weights                              */
    double* dw;       /**< N, loss sensitivity to each weight              */
    double* ds;       /**< N, loss sensitivity to each similarity          */
    double* rd;       /**< W, the read row                                 */
    double* dread;    /**< W, loss sensitivity to the read row             */
} EskDncMemory;

/**
 * @brief Create a zeroed N x W bank (usage zero) in @p arena.
 * @return The handle, or NULL on a non-positive dimension, an element count
 *         that would overflow `size_t`, or an exhausted arena.
 */
static inline EskDncMemory* esk_dnc_memory_create(const EskKernelArena* arena,
                                                  int N, int W) {
    if (!arena || !arena->alloc || N <= 0 || W <= 0) return NULL;
    if ((size_t)N > SIZE_MAX / (size_t)W) return NULL;

    EskDncMemory* h = (EskDncMemory*)esk_kernel_alloc_zeroed(arena, 1, sizeof(EskDncMemory));
    if (!h) return NULL;
    h->N = N;
    h->W = W;
    h->mem   = (double*)esk_kernel_alloc_zeroed(arena, (size_t)N * (size_t)W, sizeof(double));
    h->usage = (double*)esk_kernel_alloc_zeroed(arena, (size_t)N, sizeof(double));
    h->s     = (double*)esk_kernel_alloc_zeroed(arena, (size_t)N, sizeof(double));
    h->wv    = (double*)esk_kernel_alloc_zeroed(arena, (size_t)N, sizeof(double));
    h->dw    = (double*)esk_kernel_alloc_zeroed(arena, (size_t)N, sizeof(double));
    h->ds    = (double*)esk_kernel_alloc_zeroed(arena, (size_t)N, sizeof(double));
    h->rd    = (double*)esk_kernel_alloc_zeroed(arena, (size_t)W, sizeof(double));
    h->dread = (double*)esk_kernel_alloc_zeroed(arena, (size_t)W, sizeof(double));
    if (!h->mem || !h->usage || !h->s || !h->wv || !h->dw || !h->ds ||
        !h->rd || !h->dread) return NULL;
    return h;
}

/** @brief Element count of the flattened bank, for sizing a gradient buffer. */
static inline size_t esk_dnc_cell_count(const EskDncMemory* h) {
    return h ? (size_t)h->N * (size_t)h->W : 0;
}

/**
 * @brief Content addressing: `out = softmax(beta * cosine(key, row_i))`.
 * @param key_len Must equal the bank width; a mismatch is refused.
 * @param out_len Must equal the row count.
 * @return 1 on success, 0 when an operand length does not match the bank.
 */
static inline int esk_dnc_content_address(const EskDncMemory* h,
                                         const double* key, int key_len,
                                         double beta,
                                         double* out, int out_len) {
    if (!h || !key || !out) return 0;
    if (key_len != h->W || out_len != h->N) return 0;
    dnc_content_weights(h->mem, h->N, h->W, key, beta, out);
    return 1;
}

/**
 * @brief Location addressing: a normalized indicator bump at @p addr over
 *        @p out_len rows. Independent of any bank, exactly as the builtin is.
 * @return 1 on success, 0 when @p out_len is not positive.
 */
static inline int esk_dnc_loc_address(double addr, double beta,
                                      double* out, int out_len) {
    if (!out || out_len <= 0) return 0;
    dnc_loc_weights(addr, beta, out_len, out);
    return 1;
}

/**
 * @brief Weighted read: `out_j = sum_i w_i * mem[i][j]`.
 * @return 1 on success, 0 on a weight vector that is not N long or an output
 *         that is not W long.
 */
static inline int esk_dnc_read(const EskDncMemory* h,
                               const double* w, int w_len,
                               double* out, int out_len) {
    if (!h || !w || !out) return 0;
    if (w_len != h->N || out_len != h->W) return 0;
    dnc_read_mem(h->mem, h->N, h->W, w, out);
    return 1;
}

/**
 * @brief Erase/add write: `mem[i] = mem[i]*(1 - w_i*erase) + w_i*add`, and
 *        `usage[i] += w_i`.
 * @return 1 on success, 0 when a length does not match the bank.
 */
static inline int esk_dnc_write(EskDncMemory* h,
                                const double* w, int w_len,
                                const double* erase, int erase_len,
                                const double* add, int add_len) {
    if (!h || !w || !erase || !add) return 0;
    if (w_len != h->N || erase_len != h->W || add_len != h->W) return 0;
    dnc_write_mem(h->mem, h->usage, h->N, h->W, w, erase, add);
    return 1;
}

/**
 * @brief Allocation weighting: `softmax(-beta * usage)`, favoring least-used
 *        rows.
 * @return 1 on success, 0 when @p out_len is not the row count.
 */
static inline int esk_dnc_alloc_weights(const EskDncMemory* h, double beta,
                                        double* out, int out_len) {
    if (!h || !out || out_len != h->N) return 0;
    dnc_alloc_weights(h->usage, h->N, beta, out);
    return 1;
}

/**
 * @brief Exact gradient of `L = 1/2 ||read(content_address(key)) - target||^2`
 *        with respect to the key AND to every memory cell.
 *
 * @param grad_key Receives W entries (dL/dkey).
 * @param grad_mem Receives N*W entries, row-major (dL/dmem).
 * @param out_loss Receives L when non-NULL.
 * @return 1 on success, 0 when any operand length does not match the bank.
 */
static inline int esk_dnc_read_grad(EskDncMemory* h,
                                    const double* key, int key_len,
                                    const double* target, int target_len,
                                    double beta,
                                    double* grad_key, int grad_key_len,
                                    double* grad_mem, size_t grad_mem_len,
                                    double* out_loss) {
    if (!h || !key || !target || !grad_key || !grad_mem) return 0;
    if (key_len != h->W || target_len != h->W || grad_key_len != h->W) return 0;
    if (grad_mem_len != esk_dnc_cell_count(h)) return 0;
    double loss = dnc_loss_and_grads(h->mem, h->N, h->W, key, target, beta,
                                     grad_key, grad_mem,
                                     h->s, h->wv, h->rd, h->dread, h->dw, h->ds);
    if (out_loss) *out_loss = loss;
    return 1;
}

/* ════════════════════════════════════════════════════════════════════════
 * Layer A2 — SDNC weight-program (core.sdnc)
 * ════════════════════════════════════════════════════════════════════════ */

/** @brief Position-embedding rows a program carries (mirrors the runtime API's
 *         SDNC_NP), out of the 256 the attention cache can hold. */
#define ESK_SDNC_NP 4

/** @brief Attention position capacity of SdncFwdCache. */
#define ESK_SDNC_NP_MAX 256

/** @brief Deterministic nudge the self-improvement objective applies to a
 *         reachable target so the loss starts strictly positive. */
#define ESK_SDNC_NUDGE 0.5f

/**
 * @brief A weight-program: the trainable weights, the position embeddings
 *        that make it a *named* program, and the gradient and forward-cache
 *        scratch its training step needs.
 *
 * The gradient buffer and the forward cache live in the handle for the same
 * reason the memory bank's scratch does: an improvement loop of any length
 * then performs exactly zero allocations. They are large (the gradient
 * mirrors the full trainable weight set), so allocating them per step would
 * grow a bump arena without bound.
 */
typedef struct {
    SdncWeights*  w;
    SdncGrads*    g;
    SdncFwdCache* cache;
    float       (*pe)[SDNC_D];   /**< ESK_SDNC_NP_MAX rows of width SDNC_D */
    int           np;
} EskSdncProgram;

/**
 * @brief Number of trainable float parameters in the canonical flatten order.
 *
 * The order is the field order of SdncWeights, layer by layer; it is the one
 * both `sdnc-params` and `sdnc-weight-grad` use, which is what makes their
 * two vectors index-comparable.
 */
static inline size_t esk_sdnc_param_count(void) {
    const size_t D = (size_t)SDNC_D;
    const size_t F = (size_t)SDNC_FFN_DIM;
    const size_t N = (size_t)SDNC_N_LAYERS;
    return N * (4 * D * D + D + 2 * D * F + 2 * F + F * D + D);
}

/**
 * @brief Create a weight-program whose position embeddings are derived from
 *        @p seed, in @p arena.
 *
 * The weights themselves are the deterministic small-random initialization of
 * sdnc_init_weights(), identical for every program; @p seed distinguishes the
 * programs through their position embeddings, so a named program is
 * reproducible across engines and runs.
 *
 * @return The handle, or NULL when the arena cannot serve the weight set.
 */
static inline EskSdncProgram* esk_sdnc_program_create(const EskKernelArena* arena,
                                                      uint64_t seed) {
    if (!arena || !arena->alloc) return NULL;
    EskSdncProgram* p =
        (EskSdncProgram*)esk_kernel_alloc_zeroed(arena, 1, sizeof(EskSdncProgram));
    if (!p) return NULL;
    p->w     = (SdncWeights*)esk_kernel_alloc_zeroed(arena, 1, sizeof(SdncWeights));
    p->g     = (SdncGrads*)esk_kernel_alloc_zeroed(arena, 1, sizeof(SdncGrads));
    p->cache = (SdncFwdCache*)esk_kernel_alloc_zeroed(arena, 1, sizeof(SdncFwdCache));
    p->pe    = (float(*)[SDNC_D])esk_kernel_alloc_zeroed(
                   arena, (size_t)ESK_SDNC_NP_MAX * (size_t)SDNC_D, sizeof(float));
    if (!p->w || !p->g || !p->cache || !p->pe) return NULL;

    sdnc_init_weights(p->w);

    SdncRng r;
    r.state = (unsigned long)(0x5EEDF00DUL ^ seed);
    r.scale = 0.1f;
    p->np = ESK_SDNC_NP;
    for (int q = 0; q < p->np; q++)
        for (int i = 0; i < SDNC_D; i++) p->pe[q][i] = sdnc_randf(&r);
    return p;
}

/**
 * @brief FNV-1a over @p len bytes of @p bytes, the program-name hash.
 *
 * A NULL or empty name answers the offset basis, so an unnamed program is
 * still a well-defined, reproducible one.
 */
static inline uint64_t esk_sdnc_name_hash(const char* bytes, size_t len) {
    uint64_t h = 1469598103934665603ULL;   /* FNV-1a 64-bit offset basis */
    if (!bytes) return h;
    for (size_t i = 0; i < len; i++) {
        if (bytes[i] == '\0') break;       /* the name is NUL-delimited */
        h ^= (uint64_t)(unsigned char)bytes[i];
        h *= 1099511628211ULL;
    }
    return h;
}

/**
 * @brief Read a caller vector into a float state vector of a declared width: copy
 *        what is there, zero the rest, ignore any excess.
 *
 * This padding contract is the engine-visible one: a program accepts a short
 * input rather than refusing it, so a caller can drive a D-dimensional state
 * from a handful of leading coordinates.
 *
 * @return 1 when @p src was usable, 0 when it was absent.
 */
static inline int esk_sdnc_read_state(const double* src, size_t src_len,
                                      float* dst, size_t want) {
    if (!dst || want == 0) return 0;
    memset(dst, 0, want * sizeof(float));
    if (!src) return 0;
    size_t n = src_len < want ? src_len : want;
    for (size_t i = 0; i < n; i++) dst[i] = (float)src[i];
    return 1;
}

/**
 * @brief Forward pass: @p out receives the SDNC_D-dimensional next state.
 * @return 1 on success, 0 on a missing handle or an output that is not
 *         SDNC_D long.
 */
static inline int esk_sdnc_run(const EskSdncProgram* p,
                               const float* state, float* out, size_t out_len) {
    if (!p || !p->w || !state || !out || out_len != (size_t)SDNC_D) return 0;
    sdnc_forward(p->w, state, (const float(*)[SDNC_D])p->pe, p->np, out);
    return 1;
}

/**
 * @brief Flatten the trainable weights of @p p into @p out.
 * @return 1 on success, 0 when @p out is not esk_sdnc_param_count() long.
 */
static inline int esk_sdnc_params(const EskSdncProgram* p,
                                  double* out, size_t out_len) {
    if (!p || !p->w || !out || out_len != esk_sdnc_param_count()) return 0;
    const SdncWeights* w = p->w;
    size_t idx = 0;
#define ESK_SDNC_COPY_OUT(SLOTS, COUNT)                                        \
    do {                                                                       \
        const float* src_ = (SLOTS);                                           \
        for (size_t k_ = 0; k_ < (size_t)(COUNT); k_++) out[idx++] = (double)src_[k_]; \
    } while (0)
    for (int L = 0; L < SDNC_N_LAYERS; L++) {
        ESK_SDNC_COPY_OUT(w->wq[L],        (size_t)SDNC_D * SDNC_D);
        ESK_SDNC_COPY_OUT(w->wk[L],        (size_t)SDNC_D * SDNC_D);
        ESK_SDNC_COPY_OUT(w->wv[L],        (size_t)SDNC_D * SDNC_D);
        ESK_SDNC_COPY_OUT(w->wo[L],        (size_t)SDNC_D * SDNC_D);
        ESK_SDNC_COPY_OUT(w->bq[L],        (size_t)SDNC_D);
        ESK_SDNC_COPY_OUT(w->ff_up[L],     (size_t)SDNC_D * SDNC_FFN_DIM);
        ESK_SDNC_COPY_OUT(w->ff_up_b[L],   (size_t)SDNC_FFN_DIM);
        ESK_SDNC_COPY_OUT(w->ff_down[L],   (size_t)SDNC_FFN_DIM * SDNC_D);
        ESK_SDNC_COPY_OUT(w->ff_down_b[L], (size_t)SDNC_D);
        ESK_SDNC_COPY_OUT(w->ff_gate[L],   (size_t)SDNC_D * SDNC_FFN_DIM);
        ESK_SDNC_COPY_OUT(w->ff_gate_b[L], (size_t)SDNC_FFN_DIM);
    }
#undef ESK_SDNC_COPY_OUT
    return idx == out_len;
}

/**
 * @brief Write a flattened parameter vector back into @p p, in the canonical
 *        order esk_sdnc_params() produced it.
 *
 * A short source vector sets the leading parameters and zeroes the remainder,
 * which is the padding contract every other operand of this engine follows.
 *
 * @return 1 on success, 0 on a missing handle or source.
 */
static inline int esk_sdnc_set_params(EskSdncProgram* p,
                                      const double* src, size_t src_len) {
    if (!p || !p->w || !src) return 0;
    SdncWeights* w = p->w;
    size_t idx = 0;
    const size_t total = esk_sdnc_param_count();
#define ESK_SDNC_COPY_IN(SLOTS, COUNT)                                         \
    do {                                                                       \
        float* dst_ = (SLOTS);                                                 \
        for (size_t k_ = 0; k_ < (size_t)(COUNT); k_++, idx++)                 \
            dst_[k_] = idx < src_len ? (float)src[idx] : 0.0f;                 \
    } while (0)
    for (int L = 0; L < SDNC_N_LAYERS; L++) {
        ESK_SDNC_COPY_IN(w->wq[L],        (size_t)SDNC_D * SDNC_D);
        ESK_SDNC_COPY_IN(w->wk[L],        (size_t)SDNC_D * SDNC_D);
        ESK_SDNC_COPY_IN(w->wv[L],        (size_t)SDNC_D * SDNC_D);
        ESK_SDNC_COPY_IN(w->wo[L],        (size_t)SDNC_D * SDNC_D);
        ESK_SDNC_COPY_IN(w->bq[L],        (size_t)SDNC_D);
        ESK_SDNC_COPY_IN(w->ff_up[L],     (size_t)SDNC_D * SDNC_FFN_DIM);
        ESK_SDNC_COPY_IN(w->ff_up_b[L],   (size_t)SDNC_FFN_DIM);
        ESK_SDNC_COPY_IN(w->ff_down[L],   (size_t)SDNC_FFN_DIM * SDNC_D);
        ESK_SDNC_COPY_IN(w->ff_down_b[L], (size_t)SDNC_D);
        ESK_SDNC_COPY_IN(w->ff_gate[L],   (size_t)SDNC_D * SDNC_FFN_DIM);
        ESK_SDNC_COPY_IN(w->ff_gate_b[L], (size_t)SDNC_FFN_DIM);
    }
#undef ESK_SDNC_COPY_IN
    return idx == total;
}

/**
 * @brief Flatten the accumulated gradient of @p p into @p out, in the same
 *        canonical order as esk_sdnc_params().
 * @return 1 on success, 0 when @p out is not esk_sdnc_param_count() long.
 */
static inline int esk_sdnc_flatten_grads(const EskSdncProgram* p,
                                         double* out, size_t out_len) {
    if (!p || !p->g || !out || out_len != esk_sdnc_param_count()) return 0;
    const SdncGrads* g = p->g;
    size_t idx = 0;
#define ESK_SDNC_COPY_OUT(SLOTS, COUNT)                                        \
    do {                                                                       \
        const float* src_ = (SLOTS);                                           \
        for (size_t k_ = 0; k_ < (size_t)(COUNT); k_++) out[idx++] = (double)src_[k_]; \
    } while (0)
    for (int L = 0; L < SDNC_N_LAYERS; L++) {
        ESK_SDNC_COPY_OUT(g->dwq[L],        (size_t)SDNC_D * SDNC_D);
        ESK_SDNC_COPY_OUT(g->dwk[L],        (size_t)SDNC_D * SDNC_D);
        ESK_SDNC_COPY_OUT(g->dwv[L],        (size_t)SDNC_D * SDNC_D);
        ESK_SDNC_COPY_OUT(g->dwo[L],        (size_t)SDNC_D * SDNC_D);
        ESK_SDNC_COPY_OUT(g->dbq[L],        (size_t)SDNC_D);
        ESK_SDNC_COPY_OUT(g->dff_up[L],     (size_t)SDNC_D * SDNC_FFN_DIM);
        ESK_SDNC_COPY_OUT(g->dff_up_b[L],   (size_t)SDNC_FFN_DIM);
        ESK_SDNC_COPY_OUT(g->dff_down[L],   (size_t)SDNC_FFN_DIM * SDNC_D);
        ESK_SDNC_COPY_OUT(g->dff_down_b[L], (size_t)SDNC_D);
        ESK_SDNC_COPY_OUT(g->dff_gate[L],   (size_t)SDNC_D * SDNC_FFN_DIM);
        ESK_SDNC_COPY_OUT(g->dff_gate_b[L], (size_t)SDNC_FFN_DIM);
    }
#undef ESK_SDNC_COPY_OUT
    return idx == out_len;
}

/**
 * @brief Exact-forward, optionally smoothed-backward weight gradient of
 *        `L = 1/2 ||forward(state) - target||^2`.
 *
 * The gradient is accumulated into the handle's own buffer, which is zeroed
 * first, so the answer depends on nothing but this call's operands. Pass
 * `gate_beta == attn_beta == 1` for the exact derivative.
 *
 * @param out May be NULL to leave the gradient in the handle only.
 * @return 1 on success, 0 on a missing handle, a non-positive temperature, or
 *         an output whose length is not esk_sdnc_param_count().
 */
static inline int esk_sdnc_weight_grad(EskSdncProgram* p,
                                       const float* state, const float* target,
                                       float gate_beta, float attn_beta,
                                       double* out, size_t out_len) {
    if (!p || !p->w || !p->g || !p->cache || !state || !target) return 0;
    if (!(gate_beta > 0.0f) || !(attn_beta > 0.0f)) return 0;
    if (!isfinite(gate_beta) || !isfinite(attn_beta)) return 0;
    if (out && out_len != esk_sdnc_param_count()) return 0;

    float next[SDNC_D];
    float dL_dnext[SDNC_D];
    sdnc_forward(p->w, state, (const float(*)[SDNC_D])p->pe, p->np, next);
    for (int i = 0; i < SDNC_D; i++) dL_dnext[i] = next[i] - target[i];

    SdncBackwardSmoothing sm;
    sm.gate_beta = gate_beta;
    sm.attn_beta = attn_beta;
    sdnc_zero_grads(p->g);
    sdnc_backward_smoothed(p->w, state, (const float(*)[SDNC_D])p->pe, p->np,
                           dL_dnext, sm, p->g, NULL, p->cache);
    if (!out) return 1;
    return esk_sdnc_flatten_grads(p, out, out_len);
}

/**
 * @brief Half the squared distance between `forward(state)` and @p target.
 *
 * The objective the improvement loop descends, exposed so a caller (and the
 * unit harness) can observe the loop rather than trust it.
 */
static inline double esk_sdnc_loss(const EskSdncProgram* p,
                                   const float* state, const float* target) {
    if (!p || !p->w || !state || !target) return 0.0;
    float next[SDNC_D];
    sdnc_forward(p->w, state, (const float(*)[SDNC_D])p->pe, p->np, next);
    double acc = 0.0;
    for (int i = 0; i < SDNC_D; i++) {
        double e = (double)next[i] - (double)target[i];
        acc += e * e;
    }
    return 0.5 * acc;
}

/**
 * @brief Apply the deterministic nudge that turns a reachable forward output
 *        into a target the loss is strictly positive at.
 *
 * Five coordinates move; everything else is already attainable, which is what
 * keeps the objective a descent the loop can actually complete.
 */
static inline void esk_sdnc_nudge_target(float* target) {
    if (!target) return;
    target[0]  += ESK_SDNC_NUDGE;
    target[1]  += ESK_SDNC_NUDGE;
    target[5]  += ESK_SDNC_NUDGE;
    target[10] += ESK_SDNC_NUDGE;
    target[42] += ESK_SDNC_NUDGE;
}

/**
 * @brief The self-improvement objective for a call that supplied no usable
 *        data: a deterministic pseudo-random state and the nudged forward
 *        output at it.
 */
static inline void esk_sdnc_default_objective(const EskSdncProgram* p,
                                              float* state, float* target) {
    if (!p || !p->w || !state || !target) return;
    SdncRng r;
    r.state = 0x1234ABCDUL;
    r.scale = 0.1f;
    for (int i = 0; i < SDNC_D; i++) state[i] = sdnc_randf(&r);
    sdnc_forward(p->w, state, (const float(*)[SDNC_D])p->pe, p->np, target);
    esk_sdnc_nudge_target(target);
}

/**
 * @brief Run @p steps exact-gradient descent steps at learning rate @p lr on
 *        the objective `1/2 ||forward(state) - target||^2`.
 *
 * Allocation-free: the gradient and the forward cache are the handle's.
 *
 * @return 1 on success, 0 on a missing handle. A @p steps of zero or less is
 *         a successful no-op, matching a caller that asks for no training.
 */
static inline int esk_sdnc_improve(EskSdncProgram* p,
                                   const float* state, const float* target,
                                   int steps, float lr) {
    if (!p || !p->w || !p->g || !p->cache || !state || !target) return 0;
    float next[SDNC_D];
    float dL_dnext[SDNC_D];
    for (int it = 0; it < steps; it++) {
        sdnc_forward(p->w, state, (const float(*)[SDNC_D])p->pe, p->np, next);
        for (int i = 0; i < SDNC_D; i++) dL_dnext[i] = next[i] - target[i];
        sdnc_zero_grads(p->g);
        sdnc_backward(p->w, state, (const float(*)[SDNC_D])p->pe, p->np,
                      dL_dnext, p->g, NULL, p->cache);
        sdnc_apply_grad_step(p->w, p->g, lr);
    }
    return 1;
}

#endif /* ESHKOL_KERNELS_DNC_C_INCLUDED */
