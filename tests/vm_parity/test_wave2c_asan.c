/**
 * @file test_wave2c_asan.c
 * @brief Standalone memory-, bounds- and gradient-verification harness for
 *        the ADR-0064 Wave 2C differentiable-memory and weight-program
 *        kernels (lib/core/kernels_dnc.c).
 *
 * Build and run (ASan + UBSan, warnings as errors):
 *
 *   clang -std=c11 -Wall -Wextra -Werror -fsanitize=address,undefined -g \
 *         -Iinc -Ilib/backend tests/vm_parity/test_wave2c_asan.c -lm \
 *         -o <outdir>/test_wave2c_asan && <outdir>/test_wave2c_asan
 *
 * The harness builds the pure kernel layer directly — no interpreter, no
 * `Value`, no heap table — against an arena that hands out ONE host
 * allocation per request. That is the whole point: every buffer a kernel
 * touches carries its own sanitizer redzone, so an index that walks one
 * element past a weight row, a usage vector or a flattened gradient is a
 * reported error rather than a silent read of the neighbouring allocation.
 *
 * Coverage:
 *   - the memory bank: creation, refused dimensions, the element-count
 *     overflow guard, location and content addressing, the erase/add write,
 *     least-used allocation weighting, and every operand-length refusal;
 *   - the read gradient: agreement with central finite differences in BOTH
 *     the key and a memory cell, and the loss it reports;
 *   - the weight-program: parameter flattening and its inverse, forward
 *     determinism, the gradient's agreement with central finite differences
 *     on individual weight slots, the refused backward temperatures, and a
 *     descent loop whose loss must actually decrease, step after step.
 *
 * Copyright (C) Tsotchke Corporation. MIT License.
 */

#include <assert.h>
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../../lib/core/kernels_dnc.c"

/* ════════════════════════════════════════════════════════════════════════
 * A one-allocation-per-request arena, so the sanitizer sees exact extents
 * ════════════════════════════════════════════════════════════════════════ */

typedef struct HarnessBlock {
    struct HarnessBlock* next;
    void*                data;
} HarnessBlock;

typedef struct {
    HarnessBlock* head;
    int           allocations;
    int           refuse_after;   /**< -1 = never refuse */
} HarnessArena;

/* An arena refuses an implausible request instead of passing it to the host,
 * exactly as the VM region stack does when a block that size cannot be
 * carved. The kernels must treat that refusal as a refusal. */
#define HARNESS_MAX_REQUEST ((size_t)1 << 30)

static void* harness_alloc(void* ctx, size_t size) {
    HarnessArena* a = (HarnessArena*)ctx;
    if (!a) return NULL;
    if (a->refuse_after >= 0 && a->allocations >= a->refuse_after) return NULL;
    if (size == 0 || size > HARNESS_MAX_REQUEST) return NULL;
    void* data = malloc(size);
    if (!data) return NULL;
    HarnessBlock* b = (HarnessBlock*)malloc(sizeof(HarnessBlock));
    if (!b) { free(data); return NULL; }
    b->data = data;
    b->next = a->head;
    a->head = b;
    a->allocations++;
    return data;
}

static void harness_arena_init(HarnessArena* a) {
    a->head = NULL;
    a->allocations = 0;
    a->refuse_after = -1;
}

static void harness_arena_release(HarnessArena* a) {
    HarnessBlock* b = a->head;
    while (b) {
        HarnessBlock* next = b->next;
        free(b->data);
        free(b);
        b = next;
    }
    a->head = NULL;
}

static EskKernelArena harness_arena(HarnessArena* a) {
    EskKernelArena arena;
    arena.alloc = harness_alloc;
    arena.ctx = a;
    return arena;
}

/* ════════════════════════════════════════════════════════════════════════
 * Assertions
 * ════════════════════════════════════════════════════════════════════════ */

static int g_checks;

#define CHECK(cond) do { \
    ++g_checks; \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        return 1; \
    } \
} while (0)

#define CHECK_CLOSE(a, b, tol) do { \
    ++g_checks; \
    double a_ = (double)(a), b_ = (double)(b); \
    if (!(fabs(a_ - b_) <= (tol))) { \
        fprintf(stderr, "FAIL %s:%d: |%g - %g| > %g\n", \
                __FILE__, __LINE__, a_, b_, (double)(tol)); \
        return 1; \
    } \
} while (0)

/** @brief Largest absolute difference between two equal-length vectors. */
static double max_abs_diff(const double* a, const double* b, int n) {
    double m = 0.0;
    for (int i = 0; i < n; i++) {
        double d = fabs(a[i] - b[i]);
        if (d > m) m = d;
    }
    return m;
}

/** @brief Sum of a vector, for the "these are weights" invariant. */
static double vec_sum(const double* v, int n) {
    double s = 0.0;
    for (int i = 0; i < n; i++) s += v[i];
    return s;
}

/** @brief Relative difference, with an absolute floor so a gradient that is
 *         legitimately zero does not divide by zero. */
static double rel_diff(double a, double b) {
    double den = fabs(a) > fabs(b) ? fabs(a) : fabs(b);
    if (den < 1e-8) den = 1e-8;
    return fabs(a - b) / den;
}

/* ════════════════════════════════════════════════════════════════════════
 * Memory bank — lifecycle and refusals
 * ════════════════════════════════════════════════════════════════════════ */

static int test_dnc_lifecycle(void) {
    HarnessArena ha;
    harness_arena_init(&ha);
    EskKernelArena arena = harness_arena(&ha);

    EskDncMemory* h = esk_dnc_memory_create(&arena, 8, 4);
    CHECK(h != NULL);
    CHECK(h->N == 8 && h->W == 4);
    CHECK(esk_dnc_cell_count(h) == 32);

    /* A fresh bank is zero in both the cells and the usage vector: every
     * later expectation (an exact round trip, a uniform allocation weight)
     * rests on that. */
    for (int i = 0; i < 32; i++) CHECK(h->mem[i] == 0.0);
    for (int i = 0; i < 8; i++) CHECK(h->usage[i] == 0.0);

    /* Non-positive dimensions are refused rather than clamped. */
    CHECK(esk_dnc_memory_create(&arena, 0, 4) == NULL);
    CHECK(esk_dnc_memory_create(&arena, 8, 0) == NULL);
    CHECK(esk_dnc_memory_create(&arena, -1, 4) == NULL);
    CHECK(esk_dnc_memory_create(&arena, 8, -1) == NULL);
    CHECK(esk_dnc_memory_create(NULL, 8, 4) == NULL);

    /* A row/column product that cannot be represented is refused BEFORE any
     * allocation is attempted, which is what keeps the multiplication from
     * wrapping into a small, plausible-looking request. */
    {
        int huge = (int)(1u << 30);
        CHECK(esk_dnc_memory_create(&arena, huge, huge) == NULL);
    }

    /* An arena that stops serving produces a refusal, never a partly built
     * handle a later kernel would dereference. */
    {
        HarnessArena tight;
        harness_arena_init(&tight);
        tight.refuse_after = 3;          /* handle + mem + usage, then stop */
        EskKernelArena small = harness_arena(&tight);
        CHECK(esk_dnc_memory_create(&small, 4, 4) == NULL);
        harness_arena_release(&tight);
    }

    harness_arena_release(&ha);
    return 0;
}

/* ════════════════════════════════════════════════════════════════════════
 * Addressing
 * ════════════════════════════════════════════════════════════════════════ */

static int test_dnc_addressing(void) {
    HarnessArena ha;
    harness_arena_init(&ha);
    EskKernelArena arena = harness_arena(&ha);

    const int N = 16, W = 4;
    EskDncMemory* h = esk_dnc_memory_create(&arena, N, W);
    CHECK(h != NULL);

    double w[16];

    /* Location addressing at a high inverse temperature is a one-hot
     * indicator at the integer address. */
    CHECK(esk_dnc_loc_address(5.0, 10000.0, w, N) == 1);
    CHECK_CLOSE(vec_sum(w, N), 1.0, 1e-12);
    CHECK_CLOSE(w[5], 1.0, 1e-9);
    for (int i = 0; i < N; i++) if (i != 5) CHECK_CLOSE(w[i], 0.0, 1e-9);

    /* At a low inverse temperature the same bump is smooth and still
     * normalized — the differentiable regime. */
    CHECK(esk_dnc_loc_address(5.0, 0.5, w, N) == 1);
    CHECK_CLOSE(vec_sum(w, N), 1.0, 1e-12);
    for (int i = 0; i < N; i++) CHECK(w[i] > 0.0 && w[i] < 1.0);

    /* An address outside the bank is answered, not refused: the bump simply
     * normalizes over the rows that exist. */
    CHECK(esk_dnc_loc_address(-3.0, 4.0, w, N) == 1);
    CHECK_CLOSE(vec_sum(w, N), 1.0, 1e-9);
    CHECK(esk_dnc_loc_address(1000.0, 4.0, w, N) == 1);

    /* Refusals: a null output, a non-positive extent. */
    CHECK(esk_dnc_loc_address(1.0, 1.0, NULL, N) == 0);
    CHECK(esk_dnc_loc_address(1.0, 1.0, w, 0) == 0);
    CHECK(esk_dnc_loc_address(1.0, 1.0, w, -4) == 0);

    /* Content addressing over the zero bank: every cosine similarity is the
     * same, so the softmax is exactly uniform. */
    double key[4] = { 0.5, -0.25, 0.75, 1.0 };
    CHECK(esk_dnc_content_address(h, key, W, 2.0, w, N) == 1);
    CHECK_CLOSE(vec_sum(w, N), 1.0, 1e-12);
    for (int i = 0; i < N; i++) CHECK_CLOSE(w[i], 1.0 / (double)N, 1e-12);

    /* Write one row, then content addressing must concentrate on it. */
    {
        double wv[16], erase[4], add[4];
        CHECK(esk_dnc_loc_address(7.0, 10000.0, wv, N) == 1);
        for (int j = 0; j < W; j++) { erase[j] = 1.0; add[j] = key[j]; }
        CHECK(esk_dnc_write(h, wv, N, erase, W, add, W) == 1);
        CHECK(esk_dnc_content_address(h, key, W, 50.0, w, N) == 1);
        CHECK(w[7] > 0.9);
        CHECK_CLOSE(vec_sum(w, N), 1.0, 1e-12);
    }

    /* Content-addressing refusals: the key must be exactly W long and the
     * output exactly N long. Neither is padded or truncated — a silent
     * length coercion here would read uninitialized memory. */
    CHECK(esk_dnc_content_address(h, key, W - 1, 1.0, w, N) == 0);
    CHECK(esk_dnc_content_address(h, key, W + 1, 1.0, w, N) == 0);
    CHECK(esk_dnc_content_address(h, key, W, 1.0, w, N - 1) == 0);
    CHECK(esk_dnc_content_address(h, key, W, 1.0, w, N + 1) == 0);
    CHECK(esk_dnc_content_address(h, NULL, W, 1.0, w, N) == 0);
    CHECK(esk_dnc_content_address(h, key, W, 1.0, NULL, N) == 0);
    CHECK(esk_dnc_content_address(NULL, key, W, 1.0, w, N) == 0);

    harness_arena_release(&ha);
    return 0;
}

/* ════════════════════════════════════════════════════════════════════════
 * Write / read round trip at a high inverse temperature
 * ════════════════════════════════════════════════════════════════════════ */

static int test_dnc_exact_round_trip(void) {
    HarnessArena ha;
    harness_arena_init(&ha);
    EskKernelArena arena = harness_arena(&ha);

    const int N = 64, W = 8, M = 40;
    EskDncMemory* h = esk_dnc_memory_create(&arena, N, W);
    CHECK(h != NULL);

    double wv[64], erase[8], add[8], rd[8], expect[8];
    for (int j = 0; j < W; j++) erase[j] = 1.0;   /* full erase: write == add */

    for (int a = 0; a < M; a++) {
        CHECK(esk_dnc_loc_address((double)a, 10000.0, wv, N) == 1);
        for (int j = 0; j < W; j++) add[j] = (double)(a * W + j) * 0.5 - 7.0;
        CHECK(esk_dnc_write(h, wv, N, erase, W, add, W) == 1);
    }

    double worst = 0.0;
    for (int a = 0; a < M; a++) {
        CHECK(esk_dnc_loc_address((double)a, 10000.0, wv, N) == 1);
        CHECK(esk_dnc_read(h, wv, N, rd, W) == 1);
        for (int j = 0; j < W; j++) expect[j] = (double)(a * W + j) * 0.5 - 7.0;
        double e = max_abs_diff(rd, expect, W);
        if (e > worst) worst = e;
    }
    printf("      round-trip worst absolute error: %.3g\n", worst);
    CHECK(worst < 1e-5);

    /* Usage accumulates the write weight: M rows saw a unit write, the rest
     * none. That is what the allocation weighting below reads. */
    for (int i = 0; i < N; i++) {
        if (i < M) CHECK(h->usage[i] > 0.5);
        else       CHECK(h->usage[i] < 1e-6);
    }

    /* Allocation weighting favours the never-written rows. */
    {
        double aw[64];
        CHECK(esk_dnc_alloc_weights(h, 4.0, aw, N) == 1);
        CHECK_CLOSE(vec_sum(aw, N), 1.0, 1e-12);
        double used_max = 0.0, unused_min = 1.0;
        for (int i = 0; i < N; i++) {
            if (i < M) { if (aw[i] > used_max) used_max = aw[i]; }
            else       { if (aw[i] < unused_min) unused_min = aw[i]; }
        }
        CHECK(unused_min > used_max);
        CHECK(esk_dnc_alloc_weights(h, 4.0, aw, N - 1) == 0);
        CHECK(esk_dnc_alloc_weights(h, 4.0, NULL, N) == 0);
        CHECK(esk_dnc_alloc_weights(NULL, 4.0, aw, N) == 0);
    }

    /* Read and write refusals, one operand at a time. */
    CHECK(esk_dnc_read(h, wv, N - 1, rd, W) == 0);
    CHECK(esk_dnc_read(h, wv, N, rd, W - 1) == 0);
    CHECK(esk_dnc_read(h, NULL, N, rd, W) == 0);
    CHECK(esk_dnc_read(h, wv, N, NULL, W) == 0);
    CHECK(esk_dnc_write(h, wv, N - 1, erase, W, add, W) == 0);
    CHECK(esk_dnc_write(h, wv, N, erase, W - 1, add, W) == 0);
    CHECK(esk_dnc_write(h, wv, N, erase, W, add, W + 1) == 0);
    CHECK(esk_dnc_write(h, NULL, N, erase, W, add, W) == 0);
    CHECK(esk_dnc_write(h, wv, N, NULL, W, add, W) == 0);
    CHECK(esk_dnc_write(h, wv, N, erase, W, NULL, W) == 0);
    CHECK(esk_dnc_write(NULL, wv, N, erase, W, add, W) == 0);

    harness_arena_release(&ha);
    return 0;
}

/* ════════════════════════════════════════════════════════════════════════
 * Read gradient against central finite differences
 * ════════════════════════════════════════════════════════════════════════ */

/** @brief The scalar objective the read gradient differentiates:
 *         `1/2 ||read(content_address(key, beta)) - target||^2`. */
static double dnc_loss_at(EskDncMemory* h, const double* key,
                          const double* target, double beta) {
    double w[64], rd[8];
    if (!esk_dnc_content_address(h, key, h->W, beta, w, h->N)) return NAN;
    if (!esk_dnc_read(h, w, h->N, rd, h->W)) return NAN;
    double acc = 0.0;
    for (int j = 0; j < h->W; j++) {
        double e = rd[j] - target[j];
        acc += e * e;
    }
    return 0.5 * acc;
}

static int test_dnc_read_grad(void) {
    HarnessArena ha;
    harness_arena_init(&ha);
    EskKernelArena arena = harness_arena(&ha);

    const int N = 64, W = 8;
    EskDncMemory* h = esk_dnc_memory_create(&arena, N, W);
    CHECK(h != NULL);

    /* Populate the bank the same way the round-trip check does, so the
     * similarities are genuinely distinct and the gradient is informative. */
    {
        double wv[64], erase[8], add[8];
        for (int j = 0; j < W; j++) erase[j] = 1.0;
        for (int a = 0; a < 40; a++) {
            CHECK(esk_dnc_loc_address((double)a, 10000.0, wv, N) == 1);
            for (int j = 0; j < W; j++) add[j] = (double)(a * W + j) * 0.5 - 7.0;
            CHECK(esk_dnc_write(h, wv, N, erase, W, add, W) == 1);
        }
    }

    double key[8]    = { 0.3, -0.5, 0.2, 0.8, -0.1, 0.4, -0.7, 0.6 };
    double target[8] = { 1.0, -1.0, 0.5, 0.0,  0.2, -0.3, 0.9, -0.4 };
    const double beta = 2.0;

    double grad_key[8];
    double* grad_mem = (double*)malloc((size_t)N * (size_t)W * sizeof(double));
    CHECK(grad_mem != NULL);

    double loss = -1.0;
    CHECK(esk_dnc_read_grad(h, key, W, target, W, beta,
                            grad_key, W, grad_mem, (size_t)N * (size_t)W,
                            &loss) == 1);

    /* The reported loss is the objective the finite differences below
     * perturb, not an unrelated number. */
    CHECK_CLOSE(loss, dnc_loss_at(h, key, target, beta), 1e-12);

    /* Central differences in every key coordinate. */
    {
        const double step = 1e-4;
        double worst = 0.0;
        for (int t = 0; t < W; t++) {
            double saved = key[t];
            key[t] = saved + step;
            double lp = dnc_loss_at(h, key, target, beta);
            key[t] = saved - step;
            double lm = dnc_loss_at(h, key, target, beta);
            key[t] = saved;
            double fd = (lp - lm) / (2.0 * step);
            double r = rel_diff(fd, grad_key[t]);
            if (r > worst) worst = r;
        }
        printf("      key gradient worst relative error:    %.3g\n", worst);
        CHECK(worst < 1e-3);
    }

    /* Central differences in individual memory cells — the half of the
     * gradient the oracle extends from its single-row formula.
     *
     * The probe rows are all WRITTEN rows. A row that is still identically
     * zero is a singularity of the cosine similarity (its norm appears in a
     * denominator the epsilon floor alone keeps finite), so the derivative
     * there is real but no finite difference resolves it; the check below
     * confirms the kernel answers a finite number at such a row instead of
     * pretending to be differentiable at it. */
    {
        const double step = 1e-3;
        const int probe_rows[5] = { 0, 3, 17, 29, 39 };
        double worst = 0.0;
        for (int pr = 0; pr < 5; pr++) {
            for (int t = 0; t < W; t += 3) {
                size_t cell = (size_t)probe_rows[pr] * (size_t)W + (size_t)t;
                double saved = h->mem[cell];
                h->mem[cell] = saved + step;
                double lp = dnc_loss_at(h, key, target, beta);
                h->mem[cell] = saved - step;
                double lm = dnc_loss_at(h, key, target, beta);
                h->mem[cell] = saved;
                double fd = (lp - lm) / (2.0 * step);
                double r = rel_diff(fd, grad_mem[cell]);
                if (r > worst) worst = r;
            }
        }
        printf("      memory gradient worst relative error: %.3g\n", worst);
        CHECK(worst < 1e-3);

        /* A row that was never written: the gradient is finite, which is all
         * that can be asked at the zero vector. */
        for (int t = 0; t < W; t++) CHECK(isfinite(grad_mem[(size_t)63 * W + t]));
    }

    /* Descent on the key strictly decreases the loss — the gradient has the
     * right SIGN as well as the right magnitude. */
    {
        double lkey[8];
        for (int j = 0; j < W; j++) lkey[j] = 0.1;
        double first = dnc_loss_at(h, lkey, target, beta);
        for (int step_i = 0; step_i < 100; step_i++) {
            CHECK(esk_dnc_read_grad(h, lkey, W, target, W, beta,
                                    grad_key, W, grad_mem,
                                    (size_t)N * (size_t)W, NULL) == 1);
            for (int j = 0; j < W; j++) lkey[j] -= 0.5 * grad_key[j];
        }
        double last = dnc_loss_at(h, lkey, target, beta);
        printf("      key descent loss: %.6g -> %.6g\n", first, last);
        CHECK(last < first);
    }

    /* Gradient refusals: every length is checked against the bank, and the
     * flattened cell gradient must be exactly N*W long. */
    CHECK(esk_dnc_read_grad(h, key, W - 1, target, W, beta, grad_key, W,
                            grad_mem, (size_t)N * (size_t)W, NULL) == 0);
    CHECK(esk_dnc_read_grad(h, key, W, target, W + 1, beta, grad_key, W,
                            grad_mem, (size_t)N * (size_t)W, NULL) == 0);
    CHECK(esk_dnc_read_grad(h, key, W, target, W, beta, grad_key, W - 1,
                            grad_mem, (size_t)N * (size_t)W, NULL) == 0);
    CHECK(esk_dnc_read_grad(h, key, W, target, W, beta, grad_key, W,
                            grad_mem, (size_t)N * (size_t)W - 1, NULL) == 0);
    CHECK(esk_dnc_read_grad(h, key, W, target, W, beta, grad_key, W,
                            NULL, (size_t)N * (size_t)W, NULL) == 0);
    CHECK(esk_dnc_read_grad(NULL, key, W, target, W, beta, grad_key, W,
                            grad_mem, (size_t)N * (size_t)W, NULL) == 0);

    free(grad_mem);
    harness_arena_release(&ha);
    return 0;
}

/* ════════════════════════════════════════════════════════════════════════
 * Weight-program lifecycle, parameters and forward pass
 * ════════════════════════════════════════════════════════════════════════ */

static int test_sdnc_params(void) {
    HarnessArena ha;
    harness_arena_init(&ha);
    EskKernelArena arena = harness_arena(&ha);

    const size_t n = esk_sdnc_param_count();
    CHECK(n > 1000);

    EskSdncProgram* p = esk_sdnc_program_create(&arena, esk_sdnc_name_hash("fib", 3));
    CHECK(p != NULL);
    CHECK(p->np == ESK_SDNC_NP);

    /* The name hash is reproducible and separates distinct names, which is
     * what makes a named program a named program. */
    CHECK(esk_sdnc_name_hash("fib", 3) == esk_sdnc_name_hash("fib", 3));
    CHECK(esk_sdnc_name_hash("fib", 3) != esk_sdnc_name_hash("ack", 3));
    CHECK(esk_sdnc_name_hash(NULL, 0) == esk_sdnc_name_hash("", 0));
    /* An embedded NUL ends the name, so a padded buffer hashes as the name. */
    CHECK(esk_sdnc_name_hash("fib\0\0\0", 6) == esk_sdnc_name_hash("fib", 3));

    /* An arena that stops serving refuses the program rather than returning
     * a handle with a null weight set. */
    {
        HarnessArena tight;
        harness_arena_init(&tight);
        tight.refuse_after = 2;
        EskKernelArena small = harness_arena(&tight);
        CHECK(esk_sdnc_program_create(&small, 1) == NULL);
        harness_arena_release(&tight);
    }
    CHECK(esk_sdnc_program_create(NULL, 1) == NULL);

    double* a = (double*)malloc(n * sizeof(double));
    double* b = (double*)malloc(n * sizeof(double));
    CHECK(a != NULL && b != NULL);

    CHECK(esk_sdnc_params(p, a, n) == 1);
    /* Refusals: the vector length is the parameter count exactly. */
    CHECK(esk_sdnc_params(p, a, n - 1) == 0);
    CHECK(esk_sdnc_params(p, a, n + 1) == 0);
    CHECK(esk_sdnc_params(p, NULL, n) == 0);
    CHECK(esk_sdnc_params(NULL, a, n) == 0);

    /* Writing the flattened vector back and reading it again is the
     * identity: the two walks agree slot for slot, in order. */
    CHECK(esk_sdnc_set_params(p, a, n) == 1);
    CHECK(esk_sdnc_params(p, b, n) == 1);
    for (size_t i = 0; i < n; i++) {
        if (a[i] != b[i]) {
            fprintf(stderr, "FAIL %s:%d: parameter %zu changed: %g -> %g\n",
                    __FILE__, __LINE__, i, a[i], b[i]);
            free(a); free(b); harness_arena_release(&ha);
            return 1;
        }
    }
    ++g_checks;

    /* A short source vector sets the leading parameters and zeroes the rest,
     * which is the documented padding contract — and, crucially, reads only
     * the elements the caller actually supplied. */
    {
        double head[32];
        for (int i = 0; i < 32; i++) head[i] = 0.25 * (double)(i + 1);
        CHECK(esk_sdnc_set_params(p, head, 32) == 1);
        CHECK(esk_sdnc_params(p, b, n) == 1);
        for (int i = 0; i < 32; i++) CHECK_CLOSE(b[i], head[i], 1e-9);
        CHECK(b[32] == 0.0);
        CHECK(b[n - 1] == 0.0);
    }
    CHECK(esk_sdnc_set_params(p, NULL, n) == 0);
    CHECK(esk_sdnc_set_params(NULL, a, n) == 0);

    /* Restore the initialization before the forward checks below. */
    CHECK(esk_sdnc_set_params(p, a, n) == 1);

    free(a);
    free(b);
    harness_arena_release(&ha);
    return 0;
}

static int test_sdnc_forward(void) {
    HarnessArena ha;
    harness_arena_init(&ha);
    EskKernelArena arena = harness_arena(&ha);

    EskSdncProgram* p = esk_sdnc_program_create(&arena, esk_sdnc_name_hash("fib", 3));
    CHECK(p != NULL);

    float state[SDNC_D], out_a[SDNC_D], out_b[SDNC_D];

    /* A short input pads with zeros rather than being refused. */
    {
        double leading[2] = { 1.0, 0.5 };
        CHECK(esk_sdnc_read_state(leading, 2, state, SDNC_D) == 1);
        CHECK(state[0] == 1.0f);
        CHECK(state[1] == 0.5f);
        for (int i = 2; i < SDNC_D; i++) CHECK(state[i] == 0.0f);
    }
    /* An over-long input is truncated to the state width, and a missing one
     * still leaves the destination fully initialized. */
    {
        float probe[4];
        double many[8] = { 1, 2, 3, 4, 5, 6, 7, 8 };
        CHECK(esk_sdnc_read_state(many, 8, probe, 4) == 1);
        CHECK(probe[3] == 4.0f);
        CHECK(esk_sdnc_read_state(NULL, 8, probe, 4) == 0);
        for (int i = 0; i < 4; i++) CHECK(probe[i] == 0.0f);
        CHECK(esk_sdnc_read_state(many, 8, NULL, 4) == 0);
        CHECK(esk_sdnc_read_state(many, 8, probe, 0) == 0);
    }

    CHECK(esk_sdnc_run(p, state, out_a, SDNC_D) == 1);
    CHECK(esk_sdnc_run(p, state, out_b, SDNC_D) == 1);
    for (int i = 0; i < SDNC_D; i++) CHECK(out_a[i] == out_b[i]);
    for (int i = 0; i < SDNC_D; i++) CHECK(isfinite(out_a[i]));

    /* A different named program computes a different forward output: the
     * name reaches the arithmetic through the position embeddings. */
    {
        EskSdncProgram* q = esk_sdnc_program_create(&arena, esk_sdnc_name_hash("ack", 3));
        CHECK(q != NULL);
        float out_q[SDNC_D];
        CHECK(esk_sdnc_run(q, state, out_q, SDNC_D) == 1);
        int differs = 0;
        for (int i = 0; i < SDNC_D; i++) if (out_q[i] != out_a[i]) differs = 1;
        CHECK(differs);
    }

    /* Forward refusals: the output width is the state width exactly. */
    CHECK(esk_sdnc_run(p, state, out_a, SDNC_D - 1) == 0);
    CHECK(esk_sdnc_run(p, state, out_a, SDNC_D + 1) == 0);
    CHECK(esk_sdnc_run(p, NULL, out_a, SDNC_D) == 0);
    CHECK(esk_sdnc_run(p, state, NULL, SDNC_D) == 0);
    CHECK(esk_sdnc_run(NULL, state, out_a, SDNC_D) == 0);

    harness_arena_release(&ha);
    return 0;
}

/* ════════════════════════════════════════════════════════════════════════
 * Weight gradient against central finite differences
 * ════════════════════════════════════════════════════════════════════════ */

static int test_sdnc_weight_grad(void) {
    HarnessArena ha;
    harness_arena_init(&ha);
    EskKernelArena arena = harness_arena(&ha);

    const size_t n = esk_sdnc_param_count();
    EskSdncProgram* p = esk_sdnc_program_create(&arena, esk_sdnc_name_hash("grad", 4));
    CHECK(p != NULL);

    float state[SDNC_D], target[SDNC_D];
    for (int i = 0; i < SDNC_D; i++) state[i] = 0.0f;
    state[0] = 1.0f;
    state[1] = 0.5f;
    CHECK(esk_sdnc_run(p, state, target, SDNC_D) == 1);
    esk_sdnc_nudge_target(target);

    double* flat = (double*)malloc(n * sizeof(double));
    CHECK(flat != NULL);
    CHECK(esk_sdnc_weight_grad(p, state, target, 1.0f, 1.0f, flat, n) == 1);

    /* Every entry of the flattened gradient is a real number: a NaN here
     * would silently poison a descent step. */
    for (size_t i = 0; i < n; i++) {
        if (!isfinite(flat[i])) {
            fprintf(stderr, "FAIL %s:%d: gradient entry %zu is not finite\n",
                    __FILE__, __LINE__, i);
            free(flat); harness_arena_release(&ha);
            return 1;
        }
    }
    ++g_checks;

    /* The gradient is not identically zero at a nudged target. */
    {
        double mag = 0.0;
        for (size_t i = 0; i < n; i++) mag += fabs(flat[i]);
        CHECK(mag > 0.0);
    }

    /* Central differences on individual weight slots, read straight out of
     * the handle's gradient buffer so the comparison does not depend on the
     * flatten order being right (test_sdnc_params already settled that).
     *
     * The weights are single precision and the forward pass stacks a squared
     * activation, so a slot whose true derivative is near zero cannot be
     * resolved relatively by ANY step: the difference of two losses is then
     * entirely rounding. Such a slot is held to an ABSOLUTE tolerance
     * instead, which is the real claim about it — both numbers are
     * negligible. A wrong rule fails both tolerances by orders of magnitude.
     */
    {
        const float step = 0.1f;
        const double rel_tol = 1e-2;
        const double abs_tol = 1e-5;
        double worst_rel = 0.0;
        for (int i = 0; i < 4; i++) {
            struct { float* slot; const float* grad; } probes[4] = {
                { &p->w->ff_down_b[0][i], &p->g->dff_down_b[0][i] },
                { &p->w->ff_down_b[1][i], &p->g->dff_down_b[1][i] },
                { &p->w->ff_gate_b[1][i], &p->g->dff_gate_b[1][i] },
                { &p->w->bq[0][i],        &p->g->dbq[0][i]        },
            };
            for (int k = 0; k < 4; k++) {
                float saved = *probes[k].slot;
                *probes[k].slot = saved + step;
                double lp = esk_sdnc_loss(p, state, target);
                *probes[k].slot = saved - step;
                double lm = esk_sdnc_loss(p, state, target);
                *probes[k].slot = saved;
                double fd = (lp - lm) / (2.0 * (double)step);
                double an = (double)*probes[k].grad;
                double r = rel_diff(fd, an);
                if (fabs(fd - an) > abs_tol) {
                    if (r > worst_rel) worst_rel = r;
                    if (r > rel_tol) {
                        fprintf(stderr,
                                "FAIL %s:%d: slot %d/%d finite difference %g "
                                "vs gradient %g\n",
                                __FILE__, __LINE__, k, i, fd, an);
                        free(flat); harness_arena_release(&ha);
                        return 1;
                    }
                }
                ++g_checks;
            }
        }
        printf("      weight gradient worst relative error: %.3g\n", worst_rel);
    }

    /* Backward smoothing is accepted and CHANGES the gradient (that is its
     * whole purpose), while the exact case stays reproducible. */
    {
        double* smoothed = (double*)malloc(n * sizeof(double));
        double* again = (double*)malloc(n * sizeof(double));
        CHECK(smoothed != NULL && again != NULL);
        CHECK(esk_sdnc_weight_grad(p, state, target, 1.0f / 30.0f, 1.0f / 30.0f,
                                   smoothed, n) == 1);
        CHECK(esk_sdnc_weight_grad(p, state, target, 1.0f, 1.0f, again, n) == 1);
        int exact_reproducible = 1, smoothing_matters = 0;
        for (size_t i = 0; i < n; i++) {
            if (again[i] != flat[i]) exact_reproducible = 0;
            if (smoothed[i] != flat[i]) smoothing_matters = 1;
        }
        CHECK(exact_reproducible);
        CHECK(smoothing_matters);
        free(smoothed);
        free(again);
    }

    /* A non-positive or non-finite inverse temperature is refused, so a
     * caller cannot request a derivative of an undefined tempering. */
    CHECK(esk_sdnc_weight_grad(p, state, target, 0.0f, 1.0f, flat, n) == 0);
    CHECK(esk_sdnc_weight_grad(p, state, target, -1.0f, 1.0f, flat, n) == 0);
    CHECK(esk_sdnc_weight_grad(p, state, target, 1.0f, 0.0f, flat, n) == 0);
    CHECK(esk_sdnc_weight_grad(p, state, target, 1.0f, (float)INFINITY, flat, n) == 0);
    CHECK(esk_sdnc_weight_grad(p, state, target, (float)NAN, 1.0f, flat, n) == 0);
    /* And the output, when supplied, must be exactly the parameter count. */
    CHECK(esk_sdnc_weight_grad(p, state, target, 1.0f, 1.0f, flat, n - 1) == 0);
    CHECK(esk_sdnc_weight_grad(p, state, target, 1.0f, 1.0f, flat, n + 1) == 0);
    /* A NULL output leaves the gradient in the handle, which is a success. */
    CHECK(esk_sdnc_weight_grad(p, state, target, 1.0f, 1.0f, NULL, 0) == 1);
    CHECK(esk_sdnc_weight_grad(p, NULL, target, 1.0f, 1.0f, flat, n) == 0);
    CHECK(esk_sdnc_weight_grad(p, state, NULL, 1.0f, 1.0f, flat, n) == 0);
    CHECK(esk_sdnc_weight_grad(NULL, state, target, 1.0f, 1.0f, flat, n) == 0);
    CHECK(esk_sdnc_flatten_grads(p, flat, n - 1) == 0);
    CHECK(esk_sdnc_flatten_grads(NULL, flat, n) == 0);

    free(flat);
    harness_arena_release(&ha);
    return 0;
}

/* ════════════════════════════════════════════════════════════════════════
 * Self-improvement loop
 * ════════════════════════════════════════════════════════════════════════ */

static int test_sdnc_improve(void) {
    HarnessArena ha;
    harness_arena_init(&ha);
    EskKernelArena arena = harness_arena(&ha);

    EskSdncProgram* p =
        esk_sdnc_program_create(&arena, esk_sdnc_name_hash("improve", 7));
    CHECK(p != NULL);

    float state[SDNC_D], target[SDNC_D];
    for (int i = 0; i < SDNC_D; i++) state[i] = 0.0f;
    state[0] = 1.0f;
    state[1] = 0.5f;
    CHECK(esk_sdnc_run(p, state, target, SDNC_D) == 1);

    /* The nudge is what makes the objective non-trivial: before it, the
     * target IS the forward output and the loss is zero. */
    CHECK_CLOSE(esk_sdnc_loss(p, state, target), 0.0, 1e-9);
    esk_sdnc_nudge_target(target);
    double before = esk_sdnc_loss(p, state, target);
    CHECK(before > 0.0);

    /* Zero steps is a successful no-op, not a refusal and not a step. */
    CHECK(esk_sdnc_improve(p, state, target, 0, 0.01f) == 1);
    CHECK_CLOSE(esk_sdnc_loss(p, state, target), before, 0.0);
    CHECK(esk_sdnc_improve(p, state, target, -5, 0.01f) == 1);
    CHECK_CLOSE(esk_sdnc_loss(p, state, target), before, 0.0);

    /* Descent: the loss must decrease, and keep decreasing. */
    double previous = before;
    for (int round = 0; round < 3; round++) {
        CHECK(esk_sdnc_improve(p, state, target, 5, 0.01f) == 1);
        double now = esk_sdnc_loss(p, state, target);
        printf("      improvement round %d loss: %.6g -> %.6g\n",
               round, previous, now);
        CHECK(isfinite(now));
        CHECK(now < previous);
        previous = now;
    }
    CHECK(previous < before);

    /* The no-data objective is deterministic and also descends, which is the
     * path a caller that supplies no training pair takes. */
    {
        EskSdncProgram* q =
            esk_sdnc_program_create(&arena, esk_sdnc_name_hash("self", 4));
        CHECK(q != NULL);
        float s1[SDNC_D], t1[SDNC_D], s2[SDNC_D], t2[SDNC_D];
        esk_sdnc_default_objective(q, s1, t1);
        esk_sdnc_default_objective(q, s2, t2);
        for (int i = 0; i < SDNC_D; i++) {
            CHECK(s1[i] == s2[i]);
            CHECK(t1[i] == t2[i]);
        }
        double q_before = esk_sdnc_loss(q, s1, t1);
        CHECK(q_before > 0.0);
        /* The no-data state excites all SDNC_D coordinates, so the squared
         * activation makes the curvature far larger than at a sparse input:
         * the step this objective descends at is correspondingly smaller.
         * The learning rate is the CALLER's, here as in the engines. */
        CHECK(esk_sdnc_improve(q, s1, t1, 5, 1e-5f) == 1);
        double q_after = esk_sdnc_loss(q, s1, t1);
        printf("      no-data objective loss: %.6g -> %.6g\n", q_before, q_after);
        CHECK(q_after < q_before);

        /* The default objective tolerates a missing destination. */
        esk_sdnc_default_objective(q, NULL, t1);
        esk_sdnc_default_objective(NULL, s1, t1);
        ++g_checks;
    }

    CHECK(esk_sdnc_improve(p, NULL, target, 1, 0.01f) == 0);
    CHECK(esk_sdnc_improve(p, state, NULL, 1, 0.01f) == 0);
    CHECK(esk_sdnc_improve(NULL, state, target, 1, 0.01f) == 0);
    CHECK_CLOSE(esk_sdnc_loss(NULL, state, target), 0.0, 0.0);
    esk_sdnc_nudge_target(NULL);
    ++g_checks;

    harness_arena_release(&ha);
    return 0;
}

/* ════════════════════════════════════════════════════════════════════════ */

int main(void) {
    printf("Wave 2C differentiable-memory and weight-program verification\n");
    printf("  weight-program parameter count: %zu\n", esk_sdnc_param_count());

    struct { const char* name; int (*fn)(void); } suite[] = {
        { "memory bank lifecycle and refusals", test_dnc_lifecycle },
        { "content and location addressing",    test_dnc_addressing },
        { "write / read round trip",            test_dnc_exact_round_trip },
        { "read gradient vs finite differences", test_dnc_read_grad },
        { "weight-program parameters",          test_sdnc_params },
        { "weight-program forward pass",        test_sdnc_forward },
        { "weight gradient vs finite differences", test_sdnc_weight_grad },
        { "self-improvement loop",              test_sdnc_improve },
    };
    const int count = (int)(sizeof(suite) / sizeof(suite[0]));

    for (int i = 0; i < count; i++) {
        int before = g_checks;
        printf("  [%d/%d] %s\n", i + 1, count, suite[i].name);
        if (suite[i].fn() != 0) {
            printf("  [%d/%d] %s: FAILED\n", i + 1, count, suite[i].name);
            return 1;
        }
        printf("  [%d/%d] %s: %d assertions passed\n",
               i + 1, count, suite[i].name, g_checks - before);
    }

    printf("ALL %d SUITES PASSED (%d assertions)\n", count, g_checks);
    return 0;
}
