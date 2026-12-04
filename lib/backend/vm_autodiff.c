#include <eshkol/core/scalar_adjoint.h>
/**
 * @file vm_autodiff.c
 * @brief Reverse-mode automatic differentiation via Wengert tape.
 *
 * Records a computation graph (tape) during the forward pass, then
 * propagates gradients backward from output to inputs via the chain rule.
 * Supports multivariate functions and arbitrary computation DAGs.
 *
 * Native call IDs: 390-409
 *
 * Copyright (C) Tsotchke Corporation. MIT License.
 */

#include "vm_numeric.h"
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

/* ── AD Operation Types ── */

typedef enum {
    AD_ADD,       /* binary: left + right */
    AD_SUB,       /* binary: left - right */
    AD_MUL,       /* binary: left * right */
    AD_DIV,       /* binary: left / right */
    AD_SIN,       /* unary:  sin(left) */
    AD_COS,       /* unary:  cos(left) */
    AD_EXP,       /* unary:  exp(left) */
    AD_LOG,       /* unary:  log(left) */
    AD_SQRT,      /* unary:  sqrt(left) */
    AD_POW,       /* binary: left ^ saved (exponent stored in saved) */
    AD_NEG,       /* unary:  -left */
    AD_ABS,       /* unary:  |left| */
    AD_RELU,      /* unary:  max(0, left) */
    AD_SIGMOID,   /* unary:  1/(1+exp(-left)) */
    AD_TANH,      /* unary:  tanh(left) */
    AD_CONST,     /* leaf:   constant value (no gradient flows through) */
    AD_VAR,       /* leaf:   variable (gradient collection point) */
    AD_WEIGHTED_PARENTS, /* local pullback for a scalar reduction */
    AD_MATMUL_BACKWARD,  /* one dense pullback, shared by all output elements */
    AD_MATMUL_ELEMENT
} AdOpType;

/* ── Tape Node ── */

typedef struct {
    AdOpType op;
    double   value;     /* forward-pass result */
    double   gradient;  /* accumulated backward gradient (adjoint) */
    int      left;      /* index of left parent (-1 if none) */
    int      right;     /* index of right parent (-1 if none) */
    double   saved;     /* auxiliary saved value for backward pass */
    VmRational* exact_value;    /* optional exact primal sidecar */
    VmRational* exact_gradient; /* optional exact adjoint sidecar */
} AdNode;

/* A reduction stores one tape node and a contiguous sequence of partial
 * derivatives. Taking a snapshot here also preserves pre-mutation inputs. */
typedef struct {
    int parent;
    double partial;
} AdWeightedParent;

/* ── Tape ── */

typedef struct {
    uint64_t storage;
    size_t first;
} AdTensorBuffer;

typedef struct {
    int parent;
    double primal;
} AdMatrixInput;

typedef struct {
    int64_t rows, inner, columns;
    size_t inputs;
} AdMatrixProduct;

#define AD_TAPE_INIT_CAP 64

typedef struct {
    AdNode* nodes;      /* arena-allocated node array */
    int     len;        /* number of nodes on tape */
    int     cap;        /* capacity */
    VmRegionStack* rs;  /* region stack for allocation */
    AdWeightedParent* edges;
    int n_edges;
    int edge_capacity;
    AdTensorBuffer* buffers;
    size_t buffer_count, buffer_capacity;
    int* tensor_nodes;
    size_t tensor_count, tensor_capacity;
    AdMatrixProduct* products;
    size_t product_count, product_capacity;
    AdMatrixInput* matrix_inputs;
    size_t input_count, input_capacity;
    size_t matrix_tape_nodes;
    int allow_complex_intermediates; /* ordinary real loss through complex values */
} AdTape;

/* ── Tape Management ── */

/** @brief Native call 390: `(ad-tape-new)` — allocate a fresh Wengert tape
 *         backed by the given region stack. */
AdTape* ad_tape_new(VmRegionStack* rs) {
    AdTape* tape = (AdTape*)vm_alloc_object(rs, VM_SUBTYPE_AD_TAPE, sizeof(AdTape));
    if (!tape) return NULL;
    *tape = (AdTape){0};
    tape->cap = AD_TAPE_INIT_CAP;
    tape->nodes = (AdNode*)vm_alloc(rs, sizeof(AdNode) * (size_t)tape->cap);
    if (!tape->nodes) return NULL;
    tape->len = 0;
    tape->rs = rs;
    return tape;
}

/** @brief Double @p tape's node array capacity, copying existing nodes
 *         (old array is abandoned in the arena, reclaimed on region pop).
 * @return 0 on success, -1 on allocation failure.
 */
static int ad_tape_grow(AdTape* tape) {
    if (tape->cap == INT_MAX) return -1;
    int new_cap = tape->cap <= INT_MAX / 2 ? tape->cap * 2 : INT_MAX;
    if ((size_t)new_cap > SIZE_MAX / sizeof(AdNode)) return -1;
    AdNode* new_nodes = (AdNode*)vm_alloc(tape->rs, sizeof(AdNode) * (size_t)new_cap);
    if (!new_nodes) return -1;
    memcpy(new_nodes, tape->nodes, sizeof(AdNode) * (size_t)tape->len);
    tape->nodes = new_nodes;
    tape->cap = new_cap;
    /* Old nodes remain in arena — reclaimed on region pop */
    return 0;
}

/** @brief Append a new node (@p op, forward @p value, parent indices
 *         @p left/@p right, backward-pass auxiliary @p saved) to the tape,
 *         growing it if full.
 * @return The new node's index, or -1 on allocation failure.
 */
static int ad_tape_push(AdTape* tape, AdOpType op, double value,
                        int left, int right, double saved) {
    if (tape->len >= tape->cap) {
        if (ad_tape_grow(tape) != 0) return -1;
    }
    int idx = tape->len++;
    AdNode* n = &tape->nodes[idx];
    n->op = op;
    n->value = value;
    n->gradient = 0.0;
    n->left = left;
    n->right = right;
    n->saved = saved;
    n->exact_value = NULL;
    n->exact_gradient = NULL;
    return idx;
}

/* Append the local pullback of a reduction. Its input values may alias:
 * repeated parent indices must contribute separately during backpropagation. */
static int ad_append_weight(AdTape* tape, int parent, double partial) {
    if (parent < 0) return 1;
    if (parent >= tape->len || tape->n_edges == INT_MAX) return 0;
    if (tape->n_edges == tape->edge_capacity) {
        int capacity = tape->edge_capacity == 0 ? 64 :
            tape->edge_capacity <= INT_MAX / 2 ? 2 * tape->edge_capacity : INT_MAX;
        if ((size_t)capacity > SIZE_MAX / sizeof(AdWeightedParent)) return 0;
        AdWeightedParent* edges = (AdWeightedParent*)vm_alloc(
            tape->rs, (size_t)capacity * sizeof(*edges));
        if (!edges) return 0;
        if (tape->n_edges)
            memcpy(edges, tape->edges, (size_t)tape->n_edges * sizeof(*edges));
        tape->edges = edges;
        tape->edge_capacity = capacity;
    }
    tape->edges[tape->n_edges++] = (AdWeightedParent){parent, partial};
    return 1;
}

/* Storage IDs survive reshape and slice. Shadows belong to this tape, so a
 * tensor surviving a derivative call cannot retain nodes from an older pass.
 * Buffer entries contain offsets rather than pointers into the growing pool. */
static size_t ad_tensor_bucket(uint64_t id, size_t capacity) {
    return (size_t)(id * UINT64_C(11400714819323198485)) & (capacity - 1);
}

static AdTensorBuffer* ad_find_tensor_buffer(AdTensorBuffer* buffers, size_t capacity,
                                            uint64_t id) {
    size_t i = ad_tensor_bucket(id, capacity);
    while (buffers[i].storage && buffers[i].storage != id)
        i = (i + 1) & (capacity - 1);
    return &buffers[i];
}

static int* ad_tensor_nodes(AdTape* tape, uint64_t id, size_t extent, int create) {
    if (!tape || !id || !extent) return NULL;
    if (tape->buffer_capacity) {
        AdTensorBuffer* row = ad_find_tensor_buffer(tape->buffers, tape->buffer_capacity, id);
        if (row->storage) return tape->tensor_nodes + row->first;
    }
    if (!create) return NULL;
    if (tape->buffer_count >= tape->buffer_capacity / 2) {
        if (tape->buffer_capacity > SIZE_MAX / (2 * sizeof(AdTensorBuffer))) return NULL;
        size_t cap = tape->buffer_capacity ? tape->buffer_capacity * 2 : 16;
        AdTensorBuffer* next = (AdTensorBuffer*)vm_alloc(tape->rs, cap * sizeof(*next));
        if (!next) return NULL;
        memset(next, 0, cap * sizeof(*next));
        for (size_t i = 0; i < tape->buffer_capacity; ++i) {
            AdTensorBuffer row = tape->buffers[i];
            if (row.storage) *ad_find_tensor_buffer(next, cap, row.storage) = row;
        }
        tape->buffers = next;
        tape->buffer_capacity = cap;
    }
    if (extent > SIZE_MAX / sizeof(int) - tape->tensor_count) return NULL;
    size_t end = tape->tensor_count + extent;
    if (end > tape->tensor_capacity) {
        size_t cap = end;
        if (tape->tensor_capacity <= SIZE_MAX / (2 * sizeof(int)) &&
            tape->tensor_capacity * 2 > cap) cap = tape->tensor_capacity * 2;
        int* next = (int*)vm_alloc(tape->rs, cap * sizeof(*next));
        if (!next) return NULL;
        if (tape->tensor_count)
            memcpy(next, tape->tensor_nodes, tape->tensor_count * sizeof(*next));
        tape->tensor_nodes = next;
        tape->tensor_capacity = cap;
    }
    size_t first = tape->tensor_count;
    for (size_t i = first; i < end; ++i) tape->tensor_nodes[i] = -1;
    *ad_find_tensor_buffer(tape->buffers, tape->buffer_capacity, id) =
        (AdTensorBuffer){id, first};
    ++tape->buffer_count;
    tape->tensor_count = end;
    return tape->tensor_nodes + first;
}

static void* ad_reserve_array(AdTape* tape, void* previous, size_t count,
                              size_t* capacity, size_t extra, size_t width) {
    size_t limit = SIZE_MAX / width;
    if (count > limit || extra > limit - count) return NULL;
    size_t required = count + extra;
    if (*capacity >= required) return previous;
    size_t cap = required;
    if (*capacity <= limit / 2 && *capacity * 2 > cap) cap = *capacity * 2;
    void* next = vm_alloc(tape->rs, cap * width);
    if (!next) return NULL;
    if (count) memcpy(next, previous, count * width);
    *capacity = cap;
    return next;
}

/* For C=AB, dA=G B^T and dB=A^T G. Each input is captured once at the
 * forward call. Output nodes hold the components of G until this shared
 * pullback runs, so the tape stores O(MK + KN + MN) values. */
static void ad_matrix_backward(AdTape* tape, int trigger, const AdMatrixProduct* p) {
    const AdMatrixInput* a = tape->matrix_inputs + p->inputs;
    const AdMatrixInput* b = a + p->rows * p->inner;
    for (int64_t i = 0; i < p->rows; ++i) {
        for (int64_t j = 0; j < p->columns; ++j) {
            double g = tape->nodes[trigger + 1 + i * p->columns + j].gradient;
            if (g == 0.0) continue;
            for (int64_t k = 0; k < p->inner; ++k) {
                AdMatrixInput l = a[i * p->inner + k];
                AdMatrixInput r = b[k * p->columns + j];
                if (l.parent >= 0) tape->nodes[l.parent].gradient += g * r.primal;
                if (r.parent >= 0) tape->nodes[r.parent].gradient += g * l.primal;
            }
        }
    }
}

/* ── Leaf Nodes ── */

/** @brief Native call 391: record a constant leaf node (gradient never
 *         flows through it). */
int ad_const(AdTape* tape, double value) {
    return ad_tape_push(tape, AD_CONST, value, -1, -1, 0.0);
}

/** @brief Native call 392: record a variable leaf node (a gradient
 *         collection point for ad_get_gradient()/ad_gradient()). */
int ad_var(AdTape* tape, double value) {
    return ad_tape_push(tape, AD_VAR, value, -1, -1, 0.0);
}

/* ── Binary Operations ── */

/** @brief Native call 393: record @p left + @p right. */
int ad_add(AdTape* tape, int left, int right) {
    double v = tape->nodes[left].value + tape->nodes[right].value;
    return ad_tape_push(tape, AD_ADD, v, left, right, 0.0);
}

/** @brief Native call 394: record @p left - @p right. */
int ad_sub(AdTape* tape, int left, int right) {
    double v = tape->nodes[left].value - tape->nodes[right].value;
    return ad_tape_push(tape, AD_SUB, v, left, right, 0.0);
}

/** @brief Native call 395: record @p left * @p right. */
int ad_mul(AdTape* tape, int left, int right) {
    double lv = tape->nodes[left].value;
    double rv = tape->nodes[right].value;
    return ad_tape_push(tape, AD_MUL, lv * rv, left, right, 0.0);
}

/** @brief Native call 396: record @p left / @p right, saving the right
 *         operand's forward value for the quotient-rule backward pass. */
int ad_div(AdTape* tape, int left, int right) {
    double lv = tape->nodes[left].value;
    double rv = tape->nodes[right].value;
    return ad_tape_push(tape, AD_DIV, lv / rv, left, right, rv);
}

/** @brief Native call 397: record @p base ^ @p exponent, saving the
 *         exponent's forward value for the power-rule backward pass. */
int ad_pow(AdTape* tape, int base, int exponent) {
    double bv = tape->nodes[base].value;
    double ev = tape->nodes[exponent].value;
    double v = pow(bv, ev);
    return ad_tape_push(tape, AD_POW, v, base, exponent, ev);
}

/* ── Unary Operations ── */

/** @brief Native call 398: record sin(@p input). */
int ad_sin(AdTape* tape, int input) {
    double v = sin(tape->nodes[input].value);
    return ad_tape_push(tape, AD_SIN, v, input, -1, 0.0);
}

/** @brief Native call 399: record cos(@p input). */
int ad_cos(AdTape* tape, int input) {
    double v = cos(tape->nodes[input].value);
    return ad_tape_push(tape, AD_COS, v, input, -1, 0.0);
}

/** @brief Native call 400: record exp(@p input). */
int ad_exp(AdTape* tape, int input) {
    double v = exp(tape->nodes[input].value);
    return ad_tape_push(tape, AD_EXP, v, input, -1, 0.0);
}

/** @brief Native call 401: record log(@p input). */
int ad_log(AdTape* tape, int input) {
    double v = log(tape->nodes[input].value);
    return ad_tape_push(tape, AD_LOG, v, input, -1, 0.0);
}

/** @brief Native call 402: record sqrt(@p input). */
int ad_sqrt(AdTape* tape, int input) {
    double v = sqrt(tape->nodes[input].value);
    return ad_tape_push(tape, AD_SQRT, v, input, -1, 0.0);
}

/** @brief Native call 403: record -@p input. */
int ad_neg(AdTape* tape, int input) {
    double v = -tape->nodes[input].value;
    return ad_tape_push(tape, AD_NEG, v, input, -1, 0.0);
}

/** @brief Native call 404: record |@p input|. */
int ad_abs(AdTape* tape, int input) {
    double v = fabs(tape->nodes[input].value);
    return ad_tape_push(tape, AD_ABS, v, input, -1, 0.0);
}

/** @brief Native call 405: record relu(@p input) = max(0, input). */
int ad_relu(AdTape* tape, int input) {
    double iv = tape->nodes[input].value;
    double v = iv > 0.0 ? iv : 0.0;
    return ad_tape_push(tape, AD_RELU, v, input, -1, 0.0);
}

/** @brief Native call 406: record sigmoid(@p input). */
int ad_sigmoid(AdTape* tape, int input) {
    double v = 1.0 / (1.0 + exp(-tape->nodes[input].value));
    return ad_tape_push(tape, AD_SIGMOID, v, input, -1, 0.0);
}

/** @brief Native call 407: record tanh(@p input). */
int ad_tanh(AdTape* tape, int input) {
    double v = tanh(tape->nodes[input].value);
    return ad_tape_push(tape, AD_TANH, v, input, -1, 0.0);
}

/* ── Backward Pass ── */

/**
 * 408: ad-backward — reverse-mode gradient propagation.
 *
 * Seeds the output node with gradient 1.0, then walks the tape in
 * reverse topological order (guaranteed by construction since nodes
 * are appended in evaluation order), distributing gradients to parents
 * according to the local derivative of each operation.
 */
void ad_backward(AdTape* tape, int output) {
    if (output < 0 || output >= tape->len) return;

    /* Zero all gradients */
    for (int i = 0; i < tape->len; i++) {
        tape->nodes[i].gradient = 0.0;
    }

    /* Seed output */
    tape->nodes[output].gradient = 1.0;

    /* Walk tape in reverse */
    for (int i = output; i >= 0; i--) {
        AdNode* n = &tape->nodes[i];
        double g = n->gradient;
        if (g == 0.0) continue; /* optimization: skip zero-gradient nodes */

        int L = n->left;
        int R = n->right;

        switch (n->op) {
        case AD_ADD:
            /* d/dL (L+R) = 1, d/dR (L+R) = 1 */
            tape->nodes[L].gradient += g;
            tape->nodes[R].gradient += g;
            break;

        case AD_SUB:
            /* d/dL (L-R) = 1, d/dR (L-R) = -1 */
            tape->nodes[L].gradient += g;
            tape->nodes[R].gradient -= g;
            break;

        case AD_MUL:
            /* d/dL (L*R) = R, d/dR (L*R) = L */
            tape->nodes[L].gradient += g * tape->nodes[R].value;
            tape->nodes[R].gradient += g * tape->nodes[L].value;
            break;

        case AD_DIV:
            /* d/dL (L/R) = 1/R, d/dR (L/R) = -L/R^2 */
            {
                double rv = n->saved; /* saved = right.value at forward time */
                tape->nodes[L].gradient += g / rv;
                tape->nodes[R].gradient += eshkol_ad_divisor_contribution(g, tape->nodes[L].value, rv);
            }
            break;

        case AD_SIN:
            /* d/dL sin(L) = cos(L) */
            tape->nodes[L].gradient += g * cos(tape->nodes[L].value);
            break;

        case AD_COS:
            /* d/dL cos(L) = -sin(L) */
            tape->nodes[L].gradient += g * (-sin(tape->nodes[L].value));
            break;

        case AD_EXP:
            /* d/dL exp(L) = exp(L) = output.value */
            tape->nodes[L].gradient += g * n->value;
            break;

        case AD_LOG:
            /* d/dL log(L) = 1/L */
            tape->nodes[L].gradient += g / tape->nodes[L].value;
            break;

        case AD_SQRT:
            /* d/dL sqrt(L) = 1/(2*sqrt(L)) = 1/(2*output.value) */
            tape->nodes[L].gradient += g / (2.0 * n->value);
            break;

        case AD_POW:
            /* d/dL (L^e) = e * L^(e-1), saved = exponent */
            {
                double ev = n->saved;
                double lv = tape->nodes[L].value;
                tape->nodes[L].gradient += g * ev * pow(lv, ev - 1.0);
                /* d/dR (L^R) = L^R * ln(L) — for variable exponent */
                if (R >= 0) {
                    tape->nodes[R].gradient += g * n->value * log(lv);
                }
            }
            break;

        case AD_NEG:
            /* d/dL (-L) = -1 */
            tape->nodes[L].gradient -= g;
            break;

        case AD_ABS:
            /* d/dL |L| = sign(L) */
            {
                double lv = tape->nodes[L].value;
                double sign = (lv > 0.0) ? 1.0 : (lv < 0.0) ? -1.0 : 0.0;
                tape->nodes[L].gradient += g * sign;
            }
            break;

        case AD_RELU:
            /* d/dL relu(L) = (L > 0) ? 1 : 0 */
            if (tape->nodes[L].value > 0.0) {
                tape->nodes[L].gradient += g;
            }
            break;

        case AD_SIGMOID:
            /* d/dL sigma(L) = sigma(L) * (1 - sigma(L)) = out * (1 - out) */
            tape->nodes[L].gradient += g * n->value * (1.0 - n->value);
            break;

        case AD_TANH:
            /* d/dL tanh(L) = 1 - tanh(L)^2 = 1 - out^2 */
            tape->nodes[L].gradient += g * (1.0 - n->value * n->value);
            break;

        case AD_MATMUL_ELEMENT:
            tape->nodes[L].gradient = 1.0;
            break;
        case AD_MATMUL_BACKWARD:
            ad_matrix_backward(tape, i, &tape->products[L]);
            break;
        case AD_WEIGHTED_PARENTS:
            for (int edge = L; edge < R; ++edge) {
                AdWeightedParent term = tape->edges[edge];
                tape->nodes[term.parent].gradient += g * term.partial;
            }
            break;

        case AD_CONST:
        case AD_VAR:
            /* Leaf nodes — no parents to propagate to */
            break;
        }
    }
}

/** @brief Native call 409: read node @p node's accumulated backward
 *         gradient (call ad_backward() first). */
double ad_gradient(const AdTape* tape, int node) {
    if (node < 0 || node >= tape->len) return 0.0;
    return tape->nodes[node].gradient;
}

/** @brief Read node @p node's forward-pass value. */
double ad_value(const AdTape* tape, int node) {
    if (node < 0 || node >= tape->len) return 0.0;
    return tape->nodes[node].value;
}

/** @brief Number of nodes currently recorded on @p tape (native call 1843 /
 *         `ad-tape-length`).  Exposed for the runtime sret wrapper so the
 *         low-level tape surface is identical on the LLVM (JIT/AOT) path. */
int ad_tape_length(const AdTape* tape) {
    return tape ? tape->len : 0;
}

/*******************************************************************************
 * Self-Test
 ******************************************************************************/

#ifdef VM_AUTODIFF_TEST

#include <assert.h>

#define AD_EPS 1e-10

/** @brief Approximate equality check used by the self-test assertions
 *         below. */
static int ad_near(double a, double b) {
    return fabs(a - b) < AD_EPS;
}

/** @brief Standalone self-test (built when VM_AUTODIFF_TEST is defined):
 *         builds tape expressions and verifies both forward values and
 *         backward gradients (including composite chain-rule expressions)
 *         against known analytic derivatives. */
int main(void) {
    VmRegionStack rs;
    vm_region_stack_init(&rs);

    int pass = 0, fail = 0;

#define CHECK(name, cond) do { \
    if (cond) { pass++; printf("  PASS: %s\n", name); } \
    else { fail++; printf("  FAIL: %s (got unexpected value)\n", name); } \
} while(0)

    printf("=== vm_autodiff (reverse-mode) self-test ===\n\n");

    /* --- Test 1: f(x) = x^2 at x=3: gradient = 6 --- */
    {
        AdTape* t = ad_tape_new(&rs);
        int x = ad_var(t, 3.0);        /* node 0: x=3 */
        int y = ad_mul(t, x, x);       /* node 1: x*x = 9 */
        ad_backward(t, y);
        CHECK("x^2 at x=3: value = 9", ad_near(ad_value(t, y), 9.0));
        CHECK("x^2 at x=3: gradient = 6", ad_near(ad_gradient(t, x), 6.0));
    }

    /* --- Test 2: f(x,y) = x*y at (3,4): df/dx=4, df/dy=3 --- */
    {
        AdTape* t = ad_tape_new(&rs);
        int x = ad_var(t, 3.0);
        int y = ad_var(t, 4.0);
        int z = ad_mul(t, x, y);       /* z = x*y = 12 */
        ad_backward(t, z);
        CHECK("x*y at (3,4): value = 12", ad_near(ad_value(t, z), 12.0));
        CHECK("x*y: df/dx = 4", ad_near(ad_gradient(t, x), 4.0));
        CHECK("x*y: df/dy = 3", ad_near(ad_gradient(t, y), 3.0));
    }

    /* --- Test 3: f(x) = sin(x) at x=0: gradient = cos(0) = 1 --- */
    {
        AdTape* t = ad_tape_new(&rs);
        int x = ad_var(t, 0.0);
        int y = ad_sin(t, x);
        ad_backward(t, y);
        CHECK("sin(0): value = 0", ad_near(ad_value(t, y), 0.0));
        CHECK("sin(x) at x=0: gradient = 1", ad_near(ad_gradient(t, x), 1.0));
    }

    /* --- Test 4: f(x) = exp(x) at x=0: gradient = exp(0) = 1 --- */
    {
        AdTape* t = ad_tape_new(&rs);
        int x = ad_var(t, 0.0);
        int y = ad_exp(t, x);
        ad_backward(t, y);
        CHECK("exp(0): value = 1", ad_near(ad_value(t, y), 1.0));
        CHECK("exp(x) at x=0: gradient = 1", ad_near(ad_gradient(t, x), 1.0));
    }

    /* --- Test 5: relu gradients --- */
    {
        AdTape* t = ad_tape_new(&rs);
        int x1 = ad_var(t, 3.0);
        int y1 = ad_relu(t, x1);
        ad_backward(t, y1);
        CHECK("relu(3): value = 3", ad_near(ad_value(t, y1), 3.0));
        CHECK("relu(x) at x=3: gradient = 1", ad_near(ad_gradient(t, x1), 1.0));
    }
    {
        AdTape* t = ad_tape_new(&rs);
        int x2 = ad_var(t, -1.0);
        int y2 = ad_relu(t, x2);
        ad_backward(t, y2);
        CHECK("relu(-1): value = 0", ad_near(ad_value(t, y2), 0.0));
        CHECK("relu(x) at x=-1: gradient = 0", ad_near(ad_gradient(t, x2), 0.0));
    }

    /* --- Test 6: cos gradient: d/dx cos(x)|_{x=pi/2} = -sin(pi/2) = -1 --- */
    {
        AdTape* t = ad_tape_new(&rs);
        int x = ad_var(t, M_PI / 2.0);
        int y = ad_cos(t, x);
        ad_backward(t, y);
        CHECK("cos(pi/2) near 0", ad_near(ad_value(t, y), 0.0));
        CHECK("d/dx cos(x) at pi/2 = -1", ad_near(ad_gradient(t, x), -1.0));
    }

    /* --- Test 7: log gradient: d/dx log(x)|_{x=e} = 1/e --- */
    {
        AdTape* t = ad_tape_new(&rs);
        int x = ad_var(t, M_E);
        int y = ad_log(t, x);
        ad_backward(t, y);
        CHECK("log(e) = 1", ad_near(ad_value(t, y), 1.0));
        CHECK("d/dx log(x) at e = 1/e", ad_near(ad_gradient(t, x), 1.0 / M_E));
    }

    /* --- Test 8: sqrt gradient: d/dx sqrt(x)|_{x=4} = 1/(2*2) = 0.25 --- */
    {
        AdTape* t = ad_tape_new(&rs);
        int x = ad_var(t, 4.0);
        int y = ad_sqrt(t, x);
        ad_backward(t, y);
        CHECK("sqrt(4) = 2", ad_near(ad_value(t, y), 2.0));
        CHECK("d/dx sqrt(x) at 4 = 0.25", ad_near(ad_gradient(t, x), 0.25));
    }

    /* --- Test 9: division: f(x,y) = x/y at (6,3): df/dx=1/3, df/dy=-6/9=-2/3 --- */
    {
        AdTape* t = ad_tape_new(&rs);
        int x = ad_var(t, 6.0);
        int y = ad_var(t, 3.0);
        int z = ad_div(t, x, y);
        ad_backward(t, z);
        CHECK("6/3 = 2", ad_near(ad_value(t, z), 2.0));
        CHECK("d(x/y)/dx at (6,3) = 1/3", ad_near(ad_gradient(t, x), 1.0 / 3.0));
        CHECK("d(x/y)/dy at (6,3) = -2/3", ad_near(ad_gradient(t, y), -2.0 / 3.0));
    }

    /* --- Test 10: subtraction: f(x,y) = x-y at (5,2): df/dx=1, df/dy=-1 --- */
    {
        AdTape* t = ad_tape_new(&rs);
        int x = ad_var(t, 5.0);
        int y = ad_var(t, 2.0);
        int z = ad_sub(t, x, y);
        ad_backward(t, z);
        CHECK("5-2 = 3", ad_near(ad_value(t, z), 3.0));
        CHECK("d(x-y)/dx = 1", ad_near(ad_gradient(t, x), 1.0));
        CHECK("d(x-y)/dy = -1", ad_near(ad_gradient(t, y), -1.0));
    }

    /* --- Test 11: neg: d/dx (-x) = -1 --- */
    {
        AdTape* t = ad_tape_new(&rs);
        int x = ad_var(t, 7.0);
        int y = ad_neg(t, x);
        ad_backward(t, y);
        CHECK("neg(7) = -7", ad_near(ad_value(t, y), -7.0));
        CHECK("d/dx (-x) = -1", ad_near(ad_gradient(t, x), -1.0));
    }

    /* --- Test 12: abs: d/dx |x| at x=-4 = -1 --- */
    {
        AdTape* t = ad_tape_new(&rs);
        int x = ad_var(t, -4.0);
        int y = ad_abs(t, x);
        ad_backward(t, y);
        CHECK("abs(-4) = 4", ad_near(ad_value(t, y), 4.0));
        CHECK("d/dx |x| at -4 = -1", ad_near(ad_gradient(t, x), -1.0));
    }

    /* --- Test 13: sigmoid: d/dx sigma(x)|_{x=0} = 0.25 --- */
    {
        AdTape* t = ad_tape_new(&rs);
        int x = ad_var(t, 0.0);
        int y = ad_sigmoid(t, x);
        ad_backward(t, y);
        CHECK("sigmoid(0) = 0.5", ad_near(ad_value(t, y), 0.5));
        CHECK("d/dx sigmoid(x) at 0 = 0.25", ad_near(ad_gradient(t, x), 0.25));
    }

    /* --- Test 14: tanh: d/dx tanh(x)|_{x=0} = 1 --- */
    {
        AdTape* t = ad_tape_new(&rs);
        int x = ad_var(t, 0.0);
        int y = ad_tanh(t, x);
        ad_backward(t, y);
        CHECK("tanh(0) = 0", ad_near(ad_value(t, y), 0.0));
        CHECK("d/dx tanh(x) at 0 = 1", ad_near(ad_gradient(t, x), 1.0));
    }

    /* --- Test 15: pow: d/dx x^3 at x=2 = 12 --- */
    {
        AdTape* t = ad_tape_new(&rs);
        int x = ad_var(t, 2.0);
        int three = ad_const(t, 3.0);
        int y = ad_pow(t, x, three);
        ad_backward(t, y);
        CHECK("2^3 = 8", ad_near(ad_value(t, y), 8.0));
        CHECK("d/dx x^3 at x=2 = 12", ad_near(ad_gradient(t, x), 12.0));
    }

    /* --- Test 16: chain rule: f(x) = sin(x^2) at x=2 --- */
    {
        AdTape* t = ad_tape_new(&rs);
        int x = ad_var(t, 2.0);
        int x2 = ad_mul(t, x, x);     /* x^2 = 4 */
        int y = ad_sin(t, x2);         /* sin(4) */
        ad_backward(t, y);
        double expected = cos(4.0) * 4.0; /* 2x * cos(x^2) = 4*cos(4) */
        CHECK("sin(x^2) at x=2 value", ad_near(ad_value(t, y), sin(4.0)));
        CHECK("d/dx sin(x^2) at x=2 chain rule", ad_near(ad_gradient(t, x), expected));
    }

    /* --- Test 17: multi-use variable (fan-out): f(x) = x + x = 2x --- */
    {
        AdTape* t = ad_tape_new(&rs);
        int x = ad_var(t, 5.0);
        int y = ad_add(t, x, x);
        ad_backward(t, y);
        CHECK("x+x at x=5: value = 10", ad_near(ad_value(t, y), 10.0));
        CHECK("d/dx (x+x) = 2", ad_near(ad_gradient(t, x), 2.0));
    }

    /* --- Test 18: longer chain: f(x) = exp(sin(x)) at x=0 --- */
    {
        AdTape* t = ad_tape_new(&rs);
        int x = ad_var(t, 0.0);
        int s = ad_sin(t, x);
        int y = ad_exp(t, s);
        ad_backward(t, y);
        /* f(0) = exp(sin(0)) = exp(0) = 1
         * f'(0) = exp(sin(0)) * cos(0) = 1 * 1 = 1 */
        CHECK("exp(sin(0)) = 1", ad_near(ad_value(t, y), 1.0));
        CHECK("d/dx exp(sin(x)) at 0 = 1", ad_near(ad_gradient(t, x), 1.0));
    }

    /* --- Test 19: constants get zero gradient --- */
    {
        AdTape* t = ad_tape_new(&rs);
        int c = ad_const(t, 2.0);
        int x = ad_var(t, 3.0);
        int y = ad_mul(t, c, x);     /* 2*x */
        ad_backward(t, y);
        CHECK("2*x at x=3: value = 6", ad_near(ad_value(t, y), 6.0));
        CHECK("d/dx (2*x) = 2", ad_near(ad_gradient(t, x), 2.0));
        CHECK("d/dc (c*x) = 3 (but c is const)", ad_near(ad_gradient(t, c), 3.0));
        /* Note: constant still accumulates gradient locally; it's semantically
         * a constant because the user doesn't read its gradient. */
    }

    /* --- Test 20: MLP-style: f(x) = sigmoid(w*x + b), df/dw, df/db --- */
    {
        AdTape* t = ad_tape_new(&rs);
        int w = ad_var(t, 0.5);
        int x = ad_const(t, 2.0);
        int b = ad_var(t, -0.5);
        int wx = ad_mul(t, w, x);        /* 0.5*2 = 1.0 */
        int wxb = ad_add(t, wx, b);      /* 1.0 + (-0.5) = 0.5 */
        int y = ad_sigmoid(t, wxb);       /* sigmoid(0.5) */
        ad_backward(t, y);
        double sig_val = 1.0 / (1.0 + exp(-0.5));
        double sig_deriv = sig_val * (1.0 - sig_val);
        CHECK("MLP: sigmoid(w*x+b) value", ad_near(ad_value(t, y), sig_val));
        CHECK("MLP: df/dw = x * sig'", ad_near(ad_gradient(t, w), 2.0 * sig_deriv));
        CHECK("MLP: df/db = sig'", ad_near(ad_gradient(t, b), sig_deriv));
    }

    printf("\n%d passed, %d failed out of %d total\n", pass, fail, pass + fail);

    vm_region_stack_destroy(&rs);
    return fail > 0 ? 1 : 0;

#undef CHECK
}

#endif /* VM_AUTODIFF_TEST */

/* ═══════════════════════════════════════════════════════════════════════════
 * Arena-compatible AD tape — exported for LLVM codegen
 *
 * These functions use the global arena (arena_t) instead of VmRegionStack.
 * They create a VmRegionStack wrapper around the arena for compatibility
 * with the existing tape functions.
 * ═══════════════════════════════════════════════════════════════════════════ */

extern void* get_global_arena(void);
extern void* arena_allocate(void* arena, size_t size);

/* Shim: VmRegionStack-compatible allocator backed by global arena.
 * vm_alloc expects VmRegionStack* but we store arena_t* in disguise.
 * The ad_tape_grow function calls vm_alloc(tape->rs, size) —
 * we intercept by setting rs to a fake region stack that redirects
 * to arena_allocate. */

static VmRegionStack g_arena_shim_rs;
static int g_arena_shim_initialized = 0;

/* Arena scope API from lib/core/arena_memory.cpp — checkpoint/restore
 * on the main arena. Used by ad_tape_new_owned / ad_tape_release_owned
 * to give each tape a true sub-region in the main arena. */
extern void arena_push_scope(void* arena);
extern void arena_pop_scope(void* arena);

/*
 * Sub-region-backed tape (Noesis Bug I fix, 2026-04-20).
 *
 * The symptom: iterative fit loops (~75 k tape allocations across
 * Sigma's 5-var discover) exhausted the global arena; malloc
 * eventually returned NULL, downstream AD ops deref'd a NULL tape,
 * SIGSEGV.
 *
 * The right fix: each tape owns a scope on the main arena. A "scope"
 * is Eshkol's existing checkpoint primitive — {current_block, used}
 * captured at push, rolled back at pop. Every allocation the tape
 * makes (tape struct + nodes array + any vm_alloc growth via
 * g_arena_shim_rs) sits above the push mark; pop frees the lot.
 *
 * No separate malloc per tape. No arena_create / arena_destroy per
 * iteration. No fragmentation. O(1) push, O(blocks-added) pop.
 *
 * Invariant: tape releases must be LIFO. The Scheme fit loops that
 * hit this code path use the tape strictly within (ad-tape-new) …
 * (ad-tape-release tape) — nested LIFO. Cross-scope release would
 * free an interior scope's memory while outer scopes still reference
 * it; arena_pop_scope's current behaviour skips out-of-order pops
 * gracefully via its parent-chain walk, but callers must not rely
 * on that.
 *
 * After release, the tape pointer is invalid. Any subsequent ad-*
 * op on it is UB at the Scheme layer. The magic sentinel makes
 * double-release safe (no-op) for defensive callers.
 */
typedef struct {
    AdTape tape;         /* INLINED first — &owned->tape == owned */
    void* arena;         /* back-reference to the arena popped on release */
    uint64_t magic;      /* detects legacy tapes + double-release */
} AdTapeOwned;

#define AD_TAPE_OWNED_MAGIC 0x5045544f444151ULL  /* "ADOWNER" */

/**
 * @brief Legacy path — allocate a tape directly out of @p arena, kept for
 *        VM-internal / test use. The caller's arena is trusted for the
 *        tape's lifetime; the tape is NOT released by
 *        ad_tape_release_owned() (its magic check fails, making that call
 *        a no-op).
 */
AdTape* ad_tape_new_from_arena(void* arena) {
    if (!arena) return NULL;
    if (!g_arena_shim_initialized) {
        vm_region_stack_init(&g_arena_shim_rs);
        g_arena_shim_initialized = 1;
    }
    AdTape* tape = (AdTape*)arena_allocate(arena, sizeof(AdTape));
    if (!tape) return NULL;
    *tape = (AdTape){0};
    tape->cap = 1024;
    tape->len = 0;
    tape->rs = &g_arena_shim_rs;
    tape->nodes = (AdNode*)arena_allocate(arena, (size_t)tape->cap * sizeof(AdNode));
    if (!tape->nodes) return NULL;
    return tape;
}

/**
 * @brief Sub-region-backed tape factory (what Scheme `(ad-tape-new)`
 *        routes to): pushes a new scope on the global arena and allocates
 *        an AdTapeOwned wrapper (tape + arena back-reference + a magic
 *        sentinel) inside that scope, so ad_tape_release_owned() can later
 *        reclaim the whole scope in one pop.
 */
AdTape* ad_tape_new_owned(void) {
    extern void* get_global_arena(void);
    void* arena = get_global_arena();
    if (!arena) return NULL;

    if (!g_arena_shim_initialized) {
        vm_region_stack_init(&g_arena_shim_rs);
        g_arena_shim_initialized = 1;
    }

    arena_push_scope(arena);

    AdTapeOwned* owned = (AdTapeOwned*)arena_allocate(arena, sizeof(AdTapeOwned));
    if (!owned) { arena_pop_scope(arena); return NULL; }
    owned->tape = (AdTape){0};
    owned->tape.cap = 1024;
    owned->tape.len = 0;
    owned->tape.rs = &g_arena_shim_rs;
    owned->tape.nodes = (AdNode*)arena_allocate(arena,
        (size_t)owned->tape.cap * sizeof(AdNode));
    if (!owned->tape.nodes) { arena_pop_scope(arena); return NULL; }
    owned->arena = arena;
    owned->magic = AD_TAPE_OWNED_MAGIC;
    return &owned->tape;
}

/**
 * @brief Release a sub-region-backed tape by popping its arena scope. Safe
 *        to call on: owned tapes (ad_tape_new_owned()) — reclaims the
 *        entire scope; non-owned tapes (ad_tape_new_from_arena()) — magic
 *        check fails, no-op, legacy caller still owns the arena; NULL —
 *        no-op; and double-release — the magic sentinel is zeroed after
 *        the first pop, so a second call also no-ops.
 *
 * After release the tape pointer refers to freed arena memory; callers
 * must treat it as consumed. The Scheme layer's convention is
 * `(ad-tape-release tape)` at end of scope; use-after-release is UB.
 */
void ad_tape_release_owned(AdTape* tape) {
    if (!tape) return;
    /* The tape is the first field of AdTapeOwned, so the wrapper
     * starts at the same address. Guarded by the magic sentinel. */
    AdTapeOwned* owned = (AdTapeOwned*)(void*)tape;
    if (owned->magic != AD_TAPE_OWNED_MAGIC) {
        /* Legacy tape — caller owns the arena. Nothing to do. */
        return;
    }
    /* Read arena ptr before pop invalidates the wrapper's memory. */
    void* arena = owned->arena;
    owned->magic = 0;    /* invalidate on the same word we just read */
    /* Pop — frees EVERYTHING above the push mark, including owned itself.
     * Do not touch owned->* after this. */
    if (arena) arena_pop_scope(arena);
}

/** @brief Null-safe accumulated gradient of node @p node (0.0 if @p tape
 *         is null or @p node is out of range). */
double ad_get_gradient(AdTape* tape, int node) {
    if (!tape || node < 0 || node >= tape->len) return 0.0;
    return tape->nodes[node].gradient;
}

/** @brief Null-safe forward-pass value of node @p node (0.0 if @p tape is
 *         null or @p node is out of range). */
double ad_get_value(AdTape* tape, int node) {
    if (!tape || node < 0 || node >= tape->len) return 0.0;
    return tape->nodes[node].value;
}
