/*
 * Active Inference Implementation for Eshkol Consciousness Engine
 *
 * Implements: factor graphs, sum-product belief propagation (log-space),
 * variational free energy, expected free energy.
 * All allocations use arena_allocate_with_header (bignum pattern).
 *
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */

#include <eshkol/core/inference.h>
#include <eshkol/eshkol.h>
#include <eshkol/logger.h>
#include "arena_memory.h"
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <math.h>
#include <float.h>
#include <limits.h>

extern "C" void eshkol_runtime_fatal(eshkol_exception_type_t type, const char* fmt, ...);

/* ===== Arena Forward Declarations ===== */

extern "C" void* arena_allocate_with_header(arena_t* arena, size_t data_size,
                                             uint8_t subtype, uint8_t flags);
extern "C" void* arena_allocate_aligned(arena_t* arena, size_t size, size_t alignment);

/* ===== Tensor Layout (mirrors LLVM tensor struct) ===== */
/* Tensor struct: {dimensions*, num_dims, elements*, total_elements} = 32 bytes
 * Elements are double bit patterns stored as int64_t. */
typedef struct {
    uint64_t* dimensions;
    uint64_t  num_dimensions;
    int64_t*  elements;       /* double bit patterns stored as int64 */
    uint64_t  total_elements;
} tensor_layout_t;

/** Read the double at index @p idx from a tensor's raw int64 element storage. */
static inline double tensor_get(const tensor_layout_t* t, uint32_t idx) {
    union { int64_t i; double d; } u;
    u.i = t->elements[idx];
    return u.d;
}

/** Write @p val as a double into a tensor's raw int64 element storage at index @p idx. */
static inline void tensor_set(tensor_layout_t* t, uint32_t idx, double val) {
    union { int64_t i; double d; } u;
    u.d = val;
    t->elements[idx] = u.i;
}

/* Extract tensor_layout_t from a tagged value (HEAP_PTR to tensor).
 * Validates the heap subtype so we don't alias-cast a vector/string/etc.
 * into a tensor layout and read garbage. */
static tensor_layout_t* extract_tensor(const eshkol_tagged_value_t* tv) {
    if (!tv || tv->type != ESHKOL_VALUE_HEAP_PTR || !tv->data.ptr_val) return NULL;
    void* ptr = (void*)(uintptr_t)tv->data.ptr_val;
    eshkol_object_header_active_t* hdr = ESHKOL_GET_HEADER(ptr);
    if (hdr->subtype != HEAP_SUBTYPE_TENSOR) return NULL;
    return (tensor_layout_t*)ptr;
}

/* Read N doubles from a heterogeneous vector's tagged-value elements.
 * Layout (per arena_memory.cpp): [hdr | length:i64 | tagged_value[length] ].
 * Returns false if the value isn't a vector or element count doesn't match;
 * promotes INT64 elements to DOUBLE. Caller provides `out` of size `expected`. */
static bool extract_doubles_from_vector(const eshkol_tagged_value_t* tv,
                                         uint32_t expected, double* out) {
    if (!tv || tv->type != ESHKOL_VALUE_HEAP_PTR || !tv->data.ptr_val) return false;
    void* ptr = (void*)(uintptr_t)tv->data.ptr_val;
    eshkol_object_header_active_t* hdr = ESHKOL_GET_HEADER(ptr);
    if (hdr->subtype != HEAP_SUBTYPE_VECTOR) return false;

    int64_t length = *(int64_t*)ptr;
    if (length < 0 || (uint32_t)length != expected) return false;

    eshkol_tagged_value_t* elems = (eshkol_tagged_value_t*)((uint8_t*)ptr + 8);
    for (uint32_t i = 0; i < expected; i++) {
        uint8_t t = elems[i].type & 0x0F; /* strip exactness flags */
        if (t == ESHKOL_VALUE_DOUBLE) {
            out[i] = elems[i].data.double_val;
        } else if (t == ESHKOL_VALUE_INT64) {
            out[i] = (double)elems[i].data.int_val;
        } else {
            return false; /* unsupported element type */
        }
    }
    return true;
}

/* Read numeric elements from a tensor (#(…)), a Scheme vector ((vector …)) OR a
 * proper list ('(…)) as doubles into out[0..max-1]; returns the count read
 * (0 if none of those / empty).
 * Lets the FG builtins accept runtime-constructed vectors, not only tensor
 * literals (bug-QQ-2). INT64 elements promote to double.
 *
 * The list spelling is not cosmetic: the VM's native dispatch has always read
 * `(2 2)` for both the factor-graph dims and the fg-add-factor! variable
 * indices, and `tests/vm/vm_kb_tensor_test.esk` uses it, so a native path that
 * rejected it answered `()` where the VM answered the marginal (SW-07). */
static uint32_t fg_read_numeric(const eshkol_tagged_value_t* tv, double* out, uint32_t max) {
    if (!tv || tv->type != ESHKOL_VALUE_HEAP_PTR || !tv->data.ptr_val) return 0;
    void* ptr = (void*)(uintptr_t)tv->data.ptr_val;
    eshkol_object_header_active_t* hdr = ESHKOL_GET_HEADER(ptr);
    if (hdr->subtype == HEAP_SUBTYPE_TENSOR) {
        tensor_layout_t* t = (tensor_layout_t*)ptr;
        uint32_t n = (t->total_elements < (uint64_t)max) ? (uint32_t)t->total_elements : max;
        for (uint32_t i = 0; i < n; i++) out[i] = tensor_get(t, i);
        return n;
    }
    if (hdr->subtype == HEAP_SUBTYPE_VECTOR) {
        int64_t length = *(int64_t*)ptr;
        if (length <= 0) return 0;
        uint32_t n = ((uint64_t)length < (uint64_t)max) ? (uint32_t)length : max;
        eshkol_tagged_value_t* elems = (eshkol_tagged_value_t*)((uint8_t*)ptr + 8);
        for (uint32_t i = 0; i < n; i++) {
            uint8_t et = elems[i].type & 0x0F;
            out[i] = (et == ESHKOL_VALUE_DOUBLE) ? elems[i].data.double_val
                   : (et == ESHKOL_VALUE_INT64) ? (double)elems[i].data.int_val : 0.0;
        }
        return n;
    }
    if (hdr->subtype == HEAP_SUBTYPE_CONS) {
        uint32_t n = 0;
        eshkol_tagged_value_t cur = *tv;
        while (n < max && ESHKOL_IS_CONS_COMPAT(cur)) {
            const arena_tagged_cons_cell_t* cell =
                (const arena_tagged_cons_cell_t*)(uintptr_t)cur.data.ptr_val;
            if (!cell) break;
            uint8_t et = cell->car.type & 0x0F;
            if (et != ESHKOL_VALUE_DOUBLE && et != ESHKOL_VALUE_INT64) return 0;
            out[n++] = (et == ESHKOL_VALUE_DOUBLE) ? cell->car.data.double_val
                                                   : (double)cell->car.data.int_val;
            cur = cell->cdr;
        }
        return n;
    }
    return 0;
}

/* A count or state count admitted by make-factor-graph: a finite integer in
 * [1, INT_MAX], the range both engines represent. */
static bool fg_positive_integer(double value) {
    return isfinite(value) && value == floor(value) && value >= 1.0 && value <= (double)INT_MAX;
}

/* ===== Log-Space Arithmetic ===== */

static const double LOG_ZERO = -1e30;  /* Approximate -infinity for log-space */

/* log-sum-exp: log(exp(a) + exp(b)) = max(a,b) + log(1 + exp(-|a-b|)) */
static double logsumexp2(double a, double b) {
    if (a <= LOG_ZERO + 1.0) return b;
    if (b <= LOG_ZERO + 1.0) return a;
    double m = (a > b) ? a : b;
    return m + log(1.0 + exp(-(fabs(a - b))));
}

/* log-sum-exp over an array */
static double logsumexp(const double* arr, uint32_t n) {
    if (n == 0) return LOG_ZERO;
    double m = arr[0];
    for (uint32_t i = 1; i < n; i++) {
        if (arr[i] > m) m = arr[i];
    }
    if (m == LOG_ZERO) return LOG_ZERO;
    double s = 0.0;
    for (uint32_t i = 0; i < n; i++) {
        s += exp(arr[i] - m);
    }
    return m + log(s);
}

/* Normalize log-probability vector in-place (so exp sums to 1) */
static void log_normalize(double* arr, uint32_t n) {
    double z = logsumexp(arr, n);
    if (z != LOG_ZERO) {
        for (uint32_t i = 0; i < n; i++) {
            arr[i] -= z;
        }
    }
}

/* ===== Arena Allocation Helpers ===== */

/** Allocate a zero-initialized eshkol_factor_t with room for @p num_vars trailing
 *  variable indices (FACTOR_VAR_INDICES layout); sets num_vars on success. */
static eshkol_factor_t* alloc_factor(arena_t* arena, uint32_t num_vars) {
    size_t data_size = sizeof(eshkol_factor_t) + num_vars * sizeof(uint32_t);
    /* Factor doesn't get its own heap subtype — it's part of the factor graph */
    eshkol_factor_t* f = (eshkol_factor_t*)arena_allocate_aligned(arena, data_size, 8);
    if (f) {
        memset(f, 0, data_size);
        f->num_vars = num_vars;
    }
    return f;
}

/** Allocate an 8-byte-aligned array of @p n doubles from the arena (uninitialized). */
static double* alloc_doubles(arena_t* arena, uint32_t n) {
    return (double*)arena_allocate_aligned(arena, n * sizeof(double), 8);
}

/** Allocate an 8-byte-aligned array of @p n uint32_t values from the arena (uninitialized). */
static uint32_t* alloc_uint32s(arena_t* arena, uint32_t n) {
    return (uint32_t*)arena_allocate_aligned(arena, n * sizeof(uint32_t), 8);
}

/* ===== Factor Graph Construction ===== */

/**
 * @brief Allocate and initialize a factor graph with @p num_vars discrete variables.
 *
 * Copies @p var_dims into the graph, allocates a per-variable belief vector
 * initialized to a uniform log-distribution (log(1/dim)), and allocates the
 * (initially empty) factor pointer array. Message arrays are left NULL and
 * allocated lazily by eshkol_fg_infer() on first use.
 *
 * @param arena Arena for all graph, belief, and dimension allocations.
 * @param num_vars Number of random variables in the graph.
 * @param var_dims var_dims[i] = number of discrete states for variable i.
 * @return New factor graph, or NULL on invalid arguments or allocation failure.
 */
eshkol_factor_graph_t* eshkol_make_factor_graph(arena_t* arena,
    uint32_t num_vars, const uint32_t* var_dims) {
    if (!arena || num_vars == 0 || !var_dims) return NULL;

    eshkol_factor_graph_t* fg = (eshkol_factor_graph_t*)arena_allocate_with_header(
        arena, sizeof(eshkol_factor_graph_t), HEAP_SUBTYPE_FACTOR_GRAPH, 0);
    if (!fg) return NULL;

    fg->num_vars = num_vars;
    fg->num_factors = 0;
    fg->max_factors = 16;
    fg->_pad = 0;
    fg->total_messages = 0;

    /* Allocate variable dimensions array */
    fg->var_dims = alloc_uint32s(arena, num_vars);
    if (!fg->var_dims) return NULL;
    memcpy(fg->var_dims, var_dims, num_vars * sizeof(uint32_t));

    /* Allocate beliefs array (one log-prob vector per variable) */
    fg->beliefs = (double**)arena_allocate_aligned(arena, num_vars * sizeof(double*), 8);
    if (!fg->beliefs) return NULL;

    for (uint32_t i = 0; i < num_vars; i++) {
        fg->beliefs[i] = alloc_doubles(arena, var_dims[i]);
        if (!fg->beliefs[i]) return NULL;
        /* Initialize to uniform: log(1/dim) */
        uint32_t safe_dim = var_dims[i] > 0 ? var_dims[i] : 1;
        double log_uniform = -log((double)safe_dim);
        for (uint32_t j = 0; j < var_dims[i]; j++) {
            fg->beliefs[i][j] = log_uniform;
        }
    }

    /* Allocate factor pointer array */
    fg->factors = (eshkol_factor_t**)arena_allocate_aligned(
        arena, fg->max_factors * sizeof(eshkol_factor_t*), 8);
    if (!fg->factors) return NULL;

    /* Message arrays will be allocated lazily when inference runs */
    fg->msg_fv = NULL;
    fg->msg_vf = NULL;
    fg->observed = NULL;

    return fg;
}

/**
 * @brief Build a standalone factor connecting @p num_vars variables via a CPT.
 *
 * Computes the CPT size as the product of @p dims, copies the CPT data,
 * dimensions, and connected variable indices into arena-allocated storage
 * following the eshkol_factor_t layout (FACTOR_VAR_INDICES trailer).
 *
 * @param arena Arena for the factor and its CPT/dims/indices allocations.
 * @param var_indices Indices (into the factor graph's variables) this factor connects.
 * @param num_vars Number of connected variables (length of @p var_indices/@p dims).
 * @param cpt_data Flat log-probability table of size prod(dims).
 * @param dims Per-connected-variable state-space size, parallel to @p var_indices.
 * @return New factor, or NULL on invalid arguments or allocation failure.
 */
eshkol_factor_t* eshkol_make_factor(arena_t* arena,
    const uint32_t* var_indices, uint32_t num_vars,
    const double* cpt_data, const uint32_t* dims) {
    if (!arena || !var_indices || !cpt_data || !dims || num_vars == 0) return NULL;

    eshkol_factor_t* f = alloc_factor(arena, num_vars);
    if (!f) return NULL;

    /* Compute CPT size = product of all dimensions */
    uint32_t cpt_size = 1;
    for (uint32_t i = 0; i < num_vars; i++) {
        cpt_size *= dims[i];
    }
    f->cpt_size = cpt_size;

    /* Allocate and copy CPT data */
    f->cpt = alloc_doubles(arena, cpt_size);
    if (!f->cpt) return NULL;
    memcpy(f->cpt, cpt_data, cpt_size * sizeof(double));

    /* Allocate and copy dimensions */
    f->dims = alloc_uint32s(arena, num_vars);
    if (!f->dims) return NULL;
    memcpy(f->dims, dims, num_vars * sizeof(uint32_t));

    /* Copy variable indices */
    uint32_t* indices = FACTOR_VAR_INDICES(f);
    memcpy(indices, var_indices, num_vars * sizeof(uint32_t));

    return f;
}

/**
 * @brief Append @p factor to @p fg's factor list, growing the array (doubling) if full.
 * @param arena Arena used to reallocate the factor pointer array when it grows.
 * @param fg Factor graph to mutate.
 * @param factor Factor to append; ignored (no-op) if any argument is NULL.
 */
void eshkol_fg_add_factor(arena_t* arena, eshkol_factor_graph_t* fg,
    eshkol_factor_t* factor) {
    if (!arena || !fg || !factor) return;

    /* Grow factor array if needed */
    if (fg->num_factors >= fg->max_factors) {
        uint32_t new_max = fg->max_factors * 2;
        eshkol_factor_t** new_factors = (eshkol_factor_t**)arena_allocate_aligned(
            arena, new_max * sizeof(eshkol_factor_t*), 8);
        if (!new_factors) return;
        memcpy(new_factors, fg->factors, fg->num_factors * sizeof(eshkol_factor_t*));
        fg->factors = new_factors;
        fg->max_factors = new_max;
    }

    fg->factors[fg->num_factors++] = factor;
    fg->total_messages += factor->num_vars;
}

/* ===== Belief Propagation (Sum-Product in Log-Space) ===== */

/*
 * Allocate message storage for belief propagation.
 * Messages are organized as msg[factor_idx * max_vars + var_within_factor][state].
 */
static bool allocate_messages(arena_t* arena, eshkol_factor_graph_t* fg) {
    if (fg->msg_fv && fg->msg_vf) return true; /* already allocated */

    /* Count total messages (one per factor-variable edge, in each direction) */
    uint32_t total_msgs = 0;
    for (uint32_t fi = 0; fi < fg->num_factors; fi++) {
        total_msgs += fg->factors[fi]->num_vars;
    }

    /* Allocate message pointer arrays */
    fg->msg_fv = (double**)arena_allocate_aligned(arena, total_msgs * sizeof(double*), 8);
    fg->msg_vf = (double**)arena_allocate_aligned(arena, total_msgs * sizeof(double*), 8);
    if (!fg->msg_fv || !fg->msg_vf) return false;

    /* Allocate individual message vectors */
    uint32_t msg_idx = 0;
    for (uint32_t fi = 0; fi < fg->num_factors; fi++) {
        const eshkol_factor_t* f = fg->factors[fi];
        const uint32_t* var_indices = FACTOR_VAR_INDICES(f);

        for (uint32_t vi = 0; vi < f->num_vars; vi++) {
            uint32_t var_id = var_indices[vi];
            uint32_t dim = fg->var_dims[var_id];

            fg->msg_fv[msg_idx] = alloc_doubles(arena, dim);
            fg->msg_vf[msg_idx] = alloc_doubles(arena, dim);
            if (!fg->msg_fv[msg_idx] || !fg->msg_vf[msg_idx]) return false;

            /* Initialize to uniform (log(1/dim)) */
            if (dim <= 0) dim = 1;
            double log_uni = -log((double)dim);
            for (uint32_t s = 0; s < dim; s++) {
                fg->msg_fv[msg_idx][s] = log_uni;
                fg->msg_vf[msg_idx][s] = log_uni;
            }
            msg_idx++;
        }
    }

    return true;
}

/* CSR factor-variable adjacency built transiently per inference pass so
 * variable-to-factor and belief updates run in O(E) instead of O(F^3)
 * while keeping eshkol_factor_graph_t ABI layout unchanged. */
typedef struct fg_csr {
    uint32_t* factor_msg_offset; /* [num_factors + 1] */
    uint32_t* var_inc_offset;    /* [num_vars + 1] */
    uint32_t* var_inc_factor;    /* [total_messages] */
    uint32_t* var_inc_msg;       /* [total_messages] */
    uint32_t* state_buf;         /* [max_factor_arity] */
} fg_csr_t;

static bool build_fg_csr(arena_t* arena, const eshkol_factor_graph_t* fg, fg_csr_t* csr) {
    memset(csr, 0, sizeof(*csr));
    uint32_t nf = fg->num_factors;
    uint32_t nv = fg->num_vars;

    csr->factor_msg_offset = (uint32_t*)arena_allocate_aligned(
        arena, (size_t)(nf + 1) * sizeof(uint32_t), 8);
    csr->var_inc_offset = (uint32_t*)arena_allocate_aligned(
        arena, (size_t)(nv + 1) * sizeof(uint32_t), 8);
    if (!csr->factor_msg_offset || !csr->var_inc_offset) return false;

    memset(csr->var_inc_offset, 0, (size_t)(nv + 1) * sizeof(uint32_t));
    uint32_t total = 0;
    uint32_t max_arity = 1;
    for (uint32_t fi = 0; fi < nf; fi++) {
        csr->factor_msg_offset[fi] = total;
        const eshkol_factor_t* f = fg->factors[fi];
        if (f->num_vars > max_arity) max_arity = f->num_vars;
        const uint32_t* var_indices = FACTOR_VAR_INDICES(f);
        for (uint32_t vi = 0; vi < f->num_vars; vi++) {
            uint32_t v = var_indices[vi];
            if (v < nv) csr->var_inc_offset[v + 1]++;
        }
        total += f->num_vars;
    }
    csr->factor_msg_offset[nf] = total;

    for (uint32_t v = 0; v < nv; v++) {
        csr->var_inc_offset[v + 1] += csr->var_inc_offset[v];
    }

    uint32_t edges = csr->var_inc_offset[nv];
    csr->var_inc_factor = (uint32_t*)arena_allocate_aligned(
        arena, (size_t)(edges > 0 ? edges : 1) * sizeof(uint32_t), 8);
    csr->var_inc_msg = (uint32_t*)arena_allocate_aligned(
        arena, (size_t)(edges > 0 ? edges : 1) * sizeof(uint32_t), 8);
    csr->state_buf = (uint32_t*)arena_allocate_aligned(
        arena, (size_t)max_arity * sizeof(uint32_t), 8);
    uint32_t* cursor = (uint32_t*)arena_allocate_aligned(
        arena, (size_t)(nv > 0 ? nv : 1) * sizeof(uint32_t), 8);
    if (!csr->var_inc_factor || !csr->var_inc_msg || !csr->state_buf || !cursor) return false;

    memcpy(cursor, csr->var_inc_offset, (size_t)nv * sizeof(uint32_t));
    for (uint32_t fi = 0; fi < nf; fi++) {
        const eshkol_factor_t* f = fg->factors[fi];
        const uint32_t* var_indices = FACTOR_VAR_INDICES(f);
        uint32_t base_msg = csr->factor_msg_offset[fi];
        for (uint32_t vi = 0; vi < f->num_vars; vi++) {
            uint32_t v = var_indices[vi];
            if (v < nv) {
                uint32_t pos = cursor[v]++;
                csr->var_inc_factor[pos] = fi;
                csr->var_inc_msg[pos] = base_msg + vi;
            }
        }
    }
    return true;
}

/*
 * Compute factor-to-variable message using sum-product algorithm.
 *
 * msg_{f->v}(x_v) = sum_{x_\v} [f(x) * prod_{u in ne(f)\v} msg_{u->f}(x_u)]
 *
 * In log-space: log-sum-exp over configurations of other variables.
 */
static void compute_factor_to_var_message(
    const eshkol_factor_graph_t* fg, const fg_csr_t* csr,
    uint32_t fi, uint32_t target_vi, double* out_msg) {
    const eshkol_factor_t* f = fg->factors[fi];
    const uint32_t* var_indices = FACTOR_VAR_INDICES(f);
    uint32_t target_var = var_indices[target_vi];
    uint32_t target_dim = fg->var_dims[target_var];
    uint32_t base_msg = csr->factor_msg_offset[fi];

    /* Initialize output message */
    for (uint32_t s = 0; s < target_dim; s++) {
        out_msg[s] = LOG_ZERO;
    }

    uint32_t* state = csr->state_buf;
    memset(state, 0, f->num_vars * sizeof(uint32_t));

    uint32_t total_configs = f->cpt_size;
    for (uint32_t config = 0; config < total_configs; config++) {
        /* Decode config into per-variable states */
        uint32_t remaining = config;
        for (int32_t k = (int32_t)f->num_vars - 1; k >= 0; k--) {
            state[k] = remaining % f->dims[k];
            remaining /= f->dims[k];
        }

        /* Compute log-potential for this configuration */
        double log_val = f->cpt[config];

        /* Add log-messages from all other variables to this factor in O(1) */
        for (uint32_t vi = 0; vi < f->num_vars; vi++) {
            if (vi == target_vi) continue;
            uint32_t msg_idx = base_msg + vi;
            log_val += fg->msg_vf[msg_idx][state[vi]];
        }

        /* Accumulate into target state's message (log-sum-exp) */
        uint32_t target_state = state[target_vi];
        out_msg[target_state] = logsumexp2(out_msg[target_state], log_val);
    }

    /* Normalize the message */
    log_normalize(out_msg, target_dim);
}

/*
 * Compute variable-to-factor message in O(deg(v)) using CSR adjacency.
 * msg_{v->f}(x_v) = prod_{g in ne(v)\f} msg_{g->v}(x_v)
 */
static void compute_var_to_factor_message(
    const eshkol_factor_graph_t* fg, const fg_csr_t* csr,
    uint32_t target_fi, uint32_t target_vi, double* out_msg) {
    const eshkol_factor_t* target_f = fg->factors[target_fi];
    const uint32_t* target_var_indices = FACTOR_VAR_INDICES(target_f);
    uint32_t var_id = target_var_indices[target_vi];
    uint32_t dim = fg->var_dims[var_id];

    /* Initialize to zero (neutral element for log-product = sum) */
    for (uint32_t s = 0; s < dim; s++) {
        out_msg[s] = 0.0;
    }

    /* Sum log-messages only over factors actually incident to var_id */
    uint32_t start = csr->var_inc_offset[var_id];
    uint32_t end = csr->var_inc_offset[var_id + 1];
    for (uint32_t e = start; e < end; e++) {
        if (csr->var_inc_factor[e] == target_fi) continue;
        uint32_t msg_idx = csr->var_inc_msg[e];
        const double* in_msg = fg->msg_fv[msg_idx];
        for (uint32_t s = 0; s < dim; s++) {
            out_msg[s] += in_msg[s];
        }
    }

    log_normalize(out_msg, dim);
}

/**
 * @brief Run loopy belief propagation (sum-product, log-space) to convergence.
 *
 * Builds O(E) CSR factor-variable adjacency once per call, lazily allocates
 * message storage, then iterates v->f updates, f->v updates, and belief updates.
 */
bool eshkol_fg_infer(arena_t* arena, eshkol_factor_graph_t* fg,
    uint32_t max_iterations, double tolerance) {
    if (!arena || !fg || fg->num_factors == 0) return false;

    /* Allocate message storage if needed */
    if (!allocate_messages(arena, fg)) return false;

    fg_csr_t csr;
    if (!build_fg_csr(arena, fg, &csr)) return false;

    bool converged = false;

    /* One scratch message sized by the widest domain in the graph. */
    uint32_t max_dim = 1;
    for (uint32_t v = 0; v < fg->num_vars; v++)
        if (fg->var_dims[v] > max_dim) max_dim = fg->var_dims[v];
    double* new_msg = alloc_doubles(arena, max_dim);
    if (!new_msg) return false;

    for (uint32_t iter = 0; iter < max_iterations; iter++) {
        double max_delta = 0.0;

        /* Update all variable-to-factor messages in O(E) */
        for (uint32_t fi = 0; fi < fg->num_factors; fi++) {
            const eshkol_factor_t* f = fg->factors[fi];
            uint32_t base_msg = csr.factor_msg_offset[fi];
            const uint32_t* var_indices = FACTOR_VAR_INDICES(f);
            for (uint32_t vi = 0; vi < f->num_vars; vi++) {
                uint32_t msg_idx = base_msg + vi;
                uint32_t var_id = var_indices[vi];
                uint32_t dim = fg->var_dims[var_id];

                double* old_msg = fg->msg_vf[msg_idx];
                compute_var_to_factor_message(fg, &csr, fi, vi, new_msg);

                for (uint32_t s = 0; s < dim; s++) {
                    double delta = fabs(new_msg[s] - old_msg[s]);
                    if (delta > max_delta) max_delta = delta;
                    old_msg[s] = new_msg[s];
                }
            }
        }

        /* Update all factor-to-variable messages in O(sum |cpt_a|) */
        for (uint32_t fi = 0; fi < fg->num_factors; fi++) {
            const eshkol_factor_t* f = fg->factors[fi];
            uint32_t base_msg = csr.factor_msg_offset[fi];
            const uint32_t* var_indices = FACTOR_VAR_INDICES(f);
            for (uint32_t vi = 0; vi < f->num_vars; vi++) {
                uint32_t msg_idx = base_msg + vi;
                uint32_t var_id = var_indices[vi];
                uint32_t dim = fg->var_dims[var_id];

                double* old_msg = fg->msg_fv[msg_idx];
                compute_factor_to_var_message(fg, &csr, fi, vi, new_msg);

                for (uint32_t s = 0; s < dim; s++) {
                    double delta = fabs(new_msg[s] - old_msg[s]);
                    if (delta > max_delta) max_delta = delta;
                    old_msg[s] = new_msg[s];
                }
            }
        }

        /* Update beliefs in O(E): b(x_v) = prod_{f in ne(v)} msg_{f->v}(x_v).
         * Skip observed variables — their beliefs are clamped by fg-observe!. */
        for (uint32_t v = 0; v < fg->num_vars; v++) {
            if (fg->observed && fg->observed[v]) continue;  /* Clamped — skip */
            uint32_t dim = fg->var_dims[v];
            for (uint32_t s = 0; s < dim; s++) {
                fg->beliefs[v][s] = 0.0; /* log-product = sum */
            }

            uint32_t start = csr.var_inc_offset[v];
            uint32_t end = csr.var_inc_offset[v + 1];
            for (uint32_t e = start; e < end; e++) {
                uint32_t msg_idx = csr.var_inc_msg[e];
                const double* in_msg = fg->msg_fv[msg_idx];
                for (uint32_t s = 0; s < dim; s++) {
                    fg->beliefs[v][s] += in_msg[s];
                }
            }

            log_normalize(fg->beliefs[v], dim);
        }

        if (max_delta < tolerance) {
            converged = true;
            break;
        }
    }

    return converged;
}

/* ===== Free Energy ===== */

/**
 * @brief Compute the variational free energy F = E_q[ln q(s)] - E_q[ln p(o,s)] of @p fg.
 *
 * Uses the mean-field approximation: entropy is the sum of per-variable
 * marginal entropies, and the expected log-joint is the sum over factors of
 * E_q[ln f(x)] evaluated by enumerating each factor's configuration space.
 * If @p observations is given (pairs of var_index, observed_state), each
 * observed variable's clamped log-belief is folded into the expected
 * log-joint as an observation term.
 *
 * @param fg Factor graph whose current beliefs are evaluated.
 * @param observations Optional flat array of (var_index, observed_state) pairs.
 * @param num_obs Number of observation pairs in @p observations.
 * @return Free energy (lower is a better fit); 0.0 if @p fg is NULL.
 */
double eshkol_free_energy(const eshkol_factor_graph_t* fg,
    const double* observations, uint32_t num_obs) {
    if (!fg) return 0.0;

    /*
     * Variational Free Energy: F = E_q[ln q(s)] - E_q[ln p(o,s)]
     *
     * Term 1: Negative entropy of approximate posterior
     *   H_q = -sum_s q(s) * ln q(s)  (per variable, assuming mean-field)
     *
     * Term 2: Expected log-joint under q
     *   E_q[ln p(o,s)] ≈ sum over factors: E_q[ln f(x)]
     */

    double entropy = 0.0;
    double expected_log_joint = 0.0;

    /* Entropy of beliefs (mean-field approximation: sum of marginal entropies) */
    for (uint32_t v = 0; v < fg->num_vars; v++) {
        uint32_t dim = fg->var_dims[v];
        for (uint32_t s = 0; s < dim; s++) {
            double q = exp(fg->beliefs[v][s]);
            if (q > 1e-30) {
                entropy -= q * fg->beliefs[v][s]; /* -q*log(q) */
            }
        }
    }

    /* Expected log-joint: sum over factors of E_q[log f(x)] */
    for (uint32_t fi = 0; fi < fg->num_factors; fi++) {
        const eshkol_factor_t* f = fg->factors[fi];
        const uint32_t* var_indices = FACTOR_VAR_INDICES(f);

        /* For each configuration, compute q(config) * log f(config) */
        uint32_t total_configs = f->cpt_size;
        for (uint32_t config = 0; config < total_configs; config++) {
            /* Decode config */
            uint32_t remaining = config;
            double log_q_config = 0.0;

            for (int32_t k = (int32_t)f->num_vars - 1; k >= 0; k--) {
                uint32_t state = remaining % f->dims[k];
                remaining /= f->dims[k];
                uint32_t var_id = var_indices[k];
                log_q_config += fg->beliefs[var_id][state];
            }

            double q_config = exp(log_q_config);
            if (q_config > 1e-30) {
                expected_log_joint += q_config * f->cpt[config];
            }
        }
    }

    /* Apply observation clamping if provided */
    /* observations is pairs: [var_index, observed_state, var_index, observed_state, ...] */
    if (observations && num_obs > 0) {
        /* Observation term: add log p(o|s) where observed variables are clamped */
        for (uint32_t i = 0; i + 1 < num_obs * 2; i += 2) {
            uint32_t var_idx = (uint32_t)observations[i];
            uint32_t obs_state = (uint32_t)observations[i + 1];
            if (var_idx < fg->num_vars && obs_state < fg->var_dims[var_idx]) {
                /* Surprise from observation: -ln q(o) */
                expected_log_joint += fg->beliefs[var_idx][obs_state];
            }
        }
    }

    /* F = -H(q) - E_q[ln p(o,s)] = E_q[ln q] - E_q[ln p(o,s)] */
    double free_energy = -entropy - expected_log_joint;

    return free_energy;
}

/**
 * @brief Compute the exact Bethe free energy of @p fg:
 *   F_Bethe = sum_a (E_{b_a}[-ln f_a(x_a)] - H(b_a)) + sum_v (d_v - 1) H(b_v)
 *
 * Factor joint beliefs b_a(x_a) proportional to f_a(x_a) * prod_{k in a} m_{v_k->a}(x_{v_k})
 * are formed directly in log-space from BP messages (or marginals when messages
 * have not yet been initialized). On tree-structured factor graphs after BP
 * convergence, F_Bethe equals -ln Z to floating-point precision.
 */
double eshkol_free_energy_bethe(const eshkol_factor_graph_t* fg,
    const double* observations, uint32_t num_obs) {
    if (!fg) return 0.0;

    uint32_t nv = fg->num_vars;
    uint32_t nf = fg->num_factors;

    uint32_t deg_stack[64];
    uint32_t* deg = (nv <= 64) ? deg_stack : (uint32_t*)calloc(nv, sizeof(uint32_t));
    if (!deg) return 0.0;
    if (nv <= 64) memset(deg, 0, (size_t)nv * sizeof(uint32_t));

    double f_bethe = 0.0;
    uint32_t msg_offset = 0;

    for (uint32_t fi = 0; fi < nf; fi++) {
        const eshkol_factor_t* f = fg->factors[fi];
        const uint32_t* var_indices = FACTOR_VAR_INDICES(f);
        for (uint32_t vi = 0; vi < f->num_vars; vi++) {
            uint32_t v = var_indices[vi];
            if (v < nv) deg[v]++;
        }

        uint32_t total_configs = f->cpt_size;
        double log_b_stack[256];
        double* log_b = (total_configs <= 256)
            ? log_b_stack
            : (double*)malloc((size_t)total_configs * sizeof(double));
        if (!log_b) {
            msg_offset += f->num_vars;
            continue;
        }

        bool have_msgs = (fg->msg_vf != NULL && (msg_offset + f->num_vars) <= fg->total_messages);
        double max_lb = LOG_ZERO;
        for (uint32_t config = 0; config < total_configs; config++) {
            uint32_t remaining = config;
            double lv = f->cpt[config];
            for (int32_t k = (int32_t)f->num_vars - 1; k >= 0; k--) {
                uint32_t state = remaining % f->dims[k];
                remaining /= f->dims[k];
                uint32_t var_id = var_indices[k];
                if (have_msgs) {
                    lv += fg->msg_vf[msg_offset + (uint32_t)k][state];
                } else {
                    lv += fg->beliefs[var_id][state];
                }
            }
            log_b[config] = lv;
            if (lv > max_lb) max_lb = lv;
        }

        double sum_exp = 0.0;
        for (uint32_t config = 0; config < total_configs; config++) {
            if (log_b[config] > LOG_ZERO * 0.5) {
                sum_exp += exp(log_b[config] - max_lb);
            }
        }
        double log_z_a = (sum_exp > 0.0) ? (max_lb + log(sum_exp)) : 0.0;

        for (uint32_t config = 0; config < total_configs; config++) {
            double lb = log_b[config] - log_z_a;
            double b = exp(lb);
            if (b > 1e-30) {
                /* E_{b_a}[ln b_a - ln f_a] = U_a - H_a */
                f_bethe += b * (lb - f->cpt[config]);
            }
        }

        if (log_b != log_b_stack) free(log_b);
        msg_offset += f->num_vars;
    }

    /* Variable overcounting term: +sum_v (d_v - 1) * H(b_v) */
    for (uint32_t v = 0; v < nv; v++) {
        int32_t coeff = (int32_t)deg[v] - 1;
        if (coeff == 0) continue;
        double hv = 0.0;
        uint32_t dim = fg->var_dims[v];
        for (uint32_t s = 0; s < dim; s++) {
            double q = exp(fg->beliefs[v][s]);
            if (q > 1e-30) {
                hv -= q * fg->beliefs[v][s];
            }
        }
        f_bethe += (double)coeff * hv;
    }

    if (deg != deg_stack) free(deg);

    if (observations && num_obs > 0) {
        for (uint32_t i = 0; i + 1 < num_obs * 2; i += 2) {
            uint32_t var_idx = (uint32_t)observations[i];
            uint32_t obs_state = (uint32_t)observations[i + 1];
            if (var_idx < fg->num_vars && obs_state < fg->var_dims[var_idx]) {
                f_bethe -= fg->beliefs[var_idx][obs_state];
            }
        }
    }

    return f_bethe;
}

/**
 * @brief Compute the expected free energy G(a) of taking @p action_state on @p action_var.
 *
 * For every factor touching @p action_var, marginalizes the CPT over
 * configurations matching @p action_state, accumulating a pragmatic term
 * (-q * ln p(config)) and an epistemic term (q * ln q) using the current
 * beliefs of the factor's other connected variables.
 *
 * @param arena Arena used for scratch (per-factor state) allocations.
 * @param fg Factor graph providing beliefs and factor structure.
 * @param action_var Index of the action variable.
 * @param action_state Discrete action value to evaluate.
 * @return G(a) (lower = more preferred action); 0.0 on invalid input.
 */
double eshkol_expected_free_energy(arena_t* arena,
    const eshkol_factor_graph_t* fg,
    uint32_t action_var, uint32_t action_state) {
    if (!arena || !fg) return 0.0;
    if (action_var >= fg->num_vars) return 0.0;
    if (action_state >= fg->var_dims[action_var]) return 0.0;

    /*
     * Expected Free Energy: G(a) = E_q(o,s|a)[ln q(s|a) - ln p(o,s)]
     *
     * Simplified for discrete factor graphs:
     * G(a) ≈ -H_q(o|a) + E_q[D_KL(q(s|o,a) || q(s|a))]
     *
     * Pragmatic value (goal-seeking): -E_q[ln p(o|a)]
     * Epistemic value (uncertainty reduction): mutual information I(o;s|a)
     *
     * We approximate by conditioning beliefs on action and computing
     * the resulting free energy.
     */

    double efe = 0.0;

    /* Pragmatic value: expected surprise under current model */
    /* For each variable connected to action_var, compute expected log-prob */
    for (uint32_t fi = 0; fi < fg->num_factors; fi++) {
        const eshkol_factor_t* f = fg->factors[fi];
        const uint32_t* var_indices = FACTOR_VAR_INDICES(f);

        /* Check if this factor involves the action variable */
        bool involves_action = false;
        uint32_t action_pos = 0;
        for (uint32_t vi = 0; vi < f->num_vars; vi++) {
            if (var_indices[vi] == action_var) {
                involves_action = true;
                action_pos = vi;
                break;
            }
        }

        if (!involves_action) continue;

        /* Marginalize CPT over action state */
        uint32_t total_configs = f->cpt_size;
        uint32_t state_stack[64];
        uint32_t* state = (f->num_vars <= 64)
            ? state_stack
            : (uint32_t*)malloc(f->num_vars * sizeof(uint32_t));
        if (!state) continue;

        for (uint32_t config = 0; config < total_configs; config++) {
            /* Check if this config has the right action state */
            uint32_t remaining = config;
            for (int32_t k = (int32_t)f->num_vars - 1; k >= 0; k--) {
                state[k] = remaining % f->dims[k];
                remaining /= f->dims[k];
            }

            if (state[action_pos] != action_state) continue;

            /* Compute q(config | action) */
            double log_q = 0.0;
            for (uint32_t vi = 0; vi < f->num_vars; vi++) {
                if (var_indices[vi] == action_var) continue;
                uint32_t var_id = var_indices[vi];
                log_q += fg->beliefs[var_id][state[vi]];
            }

            double q = exp(log_q);
            if (q > 1e-30) {
                /* Pragmatic: -q * ln p(config) */
                efe -= q * f->cpt[config];
                /* Epistemic: q * ln q */
                efe += q * log_q;
            }
        }
        if (state != state_stack) free(state);
    }

    return efe;
}

/* ===== Tagged Value Dispatch ===== */

/**
 * @brief Tagged-value entry point for factor-graph construction, called from LLVM codegen.
 *
 * Unpacks @p num_vars_tv (must be a tagged INT64) and @p var_dims_tv (a tensor,
 * Scheme vector or list of per-variable state counts, via fg_read_numeric(), or
 * a bare number broadcast to every variable) and forwards to
 * eshkol_make_factor_graph(). Sets @p result to a HEAP_PTR on success or the
 * tagged NULL value on any type mismatch or allocation failure.
 */
void eshkol_make_factor_graph_tagged(arena_t* arena,
    const eshkol_tagged_value_t* num_vars_tv,
    const eshkol_tagged_value_t* var_dims_tv,
    eshkol_tagged_value_t* result) {
    if (!result) return;
    memset(result, 0, sizeof(*result));

    if (!arena || !num_vars_tv || !var_dims_tv) {
        result->type = ESHKOL_VALUE_NULL;
        return;
    }

    /* Admission matches the VM (native call 520 in vm_native.c): a positive
     * integer variable count and one positive integer state count per
     * variable, each refusal a catchable condition. */
    double count = 0.0;
    uint8_t count_tag = num_vars_tv->type & 0x0F;
    if (count_tag == ESHKOL_VALUE_INT64) count = (double)num_vars_tv->data.int_val;
    else if (count_tag == ESHKOL_VALUE_DOUBLE) count = num_vars_tv->data.double_val;
    else count = NAN;
    if (!fg_positive_integer(count)) {
        eshkol_runtime_fatal(ESHKOL_EXCEPTION_ERROR,
                             "make-factor-graph: variable count must be a positive integer");
        result->type = ESHKOL_VALUE_NULL;
        return;
    }
    uint32_t num_vars = (uint32_t)count;

    /* Extract var_dims from a tensor (#(…)), a runtime vector ((vector …)), a
     * list ('(…)), or a BARE SCALAR meaning "every variable has this many
     * states". */
    double* dims_buf = (double*)malloc((size_t)num_vars * sizeof(double));
    uint32_t* var_dims = (uint32_t*)malloc((size_t)num_vars * sizeof(uint32_t));
    if (!dims_buf || !var_dims) {
        free(dims_buf);
        free(var_dims);
        eshkol_runtime_fatal(ESHKOL_EXCEPTION_ERROR, "make-factor-graph: allocation failed");
        result->type = ESHKOL_VALUE_NULL;
        return;
    }
    uint8_t dims_tag = var_dims_tv->type & 0x0F;
    if (dims_tag == ESHKOL_VALUE_INT64 || dims_tag == ESHKOL_VALUE_DOUBLE) {
        double d = (dims_tag == ESHKOL_VALUE_INT64)
                       ? (double)var_dims_tv->data.int_val
                       : var_dims_tv->data.double_val;
        for (uint32_t i = 0; i < num_vars; i++) dims_buf[i] = d;
    } else if (fg_read_numeric(var_dims_tv, dims_buf, num_vars) < num_vars) {
        free(dims_buf);
        free(var_dims);
        eshkol_runtime_fatal(ESHKOL_EXCEPTION_ERROR,
                             "make-factor-graph: supply one dimension per variable");
        result->type = ESHKOL_VALUE_NULL;
        return;
    }
    for (uint32_t i = 0; i < num_vars; i++) {
        if (!fg_positive_integer(dims_buf[i])) {
            free(dims_buf);
            free(var_dims);
            eshkol_runtime_fatal(ESHKOL_EXCEPTION_ERROR,
                                 "make-factor-graph: state counts must be positive integers");
            result->type = ESHKOL_VALUE_NULL;
            return;
        }
        var_dims[i] = (uint32_t)dims_buf[i];
    }
    free(dims_buf);

    eshkol_factor_graph_t* fg = eshkol_make_factor_graph(arena, num_vars, var_dims);
    free(var_dims);
    if (fg) {
        result->type = ESHKOL_VALUE_HEAP_PTR;
        result->data.ptr_val = (uint64_t)fg;
    } else {
        eshkol_runtime_fatal(ESHKOL_EXCEPTION_ERROR, "make-factor-graph: allocation failed");
        result->type = ESHKOL_VALUE_NULL;
    }
}

/**
 * @brief Tagged-value entry point for adding a factor to a graph, called from LLVM codegen.
 *
 * Unpacks @p var_indices_tv (tensor/vector of variable indices), derives each
 * connected variable's dimension from @p fg_tv, and accepts @p cpt_tv as
 * either a homogeneous tensor (fast path) or a heterogeneous vector, then
 * builds and appends a new factor via eshkol_make_factor() /
 * eshkol_fg_add_factor(). @p result is always set to the tagged NULL value
 * (the graph is mutated in place; callers rely on that mutation, not the
 * return value). Logs an error via eshkol_error() on CPT size mismatch.
 */
void eshkol_fg_add_factor_tagged(arena_t* arena,
    const eshkol_tagged_value_t* fg_tv,
    const eshkol_tagged_value_t* var_indices_tv,
    const eshkol_tagged_value_t* cpt_tv,
    eshkol_tagged_value_t* result) {
    if (result) {
        memset(result, 0, sizeof(*result));
        result->type = ESHKOL_VALUE_NULL;
    }

    if (!arena || !fg_tv || !var_indices_tv || !cpt_tv) return;

    /* Extract factor graph */
    if (fg_tv->type != ESHKOL_VALUE_HEAP_PTR || !fg_tv->data.ptr_val) return;
    eshkol_factor_graph_t* fg = (eshkol_factor_graph_t*)fg_tv->data.ptr_val;

    /* Extract var_indices from a tensor (#(…)) OR a runtime vector ((vector …)). */
    constexpr uint32_t max_factor_vars = 32;
    double idx_buf[max_factor_vars + 1];
    uint32_t num_vars = fg_read_numeric(var_indices_tv, idx_buf, max_factor_vars + 1);
    if (num_vars > max_factor_vars) {
        eshkol_runtime_fatal(ESHKOL_EXCEPTION_ERROR,
                             "fg-add-factor!: supports at most 32 variables per factor");
        return;
    }
    if (num_vars == 0) return;

    /* Each index must be an integer naming a variable of this graph, and
     * the configuration count must stay representable; both refusals are
     * the catchable conditions the VM raises (native call 522). */
    uint32_t var_indices[max_factor_vars];
    uint32_t dims[max_factor_vars];
    uint32_t cpt_size = 1;
    for (uint32_t i = 0; i < num_vars; i++) {
        double index = idx_buf[i];
        if (!isfinite(index) || index != floor(index) || index < 0.0 ||
            index >= (double)fg->num_vars) {
            eshkol_runtime_fatal(ESHKOL_EXCEPTION_ERROR, "fg-add-factor!: invalid variable index");
            return;
        }
        var_indices[i] = (uint32_t)index;
        dims[i] = fg->var_dims[var_indices[i]];
    }
    for (uint32_t i = 0; i < num_vars; i++) {
        if (dims[i] == 0 || cpt_size > (uint32_t)INT_MAX / dims[i]) {
            eshkol_runtime_fatal(ESHKOL_EXCEPTION_ERROR,
                                 "fg-add-factor!: invalid variables or configuration count");
            return;
        }
        cpt_size *= dims[i];
    }
    double* cpt_data = (double*)malloc((size_t)cpt_size * sizeof(double));
    if (!cpt_data) {
        eshkol_runtime_fatal(ESHKOL_EXCEPTION_ERROR, "fg-add-factor!: allocation failed");
        return;
    }

    /* CPT may be a homogeneous tensor (#(…)) or a heterogeneous vector. */
    bool cpt_ok = true;
    tensor_layout_t* cpt_tensor = extract_tensor(cpt_tv);
    if (cpt_tensor) {
        if ((uint32_t)cpt_tensor->total_elements != cpt_size) {
            eshkol_error(
                "fg-add-factor!: tensor has %llu elements but factor expects %u",
                (unsigned long long)cpt_tensor->total_elements, cpt_size);
            cpt_ok = false;
        } else {
            for (uint32_t i = 0; i < cpt_size; i++) {
                cpt_data[i] = tensor_get(cpt_tensor, i);
            }
        }
    } else if (!extract_doubles_from_vector(cpt_tv, cpt_size, cpt_data)) {
        eshkol_error(
            "fg-add-factor!: CPT must be a tensor or vector of %u numbers", cpt_size);
        cpt_ok = false;
    }

    if (cpt_ok) {
        eshkol_factor_t* factor = eshkol_make_factor(arena, var_indices, num_vars, cpt_data, dims);
        if (factor) {
            eshkol_fg_add_factor(arena, fg, factor);
        }
    }
    free(cpt_data);
}

/**
 * @brief Tagged-value entry point for belief propagation, called from LLVM codegen.
 *
 * Runs eshkol_fg_infer() on @p fg_tv with @p max_iters_tv (defaults to 20 if
 * absent/non-INT64) and a fixed tolerance of 1e-6, then packages every
 * variable's post-inference belief vector (converted from log-space to
 * probabilities) into a single flat 1-D result tensor, concatenated in
 * variable order. Sets @p result to the tagged NULL value if @p fg_tv isn't
 * a valid factor-graph HEAP_PTR or a result allocation fails.
 */
void eshkol_fg_infer_tagged(arena_t* arena,
    const eshkol_tagged_value_t* fg_tv,
    const eshkol_tagged_value_t* max_iters_tv,
    eshkol_tagged_value_t* result) {
    if (!result) return;
    memset(result, 0, sizeof(*result));

    if (!arena || !fg_tv) {
        result->type = ESHKOL_VALUE_NULL;
        return;
    }

    if (fg_tv->type != ESHKOL_VALUE_HEAP_PTR || !fg_tv->data.ptr_val) {
        result->type = ESHKOL_VALUE_NULL;
        return;
    }

    eshkol_factor_graph_t* fg = (eshkol_factor_graph_t*)fg_tv->data.ptr_val;

    uint32_t max_iters = 20; /* default */
    if (max_iters_tv && max_iters_tv->type == ESHKOL_VALUE_INT64) {
        max_iters = (uint32_t)max_iters_tv->data.int_val;
    }

    eshkol_fg_infer(arena, fg, max_iters, 1e-6);

    /* Return beliefs as a tensor: flat array of all belief values */
    /* Total size = sum of all var_dims */
    uint32_t total_beliefs = 0;
    for (uint32_t v = 0; v < fg->num_vars; v++) {
        total_beliefs += fg->var_dims[v];
    }

    /* Allocate tensor for beliefs */
    size_t tensor_size = sizeof(tensor_layout_t);
    tensor_layout_t* tensor = (tensor_layout_t*)arena_allocate_with_header(
        arena, tensor_size, HEAP_SUBTYPE_TENSOR, 0);
    if (!tensor) {
        result->type = ESHKOL_VALUE_NULL;
        return;
    }

    tensor->num_dimensions = 1;
    tensor->total_elements = total_beliefs;
    tensor->dimensions = (uint64_t*)arena_allocate_aligned(arena, sizeof(uint64_t), 8);
    if (tensor->dimensions) {
        tensor->dimensions[0] = total_beliefs;
    }
    tensor->elements = (int64_t*)arena_allocate_aligned(
        arena, total_beliefs * sizeof(int64_t), 8);
    if (!tensor->elements) {
        result->type = ESHKOL_VALUE_NULL;
        return;
    }

    /* Copy beliefs (converting from log-space to probability space) */
    uint32_t idx = 0;
    for (uint32_t v = 0; v < fg->num_vars; v++) {
        for (uint32_t s = 0; s < fg->var_dims[v]; s++) {
            double prob = exp(fg->beliefs[v][s]);
            tensor_set(tensor, idx++, prob);
        }
    }

    result->type = ESHKOL_VALUE_HEAP_PTR;
    result->data.ptr_val = (uint64_t)tensor;
}

/**
 * @brief Tagged-value entry point for eshkol_free_energy(), called from LLVM codegen.
 *
 * Extracts (var_index, observed_state) pairs from @p obs_tv's tensor
 * elements, if provided, and computes the variational free energy of @p
 * fg_tv's current beliefs. @p result is always a tagged inexact DOUBLE: 0.0
 * if @p fg_tv is not a valid factor-graph HEAP_PTR, otherwise the computed
 * free energy.
 */
void eshkol_free_energy_tagged(
    const eshkol_tagged_value_t* fg_tv,
    const eshkol_tagged_value_t* obs_tv,
    eshkol_tagged_value_t* result) {
    if (!result) return;
    memset(result, 0, sizeof(*result));

    if (!fg_tv || fg_tv->type != ESHKOL_VALUE_HEAP_PTR || !fg_tv->data.ptr_val) {
        result->type = ESHKOL_VALUE_DOUBLE;
        result->flags = 0x20; /* INEXACT */
        result->data.double_val = 0.0;
        return;
    }

    const eshkol_factor_graph_t* fg = (const eshkol_factor_graph_t*)fg_tv->data.ptr_val;

    /* Extract observations from a `#(v0 s0 …)` tensor literal or a
     * runtime-constructed `(vector v0 s0 …)`.  Only the tensor spelling used
     * to be read, so evidence built at run time was silently DROPPED and the
     * call answered the no-evidence free energy — even though `equal?` says
     * `#(1 1)` and `(vector 1 1)` are the same value.  make-factor-graph and
     * fg-add-factor! already read both through fg_read_numeric (bug-QQ-2);
     * observations were the site that fix missed. */
    double* obs_data = NULL;
    uint32_t num_obs = 0;
    if (obs_tv) {
        tensor_layout_t* obs_tensor = extract_tensor(obs_tv);
        if (obs_tensor && obs_tensor->total_elements > 0) {
            num_obs = (uint32_t)(obs_tensor->total_elements / 2);
            obs_data = (double*)alloca(obs_tensor->total_elements * sizeof(double));
            for (uint32_t i = 0; i < obs_tensor->total_elements; i++) {
                obs_data[i] = tensor_get(obs_tensor, i);
            }
        } else if (obs_tv->type == ESHKOL_VALUE_HEAP_PTR && obs_tv->data.ptr_val) {
            void* obs_ptr = (void*)(uintptr_t)obs_tv->data.ptr_val;
            eshkol_object_header_active_t* obs_hdr = ESHKOL_GET_HEADER(obs_ptr);
            if (obs_hdr->subtype == HEAP_SUBTYPE_VECTOR) {
                int64_t length = *(int64_t*)obs_ptr;
                if (length > 0) {
                    obs_data = (double*)alloca((size_t)length * sizeof(double));
                    uint32_t read = fg_read_numeric(obs_tv, obs_data, (uint32_t)length);
                    num_obs = read / 2;
                    if (num_obs == 0) obs_data = NULL;
                }
            }
        }
    }

    double fe = eshkol_free_energy(fg, obs_data, num_obs);

    result->type = ESHKOL_VALUE_DOUBLE;
    result->flags = 0x20; /* INEXACT */
    result->data.double_val = fe;
}

void eshkol_free_energy_bethe_tagged(
    const eshkol_tagged_value_t* fg_tv,
    const eshkol_tagged_value_t* obs_tv,
    eshkol_tagged_value_t* result) {
    if (!result) return;
    memset(result, 0, sizeof(*result));

    if (!fg_tv || fg_tv->type != ESHKOL_VALUE_HEAP_PTR || !fg_tv->data.ptr_val) {
        result->type = ESHKOL_VALUE_DOUBLE;
        result->flags = 0x20; /* INEXACT */
        result->data.double_val = 0.0;
        return;
    }

    const eshkol_factor_graph_t* fg = (const eshkol_factor_graph_t*)fg_tv->data.ptr_val;

    double* obs_data = NULL;
    uint32_t num_obs = 0;
    if (obs_tv) {
        tensor_layout_t* obs_tensor = extract_tensor(obs_tv);
        if (obs_tensor && obs_tensor->total_elements > 0) {
            num_obs = (uint32_t)(obs_tensor->total_elements / 2);
            obs_data = (double*)alloca(obs_tensor->total_elements * sizeof(double));
            for (uint32_t i = 0; i < obs_tensor->total_elements; i++) {
                obs_data[i] = tensor_get(obs_tensor, i);
            }
        } else if (obs_tv->type == ESHKOL_VALUE_HEAP_PTR && obs_tv->data.ptr_val) {
            void* obs_ptr = (void*)(uintptr_t)obs_tv->data.ptr_val;
            eshkol_object_header_active_t* obs_hdr = ESHKOL_GET_HEADER(obs_ptr);
            if (obs_hdr->subtype == HEAP_SUBTYPE_VECTOR) {
                int64_t length = *(int64_t*)obs_ptr;
                if (length > 0) {
                    obs_data = (double*)alloca((size_t)length * sizeof(double));
                    uint32_t read = fg_read_numeric(obs_tv, obs_data, (uint32_t)length);
                    num_obs = read / 2;
                    if (num_obs == 0) obs_data = NULL;
                }
            }
        }
    }

    double fe = eshkol_free_energy_bethe(fg, obs_data, num_obs);

    result->type = ESHKOL_VALUE_DOUBLE;
    result->flags = 0x20; /* INEXACT */
    result->data.double_val = fe;
}

/**
 * @brief Tagged-value entry point for eshkol_expected_free_energy(), called from LLVM codegen.
 *
 * Extracts @p action_var_tv and @p action_state_tv (tagged INT64, each
 * defaulting to 0 if absent or of the wrong type) and evaluates the expected
 * free energy of that action under @p fg_tv. @p result is always a tagged
 * inexact DOUBLE: 0.0 if @p fg_tv is not a valid factor-graph HEAP_PTR,
 * otherwise the computed G(a) value.
 */
void eshkol_efe_tagged(arena_t* arena,
    const eshkol_tagged_value_t* fg_tv,
    const eshkol_tagged_value_t* action_var_tv,
    const eshkol_tagged_value_t* action_state_tv,
    eshkol_tagged_value_t* result) {
    if (!result) return;
    memset(result, 0, sizeof(*result));

    if (!arena || !fg_tv ||
        fg_tv->type != ESHKOL_VALUE_HEAP_PTR || !fg_tv->data.ptr_val) {
        result->type = ESHKOL_VALUE_DOUBLE;
        result->flags = 0x20;
        result->data.double_val = 0.0;
        return;
    }

    const eshkol_factor_graph_t* fg = (const eshkol_factor_graph_t*)fg_tv->data.ptr_val;

    uint32_t action_var = 0;
    uint32_t action_state = 0;
    if (action_var_tv && action_var_tv->type == ESHKOL_VALUE_INT64) {
        action_var = (uint32_t)action_var_tv->data.int_val;
    }
    if (action_state_tv && action_state_tv->type == ESHKOL_VALUE_INT64) {
        action_state = (uint32_t)action_state_tv->data.int_val;
    }

    double efe = eshkol_expected_free_energy(arena, fg, action_var, action_state);

    result->type = ESHKOL_VALUE_DOUBLE;
    result->flags = 0x20; /* INEXACT */
    result->data.double_val = efe;
}

/* ===== CPT Update ===== */

/**
 * @brief Tagged-value entry point for `fg-update-cpt!`, called from LLVM codegen.
 *
 * Replaces the CPT of the factor at @p factor_idx_tv within @p fg_tv with
 * the values from @p new_cpt_tv (a tensor or heterogeneous vector, whose
 * element count must equal the factor's existing CPT size), then resets the
 * graph's cached BP messages to NULL so the next eshkol_fg_infer_tagged()
 * call reconverges from scratch. Sets @p result to a HEAP_PTR back at the
 * mutated @p fg_tv on success, or the tagged NULL value (with an
 * eshkol_error() call) on any argument-shape mismatch, out-of-range index,
 * or CPT size mismatch.
 */
void eshkol_fg_update_cpt_tagged(arena_t* arena,
    const eshkol_tagged_value_t* fg_tv,
    const eshkol_tagged_value_t* factor_idx_tv,
    const eshkol_tagged_value_t* new_cpt_tv,
    eshkol_tagged_value_t* result) {
    if (!result) return;
    memset(result, 0, sizeof(*result));

    if (!arena || !fg_tv || !factor_idx_tv || !new_cpt_tv) {
        result->type = ESHKOL_VALUE_NULL;
        return;
    }

    /* Extract factor graph */
    if (fg_tv->type != ESHKOL_VALUE_HEAP_PTR || !fg_tv->data.ptr_val) {
        result->type = ESHKOL_VALUE_NULL;
        return;
    }
    eshkol_factor_graph_t* fg = (eshkol_factor_graph_t*)fg_tv->data.ptr_val;

    /* Extract factor index */
    uint32_t factor_idx = 0;
    if (factor_idx_tv->type == ESHKOL_VALUE_INT64) {
        factor_idx = (uint32_t)factor_idx_tv->data.int_val;
    } else if (factor_idx_tv->type == ESHKOL_VALUE_DOUBLE) {
        factor_idx = (uint32_t)factor_idx_tv->data.double_val;
    } else {
        result->type = ESHKOL_VALUE_NULL;
        return;
    }

    /* Bounds check */
    if (factor_idx >= fg->num_factors) {
        result->type = ESHKOL_VALUE_NULL;
        return;
    }

    eshkol_factor_t* f = fg->factors[factor_idx];
    if (!f) {
        result->type = ESHKOL_VALUE_NULL;
        return;
    }

    /* Accept either a homogeneous tensor (#(…)) or a heterogeneous vector
     * ((vector …)). Tensors are the fast path (raw double bit-patterns);
     * vectors are the ergonomic path when building CPTs from computed
     * per-element expressions (bench 14 builds one via (vector w0 w1 w2)). */
    tensor_layout_t* cpt_tensor = extract_tensor(new_cpt_tv);
    if (cpt_tensor) {
        if ((uint32_t)cpt_tensor->total_elements != f->cpt_size) {
            eshkol_error(
                "fg-update-cpt!: tensor has %llu elements but factor expects %u",
                (unsigned long long)cpt_tensor->total_elements,
                (unsigned)f->cpt_size);
            result->type = ESHKOL_VALUE_NULL;
            return;
        }
        for (uint32_t i = 0; i < f->cpt_size; i++) {
            f->cpt[i] = tensor_get(cpt_tensor, i);
        }
    } else if (extract_doubles_from_vector(new_cpt_tv, f->cpt_size, f->cpt)) {
        /* extract_doubles_from_vector already wrote f->cpt in place */
    } else {
        eshkol_error(
            "fg-update-cpt!: CPT must be a tensor or vector of %u numbers",
            (unsigned)f->cpt_size);
        result->type = ESHKOL_VALUE_NULL;
        return;
    }

    /* Reset messages to force reconvergence on next fg-infer! */
    fg->msg_fv = NULL;
    fg->msg_vf = NULL;

    /* Return the factor graph (mutated in place) */
    result->type = ESHKOL_VALUE_HEAP_PTR;
    result->data.ptr_val = (uint64_t)fg;
}

/* ===== Display ===== */

/**
 * @brief Print a short human-readable summary of a factor graph.
 * Writes `#<factor-graph: empty>` if @p fg is NULL, otherwise
 * `#<factor-graph: N factors, M vars>` to @p file (or stdout if NULL).
 */
void eshkol_display_factor_graph(const eshkol_factor_graph_t* fg, void* file) {
    FILE* f = file ? (FILE*)file : stdout;
    if (!fg) {
        fprintf(f, "#<factor-graph: empty>");
        return;
    }
    fprintf(f, "#<factor-graph: %u factors, %u vars>",
            fg->num_factors, fg->num_vars);
}

/**
 * @brief fg-observe! runtime for AOT compilation.
 * Clamps a factor graph variable to an observed state.
 * After calling, run fg-infer! to propagate the evidence.
 * Ref: Standard factor graph evidence clamping (Kschischang et al. 2001).
 */
extern "C" void eshkol_fg_observe_tagged(arena_t* arena,
    const eshkol_tagged_value_t* fg_tv,
    const eshkol_tagged_value_t* var_tv,
    const eshkol_tagged_value_t* state_tv,
    eshkol_tagged_value_t* result) {
    (void)arena;
    if (!result) return;
    memset(result, 0, sizeof(*result));
    result->type = ESHKOL_VALUE_BOOL;
    result->data.int_val = 0;  /* false by default */

    if (!fg_tv || !var_tv || !state_tv) return;
    if (fg_tv->type != ESHKOL_VALUE_HEAP_PTR || !fg_tv->data.ptr_val) return;

    eshkol_factor_graph_t* fg = (eshkol_factor_graph_t*)fg_tv->data.ptr_val;

    /* Extract var_id */
    int var_id = 0;
    if (var_tv->type == ESHKOL_VALUE_INT64) var_id = (int)var_tv->data.int_val;
    else if (var_tv->type == ESHKOL_VALUE_DOUBLE) var_id = (int)var_tv->data.double_val;
    else return;

    /* Extract observed_state */
    int obs_state = 0;
    if (state_tv->type == ESHKOL_VALUE_INT64) obs_state = (int)state_tv->data.int_val;
    else if (state_tv->type == ESHKOL_VALUE_DOUBLE) obs_state = (int)state_tv->data.double_val;
    else return;

    /* Bounds check */
    if (var_id < 0 || (uint32_t)var_id >= fg->num_vars) return;
    if (obs_state < 0 || obs_state >= (int)fg->var_dims[var_id]) return;

    /* Clamp beliefs: observed state → log(1)=0, others → log(0)≈-1e30 */
    int dim = fg->var_dims[var_id];
    for (int s = 0; s < dim; s++) {
        fg->beliefs[var_id][s] = (s == obs_state) ? 0.0 : -1e30;
    }

    /* Mark as observed (allocate observed array if needed) */
    if (!fg->observed) {
        fg->observed = (bool*)arena_allocate_zeroed(get_global_arena(), fg->num_vars * sizeof(bool));
    }
    if (fg->observed) {
        fg->observed[var_id] = true;
    }

    result->data.int_val = 1;  /* true — observation applied */
}
