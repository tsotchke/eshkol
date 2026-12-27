/* Portable ML kernels for ADR-0064. Copyright (C) Tsotchke Corporation. MIT License. */
#ifndef ESHKOL_KERNELS_ML_C_INCLUDED
#define ESHKOL_KERNELS_ML_C_INCLUDED

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

/* This callback has the same allocation contract as the shared runtime
 * kernels. The arena owns all output and workspace. */
typedef void *(*EshkolKernelAllocFn)(void *ctx, size_t bytes);
typedef double (*EshkolMlRandom)(void *ctx);

typedef struct {
    EshkolKernelAllocFn alloc;
    void *ctx;
    uint64_t max_elements;
    bool limit_elements;
} EshkolMlArena;

typedef struct {
    size_t rank, size;
    const size_t *shape;
    double *data;
    size_t inline_shape[8];
} EshkolMlTensor;

typedef enum {
    ML_CELU, ML_ELU, ML_GELU, ML_HARD_SIGMOID, ML_HARD_SWISH, ML_LEAKY_RELU,
    ML_MISH, ML_SELU, ML_SILU, ML_SOFTPLUS, ML_SWISH
} EshkolMlActivation;

typedef enum {
    ML_BCE, ML_CONTRASTIVE, ML_COSINE_EMBEDDING, ML_FOCAL, ML_HINGE,
    ML_HUBER, ML_KL, ML_LABEL_SMOOTHING, ML_MAE, ML_MSE, ML_SMOOTH_L1, ML_TRIPLET
} EshkolMlLoss;

typedef enum { ML_KAIMING_NORMAL, ML_KAIMING_UNIFORM, ML_GLOROT_NORMAL,
               ML_GLOROT_UNIFORM, ML_LECUN_NORMAL } EshkolMlInit;
typedef enum { ML_SGD, ML_ADAM, ML_ADAMW, ML_ADAGRAD, ML_RMSPROP } EshkolMlOptimizer;
typedef enum { ML_COSINE_LR, ML_EXPONENTIAL_LR, ML_LINEAR_LR, ML_STEP_LR } EshkolMlSchedule;
typedef struct {
    double rate, first, second, epsilon, decay;
    int64_t step;
} EshkolMlUpdate;

/* Compile these small dispatch targets for size when embedded in WASM. */
#if defined(__EMSCRIPTEN__) && defined(__clang__)
#pragma clang attribute push(__attribute__((minsize)), apply_to = function)
#endif

#if defined(__clang__)
#define ML_FP_OFF _Pragma("clang fp contract(off)")
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize ("fp-contract=off")
#elif defined(_MSC_VER)
#pragma fp_contract(off)
#endif
#ifndef ML_FP_OFF
#define ML_FP_OFF
#endif

void *ml_array(EshkolMlArena arena, size_t count, size_t width) {
    if (!arena.alloc || !width || count > SIZE_MAX / width) return NULL;
    return arena.alloc(arena.ctx, (count ? count : 1) * width);
}

/* Check suffix products as well as the total, even for shapes with a zero
 * extent. Tensor strides use those same suffix products. */
static bool ml_size(size_t rank, const size_t *dims, size_t *size) {
    if (!rank || !dims) return false;
    size_t product = 1;
    for (size_t i = rank; i > 0; --i) {
        size_t extent = dims[i - 1];
        if (extent && product > (SIZE_MAX / sizeof(double)) / extent) return false;
        product *= extent;
    }
    *size = product;
    return true;
}

bool ml_tensor(EshkolMlArena arena, EshkolMlTensor *out, size_t rank,
               const size_t *dims) {
    size_t count;
    if (!out || !ml_size(rank, dims, &count) ||
        (arena.limit_elements && count > arena.max_elements)) return false;
    size_t *shape = rank <= 8 ? out->inline_shape : ml_array(arena, rank, sizeof(*shape));
    double *data = ml_array(arena, count, sizeof(*data));
    if (!shape || !data) return false;
    memmove(shape, dims, rank * sizeof(*shape));
    out->rank = rank;
    out->size = count;
    out->shape = shape;
    out->data = data;
    return true;
}

bool ml_valid_tensor(const EshkolMlTensor *tensor) {
    size_t count;
    return tensor && tensor->data && ml_size(tensor->rank, tensor->shape, &count) &&
           count == tensor->size;
}

static bool ml_same_shape(const EshkolMlTensor *a, const EshkolMlTensor *b) {
    return a->rank == b->rank && a->size == b->size &&
           memcmp(a->shape, b->shape, a->rank * sizeof(*a->shape)) == 0;
}

static double ml_positive(double x) { return x > 0.0 ? x : 0.0; }

static double ml_sigmoid(double x) {
    return x >= 0.0 ? 1.0 / (1.0 + exp(-x)) : exp(x) / (1.0 + exp(x));
}

double ml_activate(EshkolMlActivation op, double x, double p, bool tensor) {
    ML_FP_OFF
    switch (op) {
    case ML_CELU: {
        double y = p * (exp(x / p) - 1.0);
        return ml_positive(x) + (y < 0.0 ? y : 0.0);
    }
    case ML_ELU: return x > 0.0 ? x : p * (exp(x) - 1.0);
    case ML_GELU: {
        double arg = 0.7978845608028654 * (x + 0.044715 * ((x * x) * x));
        double y;
        if (tensor) {
            double e = exp(2.0 * arg);
            y = (e - 1.0) / (e + 1.0);
        } else {
            y = tanh(arg);
        }
        return (0.5 * x) * (1.0 + y);
    }
    case ML_HARD_SIGMOID: {
        double y = ml_positive((x + 3.0) / 6.0);
        return y < 1.0 ? y : 1.0;
    }
    case ML_HARD_SWISH: {
        double y = ml_positive(x + 3.0);
        return (x * (y < 6.0 ? y : 6.0)) / 6.0;
    }
    case ML_LEAKY_RELU: return x > 0.0 ? x : p * x;
    case ML_MISH: return x * tanh(x > 20.0 ? x : log(1.0 + exp(x)));
    case ML_SELU: return 1.0507009873554804934193349852946 *
                         (x > 0.0 ? x : 1.6732632423543772848170429916717 * (exp(x) - 1.0));
    case ML_SILU: return x * (tensor ? 1.0 / (1.0 + exp(-x)) : ml_sigmoid(x));
    case ML_SOFTPLUS: {
        double y = p * x;
        return y > 20.0 ? x : (1.0 / p) * log(1.0 + exp(y));
    }
    case ML_SWISH: return x * ml_sigmoid(p * x);
    }
    return NAN;
}

bool ml_activation(EshkolMlArena arena, EshkolMlTensor *out,
                   const EshkolMlTensor *in, EshkolMlActivation op,
                   double p, bool swish_default) {
    if (!ml_valid_tensor(in) || !ml_tensor(arena, out, in->rank, in->shape)) return false;
    if (op == ML_SWISH && swish_default) op = ML_SILU;
    for (size_t i = 0; i < in->size; ++i) out->data[i] = ml_activate(op, in->data[i], p, true);
    return true;
}

bool ml_dropout(EshkolMlArena arena, EshkolMlTensor *out,
                const EshkolMlTensor *in, double probability,
                EshkolMlRandom random, void *ctx) {
    ML_FP_OFF
    if (!random || !ml_valid_tensor(in) || !ml_tensor(arena, out, in->rank, in->shape))
        return false;
    double scale = 1.0 / (1.0 - probability);
    for (size_t i = 0; i < in->size; ++i)
        out->data[i] = random(ctx) >= probability ? in->data[i] * scale : 0.0;
    return true;
}

static double ml_logsumexp(const double *data, size_t count, double maximum) {
    double sum = 0.0;
    for (size_t i = 0; i < count; ++i) sum += exp(data[i] - maximum);
    return maximum + log(sum);
}

static bool ml_focal(const EshkolMlTensor *a, const EshkolMlTensor *b,
                     double gamma, double *out) {
    ML_FP_OFF
    if (!a->size || !isfinite(gamma) || gamma < 0.0) return false;
    size_t classes = a->shape[a->rank - 1], rows = a->size / classes;
    bool dense = ml_same_shape(a, b);
    if (!dense) {
        if (b->size != rows) return false;
        if (a->rank == 1) {
            if (b->rank != 1) return false;
        } else if (b->rank != a->rank - 1 ||
                   memcmp(a->shape, b->shape, b->rank * sizeof(*b->shape))) {
            return false;
        }
    }
    double sum = 0.0;
    for (size_t row = 0; row < rows; ++row) {
        const double *logits = a->data + row * classes;
        double maximum = logits[0];
        for (size_t i = 0; i < classes; ++i) {
            if (!isfinite(logits[i])) return false;
            if (logits[i] > maximum) maximum = logits[i];
        }
        double normalizer = ml_logsumexp(logits, classes, maximum);
        double loss = 0.0, probability = 0.0;
        if (dense) {
            const double *target = b->data + row * classes;
            double total = 0.0;
            for (size_t i = 0; i < classes; ++i) {
                double weight = target[i];
                if (!isfinite(weight) || weight < 0.0) return false;
                total += weight;
                double log_p = logits[i] - normalizer;
                loss -= weight * log_p;
                probability += weight * exp(log_p);
            }
            if (!isfinite(total) || fabs(total - 1.0) > 1e-9 * (double)classes) return false;
        } else {
            double index = b->data[row];
            if (!(index >= 0.0 && index < (double)classes) || floor(index) != index)
                return false;
            double log_p = logits[(size_t)index] - normalizer;
            loss = -log_p;
            probability = exp(log_p);
        }
        double factor = gamma == 0.0 ? 1.0 : pow(1.0 - probability, gamma);
        sum += factor * loss;
    }
    *out = sum / (double)rows;
    return true;
}

bool ml_loss(EshkolMlLoss op, const EshkolMlTensor *a, const EshkolMlTensor *b,
             const EshkolMlTensor *c, double label, double p, double *out) {
    ML_FP_OFF
    if (!out || !ml_valid_tensor(a) || !ml_valid_tensor(b)) return false;
    if (op == ML_FOCAL) return ml_focal(a, b, p, out);
    if (!ml_same_shape(a, b)) return false;
    if (op == ML_TRIPLET && (!ml_valid_tensor(c) || !ml_same_shape(a, c))) return false;

    double sum = 0.0, norm_a = 0.0, norm_b = 0.0;
    double normalizer = 0.0;
    if (op == ML_LABEL_SMOOTHING) {
        double maximum = -1e308;
        for (size_t i = 0; i < a->size; ++i)
            if (a->data[i] > maximum) maximum = a->data[i];
        normalizer = ml_logsumexp(a->data, a->size, maximum);
    }
    for (size_t i = 0; i < a->size; ++i) {
        double x = a->data[i], y = b->data[i], diff = x - y;
        switch (op) {
        case ML_BCE:
            if (x > 1.0 - 1e-7) x = 1.0 - 1e-7;
            if (x < 1e-7) x = 1e-7;
            sum += y * log(x) + (1.0 - y) * log(1.0 - x);
            break;
        case ML_KL:
            if (x > 0.0)
                sum += x * (log(x > 1e-10 ? x : 1e-10) - log(y > 1e-10 ? y : 1e-10));
            break;
        case ML_HINGE: sum += ml_positive(1.0 - y * x); break;
        case ML_HUBER:
            sum += fabs(diff) <= p ? 0.5 * (diff * diff) : p * (fabs(diff) - 0.5 * p);
            break;
        case ML_SMOOTH_L1:
            sum += fabs(diff) < p ? 0.5 * ((diff * diff) / p) : fabs(diff) - 0.5 * p;
            break;
        case ML_LABEL_SMOOTHING: sum += -(((1.0 - p) * y + p / label) * (x - normalizer)); break;
        case ML_MAE: sum += fabs(diff); break;
        case ML_MSE: case ML_CONTRASTIVE: sum += diff * diff; break;
        case ML_TRIPLET: {
            double negative = x - c->data[i];
            sum += diff * diff;
            norm_b += negative * negative;
            break;
        }
        case ML_COSINE_EMBEDDING:
            sum += x * y;
            norm_a += x * x;
            norm_b += y * y;
            break;
        default: return false;
        }
    }
    switch (op) {
    case ML_BCE: *out = -(sum / (double)a->size); break;
    case ML_KL: case ML_LABEL_SMOOTHING: *out = sum; break;
    case ML_CONTRASTIVE: {
        double hinge = ml_positive(p - sqrt(sum));
        *out = 0.5 * ((1.0 - label) * sum + label * (hinge * hinge));
        break;
    }
    case ML_COSINE_EMBEDDING: {
        double norm = sqrt(norm_a) * sqrt(norm_b);
        double cosine = sum / (norm > 1e-8 ? norm : 1e-8);
        *out = label > 0.0 ? 1.0 - cosine : ml_positive(cosine - p);
        break;
    }
    case ML_TRIPLET: *out = ml_positive((sqrt(sum) - sqrt(norm_b)) + p); break;
    default: *out = sum / (double)a->size; break;
    }
    return true;
}

bool ml_initialize(EshkolMlInit op, EshkolMlTensor *out, double fan_in, double fan_out,
                   EshkolMlRandom random, void *ctx) {
    ML_FP_OFF
    if (!random || !ml_valid_tensor(out)) return false;
    bool uniform = op == ML_KAIMING_UNIFORM || op == ML_GLOROT_UNIFORM;
    double fan = op == ML_GLOROT_UNIFORM || op == ML_GLOROT_NORMAL ? fan_in + fan_out : fan_in;
    double scale = sqrt((uniform ? 6.0 : op == ML_LECUN_NORMAL ? 1.0 : 2.0) / fan);
    for (size_t i = 0; i < out->size; ++i) {
        double u = random(ctx);
        if (uniform) {
            out->data[i] = u * (2.0 * scale) + -scale;
        } else {
            double v = random(ctx);
            double radius = sqrt(-2.0 * log(u > 1e-10 ? u : 1e-10));
            out->data[i] = (radius * cos(6.283185307179586 * v)) * scale;
        }
    }
    return true;
}

bool ml_grad_healthy(const EshkolMlTensor *grad) {
    if (!ml_valid_tensor(grad)) return false;
    for (size_t i = 0; i < grad->size; ++i) if (!isfinite(grad->data[i])) return false;
    return true;
}

double ml_clip_grad(EshkolMlTensor *grad, double maximum) {
    ML_FP_OFF
    if (!ml_valid_tensor(grad)) return NAN;
    double sum = 0.0;
    for (size_t i = 0; i < grad->size; ++i) sum += grad->data[i] * grad->data[i];
    double norm = sqrt(sum);
    if (norm > maximum) {
        double scale = maximum / norm;
        for (size_t i = 0; i < grad->size; ++i) grad->data[i] *= scale;
    }
    return norm;
}

void ml_zero_grad(EshkolMlTensor *grad) {
    if (ml_valid_tensor(grad))
        for (size_t i = 0; i < grad->size; ++i) grad->data[i] = 0.0;
}

bool ml_optimize(EshkolMlOptimizer op, EshkolMlTensor *params, const EshkolMlTensor *grad,
                 EshkolMlTensor *state, EshkolMlTensor *variance, EshkolMlUpdate opt) {
    ML_FP_OFF
    bool adam = op == ML_ADAM || op == ML_ADAMW;
    if (!ml_valid_tensor(params) || !ml_valid_tensor(grad) || !ml_same_shape(params, grad))
        return false;
    if ((state || op != ML_SGD) && (!ml_valid_tensor(state) || !ml_same_shape(params, state)))
        return false;
    if (adam && (!ml_valid_tensor(variance) || !ml_same_shape(params, variance))) return false;
    double corr1 = adam ? 1.0 - pow(opt.first, (double)opt.step) : 1.0;
    double corr2 = adam ? 1.0 - pow(opt.second, (double)opt.step) : 1.0;
    double decay = op == ML_ADAMW ? 1.0 - opt.rate * opt.decay : 1.0;
    for (size_t i = 0; i < params->size; ++i) {
        double param = params->data[i], g = grad->data[i], update = g;
        if (adam) {
            double m = opt.first * state->data[i] + (1.0 - opt.first) * g;
            double v = opt.second * variance->data[i] + (1.0 - opt.second) * (g * g);
            state->data[i] = m;
            variance->data[i] = v;
            update = (m / corr1) / (sqrt(v / corr2) + opt.epsilon);
            if (op == ML_ADAMW) param *= decay;
        } else if (state) {
            double old = state->data[i];
            double next;
            if (op == ML_SGD) next = opt.first * old + g;
            else if (op == ML_RMSPROP) next = opt.first * old + (1.0 - opt.first) * (g * g);
            else next = old + g * g;
            state->data[i] = next;
            update = op == ML_SGD ? next : g / (sqrt(next) + opt.epsilon);
        }
        params->data[i] = param - opt.rate * update;
    }
    return true;
}

double ml_schedule(EshkolMlSchedule op, double a, double b, double c, double d) {
    ML_FP_OFF
    switch (op) {
    case ML_COSINE_LR: return b + 0.5 * ((a - b) * (1.0 + cos(3.14159265358979323846 * (c / d))));
    case ML_EXPONENTIAL_LR: return a * pow(b, c);
    case ML_LINEAR_LR: {
        double ratio = b / c;
        return a * (ratio < 1.0 ? ratio : 1.0);
    }
    case ML_STEP_LR: return a * pow(b, floor(c / d));
    }
    return NAN;
}

static float ml_half_scale(uint16_t bits) {
    uint32_t sign = (uint32_t)(bits & 0x8000u) << 16;
    uint32_t e = (bits >> 10) & 31u, m = bits & 1023u;
    if (e == 0 && m != 0) {
        e = 113;
        while (!(m & 1024u)) {
            m <<= 1;
            --e;
        }
        m &= 1023u;
    } else if (e != 0) {
        e = e == 31 ? 255 : e + 112;
    }
    uint32_t encoded = sign | (e << 23) | (m << 13);
    float result;
    memcpy(&result, &encoded, sizeof(result));
    return result;
}

bool ml_dequant(EshkolMlArena arena, EshkolMlTensor *out, const uint8_t *bytes,
                size_t length, size_t count, bool q4) {
    size_t width = q4 ? 18 : 34, blocks = count / 32 + (count % 32 != 0);
    if ((!bytes && count) || blocks > length / width ||
        !ml_tensor(arena, out, 1, &count)) return false;
    for (size_t block = 0, i = 0; i < count; ++block) {
        const uint8_t *p = bytes + block * width;
        float scale = ml_half_scale((uint16_t)(p[0] | ((unsigned)p[1] << 8)));
        for (size_t j = 0; j < 32 && i < count; ++j, ++i) {
            int q;
            if (q4) q = ((p[2 + j % 16] >> (j / 16 * 4)) & 15) - 8;
            else q = p[2 + j] < 128 ? p[2 + j] : (int)p[2 + j] - 256;
            out->data[i] = (double)(scale * (float)q);
        }
    }
    return true;
}

void ml_loader_order(size_t *order, size_t count, bool shuffle, uint64_t seed) {
    for (size_t i = 0; i < count; ++i) order[i] = i;
    if (!shuffle) return;
    for (size_t left = count; left > 1; --left) {
        seed = seed * UINT64_C(6364136223846793005) + 1;
        size_t j = (size_t)(seed % left), last = order[left - 1];
        order[left - 1] = order[j];
        order[j] = last;
    }
}

size_t ml_loader_length(size_t sample_count, size_t batch_size) {
    return batch_size ? sample_count / batch_size + (sample_count % batch_size != 0) : 0;
}

static bool ml_sample_tensor(EshkolMlArena arena, EshkolMlTensor *out,
                             const EshkolMlTensor *in, size_t count) {
    size_t inline_dims[8];
    size_t *dims = in->rank <= 8 ? inline_dims : ml_array(arena, in->rank, sizeof(*dims));
    if (!dims) return false;
    memcpy(dims, in->shape, in->rank * sizeof(*dims));
    dims[0] = count;
    return ml_tensor(arena, out, in->rank, dims);
}

bool ml_batch(EshkolMlArena arena, EshkolMlTensor *out, const EshkolMlTensor *in,
              const void *order, size_t start, size_t batch_size) {
    if (!ml_valid_tensor(in) || !order || !batch_size || start >= in->shape[0]) return false;
    size_t remaining = in->shape[0] - start;
    size_t count = batch_size < remaining ? batch_size : remaining;
    if (in->shape[0] > SIZE_MAX / sizeof(size_t) ||
        !ml_sample_tensor(arena, out, in, count)) return false;
    size_t width = in->size / in->shape[0];
    for (size_t i = 0; i < count; ++i) {
        size_t index;
        memcpy(&index, (const unsigned char *)order + (start + i) * sizeof(index),
               sizeof(index));
        if (index >= in->shape[0]) return false;
        memcpy(out->data + i * width, in->data + index * width, width * sizeof(double));
    }
    return true;
}

bool ml_train_test_split(EshkolMlArena arena, EshkolMlTensor *train, EshkolMlTensor *test,
                         const EshkolMlTensor *in, double ratio) {
    if (!ml_valid_tensor(in) || !(ratio >= 0.0 && ratio <= 1.0)) return false;
    size_t count = in->shape[0];
    size_t first = ratio == 1.0 ? count : (size_t)((double)count * ratio);
    if (first > count) first = count;
    if (!ml_sample_tensor(arena, train, in, first) ||
        !ml_sample_tensor(arena, test, in, count - first)) return false;
    memcpy(train->data, in->data, train->size * sizeof(double));
    memcpy(test->data, in->data + train->size, test->size * sizeof(double));
    return true;
}

/* The numeric conv2d lowering already shares this portable loop. */
#include "../../backend/tensor_conv_kernel.h"

static size_t *ml_shape_scratch(EshkolMlArena arena, size_t rank, size_t dims[8]) {
    return rank <= 8 ? dims : ml_array(arena, rank, sizeof(*dims));
}

/* Pooling and convolution use the trailing spatial axes. Conv3d's native
 * lowering processes one volume and emits only the three spatial axes. */
bool ml_window(EshkolMlArena arena, EshkolMlTensor *out, const EshkolMlTensor *in,
                const EshkolMlTensor *kernel, size_t axes, size_t stride,
                size_t pool, int64_t pad, bool maximum) {
    ML_FP_OFF
    if (!ml_valid_tensor(in) || !stride || !axes || axes > 3 || in->rank < axes)
        return false;
    if (kernel && !ml_valid_tensor(kernel)) return false;
    if (!kernel && (!pool || axes != 2)) return false;
    if (kernel && axes == 3 && kernel->rank < 3) return false;

    size_t extent[3], window[3], output[3], spatial, taps, cells;
    const size_t *trailing = in->shape + in->rank - axes;
    for (size_t i = 0; i < axes; ++i) {
        if (!trailing[i] || trailing[i] > INT64_MAX) return false;
        extent[i] = trailing[i];
        window[i] = !kernel ? pool : axes == 1 ? kernel->size :
                    kernel->shape[kernel->rank - axes + i];
        if (window[i] > INT64_MAX) return false;
        int64_t span = (int64_t)extent[i];
        if (pad > (INT64_MAX - span) / 2 || pad < INT64_MIN / 2) return false;
        span += 2 * pad;
        if (span < 0) return false;
        if (span < (int64_t)window[i]) {
            if (axes == 3) return false;
            /* The native pooling and rank-one lowering truncate toward
             * zero. An output of one would read beyond the input. */
            if ((uint64_t)((int64_t)window[i] - span) < stride) return false;
            output[i] = 0;
        } else {
            output[i] = (size_t)((uint64_t)(span - (int64_t)window[i]) / stride + 1);
        }
    }
    if (!ml_size(axes, extent, &spatial) || !ml_size(axes, window, &taps) ||
        !ml_size(axes, output, &cells)) return false;

    size_t rank = axes == 3 ? 3 : in->rank, local[8];
    size_t *dims = ml_shape_scratch(arena, rank, local);
    if (!dims) return false;
    memcpy(dims, in->shape, (rank - axes) * sizeof(*dims));
    memcpy(dims + rank - axes, output, axes * sizeof(*dims));
    if (!ml_tensor(arena, out, rank, dims)) return false;
    if (!out->size) return true;
    size_t batches = axes == 3 ? 1 : in->size / spatial;
    if (!in->size) return false;
    for (size_t b = 0; b < batches; ++b) {
        for (size_t cell = 0; cell < cells; ++cell) {
            size_t coords[3], index = cell;
            for (size_t d = axes; d > 0; --d) {
                coords[d - 1] = (index % output[d - 1]) * stride;
                index /= output[d - 1];
            }
            double sum = maximum ? -INFINITY : 0.0;
            for (size_t tap = 0; tap < taps; ++tap) {
                size_t offset = 0, step = 1, rest = tap;
                bool inside = true;
                for (size_t d = axes; d > 0; --d) {
                    size_t axis = d - 1;
                    int64_t pos = (int64_t)(coords[axis] + rest % window[axis]) - pad;
                    rest /= window[axis];
                    if (pos < 0 || (uint64_t)pos >= extent[axis]) {
                        inside = false;
                        break;
                    }
                    offset += (size_t)pos * step;
                    step *= extent[axis];
                }
                if (inside) {
                    double value = in->data[b * spatial + offset];
                    if (kernel) sum += value * kernel->data[tap];
                    else if (maximum) sum = fmax(sum, value);
                    else sum += value;
                }
            }
            out->data[b * cells + cell] = kernel || maximum ? sum : sum / (double)taps;
        }
    }
    return true;
}

bool ml_conv2d(EshkolMlArena arena, EshkolMlTensor *out, const EshkolMlTensor *in,
                const EshkolMlTensor *kernel, int64_t stride, int64_t pad) {
    if (!ml_valid_tensor(in) || !ml_valid_tensor(kernel) ||
        in->rank < 2 || kernel->rank < 2) return false;
    if (stride <= 0) stride = 1;
    if (pad < 0) pad = 0;
    size_t h = in->shape[in->rank - 2], w = in->shape[in->rank - 1];
    size_t kh = kernel->shape[kernel->rank - 2], kw = kernel->shape[kernel->rank - 1];
    if (!h || !w || !kh || !kw || h > INT64_MAX || w > INT64_MAX ||
        kh > INT64_MAX || kw > INT64_MAX ||
        pad > (INT64_MAX - (int64_t)h) / 2 || pad > (INT64_MAX - (int64_t)w) / 2)
        return false;
    int64_t oh = eshkol_conv_out_dim((int64_t)h, (int64_t)kh, stride, pad);
    int64_t ow = eshkol_conv_out_dim((int64_t)w, (int64_t)kw, stride, pad);
    if (oh <= 0 || ow <= 0 || (uint64_t)oh > SIZE_MAX || (uint64_t)ow > SIZE_MAX)
        return false;
    bool channels = kernel->rank >= 4;
    size_t ic = channels ? kernel->shape[1] : 1, oc = channels ? kernel->shape[0] : 1;
    if (!ic || !oc || (channels && (in->rank < 3 || in->shape[in->rank - 3] != ic)))
        return false;
    if (h > SIZE_MAX / w || ic > SIZE_MAX / (h * w) ||
        kh > SIZE_MAX / kw || ic > SIZE_MAX / (kh * kw) ||
        oc > kernel->size / (ic * kh * kw)) return false;
    size_t rank = in->rank, local[8];
    size_t *dims = ml_shape_scratch(arena, rank, local);
    if (!dims) return false;
    memcpy(dims, in->shape, rank * sizeof(*dims));
    if (channels) dims[rank - 3] = oc;
    dims[rank - 2] = (size_t)oh;
    dims[rank - 1] = (size_t)ow;
    if (!ml_tensor(arena, out, rank, dims)) return false;
    if (out->size)
        eshkol_conv2d_kernel(in->data, (int64_t)(in->size / (ic * h * w)),
                             (int64_t)ic, (int64_t)h, (int64_t)w, kernel->data,
                             (int64_t)oc, (int64_t)kh, (int64_t)kw, stride, pad, out->data);
    return true;
}

bool ml_batch_norm(EshkolMlArena arena, EshkolMlTensor *out, const EshkolMlTensor *in,
                    const EshkolMlTensor *gamma, const EshkolMlTensor *beta,
                    double epsilon, bool axis_given, int64_t axis) {
    ML_FP_OFF
    if (!ml_valid_tensor(in) || !in->size || !ml_valid_tensor(gamma) ||
        !ml_valid_tensor(beta) || gamma->rank != 1 || beta->rank != 1)
        return false;
    size_t len = in->size, inner = 1;
    if (axis_given) {
        if (axis < 0) axis += (int64_t)in->rank;
        if (axis < 0 || (uint64_t)axis >= in->rank) return false;
        len = in->shape[axis];
        for (size_t i = (size_t)axis + 1; i < in->rank; ++i) inner *= in->shape[i];
    }
    if ((gamma->size != 1 && gamma->size != len) || (beta->size != 1 && beta->size != len) ||
        !ml_tensor(arena, out, in->rank, in->shape)) return false;
    for (size_t group = 0; group < in->size / len; ++group) {
        size_t base = (group / inner) * len * inner + group % inner;
        double mean = 0.0, var = 0.0;
        for (size_t k = 0; k < len; ++k) mean += in->data[base + k * inner];
        mean /= (double)len;
        for (size_t k = 0; k < len; ++k) {
            double delta = in->data[base + k * inner] - mean;
            var += delta * delta;
        }
        var /= (double)len;
        double inv_std = 1.0 / sqrt(var + epsilon);
        for (size_t k = 0; k < len; ++k) {
            size_t i = base + k * inner;
            double norm = (in->data[i] - mean) * inv_std;
            out->data[i] = gamma->data[gamma->size == 1 ? 0 : k] * norm +
                           beta->data[beta->size == 1 ? 0 : k];
        }
    }
    return true;
}

bool ml_embedding(EshkolMlArena arena, EshkolMlTensor *out,
                   const EshkolMlTensor *indices, const EshkolMlTensor *weights) {
    if (!ml_valid_tensor(indices) || !ml_valid_tensor(weights) || weights->rank != 2 ||
        indices->rank == SIZE_MAX) return false;
    size_t rank = indices->rank + 1, width = weights->shape[1], local[8];
    size_t *dims = ml_shape_scratch(arena, rank, local);
    if (!dims) return false;
    memcpy(dims, indices->shape, indices->rank * sizeof(*dims));
    dims[rank - 1] = width;
    if (!ml_tensor(arena, out, rank, dims)) return false;
    for (size_t i = 0; i < indices->size; ++i) {
        double index = trunc(indices->data[i]);
        if (!(index >= 0.0 && index < (double)weights->shape[0])) return false;
        memcpy(out->data + i * width, weights->data + (size_t)index * width,
               width * sizeof(double));
    }
    return true;
}

bool ml_causal_mask(EshkolMlArena arena, EshkolMlTensor *out, size_t length) {
    size_t dims[] = {length, length};
    if (!ml_tensor(arena, out, 2, dims)) return false;
    for (size_t i = 0; i < length; ++i)
        for (size_t j = 0; j < length; ++j)
            out->data[i * length + j] = j <= i ? 0.0 : -INFINITY;
    return true;
}

bool ml_padding_mask(EshkolMlArena arena, EshkolMlTensor *out,
                      const EshkolMlTensor *lengths, size_t width) {
    if (!ml_valid_tensor(lengths)) return false;
    size_t dims[] = {lengths->size, 1, width};
    if (!ml_tensor(arena, out, 3, dims)) return false;
    for (size_t i = 0; i < lengths->size; ++i) {
        double count = trunc(lengths->data[i]);
        for (size_t j = 0; j < width; ++j)
            out->data[i * width + j] = (double)j < count ? 0.0 : -INFINITY;
    }
    return true;
}

bool ml_positional_encoding(EshkolMlArena arena, EshkolMlTensor *out, size_t length,
                             size_t width) {
    size_t dims[] = {length, width};
    if (!ml_tensor(arena, out, 2, dims)) return false;
    if (!out->size) return true;
    double exponent_step = -9.210340371976184 / (double)width;
    for (size_t j = 0; j + 1 < width; j += 2) {
        double frequency = exp((double)j * exponent_step);
        for (size_t i = 0; i < length; ++i) {
            double angle = (double)i * frequency;
            out->data[i * width + j] = sin(angle);
            out->data[i * width + j + 1] = cos(angle);
        }
    }
    if (width % 2)
        for (size_t i = 0; i < length; ++i) out->data[i * width + width - 1] = 0.0;
    return true;
}

bool ml_rotary_embedding(EshkolMlArena arena, EshkolMlTensor *out,
                          const EshkolMlTensor *in, const EshkolMlTensor *positions,
                          size_t width) {
    ML_FP_OFF
    if (!ml_valid_tensor(in) || !ml_valid_tensor(positions) ||
        (in->rank != 2 && in->rank != 3) || width != in->shape[in->rank - 1])
        return false;
    size_t seq = in->shape[in->rank - 2];
    if (positions->size < seq || !ml_tensor(arena, out, in->rank, in->shape)) return false;
    if (!out->size) return true;
    double exponent_step = -9.210340371976184 / (double)width;
    for (size_t offset = 0; offset < in->size; offset += width) {
        double pos = positions->data[offset / width % seq];
        for (size_t j = 0; j + 1 < width; j += 2) {
            double angle = pos * exp((double)j * exponent_step);
            double s = sin(angle), c = cos(angle);
            double x = in->data[offset + j], y = in->data[offset + j + 1];
            out->data[offset + j] = x * c - y * s;
            out->data[offset + j + 1] = x * s + y * c;
        }
        if (width % 2) out->data[offset + width - 1] = in->data[offset + width - 1];
    }
    return true;
}

static bool ml_matrix_shape(const EshkolMlTensor *tensor, size_t rows, size_t cols) {
    return ml_valid_tensor(tensor) && tensor->rank == 2 &&
           tensor->shape[0] == rows && tensor->shape[1] == cols;
}

static void ml_project(double *out, const double *in, size_t rows, size_t width,
                       const double *weights, size_t columns, const double *bias) {
    ML_FP_OFF
    for (size_t row = 0; row < rows; ++row) {
        for (size_t col = 0; col < columns; ++col) {
            double sum = 0.0;
            for (size_t d = 0; d < width; ++d)
                sum += in[row * width + d] * weights[d * columns + col];
            out[row * columns + col] = bias ? sum + bias[col] : sum;
        }
    }
}

bool ml_feed_forward(EshkolMlArena arena, EshkolMlTensor *out, const EshkolMlTensor *in,
                      const EshkolMlTensor *w1, const EshkolMlTensor *b1,
                      const EshkolMlTensor *w2, const EshkolMlTensor *b2) {
    ML_FP_OFF
    if (!ml_valid_tensor(in) || (in->rank != 2 && in->rank != 3) ||
        !ml_valid_tensor(b1) || !ml_valid_tensor(b2) || b1->rank != 1 || b2->rank != 1)
        return false;
    size_t width = in->shape[in->rank - 1], hidden = b1->size;
    if (!width || b2->size != width || !ml_matrix_shape(w1, width, hidden) ||
        !ml_matrix_shape(w2, hidden, width) ||
        !ml_tensor(arena, out, in->rank, in->shape)) return false;

    double *scratch = ml_array(arena, hidden, sizeof(*scratch));
    if (!scratch) return false;
    for (size_t offset = 0; offset < in->size; offset += width) {
        ml_project(scratch, in->data + offset, 1, width, w1->data, hidden, b1->data);
        for (size_t i = 0; i < hidden; ++i) {
            double x = scratch[i];
            double arg = 0.7978845608028654 * (x + 0.044715 * (x * (x * x)));
            double e = exp(2.0 * arg);
            scratch[i] = 0.5 * (x * (1.0 + (e - 1.0) / (e + 1.0)));
        }
        ml_project(out->data + offset, scratch, 1, hidden, w2->data, width, b2->data);
    }
    return true;
}

bool ml_multi_head_attention(EshkolMlArena arena, EshkolMlTensor *out,
                               const EshkolMlTensor *query, const EshkolMlTensor *key,
                               const EshkolMlTensor *value, size_t heads,
                               const EshkolMlTensor *wq, const EshkolMlTensor *wk,
                               const EshkolMlTensor *wv, const EshkolMlTensor *wo,
                               const EshkolMlTensor *mask) {
    ML_FP_OFF
    if (!heads || !ml_valid_tensor(query) || !ml_valid_tensor(key) || !ml_valid_tensor(value))
        return false;
    size_t rank = query->rank;
    if ((rank != 2 && rank != 3) || key->rank != rank || value->rank != rank) return false;
    size_t batches = rank == 3 ? query->shape[0] : 1;
    size_t nq = query->shape[rank - 2], nk = key->shape[rank - 2];
    size_t width = query->shape[rank - 1];
    if (!width || !nk || width % heads || key->shape[rank - 1] != width ||
        value->shape[rank - 1] != width || value->shape[rank - 2] != nk ||
        (rank == 3 && (key->shape[0] != batches || value->shape[0] != batches)) ||
        !ml_matrix_shape(wq, width, width) || !ml_matrix_shape(wk, width, width) ||
        !ml_matrix_shape(wv, width, width) || !ml_matrix_shape(wo, width, width)) return false;
    if (mask) {
        if (!ml_valid_tensor(mask) || (mask->rank != 2 && mask->rank != 3) ||
            (mask->rank == 2 && (mask->shape[0] != nq || mask->shape[1] != nk)) ||
            (mask->rank == 3 && (mask->shape[0] != batches ||
                                  mask->shape[1] != 1 || mask->shape[2] != nk))) return false;
    }
    if (!ml_tensor(arena, out, rank, query->shape)) return false;
    if (!out->size) return true;

    double *q = ml_array(arena, width, sizeof(*q));
    double *k = ml_array(arena, nk * width, sizeof(*k));
    double *v = ml_array(arena, nk * width, sizeof(*v));
    double *scores = ml_array(arena, nk, sizeof(*scores));
    double *joined = ml_array(arena, width, sizeof(*joined));
    if (!q || !k || !v || !scores || !joined) return false;
    size_t head_width = width / heads;
    double scale = sqrt((double)head_width);
    for (size_t batch = 0; batch < batches; ++batch) {
        ml_project(k, key->data + batch * nk * width, nk, width, wk->data, width, NULL);
        ml_project(v, value->data + batch * nk * width, nk, width, wv->data, width, NULL);
        for (size_t row = 0; row < nq; ++row) {
            size_t offset = (batch * nq + row) * width;
            ml_project(q, query->data + offset, 1, width, wq->data, width, NULL);
            const double *add = mask ? mask->data + (mask->rank == 3 ? batch : row) * nk : NULL;
            for (size_t head = 0; head < width; head += head_width) {
                const double *q_head = q + head;
                for (size_t s = 0; s < nk; ++s) {
                    const double *k_head = k + s * width + head;
                    double score = 0.0;
                    for (size_t d = 0; d < head_width; ++d)
                        score += q_head[d] * k_head[d];
                    scores[s] = score / scale;
                    if (add) scores[s] += add[s];
                }
                double maximum = scores[0];
                for (size_t s = 1; s < nk; ++s) if (scores[s] > maximum) maximum = scores[s];
                double sum = 0.0;
                for (size_t s = 0; s < nk; ++s) {
                    scores[s] = exp(scores[s] - maximum);
                    sum += scores[s];
                }
                for (size_t s = 0; s < nk; ++s) scores[s] /= sum;
                double *j_head = joined + head;
                memset(j_head, 0, head_width * sizeof(*j_head));
                for (size_t s = 0; s < nk; ++s) {
                    const double w = scores[s];
                    const double *v_head = v + s * width + head;
                    for (size_t d = 0; d < head_width; ++d)
                        j_head[d] += w * v_head[d];
                }
            }
            ml_project(out->data + offset, joined, 1, width, wo->data, width, NULL);
        }
    }
    return true;
}

#undef ML_FP_OFF
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif
#if defined(__EMSCRIPTEN__) && defined(__clang__)
#pragma clang attribute pop
#endif
#endif
