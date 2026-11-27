/* Direct C11 exercises for the portable Wave 2B kernels. */
#include <assert.h>
#include <stdalign.h>
#include <stdio.h>

#include "../../lib/core/kernels/kernels_ml.c"

typedef struct {
    alignas(max_align_t) unsigned char bytes[16384];
    size_t used;
} TestArena;

static void *test_alloc(void *ctx, size_t bytes) {
    TestArena *a = ctx;
    size_t aligned = (a->used + alignof(max_align_t) - 1) / alignof(max_align_t) *
                     alignof(max_align_t);
    if (bytes > sizeof(a->bytes) - aligned) return NULL;
    a->used = aligned + bytes;
    return a->bytes + aligned;
}

static EshkolMlArena arena_for(TestArena *mem) {
    return (EshkolMlArena){ .alloc = test_alloc, .ctx = mem };
}

static EshkolMlTensor view(size_t rank, const size_t *shape, size_t size, double *data) {
    return (EshkolMlTensor){ .rank = rank, .size = size, .shape = shape, .data = data };
}

static void near(double actual, double expected) {
    assert(fabs(actual - expected) <= 2e-13 * fmax(1.0, fabs(expected)));
}

static double deterministic_random(void *ctx) {
    const double **sample = ctx;
    return *(*sample)++;
}

static void test_activation_and_random(void) {
    TestArena mem = {0};
    EshkolMlArena arena = arena_for(&mem);
    EshkolMlTensor data = view(1, (size_t[]){3}, 3, (double[]){-2.0, 0.0, 2.0});
    EshkolMlTensor out;
    assert(ml_activation(arena, &out, &data, ML_GELU, 0.0, false));
    near(out.data[0], -0.04540230591222494);
    near(out.data[2], 1.954597694087775);
    near(ml_activate(ML_CELU, -1.0, 2.0, false), -0.7869386805747332);
    near(ml_activate(ML_ELU, -1.0, 2.0, false), -1.2642411176571153);
    near(ml_activate(ML_LEAKY_RELU, -1.0, 0.01, false), -0.01);
    near(ml_activate(ML_MISH, -1.0, 0.0, false), -0.3034014613741089);
    near(ml_activate(ML_SELU, -1.0, 0.0, false), -1.1113307378125625);
    near(ml_activate(ML_SILU, 2.0, 0.0, false), 1.7615941559557646);
    near(ml_activate(ML_SWISH, 2.0, 0.5, false), 1.4621171572600098);
    near(ml_activate(ML_SOFTPLUS, 0.0, 2.0, false), log(2.0) / 2.0);
    assert(ml_activate(ML_SOFTPLUS, 1000.0, 1.0, true) == 1000.0);
    assert(ml_activate(ML_HARD_SIGMOID, -4.0, 0.0, true) == 0.0);
    assert(signbit(ml_activate(ML_HARD_SWISH, -4.0, 0.0, true)));

    const double dropout[] = {0.1, 0.7, 0.25};
    const double *rng = dropout;
    assert(ml_dropout(arena, &out, &data, 0.25, deterministic_random, &rng));
    assert(out.data[0] == 0.0 && out.data[1] == 0.0);
    near(out.data[2], 8.0 / 3.0);
    assert(rng == dropout + 3);

    EshkolMlTensor weights = view(1, (size_t[]){1}, 1, (double[]){0.0});
    for (int kind = ML_KAIMING_NORMAL; kind <= ML_LECUN_NORMAL; ++kind) {
        rng = (const double[]){0.25, 0.5};
        assert(ml_initialize((EshkolMlInit)kind, &weights, 2.0, 2.0,
                             deterministic_random, &rng));
        bool uniform = kind == ML_KAIMING_UNIFORM || kind == ML_GLOROT_UNIFORM;
        double fan = kind == ML_GLOROT_UNIFORM || kind == ML_GLOROT_NORMAL ? 4.0 : 2.0;
        near(weights.data[0], uniform ? -0.5 * sqrt(6.0 / fan) :
             -sqrt(-2.0 * log(0.25)) * sqrt((kind == ML_LECUN_NORMAL ? 1.0 : 2.0) / fan));
    }
}

static void test_losses(void) {
    size_t dims[] = {2};
    EshkolMlTensor a = view(1, dims, 2, (double[]){0.8, 0.2});
    EshkolMlTensor b = view(1, dims, 2, (double[]){1.0, 0.0});
    EshkolMlTensor c = view(1, dims, 2, (double[]){-1.0, 0.0});
    EshkolMlTensor index = view(1, (size_t[]){1}, 1, (double[]){0.0});
    const double expected[] = {
        -log(0.8), 0.04, 1.0 - 0.8 / sqrt(0.68), 0.05493074789602201,
        0.6, 0.02, 0.8 * log(0.8) + 0.2 * (log(0.2) - log(1e-10)),
        log(1.0 + exp(-0.6)) + 0.03,
        0.2, 0.04, 0.02, 0.0
    };
    for (int kind = ML_BCE; kind <= ML_TRIPLET; ++kind) {
        double loss;
        double label = kind == ML_CONTRASTIVE ? 0.0 : kind == ML_LABEL_SMOOTHING ? 2.0 : 1.0;
        double option = kind == ML_FOCAL ? 2.0 : kind == ML_LABEL_SMOOTHING ? 0.1 : 1.0;
        assert(ml_loss((EshkolMlLoss)kind, &a, &b, &c, label, option, &loss));
        near(loss, expected[kind]);
    }
    double loss;
    assert(ml_loss(ML_FOCAL, &a, &index, NULL, 0, 2.0, &loss));
    near(loss, expected[ML_FOCAL]);
    index.data[0] = 0.5;
    assert(!ml_loss(ML_FOCAL, &a, &index, NULL, 0, 2.0, &loss));
    assert(!ml_loss(ML_MSE, &a, &index, NULL, 0, 0, &loss));
    a.data[0] = NAN;
    assert(ml_loss(ML_MSE, &a, &b, NULL, 0, 0, &loss) && isnan(loss));
}

static void test_training(void) {
    size_t dims[] = {2};
    EshkolMlTensor p = view(1, dims, 2, (double[]){1, 2});
    EshkolMlTensor g = view(1, dims, 2, (double[]){3, 4});
    EshkolMlTensor m = view(1, dims, 2, (double[]){0, 0});
    EshkolMlTensor v = view(1, dims, 2, (double[]){0, 0});
    assert(ml_grad_healthy(&g));
    near(ml_clip_grad(&g, 1.0), 5.0);
    near(g.data[0], 0.6);
    near(g.data[1], 0.8);
    assert(ml_optimize(ML_SGD, &p, &g, &m, NULL, (EshkolMlUpdate){.rate = 1, .first = 0.5}));
    near(m.data[0], 0.6);
    near(p.data[1], 1.2);
    EshkolMlUpdate opt = {.rate = 0.1, .first = 0.9, .second = 0.999,
                          .epsilon = 1e-8, .decay = 0.01, .step = 1};
    ml_zero_grad(&m);
    assert(ml_optimize(ML_ADAM, &p, &g, &m, &v, opt));
    near(m.data[0], 0.06);
    near(v.data[0], 0.00036);
    near(p.data[0], 0.4 - 0.1 * (0.6 / (0.6 + 1e-8)));
    assert(ml_optimize(ML_ADAMW, &p, &g, &m, &v, opt));
    near(m.data[0], 0.114);
    near(v.data[0], 0.00071964);
    ml_zero_grad(&v);
    assert(ml_optimize(ML_ADAGRAD, &p, &g, &v, NULL, opt));
    near(v.data[0], 0.36);
    assert(ml_optimize(ML_RMSPROP, &p, &g, &v, NULL, opt));
    near(v.data[0], 0.36);
    EshkolMlTensor short_state = view(1, (size_t[]){1}, 1, (double[]){0.0});
    double original = p.data[0];
    assert(!ml_optimize(ML_ADAM, &p, &g, &short_state, &v, opt) && p.data[0] == original);
    g.data[0] = INFINITY;
    assert(!ml_grad_healthy(&g));
    ml_zero_grad(&g);
    assert(g.data[0] == 0.0 && g.data[1] == 0.0);
    near(ml_schedule(ML_COSINE_LR, 1, 0, 1, 2), 0.5);
    near(ml_schedule(ML_EXPONENTIAL_LR, 1, 0.5, 2, 0), 0.25);
    near(ml_schedule(ML_LINEAR_LR, 1, 1, 4, 0), 0.25);
    near(ml_schedule(ML_STEP_LR, 1, 0.5, 7, 2), 0.125);
}

static void test_layers(void) {
    TestArena mem = {0};
    EshkolMlArena arena = arena_for(&mem);
    EshkolMlTensor in = view(2, (size_t[]){2, 2}, 4, (double[]){1, 2, 3, 4});
    EshkolMlTensor weight = view(2, (size_t[]){2, 2}, 4, (double[]){1, 0, 0, 1});
    EshkolMlTensor bias = view(1, (size_t[]){2}, 2, (double[]){0, 0});
    EshkolMlTensor gamma = view(1, (size_t[]){1}, 1, (double[]){1});
    EshkolMlTensor out;
    assert(ml_window(arena, &out, &in, NULL, 2, 1, 2, 0, true) && out.data[0] == 4);
    assert(ml_window(arena, &out, &in, NULL, 2, 1, 2, 0, false) && out.data[0] == 2.5);
    assert(!ml_window(arena, &out, &in, NULL, 2, 0, 2, 0, true));
    assert(ml_window(arena, &out, &in, &bias, 1, 1, 0, 0, false) && out.size == 2);
    assert(ml_conv2d(arena, &out, &in, &weight, 1, 0) && out.data[0] == 5);
    assert(ml_conv2d(arena, &out, &in, &weight, 1, 1) && out.size == 9);
    assert(!ml_conv2d(arena, &out, &in, &weight, 1, INT64_MAX));
    EshkolMlTensor channel_in = view(3, (size_t[]){2, 1, 1}, 2, (double[]){2, 3});
    EshkolMlTensor channel_weight = view(4, (size_t[]){1, 2, 1, 1}, 2, (double[]){4, 5});
    assert(ml_conv2d(arena, &out, &channel_in, &channel_weight, 1, 0));
    assert(out.rank == 3 && out.shape[0] == 1 && out.data[0] == 23);

    EshkolMlTensor unit = view(3, (size_t[]){1, 1, 1}, 1, (double[]){2});
    assert(ml_window(arena, &out, &unit, &unit, 3, 1, 0, 1, false));
    assert(out.size == 27 && out.data[13] == 4 && out.data[0] == 0);
    assert(ml_batch_norm(arena, &out, &in, &gamma, &bias, 1e-5, true, 0));
    near(out.data[0], -1 / sqrt(1.0 + 1e-5));
    near(out.data[3], 1 / sqrt(1.0 + 1e-5));
    assert(!ml_batch_norm(arena, &out, &in, &gamma, &bias, 1e-5, false, 0));

    EshkolMlTensor idx = view(1, (size_t[]){2}, 2, (double[]){1, 0});
    assert(ml_embedding(arena, &out, &idx, &in));
    assert(out.data[0] == 3 && out.data[3] == 2);
    idx.data[0] = -INFINITY;
    assert(!ml_embedding(arena, &out, &idx, &in));

    assert(ml_feed_forward(arena, &out, &in, &weight, &bias, &weight, &bias));
    near(out.data[1], 1.954597694087775);
    EshkolMlTensor mask;
    assert(ml_causal_mask(arena, &mask, 2) && mask.data[1] == -INFINITY);
    assert(ml_multi_head_attention(arena, &out, &in, &in, &in, 2,
                                    &weight, &weight, &weight, &weight, &mask));
    near(out.data[0], 1);
    near(out.data[1], 2);
    assert(!ml_multi_head_attention(arena, &out, &in, &in, &in, 3,
                                     &weight, &weight, &weight, &weight, &mask));
    idx.data[0] = 1;
    idx.data[1] = 2;
    assert(ml_padding_mask(arena, &mask, &idx, 2));
    assert(mask.rank == 3 && mask.shape[1] == 1 && mask.data[1] == -INFINITY);
    assert(ml_positional_encoding(arena, &out, 2, 3));
    near(out.data[3], sin(1.0));
    assert(out.data[5] == 0.0);
    idx.data[0] = 0;
    idx.data[1] = 1;
    assert(ml_rotary_embedding(arena, &out, &in, &idx, 2));
    near(out.data[2], 3.0 * cos(1.0) - 4.0 * sin(1.0));
}

static void test_dequant_and_data(void) {
    TestArena mem = {0};
    EshkolMlArena arena = arena_for(&mem);
    EshkolMlTensor out, other;
    uint8_t q4[36] = {0, 60, 249};
    q4[19] = 188;
    q4[20] = 7;
    assert(!ml_dequant(arena, &out, q4, 17, 1, true));
    assert(ml_dequant(arena, &out, q4, sizeof(q4), 33, true));
    assert(out.data[0] == 1 && out.data[16] == 7 && out.data[32] == 1);
    uint8_t q8[34] = {1, 128, 254, 3};
    assert(ml_dequant(arena, &out, q8, sizeof(q8), 2, false));
    assert(out.data[0] == 0x1p-23 && out.data[1] == -3 * 0x1p-24);

    EshkolMlTensor data = view(2, (size_t[]){3, 2}, 6, (double[]){1, 2, 3, 4, 5, 6});
    size_t order[3];
    ml_loader_order(order, 3, false, 42);
    assert(ml_loader_length(3, 2) == 2);
    assert(ml_batch(arena, &out, &data, order, 0, 2) && out.size == 4 && out.data[3] == 4);
    assert(ml_batch(arena, &out, &data, order, 2, 2) && out.size == 2 && out.data[1] == 6);
    assert(!ml_batch(arena, &out, &data, order, 3, 2));
    ml_loader_order(order, 3, true, 42);
    assert(order[0] == 1 && order[1] == 0 && order[2] == 2);
    order[0] = SIZE_MAX;
    assert(!ml_batch(arena, &out, &data, order, 0, 2));
    assert(ml_train_test_split(arena, &out, &other, &data, 0.67));
    assert(out.shape[0] == 2 && other.shape[0] == 1 && other.data[1] == 6);
    assert(ml_train_test_split(arena, &out, &other, &data, 1.0) && other.size == 0);
    assert(!ml_train_test_split(arena, &out, &other, &data, NAN));

    assert(!ml_tensor(arena, &out, 2, (size_t[]){SIZE_MAX, 2}));
    EshkolMlArena limited = { .alloc = test_alloc, .ctx = &mem, .max_elements = 2,
                             .limit_elements = true };
    assert(!ml_tensor(limited, &out, 1, (size_t[]){3}));
    size_t rank9[] = {1, 1, 1, 1, 1, 1, 1, 1, 2};
    assert(ml_tensor(arena, &out, 9, rank9) && out.rank == 9 && out.size == 2);
    assert(!ml_tensor((EshkolMlArena){0}, &out, 1, (size_t[]){1}));
}

int main(void) {
    test_activation_and_random();
    test_losses();
    test_training();
    test_layers();
    test_dequant_and_data();
    puts("Wave 2B: all portable kernel checks passed");
    return 0;
}
