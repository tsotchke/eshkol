/* VM stack adapter for the portable ADR-0064 ML kernels.
 * Copyright (C) Tsotchke Corporation. MIT License. */
#ifndef ESHKOL_VM_ML_EXT_C_INCLUDED
#define ESHKOL_VM_ML_EXT_C_INCLUDED

#include "../core/kernels/kernels_ml.c"

/* Compile these small dispatch targets for size when embedded in WASM. */
#if defined(__EMSCRIPTEN__) && defined(__clang__)
#pragma clang attribute push(__attribute__((minsize)), apply_to = function)
#endif

enum {
    VM_ML_CELU = 2550,
    VM_ML_ELU,
    VM_ML_GELU,
    VM_ML_HARD_SIGMOID,
    VM_ML_HARD_SWISH,
    VM_ML_LEAKY_RELU,
    VM_ML_MISH,
    VM_ML_SELU,
    VM_ML_SILU,
    VM_ML_SOFTPLUS,
    VM_ML_SWISH,
    VM_ML_BCE,
    VM_ML_BINARY_CROSS_ENTROPY,
    VM_ML_CONTRASTIVE,
    VM_ML_COSINE_EMBEDDING,
    VM_ML_FOCAL,
    VM_ML_HINGE,
    VM_ML_HUBER,
    VM_ML_KL,
    VM_ML_LABEL_SMOOTHING,
    VM_ML_MAE,
    VM_ML_MSE,
    VM_ML_SMOOTH_L1,
    VM_ML_TRIPLET,
    VM_ML_AVG_POOL2D,
    VM_ML_MAX_POOL2D,
    VM_ML_BATCH_NORM,
    VM_ML_CONV1D,
    VM_ML_CONV2D,
    VM_ML_CONV3D,
    VM_ML_DROPOUT,
    VM_ML_EMBEDDING,
    VM_ML_FEED_FORWARD,
    VM_ML_ATTENTION,
    VM_ML_CAUSAL_MASK,
    VM_ML_PADDING_MASK,
    VM_ML_POSITIONAL,
    VM_ML_ROTARY,
    VM_ML_DEQUANT_Q4,
    VM_ML_DEQUANT_Q8,
    VM_ML_KAIMING_NORMAL,
    VM_ML_KAIMING_UNIFORM,
    VM_ML_GLOROT_NORMAL,
    VM_ML_GLOROT_UNIFORM,
    VM_ML_LECUN_NORMAL,
    VM_ML_GRAD_HEALTH,
    VM_ML_CLIP_GRAD,
    VM_ML_ZERO_GRAD,
    VM_ML_SGD,
    VM_ML_ADAM,
    VM_ML_ADAMW,
    VM_ML_ADAGRAD,
    VM_ML_RMSPROP,
    VM_ML_COSINE_LR,
    VM_ML_EXPONENTIAL_LR,
    VM_ML_LINEAR_LR,
    VM_ML_STEP_LR,
    VM_ML_MAKE_LOADER,
    VM_ML_LOADER_HAS_NEXT,
    VM_ML_LOADER_LENGTH,
    VM_ML_LOADER_NEXT,
    VM_ML_LOADER_RESET,
    VM_ML_LOADER_RESET_BANG,
    VM_ML_SPLIT,
    VM_ML_FID_END
};

typedef struct {
    const char *name, *operands, *arity_error;
    int minimum;
} VmMlSpec;

/* Operand classes: A scalar or tensor, T tensor, M mutable tensor,
 * N numeric, I integer, P affine parameter, B bytevector, L loader.
 * F passes the original Value through for optional flags. */
static const VmMlSpec vm_ml_specs[] = {
    {"celu", "AN", "celu requires 1 to 2 arguments\n", 1},
    {"elu", "AN", "elu requires 1 to 2 arguments\n", 1},
    {"gelu", "A", NULL, 1},
    {"hard-sigmoid", "A", NULL, 1},
    {"hard-swish", "A", NULL, 1},
    {"leaky-relu", "AN", "leaky-relu requires 1 to 2 arguments\n", 1},
    {"mish", "A", NULL, 1},
    {"selu", "A", NULL, 1},
    {"silu", "A", NULL, 1},
    {"softplus", "AN", "softplus requires 1 to 2 arguments\n", 1},
    {"swish", "AN", "swish requires 1 to 2 arguments\n", 1},
    {"bce-loss", "TT", NULL, 2},
    {"binary-cross-entropy-loss", "TT", NULL, 2},
    {"contrastive-loss", "TTNN", "contrastive-loss requires 3 to 4 arguments\n", 3},
    {"cosine-embedding-loss", "TTNN", "cosine-embedding-loss requires 3 to 4 arguments\n", 3},
    {"focal-loss", "TTN", "focal-loss requires 2 to 3 arguments\n", 2},
    {"hinge-loss", "TT", NULL, 2},
    {"huber-loss", "TTN", "huber-loss requires 2 to 3 arguments\n", 2},
    {"kl-div-loss", "TT", NULL, 2},
    {"label-smoothing-loss", "TTNN", "label-smoothing-loss requires 3 to 4 arguments\n", 3},
    {"mae-loss", "TT", NULL, 2},
    {"mse-loss", "TT", NULL, 2},
    {"smooth-l1-loss", "TTN", "smooth-l1-loss requires 2 to 3 arguments\n", 2},
    {"triplet-loss", "TTTN", "triplet-loss requires 3 to 4 arguments\n", 3},
    {"avg-pool2d", "TII", NULL, 3},
    {"max-pool2d", "TII", NULL, 3},
    {"batch-norm", "TPPNI", "batch-norm requires 4 to 5 arguments\n", 4},
    {"conv1d", "TTI", NULL, 3},
    {"conv2d", "TTII", "conv2d requires 3 to 4 arguments\n", 3},
    {"conv3d", "TTII", "conv3d requires 2 to 4 arguments\n", 2},
    {"dropout", "TN", NULL, 2},
    {"embedding", "TT", NULL, 2},
    {"feed-forward", "TTTTT", NULL, 5},
    {"multi-head-attention", "TTTITTTTT", "multi-head-attention requires 8 to 9 arguments\n", 8},
    {"causal-mask", "I", NULL, 1},
    {"padding-mask", "TI", NULL, 2},
    {"positional-encoding", "II", NULL, 2},
    {"rotary-embedding", "TTI", NULL, 3},
    {"dequant-q4_0", "BI", NULL, 2},
    {"dequant-q8_0", "BI", NULL, 2},
    {"kaiming-normal!", "MN", NULL, 2},
    {"kaiming-uniform!", "MN", NULL, 2},
    {"xavier-normal!", "MNN", NULL, 3},
    {"xavier-uniform!", "MNN", NULL, 3},
    {"lecun-normal!", "MN", NULL, 2},
    {"check-grad-health", "T", NULL, 1},
    {"clip-grad-norm!", "MN", NULL, 2},
    {"zero-grad!", "M", NULL, 1},
    {"sgd-step", "MTNNM", "sgd-step requires 3 to 5 arguments\n", 3},
    {"adam-step", "MTNMMINNN", "adam-step requires 6 to 9 arguments\n", 6},
    {"adamw-step", "MTNMMINNNN", "adamw-step requires 6 to 10 arguments\n", 6},
    {"adagrad-step", "MTNMN", "adagrad-step requires 4 to 5 arguments\n", 4},
    {"rmsprop-step", "MTNMNN", "rmsprop-step requires 4 to 6 arguments\n", 4},
    {"cosine-annealing-lr", "NNNN", NULL, 4},
    {"exponential-decay-lr", "NNN", NULL, 3},
    {"linear-warmup-lr", "NNN", NULL, 3},
    {"step-decay-lr", "NNNN", NULL, 4},
    {"make-dataloader", "TIF", "make-dataloader requires 2 to 3 arguments\n", 2},
    {"dataloader-has-next?", "L", NULL, 1},
    {"dataloader-length", "L", NULL, 1},
    {"dataloader-next", "L", NULL, 1},
    {"dataloader-reset", "L", NULL, 1},
    {"dataloader-reset!", "L", NULL, 1},
    {"train-test-split", "TNF", "train-test-split requires 2 to 3 arguments\n", 2},
};

_Static_assert(sizeof(vm_ml_specs) / sizeof(vm_ml_specs[0]) == VM_ML_FID_END - VM_ML_CELU,
               "ML dispatch table must match its call IDs");

enum { VM_ML_MAX_ARGS = 10, VM_ML_LOADER_FIELDS = 5 };
enum { VM_ML_TOKEN, VM_ML_SOURCE, VM_ML_BATCH, VM_ML_CURSOR, VM_ML_ORDER };

typedef struct {
    Value value;
    VmTensor *carrier;
    EshkolMlTensor tensor;
    double number;
    int64_t integer;
} VmMlArg;

static void *vm_ml_alloc(void *ctx, size_t bytes) {
    return vm_alloc(ctx, bytes);
}

static double vm_ml_random(void *ctx) {
    VM *vm = (VM *)ctx;
    return vm_host_prng_uniform(vm_host_random_state(vm));
}

static bool vm_ml_unbox_tensor(VM *vm, EshkolMlArena arena, VmMlArg *arg, const char *name) {
    VmTensor *t = vm_tensor_operand(vm, arg->value, name);
    if (!t || t->n_dims <= 0 || t->total < 0 || (uint64_t)t->total > SIZE_MAX) return false;

    EshkolMlTensor *out = &arg->tensor;
    size_t rank = (size_t)t->n_dims;
    size_t *dims = ml_shape_scratch(arena, rank, out->inline_shape);
    if (!dims) return false;
    for (size_t d = 0; d < rank; ++d) {
        if (t->shape[d] < 0 || (uint64_t)t->shape[d] > SIZE_MAX) return false;
        dims[d] = (size_t)t->shape[d];
    }
    out->rank = rank;
    out->size = (size_t)t->total;
    out->shape = dims;
    out->data = t->data;
    arg->carrier = t;
    return ml_valid_tensor(out);
}

static bool vm_ml_read_arg(VM *vm, EshkolMlArena arena, VmMlArg *arg,
                           char kind, const char *name) {
    if (kind == 'F' || kind == 'B' || kind == 'L') return true;
    if (kind == 'M' && arg->value.type != VAL_TENSOR) return false;
    if (kind == 'I') {
        if (arg->value.type != VAL_INT) return false;
        arg->integer = arg->value.as.i;
        return true;
    }
    if (kind == 'N' || ((kind == 'A' || kind == 'P') && vm_tag_is_real(arg->value))) {
        if (!vm_tag_is_real(arg->value)) return false;
        arg->number = as_number_vm(vm, arg->value);
        if (kind == 'P') {
            EshkolMlTensor *t = &arg->tensor;
            t->rank = t->size = t->inline_shape[0] = 1;
            t->shape = t->inline_shape;
            t->data = &arg->number;
        }
        return true;
    }
    return vm_ml_unbox_tensor(vm, arena, arg, name);
}

static bool vm_ml_wrap(VM *vm, HeapType type, ValType tag, void *payload, Value *out) {
    int32_t slot = heap_alloc(&vm->heap);
    if (slot < 0) return false;
    HeapObject *obj = vm->heap.objects[slot];
    obj->type = type;
    heap_note_object_type(&vm->heap, slot, type);
    obj->opaque.ptr = payload;
    *out = (Value){ .type = tag, .as.ptr = slot };
    return true;
}

/* Publish the kernel's OALR buffer directly; there is no second data copy.
 * The regular VM tensor carrier keeps shape and payload visible to evacuation. */
static bool vm_ml_box(VM *vm, const EshkolMlTensor *in, Value *out) {
    if (in->rank > INT_MAX || in->size > INT64_MAX) return false;
    VmRegionStack *regions = &vm->heap.regions;
    VmTensor *t = vm_alloc_object(regions, VM_SUBTYPE_TENSOR, sizeof(*t));
    if (!t || !vm_tensor_bind_dims(regions, t, (int)in->rank)) return false;
    for (size_t d = 0; d < in->rank; ++d) {
        if (in->shape[d] > INT64_MAX) return false;
        t->shape[d] = (int64_t)in->shape[d];
    }
    t->total = vm_tensor_compute_strides(t->shape, t->n_dims, t->strides);
    if (t->total < 0 || (uint64_t)t->total != in->size) return false;
    t->data = in->data;
    t->owns_data = 1;
    t->dtype = VM_TENSOR_DTYPE_F64;
    t->dual_data = NULL;
    return vm_ml_wrap(vm, HEAP_TENSOR, VAL_TENSOR, t, out);
}

static bool vm_ml_make_loader(VM *vm, const VmMlArg *source, int64_t batch_size,
                              Value flag, Value *out) {
    size_t samples = source->tensor.shape[0];
    if (batch_size <= 0 || (uint64_t)batch_size > SIZE_MAX ||
        samples > INT_MAX / sizeof(size_t)) return false;
    VmBytevector *indices = vm_bv_alloc(&vm->heap.regions, (int)(samples * sizeof(size_t)));
    if (!indices) return false;
    bool shuffle = flag.type == VAL_BOOL && flag.as.b;
    /* Native seeds its shuffle from a tensor address. Use the seeded VM
     * stream for a reproducible seed while retaining the permutation loop. */
    uint64_t seed = shuffle ? (uint64_t)(vm_ml_random(vm) * 0x1p48) : 0;
    ml_loader_order((size_t *)indices->data, samples, shuffle, seed);
    Value args[] = { { .type = VAL_VOID }, source->value, INT_VAL(batch_size),
                     INT_VAL(0), NIL_VAL };
    if (source->value.type != VAL_TENSOR &&
        !vm_ml_wrap(vm, HEAP_TENSOR, VAL_TENSOR, source->carrier, &args[VM_ML_SOURCE]))
        return false;
    if (!vm_ml_wrap(vm, HEAP_BYTEVECTOR, VAL_BYTEVECTOR, indices, &args[VM_ML_ORDER]))
        return false;
    *out = vm_make_value_vector(vm, args, VM_ML_LOADER_FIELDS);
    return out->type == VAL_VECTOR;
}

static bool vm_ml_loader(VM *vm, EshkolMlArena arena, int fid, Value input, Value *out) {
    if (input.type != VAL_VECTOR || !is_valid_heap_ptr(vm, input.as.ptr)) return false;
    HeapObject *obj = vm->heap.objects[input.as.ptr];
    if (obj->type != HEAP_VECTOR || !obj->opaque.ptr) return false;
    VmVector *vec = obj->opaque.ptr;
    if (vec->len != VM_ML_LOADER_FIELDS || !vec->items) return false;

    Value *items = vec->items;
    if (items[VM_ML_TOKEN].type != VAL_VOID || items[VM_ML_SOURCE].type != VAL_TENSOR ||
        items[VM_ML_BATCH].type != VAL_INT || items[VM_ML_CURSOR].type != VAL_INT)
        return false;
    int64_t batch = items[VM_ML_BATCH].as.i, cursor = items[VM_ML_CURSOR].as.i;
    if (batch <= 0 || (uint64_t)batch > SIZE_MAX || cursor < 0) return false;
    VmMlArg source = { .value = items[VM_ML_SOURCE] };
    if (!vm_ml_unbox_tensor(vm, arena, &source, "dataloader")) return false;
    size_t samples = source.tensor.shape[0];
    VmBytevector *indices = vm_value_as_bytevector(vm, items[VM_ML_ORDER]);
    if (!indices || samples > INT_MAX / sizeof(size_t) ||
        indices->len != (int)(samples * sizeof(size_t)) || (uint64_t)cursor > samples)
        return false;

    switch (fid) {
    case VM_ML_LOADER_HAS_NEXT:
        *out = BOOL_VAL((uint64_t)cursor < samples);
        return true;
    case VM_ML_LOADER_LENGTH:
        *out = INT_VAL((int64_t)ml_loader_length(samples, (size_t)batch));
        return true;
    case VM_ML_LOADER_RESET: case VM_ML_LOADER_RESET_BANG:
        items[VM_ML_CURSOR] = INT_VAL(0);
        *out = input;
        return true;
    case VM_ML_LOADER_NEXT: {
        if ((uint64_t)cursor == samples) {
            *out = NIL_VAL;
            return true;
        }
        EshkolMlTensor result;
        if (!ml_batch(arena, &result, &source.tensor, indices->data,
                      (size_t)cursor, (size_t)batch) || !vm_ml_box(vm, &result, out))
            return false;
        items[VM_ML_CURSOR] = INT_VAL(cursor + (int64_t)result.shape[0]);
        return true;
    }
    }
    return false;
}

static bool vm_ml_loss_call(int fid, const VmMlArg *a, int argc, double *out) {
    /* The BCE alias consumes an additional fid before the remaining losses. */
    EshkolMlLoss op = fid == VM_ML_BCE ? ML_BCE :
                      (EshkolMlLoss)(fid - VM_ML_BINARY_CROSS_ENTROPY);
    double p = 0.0, label = 0.0;
    switch (op) {
    case ML_CONTRASTIVE: case ML_COSINE_EMBEDDING: case ML_LABEL_SMOOTHING:
        label = a[2].number;
        p = argc == 4 ? a[3].number :
            op == ML_CONTRASTIVE ? 1.0 : op == ML_LABEL_SMOOTHING ? 0.1 : 0.0;
        break;
    case ML_TRIPLET: p = argc == 4 ? a[3].number : 1.0; break;
    case ML_FOCAL: p = argc == 3 ? a[2].number : 2.0; break;
    case ML_HUBER: case ML_SMOOTH_L1: p = argc == 3 ? a[2].number : 1.0; break;
    default: break;
    }
    return ml_loss(op, &a[0].tensor, &a[1].tensor, &a[2].tensor, label, p, out);
}

static bool vm_ml_opt_call(int fid, VmMlArg *a, int argc) {
    EshkolMlOptimizer op = (EshkolMlOptimizer)(fid - VM_ML_SGD);
    EshkolMlUpdate opts = { .rate = a[2].number, .epsilon = 1e-8 };
    EshkolMlTensor *state = &a[3].tensor, *variance = NULL;
    switch (op) {
    case ML_SGD:
        state = argc == 5 ? &a[4].tensor : NULL;
        opts.first = a[3].number;
        break;
    case ML_ADAM: case ML_ADAMW:
        variance = &a[4].tensor;
        opts.step = a[5].integer;
        opts.first = argc >= 7 ? a[6].number : 0.9;
        opts.second = argc >= 8 ? a[7].number : 0.999;
        opts.epsilon = argc >= 9 ? a[8].number : 1e-8;
        opts.decay = argc == 10 ? a[9].number : 0.01;
        break;
    case ML_ADAGRAD:
        opts.epsilon = argc == 5 ? a[4].number : 1e-10;
        break;
    case ML_RMSPROP:
        opts.first = argc >= 5 ? a[4].number : 0.99;
        opts.epsilon = argc == 6 ? a[5].number : 1e-8;
        break;
    }
    return ml_optimize(op, &a[0].tensor, &a[1].tensor, state, variance, opts);
}

static bool vm_ml_size_arg(int64_t value, size_t *out) {
    if (value < 0 || (uint64_t)value > SIZE_MAX) return false;
    *out = (size_t)value;
    return true;
}

static bool vm_ml_layer_call(VM *vm, EshkolMlArena arena, int fid, const VmMlArg *a,
                             int argc, EshkolMlTensor *result) {
    const EshkolMlTensor *x = &a[0].tensor, *y = &a[1].tensor;
    size_t first, second;
    switch (fid) {
    case VM_ML_AVG_POOL2D: case VM_ML_MAX_POOL2D:
        return vm_ml_size_arg(a[1].integer, &first) && vm_ml_size_arg(a[2].integer, &second) &&
               ml_window(arena, result, x, NULL, 2, second, first, 0, fid == VM_ML_MAX_POOL2D);
    case VM_ML_BATCH_NORM:
        return ml_batch_norm(arena, result, x, y, &a[2].tensor,
                             a[3].number, argc == 5, a[4].integer);
    case VM_ML_CONV1D:
        return vm_ml_size_arg(a[2].integer, &first) && ml_window(arena, result, x, y, 1, first, 0, 0, false);
    case VM_ML_CONV2D:
        return ml_conv2d(arena, result, x, y, a[2].integer, a[3].integer);
    case VM_ML_CONV3D:
        return vm_ml_size_arg(argc >= 3 ? a[2].integer : 1, &first) &&
               ml_window(arena, result, x, y, 3, first, 0, a[3].integer, false);
    case VM_ML_DROPOUT:
        return ml_dropout(arena, result, x, a[1].number, vm_ml_random, vm);
    case VM_ML_EMBEDDING:
        return ml_embedding(arena, result, x, y);
    case VM_ML_FEED_FORWARD:
        return ml_feed_forward(arena, result, x, y, &a[2].tensor, &a[3].tensor, &a[4].tensor);
    case VM_ML_ATTENTION:
        return vm_ml_size_arg(a[3].integer, &first) &&
               ml_multi_head_attention(arena, result, x, y, &a[2].tensor, first,
                                       &a[4].tensor, &a[5].tensor, &a[6].tensor,
                                       &a[7].tensor, argc == 9 ? &a[8].tensor : NULL);
    case VM_ML_CAUSAL_MASK:
        return vm_ml_size_arg(a[0].integer, &first) && ml_causal_mask(arena, result, first);
    case VM_ML_PADDING_MASK:
        return vm_ml_size_arg(a[1].integer, &first) && ml_padding_mask(arena, result, x, first);
    case VM_ML_POSITIONAL:
        return vm_ml_size_arg(a[0].integer, &first) && vm_ml_size_arg(a[1].integer, &second) &&
               ml_positional_encoding(arena, result, first, second);
    case VM_ML_ROTARY:
        return vm_ml_size_arg(a[2].integer, &first) && ml_rotary_embedding(arena, result, x, y, first);
    case VM_ML_DEQUANT_Q4: case VM_ML_DEQUANT_Q8: {
        VmBytevector *bytes = vm_value_as_bytevector(vm, a[0].value);
        return bytes && bytes->len >= 0 && vm_ml_size_arg(a[1].integer, &first) &&
               ml_dequant(arena, result, bytes->data, (size_t)bytes->len, first, fid == VM_ML_DEQUANT_Q4);
    }
    }
    return false;
}

static bool vm_ml_call(VM *vm, EshkolMlArena arena, int fid, VmMlArg *a, int argc, Value *out) {
    EshkolMlTensor result;
    if (fid <= VM_ML_SWISH) {
        EshkolMlActivation op = (EshkolMlActivation)(fid - VM_ML_CELU);
        double p = argc == 2 ? a[1].number : op == ML_LEAKY_RELU ? 0.01 : 1.0;
        if (!a[0].carrier) {
            *out = FLOAT_VAL(ml_activate(op, a[0].number, p, false));
            return true;
        }
        return ml_activation(arena, &result, &a[0].tensor, op, p, argc == 1) &&
               vm_ml_box(vm, &result, out);
    }
    if (fid <= VM_ML_TRIPLET) {
        double loss;
        if (!vm_ml_loss_call(fid, a, argc, &loss)) return false;
        *out = FLOAT_VAL(loss);
        return true;
    }
    if (fid <= VM_ML_DEQUANT_Q8)
        return vm_ml_layer_call(vm, arena, fid, a, argc, &result) && vm_ml_box(vm, &result, out);
    *out = a[0].value;
    if (fid <= VM_ML_LECUN_NORMAL)
        return ml_initialize((EshkolMlInit)(fid - VM_ML_KAIMING_NORMAL),
                             &a[0].tensor, a[1].number, a[2].number, vm_ml_random, vm);
    if (fid >= VM_ML_SGD && fid <= VM_ML_RMSPROP)
        return vm_ml_opt_call(fid, a, argc);
    if (fid >= VM_ML_COSINE_LR && fid <= VM_ML_STEP_LR) {
        *out = FLOAT_VAL(ml_schedule((EshkolMlSchedule)(fid - VM_ML_COSINE_LR),
                                     a[0].number, a[1].number, a[2].number, a[3].number));
        return true;
    }
    switch (fid) {
    case VM_ML_GRAD_HEALTH:
        *out = BOOL_VAL(ml_grad_healthy(&a[0].tensor));
        return true;
    case VM_ML_CLIP_GRAD:
        *out = FLOAT_VAL(ml_clip_grad(&a[0].tensor, a[1].number));
        return true;
    case VM_ML_ZERO_GRAD:
        ml_zero_grad(&a[0].tensor);
        return true;
    case VM_ML_MAKE_LOADER:
        return vm_ml_make_loader(vm, a, a[1].integer, a[2].value, out);
    case VM_ML_SPLIT: {
        EshkolMlTensor test;
        Value pair[2];
        if (!ml_train_test_split(arena, &result, &test, &a[0].tensor, a[1].number) ||
            !vm_ml_box(vm, &result, &pair[0]) || !vm_ml_box(vm, &test, &pair[1])) return false;
        *out = vm_make_value_vector(vm, pair, 2);
        return out->type == VAL_VECTOR;
    }
    default:
        return vm_ml_loader(vm, arena, fid, a[0].value, out);
    }
}

static int vm_ml_ext_dispatch_stack(VM *vm, int fid) {
    if (fid < VM_ML_CELU || fid >= VM_ML_FID_END) return 0;
    const VmMlSpec *spec = &vm_ml_specs[fid - VM_ML_CELU];
    int slots = (int)strlen(spec->operands);
    VmMlArg args[VM_ML_MAX_ARGS] = {0};
    if (vm->sp < slots) {
        vm_raise_error_msg(vm, spec->arity_error ? spec->arity_error : "invalid ML arity");
        return 1;
    }
    for (int i = slots - 1; i >= 0; --i) args[i].value = vm_pop(vm);
    if (vm->active_tape) {
        for (int i = vm->sp; i < vm->sp + slots; ++i) {
            if (vm->ad_node_map[i] >= 0) {
                vm_raise_error_msg(vm, "ML operation lacks a reverse derivative");
                return 1;
            }
        }
        vm->ad_node_map[vm->sp] = -1;
    }
    int argc = slots;
    while (argc > spec->minimum && vm_native_absent(args[argc - 1].value)) --argc;
    for (int i = 0; i < argc; ++i) {
        if (vm_native_absent(args[i].value)) {
            vm_raise_error_msg(vm, spec->arity_error ? spec->arity_error : "invalid ML arity");
            return 1;
        }
    }
    EshkolMlArena arena = {
        .alloc = vm_ml_alloc,
        .ctx = &vm->heap.regions,
        .max_elements = g_eshkol_vm_max_tensor_elements,
        .limit_elements = g_eshkol_vm_tensor_limit_active != 0
    };
    /* A tensor coercion can transfer control to a Scheme exception handler. */
    int pc = vm->pc, sp = vm->sp;
    int operands = fid == VM_ML_SGD && argc == 4 ? 3 : argc;
    for (int i = 0; i < operands; ++i) {
        if (!vm_ml_read_arg(vm, arena, &args[i], spec->operands[i], spec->name)) {
            if (!vm->error && vm->pc == pc && vm->sp == sp) {
                vm_raise_error_msg(vm, spec->name);
            }
            return 1;
        }
    }
    Value out;
    if (vm_ml_call(vm, arena, fid, args, argc, &out)) vm_push(vm, out);
    else if (!vm->error && vm->pc == pc && vm->sp == sp) {
        vm_raise_error_msg(vm, spec->name);
    }
    return 1;
}

#if defined(__EMSCRIPTEN__) && defined(__clang__)
#pragma clang attribute pop
#endif
#endif
