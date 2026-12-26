/**
 * @file vm_provider_ext.c
 * @brief Bytecode VM native dispatch for TensorCore (3000..3030),
 *        Moonlab Quantum / VQE / qexpect (3040..3075), and
 *        Moonlab PQC ML-KEM (3080..3083) typed externs.
 *
 * Inclusion unit: include in eshkol_vm.c after vm_native.c so
 * vm_runtime_symbol(), vm_value_as_string(), and vm_value_as_bytevector()
 * are in scope. Resolves optional host provider symbols dynamically via
 * vm_runtime_symbol(), returning clean refusal/unavailability sentinels
 * when the provider library is absent or under Emscripten WASM
 * (ESHKOL_VM_WASM / __EMSCRIPTEN__).
 *
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */

#ifndef VM_PROVIDER_EXT_C_INCLUDED
#define VM_PROVIDER_EXT_C_INCLUDED

#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ── ABI Constants & Temporary Bytevector Bridge ── */

#define VM_PROV_TC_ERR_UNAVAILABLE (-1000)
#define VM_PROV_HEAP_SUBTYPE_BYTEVECTOR 8u

#if defined(ESHKOL_MEMORY_ABI_V2_ENABLED) && (ESHKOL_MEMORY_ABI_V2_ENABLED)
typedef struct {
    uint32_t payload_size;
    uint16_t layout_id;
    uint8_t  subtype;
    uint8_t  flags;
    uint64_t object_id;
    void*    home;
    uint64_t aux;
} VmProvObjHeader;
_Static_assert(sizeof(VmProvObjHeader) == 32,
               "native Eshkol ABI v2 object header changed");
#else
typedef struct {
    uint8_t  subtype;
    uint8_t  flags;
    uint16_t ref_count;
    uint32_t size;
} VmProvObjHeader;
_Static_assert(sizeof(VmProvObjHeader) == 8,
               "native Eshkol object header ABI changed");
#endif

typedef struct {
    void*    alloc;   /* malloc base (starts with VmProvObjHeader) */
    void*    raw;     /* pointer passed to agent_pqc.c (starts at int64_t len) */
    uint8_t* payload; /* bytevector data immediately after int64_t len */
    size_t   len;     /* bytevector length in bytes */
} VmProvBvBridge;

/* ── Function Pointer Typedefs ── */

/* TensorCore (3000..3030) */
typedef int32_t     (*VmProvTcI32VoidFn)(void);
typedef int32_t     (*VmProvTcI32PtrI32Fn)(void*, int32_t);
typedef uint64_t    (*VmProvTcU64PtrFn)(void*);
typedef void*       (*VmProvTcPtrVoidFn)(void);
typedef int32_t     (*VmProvTcI32PtrFn)(void*);
typedef const char* (*VmProvTcStrPtrFn)(void*);
typedef void*       (*VmProvTcPtrPtrI64Fn)(void*, int64_t);
typedef int32_t     (*VmProvTcI32PtrPtrFn)(void*, void*);
typedef void*       (*VmProvTcPtrPtrFn)(void*);
typedef int64_t     (*VmProvTcI64PtrFn)(void*);
typedef int32_t     (*VmProvTcGemmFn)(void*, int32_t, void*, void*, void*,
                                      int32_t, int32_t, int32_t,
                                      double, double, int32_t, int32_t);
typedef int32_t     (*VmProvTcAttnFn)(void*, void*, void*, void*, void*,
                                      int32_t, int32_t, int32_t, int32_t,
                                      int32_t, double, int32_t);
typedef const char* (*VmProvTcStrVoidFn)(void);
typedef const char* (*VmProvTcStrI32Fn)(int32_t);

/* Moonlab Quantum / VQE / qexpect (3040..3075) */
typedef int64_t (*VmProvQCreateFn)(int32_t);
typedef void    (*VmProvQDestroyFn)(int64_t);
typedef int32_t (*VmProvQI32HFn)(int64_t);
typedef int32_t (*VmProvQGate1Fn)(int64_t, int32_t);
typedef int32_t (*VmProvQGate2Fn)(int64_t, int32_t, int32_t);
typedef int32_t (*VmProvQRotFn)(int64_t, int32_t, double);
typedef double  (*VmProvQDblHI32Fn)(int64_t, int32_t);
typedef int32_t (*VmProvLastErrorFn)(char*, int64_t);
typedef double  (*VmProvQDblI32Fn)(int32_t);
typedef int64_t (*VmProvQI64DblFn)(double);
typedef int64_t (*VmProvQI64VoidFn)(void);
typedef int64_t (*VmProvQPauliCreateFn)(int32_t, int32_t, double, int32_t);
typedef int32_t (*VmProvQPauliAddTermFn)(int64_t, int32_t, double, const char*);
typedef int64_t (*VmProvQQgtComputeFn)(int64_t, double, double, double, double);
typedef double  (*VmProvQQgtGetFn)(int64_t, int64_t);
typedef double  (*VmProvQDblHFn)(int64_t);
typedef int64_t (*VmProvQI64HFn)(int64_t);
typedef int32_t (*VmProvQExpectAddGateFn)(int64_t, int32_t, int32_t, int32_t,
                                          int32_t, double);
typedef int32_t (*VmProvQExpectAddTermFn)(int64_t, double, const char*);

/* Moonlab PQC ML-KEM (3080..3083) */
typedef int32_t (*VmProvMlkemKeygenFn)(int32_t, void*, void*);
typedef int32_t (*VmProvMlkemEncapsFn)(int32_t, void*, void*, const void*);
typedef int32_t (*VmProvMlkemDecapsFn)(int32_t, void*, const void*, const void*);

/* ── Value Conversion & Buffer Helpers ── */

static double vm_prov_nan(void) {
#ifdef NAN
    return (double)NAN;
#else
    volatile double zero = 0.0;
    return zero / zero;
#endif
}

static Value vm_prov_void_val(void) {
    Value v;
    v.type = VAL_VOID;
    v.as.i = 0;
    return v;
}

static Value vm_prov_make_string(VM* vm, const char* text) {
    const char* s = text ? text : "";
    size_t len = strlen(s);
    if (len > (size_t)INT_MAX) len = (size_t)INT_MAX;
    VmString* str = vm_string_new(&vm->heap.regions, s, (int)len);
    int32_t ptr = str ? heap_alloc(&vm->heap) : -1;
    if (!str || ptr < 0) {
        vm->error = 1;
        return NIL_VAL;
    }
    vm->heap.objects[ptr]->type = HEAP_STRING;
    vm->heap.objects[ptr]->opaque.ptr = str;
    Value out;
    out.type = VAL_STRING;
    out.as.ptr = ptr;
    return out;
}

static int vm_prov_store_string_buffer(VM* vm, Value target,
                                       const char* bytes, size_t length) {
    if (!vm_value_as_string(vm, target) || !is_valid_heap_ptr(vm, target.as.ptr))
        return 0;
    if (length > (size_t)INT_MAX) return 0;
    VmString* updated = vm_string_new(&vm->heap.regions, bytes ? bytes : "", (int)length);
    if (!updated) return 0;
    vm->heap.objects[target.as.ptr]->opaque.ptr = updated;
    return 1;
}

static int vm_prov_to_i64(VM* vm, Value value, const char* who, int64_t* out) {
    if (value.type == VAL_INT) {
        *out = value.as.i;
        return 1;
    }
    if (value.type == VAL_BIGNUM && is_valid_heap_ptr(vm, value.as.ptr)) {
        VmBignum* b = (VmBignum*)vm->heap.objects[value.as.ptr]->opaque.ptr;
        int overflow = 0;
        int64_t v = b ? bignum_to_int64(b, &overflow) : 0;
        if (b && !overflow) {
            *out = v;
            return 1;
        }
    }
    char msg[160];
    snprintf(msg, sizeof(msg), "%s: expected exact signed 64-bit integer", who);
    vm_raise_error_msg(vm, msg);
    return 0;
}

static int vm_prov_to_i32(VM* vm, Value value, const char* who, int32_t* out) {
    int64_t v = 0;
    if (!vm_prov_to_i64(vm, value, who, &v)) return 0;
    if (v < INT32_MIN || v > INT32_MAX) {
        char msg[160];
        snprintf(msg, sizeof(msg), "%s: integer outside signed 32-bit range", who);
        vm_raise_error_msg(vm, msg);
        return 0;
    }
    *out = (int32_t)v;
    return 1;
}

static int vm_prov_to_double(VM* vm, Value value, const char* who, double* out) {
    if (value.type != VAL_INT && value.type != VAL_FLOAT &&
        value.type != VAL_RATIONAL && value.type != VAL_BIGNUM) {
        char msg[160];
        snprintf(msg, sizeof(msg), "%s: expected a real number", who);
        vm_raise_error_msg(vm, msg);
        return 0;
    }
    *out = as_number_vm(vm, value);
    return 1;
}

static int vm_prov_to_ptr(VM* vm, Value value, const char* who, void** out) {
    if (value.type == VAL_NIL || (value.type == VAL_BOOL && !value.as.b)) {
        *out = NULL;
        return 1;
    }
    if (value.type == VAL_INT) {
        *out = (void*)(uintptr_t)(uint64_t)value.as.i;
        return 1;
    }
    if (value.type == VAL_BIGNUM && is_valid_heap_ptr(vm, value.as.ptr)) {
        VmBignum* b = (VmBignum*)vm->heap.objects[value.as.ptr]->opaque.ptr;
        int overflow = 0;
        int64_t v = b ? bignum_to_int64(b, &overflow) : 0;
        if (b && !overflow) {
            *out = (void*)(uintptr_t)(uint64_t)v;
            return 1;
        }
    }
    char msg[160];
    snprintf(msg, sizeof(msg), "%s: expected an opaque pointer handle", who);
    vm_raise_error_msg(vm, msg);
    return 0;
}

static int vm_prov_to_cstr(VM* vm, Value value, const char* who, const char** out) {
    VmString* s = vm_value_as_string(vm, value);
    if (!s || !s->data) {
        char msg[160];
        snprintf(msg, sizeof(msg), "%s: expected a string", who);
        vm_raise_error_msg(vm, msg);
        return 0;
    }
    *out = s->data;
    return 1;
}

static void vm_prov_secure_zero(void* ptr, size_t n) {
    volatile uint8_t* p = (volatile uint8_t*)ptr;
    while (n-- > 0) *p++ = 0u;
}

static int vm_prov_bv_bridge_init(VmProvBvBridge* br, const VmBytevector* bv) {
    br->alloc = NULL;
    br->raw = NULL;
    br->payload = NULL;
    br->len = 0;
    if (!bv) return 1; /* NULL raw triggers agent_pqc.c's exact subtype error */
    if (bv->len < 0 || (bv->len > 0 && !bv->data)) return 0;
    size_t len = (size_t)bv->len;
    if (len > (size_t)UINT32_MAX - sizeof(int64_t) ||
        len > SIZE_MAX - sizeof(VmProvObjHeader) - sizeof(int64_t))
        return 0;
    size_t total = sizeof(VmProvObjHeader) + sizeof(int64_t) + len;
    uint8_t* base = (uint8_t*)malloc(total);
    if (!base) return 0;
    VmProvObjHeader hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.subtype = VM_PROV_HEAP_SUBTYPE_BYTEVECTOR;
    hdr.flags = 0u;
#if defined(ESHKOL_MEMORY_ABI_V2_ENABLED) && (ESHKOL_MEMORY_ABI_V2_ENABLED)
    hdr.payload_size = (uint32_t)(sizeof(int64_t) + len);
#else
    hdr.ref_count = 0u;
    hdr.size = (uint32_t)(sizeof(int64_t) + len);
#endif
    memcpy(base, &hdr, sizeof(hdr));
    int64_t len64 = (int64_t)len;
    memcpy(base + sizeof(hdr), &len64, sizeof(len64));
    uint8_t* payload = base + sizeof(hdr) + sizeof(len64);
    if (len > 0) memcpy(payload, bv->data, len);
    br->alloc = base;
    br->raw = base + sizeof(hdr);
    br->payload = payload;
    br->len = len;
    return 1;
}

static void vm_prov_bv_bridge_copy_back(const VmProvBvBridge* br, VmBytevector* bv) {
    if (br && br->payload && br->len > 0 && bv && bv->data &&
        bv->len >= 0 && (size_t)bv->len == br->len) {
        memcpy(bv->data, br->payload, br->len);
    }
}

static void vm_prov_bv_bridge_free(VmProvBvBridge* br) {
    if (br && br->alloc) {
        size_t total = sizeof(VmProvObjHeader) + sizeof(int64_t) + br->len;
        vm_prov_secure_zero(br->alloc, total);
        free(br->alloc);
    }
    if (br) {
        br->alloc = NULL;
        br->raw = NULL;
        br->payload = NULL;
        br->len = 0;
    }
}

static void vm_prov_dispatch_last_error(VM* vm, const char* who,
                                        const char* sym_name,
                                        const char* unavailable_msg) {
    Value v_cap = vm_pop(vm);
    Value v_target = vm_pop(vm);
    int64_t cap = 0;
    if (!vm_prov_to_i64(vm, v_cap, who, &cap)) return;
    VmString* old = vm_value_as_string(vm, v_target);
    if (!old || cap <= 0 || (uint64_t)cap > (uint64_t)old->byte_len ||
        (uint64_t)cap > SIZE_MAX) {
        char msg[160];
        snprintf(msg, sizeof(msg), "%s: output capacity exceeds Scheme string buffer", who);
        vm_raise_error_msg(vm, msg);
        return;
    }

    char stack_buf[512];
    char* heap_buf = NULL;
    char* buf = stack_buf;
    if ((size_t)cap > sizeof(stack_buf)) {
        heap_buf = (char*)calloc((size_t)cap, 1);
        if (!heap_buf) {
            char msg[160];
            snprintf(msg, sizeof(msg), "%s: output buffer allocation failed", who);
            vm_raise_error_msg(vm, msg);
            return;
        }
        buf = heap_buf;
    } else {
        memset(stack_buf, 0, (size_t)cap);
    }

    VmProvLastErrorFn fn = (VmProvLastErrorFn)(uintptr_t)vm_runtime_symbol(sym_name);
    int32_t n = 0;
    if (fn) {
        n = fn(buf, cap);
    } else {
        const char* fallback = unavailable_msg ? unavailable_msg : "provider unavailable";
        size_t flen = strlen(fallback);
        size_t copy = flen < (size_t)(cap - 1) ? flen : (size_t)(cap - 1);
        if (copy > 0) memcpy(buf, fallback, copy);
        buf[copy] = '\0';
        n = (int32_t)copy;
    }

    if (n >= 0 && (uint64_t)n < (uint64_t)cap) {
        if (!vm_prov_store_string_buffer(vm, v_target, buf, (size_t)n)) {
            free(heap_buf);
            char msg[160];
            snprintf(msg, sizeof(msg), "%s: output string update failed", who);
            vm_raise_error_msg(vm, msg);
            return;
        }
    }
    free(heap_buf);
    vm_push(vm, INT_VAL(n));
}

/* ── Main Provider Extern Dispatcher ── */

/**
 * @brief Dispatch TensorCore (3000..3030), Moonlab Quantum (3040..3075),
 *        and PQC ML-KEM (3080..3083) typed externs.
 * @return 1 if @p fid was handled, 0 otherwise.
 */
static int vm_provider_ext_dispatch_stack(VM* vm, int fid) {
    if (fid < 3000 || fid > 3083) return 0;

    switch (fid) {

    /* ═══════════════════════════════════════════════════════════════════
     * TensorCore (lib/tensorcore.esk): 3000..3030 (31 externs)
     * ═══════════════════════════════════════════════════════════════════ */

    case 3000: { /* __tc-adapter-available () -> i32 */
        VmProvTcI32VoidFn fn = (VmProvTcI32VoidFn)(uintptr_t)vm_runtime_symbol("eshkol_tc_adapter_available");
        vm_push(vm, INT_VAL(fn ? fn() : 0));
        return 1;
    }
    case 3001: { /* __tc-adapter-status () -> i32 */
        VmProvTcI32VoidFn fn = (VmProvTcI32VoidFn)(uintptr_t)vm_runtime_symbol("eshkol_tc_adapter_status");
        vm_push(vm, INT_VAL(fn ? fn() : VM_PROV_TC_ERR_UNAVAILABLE));
        return 1;
    }
    case 3002: { /* __tc-last-status () -> i32 */
        VmProvTcI32VoidFn fn = (VmProvTcI32VoidFn)(uintptr_t)vm_runtime_symbol("eshkol_tc_last_status");
        vm_push(vm, INT_VAL(fn ? fn() : VM_PROV_TC_ERR_UNAVAILABLE));
        return 1;
    }
    case 3003: { /* __tc-runtime-capabilities-abi-version () -> i32 */
        VmProvTcI32VoidFn fn = (VmProvTcI32VoidFn)(uintptr_t)vm_runtime_symbol("eshkol_tc_runtime_capabilities_abi_version");
        vm_push(vm, INT_VAL(fn ? fn() : 0));
        return 1;
    }
    case 3004: { /* __tc-runtime-capabilities-status (ptr, i32) -> i32 */
        Value v_abi = vm_pop(vm), v_ctx = vm_pop(vm);
        void* ctx = NULL; int32_t abi = 0;
        if (!vm_prov_to_ptr(vm, v_ctx, "__tc-runtime-capabilities-status", &ctx) ||
            !vm_prov_to_i32(vm, v_abi, "__tc-runtime-capabilities-status", &abi))
            return 1;
        VmProvTcI32PtrI32Fn fn = (VmProvTcI32PtrI32Fn)(uintptr_t)vm_runtime_symbol("eshkol_tc_runtime_capabilities_status");
        vm_push(vm, INT_VAL(fn ? fn(ctx, abi) : VM_PROV_TC_ERR_UNAVAILABLE));
        return 1;
    }
    case 3005: /* __tc-known-capability-mask (ptr) -> i64 */
    case 3006: /* __tc-available-capability-mask (ptr) -> i64 */
    case 3007: /* __tc-compiled-backend-mask (ptr) -> i64 */
    case 3008: { /* __tc-available-backend-mask (ptr) -> i64 */
        static const char* const syms[4] = {
            "eshkol_tc_known_capability_mask",
            "eshkol_tc_available_capability_mask",
            "eshkol_tc_compiled_backend_mask",
            "eshkol_tc_available_backend_mask"
        };
        Value v_ctx = vm_pop(vm);
        void* ctx = NULL;
        if (!vm_prov_to_ptr(vm, v_ctx, syms[fid - 3005], &ctx)) return 1;
        VmProvTcU64PtrFn fn = (VmProvTcU64PtrFn)(uintptr_t)vm_runtime_symbol(syms[fid - 3005]);
        vm_push(vm, INT_VAL(fn ? (int64_t)fn(ctx) : 0));
        return 1;
    }
    case 3009: { /* __tc-init () -> ptr */
        VmProvTcPtrVoidFn fn = (VmProvTcPtrVoidFn)(uintptr_t)vm_runtime_symbol("eshkol_tc_init");
        void* ctx = fn ? fn() : NULL;
        vm_push(vm, INT_VAL((int64_t)(uintptr_t)ctx));
        return 1;
    }
    case 3010: { /* __tc-shutdown (ptr) -> i32 */
        Value v_ctx = vm_pop(vm);
        void* ctx = NULL;
        if (!vm_prov_to_ptr(vm, v_ctx, "__tc-shutdown", &ctx)) return 1;
        VmProvTcI32PtrFn fn = (VmProvTcI32PtrFn)(uintptr_t)vm_runtime_symbol("eshkol_tc_shutdown");
        vm_push(vm, INT_VAL(fn ? fn(ctx) : VM_PROV_TC_ERR_UNAVAILABLE));
        return 1;
    }
    case 3011: { /* __tc-device-name (ptr) -> ptr (VAL_STRING) */
        Value v_ctx = vm_pop(vm);
        void* ctx = NULL;
        if (!vm_prov_to_ptr(vm, v_ctx, "__tc-device-name", &ctx)) return 1;
        VmProvTcStrPtrFn fn = (VmProvTcStrPtrFn)(uintptr_t)vm_runtime_symbol("eshkol_tc_device_name");
        const char* s = fn ? fn(ctx) : "unavailable";
        vm_push(vm, vm_prov_make_string(vm, s ? s : ""));
        return 1;
    }
    case 3012: /* __tc-device-family (ptr) -> i32 */
    case 3013: /* __tc-device-unified-memory (ptr) -> i32 */
    case 3014: /* __tc-device-supports-bf16 (ptr) -> i32 */
    case 3015: /* __tc-device-supports-i8 (ptr) -> i32 */
    case 3016: { /* __tc-device-supports-tensorops-m5 (ptr) -> i32 */
        static const char* const syms[5] = {
            "eshkol_tc_device_family",
            "eshkol_tc_device_unified_memory",
            "eshkol_tc_device_supports_bf16",
            "eshkol_tc_device_supports_i8",
            "eshkol_tc_device_supports_tensorops_m5"
        };
        Value v_ctx = vm_pop(vm);
        void* ctx = NULL;
        if (!vm_prov_to_ptr(vm, v_ctx, syms[fid - 3012], &ctx)) return 1;
        VmProvTcI32PtrFn fn = (VmProvTcI32PtrFn)(uintptr_t)vm_runtime_symbol(syms[fid - 3012]);
        vm_push(vm, INT_VAL(fn ? fn(ctx) : 0));
        return 1;
    }
    case 3017: { /* __tc-buffer-alloc (ptr, i64) -> ptr */
        Value v_bytes = vm_pop(vm), v_ctx = vm_pop(vm);
        void* ctx = NULL; int64_t bytes = 0;
        if (!vm_prov_to_ptr(vm, v_ctx, "__tc-buffer-alloc", &ctx) ||
            !vm_prov_to_i64(vm, v_bytes, "__tc-buffer-alloc", &bytes))
            return 1;
        VmProvTcPtrPtrI64Fn fn = (VmProvTcPtrPtrI64Fn)(uintptr_t)vm_runtime_symbol("eshkol_tc_buffer_alloc");
        void* buf = fn ? fn(ctx, bytes) : NULL;
        vm_push(vm, INT_VAL((int64_t)(uintptr_t)buf));
        return 1;
    }
    case 3018: { /* __tc-buffer-free (ptr, ptr) -> i32 */
        Value v_buf = vm_pop(vm), v_ctx = vm_pop(vm);
        void* ctx = NULL; void* buf = NULL;
        if (!vm_prov_to_ptr(vm, v_ctx, "__tc-buffer-free", &ctx) ||
            !vm_prov_to_ptr(vm, v_buf, "__tc-buffer-free", &buf))
            return 1;
        VmProvTcI32PtrPtrFn fn = (VmProvTcI32PtrPtrFn)(uintptr_t)vm_runtime_symbol("eshkol_tc_buffer_free");
        vm_push(vm, INT_VAL(fn ? fn(ctx, buf) : VM_PROV_TC_ERR_UNAVAILABLE));
        return 1;
    }
    case 3019: { /* __tc-buffer-map (ptr) -> ptr */
        Value v_buf = vm_pop(vm);
        void* buf = NULL;
        if (!vm_prov_to_ptr(vm, v_buf, "__tc-buffer-map", &buf)) return 1;
        VmProvTcPtrPtrFn fn = (VmProvTcPtrPtrFn)(uintptr_t)vm_runtime_symbol("eshkol_tc_buffer_map");
        void* mapped = fn ? fn(buf) : NULL;
        vm_push(vm, INT_VAL((int64_t)(uintptr_t)mapped));
        return 1;
    }
    case 3020: { /* __tc-buffer-size (ptr) -> i64 */
        Value v_buf = vm_pop(vm);
        void* buf = NULL;
        if (!vm_prov_to_ptr(vm, v_buf, "__tc-buffer-size", &buf)) return 1;
        VmProvTcI64PtrFn fn = (VmProvTcI64PtrFn)(uintptr_t)vm_runtime_symbol("eshkol_tc_buffer_size");
        vm_push(vm, INT_VAL(fn ? fn(buf) : -1));
        return 1;
    }
    case 3021: /* __tc-dtype-f16 () -> i32 */
    case 3022: /* __tc-dtype-bf16 () -> i32 */
    case 3023: /* __tc-dtype-f32 () -> i32 */
    case 3024: { /* __tc-dtype-i8 () -> i32 */
        static const char* const syms[4] = {
            "eshkol_tc_dtype_f16",
            "eshkol_tc_dtype_bf16",
            "eshkol_tc_dtype_f32",
            "eshkol_tc_dtype_i8"
        };
        VmProvTcI32VoidFn fn = (VmProvTcI32VoidFn)(uintptr_t)vm_runtime_symbol(syms[fid - 3021]);
        vm_push(vm, INT_VAL(fn ? fn() : -1));
        return 1;
    }
    case 3025: { /* __tc-gemm (ptr, i32, ptr, ptr, ptr, i32, i32, i32, double, double, i32, i32) -> i32 */
        Value v_tb = vm_pop(vm), v_ta = vm_pop(vm), v_beta = vm_pop(vm), v_alpha = vm_pop(vm);
        Value v_k = vm_pop(vm), v_n = vm_pop(vm), v_m = vm_pop(vm);
        Value v_c = vm_pop(vm), v_b = vm_pop(vm), v_a = vm_pop(vm);
        Value v_dtype = vm_pop(vm), v_ctx = vm_pop(vm);
        void *ctx = NULL, *a = NULL, *b = NULL, *c = NULL;
        int32_t dtype = 0, m = 0, n = 0, k = 0, ta = 0, tb = 0;
        double alpha = 0.0, beta = 0.0;
        if (!vm_prov_to_ptr(vm, v_ctx, "__tc-gemm", &ctx) ||
            !vm_prov_to_i32(vm, v_dtype, "__tc-gemm", &dtype) ||
            !vm_prov_to_ptr(vm, v_a, "__tc-gemm", &a) ||
            !vm_prov_to_ptr(vm, v_b, "__tc-gemm", &b) ||
            !vm_prov_to_ptr(vm, v_c, "__tc-gemm", &c) ||
            !vm_prov_to_i32(vm, v_m, "__tc-gemm", &m) ||
            !vm_prov_to_i32(vm, v_n, "__tc-gemm", &n) ||
            !vm_prov_to_i32(vm, v_k, "__tc-gemm", &k) ||
            !vm_prov_to_double(vm, v_alpha, "__tc-gemm", &alpha) ||
            !vm_prov_to_double(vm, v_beta, "__tc-gemm", &beta) ||
            !vm_prov_to_i32(vm, v_ta, "__tc-gemm", &ta) ||
            !vm_prov_to_i32(vm, v_tb, "__tc-gemm", &tb))
            return 1;
        VmProvTcGemmFn fn = (VmProvTcGemmFn)(uintptr_t)vm_runtime_symbol("eshkol_tc_gemm");
        vm_push(vm, INT_VAL(fn ? fn(ctx, dtype, a, b, c, m, n, k, alpha, beta, ta, tb)
                               : VM_PROV_TC_ERR_UNAVAILABLE));
        return 1;
    }
    case 3026: { /* __tc-attention-forward (ptr, ptr, ptr, ptr, ptr, i32, i32, i32, i32, i32, double, i32) -> i32 */
        Value v_causal = vm_pop(vm), v_scale = vm_pop(vm), v_hdim = vm_pop(vm);
        Value v_sqkv = vm_pop(vm), v_sqq = vm_pop(vm), v_heads = vm_pop(vm), v_batch = vm_pop(vm);
        Value v_out = vm_pop(vm), v_v = vm_pop(vm), v_k = vm_pop(vm), v_q = vm_pop(vm), v_ctx = vm_pop(vm);
        void *ctx = NULL, *q = NULL, *k = NULL, *v = NULL, *out = NULL;
        int32_t batch = 0, heads = 0, seq_q = 0, seq_kv = 0, head_dim = 0, causal = 0;
        double scale = 0.0;
        if (!vm_prov_to_ptr(vm, v_ctx, "__tc-attention-forward", &ctx) ||
            !vm_prov_to_ptr(vm, v_q, "__tc-attention-forward", &q) ||
            !vm_prov_to_ptr(vm, v_k, "__tc-attention-forward", &k) ||
            !vm_prov_to_ptr(vm, v_v, "__tc-attention-forward", &v) ||
            !vm_prov_to_ptr(vm, v_out, "__tc-attention-forward", &out) ||
            !vm_prov_to_i32(vm, v_batch, "__tc-attention-forward", &batch) ||
            !vm_prov_to_i32(vm, v_heads, "__tc-attention-forward", &heads) ||
            !vm_prov_to_i32(vm, v_sqq, "__tc-attention-forward", &seq_q) ||
            !vm_prov_to_i32(vm, v_sqkv, "__tc-attention-forward", &seq_kv) ||
            !vm_prov_to_i32(vm, v_hdim, "__tc-attention-forward", &head_dim) ||
            !vm_prov_to_double(vm, v_scale, "__tc-attention-forward", &scale) ||
            !vm_prov_to_i32(vm, v_causal, "__tc-attention-forward", &causal))
            return 1;
        VmProvTcAttnFn fn = (VmProvTcAttnFn)(uintptr_t)vm_runtime_symbol("eshkol_tc_attention_forward");
        vm_push(vm, INT_VAL(fn ? fn(ctx, q, k, v, out, batch, heads, seq_q, seq_kv, head_dim, scale, causal)
                               : VM_PROV_TC_ERR_UNAVAILABLE));
        return 1;
    }
    case 3027: { /* __tc-last-backend-code () -> i32 */
        VmProvTcI32VoidFn fn = (VmProvTcI32VoidFn)(uintptr_t)vm_runtime_symbol("eshkol_tc_last_backend_code");
        vm_push(vm, INT_VAL(fn ? fn() : 0));
        return 1;
    }
    case 3028: { /* __tc-last-backend-name () -> ptr (VAL_STRING) */
        VmProvTcStrVoidFn fn = (VmProvTcStrVoidFn)(uintptr_t)vm_runtime_symbol("eshkol_tc_last_backend_name");
        const char* s = fn ? fn() : "unavailable";
        vm_push(vm, vm_prov_make_string(vm, s ? s : ""));
        return 1;
    }
    case 3029: { /* __tc-version () -> ptr (VAL_STRING) */
        VmProvTcStrVoidFn fn = (VmProvTcStrVoidFn)(uintptr_t)vm_runtime_symbol("eshkol_tc_version");
        const char* s = fn ? fn() : "unavailable";
        vm_push(vm, vm_prov_make_string(vm, s ? s : ""));
        return 1;
    }
    case 3030: { /* __tc-status-string (i32) -> ptr (VAL_STRING) */
        Value v_st = vm_pop(vm);
        int32_t st = 0;
        if (!vm_prov_to_i32(vm, v_st, "__tc-status-string", &st)) return 1;
        VmProvTcStrI32Fn fn = (VmProvTcStrI32Fn)(uintptr_t)vm_runtime_symbol("eshkol_tc_status_string");
        const char* s = NULL;
        if (fn) {
            s = fn(st);
        } else {
            s = (st == 0) ? "ok" : "Eshkol TensorCore adapter unavailable";
        }
        vm_push(vm, vm_prov_make_string(vm, s ? s : ""));
        return 1;
    }

    /* ═══════════════════════════════════════════════════════════════════
     * Moonlab Quantum / VQE / qexpect (lib/agent/quantum.esk): 3040..3075
     * ═══════════════════════════════════════════════════════════════════ */

    case 3040: { /* quantum-state-create-raw (i32) -> i64 */
        Value v_n = vm_pop(vm);
        int32_t n = 0;
        if (!vm_prov_to_i32(vm, v_n, "quantum-state-create-raw", &n)) return 1;
        VmProvQCreateFn fn = (VmProvQCreateFn)(uintptr_t)vm_runtime_symbol("eshkol_quantum_state_create");
        vm_push(vm, INT_VAL(fn ? fn(n) : -1));
        return 1;
    }
    case 3041: { /* quantum-state-destroy-raw (i64) -> void */
        Value v_h = vm_pop(vm);
        int64_t h = 0;
        if (!vm_prov_to_i64(vm, v_h, "quantum-state-destroy-raw", &h)) return 1;
        VmProvQDestroyFn fn = (VmProvQDestroyFn)(uintptr_t)vm_runtime_symbol("eshkol_quantum_state_destroy");
        if (fn) fn(h);
        vm_push(vm, vm_prov_void_val());
        return 1;
    }
    case 3042: { /* quantum-num-qubits-raw (i64) -> i32 */
        Value v_h = vm_pop(vm);
        int64_t h = 0;
        if (!vm_prov_to_i64(vm, v_h, "quantum-num-qubits-raw", &h)) return 1;
        VmProvQI32HFn fn = (VmProvQI32HFn)(uintptr_t)vm_runtime_symbol("eshkol_quantum_num_qubits");
        vm_push(vm, INT_VAL(fn ? fn(h) : -1));
        return 1;
    }
    case 3043: /* quantum-gate-hadamard-raw (i64, i32) -> i32 */
    case 3044: /* quantum-gate-pauli-x-raw (i64, i32) -> i32 */
    case 3045: /* quantum-gate-pauli-y-raw (i64, i32) -> i32 */
    case 3046: { /* quantum-gate-pauli-z-raw (i64, i32) -> i32 */
        static const char* const syms[4] = {
            "eshkol_quantum_gate_hadamard",
            "eshkol_quantum_gate_pauli_x",
            "eshkol_quantum_gate_pauli_y",
            "eshkol_quantum_gate_pauli_z"
        };
        Value v_q = vm_pop(vm), v_h = vm_pop(vm);
        int64_t h = 0; int32_t q = 0;
        if (!vm_prov_to_i64(vm, v_h, syms[fid - 3043], &h) ||
            !vm_prov_to_i32(vm, v_q, syms[fid - 3043], &q))
            return 1;
        VmProvQGate1Fn fn = (VmProvQGate1Fn)(uintptr_t)vm_runtime_symbol(syms[fid - 3043]);
        vm_push(vm, INT_VAL(fn ? fn(h, q) : -1));
        return 1;
    }
    case 3047: { /* quantum-gate-cnot-raw (i64, i32, i32) -> i32 */
        Value v_tgt = vm_pop(vm), v_ctrl = vm_pop(vm), v_h = vm_pop(vm);
        int64_t h = 0; int32_t ctrl = 0, tgt = 0;
        if (!vm_prov_to_i64(vm, v_h, "quantum-gate-cnot-raw", &h) ||
            !vm_prov_to_i32(vm, v_ctrl, "quantum-gate-cnot-raw", &ctrl) ||
            !vm_prov_to_i32(vm, v_tgt, "quantum-gate-cnot-raw", &tgt))
            return 1;
        VmProvQGate2Fn fn = (VmProvQGate2Fn)(uintptr_t)vm_runtime_symbol("eshkol_quantum_gate_cnot");
        vm_push(vm, INT_VAL(fn ? fn(h, ctrl, tgt) : -1));
        return 1;
    }
    case 3048: /* quantum-gate-rx-raw (i64, i32, double) -> i32 */
    case 3049: /* quantum-gate-ry-raw (i64, i32, double) -> i32 */
    case 3050: { /* quantum-gate-rz-raw (i64, i32, double) -> i32 */
        static const char* const syms[3] = {
            "eshkol_quantum_gate_rx",
            "eshkol_quantum_gate_ry",
            "eshkol_quantum_gate_rz"
        };
        Value v_theta = vm_pop(vm), v_q = vm_pop(vm), v_h = vm_pop(vm);
        int64_t h = 0; int32_t q = 0; double theta = 0.0;
        if (!vm_prov_to_i64(vm, v_h, syms[fid - 3048], &h) ||
            !vm_prov_to_i32(vm, v_q, syms[fid - 3048], &q) ||
            !vm_prov_to_double(vm, v_theta, syms[fid - 3048], &theta))
            return 1;
        VmProvQRotFn fn = (VmProvQRotFn)(uintptr_t)vm_runtime_symbol(syms[fid - 3048]);
        vm_push(vm, INT_VAL(fn ? fn(h, q, theta) : -1));
        return 1;
    }
    case 3051: { /* quantum-measure-raw (i64, i32) -> i32 */
        Value v_q = vm_pop(vm), v_h = vm_pop(vm);
        int64_t h = 0; int32_t q = 0;
        if (!vm_prov_to_i64(vm, v_h, "quantum-measure-raw", &h) ||
            !vm_prov_to_i32(vm, v_q, "quantum-measure-raw", &q))
            return 1;
        VmProvQGate1Fn fn = (VmProvQGate1Fn)(uintptr_t)vm_runtime_symbol("eshkol_quantum_measure");
        vm_push(vm, INT_VAL(fn ? fn(h, q) : -1));
        return 1;
    }
    case 3052: { /* quantum-expectation-z-raw (i64, i32) -> double */
        Value v_q = vm_pop(vm), v_h = vm_pop(vm);
        int64_t h = 0; int32_t q = 0;
        if (!vm_prov_to_i64(vm, v_h, "quantum-expectation-z-raw", &h) ||
            !vm_prov_to_i32(vm, v_q, "quantum-expectation-z-raw", &q))
            return 1;
        VmProvQDblHI32Fn fn = (VmProvQDblHI32Fn)(uintptr_t)vm_runtime_symbol("eshkol_quantum_expectation_z");
        vm_push(vm, FLOAT_VAL(fn ? fn(h, q) : vm_prov_nan()));
        return 1;
    }
    case 3053: { /* quantum-last-error-raw (ptr, i64) -> i32 */
        vm_prov_dispatch_last_error(
            vm,
            "quantum-last-error-raw",
            "eshkol_quantum_last_error",
            "Moonlab quantum runtime is unavailable on this VM host");
        return 1;
    }
    case 3054: { /* bell-chsh-raw (i32) -> double */
        Value v_n = vm_pop(vm);
        int32_t n = 0;
        if (!vm_prov_to_i32(vm, v_n, "bell-chsh-raw", &n)) return 1;
        VmProvQDblI32Fn fn = (VmProvQDblI32Fn)(uintptr_t)vm_runtime_symbol("eshkol_quantum_bell_chsh");
        vm_push(vm, FLOAT_VAL(fn ? fn(n) : vm_prov_nan()));
        return 1;
    }
    case 3055: { /* vqe-make-h2-hamiltonian-raw (double) -> i64 */
        Value v_d = vm_pop(vm);
        double d = 0.0;
        if (!vm_prov_to_double(vm, v_d, "vqe-make-h2-hamiltonian-raw", &d)) return 1;
        VmProvQI64DblFn fn = (VmProvQI64DblFn)(uintptr_t)vm_runtime_symbol("eshkol_vqe_make_h2_hamiltonian");
        vm_push(vm, INT_VAL(fn ? fn(d) : -1));
        return 1;
    }
    case 3056: { /* vqe-make-lih-hamiltonian-raw (double) -> i64 */
        Value v_d = vm_pop(vm);
        double d = 0.0;
        if (!vm_prov_to_double(vm, v_d, "vqe-make-lih-hamiltonian-raw", &d)) return 1;
        VmProvQI64DblFn fn = (VmProvQI64DblFn)(uintptr_t)vm_runtime_symbol("eshkol_vqe_make_lih_hamiltonian");
        vm_push(vm, INT_VAL(fn ? fn(d) : -1));
        return 1;
    }
    case 3057: { /* vqe-make-h2o-hamiltonian-raw () -> i64 */
        VmProvQI64VoidFn fn = (VmProvQI64VoidFn)(uintptr_t)vm_runtime_symbol("eshkol_vqe_make_h2o_hamiltonian");
        vm_push(vm, INT_VAL(fn ? fn() : -1));
        return 1;
    }
    case 3058: { /* vqe-pauli-create-raw (i32, i32, double, i32) -> i64 */
        Value v_hf = vm_pop(vm), v_nuc = vm_pop(vm), v_nt = vm_pop(vm), v_nq = vm_pop(vm);
        int32_t nq = 0, nt = 0, hf = 0; double nuc = 0.0;
        if (!vm_prov_to_i32(vm, v_nq, "vqe-pauli-create-raw", &nq) ||
            !vm_prov_to_i32(vm, v_nt, "vqe-pauli-create-raw", &nt) ||
            !vm_prov_to_double(vm, v_nuc, "vqe-pauli-create-raw", &nuc) ||
            !vm_prov_to_i32(vm, v_hf, "vqe-pauli-create-raw", &hf))
            return 1;
        VmProvQPauliCreateFn fn = (VmProvQPauliCreateFn)(uintptr_t)vm_runtime_symbol("eshkol_vqe_pauli_create");
        vm_push(vm, INT_VAL(fn ? fn(nq, nt, nuc, hf) : -1));
        return 1;
    }
    case 3059: { /* vqe-pauli-add-term-raw (i64, i32, double, ptr) -> i32 */
        Value v_ps = vm_pop(vm), v_coef = vm_pop(vm), v_idx = vm_pop(vm), v_h = vm_pop(vm);
        int64_t h = 0; int32_t idx = 0; double coef = 0.0; const char* ps = NULL;
        if (!vm_prov_to_i64(vm, v_h, "vqe-pauli-add-term-raw", &h) ||
            !vm_prov_to_i32(vm, v_idx, "vqe-pauli-add-term-raw", &idx) ||
            !vm_prov_to_double(vm, v_coef, "vqe-pauli-add-term-raw", &coef) ||
            !vm_prov_to_cstr(vm, v_ps, "vqe-pauli-add-term-raw", &ps))
            return 1;
        VmProvQPauliAddTermFn fn = (VmProvQPauliAddTermFn)(uintptr_t)vm_runtime_symbol("eshkol_vqe_pauli_add_term");
        vm_push(vm, INT_VAL(fn ? fn(h, idx, coef, ps) : -1));
        return 1;
    }
    case 3060: { /* vqe-qgt-compute-raw (i64, double, double, double, double) -> i64 */
        Value v_p3 = vm_pop(vm), v_p2 = vm_pop(vm), v_p1 = vm_pop(vm), v_p0 = vm_pop(vm), v_h = vm_pop(vm);
        int64_t h = 0; double p0 = 0.0, p1 = 0.0, p2 = 0.0, p3 = 0.0;
        if (!vm_prov_to_i64(vm, v_h, "vqe-qgt-compute-raw", &h) ||
            !vm_prov_to_double(vm, v_p0, "vqe-qgt-compute-raw", &p0) ||
            !vm_prov_to_double(vm, v_p1, "vqe-qgt-compute-raw", &p1) ||
            !vm_prov_to_double(vm, v_p2, "vqe-qgt-compute-raw", &p2) ||
            !vm_prov_to_double(vm, v_p3, "vqe-qgt-compute-raw", &p3))
            return 1;
        VmProvQQgtComputeFn fn = (VmProvQQgtComputeFn)(uintptr_t)vm_runtime_symbol("eshkol_vqe_qgt_compute");
        vm_push(vm, INT_VAL(fn ? fn(h, p0, p1, p2, p3) : -1));
        return 1;
    }
    case 3061: { /* vqe-qgt-get-raw (i64, i64) -> double */
        Value v_j = vm_pop(vm), v_i = vm_pop(vm);
        int64_t i = 0, j = 0;
        if (!vm_prov_to_i64(vm, v_i, "vqe-qgt-get-raw", &i) ||
            !vm_prov_to_i64(vm, v_j, "vqe-qgt-get-raw", &j))
            return 1;
        VmProvQQgtGetFn fn = (VmProvQQgtGetFn)(uintptr_t)vm_runtime_symbol("eshkol_vqe_qgt_get");
        vm_push(vm, FLOAT_VAL(fn ? fn(i, j) : vm_prov_nan()));
        return 1;
    }
    case 3062: { /* hamiltonian-destroy-raw (i64) -> void */
        Value v_h = vm_pop(vm);
        int64_t h = 0;
        if (!vm_prov_to_i64(vm, v_h, "hamiltonian-destroy-raw", &h)) return 1;
        VmProvQDestroyFn fn = (VmProvQDestroyFn)(uintptr_t)vm_runtime_symbol("eshkol_vqe_hamiltonian_destroy");
        if (fn) fn(h);
        vm_push(vm, vm_prov_void_val());
        return 1;
    }
    case 3063: { /* hamiltonian-exact-energy-raw (i64) -> double */
        Value v_h = vm_pop(vm);
        int64_t h = 0;
        if (!vm_prov_to_i64(vm, v_h, "hamiltonian-exact-energy-raw", &h)) return 1;
        VmProvQDblHFn fn = (VmProvQDblHFn)(uintptr_t)vm_runtime_symbol("eshkol_vqe_hamiltonian_exact_ground_energy");
        vm_push(vm, FLOAT_VAL(fn ? fn(h) : vm_prov_nan()));
        return 1;
    }
    case 3064: { /* vqe-optimize-raw (i64, i32) -> double */
        Value v_it = vm_pop(vm), v_h = vm_pop(vm);
        int64_t h = 0; int32_t it = 0;
        if (!vm_prov_to_i64(vm, v_h, "vqe-optimize-raw", &h) ||
            !vm_prov_to_i32(vm, v_it, "vqe-optimize-raw", &it))
            return 1;
        VmProvQDblHI32Fn fn = (VmProvQDblHI32Fn)(uintptr_t)vm_runtime_symbol("eshkol_vqe_optimize");
        vm_push(vm, FLOAT_VAL(fn ? fn(h, it) : vm_prov_nan()));
        return 1;
    }
    case 3065: { /* vqe-gradient-context-create-raw (i64) -> i64 */
        Value v_h = vm_pop(vm);
        int64_t h = 0;
        if (!vm_prov_to_i64(vm, v_h, "vqe-gradient-context-create-raw", &h)) return 1;
        VmProvQI64HFn fn = (VmProvQI64HFn)(uintptr_t)vm_runtime_symbol("eshkol_vqe_gradient_context_create");
        vm_push(vm, INT_VAL(fn ? fn(h) : -1));
        return 1;
    }
    case 3066: { /* vqe-gradient-context-destroy-raw (i64) -> void */
        Value v_h = vm_pop(vm);
        int64_t h = 0;
        if (!vm_prov_to_i64(vm, v_h, "vqe-gradient-context-destroy-raw", &h)) return 1;
        VmProvQDestroyFn fn = (VmProvQDestroyFn)(uintptr_t)vm_runtime_symbol("eshkol_vqe_gradient_context_destroy");
        if (fn) fn(h);
        vm_push(vm, vm_prov_void_val());
        return 1;
    }
    case 3067: { /* vqe-gradient-parameter-count-raw (i64) -> i64 */
        Value v_h = vm_pop(vm);
        int64_t h = 0;
        if (!vm_prov_to_i64(vm, v_h, "vqe-gradient-parameter-count-raw", &h)) return 1;
        VmProvQI64HFn fn = (VmProvQI64HFn)(uintptr_t)vm_runtime_symbol("eshkol_vqe_gradient_parameter_count");
        vm_push(vm, INT_VAL(fn ? fn(h) : -1));
        return 1;
    }
    case 3068: { /* vqe-gradient-set-parameter-raw (i64, i32, double) -> i32 */
        Value v_val = vm_pop(vm), v_idx = vm_pop(vm), v_h = vm_pop(vm);
        int64_t h = 0; int32_t idx = 0; double val = 0.0;
        if (!vm_prov_to_i64(vm, v_h, "vqe-gradient-set-parameter-raw", &h) ||
            !vm_prov_to_i32(vm, v_idx, "vqe-gradient-set-parameter-raw", &idx) ||
            !vm_prov_to_double(vm, v_val, "vqe-gradient-set-parameter-raw", &val))
            return 1;
        VmProvQRotFn fn = (VmProvQRotFn)(uintptr_t)vm_runtime_symbol("eshkol_vqe_gradient_set_parameter");
        vm_push(vm, INT_VAL(fn ? fn(h, idx, val) : -1));
        return 1;
    }
    case 3069: { /* vqe-gradient-compute-raw (i64) -> i32 */
        Value v_h = vm_pop(vm);
        int64_t h = 0;
        if (!vm_prov_to_i64(vm, v_h, "vqe-gradient-compute-raw", &h)) return 1;
        VmProvQI32HFn fn = (VmProvQI32HFn)(uintptr_t)vm_runtime_symbol("eshkol_vqe_gradient_compute");
        vm_push(vm, INT_VAL(fn ? fn(h) : -1));
        return 1;
    }
    case 3070: { /* vqe-gradient-get-raw (i64, i32) -> double */
        Value v_idx = vm_pop(vm), v_h = vm_pop(vm);
        int64_t h = 0; int32_t idx = 0;
        if (!vm_prov_to_i64(vm, v_h, "vqe-gradient-get-raw", &h) ||
            !vm_prov_to_i32(vm, v_idx, "vqe-gradient-get-raw", &idx))
            return 1;
        VmProvQDblHI32Fn fn = (VmProvQDblHI32Fn)(uintptr_t)vm_runtime_symbol("eshkol_vqe_gradient_get");
        vm_push(vm, FLOAT_VAL(fn ? fn(h, idx) : vm_prov_nan()));
        return 1;
    }
    case 3071: { /* qexpect-create-raw (i32) -> i64 */
        Value v_nq = vm_pop(vm);
        int32_t nq = 0;
        if (!vm_prov_to_i32(vm, v_nq, "qexpect-create-raw", &nq)) return 1;
        VmProvQCreateFn fn = (VmProvQCreateFn)(uintptr_t)vm_runtime_symbol("eshkol_qexpect_create");
        vm_push(vm, INT_VAL(fn ? fn(nq) : -1));
        return 1;
    }
    case 3072: { /* qexpect-destroy-raw (i64) -> void */
        Value v_h = vm_pop(vm);
        int64_t h = 0;
        if (!vm_prov_to_i64(vm, v_h, "qexpect-destroy-raw", &h)) return 1;
        VmProvQDestroyFn fn = (VmProvQDestroyFn)(uintptr_t)vm_runtime_symbol("eshkol_qexpect_destroy");
        if (fn) fn(h);
        vm_push(vm, vm_prov_void_val());
        return 1;
    }
    case 3073: { /* qexpect-add-gate-raw (i64, i32, i32, i32, i32, double) -> i32 */
        Value v_coef = vm_pop(vm), v_param = vm_pop(vm), v_q1 = vm_pop(vm);
        Value v_q0 = vm_pop(vm), v_kind = vm_pop(vm), v_h = vm_pop(vm);
        int64_t h = 0; int32_t kind = 0, q0 = 0, q1 = 0, param = 0; double coef = 0.0;
        if (!vm_prov_to_i64(vm, v_h, "qexpect-add-gate-raw", &h) ||
            !vm_prov_to_i32(vm, v_kind, "qexpect-add-gate-raw", &kind) ||
            !vm_prov_to_i32(vm, v_q0, "qexpect-add-gate-raw", &q0) ||
            !vm_prov_to_i32(vm, v_q1, "qexpect-add-gate-raw", &q1) ||
            !vm_prov_to_i32(vm, v_param, "qexpect-add-gate-raw", &param) ||
            !vm_prov_to_double(vm, v_coef, "qexpect-add-gate-raw", &coef))
            return 1;
        VmProvQExpectAddGateFn fn = (VmProvQExpectAddGateFn)(uintptr_t)vm_runtime_symbol("eshkol_qexpect_add_gate");
        vm_push(vm, INT_VAL(fn ? fn(h, kind, q0, q1, param, coef) : -1));
        return 1;
    }
    case 3074: { /* qexpect-add-term-raw (i64, double, ptr) -> i32 */
        Value v_paulis = vm_pop(vm), v_coef = vm_pop(vm), v_h = vm_pop(vm);
        int64_t h = 0; double coef = 0.0; const char* paulis = NULL;
        if (!vm_prov_to_i64(vm, v_h, "qexpect-add-term-raw", &h) ||
            !vm_prov_to_double(vm, v_coef, "qexpect-add-term-raw", &coef) ||
            !vm_prov_to_cstr(vm, v_paulis, "qexpect-add-term-raw", &paulis))
            return 1;
        VmProvQExpectAddTermFn fn = (VmProvQExpectAddTermFn)(uintptr_t)vm_runtime_symbol("eshkol_qexpect_add_term");
        vm_push(vm, INT_VAL(fn ? fn(h, coef, paulis) : -1));
        return 1;
    }
    case 3075: { /* qexpect-parameter-count-raw (i64) -> i64 */
        Value v_h = vm_pop(vm);
        int64_t h = 0;
        if (!vm_prov_to_i64(vm, v_h, "qexpect-parameter-count-raw", &h)) return 1;
        VmProvQI64HFn fn = (VmProvQI64HFn)(uintptr_t)vm_runtime_symbol("eshkol_qexpect_parameter_count");
        vm_push(vm, INT_VAL(fn ? fn(h) : -1));
        return 1;
    }

    /* ═══════════════════════════════════════════════════════════════════
     * Moonlab PQC ML-KEM (lib/agent/pqc.esk): 3080..3083 (4 externs)
     * ═══════════════════════════════════════════════════════════════════ */

    case 3080: { /* mlkem-keygen-raw (i32, ptr, ptr) -> i32 */
        Value v_sk = vm_pop(vm), v_pk = vm_pop(vm), v_level = vm_pop(vm);
        int32_t level = 0;
        if (!vm_prov_to_i32(vm, v_level, "mlkem-keygen-raw", &level)) return 1;
        VmProvMlkemKeygenFn fn = (VmProvMlkemKeygenFn)(uintptr_t)vm_runtime_symbol("eshkol_mlkem_keygen");
        if (!fn) {
            vm_push(vm, INT_VAL(-1));
            return 1;
        }
        VmBytevector* pk_bv = vm_value_as_bytevector(vm, v_pk);
        VmBytevector* sk_bv = vm_value_as_bytevector(vm, v_sk);
        VmProvBvBridge pk_br = {0}, sk_br = {0};
        if (!vm_prov_bv_bridge_init(&pk_br, pk_bv) ||
            !vm_prov_bv_bridge_init(&sk_br, sk_bv)) {
            vm_prov_bv_bridge_free(&pk_br);
            vm_prov_bv_bridge_free(&sk_br);
            vm_raise_error_msg(vm, "mlkem-keygen-raw: bytevector bridge allocation failed");
            return 1;
        }
        int32_t rc = fn(level, pk_br.raw, sk_br.raw);
        if (rc == 0) {
            vm_prov_bv_bridge_copy_back(&pk_br, pk_bv);
            vm_prov_bv_bridge_copy_back(&sk_br, sk_bv);
        }
        vm_prov_bv_bridge_free(&pk_br);
        vm_prov_bv_bridge_free(&sk_br);
        vm_push(vm, INT_VAL(rc));
        return 1;
    }
    case 3081: { /* mlkem-encaps-raw (i32, ptr, ptr, ptr) -> i32 */
        Value v_pk = vm_pop(vm), v_ss = vm_pop(vm), v_ct = vm_pop(vm), v_level = vm_pop(vm);
        int32_t level = 0;
        if (!vm_prov_to_i32(vm, v_level, "mlkem-encaps-raw", &level)) return 1;
        VmProvMlkemEncapsFn fn = (VmProvMlkemEncapsFn)(uintptr_t)vm_runtime_symbol("eshkol_mlkem_encaps");
        if (!fn) {
            vm_push(vm, INT_VAL(-1));
            return 1;
        }
        VmBytevector* ct_bv = vm_value_as_bytevector(vm, v_ct);
        VmBytevector* ss_bv = vm_value_as_bytevector(vm, v_ss);
        VmBytevector* pk_bv = vm_value_as_bytevector(vm, v_pk);
        VmProvBvBridge ct_br = {0}, ss_br = {0}, pk_br = {0};
        if (!vm_prov_bv_bridge_init(&ct_br, ct_bv) ||
            !vm_prov_bv_bridge_init(&ss_br, ss_bv) ||
            !vm_prov_bv_bridge_init(&pk_br, pk_bv)) {
            vm_prov_bv_bridge_free(&ct_br);
            vm_prov_bv_bridge_free(&ss_br);
            vm_prov_bv_bridge_free(&pk_br);
            vm_raise_error_msg(vm, "mlkem-encaps-raw: bytevector bridge allocation failed");
            return 1;
        }
        int32_t rc = fn(level, ct_br.raw, ss_br.raw, pk_br.raw);
        if (rc == 0) {
            vm_prov_bv_bridge_copy_back(&ct_br, ct_bv);
            vm_prov_bv_bridge_copy_back(&ss_br, ss_bv);
        }
        vm_prov_bv_bridge_free(&ct_br);
        vm_prov_bv_bridge_free(&ss_br);
        vm_prov_bv_bridge_free(&pk_br);
        vm_push(vm, INT_VAL(rc));
        return 1;
    }
    case 3082: { /* mlkem-decaps-raw (i32, ptr, ptr, ptr) -> i32 */
        Value v_sk = vm_pop(vm), v_ct = vm_pop(vm), v_ss = vm_pop(vm), v_level = vm_pop(vm);
        int32_t level = 0;
        if (!vm_prov_to_i32(vm, v_level, "mlkem-decaps-raw", &level)) return 1;
        VmProvMlkemDecapsFn fn = (VmProvMlkemDecapsFn)(uintptr_t)vm_runtime_symbol("eshkol_mlkem_decaps");
        if (!fn) {
            vm_push(vm, INT_VAL(-1));
            return 1;
        }
        VmBytevector* ss_bv = vm_value_as_bytevector(vm, v_ss);
        VmBytevector* ct_bv = vm_value_as_bytevector(vm, v_ct);
        VmBytevector* sk_bv = vm_value_as_bytevector(vm, v_sk);
        VmProvBvBridge ss_br = {0}, ct_br = {0}, sk_br = {0};
        if (!vm_prov_bv_bridge_init(&ss_br, ss_bv) ||
            !vm_prov_bv_bridge_init(&ct_br, ct_bv) ||
            !vm_prov_bv_bridge_init(&sk_br, sk_bv)) {
            vm_prov_bv_bridge_free(&ss_br);
            vm_prov_bv_bridge_free(&ct_br);
            vm_prov_bv_bridge_free(&sk_br);
            vm_raise_error_msg(vm, "mlkem-decaps-raw: bytevector bridge allocation failed");
            return 1;
        }
        int32_t rc = fn(level, ss_br.raw, ct_br.raw, sk_br.raw);
        if (rc == 0) {
            vm_prov_bv_bridge_copy_back(&ss_br, ss_bv);
        }
        vm_prov_bv_bridge_free(&ss_br);
        vm_prov_bv_bridge_free(&ct_br);
        vm_prov_bv_bridge_free(&sk_br);
        vm_push(vm, INT_VAL(rc));
        return 1;
    }
    case 3083: { /* mlkem-last-error-raw (ptr, i64) -> i32 */
        vm_prov_dispatch_last_error(
            vm,
            "mlkem-last-error-raw",
            "eshkol_mlkem_last_error",
            "Moonlab ML-KEM runtime is unavailable on this VM host");
        return 1;
    }

    default:
        return 0;
    }
}

#endif /* VM_PROVIDER_EXT_C_INCLUDED */
