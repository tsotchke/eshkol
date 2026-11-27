#if defined(__STRICT_ANSI__) && !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "eshkol/backend/vm_host_ops.h"

#if defined(__EMSCRIPTEN__)
#include <emscripten/emscripten.h>
#elif defined(_WIN32)
#include <windows.h>
#endif
#include <time.h>

static const VmHostPolicy vm_host_wasm_policy = {0};

static VmHostResult vm_host_wasm_authorize(const VmHostPolicy *policy,
                                            VmHostCapability capability) {
    (void)policy;
    return vm_host_refusal(capability);
}

static VmHostResult vm_host_wasm_open(const VmHostPolicy *policy, const char *path,
                                     VmHostOpenMode mode, FILE **out) {
    (void)path;
    if (out) *out = NULL;
    return vm_host_wasm_authorize(policy, vm_host_open_capability(mode));
}

static VmHostResult vm_host_wasm_path(const VmHostPolicy *policy, const char *path,
                                     VmHostPathOp op, int *out) {
    (void)path;
    if (out) *out = 0;
    return vm_host_wasm_authorize(policy, vm_host_path_capability(op));
}

static VmHostResult vm_host_wasm_list(const VmHostPolicy *policy, const char *path,
                                     VmHostVisitName visit, void *context) {
    (void)path;
    (void)visit;
    (void)context;
    return vm_host_wasm_authorize(policy, VM_HOST_FILE_READ);
}

static VmHostResult vm_host_wasm_export(const VmHostPolicy *policy, const char *path,
                                       const int64_t *shape, int rank,
                                       const double *data, int64_t count) {
    (void)path;
    (void)shape;
    (void)rank;
    (void)data;
    (void)count;
    return vm_host_wasm_authorize(policy, VM_HOST_FILE_WRITE);
}

static VmHostResult vm_host_wasm_clock(VmHostClock clock, int64_t *out) {
    if (!out) return vm_host_result(VM_HOST_ERR_INVALID);
    *out = 0;
    if (clock == VM_HOST_MONOTONIC) {
#if defined(__EMSCRIPTEN__)
        double milliseconds = emscripten_get_now();
        if (!(milliseconds >= 0.0 && milliseconds < 9223372036854.0))
            return vm_host_result(VM_HOST_ERR_IO);
        *out = (int64_t)(milliseconds * 1000000.0);
        return vm_host_result(VM_HOST_OK);
#elif defined(_WIN32)
        uint64_t milliseconds = GetTickCount64();
        if (milliseconds > (uint64_t)INT64_MAX / 1000000)
            return vm_host_result(VM_HOST_ERR_IO);
        *out = (int64_t)milliseconds * 1000000;
        return vm_host_result(VM_HOST_OK);
#endif
    } else if (clock != VM_HOST_WALL) {
        return vm_host_result(VM_HOST_ERR_INVALID);
    }

    struct timespec now;
    int available;
    if (clock == VM_HOST_WALL) {
        available = timespec_get(&now, TIME_UTC) == TIME_UTC;
    } else {
#if !defined(__EMSCRIPTEN__) && !defined(_WIN32)
        available = clock_gettime(CLOCK_MONOTONIC, &now) == 0;
#else
        available = 0;
#endif
    }
    if (!available ||
        now.tv_sec >= INT64_MAX / VM_HOST_JIFFIES_PER_SECOND ||
        now.tv_sec < INT64_MIN / VM_HOST_JIFFIES_PER_SECOND)
        return vm_host_result(VM_HOST_ERR_IO);
    *out = (int64_t)now.tv_sec * VM_HOST_JIFFIES_PER_SECOND + now.tv_nsec;
    return vm_host_result(VM_HOST_OK);
}

const VmHostOps vm_host_ops_wasm = {
    .policy = &vm_host_wasm_policy,
    .authorize = vm_host_wasm_authorize,
    .open = vm_host_wasm_open,
    .path = vm_host_wasm_path,
    .list = vm_host_wasm_list,
    .export_tensor = vm_host_wasm_export,
    .clock = vm_host_wasm_clock,
    .uniform = vm_host_prng_uniform,
    .integer = vm_host_prng_integer,
    .normal = vm_host_prng_normal
};
