#ifndef ESHKOL_BACKEND_VM_HOST_OPS_H
#define ESHKOL_BACKEND_VM_HOST_OPS_H

#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#include "eshkol/core/prng_state.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    VM_HOST_OK = 0,
    VM_HOST_ERR_CAPABILITY_DENIED,
    VM_HOST_ERR_IO,
    VM_HOST_ERR_INVALID
} VmHostCode;

typedef enum {
    VM_HOST_FILE_READ = 1,
    VM_HOST_FILE_WRITE = 2,
    VM_HOST_OS = 4
} VmHostCapability;

typedef struct {
    VmHostCode code;
    VmHostCapability capability;
    const char *message; /* Static diagnostic text, independent of guest data. */
} VmHostResult;

/* Owned by the trusted embedder. Publish with static or VM-long lifetime
 * and keep both the table and its policy immutable while any VM uses them.
 * The hosted table intersects this ceiling with the live runtime store.
 * The browser table has a permanently empty filesystem and OS ceiling. */
typedef struct {
    unsigned ceiling;
    /* Per-VM context.  The browser backend uses this for its private MEMFS
     * workspace; hosted policies leave it NULL. */
    void *opaque;
} VmHostPolicy;

typedef struct {
    int enabled;
    char root[128];
} VmGuestFilesystem;

/* The WASM backend creates one private in-memory workspace per VM instance.
 * These are no-ops on non-Emscripten WASM, where the default remains deny. */
int vm_guest_filesystem_init(VmHostPolicy *policy, VmGuestFilesystem *workspace);
void vm_guest_filesystem_dispose(VmHostPolicy *policy, VmGuestFilesystem *workspace);

typedef enum {
    VM_HOST_OPEN_READ,
    VM_HOST_OPEN_WRITE,
    VM_HOST_OPEN_APPEND
} VmHostOpenMode;

typedef enum {
    VM_HOST_PATH_READABLE,
    VM_HOST_PATH_WRITABLE,
    VM_HOST_PATH_DIRECTORY,
    VM_HOST_PATH_MKDIR,
    VM_HOST_PATH_RMDIR,
    VM_HOST_PATH_DELETE,
    VM_HOST_PATH_EXISTS
} VmHostPathOp;

typedef enum {
    VM_HOST_MONOTONIC,
    VM_HOST_WALL
} VmHostClock;

#define VM_HOST_JIFFIES_PER_SECOND INT64_C(1000000000)

/* A directory visitor returns zero to stop with an I/O result. Names are
 * valid only for the call; enumeration includes "." and "..". */
typedef int (*VmHostVisitName)(void *context, const char *name, size_t length);

typedef struct {
    uint64_t state;
} VmHostPrng;

typedef struct VmHostOps {
    const VmHostPolicy *policy;
    VmHostResult (*authorize)(const VmHostPolicy *, VmHostCapability);
    /* A successful open transfers ownership of a C stream to the caller. */
    VmHostResult (*open)(const VmHostPolicy *, const char *, VmHostOpenMode, FILE **);
    VmHostResult (*path)(const VmHostPolicy *, const char *, VmHostPathOp, int *);
    VmHostResult (*list)(const VmHostPolicy *, const char *, VmHostVisitName, void *);
    VmHostResult (*export_tensor)(const VmHostPolicy *, const char *, const int64_t *,
                                  int, const double *, int64_t);
    VmHostResult (*clock)(VmHostClock, int64_t *);
    double (*uniform)(VmHostPrng *);
    int64_t (*integer)(VmHostPrng *, int64_t, int64_t);
    double (*normal)(VmHostPrng *);
} VmHostOps;

extern const VmHostOps vm_host_ops_hosted;
extern const VmHostOps vm_host_ops_wasm;

static inline VmHostResult vm_host_result(VmHostCode code) {
    const char *message = code == VM_HOST_OK ? NULL :
        code == VM_HOST_ERR_INVALID ? "invalid host operation" : "host operation failed";
    VmHostResult result = {code, (VmHostCapability)0, message};
    return result;
}

static inline VmHostResult vm_host_refusal(VmHostCapability capability) {
    const char *message = "capability denied: os";
    if (capability == VM_HOST_FILE_READ) message = "capability denied: file-read";
    if (capability == VM_HOST_FILE_WRITE) message = "capability denied: file-write";
    VmHostResult result = {VM_HOST_ERR_CAPABILITY_DENIED, capability, message};
    return result;
}

static inline VmHostCapability vm_host_open_capability(VmHostOpenMode mode) {
    return mode == VM_HOST_OPEN_READ ? VM_HOST_FILE_READ : VM_HOST_FILE_WRITE;
}

static inline VmHostCapability vm_host_path_capability(VmHostPathOp op) {
    switch (op) {
    case VM_HOST_PATH_READABLE:
    case VM_HOST_PATH_DIRECTORY:
    case VM_HOST_PATH_EXISTS:
        return VM_HOST_FILE_READ;
    default:
        return VM_HOST_FILE_WRITE;
    }
}

/* Caller-owned 48-bit stream with the hosted srand48 draw conventions. */
static inline void vm_host_prng_seed(VmHostPrng *prng, int64_t seed) {
    prng->state = eshkol_prng_state_seed(seed);
}

static inline uint64_t vm_host_prng_step(VmHostPrng *prng) {
    (void)eshkol_prng_state_random(&prng->state);
    return prng->state;
}

static inline double vm_host_prng_uniform(VmHostPrng *prng) {
    return eshkol_prng_state_random(&prng->state);
}

/* The caller supplies low < high. Unsigned subtraction covers the full
 * signed interval without overflowing either signed bound. */
static inline int64_t vm_host_prng_integer(VmHostPrng *prng, int64_t low, int64_t high) {
    uint64_t range = (uint64_t)high - (uint64_t)low;
    uint64_t draw = vm_host_prng_step(prng) >> 17;
    return low + (int64_t)(draw % range);
}

static inline double vm_host_prng_normal(VmHostPrng *prng) {
    double u1 = vm_host_prng_uniform(prng);
    double u2 = vm_host_prng_uniform(prng);
    return sqrt(-2.0 * log(u1 > 0.0 ? u1 : DBL_MIN)) *
           cos(6.28318530717958647692 * u2);
}

#ifdef __cplusplus
}
#endif

#endif
