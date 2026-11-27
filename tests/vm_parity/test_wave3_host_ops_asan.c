#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE
#endif
#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif
#include <assert.h>
#include <string.h>

#include "eshkol/backend/vm_host_ops.h"
#include "vm_host_ops_wasm.c"

#ifndef __EMSCRIPTEN__
#include "vm_host_ops_hosted.c"

static unsigned runtime_grants = VM_HOST_FILE_READ | VM_HOST_FILE_WRITE;
static int export_calls;

/* Observe the shared hosted policy boundary with a narrow-only test store. */
int eshkol_capability_require(const char *name) {
    unsigned bit = strcmp(name, "file-read") == 0 ? VM_HOST_FILE_READ : VM_HOST_FILE_WRITE;
    assert(bit == VM_HOST_FILE_READ || strcmp(name, "file-write") == 0);
    return (runtime_grants & bit) != 0;
}

int eshkol_onnx_export(const char *path, const char **names, const int64_t **shapes,
                       const int *ranks, const double **data, const int64_t *counts,
                       int tensors) {
    assert(tensors == 1 && strcmp(names[0], "tensor") == 0);
    assert(ranks[0] == 1 && shapes[0][0] == 2 && counts[0] == 2);
    assert(data[0][0] == 1.0 && data[0][1] == 2.0);
    FILE *stream = fopen(path, "wb");
    assert(stream != NULL);
    assert(fputs("tensor", stream) >= 0 && fclose(stream) == 0);
    export_calls++;
    return 0;
}
#endif

_Static_assert(_Generic(&vm_host_ops_wasm, const VmHostOps *: 1, default: 0),
               "browser vtable must be const");
_Static_assert(_Generic(vm_host_ops_wasm.policy, const VmHostPolicy *: 1, default: 0),
               "browser policy must be const");

static int visit_name(void *context, const char *name, size_t length) {
    assert(length == strlen(name));
    if (strcmp(name, "data") == 0) (*(int *)context)++;
    return 1;
}

static void refused(VmHostResult result, VmHostCapability capability,
                    const char *expected) {
    assert(result.code == VM_HOST_ERR_CAPABILITY_DENIED);
    assert(result.capability == capability);
    assert(strcmp(result.message, expected) == 0);
}

static void clocks(const VmHostOps *ops) {
    int64_t prior, now, wall;
    assert(ops->clock(VM_HOST_MONOTONIC, &prior).code == VM_HOST_OK);
    assert(prior >= 0);
    for (int i = 0; i < 128; i++) {
        assert(ops->clock(VM_HOST_MONOTONIC, &now).code == VM_HOST_OK);
        assert(now >= prior);
        prior = now;
    }
    assert(ops->clock(VM_HOST_WALL, &wall).code == VM_HOST_OK);
    assert(wall / VM_HOST_JIFFIES_PER_SECOND > INT64_C(1600000000));
    assert(ops->clock((VmHostClock)99, &wall).code == VM_HOST_ERR_INVALID);
    assert(wall == 0);
}

static void prng(void) {
    VmHostPrng first, second;
    vm_host_prng_seed(&first, 42);
    vm_host_prng_seed(&second, 42);
    assert(vm_host_prng_step(&first) == UINT64_C(209565157052673));
    assert(vm_host_prng_step(&first) == UINT64_C(96461890741112));
    for (int i = 0; i < 2; i++) (void)vm_host_prng_step(&second);
    for (int i = 0; i < 1024; i++) {
        int64_t sample = vm_host_prng_integer(&first, -17, 13);
        assert(sample >= -17 && sample < 13);
        assert(sample == vm_host_prng_integer(&second, -17, 13));
        double normal = vm_host_ops_wasm.normal(&first);
#ifndef __EMSCRIPTEN__
        assert(isfinite(normal) && normal == vm_host_ops_hosted.normal(&second));
#else
        assert(isfinite(normal) && normal == vm_host_ops_wasm.normal(&second));
#endif
        assert(vm_host_prng_integer(&first, INT64_MIN, INT64_MAX) ==
               vm_host_prng_integer(&second, INT64_MIN, INT64_MAX));
    }
    first.state = UINT64_C(0x615c0e462aa9);
    assert(isfinite(vm_host_prng_normal(&first)));
}

static void wasm_refusals(void) {
    const VmHostOps *ops = &vm_host_ops_wasm;
    const VmHostPolicy forged = {VM_HOST_FILE_READ | VM_HOST_FILE_WRITE | VM_HOST_OS};
    const VmHostPolicy *policies[] = {ops->policy, &forged, NULL};
    const char path[] = "guest-supplied-private-name";
    const VmHostPathOp read_ops[] = {
        VM_HOST_PATH_READABLE, VM_HOST_PATH_DIRECTORY, VM_HOST_PATH_EXISTS
    };
    const VmHostPathOp write_ops[] = {
        VM_HOST_PATH_WRITABLE, VM_HOST_PATH_MKDIR, VM_HOST_PATH_RMDIR, VM_HOST_PATH_DELETE
    };
    for (size_t i = 0; i < sizeof(policies) / sizeof(policies[0]); i++) {
        const VmHostPolicy *policy = policies[i];
        FILE *file = stdout;
        int answer = 7, visited = 0;
        refused(ops->open(policy, path, VM_HOST_OPEN_READ, &file),
                VM_HOST_FILE_READ, "capability denied: file-read");
        assert(file == NULL);
        for (int mode = VM_HOST_OPEN_WRITE; mode <= VM_HOST_OPEN_APPEND; mode++) {
            file = stdout;
            refused(ops->open(policy, path, (VmHostOpenMode)mode, &file),
                    VM_HOST_FILE_WRITE, "capability denied: file-write");
            assert(file == NULL);
        }
        for (size_t op = 0; op < sizeof(read_ops) / sizeof(read_ops[0]); op++) {
            answer = 7;
            refused(ops->path(policy, path, read_ops[op], &answer),
                    VM_HOST_FILE_READ, "capability denied: file-read");
            assert(answer == 0);
        }
        for (size_t op = 0; op < sizeof(write_ops) / sizeof(write_ops[0]); op++) {
            answer = 7;
            refused(ops->path(policy, path, write_ops[op], &answer),
                    VM_HOST_FILE_WRITE, "capability denied: file-write");
            assert(answer == 0);
        }
        refused(ops->list(policy, path, visit_name, &visited),
                VM_HOST_FILE_READ, "capability denied: file-read");
        assert(visited == 0);
        refused(ops->export_tensor(policy, path, NULL, -1, NULL, -1),
                VM_HOST_FILE_WRITE, "capability denied: file-write");
        refused(ops->authorize(policy, VM_HOST_OS), VM_HOST_OS, "capability denied: os");
        assert(ops->policy->ceiling == 0);
    }
}

#ifndef __EMSCRIPTEN__
static void hosted_success(void) {
    const VmHostOps *ops = &vm_host_ops_hosted;
    const VmHostPolicy *policy = ops->policy;
    const VmHostPolicy read_only = {VM_HOST_FILE_READ};
    char directory[] = ".scratch/wave3-host-ops-XXXXXX";
    assert(mkdtemp(directory) != NULL);
    char path[sizeof(directory) + 6];
    assert(snprintf(path, sizeof(path), "%s/data", directory) > 0);

    int answer = 0;
    assert(ops->path(policy, directory, VM_HOST_PATH_DIRECTORY, &answer).code == VM_HOST_OK);
    assert(answer);
    FILE *file = NULL;
    assert(ops->open(policy, path, VM_HOST_OPEN_WRITE, &file).code == VM_HOST_OK);
    assert(file && fwrite("a\0", 1, 2, file) == 2 && fclose(file) == 0);
    assert(ops->open(policy, path, VM_HOST_OPEN_APPEND, &file).code == VM_HOST_OK);
    assert(file && fputs("b", file) >= 0 && fclose(file) == 0);
    assert(ops->open(policy, path, VM_HOST_OPEN_READ, &file).code == VM_HOST_OK);
    assert(file && fgetc(file) == 'a' && fgetc(file) == 0 && fgetc(file) == 'b');
    assert(fgetc(file) == EOF && fclose(file) == 0);
    assert(ops->path(policy, path, VM_HOST_PATH_READABLE, &answer).code == VM_HOST_OK && answer);
    assert(ops->path(policy, path, VM_HOST_PATH_WRITABLE, &answer).code == VM_HOST_OK && answer);

    int visited = 0;
    assert(ops->list(policy, directory, visit_name, &visited).code == VM_HOST_OK && visited == 1);
    int64_t shape[] = {2};
    double values[] = {1, 2};
    refused(ops->export_tensor(&read_only, path, shape, 1, values, 2),
            VM_HOST_FILE_WRITE, "capability denied: file-write");
    assert(export_calls == 0);
    assert(ops->export_tensor(policy, path, shape, 1, values, 2).code == VM_HOST_OK);
    assert(export_calls == 1);
    assert(ops->path(policy, path, VM_HOST_PATH_DELETE, &answer).code == VM_HOST_OK && answer);

    assert(ops->path(policy, path, VM_HOST_PATH_MKDIR, &answer).code == VM_HOST_OK && answer);
    assert(ops->path(policy, path, VM_HOST_PATH_RMDIR, &answer).code == VM_HOST_OK && answer);
    assert(ops->path(policy, directory, VM_HOST_PATH_RMDIR, &answer).code == VM_HOST_OK && answer);

    runtime_grants &= VM_HOST_FILE_READ;
    refused(ops->open(policy, path, VM_HOST_OPEN_WRITE, &file),
            VM_HOST_FILE_WRITE, "capability denied: file-write");
    assert(file == NULL);
    assert(ops->path(policy, path, VM_HOST_PATH_EXISTS, &answer).code == VM_HOST_OK && !answer);
    runtime_grants = 0;
    refused(ops->open(policy, path, VM_HOST_OPEN_READ, &file),
            VM_HOST_FILE_READ, "capability denied: file-read");
    assert(file == NULL);
}
#endif

int main(void) {
    wasm_refusals();
    clocks(&vm_host_ops_wasm);
    prng();
#ifndef __EMSCRIPTEN__
    hosted_success();
    clocks(&vm_host_ops_hosted);
#endif
    puts("Wave 3 host operations passed");
    return 0;
}
