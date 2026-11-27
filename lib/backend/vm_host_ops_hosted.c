#if defined(__STRICT_ANSI__) && !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "eshkol/backend/vm_host_ops.h"

#include <errno.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

#ifdef _WIN32
#include <direct.h>
#include <io.h>
#include <windows.h>
#else
#include <dirent.h>
#include <unistd.h>
#endif

/* The hosted runtime owns the process policy used by JIT and AOT. */
extern int eshkol_capability_require(const char *name);
extern int eshkol_onnx_export(const char *, const char **, const int64_t **,
                              const int *, const double **, const int64_t *, int);

static const VmHostPolicy vm_host_hosted_policy = {
    VM_HOST_FILE_READ | VM_HOST_FILE_WRITE
};

int vm_guest_filesystem_init(VmHostPolicy *policy, VmGuestFilesystem *workspace) {
    if (policy) policy->opaque = NULL;
    if (workspace) memset(workspace, 0, sizeof(*workspace));
    return 1;
}

void vm_guest_filesystem_dispose(VmHostPolicy *policy, VmGuestFilesystem *workspace) {
    (void)workspace;
    if (policy) policy->opaque = NULL;
}

static VmHostResult vm_host_hosted_authorize(const VmHostPolicy *policy,
                                              VmHostCapability capability) {
    const char *name;
    switch (capability) {
    case VM_HOST_FILE_READ: name = "file-read"; break;
    case VM_HOST_FILE_WRITE: name = "file-write"; break;
    default: return vm_host_refusal(capability);
    }
    if (!policy || !(policy->ceiling & (unsigned)capability) ||
        !eshkol_capability_require(name))
        return vm_host_refusal(capability);
    return vm_host_result(VM_HOST_OK);
}

static VmHostResult vm_host_hosted_open(const VmHostPolicy *policy, const char *path,
                                       VmHostOpenMode mode, FILE **out) {
    if (out) *out = NULL;
    VmHostResult result = vm_host_hosted_authorize(policy, vm_host_open_capability(mode));
    if (result.code != VM_HOST_OK) return result;
    if (!out || !path || mode < VM_HOST_OPEN_READ || mode > VM_HOST_OPEN_APPEND)
        return vm_host_result(VM_HOST_ERR_INVALID);
    static const char *const modes[] = {"rb", "wb", "ab"};
    *out = fopen(path, modes[mode]);
    return vm_host_result(*out ? VM_HOST_OK : VM_HOST_ERR_IO);
}

static VmHostResult vm_host_hosted_path(const VmHostPolicy *policy, const char *path,
                                       VmHostPathOp op, int *out) {
    if (out) *out = 0;
    VmHostResult result = vm_host_hosted_authorize(policy, vm_host_path_capability(op));
    if (result.code != VM_HOST_OK) return result;
    if (!out || !path) return vm_host_result(VM_HOST_ERR_INVALID);
#ifdef _WIN32
    struct _stat info;
    switch (op) {
    case VM_HOST_PATH_READABLE: *out = _access(path, 4) == 0; break;
    case VM_HOST_PATH_WRITABLE: *out = _access(path, 2) == 0; break;
    case VM_HOST_PATH_EXISTS: *out = _access(path, 0) == 0; break;
    case VM_HOST_PATH_DIRECTORY:
        *out = _stat(path, &info) == 0 && (info.st_mode & _S_IFMT) == _S_IFDIR;
        break;
    case VM_HOST_PATH_MKDIR: *out = _mkdir(path) == 0; break;
    case VM_HOST_PATH_RMDIR: *out = _rmdir(path) == 0; break;
    case VM_HOST_PATH_DELETE: *out = remove(path) == 0; break;
    default: return vm_host_result(VM_HOST_ERR_INVALID);
    }
#else
    struct stat info;
    switch (op) {
    case VM_HOST_PATH_READABLE: *out = access(path, R_OK) == 0; break;
    case VM_HOST_PATH_WRITABLE: *out = access(path, W_OK) == 0; break;
    case VM_HOST_PATH_EXISTS: *out = access(path, F_OK) == 0; break;
    case VM_HOST_PATH_DIRECTORY:
        *out = stat(path, &info) == 0 && S_ISDIR(info.st_mode);
        break;
    case VM_HOST_PATH_MKDIR: *out = mkdir(path, 0755) == 0; break;
    case VM_HOST_PATH_RMDIR: *out = rmdir(path) == 0; break;
    case VM_HOST_PATH_DELETE: *out = remove(path) == 0; break;
    default: return vm_host_result(VM_HOST_ERR_INVALID);
    }
#endif
    return vm_host_result(VM_HOST_OK);
}

static VmHostResult vm_host_hosted_list(const VmHostPolicy *policy, const char *path,
                                       VmHostVisitName visit, void *context) {
    VmHostResult result = vm_host_hosted_authorize(policy, VM_HOST_FILE_READ);
    if (result.code != VM_HOST_OK) return result;
    if (!path || !*path || !visit) return vm_host_result(VM_HOST_ERR_INVALID);

    int complete = 1;
#ifdef _WIN32
    size_t length = strlen(path);
    if (length > SIZE_MAX - 3) return vm_host_result(VM_HOST_ERR_INVALID);
    char *pattern = malloc(length + 3);
    if (!pattern) return vm_host_result(VM_HOST_ERR_IO);
    memcpy(pattern, path, length);
    if (pattern[length - 1] != '/' && pattern[length - 1] != '\\')
        pattern[length++] = '\\';
    memcpy(pattern + length, "*", 2);
    WIN32_FIND_DATAA entry;
    HANDLE dir = FindFirstFileA(pattern, &entry);
    free(pattern);
    if (dir == INVALID_HANDLE_VALUE) {
        return vm_host_result(GetLastError() == ERROR_FILE_NOT_FOUND ?
                              VM_HOST_OK : VM_HOST_ERR_IO);
    }
    do {
        complete = visit(context, entry.cFileName, strlen(entry.cFileName));
    } while (complete && FindNextFileA(dir, &entry));
    complete = complete && GetLastError() == ERROR_NO_MORE_FILES;
    if (!FindClose(dir)) complete = 0;
#else
    DIR *dir = opendir(path);
    if (!dir) return vm_host_result(VM_HOST_ERR_IO);
    while (complete) {
        errno = 0;
        struct dirent *entry = readdir(dir);
        if (!entry) {
            complete = errno == 0;
            break;
        }
        complete = visit(context, entry->d_name, strlen(entry->d_name));
    }
    if (closedir(dir) != 0) complete = 0;
#endif
    return vm_host_result(complete ? VM_HOST_OK : VM_HOST_ERR_IO);
}

static VmHostResult vm_host_hosted_export(const VmHostPolicy *policy, const char *path,
                                        const int64_t *shape, int rank,
                                        const double *data, int64_t count) {
    VmHostResult result = vm_host_hosted_authorize(policy, VM_HOST_FILE_WRITE);
    if (result.code != VM_HOST_OK) return result;
    if (!path || !shape || rank <= 0 || !data || count <= 0)
        return vm_host_result(VM_HOST_ERR_INVALID);
    const char *names[] = {"tensor"};
    const int64_t *shapes[] = {shape};
    const double *items[] = {data};
    if (rank > 8) rank = 8;
    return vm_host_result(eshkol_onnx_export(path, names, shapes, &rank, items, &count, 1)
                          == 0 ? VM_HOST_OK : VM_HOST_ERR_IO);
}

static VmHostResult vm_host_hosted_clock(VmHostClock clock, int64_t *out) {
    if (!out) return vm_host_result(VM_HOST_ERR_INVALID);
    *out = 0;
    if (clock != VM_HOST_MONOTONIC && clock != VM_HOST_WALL)
        return vm_host_result(VM_HOST_ERR_INVALID);
#ifdef _WIN32
    if (clock == VM_HOST_MONOTONIC) {
        LARGE_INTEGER frequency, counter;
        if (!QueryPerformanceFrequency(&frequency) || !QueryPerformanceCounter(&counter))
            return vm_host_result(VM_HOST_ERR_IO);
        int64_t seconds = counter.QuadPart / frequency.QuadPart;
        double fraction = (double)(counter.QuadPart % frequency.QuadPart) /
                          (double)frequency.QuadPart;
        if (seconds >= INT64_MAX / VM_HOST_JIFFIES_PER_SECOND)
            return vm_host_result(VM_HOST_ERR_IO);
        *out = seconds * VM_HOST_JIFFIES_PER_SECOND +
               (int64_t)(fraction * VM_HOST_JIFFIES_PER_SECOND);
    } else {
        FILETIME file_time;
        GetSystemTimeAsFileTime(&file_time);
        uint64_t ticks = ((uint64_t)file_time.dwHighDateTime << 32) | file_time.dwLowDateTime;
        int64_t unix_ticks = (int64_t)ticks - INT64_C(116444736000000000);
        if (unix_ticks > INT64_MAX / 100 || unix_ticks < INT64_MIN / 100)
            return vm_host_result(VM_HOST_ERR_IO);
        *out = unix_ticks * 100;
    }
#else
    struct timespec now;
    if (clock_gettime(clock == VM_HOST_MONOTONIC ? CLOCK_MONOTONIC : CLOCK_REALTIME,
                      &now) != 0 ||
        now.tv_sec >= INT64_MAX / VM_HOST_JIFFIES_PER_SECOND ||
        now.tv_sec < INT64_MIN / VM_HOST_JIFFIES_PER_SECOND)
        return vm_host_result(VM_HOST_ERR_IO);
    *out = (int64_t)now.tv_sec * VM_HOST_JIFFIES_PER_SECOND + now.tv_nsec;
#endif
    return vm_host_result(VM_HOST_OK);
}

const VmHostOps vm_host_ops_hosted = {
    .policy = &vm_host_hosted_policy,
    .authorize = vm_host_hosted_authorize,
    .open = vm_host_hosted_open,
    .path = vm_host_hosted_path,
    .list = vm_host_hosted_list,
    .export_tensor = vm_host_hosted_export,
    .clock = vm_host_hosted_clock,
    .uniform = vm_host_prng_uniform,
    .integer = vm_host_prng_integer,
    .normal = vm_host_prng_normal
};
